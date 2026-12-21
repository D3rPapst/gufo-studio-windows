"""Contract tests for the router's ComfyUI-compatible API (--comfy-dir).

Run through ctest as router_comfy_contract_test with the gufo binary as
argv[1]. The router starts external fake workers (this file with
--fake-worker) for the image, TTS and video model ids; they answer the gufo
endpoints with small generated PNG/WAV/MP4 bytes and log every request so
the tests can check how the ComfyUI workflows were mapped.
"""

import base64
import hashlib
import http.client
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import zlib
from email.parser import BytesParser
from email.policy import HTTP
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

THIS = os.path.abspath(__file__)
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
SEP = "\\" if os.name == "nt" else "/"


def make_png(width, height, shade=0):
    row = b"\x00" + bytes([shade % 256, 80, 160]) * width
    raw = row * height

    def chunk(kind, data):
        body = kind + data
        return (struct.pack(">I", len(data)) + body +
                struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n" +
            chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def png_size(data):
    assert data[:8] == b"\x89PNG\r\n\x1a\n", data[:16]
    return struct.unpack(">II", data[16:24])


def make_wav(seconds=0.25, rate=24000):
    samples = int(seconds * rate)
    pcm = b"".join(struct.pack("<h", (i * 97) % 2000 - 1000) for i in range(samples))
    return (b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " +
            struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) +
            b"data" + struct.pack("<I", len(pcm)) + pcm)


# ---------------------------------------------------------------- fake worker

FAKE_JPEG = b"\xff\xd8\xff\xe0fake-preview\xff\xd9"


def without_preview(entry):
    """Logs gufo.preview apart, so the field checks stay as they were."""
    fields = json.loads(json.dumps(entry["fields"]))
    gufo = fields.get("gufo")
    if isinstance(gufo, dict) and "preview" in gufo:
        entry["preview"] = gufo.pop("preview")
        if not gufo:
            del fields["gufo"]
    entry["fields"] = fields
    return entry


def serve_fake_worker(argv):
    port = int(argv[argv.index("--port") + 1])
    model = argv[argv.index("--served-model-name") + 1]
    log_path = os.environ["COMFY_FAKE_LOG"]
    # One-shot start failure (a load that dies with "bad allocation"): while
    # <dir>/<model>.fail exists, remove it and exit with status 1.
    fail_dir = os.environ.get("COMFY_FAKE_FAIL_DIR")
    if fail_dir:
        marker = os.path.join(fail_dir, model + ".fail")
        if os.path.exists(marker):
            os.remove(marker)
            time.sleep(0.3)
            sys.exit(1)
    lock = threading.Lock()
    videos = {}
    previews = {}  # id -> polls answered
    # gufo serve objekt: id -> {"until": monotonic, "state": ..., "flaky": n}
    objekte = {}

    def objekt_status(objekt_id):
        job = objekte[objekt_id]
        if job["state"] == "in_progress" and time.monotonic() >= job["until"]:
            job["state"] = "completed"
        return {"id": objekt_id, "object": "3d.generation", "model": model,
                "status": job["state"],
                "progress": 100 if job["state"] == "completed" else 50}

    def log(entry):
        entry["model"] = model
        with lock, open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def send(self, status, body, ctype="application/json"):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def body(self):
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length else b""

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/health":
                return self.send(200, {"status": "ok"})
            if path.startswith("/v1/previews/"):
                # Every poll is a newer step of a fake JPEG preview.
                preview_id = path[len("/v1/previews/"):]
                with lock:
                    previews[preview_id] = previews.get(preview_id, 0) + 1
                    seq = previews[preview_id]
                log({"path": "/v1/previews", "id": preview_id, "query": query})
                return self.send(200, {"id": preview_id, "seq": seq, "step": seq,
                                       "steps": 20, "state": "running",
                                       "mime": "image/jpeg",
                                       "data": base64.b64encode(FAKE_JPEG).decode()})
            if path.startswith("/v1/videos/"):
                rest = path[len("/v1/videos/"):]
                if rest.endswith("/content"):
                    return self.send(200, videos[rest[:-8]], "video/mp4")
                return self.send(200, {"id": rest, "object": "video",
                                       "status": "completed", "progress": 100})
            if path.startswith("/v1/3d/generations/"):
                rest = path[len("/v1/3d/generations/"):]
                objekt_id, _, part = rest.partition("/")
                log({"path": "/v1/3d/generations/", "id": objekt_id,
                     "part": part, "query": query})
                with lock:
                    if objekt_id not in objekte:
                        return self.send(404, {"error": {"message": "unknown 3D job",
                                                         "code": "not_found"}})
                    job = objekte[objekt_id]
                    if not part and job["flaky"] > 0:
                        job["flaky"] -= 1
                        return self.send(503, {"error": {"message": "loading",
                                                         "code": "model_loading"}})
                    status = objekt_status(objekt_id)
                if not part:
                    return self.send(200, status)
                if status["status"] != "completed":
                    return self.send(409, {"error": {"message": "not ready"}})
                if part == "content":
                    return self.send(200, b"glTF-fake-" + model.encode(),
                                     "model/gltf-binary")
                if part == "preview":
                    return self.send(200, make_png(4, 4), "image/png")
            self.send(404, {"error": {"message": "no route"}})

        def do_DELETE(self):
            path = self.path.split("?")[0]
            if path.startswith("/v1/3d/generations/"):
                objekt_id = path[len("/v1/3d/generations/"):]
                log({"path": "DELETE /v1/3d/generations/", "id": objekt_id})
                with lock:
                    if objekt_id not in objekte:
                        return self.send(404, {"error": {"message": "unknown 3D job",
                                                         "code": "not_found"}})
                    if objekte[objekt_id]["state"] == "in_progress":
                        objekte[objekt_id]["state"] = "cancelled"
                return self.send(200, {"id": objekt_id, "deleted": True})
            self.send(200, {"deleted": True})

        def image_reply(self, fields, size, count):
            if "SLOW" in fields.get("prompt", ""):
                time.sleep(2.0)  # long enough for preview polls
            if "FAIL" in fields.get("prompt", ""):
                return self.send(500, {"error": {"message": "fake failure"}})
            if "OLDGUFO" in fields.get("prompt", "") and "gufo" in fields:
                return self.send(400, {"error": {
                    "message": "unsupported image parameter: gufo"}})
            width, height = (int(v) for v in size.split("x"))
            data = [{"b64_json": base64.b64encode(make_png(width, height, i)).decode()}
                    for i in range(count)]
            self.send(200, {"created": 1, "data": data})

        def do_POST(self):
            path = self.path.split("?")[0]
            raw = self.body()
            if path == "/v1/images/generations":
                fields = json.loads(raw)
                log(without_preview({"path": path, "fields": fields}))
                return self.image_reply(fields, fields["size"], fields.get("n", 1))
            if path == "/v1/images/edits":
                message = BytesParser(policy=HTTP).parsebytes(
                    b"Content-Type: " + self.headers["Content-Type"].encode() +
                    b"\r\n\r\n" + raw)
                fields, images, init = {}, [], None
                for part in message.iter_parts():
                    name = part.get_param("name", header="content-disposition")
                    data = part.get_payload(decode=True)
                    if name == "image[]":
                        images.append(hashlib.sha256(data).hexdigest())
                    elif name in ("image", "init_image"):
                        init = name + ":" + hashlib.sha256(data).hexdigest()
                    else:
                        fields[name] = data.decode()
                if "gufo" in fields:
                    fields["gufo"] = json.loads(fields["gufo"])
                log(without_preview({"path": path, "fields": fields, "images": images,
                                     "init": init}))
                return self.image_reply(fields, fields["size"], int(fields.get("n", 1)))
            if path == "/v1/audio/speech":
                fields = json.loads(raw)
                if "reference_audio" in fields:
                    fields["reference_audio"] = hashlib.sha256(
                        base64.b64decode(fields["reference_audio"])).hexdigest()
                log({"path": path, "fields": fields})
                return self.send(200, make_wav(), "audio/wav")
            if path == "/v1/audio/music":
                fields = json.loads(raw)
                log({"path": path, "fields": fields})
                return self.send(200, make_wav(0.5, 48000), "audio/wav")
            if path == "/v1/3d/generations":
                # fake_seconds: how long the job stays in_progress;
                # fake_flaky: status polls answered 503 first.
                fields = json.loads(raw)
                log({"path": path, "fields": {k: v for k, v in fields.items()
                                              if k != "image"}})
                objekt_id = "obj_" + os.urandom(12).hex()
                with lock:
                    objekte[objekt_id] = {
                        "until": time.monotonic() + float(fields.get("fake_seconds", 0.3)),
                        "state": "in_progress",
                        "flaky": int(fields.get("fake_flaky", 0))}
                return self.send(202, {"id": objekt_id, "object": "3d.generation",
                                       "model": model, "status": "queued",
                                       "progress": 0})
            if path == "/v1/videos":
                fields = json.loads(raw)
                def describe(url):
                    # Images by pixel size, audio by hash.
                    prefix, _, data = url.partition(",")
                    raw = base64.b64decode(data)
                    if raw[:8] == b"\x89PNG\r\n\x1a\n":
                        return prefix + ",%dx%d" % png_size(raw)
                    return prefix + "," + hashlib.sha256(raw).hexdigest()
                for key in ("first_frame", "last_frame", "audio_reference"):
                    if key in fields:
                        fields[key] = describe(fields[key])
                for keyframe in fields.get("gufo", {}).get("keyframes", []):
                    keyframe["image"] = describe(keyframe["image"])
                camera = fields.get("gufo", {}).get("camera", {})
                if "render_video" in camera:
                    camera["render_video"] = describe(camera["render_video"])
                log({"path": path, "fields": fields})
                # Unique across fake workers, like gufo's random job ids: the
                # router routes status/content reads by job id.
                video_id = "video_%s_%d" % (model.replace(".", "_"), len(videos) + 1)
                videos[video_id] = b"FAKEMP4-" + model.encode()
                return self.send(202, {"id": video_id, "object": "video",
                                       "status": "queued", "progress": 0})
            self.send(404, {"error": {"message": "no route"}})

    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


# ---------------------------------------------------------------- harness

def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class Router:
    def __init__(self, binary, tmp, comfy_dir, ffmpeg=None, extra_args=(),
                 extra_preset=""):
        self.port = free_port()
        self.tmp = tmp
        self.fake_log = os.path.join(tmp, "fake.jsonl")
        preset = os.path.join(tmp, "comfy.preset")
        # An app execution alias (Store Python) is no real file for the
        # router's existence check; COMFY_TEST_PYTHON names another one.
        python = os.environ.get("COMFY_TEST_PYTHON") or sys.executable
        sections = []
        for model in ("qwen-image-2.1", "qwen3-tts", "qwen3-tts-voicedesign",
                      "qwen3-tts-clone", "minimax-h3", "wan2.2-ti2v-5b",
                      "ace-step-1.5-xl-turbo", "wan2.1-uni3c"):
            sections.append("[external/%s]\ncommand = %s\nargs = %s --fake-worker\n"
                            "served-model-name = %s\n" % (model, python, THIS, model))
        if extra_preset:
            sections.append(extra_preset)
        with open(preset, "w") as handle:
            handle.write("\n".join(sections))
        env = {k: v for k, v in os.environ.items()
               if k not in {"HOST", "PORT", "GUFO_HOST", "GUFO_PORT"}}
        env["COMFY_FAKE_LOG"] = self.fake_log
        args = [binary, "router", "--models-preset", preset, "--host", "127.0.0.1",
                "--port", str(self.port), "--models-max", "1", "--comfy-dir", comfy_dir]
        if ffmpeg:
            args += ["--comfy-ffmpeg", ffmpeg]
        args += list(extra_args)
        self.log = open(os.path.join(tmp, "router.log"), "ab")
        self.proc = subprocess.Popen(args, env=env, stdout=self.log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                if self.request("GET", "/health")[0] == 200:
                    self.ready = True
                    return
            except OSError:
                time.sleep(0.05)
        raise AssertionError("router did not start: " + self.tail())

    def tail(self):
        with open(os.path.join(self.tmp, "router.log"), "rb") as handle:
            return handle.read()[-3000:].decode(errors="replace")

    def stop(self):
        self.proc.terminate()
        self.proc.wait(10)
        self.log.close()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=60)
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
            headers = dict(headers or {}, **{"Content-Type": "application/json"})
        try:
            conn.request(method, path, body=body, headers=headers or {})
            response = conn.getresponse()
        except OSError as error:
            if not getattr(self, "ready", False):
                raise  # still starting up
            # Name the router's exit status (e.g. 0xC0000409) next to the error.
            time.sleep(0.5)
            code = self.proc.poll()
            raise AssertionError("%s %s failed: %r; router exit %s; log: %s" % (
                method, path, error, "running" if code is None else hex(code & 0xFFFFFFFF),
                self.tail()))
        payload = response.read()
        conn.close()
        return response.status, payload

    def json(self, method, path, body=None):
        status, payload = self.request(method, path, body)
        return status, (json.loads(payload) if payload else None)

    def upload(self, name, data, overwrite=False, subfolder=""):
        boundary = "testboundary%d" % time.monotonic_ns()
        parts = []
        for field, value in (("overwrite", "true" if overwrite else "false"),
                             ("subfolder", subfolder), ("type", "input")):
            parts.append(("--%s\r\nContent-Disposition: form-data; name=\"%s\"\r\n\r\n%s\r\n"
                          % (boundary, field, value)).encode())
        parts.append(("--%s\r\nContent-Disposition: form-data; name=\"image\"; "
                      "filename=\"%s\"\r\nContent-Type: application/octet-stream\r\n\r\n"
                      % (boundary, name)).encode() + data + b"\r\n")
        body = b"".join(parts) + ("--%s--\r\n" % boundary).encode()
        status, payload = self.request(
            "POST", "/upload/image", body,
            {"Content-Type": "multipart/form-data; boundary=" + boundary})
        assert status == 200, payload
        return json.loads(payload)

    def fake_entries(self):
        if not os.path.exists(self.fake_log):
            return []
        with open(self.fake_log, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def submit(self, prompt, client_id="tester"):
        status, body = self.json("POST", "/prompt", {"prompt": prompt, "client_id": client_id})
        assert status == 200, body
        assert body["node_errors"] == {}
        return body["prompt_id"]

    def wait(self, prompt_id, timeout=60):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            status, body = self.json("GET", "/history/" + prompt_id)
            assert status == 200
            if prompt_id in body:
                return body[prompt_id]
            time.sleep(0.1)
        raise AssertionError("prompt %s did not finish (router exit %s): %s" % (prompt_id, self.proc.poll(), self.tail()))

    def run(self, prompt, **kwargs):
        entry = self.wait(self.submit(prompt, **kwargs))
        assert entry["status"]["status_str"] == "success", entry["status"]
        return entry


# ---------------------------------------------------------------- workflows

def qwen_graph(prompt="an office", refs=(), canvas=None, prefix="film/stil/demo",
               seed=1769224114):
    graph = {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_8b_int8_convrot.safetensors", "type": "qwen_image", "device": "default"}},
        "2": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
        "4": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen_image_2.1_int8_convrot.safetensors", "weight_dtype": "default"}},
        "5": {"class_type": "TextEncodeQwenImage21", "inputs": {"clip": ["1", 0], "prompt": prompt, "negative_prompt": "chibi", "vae": ["2", 0], "resolution": 1024}},
        "6": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["5", 1], "latent_image": ["5", 2], "seed": seed, "steps": 25, "cfg": 2.5, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["2", 0]}},
        "8": {"class_type": "SaveImage", "inputs": {"images": ["7", 0], "filename_prefix": prefix}},
    }
    for index, name in enumerate(refs, 1):
        graph["r%d" % index] = {"class_type": "LoadImage", "inputs": {"image": name}}
        graph["5"]["inputs"]["images.image_%d" % index] = ["r%d" % index, 0]
    if canvas:
        graph["c1"] = {"class_type": "LoadImage", "inputs": {"image": canvas}}
        graph["c2"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["c1", 0], "vae": ["2", 0]}}
        graph["6"]["inputs"]["latent_image"] = ["c2", 0]
    return graph


def design_graph(text="Ich bin ALIA.", prefix="film/stimmen/alia"):
    return {
        "2": {"class_type": "FB_Qwen3TTSVoiceDesign", "inputs": {"text": text, "instruct": "Frau, 30 Jahre, kalt", "seed": 236224718, "model_choice": "1.7B", "device": "auto", "precision": "bf16", "language": "German", "unload_model_after_generate": True}},
        "3": {"class_type": "SaveAudio", "inputs": {"audio": ["2", 0], "filename_prefix": prefix}},
    }


def clone_graph(reference):
    return {
        "1": {"class_type": "LoadAudio", "inputs": {"audio": reference}},
        "2": {"class_type": "FB_Qwen3TTSVoiceClone", "inputs": {"target_text": "Wir bleiben.", "seed": 5, "ref_audio": ["1", 0], "ref_text": "Hallo und willkommen.", "model_choice": "1.7B", "device": "auto", "precision": "bf16", "language": "German"}},
        "3": {"class_type": "SaveAudio", "inputs": {"audio": ["2", 0], "filename_prefix": "film/stimmen/sprecher"}},
    }


def h3_graph(first, last, width=512, height=512, rife=0, middle=None, audio=None):
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "type": "minimax_h3", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_fp16.safetensors"}},
        "10": {"class_type": "LoadImage", "inputs": {"image": first}},
        "11": {"class_type": "LoadImage", "inputs": {"image": last}},
        "20": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": "workers at CRT screens", "width": width, "height": height, "length": 124, "first_frame": ["10", 0]}},
        "21": {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": ["20", 0], "latent": ["20", 1], "frame_idx": -1, "vae": ["4", 0], "image": ["11", 0]}},
        "30": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["21", 0], "negative": ["20", 0], "latent_image": ["20", 1], "seed": 7, "steps": 8, "cfg": 1.0, "sampler_name": "res_multistep", "scheduler": "simple", "denoise": 1.0}},
        "32": {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}},
        "57": {"class_type": "CreateVideo", "inputs": {"images": ["32", 0], "fps": 24}},
        "58": {"class_type": "SaveVideo", "inputs": {"video": ["57", 0], "filename_prefix": "film/clips/shot01", "format": "mp4", "codec": "h264"}},
    }
    if middle or audio:
        positive = ["21", 0]
        if middle:
            graph["12"] = {"class_type": "LoadImage", "inputs": {"image": middle}}
            graph["23"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": positive, "latent": ["20", 1], "frame_idx": 60, "vae": ["4", 0], "image": ["12", 0]}}
            positive = ["23", 0]
        if audio:
            graph["13"] = {"class_type": "LoadAudio", "inputs": {"audio": audio}}
            graph["24"] = {"class_type": "MiniMaxH3AddGuide", "inputs": {"positive": positive, "latent": ["20", 1], "frame_idx": 0, "audio": ["13", 0]}}
            positive = ["24", 0]
        graph["30"]["inputs"]["positive"] = positive
    if rife:
        graph["40"] = {"class_type": "RIFE VFI", "inputs": {"ckpt_name": "rife47.pth", "frames": ["32", 0], "clear_cache_after_n_frames": 10, "multiplier": rife, "fast_mode": True, "ensemble": True, "scale_factor": 1.0, "dtype": "float32", "torch_compile": False, "batch_size": 1}}
        graph["57"]["inputs"] = {"images": ["40", 0], "fps": 24 * rife}
    return graph


def ace_graph(prefix="film/musik/titel"):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "acestep_v1.5_xl_turbo_bf16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "DualCLIPLoader", "inputs": {"clip_name1": "qwen_0.6b_ace15.safetensors", "clip_name2": "qwen_4b_ace15.safetensors", "type": "ace", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "ace_1.5_vae.safetensors"}},
        "4": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3}},
        "5": {"class_type": "TextEncodeAceStepAudio1.5", "inputs": {"clip": ["2", 0], "tags": "synth pop, 90s anime", "lyrics": "[verse]\nNeon", "seed": 5, "bpm": 120, "duration": 30, "timesignature": "4", "language": "de", "keyscale": "C major", "generate_audio_codes": False, "cfg_scale": 2.0, "temperature": 0.85, "top_p": 0.9, "top_k": 0, "min_p": 0.0}},
        "6": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["5", 0]}},
        "7": {"class_type": "EmptyAceStep1.5LatentAudio", "inputs": {"seconds": 30, "batch_size": 1}},
        "8": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["5", 0], "negative": ["6", 0], "latent_image": ["7", 0], "seed": 5, "steps": 8, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "9": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["8", 0], "vae": ["3", 0]}},
        "10": {"class_type": "SaveAudio", "inputs": {"audio": ["9", 0], "filename_prefix": prefix}},
    }


def camera_graph(start, move=None, render=None, length=81):
    graph = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "Wan2_1-I2V-14B-480p_fp8_e4m3fn_scaled_KJ.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors", "strength_model": 1.0}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp16.safetensors", "type": "wan", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}},
        "5": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "clip_vision_h.safetensors"}},
        "6": {"class_type": "ModelPatchLoader", "inputs": {"name": "Wan21_Uni3C_controlnet_fp16.safetensors"}},
        "10": {"class_type": "LoadImage", "inputs": {"image": start}},
        "11": {"class_type": "CLIPVisionEncode", "inputs": {"clip_vision": ["5", 0], "image": ["10", 0], "crop": "none"}},
        "12": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "slow camera move through the office"}},
        "13": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": ""}},
        "15": {"class_type": "WanUni3CControlnetApply", "inputs": {"model": ["2", 0], "model_patch": ["6", 0], "vae": ["4", 0], "render_video": ["14", 0], "strength": 1.0, "start_percent": 0.0, "end_percent": 1.0}},
        "16": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["15", 0], "shift": 5}},
        "20": {"class_type": "WanImageToVideo", "inputs": {"positive": ["12", 0], "negative": ["13", 0], "vae": ["4", 0], "width": 832, "height": 480, "length": length, "batch_size": 1, "clip_vision_output": ["11", 0], "start_image": ["10", 0]}},
        "30": {"class_type": "KSampler", "inputs": {"model": ["16", 0], "positive": ["20", 0], "negative": ["20", 1], "latent_image": ["20", 2], "seed": 99, "steps": 4, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "31": {"class_type": "VAEDecode", "inputs": {"samples": ["30", 0], "vae": ["4", 0]}},
        "32": {"class_type": "CreateVideo", "inputs": {"images": ["31", 0], "fps": 16}},
        "33": {"class_type": "SaveVideo", "inputs": {"video": ["32", 0], "filename_prefix": "film/kamera/shot", "format": "mp4", "codec": "h264"}},
    }
    if render:
        graph["14"] = {"class_type": "GetVideoComponents", "inputs": {"video": ["17", 0]}}
        graph["17"] = {"class_type": "LoadVideo", "inputs": {"file": render}}
    else:
        graph["14"] = {"class_type": "GufoCameraMove", "inputs": dict({"camera": "orbit_left", "speed": 1.0, "ease": "linear"}, **(move or {}))}
    return graph


def dialogue_graph():
    return {
        "1": {"class_type": "LoadAudio", "inputs": {"audio": "anna.wav"}},
        "2": {"class_type": "LoadAudio", "inputs": {"audio": "ben.wav"}},
        "3": {"class_type": "FB_Qwen3TTSVoiceClonePrompt", "inputs": {"ref_audio": ["1", 0], "ref_text": "Ich bin Anna.", "model_choice": "1.7B", "device": "auto", "precision": "bf16", "attention": "auto"}},
        "4": {"class_type": "FB_Qwen3TTSVoiceClonePrompt", "inputs": {"ref_audio": ["2", 0], "ref_text": "", "model_choice": "1.7B", "device": "auto", "precision": "bf16", "attention": "auto", "x_vector_only": True}},
        "5": {"class_type": "FB_Qwen3TTSRoleBank", "inputs": {"role_name_1": "Anna", "prompt_1": ["3", 0], "role_name_2": "Ben", "prompt_2": ["4", 0]}},
        "6": {"class_type": "FB_Qwen3TTSDialogueInference", "inputs": {"script": "Anna: Guten Morgen.\nBen: Morgen!\nAnna: Wie geht es?", "role_bank": ["5", 0], "model_choice": "1.7B", "device": "auto", "precision": "bf16", "language": "Auto", "pause_linebreak": 0.25, "period_pause": 0, "comma_pause": 0, "question_pause": 0, "hyphen_pause": 0, "merge_outputs": True, "batch_size": 4, "seed": 3}},
        "7": {"class_type": "SaveAudio", "inputs": {"audio": ["6", 0], "filename_prefix": "film/dialog/szene1"}},
    }


# ---------------------------------------------------------------- websocket

class WsClient:
    def __init__(self, port, path):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=30)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall(("GET %s HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
                           "Connection: Upgrade\r\nSec-WebSocket-Key: %s\r\n"
                           "Sec-WebSocket-Version: 13\r\n\r\n" % (path, key)).encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.sock.recv(1)
        assert b" 101 " in head.split(b"\r\n")[0], head
        self.buffer = b""

    def read(self, count):
        while len(self.buffer) < count:
            chunk = self.sock.recv(65536)
            assert chunk, "websocket closed"
            self.buffer += chunk
        out, self.buffer = self.buffer[:count], self.buffer[count:]
        return out

    def frame(self):
        first, second = self.read(2)
        length = second & 0x7F
        if length == 126:
            length = struct.unpack(">H", self.read(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self.read(8))[0]
        return first & 0x0F, self.read(length)

    def message(self):
        while True:
            opcode, payload = self.frame()
            if opcode == 2:
                continue  # previews; see check_previews
            assert opcode == 1, opcode
            return json.loads(payload)

    def send_text(self, text):
        payload, mask = text.encode(), os.urandom(4)
        head = bytes([0x81])
        if len(payload) < 126:
            head += bytes([0x80 | len(payload)])
        else:
            head += bytes([0x80 | 126]) + struct.pack(">H", len(payload))
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload)))

    def close(self):
        self.sock.close()


# ---------------------------------------------------------------- cases

def check_front(router):
    status, stats = router.json("GET", "/system_stats")
    assert status == 200 and stats["system"]["ram_total"] > 0, stats
    status, queue = router.json("GET", "/queue")
    assert queue == {"queue_running": [], "queue_pending": []}, queue
    status, info = router.json("GET", "/prompt")
    assert info == {"exec_info": {"queue_remaining": 0}}, info
    status, objects = router.json("GET", "/object_info")
    assert "TextEncodeQwenImage21" in objects and "SaveImage" in objects
    assert objects["SaveImage"]["output_node"] is True
    status, one = router.json("GET", "/api/object_info/LoadImage")
    assert list(one) == ["LoadImage"], one
    # /v1 routing stays with the router.
    status, models = router.json("GET", "/v1/models")
    assert status == 200 and len(models["data"]) == 8


def check_uploads(router):
    png = make_png(64, 48)
    assert router.upload("ref.png", png) == {"name": "ref.png", "subfolder": "", "type": "input"}
    assert router.upload("ref.png", png)["name"] == "ref.png"  # same bytes: reused
    other = make_png(64, 48, 99)
    assert router.upload("ref.png", other)["name"] == "ref (1).png"
    assert router.upload("ref.png", png, overwrite=True)["name"] == "ref.png"
    assert router.upload("sub/x.png", png, subfolder="chars")["name"] == "x.png"
    status, data = router.request("GET", "/view?filename=x.png&subfolder=chars&type=input")
    assert status == 200 and data == png
    router.upload("leinwand.png", make_png(1344, 832))
    router.upload("voice.wav", make_wav())
    check_parallel_uploads(router)


def check_parallel_uploads(router, count=20):
    # Regie #56-986 (15.11.): parallel uploads of different images under one
    # name all got the same name back and the last writer won (17 of 20 reads
    # showed another image). Each upload must get its own name and its own bytes.
    images = [make_png(32, 32, 7 * index + 1) for index in range(count)]
    assert len(set(images)) == count
    names = [None] * count
    errors = []
    # Two waves of 10 at once: the listener's backlog is 16, more connects in
    # the same instant are reset by Windows before the router sees them.
    wave = 10

    def one(index, start):
        try:
            start.wait()
            names[index] = router.upload("gleich.png", images[index])["name"]
        except BaseException as error:  # reported below
            errors.append(error)

    for first in range(0, count, wave):
        indices = range(first, min(first + wave, count))
        start = threading.Barrier(len(indices))
        threads = [threading.Thread(target=one, args=(index, start)) for index in indices]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert not errors, errors
    assert len(set(names)) == count, names
    assert "gleich.png" in names
    for index, name in enumerate(names):
        status, data = router.request(
            "GET", "/view?" + urllib.parse.urlencode({"filename": name, "type": "input"}))
        assert status == 200 and data == images[index], (index, name)
    # The same bytes again: reused, no new file.
    assert router.upload("gleich.png", images[3])["name"] == names[3]


def check_qwen(router):
    entry = router.run(qwen_graph())
    image = entry["outputs"]["8"]["images"][0]
    assert image == {"filename": "demo_00001_.png", "subfolder": "film" + SEP + "stil",
                     "type": "output"}, image
    assert entry["prompt"][1] and entry["prompt"][4] == ["8"]
    assert entry["meta"]["8"]["node_id"] == "8"
    query = urllib.parse.urlencode(image)
    status, data = router.request("GET", "/view?" + query)
    assert status == 200 and png_size(data) == (1024, 1024)
    call = router.fake_entries()[-1]
    assert call["path"] == "/v1/images/generations", call
    assert call["fields"] == {"model": "qwen-image-2.1", "prompt": "an office",
                              "size": "1024x1024", "steps": 25, "seed": 1769224114,
                              "n": 1, "response_format": "b64_json",
                              "gufo": {"negative_prompt": "chibi", "guidance": 2.5}}, call
    messages = [m[0] for m in entry["status"]["messages"]]
    assert messages[0] == "execution_start" and messages[-1] == "execution_success"
    # Only the note that gufo runs BF16 weights for the int8 unet_name.
    warnings = [m[1]["message"] for m in entry["status"]["messages"] if m[0] == "gufo_warning"]
    assert len(warnings) == 1 and "weights are not loaded" in warnings[0], warnings
    # The counter continues after existing files.
    again = router.run(qwen_graph())
    assert again["outputs"]["8"]["images"][0]["filename"] == "demo_00002_.png"
    # gufo's optional KSampler input guidance_steps -> gufo.guidance_steps.
    graph = qwen_graph(prefix="film/stil/guidance_steps")
    graph["6"]["inputs"]["guidance_steps"] = 12
    router.run(graph)
    call = router.fake_entries()[-1]
    assert call["fields"]["gufo"] == {"negative_prompt": "chibi", "guidance": 2.5,
                                      "guidance_steps": 12}, call


def check_qwen_references(router):
    router.run(qwen_graph(refs=["ref.png", "ref (1).png"], canvas="leinwand.png",
                          prefix="film/keyframes/kf0"))
    call = router.fake_entries()[-1]
    assert call["path"] == "/v1/images/edits", call
    assert call["fields"]["size"] == "1344x832", call
    assert call["fields"]["steps"] == "25" and call["fields"]["seed"] == "1769224114"
    assert len(call["images"]) == 2 and call["images"][0] != call["images"][1]
    assert call["fields"]["gufo"] == {"negative_prompt": "chibi", "guidance": 2.5}
    assert call["init"] is None
    # denoise < 1: image to image from the canvas with gufo.strength.
    graph = qwen_graph(canvas="leinwand.png", prefix="film/keyframes/i2i")
    graph["6"]["inputs"]["denoise"] = 0.55
    router.run(graph)
    call = router.fake_entries()[-1]
    assert call["path"] == "/v1/images/edits" and call["images"] == [], call
    assert call["init"] == "image:" + hashlib.sha256(make_png(1344, 832)).hexdigest()
    assert call["fields"]["gufo"]["strength"] == 0.55, call
    assert call["fields"]["size"] == "1344x832", call
    # With references the start image is the "init_image" part.
    graph = qwen_graph(refs=["ref.png"], canvas="leinwand.png", prefix="film/keyframes/i2i")
    graph["6"]["inputs"]["denoise"] = 0.7
    router.run(graph)
    call = router.fake_entries()[-1]
    assert len(call["images"]) == 1, call
    assert call["init"] == "init_image:" + hashlib.sha256(make_png(1344, 832)).hexdigest()
    # Canvas sizes round to multiples of 32 (gufo rejects others).
    router.upload("leinwand-odd.png", make_png(1000, 570))
    router.run(qwen_graph(canvas="leinwand-odd.png", prefix="film/keyframes/odd"))
    assert router.fake_entries()[-1]["fields"]["size"] == "992x576"
    # An image worker without the gufo fields: rendered without them + warning.
    entry = router.run(qwen_graph(prompt="OLDGUFO office", prefix="film/stil/old"))
    calls = router.fake_entries()[-2:]
    assert "gufo" in calls[0]["fields"] and "gufo" not in calls[1]["fields"], calls
    warnings = [m[1]["message"] for m in entry["status"]["messages"] if m[0] == "gufo_warning"]
    assert any("rejected" in w for w in warnings), entry["status"]
    # Without a canvas the latent follows the first reference (64x48 -> ~1024^2).
    router.run(qwen_graph(refs=["ref.png"], prefix="film/keyframes/kf1"))
    assert router.fake_entries()[-1]["fields"]["size"] == "1184x896"


def check_speech(router, audio_ext):
    entry = router.run(design_graph())
    audio = entry["outputs"]["3"]["audio"][0]
    assert audio["filename"] == "alia_00001." + audio_ext, audio
    status, data = router.request("GET", "/view?" + urllib.parse.urlencode(audio))
    assert status == 200 and len(data) > 100
    if audio_ext == "wav":
        assert data[:4] == b"RIFF"
    else:
        assert data[:4] == b"fLaC"
    call = router.fake_entries()[-1]
    assert call["model"] == "qwen3-tts-voicedesign"
    assert call["fields"] == {"model": "qwen3-tts-voicedesign", "input": "Ich bin ALIA.",
                              "voice": "voice-design", "language": "german",
                              "instructions": "Frau, 30 Jahre, kalt", "seed": 236224718,
                              "response_format": "wav"}, call
    router.run(clone_graph("voice.wav"))
    call = router.fake_entries()[-1]
    assert call["fields"]["voice"] == "voice-clone"
    assert call["fields"]["reference_audio"] == hashlib.sha256(make_wav()).hexdigest()
    assert call["fields"]["reference_text"] == "Hallo und willkommen."
    anna, ben = make_wav(0.5), make_wav(0.3)
    router.upload("anna.wav", anna)
    router.upload("ben.wav", ben)
    before = len(router.fake_entries())
    entry = router.run(dialogue_graph())
    calls = router.fake_entries()[before:]
    assert [c["fields"]["input"] for c in calls] == ["Guten Morgen.", "Morgen!", "Wie geht es?"]
    assert calls[0]["fields"]["reference_audio"] == hashlib.sha256(anna).hexdigest()
    assert calls[0]["fields"]["reference_text"] == "Ich bin Anna."
    assert calls[1]["fields"]["reference_audio"] == hashlib.sha256(ben).hexdigest()
    assert calls[1]["fields"]["voice_clone_mode"] == "speaker_embedding_only"
    assert all(c["fields"]["seed"] == 3 and c["model"] == "qwen3-tts-clone" for c in calls)
    files = entry["outputs"]["7"]["audio"]
    assert len(files) == 1 and files[0]["filename"] == "szene1_00001." + audio_ext, files
    status, data = router.request("GET", "/view?" + urllib.parse.urlencode(files[0]))
    assert status == 200
    if audio_ext == "wav":
        # Three 0.25 s fake lines and two 0.25 s pauses at 24 kHz, 16 bit.
        assert len(data) == 44 + 5 * 6000 * 2, len(data)


def check_video(router, stretched):
    entry = router.run(h3_graph("ref.png", "ref (1).png"))
    video = entry["outputs"]["58"]
    assert video["animated"] == [True], video
    assert video["images"][0]["filename"] == "shot01_00001_.mp4", video
    status, data = router.request("GET", "/view?" + urllib.parse.urlencode(video["images"][0]))
    assert status == 200 and data == b"FAKEMP4-minimax-h3"
    call = [e for e in router.fake_entries() if e["path"] == "/v1/videos"][-1]
    fields = call["fields"]
    assert fields["model"] == "minimax-h3" and fields["size"] == "512x512", fields
    assert fields["gufo"] == {"seed": 7, "steps": 8, "frames": 124, "lora": "turbo"}, fields
    assert fields["seconds"] == 4.833  # (124 - 8) / 24, gufo aligns it back to 124
    # ComfyUI stretches guide images to the canvas: the adapter does too (ffmpeg).
    size = "512x512" if stretched else "64x48"
    assert fields["first_frame"] == "data:image/png;base64," + size, fields
    assert fields["last_frame"] == "data:image/png;base64," + size, fields
    entry = router.run(h3_graph("ref.png", "ref (1).png", rife=4))
    fields = [e for e in router.fake_entries() if e["path"] == "/v1/videos"][-1]["fields"]
    assert fields["gufo"]["interpolate"] == 4, fields
    assert entry["outputs"]["58"]["images"][0]["filename"] == "shot01_00002_.mp4"
    # 832x512, an intermediate guide image and a voice line as audio anchor.
    router.run(h3_graph("ref.png", "ref (1).png", 832, 512, middle="ref.png", audio="voice.wav"))
    fields = [e for e in router.fake_entries() if e["path"] == "/v1/videos"][-1]["fields"]
    assert fields["size"] == "832x512", fields
    size = "832x512" if stretched else "64x48"
    assert fields["gufo"]["keyframes"] == [
        {"frame": 60, "image": "data:image/png;base64," + size}], fields
    assert fields["audio_reference"] == ("data:audio/wav;base64," +
                                         hashlib.sha256(make_wav()).hexdigest()), fields
    assert fields["gufo"]["audio_reference_frame"] == 0, fields


def check_music(router, audio_ext):
    entry = router.run(ace_graph())
    audio = entry["outputs"]["10"]["audio"][0]
    assert audio["filename"] == "titel_00001." + audio_ext, audio
    status, data = router.request("GET", "/view?" + urllib.parse.urlencode(audio))
    assert status == 200 and len(data) > 100
    call = router.fake_entries()[-1]
    assert call["path"] == "/v1/audio/music" and call["model"] == "ace-step-1.5-xl-turbo", call
    assert call["fields"] == {"model": "ace-step-1.5-xl-turbo", "prompt": "synth pop, 90s anime",
                              "lyrics": "[verse]\nNeon", "duration": 30, "seed": 5, "steps": 8,
                              "bpm": 120, "timesignature": "4", "language": "de",
                              "keyscale": "C major", "audio_codes": False, "lm_cfg": 2.0,
                              "lm_temperature": 0.85, "lm_top_p": 0.9,
                              "response_format": "wav"}, call


def check_camera(router):
    entry = router.run(camera_graph("ref.png", {"camera": "dolly_in", "speed": 0.5, "ease": "ease_in_out"}))
    video = entry["outputs"]["33"]
    assert video["images"][0]["filename"] == "shot_00001_.mp4", video
    status, data = router.request("GET", "/view?" + urllib.parse.urlencode(video["images"][0]))
    assert status == 200 and data == b"FAKEMP4-wan2.1-uni3c"
    call = [e for e in router.fake_entries() if e["path"] == "/v1/videos"][-1]
    fields = call["fields"]
    assert call["model"] == "wan2.1-uni3c", call
    assert fields == {"model": "wan2.1-uni3c", "prompt": "slow camera move through the office",
                      "size": "832x480", "seconds": 5,
                      "first_frame": "data:image/png;base64,64x48",
                      "gufo": {"seed": 99, "steps": 4, "frames": 81,
                               "camera": {"type": "dolly_in", "speed": 0.5,
                                          "ease": "ease_in_out"}}}, fields
    # A rendered guide video goes as gufo.camera.render_video.
    render = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 2
    router.upload("render.mp4", render)
    router.run(camera_graph("ref.png", render="render.mp4", length=33))
    fields = [e for e in router.fake_entries() if e["path"] == "/v1/videos"][-1]["fields"]
    assert fields["seconds"] == 2 and fields["gufo"]["frames"] == 33, fields
    assert fields["gufo"]["camera"] == {
        "render_video": "data:video/mp4;base64," + hashlib.sha256(render).hexdigest()}, fields
    status, body = router.json("POST", "/prompt", {"prompt": camera_graph("ref.png", {"camera": "spiral"})})
    assert status == 400 and "spiral" in body["error"]["message"], body


def wan_delivery_graph(model_file="realesr-animevideov3.pth"):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "type": "wan", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "wan2.2_vae.safetensors"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": "a fox in the snow"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["2", 0], "text": ""}},
        "55": {"class_type": "Wan22ImageToVideoLatent", "inputs": {"vae": ["3", 0], "width": 1280, "height": 704, "length": 49, "batch_size": 1}},
        "9": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["55", 0], "seed": 42, "steps": 20, "cfg": 5, "sampler_name": "uni_pc", "scheduler": "simple", "denoise": 1}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["3", 0]}},
        "60": {"class_type": "RIFE VFI", "inputs": {"ckpt_name": "rife49.pth", "frames": ["8", 0], "multiplier": 2}},
        "61": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": model_file}},
        "62": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["61", 0], "image": ["60", 0]}},
        "63": {"class_type": "ImageScale", "inputs": {"image": ["62", 0], "upscale_method": "lanczos", "width": 1920, "height": 1080, "crop": "center"}},
        "64": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["63", 0], "frame_rate": 60, "loop_count": 0, "filename_prefix": "film/lieferung/shot", "format": "video/h264-mp4", "pingpong": False, "save_output": True}},
    }


def check_delivery(router):
    entry = router.run(wan_delivery_graph())
    gifs = entry["outputs"]["64"]["gifs"]
    assert gifs[0]["filename"] == "shot_00001_.mp4" and gifs[0]["frame_rate"] == 60, gifs
    assert gifs[0]["format"] == "video/h264-mp4", gifs
    status, data = router.request("GET", "/view?" + urllib.parse.urlencode(
        {k: gifs[0][k] for k in ("filename", "subfolder", "type")}))
    assert status == 200 and data == b"FAKEMP4-wan2.2-ti2v-5b"
    call = [e for e in router.fake_entries() if e["path"] == "/v1/videos"][-1]
    assert call["model"] == "wan2.2-ti2v-5b", call
    gufo = call["fields"]["gufo"]
    assert gufo["interpolate"] == {"fps": 60}, gufo
    assert gufo["upscale"] == {"width": 1920, "height": 1080, "fit": "crop",
                               "model": "realesr-animevideov3"}, gufo
    status, body = router.json("POST", "/prompt", {"prompt": wan_delivery_graph(
        "2x-AnimeSharpV4_Fast_RCAN_PU.safetensors")})
    assert status == 400 and "not served by gufo" in body["error"]["message"], body
    assert "61" in body["node_errors"], body


def check_models_control(router):
    # llama.cpp router mode: POST /models/load and /models/unload {"model"}.
    status, body = router.json("POST", "/models/unload", {"model": "nope"})
    assert status == 400 and body == {"error": {"code": 400, "message": "model is not found",
                                                "type": "invalid_request_error"}}, body
    status, body = router.json("POST", "/models/load", {"model": "nope"})
    assert status == 404 and body["error"]["type"] == "not_found_error", body
    status, body = router.json("POST", "/models/load", {"model": "qwen3-tts"})
    assert status == 200 and body == {"success": True}, body
    loaded = {m["id"]: m["status"]["value"] for m in router.json("GET", "/models")[1]["data"]}
    assert loaded["qwen3-tts"] == "loaded", loaded
    status, body = router.json("POST", "/models/load", {"model": "qwen3-tts"})
    assert status == 400 and body["error"]["message"] == "model is already running", body
    status, body = router.json("POST", "/models/unload", {"model": "qwen3-tts"})
    assert status == 200 and body == {"success": True}, body
    loaded = {m["id"]: m["loaded"] for m in router.json("GET", "/v1/models")[1]["data"]}
    assert not loaded["qwen3-tts"], loaded
    status, body = router.json("POST", "/models/unload", {"model": "qwen3-tts"})
    assert status == 400 and body["error"]["message"] == "model is not running", body


def check_errors(router):
    graph = qwen_graph()
    graph["9"] = {"class_type": "FancyUpscaler", "inputs": {"image": ["7", 0]}}
    graph["10"] = {"class_type": "EmptyAceStepLatentAudio", "inputs": {"seconds": 30, "batch_size": 1}}
    status, body = router.json("POST", "/prompt", {"prompt": graph})
    assert status == 400, body
    assert "FancyUpscaler (node 9)" in body["error"]["message"], body
    assert "port pending" in body["error"]["message"], body
    assert set(body["node_errors"]) == {"9", "10"}, body
    status, body = router.json("POST", "/prompt", {"prompt": h3_graph("ref.png", "ref.png", 840, 512)})
    assert status == 400 and "840x512" in body["error"]["message"], body
    status, body = router.json("POST", "/prompt", {"prompt": qwen_graph(refs=["missing.png"])})
    assert status == 400 and "missing.png" in body["error"]["message"], body
    status, body = router.json("POST", "/prompt", {"no": "prompt"})
    assert status == 400 and body["error"]["type"] == "no_prompt", body
    status, _ = router.request("GET", "/view?filename=..%2F..%2Fhistory.json&type=output")
    assert status == 400
    status, _ = router.request("GET", "/view?filename=nothing.png")
    assert status == 404
    status, _ = router.request("GET", "/view?filename=x.png&subfolder=..&type=input")
    assert status == 400
    # A failing gufo request becomes a ComfyUI execution_error.
    prompt_id = router.submit(qwen_graph(prompt="FAIL please"))
    entry = router.wait(prompt_id)
    assert entry["status"]["status_str"] == "error", entry["status"]
    error = [m for m in entry["status"]["messages"] if m[0] == "execution_error"][0][1]
    assert error["node_id"] == "6" and "fake failure" in error["exception_message"], error


def check_websocket(router):
    ws = WsClient(router.port, "/ws?clientId=wsclient")
    hello = ws.message()
    assert hello["type"] == "status" and hello["data"]["sid"] == "wsclient", hello
    prompt_id = router.submit(design_graph(text="Hallo Socket."), client_id="wsclient")
    seen = []
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        message = ws.message()
        if message["data"].get("prompt_id") != prompt_id:
            continue
        seen.append(message["type"])
        if message["type"] == "executing" and message["data"]["node"] is None:
            break
    ws.close()
    assert seen[0] == "execution_start" and "executed" in seen, seen
    assert "execution_success" in seen, seen


def read_events(router, path, out, timeout=60):
    """Reads a whole /v1/previews/.../events answer into out["status"],
    out["text"] (the router ends it once the relayed stream ends)."""
    conn = http.client.HTTPConnection("127.0.0.1", router.port, timeout=timeout)
    conn.request("GET", path)
    response = conn.getresponse()
    out["status"] = response.status
    out["type"] = response.getheader("Content-Type")
    out["text"] = response.read().decode(errors="replace")
    conn.close()


def check_preview_ids(router):
    """2.1: every image task's live preview id is known when /prompt
    answers: the prompt id (or extra_data.gufo_preview_id), with "_" + node
    id when the prompt has more than one image or video task, and
    /v1/previews/<id>[/events] finds it without ?model=, also while the
    prompt still waits in the queue."""
    # Own id from extra_data.
    status, body = router.json("POST", "/prompt", {
        "prompt": qwen_graph(prefix="film/stil/own-id"), "client_id": "studio",
        "extra_data": {"gufo_preview_id": "take-7_keyframe.a"}})
    assert status == 200, body
    router.wait(body["prompt_id"])
    call = [e for e in router.fake_entries() if e.get("path") == "/v1/images/generations"][-1]
    assert call["preview"]["id"] == "take-7_keyframe.a", call
    # Checked like gufo.preview.id.
    for bad in ("with space", "x" * 129, "", 7):
        status, body = router.json("POST", "/prompt", {
            "prompt": qwen_graph(), "extra_data": {"gufo_preview_id": bad}})
        assert status == 400 and "gufo_preview_id" in json.dumps(body), (bad, status, body)
    # Two image tasks: one id per KSampler node.
    graph = qwen_graph(prompt="first", prefix="film/stil/pair")
    second = qwen_graph(prompt="second", prefix="film/stil/pair")
    for node, value in second.items():
        if node in ("5", "6", "7", "8"):
            value = json.loads(json.dumps(value).replace('["5"', '["15"')
                               .replace('["6"', '["16"').replace('["7"', '["17"'))
            graph["1" + node] = value
    before = len(router.fake_entries())
    status, body = router.json("POST", "/prompt", {
        "prompt": graph, "extra_data": {"gufo_preview_id": "pair"}})
    assert status == 200, body
    router.wait(body["prompt_id"])
    ids = sorted(e["preview"]["id"] for e in router.fake_entries()[before:]
                 if e.get("path") == "/v1/images/generations")
    assert ids == ["pair_16", "pair_6"], ids

    # A prompt waiting behind another: its preview answers "pending", an
    # /events stream waits and then relays the worker's.
    first = router.submit(qwen_graph(prompt="SLOW ahead", prefix="film/stil/ahead"))
    queued = router.submit(qwen_graph(prompt="SLOW queued", prefix="film/stil/queued"))
    status, body = router.json("GET", "/v1/previews/%s?format=json" % queued)
    assert status == 200 and body["state"] == "pending" and body["id"] == queued, (status, body)
    assert router.request("GET", "/v1/previews/" + queued)[0] == 204
    stream = {}
    reader = threading.Thread(target=read_events,
                              args=(router, "/v1/previews/%s/events" % queued, stream))
    reader.start()
    router.wait(first)
    # Running: the plain read reaches the worker without ?model=.
    deadline = time.monotonic() + 30
    seen = None
    while time.monotonic() < deadline and seen is None:
        status, body = router.json("GET", "/v1/previews/%s?format=frame-json" % queued)
        if status == 200 and body.get("state") == "running":
            seen = body
        time.sleep(0.05)
    assert seen and seen["id"] == queued, seen
    router.wait(queued)
    reader.join(30)
    assert stream["status"] == 200 and stream["type"] == "text/event-stream", stream
    # The fake worker answers its preview JSON instead of an SSE stream.
    assert stream["text"].startswith(": waiting") and queued in stream["text"], stream

    # A prompt deleted from the queue before it ran ends its stream.
    first = router.submit(qwen_graph(prompt="SLOW ahead again", prefix="film/stil/ahead"))
    victim = router.submit(qwen_graph(prompt="never", prefix="film/stil/never"))
    stream = {}
    reader = threading.Thread(target=read_events,
                              args=(router, "/v1/previews/%s/events" % victim, stream))
    reader.start()
    time.sleep(0.5)
    status, _ = router.request("POST", "/queue", {"delete": [victim]})
    assert status == 200
    reader.join(30)
    assert "event: done" in stream["text"] and '"failed"' in stream["text"], stream
    router.wait(first)
    status, body = router.json("GET", "/v1/previews/%s?format=json" % victim)
    assert status == 404, (status, body)

    # An id nobody knows waits for no model: 404 at once, even when the
    # named model is not loaded (2.1.1 held such a stream up to 30 min).
    started = time.monotonic()
    status, _ = router.request("GET", "/v1/previews/made-up-id/events?model=minimax-h3")
    assert status == 404 and time.monotonic() - started < 5, status

    # No id: 404 (2.1.1 answered /v1/previews/events with a 500).
    for path in ("/v1/previews/events", "/v1/previews//events", "/v1/previews/"):
        status, payload = router.request("GET", path)
        assert status == 404, (path, status, payload)

    # At most 4 streams wait at once; the next one is 503 busy.
    first = router.submit(qwen_graph(prompt="SLOW ahead limit", prefix="film/stil/ahead"))
    queued = router.submit(qwen_graph(prompt="SLOW queued limit", prefix="film/stil/queued"))
    streams = [{} for _ in range(4)]
    readers = [threading.Thread(target=read_events,
                                args=(router, "/v1/previews/%s/events" % queued, s))
               for s in streams]
    for reader in readers:
        reader.start()
    time.sleep(0.5)
    status, payload = router.request("GET", "/v1/previews/%s/events" % queued)
    assert status == 503 and b"busy" in payload, (status, payload)
    router.wait(first)
    router.wait(queued)
    for reader in readers:
        reader.join(30)
    assert all(s.get("status") == 200 for s in streams), streams


def check_filmstudio(router):
    """/filmstudio/progress and /filmstudio/preview answer like the film
    studio's filmstudio_progress ComfyUI plugin: the running prompt for any
    client, and polling them counts as watching, so previews get rendered."""
    status, body = router.json("GET", "/filmstudio/progress")
    assert status == 200 and body["prompt_id"] is None and "time" in body, body
    assert router.request("POST", "/filmstudio/progress")[0] == 405
    prompt_id = router.submit(qwen_graph(prompt="SLOW studio", prefix="film/stil/studio"),
                              client_id="studio-without-socket")
    seen, image = None, None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        status, body = router.json("GET", "/filmstudio/progress")
        assert status == 200, body
        if body["prompt_id"] == prompt_id and body["preview"] is not None:
            seen = body
            status, image = router.request("GET", "/filmstudio/preview")
            assert status == 200, status
            break
        time.sleep(0.1)
    assert seen, "no progress with a preview for %s" % prompt_id
    assert seen["node"] == "6" and seen["class_type"], seen
    assert seen["max"] == 20 and 0 <= seen["value"] <= 20, seen
    assert seen["nodes_total"] >= 1 and 0 <= seen["nodes_done"] < seen["nodes_total"], seen
    assert image == FAKE_JPEG, image[:16]
    router.wait(prompt_id)
    status, body = router.json("GET", "/filmstudio/progress")
    assert status == 200 and body["prompt_id"] is None, body


def check_previews(router):
    """Live previews reach /ws clients as ComfyUI binary frames, only while
    one is connected, and /v1/previews routes through the router."""
    # Nobody watches: the image request names a preview, nobody polls it.
    before = len([e for e in router.fake_entries() if e["path"] == "/v1/previews"])
    prompt_id = router.submit(qwen_graph(prompt="SLOW unwatched", prefix="film/stil/unwatched"),
                              client_id="nobody")
    router.wait(prompt_id)
    call = router.fake_entries()[-1]
    # 2.1: a prompt with one image task previews under its prompt id.
    assert call["preview"]["id"] == prompt_id, (call, prompt_id)
    polls = [e for e in router.fake_entries() if e["path"] == "/v1/previews"]
    assert len(polls) == before, polls[before:]

    # A frontend announcing preview metadata gets type 4 frames.
    ws = WsClient(router.port, "/ws?clientId=viewer")
    assert ws.message()["type"] == "status"
    ws.send_text(json.dumps({"type": "feature_flags",
                             "data": {"supports_preview_metadata": True}}))
    reply = ws.message()
    while reply["type"] == "status":
        reply = ws.message()
    assert reply == {"type": "feature_flags",
                     "data": {"supports_preview_metadata": True}}, reply
    prompt_id = router.submit(qwen_graph(prompt="SLOW watched", prefix="film/stil/watched"),
                              client_id="viewer")
    frames, progress = [], []
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        opcode, payload = ws.frame()
        if opcode == 2:
            frames.append(payload)
            continue
        message = json.loads(payload)
        if message["data"].get("prompt_id") != prompt_id:
            continue
        if message["type"] == "progress":
            progress.append(message["data"])
        if message["type"] == "executing" and message["data"]["node"] is None:
            break
    ws.close()
    assert frames, "no preview frames"
    for frame in frames:
        kind, length = struct.unpack(">II", frame[:8])
        assert kind == 4, kind
        meta = json.loads(frame[8:8 + length])
        assert meta["prompt_id"] == prompt_id and meta["node_id"] == "6", meta
        assert meta["display_node_id"] == "6" and meta["image_type"] == "image/jpeg", meta
        assert frame[8 + length:] == FAKE_JPEG
    assert progress and progress[0]["node"] == "6" and progress[0]["max"] == 20, progress
    preview_id = [e for e in router.fake_entries() if e.get("path") == "/v1/images/generations"][-1]["preview"]["id"]

    # A client without feature flags gets plain type 1 frames.
    ws = WsClient(router.port, "/ws?clientId=plain")
    assert ws.message()["type"] == "status"
    prompt_id = router.submit(qwen_graph(prompt="SLOW plain", prefix="film/stil/plain"),
                              client_id="plain")
    frames = []
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        opcode, payload = ws.frame()
        if opcode == 2:
            frames.append(payload)
            continue
        message = json.loads(payload)
        if (message["data"].get("prompt_id") == prompt_id and message["type"] == "executing"
                and message["data"]["node"] is None):
            break
    ws.close()
    assert frames and all(f[:8] == struct.pack(">II", 1, 1) and f[8:] == FAKE_JPEG
                          for f in frames), frames[:2]

    # Plain HTTP for pages: the router asks the loaded image worker.
    status, body = router.json("GET", "/v1/previews/%s?model=qwen-image-2.1&format=json" % preview_id)
    assert status == 200 and body["id"] == preview_id, (status, body)
    status, body = router.json("GET", "/v1/previews/unknown-id")
    assert status == 404 and body["error"]["code"] == "preview_not_found", body


def check_queue_history_free(router):
    status, _ = router.request("POST", "/interrupt", b"")
    assert status == 200
    status, _ = router.request("POST", "/queue", {"clear": True})
    assert status == 200
    status, history = router.json("GET", "/history?max_items=2")
    assert len(history) == 2, list(history)
    victim = list(history)[0]
    status, _ = router.request("POST", "/history", {"delete": [victim]})
    assert router.json("GET", "/history/" + victim)[1] == {}
    status, _ = router.request("POST", "/free", {"unload_models": True, "free_memory": True})
    assert status == 200
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        models = router.json("GET", "/v1/models")[1]["data"]
        if not any(m["loaded"] for m in models):
            break
        time.sleep(0.1)
    assert not any(m["loaded"] for m in models), models
    return list(router.json("GET", "/history")[1])


def wait_until(what, check, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = check()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError("timed out waiting for " + what)


def running_ids(router, path="/queue"):
    status, queue = router.json("GET", path)
    assert status == 200, queue
    return [item[1] for item in queue["queue_running"]]


def check_parallel_same_prefix(router):
    """Two prompts with the same filename_prefix finish at the same time:
    each gets its own file (the output counter is reserved atomically) and
    each history entry shows its own image."""
    seen = set()
    for round_ in range(3):
        sizes = {}
        ids = []
        for resolution in (512, 768):
            graph = qwen_graph(prompt="SLOW same %d" % round_, prefix="film/par/same")
            graph["5"]["inputs"]["resolution"] = resolution
            prompt_id = router.submit(graph, client_id="same")
            ids.append(prompt_id)
        wait_until("two running prompts", lambda: len(running_ids(router)) == 2)
        for prompt_id in ids:
            entry = router.wait(prompt_id)
            assert entry["status"]["status_str"] == "success", entry["status"]
            image = entry["outputs"]["8"]["images"][0]
            assert image["filename"] not in seen, (image, seen)
            seen.add(image["filename"])
            status, data = router.request("GET", "/view?" + urllib.parse.urlencode(image))
            assert status == 200, image
            sizes[prompt_id] = png_size(data)
        # Both files exist and each prompt shows a different picture.
        assert len(set(sizes.values())) == 2, sizes
    folder = os.path.join(router.tmp, "comfy", "output", "film", "par")
    files = sorted(n for n in os.listdir(folder) if n.startswith("same_"))
    assert files == sorted(seen) and len(files) == 6, files


def check_parallel(router):
    """--comfy-parallel 2: two prompts run at the same time, a third waits;
    /queue, /prompt, /filmstudio/progress, /ws, /interrupt and /history keep
    each prompt apart."""
    ws = WsClient(router.port, "/ws?clientId=par")
    assert ws.message()["type"] == "status"
    first = router.submit(qwen_graph(prompt="SLOW par one", prefix="film/par/one"),
                          client_id="par")
    second = router.submit(qwen_graph(prompt="SLOW par two", prefix="film/par/two"),
                           client_id="par")
    third = router.submit(qwen_graph(prompt="SLOW par three", prefix="film/par/three"),
                          client_id="par")
    wait_until("two running prompts",
               lambda: running_ids(router) == [first, second])
    status, queue = router.json("GET", "/queue")
    assert [item[1] for item in queue["queue_pending"]] == [third], queue
    assert router.json("GET", "/prompt")[1] == {"exec_info": {"queue_remaining": 3}}
    # Without ?pool=1 nothing about a partner is added.
    assert "partner" not in queue, queue
    progress = wait_until(
        "film studio progress of both",
        lambda: (lambda body: body if len(body["running"]) == 2 else None)(
            router.json("GET", "/filmstudio/progress")[1]))
    assert progress["prompt_id"] == first, progress
    assert [item["prompt_id"] for item in progress["running"]] == [first, second]
    assert all(item["node"] == "6" for item in progress["running"]), progress
    status, picked = router.json("GET", "/filmstudio/progress?prompt_id=" + second)
    assert picked["prompt_id"] == second, picked
    # Interrupt names one prompt: only that one stops.
    assert router.request("POST", "/interrupt", {"prompt_id": second})[0] == 200
    done = {}
    events = {first: [], second: [], third: []}
    deadline = time.monotonic() + 60
    while len(done) < 3 and time.monotonic() < deadline:
        message = ws.message()
        prompt_id = message["data"].get("prompt_id")
        if prompt_id not in events:
            continue
        events[prompt_id].append(message["type"])
        if message["type"] == "executing" and message["data"]["node"] is None:
            done[prompt_id] = True
    ws.close()
    assert len(done) == 3, (done, events)
    assert events[first][0] == "execution_start", events
    assert "execution_success" in events[first], events
    assert "execution_interrupted" in events[second], events
    assert "execution_success" not in events[second], events
    assert "execution_success" in events[third], events
    status, history = router.json("GET", "/history")
    assert history[first]["status"]["status_str"] == "success"
    assert history[second]["status"]["status_str"] == "error"
    assert history[third]["status"]["status_str"] == "success"
    names = {history[p]["outputs"]["8"]["images"][0]["filename"]
             for p in (first, third)}
    assert names == {"one_00001_.png", "three_00001_.png"}, names
    wait_until("an empty queue", lambda: router.json("GET", "/queue")[1] ==
               {"queue_running": [], "queue_pending": []})
    status, body = router.json("GET", "/filmstudio/progress")
    assert body["prompt_id"] is None and body["running"] == [], body

    check_parallel_same_prefix(router)

    # Interrupt without a prompt id stops every running prompt.
    first = router.submit(qwen_graph(prompt="SLOW all one", prefix="film/par/all"))
    second = router.submit(qwen_graph(prompt="SLOW all two", prefix="film/par/all"))
    wait_until("two running prompts", lambda: len(running_ids(router)) == 2)
    assert router.request("POST", "/interrupt", b"")[0] == 200
    for prompt_id in (first, second):
        entry = router.wait(prompt_id)
        assert entry["status"]["status_str"] == "error", entry["status"]
        kinds = [m[0] for m in entry["status"]["messages"]]
        assert "execution_interrupted" in kinds, kinds


def check_owners(binary, tmp):
    """With users (auth = lan): /interrupt, POST /queue and POST /history
    clear/delete of a user who is no admin touch only that user's prompts;
    loopback (admin) still stops every prompt (check_parallel) and clears
    every history entry, also after a restart."""
    own_tmp = os.path.join(tmp, "owners")
    os.makedirs(own_tmp, exist_ok=True)
    router = Router(binary, own_tmp, os.path.join(own_tmp, "comfy"),
                    extra_args=["--comfy-parallel", "2"],
                    extra_preset="[router]\nauth = lan\n")
    try:
        tokens = {}
        for name in ("tim", "ina"):
            status, body = router.json("POST", "/router/users", {
                "name": name, "rolle": "nutzer", "passwort": name + "-passwort-1",
                "rechte": {"bereiche": ["bild"]}})
            assert status in (200, 201), (status, body)
            status, body = router.json("POST", "/router/users/%s/tokens" % name,
                                       {"name": "test", "tage": 1})
            assert status == 201, (status, body)
            tokens[name] = {"Authorization": "Bearer " + body["token"]}

        def call(user, method, path, body=None):
            data = json.dumps(body).encode() if body is not None else b""
            headers = dict(tokens[user], **{"Content-Type": "application/json"})
            return router.request(method, path, data, headers)

        def submit(user, prompt, prefix):
            status, payload = call(user, "POST", "/prompt", {
                "prompt": qwen_graph(prompt=prompt, prefix=prefix), "client_id": user})
            assert status == 200, payload
            return json.loads(payload)["prompt_id"]

        # A user's interrupt without prompt_id stops only its own prompt.
        tim = submit("tim", "SLOW tim one", "film/own/tim")
        ina = submit("ina", "SLOW ina one", "film/own/ina")
        wait_until("two running prompts", lambda: len(running_ids(router)) == 2)
        status, _ = call("ina", "POST", "/interrupt", None)
        assert status == 200
        assert router.wait(tim)["status"]["status_str"] == "success"
        assert router.wait(ina)["status"]["status_str"] == "error"

        # Another user's prompt id, clear and delete leave tim's prompts alone.
        ina = submit("ina", "SLOW ina two", "film/own/ina")
        tim = submit("tim", "SLOW tim two", "film/own/tim")
        waiting = submit("tim", "SLOW tim three", "film/own/tim")
        wait_until("two running prompts", lambda: len(running_ids(router)) == 2)
        status, queue = router.json("GET", "/queue")
        assert [item[1] for item in queue["queue_pending"]] == [waiting], queue
        assert call("ina", "POST", "/interrupt", {"prompt_id": tim})[0] == 200
        assert call("ina", "POST", "/queue", {"clear": True})[0] == 200
        assert call("ina", "POST", "/queue", {"delete": [waiting]})[0] == 200
        status, queue = router.json("GET", "/queue")
        assert [item[1] for item in queue["queue_pending"]] == [waiting], queue
        assert call("tim", "POST", "/queue", {"delete": [waiting]})[0] == 200
        status, queue = router.json("GET", "/queue")
        assert queue["queue_pending"] == [], queue
        assert router.wait(tim)["status"]["status_str"] == "success"
        assert router.wait(ina)["status"]["status_str"] == "success"

        # POST /history: ina's clear leaves tim's entries alone;
        # GET shows the entries without their owner.
        status, history = router.json("GET", "/history")
        assert tim in history and ina in history and len(history) == 4, list(history)
        assert "gufo_user" not in history[tim], history[tim]
        assert call("ina", "POST", "/history", {"clear": True})[0] == 200
        # (A delete naming another user's prompt is 404 at the gate.)
        assert call("ina", "POST", "/history", {"delete": [tim]})[0] == 404
        status, history = router.json("GET", "/history")
        assert tim in history and ina not in history and len(history) == 2, list(history)
        assert call("tim", "POST", "/history", {"delete": [tim]})[0] == 200
        status, history = router.json("GET", "/history")
        assert tim not in history and len(history) == 1, list(history)

        # Preview ids per user: ina can neither take tim's live
        # gufo_preview_id nor read its preview; tim reads it.
        status, payload = call("tim", "POST", "/prompt", {
            "prompt": qwen_graph(prompt="SLOW tim preview", prefix="film/own/tim"),
            "extra_data": {"gufo_preview_id": "szene-1"}})
        assert status == 200, payload
        tim = json.loads(payload)["prompt_id"]
        status, payload = call("ina", "POST", "/prompt", {
            "prompt": qwen_graph(prompt="SLOW ina preview", prefix="film/own/ina"),
            "extra_data": {"gufo_preview_id": "szene-1"}})
        assert status == 400 and b"gufo_preview_id" in payload, (status, payload)
        status, payload = call("ina", "GET", "/v1/previews/szene-1?format=json")
        assert status == 404, (status, payload)
        # Naming the model does not send ina to the worker with tim's id.
        for query in ("?format=json&model=qwen-image-2.1", "?model=qwen-image-2.1"):
            status, payload = call("ina", "GET", "/v1/previews/szene-1" + query)
            assert status == 404, (query, status, payload)
        status, payload = call("tim", "GET", "/v1/previews/szene-1?format=json")
        assert status == 200, (status, payload)
        assert router.wait(tim)["status"]["status_str"] == "success"
    except BaseException:
        print(router.tail())
        raise
    finally:
        router.stop()

    # The owners are saved with the history: after a restart ina's clear
    # still leaves tim's entries, loopback (admin) clears them all.
    router = Router(binary, own_tmp, os.path.join(own_tmp, "comfy"),
                    extra_args=["--comfy-parallel", "2"],
                    extra_preset="[router]\nauth = lan\n")
    try:
        status, history = router.json("GET", "/history")
        assert tim in history and "gufo_user" not in history[tim], list(history)
        assert call("ina", "POST", "/history", {"clear": True})[0] == 200
        assert tim in router.json("GET", "/history")[1]
        assert router.request("POST", "/history", {"clear": True})[0] == 200
        assert router.json("GET", "/history")[1] == {}
    except BaseException:
        print(router.tail())
        raise
    finally:
        router.stop()


def check_pool_view(binary, tmp, partner):
    """GET /queue?pool=1 adds the partner router's ComfyUI queue (each item
    names its router in extra_data.gufo_router); /prompt?pool=1 counts it."""
    view_tmp = os.path.join(tmp, "view")
    os.makedirs(view_tmp, exist_ok=True)
    remote = ("[remote/partner-image]\nurl = http://127.0.0.1:%d\n"
              "modality = image\n" % partner.port)
    viewer = Router(binary, view_tmp, os.path.join(view_tmp, "comfy"),
                    extra_args=["--remote-allow", "127.0.0.1"],
                    extra_preset=remote)
    partner_name = "http://127.0.0.1:%d" % partner.port
    try:
        status, queue = viewer.json("GET", "/queue?pool=1")
        assert queue == {"queue_running": [], "queue_pending": [],
                         "partner": partner_name}, queue
        # The partner itself has no partner.
        status, queue = partner.json("GET", "/queue?pool=1")
        assert queue["partner"] == "none", queue
        busy = partner.submit(qwen_graph(prompt="SLOW pool view", prefix="film/par/view"))
        wait_until("the partner's prompt in the pool view",
                   lambda: running_ids(viewer, "/queue?pool=1") == [busy])
        status, queue = viewer.json("GET", "/queue?scope=pool")
        item = queue["queue_running"][0]
        assert item[3]["gufo_router"] == partner_name, item[3]
        # 2.2.17: gufo_host names the machine the prompt computes on; the
        # partner says "local" for its own, the pool view turns it around.
        assert item[3]["gufo_host"] == partner_name, item[3]
        status, own_view = partner.json("GET", "/queue")
        assert [i[3]["gufo_host"] for i in own_view["queue_running"]] == ["local"], own_view
        # Plain /queue and a relayed one stay local.
        assert running_ids(viewer) == []
        status, payload = viewer.request("GET", "/queue?pool=1",
                                         headers={"X-Gufo-Relay": "1"})
        assert json.loads(payload) == {"queue_running": [], "queue_pending": []}, payload
        status, info = viewer.json("GET", "/prompt?pool=1")
        assert info["exec_info"]["queue_remaining"] == 1, info
        assert info["partner"] == partner_name, info
        # A local prompt is tagged "local".
        own = viewer.submit(qwen_graph(prompt="SLOW pool own", prefix="film/par/own"))
        status, queue = viewer.json("GET", "/queue?pool=1")
        tags = {item[1]: item[3]["gufo_router"]
                for key in ("queue_running", "queue_pending") for item in queue[key]}
        assert tags.get(own) == "local", tags
        hosts = {item[1]: item[3]["gufo_host"]
                 for key in ("queue_running", "queue_pending") for item in queue[key]}
        assert hosts.get(own) == "local", hosts
        assert hosts.get(busy) in (None, partner_name), hosts  # may be done
        partner.wait(busy)
        viewer.wait(own)
        wait_until("an idle pool", lambda: viewer.json("GET", "/prompt?pool=1")[1]
                   ["exec_info"]["queue_remaining"] == 0)
        # A partner that is gone: "unreachable", the local queue still comes.
        partner.stop()
        status, queue = viewer.json("GET", "/queue?pool=1")
        assert status == 200 and queue["partner"] == "unreachable", queue
        assert queue["queue_running"] == [] and queue["queue_pending"] == [], queue
    except BaseException:
        print(viewer.tail())
        raise
    finally:
        viewer.stop()


def check_autoload_retry(binary, tmp):
    """A failed --autoload keeps the router up: the model is listed as
    failed, other models and pages answer, and a later retry loads it."""
    work = os.path.join(tmp, "autoload")
    pages = os.path.join(work, "pages", "status")
    os.makedirs(pages)
    with open(os.path.join(pages, "index.html"), "w") as handle:
        handle.write("<p>status</p>")
    fail_dir = os.path.join(work, "fail")
    os.makedirs(fail_dir)
    open(os.path.join(fail_dir, "flaky.fail"), "w").close()
    python = os.environ.get("COMFY_TEST_PYTHON") or sys.executable
    preset = os.path.join(work, "autoload.preset")
    with open(preset, "w") as handle:
        for model in ("flaky", "steady"):
            handle.write("[external/%s]\ncommand = %s\nargs = %s --fake-worker\n"
                         "served-model-name = %s\n\n" % (model, python, THIS, model))
    port = free_port()
    env = {k: v for k, v in os.environ.items()
           if k not in {"HOST", "PORT", "GUFO_HOST", "GUFO_PORT"}}
    env["COMFY_FAKE_LOG"] = os.path.join(work, "fake.jsonl")
    env["COMFY_FAKE_FAIL_DIR"] = fail_dir
    log = open(os.path.join(work, "router.log"), "ab")
    proc = subprocess.Popen(
        [binary, "router", "--models-preset", preset, "--host", "127.0.0.1",
         "--port", str(port), "--models-max", "0", "--autoload",
         "--autoload-retry-seconds", "3,60", "--pages-dir",
         os.path.join(work, "pages")],
        env=env, stdout=log, stderr=subprocess.STDOUT)

    def get(path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        if body is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, body=json.dumps(body).encode(),
                         headers={"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        conn.close()
        return response.status, data

    def tail():
        with open(os.path.join(work, "router.log"), "rb") as handle:
            return handle.read()[-3000:].decode(errors="replace")

    def status_of(model):
        listing = json.loads(get("/v1/models")[1])["data"]
        return [m for m in listing if m["id"] == model][0]["status"]

    try:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                if get("/health")[0] == 200:
                    break
            except OSError:
                time.sleep(0.05)
        # The first start of "flaky" exits with status 1.
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and not status_of("flaky").get("failed"):
            assert proc.poll() is None, "router exited: " + tail()
            time.sleep(0.1)
        status = status_of("flaky")
        assert status["value"] == "unloaded" and status["failed"] is True, status
        assert status["attempts"] == 1 and status["retry_in_s"] <= 3, status
        status, body = get("/router/status")
        assert status == 200 and "flaky" in json.loads(body)["autoload_failed"], body
        # Meanwhile other models and pages answer.
        status, body = get("/v1/audio/speech", {"model": "steady", "input": "Hallo",
                                                 "voice": "ryan"})
        assert status == 200 and body[:4] == b"RIFF", (status, body[:200])
        status, body = get("/status/")
        assert status == 200 and b"status" in body, status
        # Without a start page "/" stays a plain 404 ...
        status, body = get("/")
        assert status == 404, (status, body[:200])
        # ... with one, "/" redirects there.
        start = os.path.join(work, "pages", "start")
        os.makedirs(start)
        with open(os.path.join(start, "index.html"), "w") as handle:
            handle.write("<p>start</p>")
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        conn.request("GET", "/")
        response = conn.getresponse()
        response.read()
        conn.close()
        assert response.status == 302, response.status
        assert response.getheader("Location") == "/start/", response.getheaders()
        status, body = get("/start/")
        assert status == 200 and b"start" in body, status
        # The retry after 3 s loads it; the failure mark goes away.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and status_of("flaky")["value"] != "loaded":
            assert proc.poll() is None, "router exited: " + tail()
            time.sleep(0.2)
        status = status_of("flaky")
        assert status["value"] == "loaded" and "failed" not in status, status
        assert json.loads(get("/router/status")[1])["autoload_failed"] == {}
        assert proc.poll() is None
    except BaseException:
        print(tail())
        raise
    finally:
        proc.terminate()
        proc.wait(10)
        log.close()


def main():
    if "--fake-worker" in sys.argv:
        return serve_fake_worker(sys.argv)
    binary = sys.argv[1]
    ffmpeg = os.environ.get("COMFY_TEST_FFMPEG") or shutil.which("ffmpeg")
    tmp = tempfile.mkdtemp(prefix="gufo_comfy_")
    comfy_dir = os.path.join(tmp, "comfy")
    router = Router(binary, tmp, comfy_dir, ffmpeg)
    try:
        check_front(router)
        check_uploads(router)
        check_qwen(router)
        check_qwen_references(router)
        check_speech(router, "flac" if ffmpeg else "wav")
        check_video(router, bool(ffmpeg))
        check_music(router, "flac" if ffmpeg else "wav")
        check_camera(router)
        check_delivery(router)
        check_models_control(router)
        check_errors(router)
        check_websocket(router)
        check_previews(router)
        check_preview_ids(router)
        check_filmstudio(router)
        remaining = check_queue_history_free(router)
    except BaseException:
        print(router.tail())
        raise
    finally:
        router.stop()
    # History survives a restart.
    router = Router(binary, tmp, comfy_dir, ffmpeg)
    try:
        assert list(router.json("GET", "/history")[1]) == remaining
        entry = router.run(qwen_graph())
        assert entry["outputs"]["8"]["images"][0]["filename"] == "demo_00003_.png"
    finally:
        router.stop()
    # Two prompts at once (2.1) and the pool view of the queue.
    par_tmp = os.path.join(tmp, "parallel")
    os.makedirs(par_tmp, exist_ok=True)
    router = Router(binary, par_tmp, os.path.join(par_tmp, "comfy"),
                    extra_args=["--comfy-parallel", "2"])
    try:
        check_parallel(router)
        check_pool_view(binary, tmp, router)
    except BaseException:
        print(router.tail())
        raise
    finally:
        if router.proc.poll() is None:
            router.stop()
    check_owners(binary, tmp)
    if not os.environ.get("COMFY_SKIP_AUTOLOAD"):
        check_autoload_retry(binary, tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    print("router_comfy_test: all passed (ffmpeg: %s)" % (ffmpeg or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
