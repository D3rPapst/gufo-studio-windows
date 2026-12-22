// `gufo serve music | foley | upscale` and the video post-step options (see
// media_serve.hpp). Options and messages as in gufo-studio-windows 1.4
// (serve.cpp), moved out of serve.cpp.
// Written with AI assistance (Claude Code).
#include "src/cli/serve/media/media_serve.hpp"

#include <system_error>

#include "src/cli/serve/media/foley_api.hpp"
#include "src/cli/serve/media/isolate_api.hpp"
#include "src/cli/serve/media/music_api.hpp"
#include "src/cli/serve/media/separate_api.hpp"
#include "src/cli/serve/media/yue2_api.hpp"
#if defined(GUFO_HAVE_ACE_MUSIC)
#include "src/cli/serve/media/ace_music_api.hpp"
#endif
#include "src/cli/serve/media/objekt_service.hpp"
#include "src/cli/serve/media/omni_service.hpp"
#include "src/cli/serve/media/video_rife.hpp"
#include "src/cli/serve/media/video_upscale.hpp"
#include "src/models/hi3d/runner.hpp"
#include "src/models/hunyuan3d/runner.hpp"
#include "src/models/kandinsky_sr/model.hpp"
#include "src/models/trellis2/runner.hpp"
#include "src/models/triposg/runner.hpp"
#include "src/models/music_separator/separator.hpp"
#include "src/models/voice_isolator/isolator.hpp"

namespace gufo::server {
namespace {

// The loader line writes runtime="..."; runtime details quote the device name
// (device="AMD Radeon ..."), which would end the log value early.
std::string LogQuoted(std::string text) {
  for (char& c : text)
    if (c == '"')
      c = '\'';
  return text;
}

}  // namespace

bool IsMediaServeCommand(std::string_view subcommand) {
  return subcommand == "music" || subcommand == "foley" ||
         subcommand == "upscale" || subcommand == "omni" ||
         subcommand == "vision" || subcommand == "isolate" ||
         subcommand == "separate" || subcommand == "objekt";
}

std::string MediaServeCommandsHelp() {
  return "  music     Serve ACE-Step 1.5 XL turbo / sft / base, YuE2-3B or ACE Music V1 Flash "
         "music (/v1/audio/music; ACE Music, https://acemusic.ai)\n"
         "  foley     Serve MMAudio large_44k_v2 video/text-to-audio "
         "(/v1/audio/foley)\n"
         "  upscale   Serve Real-ESRGAN image and video upscaling on the "
         "NPU, GPU or CPU (/v1/images/upscale, /v1/videos/upscale)\n"
         "  omni      Serve Qwen3-Omni-30B-A3B-Captioner audio captions "
         "(/v1/chat/completions, input_audio)\n"
         "  isolate   Serve inworld voice-isolator v1 speech isolation on the "
         "GPU or CPU (/v1/audio/isolate)\n"
         "  separate  Serve Mel-Band RoFormer vocals / instrumental stem "
         "separation on the GPU or CPU (/v1/audio/separate)\n"
         "  objekt   Serve TripoSG / TRELLIS.2 image-to-3D (GLB) jobs "
         "(/v1/3d/generations)\n";
}

std::string MediaServeDescription(std::string_view subcommand) {
  if (subcommand == "music")
    return "Serve ACE-Step 1.5 XL (turbo / sft / base) music: text2music, "
           "repaint, cover, extract, lego, complete. With --yue2-vae (or a "
           "YuE2-3B --model): YuE2-3B songs with vocals. With an ACE Music V1 "
           "Flash --model: songs with vocals by ACE Music "
           "(https://acemusic.ai; ACE Music v1 Flash Community License "
           "Agreement, TimeDomain, Inc.).";
  if (subcommand == "foley")
    return "Serve MMAudio large_44k_v2 video/text-to-audio.";
  if (subcommand == "omni")
    return "Serve Qwen3-Omni-30B-A3B-Captioner audio captions.";
  if (subcommand == "isolate")
    return "Serve inworld voice-isolator v1 (Apache-2.0): keeps the voice of "
           "a recording and removes noise, music, quieter speakers and late "
           "reverberation (POST /v1/audio/isolate, 48 kHz mono out; "
           "background = input - voice). Any rate / channel count in.";
  if (subcommand == "separate")
    return "Serve Mel-Band RoFormer music source separation (vocals model, "
           "MIT): sung vocals and instrumental = mix - vocals (POST "
           "/v1/audio/separate, 44.1 kHz, mono or stereo as the input). Any "
           "rate in.";
  if (subcommand == "vision")
    return "Serve depth (Depth Anything V2 large / small, Distill-Any-Depth, "
           "POST /v1/vision/depth), open-vocabulary boxes (Grounding DINO base, "
           "LLMDet, POST /v1/vision/find) and masks (SAM ViT-H, POST "
           "/v1/vision/segment) on the GPU in FP32, from Hugging Face "
           "snapshot directories. Models load on first use.";
  if (subcommand == "objekt")
    return "Serve TripoSG image-to-3D generation as asynchronous jobs (POST "
           "/v1/3d/generations -> GLB).";
  return "Serve Real-ESRGAN image upscaling (POST /v1/images/upscale, sync or "
         "async) and video upscaling (POST /v1/videos/upscale, async job; "
         "frames through FFmpeg, audio copied) on the AMD NPU (ONNX Runtime "
         "+ VitisAI from Windows ML), the GPU (HIP) or the CPU (ONNX "
         "Runtime). The three Real-ESRGAN v3 files are told apart by the "
         "request field variant (general | wdn | anime, from the file name).";
}

void AddMediaServeOptions(std::string_view subcommand, cli::ArgParser& parser,
                          MediaServeArgs* args) {
  if (subcommand == "music") {
    parser.AddOption("-m", "--model", "DIR",
                     "ACE-Step directory (dit.safetensors, "
                     "text_encoder.safetensors, vae.safetensors, "
                     "tokenizer.json, silence_latent.safetensors, optional "
                     "lm.safetensors / dit-sft.safetensors / "
                     "dit-base.safetensors)",
                     "Model", &args->model);
    parser.AddOption("", "--dit", "FILE|turbo|sft|base",
                     "DiT checkpoint: a file, or the variant name selecting "
                     "DIR/dit-<variant>.safetensors (default "
                     "DIR/dit.safetensors)",
                     "Model", &args->music_dit);
    parser.AddOption("", "--lm", "FILE|none|0.6b|1.7b|4b",
                     "5 Hz planner LM: a file, none, or the size selecting "
                     "DIR/lm-<size>.safetensors (default DIR/lm.safetensors "
                     "when present)",
                     "Model", &args->music_lm);
    parser.AddOption("", "--variant", "turbo|sft|base",
                     "Sampler variant when the DiT file carries no "
                     "gufo.variant / model_version metadata and its name "
                     "does not tell",
                     "Model", &args->music_variant);
    parser.AddOption("", "--yue2-vae", "DIR",
                     "YuE2-Vae directory; serves YuE2-3B songs from --model "
                     "(the YuE2-3B directory with qwen.tiktoken) instead of "
                     "ACE-Step. A YuE2-3B --model alone uses "
                     "<model>/../YuE2-Vae",
                     "Model", &args->yue2_vae);
    parser.AddOption("", "--served-model-name", "NAME",
                     "Public API model ID (default ace-step-1.5-xl-<variant>, "
                     "yue2-3b for YuE2)",
                     "Model", &args->name);
    return;
  }
  if (subcommand == "foley") {
    args->name = "mmaudio-44k";
    parser.AddOption("-m", "--model", "DIR",
                     "MMAudio directory (mmaudio_large_44k_v2_*, "
                     "mmaudio_vae_44k_*, mmaudio_synchformer_*, "
                     "apple_DFN5B-CLIP-ViT-H-14-384_* .safetensors, "
                     "bigvgan_v2_44khz_128band_512x.safetensors, tokenizer/)",
                     "Model", &args->model);
    parser.AddOption("", "--served-model-name", "NAME", "Public API model ID",
                     "Model", &args->name);
    return;
  }
  if (subcommand == "omni") {
    args->name = "qwen3-omni-captioner";
    parser.AddOption("-m", "--model", "PATH",
                     "Qwen3-Omni-30B-A3B-Captioner text GGUF", "Model",
                     &args->model);
    parser.AddOption("", "--mmproj", "PATH",
                     "Matching projector GGUF (audio tower)", "Model",
                     &args->mmproj);
    parser.AddOption("-c", "--context", "N",
                     "Context capacity: audio tokens plus caption (default: "
                     "8192)",
                     "Model", &args->context);
    parser.AddOption("-n", "--max-tokens", "N",
                     "Caption length limit and default (default: 1024)",
                     "Model", &args->max_tokens);
    parser.AddOption("", "--served-model-name", "NAME",
                     "Public API model ID (default: qwen3-omni-captioner)",
                     "Model", &args->name);
    return;
  }
  if (subcommand == "isolate") {
    args->name = "voice-isolator";
    parser.AddOption("-m", "--model", "FILE|DIR",
                     "denoiser.safetensors of inworld/voice-isolator (v1, "
                     "offline), or the directory holding it",
                     "Model", &args->model);
    parser.AddOption("", "--device", "gpu|cpu",
#if defined(ENGINE_ENABLE_HIP)
                     "Where the network runs (default: gpu)",
#else
                     "Where the network runs (default: cpu; this build has "
                     "no HIP)",
#endif
                     "Model", &args->isolate_device);
    parser.AddOption("", "--threads", "N",
                     "CPU threads (default: OpenMP's, all cores)", "Model",
                     &args->isolate_threads);
    parser.AddOption("", "--max-seconds", "S",
                     "Longest accepted recording in seconds (default: 900)",
                     "Model", &args->isolate_max_seconds);
    parser.AddOption("", "--served-model-name", "NAME",
                     "Public API model ID (default: voice-isolator; the "
                     "router passes the section id)",
                     "Model", &args->name);
    return;
  }
  if (subcommand == "separate") {
    // Shares the isolate fields: --device, --threads, --max-seconds.
    args->name = "melband-roformer-vocals";
    parser.AddOption("-m", "--model", "FILE|DIR",
                     "Mel-Band RoFormer safetensors converted with "
                     "tools/separate/melband_ckpt_to_safetensors.py "
                     "(melband-roformer-vocals.safetensors), or the "
                     "directory holding it",
                     "Model", &args->model);
    parser.AddOption("", "--device", "gpu|cpu",
#if defined(ENGINE_ENABLE_HIP)
                     "Where the network runs (default: gpu)",
#else
                     "Where the network runs (default: cpu; this build has "
                     "no HIP)",
#endif
                     "Model", &args->isolate_device);
    parser.AddOption("", "--threads", "N",
                     "CPU threads (default: OpenMP's, all cores)", "Model",
                     &args->isolate_threads);
    parser.AddOption("", "--max-seconds", "S",
                     "Longest accepted recording in seconds (default: 900)",
                     "Model", &args->isolate_max_seconds);
    parser.AddOption("", "--served-model-name", "NAME",
                     "Public API model ID (default: melband-roformer-vocals; "
                     "the router passes the section id)",
                     "Model", &args->name);
    return;
  }
  if (subcommand == "vision") {
    args->name = "vision";
    VisionServeOptions& vision = args->vision;
    parser.AddCustomOption(
        "", "--depth-model", "NAME=DIR",
        "Depth Anything V2 snapshot (config.json + model.safetensors), NAME "
        "large | base | small; repeatable, the first is the default",
        "Model",
        [&vision](std::string_view, std::string_view value,
                  std::string* error) {
          const std::size_t equals = value.find('=');
          if (equals == std::string_view::npos || equals == 0 ||
              equals + 1 == value.size()) {
            *error = "--depth-model expects NAME=DIR";
            return false;
          }
          vision.depth.emplace_back(
              std::string(value.substr(0, equals)),
              std::filesystem::path(std::string(value.substr(equals + 1))));
          return true;
        });
    parser.AddCustomOption(
        "", "--find-model", "[NAME=]DIR",
        "Grounding DINO or MM-Grounding-DINO / LLMDet snapshot; repeatable, "
        "the first is the default (NAME default: grounding-dino)",
        "Model",
        [&vision](std::string_view, std::string_view value,
                  std::string* error) {
          const std::size_t equals = value.find('=');
          std::string name = equals == std::string_view::npos
                                 ? std::string("grounding-dino")
                                 : std::string(value.substr(0, equals));
          std::filesystem::path dir(std::string(
              equals == std::string_view::npos ? value
                                               : value.substr(equals + 1)));
          if (name.empty() || dir.empty()) {
            *error = "--find-model expects [NAME=]DIR";
            return false;
          }
          vision.find.emplace_back(std::move(name), std::move(dir));
          return true;
        });
    parser.AddOption("", "--segment-model", "DIR",
                     "SAM snapshot (facebook/sam-vit-huge)", "Model",
                     &vision.segment);
    parser.AddOption("", "--served-model-name", "NAME",
                     "Public API model ID (default: vision; the router "
                     "passes the section id)",
                     "Model", &args->name);
    return;
  }
  if (subcommand == "objekt") {
    args->name = "triposg";
    parser.AddOption("-m", "--model", "FILE",
                     "Converted TripoSG weights (triposg.safetensors from "
                     "tools/triposg/convert_hf_to_gufo.py)",
                     "Model", &args->model);
    parser.AddOption("", "--trellis2", "DIR",
                     "TRELLIS.2 weights directory (trellis2-*.safetensors from "
                     "tools/trellis2/convert_hf_to_gufo.py); served as model "
                     "\"trellis2\" next to (or instead of) TripoSG",
                     "Model", &args->trellis2_dir);
    parser.AddFlag("", "--trellis2-texture",
                   "Also load the TRELLIS.2 texture flow + decoder (vertex "
                   "colours, +3.3 GB)",
                   "Model", &args->trellis2_texture);
    parser.AddOption("", "--hi3d", "DIR",
                     "Hi3D v1.0 snapshot (hi3d-official/Hi3Dv1.0); served as model "
                     "\"hi3d\" (mesh refiner: request fields mesh or "
                     "source_job, image, resolution 512/1024/1536)",
                     "Model", &args->hi3d_dir);
    parser.AddOption("", "--hunyuan3d", "FILE",
                     "Converted Hunyuan3D-2.1 shape weights "
                     "(hunyuan3d-2.1-shape.safetensors from "
                     "tools/hunyuan3d/convert_to_gufo.py); served as model "
                     "\"hunyuan3d-2.1\" (untextured mesh, resolution "
                     "256/384/512)",
                     "Model", &args->hunyuan3d_file);
    parser.AddOption("", "--root", "DIR",
                     "Job storage (default: <temp>/gufo-objekt)", "Model",
                     &args->objekt_root);
    parser.AddOption("", "--served-model-name", "NAME",
                     "Public model ID (default: triposg; the router passes "
                     "the section id)",
                     "Model", &args->name);
    parser.AddOption("", "--ttl", "SECONDS",
                     "How long finished results stay (default: 86400)",
                     "Model", &args->objekt_ttl_seconds);
    return;
  }
  UpscaleServeOptions& options = args->upscale;
  parser.AddOption("", "--device", "npu|gpu|cpu",
                   "Where the network runs (default: npu)", "Model",
                   &options.device);
  parser.AddCustomOption(
      "-m", "--model", "[NAME=]FILE",
      "npu/cpu: Real-ESRGAN body ONNX with a fixed input size (e.g. "
      "realesr-animevideov3=body896q_h288_h3.onnx); gpu: converted "
      "safetensors (realesr-general-x4v3, realesr-general-wdn-x4v3, "
      "realesr-animevideov3; the variant comes from the file name) or a "
      "Kandinsky-ImageSR-2.0 bundle folder (x1/x2/x4, \"creativity\"). "
      "Repeatable; one name may have one file per frame width (npu/cpu) "
      "or per variant (gpu); the first name is the default. Without "
      "NAME: --served-model-name, else the file stem",
      "Model",
      [&options](std::string_view, std::string_view value,
                 std::string* error) {
        const std::size_t equals = value.find('=');
        std::filesystem::path path(std::string(
            equals == std::string_view::npos ? value
                                             : value.substr(equals + 1)));
        std::string name = equals == std::string_view::npos
                               ? std::string()
                               : std::string(value.substr(0, equals));
        if ((equals != std::string_view::npos && name.empty()) ||
            path.empty()) {
          *error = "--model expects [NAME=]FILE";
          return false;
        }
        options.models.push_back({std::move(name), std::move(path)});
        return true;
      });
  parser.AddOption("", "--served-model-name", "NAME",
                   "Public model ID of --model files given without NAME= "
                   "(the router passes the section id)",
                   "Model", &args->name);
  parser.AddOption("", "--onnxruntime", "DLL",
                   "onnxruntime.dll 1.23+ (default: Windows ML)", "Model",
                   &options.onnxruntime);
  parser.AddOption("", "--npu-ep", "DLL",
                   "onnxruntime_vitisai_ep.dll (default: from the Windows "
                   "ML execution provider catalog)",
                   "Model", &options.npu_ep);
  parser.AddOption("", "--npu-cache", "DIR",
                   "VitisAI compile cache (default: <model dir>/npu-cache)",
                   "Model", &options.npu_cache);
  parser.AddOption("", "--npu-config", "JSON",
                   "VitisAI config_file (e.g. vaiml_config.json)", "Model",
                   &options.npu_config);
  parser.AddOption("", "--threads", "N",
                   "CPU provider threads (default: ONNX Runtime's)", "Model",
                   &options.threads);
  parser.AddFlag("", "--fp32", "gpu: FP32 validation path", "Model",
                 &options.fp32);
}

bool ValidateMediaServeArgs(std::string_view subcommand, MediaServeArgs* args,
                            std::string* error) {
  if (subcommand == "music" || subcommand == "foley") {
    if (args->model.empty()) {
      *error = "--model <DIR> is required for " + std::string(subcommand) +
               " server";
      return false;
    }
    return true;
  }
  if (subcommand == "omni") {
    if (args->model.empty() || args->mmproj.empty()) {
      *error = "--model <PATH> and --mmproj <PATH> are required for omni "
               "server";
      return false;
    }
    if (args->context < 64U || args->max_tokens == 0U) {
      *error = "--context must be at least 64 and --max-tokens positive";
      return false;
    }
    return true;
  }
  if (subcommand == "isolate" || subcommand == "separate") {
    const bool separate = subcommand == "separate";
    if (args->model.empty()) {
      *error = separate ? "--model <FILE|DIR> (melband-roformer-vocals."
                          "safetensors) is required for separate server"
                        : "--model <FILE|DIR> (denoiser.safetensors) is "
                          "required for isolate server";
      return false;
    }
    std::error_code ec;
    if (std::filesystem::is_directory(args->model, ec))
      args->model /= separate ? "melband-roformer-vocals.safetensors"
                              : "denoiser.safetensors";
    if (!std::filesystem::is_regular_file(args->model, ec)) {
      *error = "--model file not found: " + args->model.string();
      return false;
    }
    if (args->isolate_device.empty()) {
#if defined(ENGINE_ENABLE_HIP)
      args->isolate_device = "gpu";
#else
      args->isolate_device = "cpu";
#endif
    }
    if (args->isolate_device != "gpu" && args->isolate_device != "cpu") {
      *error = "--device must be gpu or cpu";
      return false;
    }
    if (args->isolate_threads < 0 ||
        !(args->isolate_max_seconds >= 1.0 &&
          args->isolate_max_seconds <= 4.0 * 3600.0)) {
      *error = "--threads must be >= 0 and --max-seconds 1..14400";
      return false;
    }
    return true;
  }
  if (subcommand == "vision") {
    const VisionServeOptions& vision = args->vision;
    if (vision.depth.empty() && vision.find.empty() && vision.segment.empty()) {
      *error = "vision server needs --depth-model, --find-model or "
               "--segment-model";
      return false;
    }
    std::error_code ec;
    for (const auto& [name, dir] : vision.depth)
      if (!std::filesystem::is_regular_file(dir / "model.safetensors", ec)) {
        *error = "--depth-model " + name + ": no model.safetensors in " +
                 dir.string();
        return false;
      }
    for (const auto& [name, dir] : vision.find)
      if (!std::filesystem::is_regular_file(dir / "model.safetensors", ec)) {
        *error = "--find-model " + name + ": no model.safetensors in " +
                 dir.string();
        return false;
      }
    for (const auto& dir : {vision.segment})
      if (!dir.empty() &&
          !std::filesystem::is_regular_file(dir / "model.safetensors", ec)) {
        *error = "no model.safetensors in " + dir.string();
        return false;
      }
    return true;
  }
  if (subcommand == "objekt") {
    if (args->model.empty() && args->trellis2_dir.empty() &&
        args->hi3d_dir.empty() && args->hunyuan3d_file.empty()) {
      *error = "--model FILE (TripoSG), --trellis2 DIR, --hi3d DIR or "
               "--hunyuan3d FILE is required for objekt server";
      return false;
    }
    if (!args->model.empty()) {
      std::error_code ec;
      if (!std::filesystem::is_regular_file(args->model, ec)) {
        *error = "--model file not found: " + args->model.string();
        return false;
      }
    }
    return true;
  }
  UpscaleServeOptions& options = args->upscale;
  if (options.device != "npu" && options.device != "gpu" &&
      options.device != "cpu") {
    *error = "--device must be npu, gpu or cpu";
    return false;
  }
  if (options.models.empty()) {
    *error = "--model [NAME=]FILE is required for upscale server";
    return false;
  }
  for (UpscaleModelArg& m : options.models)
    if (m.name.empty())
      m.name = args->name.empty() ? m.path.stem().string() : args->name;
  for (const UpscaleModelArg& m : options.models) {
    std::error_code ec;
    // gpu: a Kandinsky-ImageSR-2.0 bundle folder is a model too.
    if (!std::filesystem::is_regular_file(m.path, ec) &&
        !(options.device == "gpu" &&
          models::kandinsky_sr::IsBundleFolder(m.path))) {
      *error = "--model file not found: " + m.path.string();
      return false;
    }
  }
  return true;
}

std::filesystem::path MediaServeArtifact(std::string_view subcommand,
                                         const MediaServeArgs& args) {
  if (subcommand == "vision")
    return !args.vision.depth.empty() ? args.vision.depth.front().second
           : !args.vision.find.empty() ? args.vision.find.front().second
                                       : args.vision.segment;
  if (subcommand == "upscale")
    return args.upscale.models.empty() ? std::filesystem::path()
                                       : args.upscale.models.front().path;
  if (subcommand == "objekt" && args.model.empty())
    return !args.trellis2_dir.empty() ? args.trellis2_dir
           : !args.hi3d_dir.empty()   ? args.hi3d_dir
                                      : args.hunyuan3d_file;
  return args.model;
}

std::shared_ptr<MediaService> LoadMediaService(std::string_view subcommand,
                                               const MediaServeArgs& args,
                                               std::string* details,
                                               std::string* error) {
#if defined(GUFO_HAVE_ACE_MUSIC)
  if (subcommand == "music" && IsAceMusicModelDir(args.model)) {
    auto music = std::make_shared<AceMusicService>(args.model, args.name);
    if (!music->ready()) {
      *error = "Error loading ACE Music: " + music->initialization_error();
      return nullptr;
    }
    *details = "model=" + music->model_id();
    return music;
  }
#endif
  if (subcommand == "music" &&
      (!args.yue2_vae.empty() || IsYue2ModelDir(args.model))) {
    const std::filesystem::path vae =
        args.yue2_vae.empty() ? args.model.parent_path() / "YuE2-Vae"
                              : args.yue2_vae;
    auto music = std::make_shared<Yue2MusicService>(args.model, vae, args.name);
    if (!music->ready()) {
      *error = "Error loading YuE2: " + music->initialization_error();
      return nullptr;
    }
    *details = "model=" + music->model_id() + " vae=" + vae.string();
    return music;
  }
  if (subcommand == "music") {
    MusicServiceOptions options;
    options.model_root = args.model;
    options.model_id = args.name;
    options.dit = args.music_dit;
    options.lm = args.music_lm;
    options.variant = args.music_variant;
    auto music = std::make_shared<MusicService>(options);
    if (!music->ready()) {
      *error = "Error loading ACE-Step: " + music->initialization_error();
      return nullptr;
    }
    *details = "model=" + music->model_id() + " variant=" + music->variant();
    return music;
  }
  if (subcommand == "foley") {
    auto foley = std::make_shared<FoleyService>(args.model, args.name);
    if (!foley->ready()) {
      *error = "Error loading MMAudio: " + foley->initialization_error();
      return nullptr;
    }
    *details = "model=" + args.name;
    return foley;
  }
  if (subcommand == "omni") {
#if defined(GUFO_HAVE_QWEN3_OMNI)
    std::string load_error;
    std::shared_ptr<models::qwen3_omni::Captioner> captioner =
        models::qwen3_omni::Captioner::Create(
            {.model = args.model.string(),
             .mmproj = args.mmproj.string(),
             .backend = "gpu",
             .context = args.context,
             .threads = 0},
            &load_error);
    if (captioner == nullptr) {
      *error = "Error loading Qwen3-Omni captioner: " + load_error;
      return nullptr;
    }
    auto omni = std::make_shared<OmniService>(OmniServiceOptions{
        .model_id = args.name,
        .context_tokens = args.context,
        .max_tokens = args.max_tokens,
        .runner =
            [captioner](const models::qwen3_omni::CaptionRequest& request,
                        const models::qwen3_omni::CancellationCheck& cancelled,
                        models::qwen3_omni::CaptionResult* result,
                        std::string* failure) {
              return captioner->Caption(request, cancelled, result, failure);
            },
    });
    *details = "model=" + args.name +
               " sessions=1 context_tokens=" + std::to_string(args.context);
    return std::make_shared<OmniMediaService>(std::move(omni));
#else
    *error = "this gufo build has no Qwen3-Omni support (needs HIP)";
    return nullptr;
#endif
  }
  if (subcommand == "isolate") {
    std::string load_error;
    std::shared_ptr<models::voice_isolator::Isolator> isolator =
        models::voice_isolator::Isolator::Load(
            args.model,
            {.device = args.isolate_device, .threads = args.isolate_threads},
            &load_error);
    if (isolator == nullptr) {
      *error = "Error loading the voice isolator (" + args.isolate_device +
               "): " + load_error;
      return nullptr;
    }
    IsolateServiceOptions options;
    options.model_id = args.name;
    options.device = isolator->device();
    options.details = isolator->details();
    options.max_seconds = args.isolate_max_seconds;
    options.runner = [isolator](const std::vector<float>& audio,
                                std::vector<float>* voice,
                                const std::function<bool(double)>& progress,
                                std::string* failure) {
      return isolator->Isolate(audio.data(), audio.size(), voice, failure,
                               progress);
    };
    *details = "model=" + args.name + " device=" + isolator->device() +
               " runtime=\"" + LogQuoted(isolator->details()) + "\"";
    return std::make_shared<IsolateService>(std::move(options));
  }
  if (subcommand == "separate") {
    std::string load_error;
    std::shared_ptr<models::music_separator::Separator> separator =
        models::music_separator::Separator::Load(
            args.model,
            {.device = args.isolate_device, .threads = args.isolate_threads},
            &load_error);
    if (separator == nullptr) {
      *error = "Error loading the music separator (" + args.isolate_device +
               "): " + load_error;
      return nullptr;
    }
    const models::music_separator::Config& c = separator->config();
    SeparateServiceOptions options;
    options.model_id = args.name;
    options.device = separator->device();
    options.details = separator->details();
    options.max_seconds = args.isolate_max_seconds;
    options.sample_rate = c.sample_rate;
    options.channels = c.channels();
    options.targets = {c.target};
    if (c.num_stems != 1) {
      *error = "the music separator serves one-target checkpoints only";
      return nullptr;
    }
    options.other = c.other;
    options.runner = [separator](const std::vector<float>& audio,
                                 std::size_t frames, std::vector<float>* stems,
                                 const std::function<bool(double)>& progress,
                                 std::string* failure) {
      return separator->Separate(audio.data(), frames, stems, failure,
                                 progress);
    };
    *details = "model=" + args.name + " device=" + separator->device() +
               " runtime=\"" + LogQuoted(separator->details()) + "\"";
    return std::make_shared<SeparateService>(std::move(options));
  }
  if (subcommand == "vision") {
    VisionBackends backends;
    if (!BuildVisionBackends(args.vision, &backends, error))
      return nullptr;
    *details = "model=" + args.name + " depth=" +
               std::to_string(args.vision.depth.size()) +
               " find=" + std::to_string(args.vision.find.size()) +
               " segment=" + (args.vision.segment.empty() ? "no" : "yes");
    return std::make_shared<VisionModelService>(args.name, std::move(backends));
  }
  if (subcommand == "objekt") {
    std::string load_error;
    std::string name = args.name;
    std::shared_ptr<triposg::ObjektRunner> runner;
    std::map<std::string, std::shared_ptr<triposg::ObjektRunner>> runners;
    if (!args.model.empty()) {
      runner = triposg::CreateObjektRunner(args.model, &load_error);
      if (runner == nullptr) {
        *error = "Error loading TripoSG: " + load_error;
        return nullptr;
      }
    }
    if (!args.trellis2_dir.empty()) {
      std::shared_ptr<triposg::ObjektRunner> t2 = trellis2::CreateObjektRunner(
          args.trellis2_dir, args.trellis2_texture, &load_error);
      if (t2 == nullptr) {
        *error = "Error loading TRELLIS.2: " + load_error;
        return nullptr;
      }
      runners["trellis2"] = t2;
      if (runner == nullptr) {
        runner = t2;
        if (name == "triposg") name = "trellis2";
      }
    }
    if (!args.hi3d_dir.empty()) {
      std::shared_ptr<triposg::ObjektRunner> h3 =
          hi3d::CreateObjektRunner(args.hi3d_dir, &load_error);
      if (h3 == nullptr) {
        *error = "Error loading Hi3D: " + load_error;
        return nullptr;
      }
      runners["hi3d"] = h3;
      if (runner == nullptr) {
        runner = h3;
        if (name == "triposg") name = "hi3d";
      }
    }
    if (!args.hunyuan3d_file.empty()) {
      std::shared_ptr<triposg::ObjektRunner> hy =
          hunyuan3d::CreateObjektRunner(args.hunyuan3d_file, &load_error);
      if (hy == nullptr) {
        *error = "Error loading Hunyuan3D-2.1: " + load_error;
        return nullptr;
      }
      runners[hunyuan3d::kModelId] = hy;
      if (runner == nullptr) {
        runner = hy;
        if (name == "triposg") name = hunyuan3d::kModelId;
      }
    }
    auto objekt = std::make_shared<ObjektService>(ObjektServiceOptions{
        .runner = runner,
        .runners = runners,
        .model_id = name,
        .storage_root = args.objekt_root,
        .queue_capacity = 1,
        .artifact_ttl = std::chrono::seconds(
            static_cast<std::chrono::seconds::rep>(args.objekt_ttl_seconds)),
    });
    if (!objekt->ready()) {
      *error = "Error enabling the 3D service: " +
               objekt->initialization_error();
      return nullptr;
    }
    *details = "model=" + objekt->model_id() +
               " weights_mib=" + std::to_string(objekt->weight_bytes() >> 20);
    return objekt;
  }
  std::string engine_error;
  std::unique_ptr<UpscaleEngine> engine =
      CreateUpscaleEngine(args.upscale, &engine_error);
  if (engine == nullptr) {
    *error = "Error loading the upscaler (" + args.upscale.device +
             "): " + engine_error;
    return nullptr;
  }
  const std::string runtime = engine->runtime;
  auto upscale = std::make_shared<UpscaleService>(std::move(engine));
  *details = "model=" + upscale->model_id() + " device=" +
             args.upscale.device + " runtime=\"" + runtime + "\"";
  return upscale;
}

void AddVideoPostProcessOptions(cli::ArgParser& parser,
                                VideoPostProcessArgs* args) {
  parser.AddOption("", "--rife-model", "SAFETENSORS",
                   "RIFE 4.7 weights; enables \"gufo\":{\"interpolate\":N or "
                   "{\"fps\":N}} and source_video jobs",
                   "Model", &args->rife_model);
  parser.AddCustomOption(
      "", "--upscale-model", "[NAME=]SAFETENSORS",
      "Real-ESRGAN SRVGGNetCompact weights (converted); enables "
      "\"gufo\":{\"upscale\":{\"width\",\"height\",\"fit\",\"model\"}}; "
      "NAME defaults to the file stem; repeatable, the first is the "
      "default",
      "Model",
      [args](std::string_view, std::string_view value, std::string* error) {
        const std::size_t equals = value.find('=');
        std::filesystem::path path(std::string(
            equals == std::string_view::npos ? value
                                             : value.substr(equals + 1)));
        std::string name = equals == std::string_view::npos
                               ? path.stem().string()
                               : std::string(value.substr(0, equals));
        if (name.empty() || path.empty()) {
          *error = "--upscale-model expects [NAME=]SAFETENSORS";
          return false;
        }
        for (const auto& [known, unused] : args->upscale_models) {
          if (known == name) {
            *error = "--upscale-model name '" + name + "' is repeated";
            return false;
          }
        }
        args->upscale_models.emplace_back(std::move(name), std::move(path));
        return true;
      });
}

bool BuildVideoPostProcessors(const VideoPostProcessArgs& args,
                              VideoPostProcessors* tools,
                              std::string* error) {
  std::error_code ec;
  if (!args.rife_model.empty() &&
      !std::filesystem::is_regular_file(args.rife_model, ec)) {
    *error = "--rife-model file not found: " + args.rife_model.string();
    return false;
  }
  for (const auto& [name, path] : args.upscale_models) {
    if (!std::filesystem::is_regular_file(path, ec)) {
      *error = "--upscale-model file not found: " + path.string();
      return false;
    }
  }
  *tools = {};
  if (!args.rife_model.empty()) {
    tools->interpolator =
        [weights = args.rife_model](
            const std::filesystem::path& input,
            const std::filesystem::path& output,
            const VideoInterpolation& spec,
            const ext::CancellationCheck& cancelled,
            ext::VideoProgress progress, void* opaque, std::string* message) {
          return RunRifeInterpolation(weights, input, output, spec, cancelled,
                                      progress, opaque, message);
        };
  }
  if (!args.upscale_models.empty()) {
    for (const auto& [name, path] : args.upscale_models)
      tools->upscale_models.push_back(name);
    tools->upscaler =
        [models = args.upscale_models](
            const std::filesystem::path& input,
            const std::filesystem::path& output, const VideoUpscale& spec,
            const ext::CancellationCheck& cancelled,
            ext::VideoProgress progress, void* opaque, std::string* message) {
          std::filesystem::path weights = models.front().second;
          for (const auto& [name, path] : models)
            if (name == spec.model)
              weights = path;
          return RunRealEsrganUpscale(weights, input, output, spec, cancelled,
                                      progress, opaque, message);
        };
  }
  return true;
}

}  // namespace gufo::server
