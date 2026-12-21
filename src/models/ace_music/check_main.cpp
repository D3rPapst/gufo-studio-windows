// gufo-ace-music: stage checks and songs for ACE Music V1 Flash.
//   gufo-ace-music song --models DIR --caption TEXT [--lyrics-file F]
//       [--duration S] [--seed N] [--steps N] [--depth D] --out song.wav
//       [--json stats.json] [--codes-out codes.npy] [--latent-out l.npy]
//   gufo-ace-music tokens --models DIR --which lm|dit --text-file F --out ids.npy
//   gufo-ace-music lm --models DIR --ids ids.npy [--depth D] [--last K] --out logits.npy
//       (logits of the last K positions, fed as prefix + one token at a time)
//   gufo-ace-music text --models DIR --prompt-ids p.npy --lyric-ids l.npy
//       --out-prompt p.npy --out-lyric l.npy
//   gufo-ace-music velocity --models DIR --prompt-ids p.npy --lyric-ids l.npy
//       --codes c.npy --mask m.npy --value v.npy --time T --out v.npy
//   gufo-ace-music dit --models DIR --prompt-ids p.npy --lyric-ids l.npy
//       --codes c.npy --seed N [--steps N] --out latent.npy
//   gufo-ace-music decode --models DIR --latent l.npy --out pcm.npy [--wav w.wav]
// Written with AI assistance (Claude Code).
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "src/models/ace_music/pipeline.hpp"

namespace am = gufo::models::ace_music;

namespace {

std::map<std::string, std::string> g_args;
std::string Arg(const char* k, const char* d = "") {
  const auto f = g_args.find(k);
  return f == g_args.end() ? d : f->second;
}

template <typename T>
bool ReadNpy(const std::string& path, std::vector<T>* out, std::vector<long>* shape = nullptr) {
  std::ifstream in(path, std::ios::binary);
  char magic[8];
  if (!in.read(magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0) return false;
  std::uint32_t hlen = 0;
  if (magic[6] == 1) {
    std::uint16_t h;
    in.read(reinterpret_cast<char*>(&h), 2);
    hlen = h;
  } else {
    in.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string header(hlen, ' ');
  in.read(header.data(), hlen);
  const bool f4 = header.find("<f4") != std::string::npos;
  const bool i4 = header.find("<i4") != std::string::npos;
  const bool i8 = header.find("<i8") != std::string::npos;
  std::vector<long> dims;
  const auto a = header.find('('), b = header.find(')');
  std::stringstream ss(header.substr(a + 1, b - a - 1));
  std::string tok;
  long count = 1;
  while (std::getline(ss, tok, ','))
    if (tok.find_first_of("0123456789") != std::string::npos) {
      dims.push_back(std::stol(tok));
      count *= dims.back();
    }
  if (shape) *shape = dims;
  out->resize(count);
  if (f4 || i4) {
    std::vector<std::uint32_t> raw(count);
    in.read(reinterpret_cast<char*>(raw.data()), count * 4);
    for (long i = 0; i < count; ++i) {
      if (f4) {
        float v;
        std::memcpy(&v, &raw[i], 4);
        (*out)[i] = static_cast<T>(v);
      } else {
        (*out)[i] = static_cast<T>(static_cast<std::int32_t>(raw[i]));
      }
    }
  } else if (i8) {
    std::vector<std::int64_t> raw(count);
    in.read(reinterpret_cast<char*>(raw.data()), count * 8);
    for (long i = 0; i < count; ++i) (*out)[i] = static_cast<T>(raw[i]);
  } else {
    return false;
  }
  return static_cast<bool>(in);
}

bool WriteNpy(const std::string& path, const void* data, const char* type,
              std::size_t elem, const std::vector<long>& shape) {
  std::string dims;
  std::size_t count = 1;
  for (long d : shape) {
    dims += std::to_string(d) + ",";
    count *= d;
  }
  if (shape.size() > 1) dims.pop_back();
  std::string header = "{'descr': '" + std::string(type) + "', 'fortran_order': False, 'shape': (" + dims + "), }";
  while ((10 + header.size() + 1) % 64) header.push_back(' ');
  header.push_back('\n');
  std::ofstream out(path, std::ios::binary);
  out.write("\x93NUMPY\x01\x00", 8);
  const std::uint16_t h = static_cast<std::uint16_t>(header.size());
  out.write(reinterpret_cast<const char*>(&h), 2);
  out << header;
  out.write(static_cast<const char*>(data), count * elem);
  return static_cast<bool>(out);
}

bool WriteWav(const std::string& path, const std::vector<float>& pcm) {
  std::vector<std::int16_t> s(pcm.size());
  for (std::size_t i = 0; i < pcm.size(); ++i) {
    const float v = std::max(-1.0f, std::min(1.0f, pcm[i]));
    s[i] = static_cast<std::int16_t>(std::lrint(v * 32767.0f));
  }
  std::ofstream out(path, std::ios::binary);
  const std::uint32_t data = static_cast<std::uint32_t>(s.size() * 2), rate = 48000;
  auto u32 = [&](std::uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto u16 = [&](std::uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
  out.write("RIFF", 4);
  u32(36 + data);
  out.write("WAVEfmt ", 8);
  u32(16);
  u16(1);
  u16(2);
  u32(rate);
  u32(rate * 4);
  u16(4);
  u16(16);
  out.write("data", 4);
  u32(data);
  out.write(reinterpret_cast<const char*>(s.data()), data);
  return static_cast<bool>(out);
}

std::string ReadText(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

std::vector<std::uint32_t> U32(const std::vector<int>& v) { return {v.begin(), v.end()}; }

int Fail(const std::string& e) {
  std::fprintf(stderr, "error: %s\n", e.c_str());
  return 1;
}

std::string JsonEscape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (c == '\n') o += "\\n";
    else if (static_cast<unsigned char>(c) < 0x20) o += ' ';
    else o += c;
  }
  return o;
}

double g_used0 = 0;
double UsedGb() {
  std::size_t free = 0, total = 0;
  (void)hipMemGetInfo(&free, &total);
  return static_cast<double>(total - free) / (1 << 30);
}
// GPU memory in use now minus at start (other processes included).
double PeakGb() { return UsedGb() - g_used0; }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return Fail("usage: gufo-ace-music <song|tokens|lm|text|velocity|dit|decode> --models DIR ...");
  const std::string cmd = argv[1];
  for (int i = 2; i + 1 < argc; i += 2) g_args[argv[i] + 2] = argv[i + 1];
  const std::filesystem::path models = Arg("models");
  g_used0 = UsedGb();
  std::string error;
  using Clock = std::chrono::steady_clock;
  const auto t_start = Clock::now();
  auto seconds = [&](Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); };

  if (cmd == "tokens") {
    am::Tokenizer tok(Arg("which") == "lm" ? models / "lm" / "tokenizer.json"
                                           : models / "dit" / "tokenizer" / "tokenizer.json",
                      Arg("which") == "lm" ? 248077 : 300000);
    const auto ids = tok.Encode(ReadText(Arg("text-file")));
    std::vector<std::int32_t> v(ids.begin(), ids.end());
    return WriteNpy(Arg("out"), v.data(), "<i4", 4, {static_cast<long>(v.size())}) ? 0 : 1;
  }

  hipStream_t stream{};
  (void)hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
  am::Gemm gemm;
  if (!gemm.Init(stream, &error)) return Fail(error);

  if (cmd == "decode") {
    am::AudioDecoder dec;
    if (!dec.Load(models / "decoder", stream, &gemm, &error)) return Fail(error);
    std::vector<float> latent, pcm;
    if (!ReadNpy(Arg("latent"), &latent)) return Fail("cannot read latent");
    const int repeat = std::stoi(Arg("repeat", "1"));
    for (int i = 0; i < repeat; ++i) {
      const auto t = Clock::now();
      if (!dec.Decode(latent, &pcm, &error)) return Fail(error);
      std::printf("decode: %zu frames -> %zu samples in %.2f s (istft so far %.2f s), GPU in use %.2f GB\n",
                  latent.size() / 128, pcm.size() / 2, seconds(t), dec.istft_seconds, PeakGb());
    }
    WriteNpy(Arg("out"), pcm.data(), "<f4", 4, {static_cast<long>(pcm.size() / 2), 2});
    if (!Arg("wav").empty()) WriteWav(Arg("wav"), pcm);
    return 0;
  }
  if (cmd == "lm") {
    am::LanguageModel lm;
    if (!lm.Load(models / "lm", std::stoi(Arg("depth", "2")), 4096, stream, &gemm, &error)) return Fail(error);
    std::vector<int> ids;
    if (!ReadNpy(Arg("ids"), &ids)) return Fail("cannot read ids");
    const int last = std::stoi(Arg("last", "1"));
    std::vector<float> all, logits;
    const std::vector<int> prefix(ids.begin(), ids.end() - (last - 1));
    const auto t = Clock::now();
    if (!lm.Feed(U32(prefix), 0, lm.vocab(), &logits, &error)) return Fail(error);
    const double prefill = seconds(t);
    all = logits;
    const auto t2 = Clock::now();
    for (int k = static_cast<int>(prefix.size()); k < static_cast<int>(ids.size()); ++k) {
      if (!lm.Feed({static_cast<std::uint32_t>(ids[k])}, 0, lm.vocab(), &logits, &error)) return Fail(error);
      all.insert(all.end(), logits.begin(), logits.end());
    }
    std::printf("lm: prefill %zu tokens %.3f s, %d steps %.3f s, GPU in use %.2f GB\n", prefix.size(), prefill,
                last - 1, seconds(t2), PeakGb());
    return WriteNpy(Arg("out"), all.data(), "<f4", 4, {last, lm.vocab()}) ? 0 : 1;
  }
  am::Dit dit;
  if (cmd == "text" || cmd == "velocity" || cmd == "dit") {
    if (!dit.Load(models / "dit", stream, &gemm, &error)) return Fail(error);
    std::vector<int> p, l;
    if (!ReadNpy(Arg("prompt-ids"), &p) || !ReadNpy(Arg("lyric-ids"), &l)) return Fail("cannot read text ids");
    const auto t = Clock::now();
    if (!dit.Encode(U32(p), U32(l), &error)) return Fail(error);
    std::printf("text: %zu + %zu tokens in %.3f s\n", p.size(), l.size(), seconds(t));
    if (cmd == "text") {
      std::vector<float> pe, le;
      if (!dit.DownloadText(&pe, &le, &error)) return Fail(error);
      WriteNpy(Arg("out-prompt"), pe.data(), "<f4", 4, {static_cast<long>(p.size()), 1024});
      WriteNpy(Arg("out-lyric"), le.data(), "<f4", 4, {static_cast<long>(l.size()), 1024});
      return 0;
    }
    std::vector<int> codes;
    if (!ReadNpy(Arg("codes"), &codes)) return Fail("cannot read codes");
    if (cmd == "velocity") {
      std::vector<int> mask;
      std::vector<float> value, vel;
      if (!ReadNpy(Arg("mask"), &mask) || !ReadNpy(Arg("value"), &value)) return Fail("cannot read mask/value");
      const auto t2 = Clock::now();
      if (!dit.Velocity(codes, mask, value, std::stof(Arg("time", "1")), &vel, &error)) return Fail(error);
      // Second call: steady-state time of one evaluation.
      const auto t3 = Clock::now();
      if (!dit.Velocity(codes, mask, value, std::stof(Arg("time", "1")), &vel, &error)) return Fail(error);
      std::printf("velocity: %zu frames, first %.3f s, second %.3f s, GPU in use %.2f GB\n", codes.size(),
                  std::chrono::duration<double>(t3 - t2).count(), seconds(t3), PeakGb());
      return WriteNpy(Arg("out"), vel.data(), "<f4", 4, {static_cast<long>(codes.size()), 128}) ? 0 : 1;
    }
    std::vector<float> latent;
    const auto t2 = Clock::now();
    if (!dit.Generate(codes, std::stoull(Arg("seed", "42")), std::stoi(Arg("steps", "16")),
                      Arg("sampler", "midpoint"), &latent, &error))
      return Fail(error);
    std::printf("dit: %zu frames, %d evaluations in %.2f s, GPU in use %.2f GB\n", codes.size(), dit.evaluations(),
                seconds(t2), PeakGb());
    return WriteNpy(Arg("out"), latent.data(), "<f4", 4, {static_cast<long>(codes.size()), 128}) ? 0 : 1;
  }
  if (cmd == "song") {
    am::SongPipeline pipe;
    am::PipelineOptions o;
    o.loop_depth = std::stoi(Arg("depth", "2"));
    const auto tl = Clock::now();
    if (!pipe.Load(models, o, &error)) return Fail(error);
    const double load = seconds(tl);
    am::SongRequest req;
    req.caption = Arg("caption");
    if (!Arg("lyrics-file").empty()) req.lyrics = ReadText(Arg("lyrics-file"));
    req.duration = std::stod(Arg("duration", "0"));
    req.seed = std::stoull(Arg("seed", "42"));
    req.steps = std::stoi(Arg("steps", "16"));
    req.language = Arg("language");
    am::SongResult r;
    const auto t = Clock::now();
    if (!pipe.Generate(req, &r, [](const std::string& phase, double f) {
          std::fprintf(stderr, "[%s %.0f%%]\n", phase.c_str(), f * 100);
        }, nullptr, &error))
      return Fail(error);
    const double total = seconds(t);
    WriteWav(Arg("out"), r.pcm);
    if (!Arg("codes-out").empty())
      WriteNpy(Arg("codes-out"), r.codes.data(), "<i4", 4, {static_cast<long>(r.codes.size())});
    std::ostringstream js;
    js << "{\"load_s\":" << load << ",\"total_s\":" << total << ",\"plan_s\":" << r.plan_seconds
       << ",\"music_s\":" << r.music_seconds << ",\"dit_s\":" << r.dit_seconds << ",\"decode_s\":" << r.decode_seconds
       << ",\"codes\":" << r.codes.size() << ",\"audio_s\":" << r.pcm.size() / 2 / 48000.0
       << ",\"plan_tokens\":" << r.plan_tokens << ",\"prompt_tokens\":" << r.prompt_tokens
       << ",\"music_tok_per_s\":" << r.codes.size() / std::max(1e-9, r.music_seconds)
       << ",\"gpu_gb\":" << PeakGb() << ",\"language\":\"" << r.language << "\",\"plan\":\"" << JsonEscape(r.plan)
       << "\"}";
    std::printf("%s\n", js.str().c_str());
    if (!Arg("json").empty()) std::ofstream(Arg("json")) << js.str();
    (void)t_start;
    return 0;
  }
  return Fail("unknown command " + cmd);
}
