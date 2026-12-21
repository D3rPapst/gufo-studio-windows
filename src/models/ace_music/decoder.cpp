// Written with AI assistance (Claude Code). The decoder layout and the
// rewriting of the transposed convolutions follow the official C++ backend
// (src/cpp/src/audio-decoder.h, src/cpp/convert/convert_audio_decoder.py,
// Apache-2.0).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <fstream>
#include <thread>

#include <gufo/ext/json.hpp>

#include "src/models/ace_music/kernels.hpp"
#include "src/models/ace_music/model.hpp"
#include "src/models/ace_step/kernels.hpp"

namespace gufo::models::ace_music {
namespace {

constexpr std::size_t kPatchBytes = 256U << 20U;
const int kStrides[8][2] = {{1, 1}, {2, 2}, {2, 2}, {1, 2}, {1, 2}, {1, 4}, {1, 2}, {1, 2}};

std::uint16_t Half(float f) {
  // Host FP32 -> FP16 (round to nearest even), clamped to the FP16 range.
  f = std::clamp(f, -65504.0f, 65504.0f);
  std::uint32_t x;
  std::memcpy(&x, &f, 4);
  const std::uint32_t sign = (x >> 16) & 0x8000U;
  int exp = static_cast<int>((x >> 23) & 0xff) - 127 + 15;
  std::uint32_t mant = x & 0x7fffffU;
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mant |= 0x800000U;
    const int shift = 14 - exp;
    std::uint32_t h = mant >> shift;
    const std::uint32_t rem = mant & ((1U << shift) - 1), halfway = 1U << (shift - 1);
    if (rem > halfway || (rem == halfway && (h & 1))) ++h;
    return static_cast<std::uint16_t>(sign | h);
  }
  std::uint32_t h = (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
  const std::uint32_t rem = mant & 0x1fffU;
  if (rem > 0x1000U || (rem == 0x1000U && (h & 1))) ++h;
  return static_cast<std::uint16_t>(sign | h);
}

bool UploadHalf(const std::vector<float>& v, DeviceBuffer& b, std::string* error) {
  std::vector<std::uint16_t> h(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) h[i] = Half(v[i]);
  if (!b.Allocate(h.size() * 2, error)) return false;
  return ace_step::Check(hipMemcpy(b.get(), h.data(), h.size() * 2, hipMemcpyHostToDevice),
                         "decoder upload", error);
}

struct Taps {
  int slot;
  std::vector<int> index;
};
std::vector<Taps> AxisTaps(int stride) {
  if (stride == 1) return {{0, {2, 1, 0}}};
  const int pad = stride / 2;
  std::vector<Taps> r;
  for (int phase = 0; phase < stride; ++phase) {
    Taps t;
    t.slot = (phase + pad) % stride;
    t.index = phase < pad ? std::vector<int>{phase + pad + stride, phase + pad}
                          : std::vector<int>{phase + pad, phase + pad - stride};
    r.push_back(t);
  }
  return r;
}

// One centred inverse STFT (periodic Hann, Nyquist bin zero) of `frames`
// frames: real/imag [frames][bins]; `samples` outputs to out[i * stride].
void Istft(int n, int hop, const float* re, const float* im, int frames,
           int samples, float* out, int stride) {
  const int bins = n / 2;
  const double pi = std::acos(-1.0);
  static thread_local std::vector<double> window;
  static thread_local std::vector<std::complex<double>> twiddle;
  static thread_local std::vector<int> rev;
  if (static_cast<int>(window.size()) != n) {
    window.resize(n);
    twiddle.resize(n / 2);
    rev.resize(n);
    for (int i = 0; i < n; ++i) window[i] = 0.5 - 0.5 * std::cos(2.0 * pi * i / n);
    for (int k = 0; k < n / 2; ++k) twiddle[k] = std::polar(1.0, 2.0 * pi * k / n);
    int bits = 0;
    while ((1 << bits) < n) ++bits;
    for (int i = 0; i < n; ++i) {
      int r = 0;
      for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
      rev[i] = r;
    }
  }
  std::vector<double> sum(static_cast<std::size_t>(n) + static_cast<std::size_t>(hop) * (frames - 1), 0.0);
  std::vector<double> env(sum.size(), 0.0);
  std::vector<std::complex<double>> x(n);
  for (int t = 0; t < frames; ++t) {
    const float* r = re + static_cast<std::size_t>(t) * bins;
    const float* m = im + static_cast<std::size_t>(t) * bins;
    x[0] = {r[0], 0.0};
    x[bins] = 0.0;
    for (int k = 1; k < bins; ++k) {
      x[k] = {r[k], m[k]};
      x[n - k] = std::conj(x[k]);
    }
    for (int i = 0; i < n; ++i)
      if (i < rev[i]) std::swap(x[i], x[rev[i]]);
    for (int half = 1; half < n; half *= 2) {
      const int step = n / (2 * half);
      for (int start = 0; start < n; start += 2 * half)
        for (int k = 0; k < half; ++k) {
          const auto odd = x[start + k + half] * twiddle[k * step];
          x[start + k + half] = x[start + k] - odd;
          x[start + k] = x[start + k] + odd;
        }
    }
    double* target = sum.data() + static_cast<std::size_t>(t) * hop;
    double* weight = env.data() + static_cast<std::size_t>(t) * hop;
    for (int i = 0; i < n; ++i) {
      target[i] += x[i].real() / n * window[i];
      weight[i] += window[i] * window[i];
    }
  }
  for (int i = 0; i < samples; ++i)
    out[static_cast<std::size_t>(i) * stride] =
        static_cast<float>(sum[n / 2 + i] / env[n / 2 + i]);
}

}  // namespace

bool AudioDecoder::Load(const std::filesystem::path& dir, hipStream_t stream,
                        Gemm* gemm, std::string* error) {
  stream_ = stream;
  gemm_ = gemm;
  {
    std::ifstream in(dir / "config.json", std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    if (text.empty()) return ace_step::Fail(error, "missing decoder/config.json");
    const auto cfg = json::parse(text);
    auto get = [&](const char* k, int d) {
      const auto* v = cfg.find(k);
      return v && v->is_number() ? static_cast<int>(v->as_double()) : d;
    };
    width_ = get("width", 128);
    latent_ = get("latent_channels", 128);
    fft_ = get("fft_size", 4096);
    hop_ = get("hop_size", 480);
    samples_per_latent_ = get("samples_per_latent", 1920);
    chunk_ = get("chunk_frames", 128);
    overlap_ = get("chunk_overlap", 32);
  }
  SafetensorsFile f;
  if (!f.Open(dir / "weights.safetensors", stream, error)) return false;
  std::vector<float> v;
  auto rd = [&](const std::string& name, std::size_t n) {
    if (!f.ReadHost(name, n, &v, error)) {
      if (error && error->empty()) *error = "missing decoder tensor " + name;
      return false;
    }
    return true;
  };
  auto f32 = [&](const std::string& name, std::size_t n, DeviceBuffer& b) {
    return rd(name, n) && UploadF32(v, b, error);
  };
  auto f16 = [&](const std::string& name, std::size_t n, DeviceBuffer& b) {
    return rd(name, n) && UploadHalf(v, b, error);
  };
  const int C0 = width_, mid = 64 * C0;
  if (!f32("bottleneck_block.act.alpha", latent_, act_a_) ||
      !f32("bottleneck_block.act.inverse_beta", latent_, act_ib_) ||
      !f32("bottleneck_block.act2.alpha", mid, act2_a_) ||
      !f32("bottleneck_block.act2.inverse_beta", mid, act2_ib_) ||
      !f16("bottleneck_block.conv1.weight", static_cast<std::size_t>(mid) * latent_, c1_w_) ||
      !f32("bottleneck_block.conv1.bias", mid, c1_b_) ||
      !f16("bottleneck_block.conv2.weight", static_cast<std::size_t>(mid) * mid, c2_w_) ||
      !f32("bottleneck_block.conv2.bias", mid, c2_b_) ||
      !f16("bottleneck_block.shortcut.weight", static_cast<std::size_t>(mid) * latent_, sc_w_) ||
      !f32("bottleneck_block.shortcut.bias", mid, sc_b_) ||
      !f32("output_conv.weight", 2 * 49 * C0, out_w_) ||
      !f32("output_conv.bias", 2, out_b_))
    return false;
  // (in, out) channel multipliers of the pre-split block and the stream.
  const int mult[8][2] = {{8, 16}, {8, 8}, {8, 4}, {4, 4}, {4, 4}, {4, 2}, {2, 2}, {2, 1}};
  const int freq_in[8] = {8, 8, 16, 32, 64, 128, 512, 1024};
  for (int i = 0; i < 8; ++i) {
    Block& b = blocks_[i];
    const std::string p = i == 0 ? "pre_split_block" : "decoder_stream." + std::to_string(i - 1);
    b.in = mult[i][0] * C0;
    b.out = mult[i][1] * C0;
    b.st = kStrides[i][0];
    b.sf = kStrides[i][1];
    b.taps_t = b.st == 1 ? 3 : 2;
    b.taps_f = b.sf == 1 ? 3 : 2;
    if (!f32(p + ".act.alpha", freq_in[i], b.alpha) ||
        !f32(p + ".act.inverse_beta", freq_in[i], b.inverse_beta) ||
        !f16(p + ".conv1.weight", static_cast<std::size_t>(b.out) * 9 * b.in, b.conv1_w) ||
        !f32(p + ".conv1.bias", b.out, b.conv1_b) ||
        !f16(p + ".projection.weight", static_cast<std::size_t>(b.out) * b.in, b.proj_w))
      return false;
    std::vector<float> bias, pbias;
    if (!rd(p + ".transposed_conv.bias", b.out)) return false;
    bias = v;
    if (!rd(p + ".projection.bias", b.out)) return false;
    pbias = v;
    for (int c = 0; c < b.out; ++c) bias[c] += pbias[c];
    if (!UploadF32(bias, b.up_b, error)) return false;
    // Transposed convolution (out, kt, kf, out) -> plain convolution with one
    // output channel per phase: [out * phases][taps_t][taps_f][out].
    const int kt = b.st == 1 ? 3 : 2 * b.st, kf = b.sf == 1 ? 3 : 2 * b.sf;
    if (!rd(p + ".transposed_conv.weight", static_cast<std::size_t>(b.out) * kt * kf * b.out))
      return false;
    const auto ttaps = AxisTaps(b.st), ftaps = AxisTaps(b.sf);
    const int nt = static_cast<int>(ttaps[0].index.size()), nf = static_cast<int>(ftaps[0].index.size());
    const std::size_t rows = static_cast<std::size_t>(b.out) * b.st * b.sf;
    std::vector<float> k(rows * nt * nf * b.out);
    for (const auto& tt : ttaps)
      for (const auto& ft : ftaps)
        for (int c = 0; c < b.out; ++c) {
          const std::size_t row = ft.slot + static_cast<std::size_t>(b.sf) * (tt.slot + b.st * c);
          for (int a = 0; a < nt; ++a)
            for (int e = 0; e < nf; ++e) {
              const float* src = v.data() + ((static_cast<std::size_t>(c) * kt + tt.index[a]) * kf + ft.index[e]) * b.out;
              float* dst = k.data() + ((row * nt + a) * nf + e) * b.out;
              std::copy(src, src + b.out, dst);
            }
        }
    if (!UploadHalf(k, b.up_w, error)) return false;
  }
  return f.Finish(error);
}

bool AudioDecoder::Conv(const float* x, int T, int F, int C, int kt, int kf,
                        const DeviceBuffer& w, const DeviceBuffer& b, int cout,
                        float* out, std::string* error) {
  const int To = T + 3 - kt, Fo = F + 3 - kf;
  const long positions = static_cast<long>(To) * Fo;
  const long K = static_cast<long>(kt) * kf * C;
  const long tile = std::max(1L, std::min<long>(positions, static_cast<long>(kPatchBytes / (K * 2))));
  if (!patches_.Reserve(static_cast<std::size_t>(tile * K * 2), error)) return false;
  for (long first = 0; first < positions; first += tile) {
    const long count = std::min(tile, positions - first);
    LaunchIm2Col(x, T, F, C, kt, kf, 1, 1, first, count, patches_.bf16(), stream_);
    if (!gemm_->Run(w.get(), b.get(), patches_.get(), out + first * cout,
                    static_cast<int>(count), cout, static_cast<int>(K), Elem::kF16,
                    Elem::kF32, error))
      return false;
  }
  return true;
}

bool AudioDecoder::RunBlock(const Block& b, const float* x, int T, int F,
                            float* out, std::string* error) {
  const std::size_t P = static_cast<std::size_t>(T) * F;
  const int T2 = T + 3 - b.taps_t, F2 = F + 3 - b.taps_f;
  const std::size_t big = std::max({P * b.in, P * b.out,
                                    static_cast<std::size_t>(T2) * F2 * b.out * b.st * b.sf});
  if (!half_.Reserve(P * b.in * 2, error) || !bufs_[1].Reserve(P * b.out * 4, error) ||
      !bufs_[2].Reserve(big * 4, error) || !bufs_[3].Reserve(big * 4, error))
    return false;
  LaunchToF16(x, P * b.in, half_.bf16(), stream_);
  if (!gemm_->Run(b.proj_w.get(), nullptr, half_.get(), bufs_[1].get(),
                  static_cast<int>(P), b.out, b.in, Elem::kF16, Elem::kF32, error))
    return false;
  LaunchSnake(x, P, F, b.in, b.alpha.f32(), b.inverse_beta.f32(), true,
              bufs_[2].f32(), nullptr, stream_);
  if (!Conv(bufs_[2].f32(), T, F, b.in, 3, 3, b.conv1_w, b.conv1_b, b.out,
            bufs_[3].f32(), error))
    return false;
  LaunchSnake(bufs_[3].f32(), P, F, b.out, b.alpha.f32(), b.inverse_beta.f32(),
              true, bufs_[2].f32(), nullptr, stream_);
  DeviceBuffer none;
  if (!Conv(bufs_[2].f32(), T, F, b.out, b.taps_t, b.taps_f, b.up_w, none,
            b.out * b.st * b.sf, bufs_[3].f32(), error))
    return false;
  LaunchPhaseScatter(bufs_[3].f32(), T2, F2, T, F, b.out, b.st, b.sf,
                     bufs_[1].f32(), b.up_b.f32(), out, stream_);
  return true;
}

bool AudioDecoder::DecodeChunk(const float* latent, int T, std::vector<float>* pcm,
                               std::string* error) {
  const int mid = 64 * width_;
  const std::size_t final_size = static_cast<std::size_t>(T) * 4 * (fft_ / 2) * width_;
  for (int i : {0, 4, 5})
    if (!bufs_[i].Reserve(std::max<std::size_t>(final_size, static_cast<std::size_t>(T) * mid) * 4, error))
      return false;
  if (!half_.Reserve(static_cast<std::size_t>(T) * mid * 2, error) ||
      !bufs_[1].Reserve(static_cast<std::size_t>(T) * mid * 4, error) ||
      !bufs_[2].Reserve(static_cast<std::size_t>(T) * mid * 4, error) ||
      !bufs_[3].Reserve(static_cast<std::size_t>(T) * mid * 4, error))
    return false;
  float* in = bufs_[5].f32();
  if (!ace_step::Check(hipMemcpyAsync(in, latent, static_cast<std::size_t>(T) * latent_ * 4,
                                      hipMemcpyHostToDevice, stream_),
                       "latent upload", error))
    return false;
  LaunchToF16(in, static_cast<std::size_t>(T) * latent_, half_.bf16(), stream_);
  if (!gemm_->Run(sc_w_.get(), sc_b_.get(), half_.get(), bufs_[1].get(), T, mid,
                  latent_, Elem::kF16, Elem::kF32, error))
    return false;
  LaunchSnake(in, T, 1, latent_, act_a_.f32(), act_ib_.f32(), false, nullptr,
              half_.bf16(), stream_);
  if (!gemm_->Run(c1_w_.get(), c1_b_.get(), half_.get(), bufs_[2].get(), T, mid,
                  latent_, Elem::kF16, Elem::kF32, error))
    return false;
  LaunchSnake(bufs_[2].f32(), T, 1, mid, act2_a_.f32(), act2_ib_.f32(), false,
              nullptr, half_.bf16(), stream_);
  if (!gemm_->Run(c2_w_.get(), c2_b_.get(), half_.get(), bufs_[3].get(), T, mid,
                  mid, Elem::kF16, Elem::kF32, error))
    return false;
  ace_step::LaunchAdd(bufs_[3].f32(), bufs_[1].f32(), static_cast<std::size_t>(T) * mid, stream_);
  LaunchBinSplit(bufs_[3].f32(), T, 8, mid / 8, bufs_[0].f32(), stream_);
  if (!RunBlock(blocks_[0], bufs_[0].f32(), T, 8, bufs_[4].f32(), error)) return false;
  const int samples = T * samples_per_latent_;
  const int frames = 4 * T, bins = fft_ / 2;
  pcm->assign(static_cast<std::size_t>(samples) * 2, 0.0f);
  if (!re_.Reserve(static_cast<std::size_t>(frames) * bins * 4, error) ||
      !im_.Reserve(static_cast<std::size_t>(frames) * bins * 4, error))
    return false;
  std::vector<float> re[2], im[2];
  std::thread left;  // the inverse STFT of the left side runs while the GPU does the right
  double istft = 0;
  bool ok = true;
  for (int side = 0; side < 2 && ok; ++side) {
    re[side].resize(static_cast<std::size_t>(frames) * bins);
    im[side].resize(re[side].size());
    const int half_c = blocks_[0].out / 2;
    LaunchChannelSlice(bufs_[4].f32(), static_cast<std::size_t>(T) * 8,
                       blocks_[0].out, side * half_c, half_c, bufs_[5].f32(), stream_);
    float* cur = bufs_[5].f32();
    float* nxt = bufs_[0].f32();
    int t = T, fq = 8;
    for (int i = 1; i < 8 && ok; ++i) {
      ok = RunBlock(blocks_[i], cur, t, fq, nxt, error);
      t *= blocks_[i].st;
      fq *= blocks_[i].sf;
      std::swap(cur, nxt);
    }
    if (!ok) break;
    LaunchOutputConv(cur, t, fq, width_, out_w_.f32(), out_b_.f32(), re_.f32(),
                     im_.f32(), stream_);
    ok = ace_step::Check(hipMemcpyAsync(re[side].data(), re_.get(), re[side].size() * 4,
                                        hipMemcpyDeviceToHost, stream_), "spectrum", error) &&
         ace_step::Check(hipMemcpyAsync(im[side].data(), im_.get(), im[side].size() * 4,
                                        hipMemcpyDeviceToHost, stream_), "spectrum", error) &&
         ace_step::Check(hipStreamSynchronize(stream_), "decoder", error);
    if (!ok) break;
    auto run = [this, &re, &im, frames, samples, pcm, side, &istft]() {
      const auto t0 = std::chrono::steady_clock::now();
      Istft(fft_, hop_, re[side].data(), im[side].data(), frames, samples, pcm->data() + side, 2);
      if (side == 1) istft = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };
    if (side == 0) left = std::thread(run);
    else run();
  }
  if (left.joinable()) left.join();
  istft_seconds += istft;
  return ok;
}

bool AudioDecoder::Decode(const std::vector<float>& latent, std::vector<float>* pcm,
                          std::string* error) {
  const int total = static_cast<int>(latent.size() / latent_);
  const long spl = samples_per_latent_;
  pcm->clear();
  if (total == 0) return true;
  const int last = total > chunk_ ? total - chunk_ : 0;
  const int step = chunk_ - overlap_;
  long position = 0;
  std::vector<float> piece;
  for (int start = 0;; start += step) {
    if (start > last) start = last;
    const int end = std::min(start + chunk_, total);
    const int stable_end = start == last ? end : end - overlap_ / 2;
    if (stable_end * spl > position) {
      if (!DecodeChunk(latent.data() + static_cast<std::size_t>(start) * latent_,
                       end - start, &piece, error))
        return false;
      pcm->insert(pcm->end(), piece.begin() + (position - start * spl) * 2,
                  piece.begin() + (stable_end - start) * spl * 2);
      position = stable_end * spl;
    }
    if (start == last) break;
  }
  return true;
}

}  // namespace gufo::models::ace_music
