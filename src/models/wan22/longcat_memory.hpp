// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_WAN22_LONGCAT_MEMORY_HPP_
#define GUFO_MODELS_WAN22_LONGCAT_MEMORY_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace gufo::models::wan22 {

/// One device block that the stages of a job borrow in turn (VAE encoder,
/// DiT activations, VAE decoder). What one stage stops using is what the
/// next one uses, instead of freeing it and allocating new buffers of other
/// sizes (on Windows / UMA every allocation is charged to the system commit,
/// and memory the runtime has not handed back yet is still charged). Each
/// consumer carves its buffers from offset 0; only one runs at a time and
/// each synchronizes its stream before it returns.
struct DeviceArena {
  void* base{nullptr};
  std::size_t bytes{0};
};

/// Carves buffers in order: views into the arena while they fit, otherwise
/// own allocations (`Buffer::Allocate`). With `measure`, only adds up the
/// bytes the same sequence takes; no buffer is touched.
class ArenaCursor {
public:
  static constexpr std::size_t kAlign = 256;

  ArenaCursor(const DeviceArena* arena, bool measure, std::size_t start = 0)
      : arena_(arena), measure_(measure), used_(start) {}

  /// Bytes a buffer of `bytes` occupies in the arena.
  static constexpr std::size_t Span(std::size_t bytes) {
    return (std::max<std::size_t>(bytes, kAlign) + kAlign - 1) / kAlign *
           kAlign;
  }

  template <typename Buffer>
  bool Take(Buffer& buffer, std::size_t bytes, std::string* error) {
    const std::size_t span = Span(bytes);
    if (measure_) {
      used_ += span;
      return true;
    }
    if (arena_ != nullptr && arena_->base != nullptr &&
        used_ + span <= arena_->bytes) {
      buffer.View(static_cast<std::byte*>(arena_->base) + used_,
                  std::max<std::size_t>(bytes, kAlign));
      used_ += span;
      return true;
    }
    return buffer.Allocate(bytes, error);
  }

  [[nodiscard]] bool measure() const { return measure_; }
  /// Arena bytes taken so far (own allocations not counted).
  [[nodiscard]] std::size_t used() const { return used_; }

private:
  const DeviceArena* arena_;
  bool measure_;
  std::size_t used_;
};

namespace longcat_memory {

constexpr std::size_t kWidth = 4096;
constexpr std::size_t kFfn = 11008;
constexpr std::size_t kFfnChunk = 8192;
constexpr std::size_t kPatchIn = 16 * 4;
constexpr std::size_t kPatchOut = 16 * 4;
constexpr std::size_t kRopePairs = 64;
constexpr std::size_t kAudioTokens = 32;
constexpr std::size_t kFreq = 256;
constexpr std::size_t kTemb = 512;
constexpr int kActivationBuffers = 22;

/// The attention kernel's key padding (attention.hip.hpp PaddedRows).
constexpr std::size_t PaddedRows(std::size_t rows) {
  return (rows + 31U) & ~std::size_t{31};
}

/// Token counts of one DiT call: `frames` latent frames of height x width
/// latent pixels, the first `cond_latents` of them clean.
struct Shape {
  int tokens{0};  // N
  int clean{0};   // CS
  int rows{0};    // per-pass rows: max(clean, noise)
  int frames{0};
};

constexpr Shape PassShape(int frames, int height, int width,
                          int cond_latents) {
  const int per_frame = (height / 2) * (width / 2);
  Shape s;
  s.tokens = frames * per_frame;
  s.clean = cond_latents * per_frame;
  s.rows = std::max(s.clean, s.tokens - s.clean);
  s.frames = frames;
  return s;
}

/// Bytes of the DiT's activation buffers in the order LongCatDit reserves
/// them: latent, patches, hidden, normed, linear, query, key_full,
/// value_full, packed_full, attention, ffn_a, ffn_b, rope, out_linear,
/// noise, audio_kv, sinusoid, temb_hidden, temb, mod, audio_mod, final_mod.
constexpr std::array<std::size_t, kActivationBuffers> ActivationSizes(
    std::size_t tokens, std::size_t rows, std::size_t frames) {
  const std::size_t T = tokens, R = rows, W = kWidth;
  // Two padded groups of clean keys share packed_full in the clean pass.
  const std::size_t TP = PaddedRows(tokens) + 64;
  const std::size_t chunk = std::min(R, kFfnChunk);
  return {T * kPatchIn * 4,
          T * kPatchIn * 2,
          R * W * 4,
          R * W * 2,
          std::max(R * 3 * W, T * W) * 2,
          R * W * 2,
          T * W * 2,
          T * W * 2,
          TP * W * 2,
          R * W * 2,
          chunk * kFfn * 2,
          chunk * kFfn * 2,
          T * kRopePairs * 8,
          T * kPatchOut * 4,
          T * kPatchOut * 4,
          frames * kAudioTokens * 2 * W * 2,
          frames * kFreq * 4,
          frames * kTemb * 4,
          frames * kTemb * 4,
          frames * 6 * W * 4,
          frames * 3 * W * 4,
          frames * 2 * W * 4};
}

/// The clean tokens' keys / values of all layers are kept (and reused by the
/// later steps of a segment) only when reuse is on and they fit `budget`;
/// otherwise each step recomputes them one layer at a time, interleaved with
/// the noise pass (same values, more time, one layer of memory).
constexpr bool CacheAllLayers(bool reuse, int clean, int layers,
                              std::size_t budget) {
  return reuse && 2ULL * static_cast<std::size_t>(layers) *
                          static_cast<std::size_t>(clean) * kWidth * 2 <=
                      budget;
}

/// Elements of one clean key (or value) buffer, and the bytes of the parked
/// clean residual stream (FP32 [clean, 4096]) of the interleaved mode.
constexpr std::size_t CleanElements(int clean, int layers, bool all_layers) {
  return static_cast<std::size_t>(all_layers ? layers : 1) *
         static_cast<std::size_t>(clean) * kWidth;
}
constexpr std::size_t ParkedBytes(int clean, bool all_layers) {
  return all_layers ? 0 : static_cast<std::size_t>(clean) * kWidth * 4;
}

/// Arena bytes of one DiT call: activations, then clean keys, clean values
/// and (interleaved mode) the parked clean stream, in the order taken.
constexpr std::size_t DitArenaBytes(const Shape& s, int layers, bool reuse,
                                    std::size_t budget) {
  std::size_t bytes = 0;
  for (std::size_t b : ActivationSizes(s.tokens, s.rows, s.frames))
    bytes += ArenaCursor::Span(b);
  const bool all = CacheAllLayers(reuse, s.clean, layers, budget);
  bytes += 2 * ArenaCursor::Span(CleanElements(s.clean, layers, all) * 2);
  if (!all)
    bytes += ArenaCursor::Span(ParkedBytes(s.clean, all));
  return bytes;
}

}  // namespace longcat_memory
}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_LONGCAT_MEMORY_HPP_
