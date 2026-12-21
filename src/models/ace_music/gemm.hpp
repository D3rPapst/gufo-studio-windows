// ACE Music V1 Flash: hipBLASLt linear layers with a selectable element type.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_ACE_MUSIC_GEMM_HPP_
#define GUFO_MODELS_ACE_MUSIC_GEMM_HPP_

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <memory>
#include <string>

namespace gufo::models::ace_music {

enum class Elem { kBf16, kF16, kF32 };

/// Row-major out[tokens, rows] = in[tokens, columns] * weight[rows, columns]^T
/// (+ bias[rows]), FP32 accumulation. Weight and input share `in_type`
/// (BF16 or FP16); the output is `out_type` (same 16-bit type or FP32); the
/// bias, when given, has the output type. `ldo` is the output row stride in
/// elements (0 = rows). Each shape is tuned once by timing hipBLASLt's
/// heuristic candidates.
class Gemm {
public:
  static constexpr int kRowChunk = 8192;
  Gemm();
  ~Gemm();
  Gemm(const Gemm&) = delete;
  Gemm& operator=(const Gemm&) = delete;
  bool Init(hipStream_t stream, std::string* error);
  bool Run(const void* weight, const void* bias, const void* input, void* out,
           int tokens, int rows, int columns, Elem in_type, Elem out_type,
           std::string* error, int ldo = 0);
  /// BF16 in, BF16 out.
  bool Bf16(const std::uint16_t* weight, const std::uint16_t* input,
            std::uint16_t* out, int tokens, int rows, int columns,
            std::string* error) {
    return Run(weight, nullptr, input, out, tokens, rows, columns, Elem::kBf16,
               Elem::kBf16, error);
  }

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::ace_music

#endif  // GUFO_MODELS_ACE_MUSIC_GEMM_HPP_
