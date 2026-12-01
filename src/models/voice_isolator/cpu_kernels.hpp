// inworld voice-isolator v1 for gufo: the CPU kernels behind the network
// (blocked SGEMM, softmax, the selective scan of Mamba-1). One table per
// instruction set; Kernels() picks the widest the processor runs (AVX-512,
// else a portable SSE2 baseline).
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_VOICE_ISOLATOR_CPU_KERNELS_HPP_
#define GUFO_MODELS_VOICE_ISOLATOR_CPU_KERNELS_HPP_

namespace gufo::models::voice_isolator {

struct CpuKernels {
  /// "avx512" or "generic".
  const char* name;
  /// C[M, N] (row stride ldc) = A[M, K] (lda) * op(B) (+ bias[N]); with
  /// `accumulate` the product (and bias) is added to C. b_nk: B is [N, K]
  /// (a torch Linear weight, C = A B^T), else B is [K, N]. `parallel`
  /// spreads the tiles over the OpenMP threads; false inside a parallel
  /// region.
  void (*gemm)(int m, int n, int k, const float* a, int lda, const float* b,
               int ldb, bool b_nk, float* c, int ldc, const float* bias,
               bool accumulate, bool parallel);
  /// rows x[r, 0..n) <- softmax(scale * x[r, :]) in place.
  void (*softmax)(float* x, int rows, int n, int ld, float scale);
  /// Mamba-1 selective scan of one sequence of `length` steps over
  /// `channels` channels (a multiple of 16):
  ///   h_t = exp(delta_t a) h_{t-1} + delta_t b_t u_t,
  ///   y_t = (c_t . h_t + d u_t) * silu(z_t),
  /// 16 states, h_0 = 0. u / delta / z / y rows of `ld*` floats, b / c rows
  /// of `ldbc` floats (16 used), a_t = A transposed [16][channels]
  /// (negative), d [channels]. `reverse` runs from the last step back.
  /// Channels [c_begin, c_end) only (multiples of 16).
  void (*scan)(int length, int channels, int c_begin, int c_end,
               const float* u, int ldu, const float* delta, int ldd,
               const float* b, const float* c, int ldbc, const float* a_t,
               const float* d, const float* z, int ldz, float* y, int ldy,
               bool reverse);
};

/// The kernels for this processor (resolved once).
[[nodiscard]] const CpuKernels& Kernels();
/// The portable kernels (tests compare the two).
[[nodiscard]] const CpuKernels& GenericKernels();
/// The AVX-512 kernels, or nullptr when the processor (or the OS) lacks
/// AVX-512F.
[[nodiscard]] const CpuKernels* Avx512Kernels();

}  // namespace gufo::models::voice_isolator

#endif  // GUFO_MODELS_VOICE_ISOLATOR_CPU_KERNELS_HPP_
