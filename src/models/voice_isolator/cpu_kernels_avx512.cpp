// AVX-512 instance of the voice-isolator CPU kernels (cpu_kernels_impl.inc).
// This file alone is compiled with -mavx512f -mfma (extension.cmake); it is
// only called after Avx512Kernels() saw AVX-512F at run time.
// Written with AI assistance (Claude Code).
#include "src/models/voice_isolator/cpu_kernels.hpp"

#if defined(__AVX512F__) && defined(__FMA__)

namespace gufo::models::voice_isolator {
namespace {

#define VI_LANES 16
#define VI_MR 8
#define VI_FMA(a, b, c) __builtin_elementwise_fma((a), (b), (c))
#include "src/models/voice_isolator/cpu_kernels_impl.inc"

}  // namespace

const CpuKernels& Avx512KernelTable() {
  static const CpuKernels table{"avx512", &Gemm, &Softmax, &Scan};
  return table;
}

}  // namespace gufo::models::voice_isolator

#endif
