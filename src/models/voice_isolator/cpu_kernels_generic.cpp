// Portable instance of the voice-isolator CPU kernels (4-lane vectors, any
// x86-64 or other target) and the run-time choice between it and AVX-512.
// Written with AI assistance (Claude Code).
#include "src/models/voice_isolator/cpu_kernels.hpp"

#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace gufo::models::voice_isolator {
namespace {

#define VI_LANES 4
#define VI_MR 4
#define VI_FMA(a, b, c) ((a) * (b) + (c))
#include "src/models/voice_isolator/cpu_kernels_impl.inc"

bool CpuHasAvx512() {
#if defined(_M_X64) || defined(__x86_64__)
  int info[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
  __cpuid(info, 0);
  if (info[0] < 7)
    return false;
  __cpuid(info, 1);
  const bool osxsave = (info[2] & (1 << 27)) != 0;
  const bool fma = (info[2] & (1 << 12)) != 0;
  if (!osxsave || !fma)
    return false;
  // XMM, YMM, opmask and both ZMM halves enabled by the OS.
  if ((_xgetbv(0) & 0xE6) != 0xE6)
    return false;
  __cpuidex(info, 7, 0);
  return (info[1] & (1 << 16)) != 0;
#else
  unsigned a = 0, b = 0, c = 0, d = 0;
  __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(0), "c"(0));
  if (a < 7)
    return false;
  __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(1), "c"(0));
  if (!(c & (1u << 27)) || !(c & (1u << 12)))
    return false;
  unsigned lo = 0, hi = 0;
  __asm__("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
  if ((lo & 0xE6) != 0xE6)
    return false;
  __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(7), "c"(0));
  return (b & (1u << 16)) != 0;
#endif
#else
  return false;
#endif
}

}  // namespace

#if defined(GUFO_VOICE_ISOLATOR_AVX512)
const CpuKernels& Avx512KernelTable();
#endif

const CpuKernels& GenericKernels() {
  static const CpuKernels table{"generic", &Gemm, &Softmax, &Scan};
  return table;
}

const CpuKernels* Avx512Kernels() {
#if defined(GUFO_VOICE_ISOLATOR_AVX512)
  static const bool has = CpuHasAvx512();
  return has ? &Avx512KernelTable() : nullptr;
#else
  return nullptr;
#endif
}

const CpuKernels& Kernels() {
  static const CpuKernels* chosen = [] {
    // GUFO_VOICE_ISOLATOR_KERNELS=generic forces the portable kernels.
    const char* force = std::getenv("GUFO_VOICE_ISOLATOR_KERNELS");
    if (force != nullptr && std::strcmp(force, "generic") == 0)
      return &GenericKernels();
    const CpuKernels* wide = Avx512Kernels();
    return wide != nullptr ? wide : &GenericKernels();
  }();
  return *chosen;
}

}  // namespace gufo::models::voice_isolator
