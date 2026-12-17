#include "src/families/qwen/qwen4exp_engine/output_lora.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"

// The output-head LoRA (output_lora.hpp) as two launches after the head
// projection: t = scale * A x per row, then logits += B t. Every (row, k) and
// (row, vocab entry) sums in a fixed order that does not depend on how many
// rows the pass has, so a row's logits are the same at any batch width, as
// the head's own kernels keep them. gufo-studio-windows (KI-unterstützt).

namespace gufo::models::qwen4exp::rocm {

namespace {

constexpr unsigned kDownThreads = 256;
constexpr unsigned kUpThreads = 256;
/// Rows one up-projection block keeps in registers: B is read once per
/// eight rows (a decode pass reads it once).
constexpr unsigned kUpRows = 8;

__global__ void OutputLoraDownKernel(const __half* a, const float* x, float* t,
                                     std::uint32_t hidden, std::uint32_t rank,
                                     float scale) {
  const std::uint32_t k = blockIdx.x;
  const std::uint32_t r = blockIdx.y;
  const __half* ak = a + std::size_t{k} * hidden;
  const float* xr = x + std::size_t{r} * hidden;
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += kDownThreads)
    sum += __half2float(ak[i]) * xr[i];
  __shared__ float partial[kDownThreads];
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned s = kDownThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      partial[threadIdx.x] += partial[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    t[std::size_t{r} * rank + k] = partial[0] * scale;
}

__global__ void OutputLoraUpKernel(const __half* b, const float* t, float* out,
                                   std::uint32_t rows, std::uint32_t rank,
                                   std::uint32_t vocab) {
  const std::uint32_t r0 = blockIdx.y * kUpRows;
  const std::uint32_t n = min(kUpRows, rows - r0);
  __shared__ float ts[kUpRows * kMaxOutputLoraRank];
  for (std::uint32_t i = threadIdx.x; i < kUpRows * rank; i += kUpThreads)
    ts[i] = i < n * rank ? t[std::size_t{r0} * rank + i] : 0.0F;
  __syncthreads();
  const std::uint32_t v = blockIdx.x * kUpThreads + threadIdx.x;
  if (v >= vocab)
    return;
  float acc[kUpRows] = {};
  const __half* bv = b + std::size_t{v} * rank;
  for (std::uint32_t k = 0; k < rank; ++k) {
    const float w = __half2float(bv[k]);
#pragma unroll
    for (unsigned j = 0; j < kUpRows; ++j)
      acc[j] += w * ts[j * rank + k];
  }
  for (unsigned j = 0; j < n; ++j)
    out[std::size_t{r0 + j} * vocab + v] += acc[j];
}

}  // namespace

bool OutputLoraLogits(const void* a, const void* b, const float* x, float* t,
                      float* out, std::uint32_t rows, std::uint32_t hidden,
                      std::uint32_t rank, std::uint32_t vocab, float scale,
                      hipStream_t stream) {
  if (rows == 0)
    return true;
  if (rank == 0 || rank > kMaxOutputLoraRank || hidden == 0 || vocab == 0)
    return false;
  hipLaunchKernelGGL(OutputLoraDownKernel, dim3(rank, rows), dim3(kDownThreads),
                     0, stream, static_cast<const __half*>(a), x, t, hidden,
                     rank, scale);
  hipLaunchKernelGGL(OutputLoraUpKernel,
                     dim3((vocab + kUpThreads - 1) / kUpThreads,
                          (rows + kUpRows - 1) / kUpRows),
                     dim3(kUpThreads), 0, stream,
                     static_cast<const __half*>(b), t, out, rows, rank, vocab);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
