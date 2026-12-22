// Kandinsky-ImageSR-2.0 HIP session (see session.hpp).
// Written with AI assistance (Claude Code).
#include "src/models/kandinsky_sr/session.hpp"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::kandinsky_sr {
namespace {

using Bf16 = std::uint16_t;

void Check(hipError_t status, const char* what) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Kandinsky SR HIP ") + what + ": " +
                             hipGetErrorString(status));
}
void Check(hipblasStatus_t status, const char* what) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string("Kandinsky SR hipBLAS ") + what +
                             " failed: " + std::to_string(status));
}

double Now() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

std::size_t Blocks(std::size_t n, std::size_t threads) {
  return (n + threads - 1) / threads;
}

// ---------------------------------------------------------------------------
// Device helpers

__device__ inline Bf16 ToBf16(float f) {  // round to nearest even
  unsigned u = __float_as_uint(f);
  if ((u & 0x7F800000U) == 0x7F800000U)
    return static_cast<Bf16>((u >> 16U) | ((u & 0xFFFFU) ? 0x40U : 0U));
  u += 0x7FFFU + ((u >> 16U) & 1U);
  return static_cast<Bf16>(u >> 16U);
}
__device__ inline float SiluF(float x) { return x / (1.0F + __expf(-x)); }

template<int Threads>
__device__ inline float BlockSum(float v, float* shared) {
  for (int o = warpSize / 2; o > 0; o /= 2)
    v += __shfl_down(v, o);
  const int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize;
  if (lane == 0)
    shared[wave] = v;
  __syncthreads();
  constexpr int kMaxWaves = Threads / 32;
  float total = 0.0F;
  if (threadIdx.x == 0) {
    const int waves = (Threads + warpSize - 1) / warpSize;
    for (int i = 0; i < waves && i < kMaxWaves; ++i)
      total += shared[i];
    shared[0] = total;
  }
  __syncthreads();
  total = shared[0];
  __syncthreads();
  return total;
}

// out[p][c] = bias[c] (+ bias2[c]) (+ residual[p][c])
__global__ void FillBias(float* out, const float* bias, const float* bias2,
                         const float* residual, std::size_t rows, int cols) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= rows * cols)
    return;
  const int c = static_cast<int>(i % cols);
  float v = bias[c];
  if (bias2 != nullptr)
    v += bias2[c];
  if (residual != nullptr)
    v += residual[i];
  out[i] = v;
}

// GroupNorm statistics of NHWC x [P][C]: partial sums over pixel slices.
__global__ void GroupPartial(const float* x, std::size_t pixels, int channels,
                             int groups, const float* mean, double* partial,
                             int slices) {
  const int g = blockIdx.x, s = blockIdx.y;
  const int per = channels / groups;
  const std::size_t begin = pixels * s / slices, end = pixels * (s + 1) / slices;
  double acc = 0.0;
  const float m = mean != nullptr ? mean[g] : 0.0F;
  for (std::size_t p = begin + threadIdx.y; p < end; p += blockDim.y)
    for (int c = threadIdx.x; c < per; c += blockDim.x) {
      const float v = x[p * channels + g * per + c] - m;
      acc += mean != nullptr ? double(v) * v : double(v);
    }
  __shared__ double shared[256];
  const int t = threadIdx.y * blockDim.x + threadIdx.x;
  shared[t] = acc;
  __syncthreads();
  for (int o = blockDim.x * blockDim.y / 2; o > 0; o /= 2) {
    if (t < o)
      shared[t] += shared[t + o];
    __syncthreads();
  }
  if (t == 0)
    partial[g * slices + s] = shared[0];
}

__global__ void GroupFinish(const double* partial, int slices, double count,
                            float* mean, float* rstd, bool variance,
                            float epsilon) {
  const int g = threadIdx.x;
  double total = 0.0;
  for (int s = 0; s < slices; ++s)
    total += partial[g * slices + s];
  if (!variance)
    mean[g] = static_cast<float>(total / count);
  else
    rstd[g] = static_cast<float>(1.0 / sqrt(total / count + epsilon));
}

struct NormArgs {
  const float* mean{nullptr};
  const float* rstd{nullptr};
  const float* gamma{nullptr};
  const float* beta{nullptr};
  int per{1};  // channels per group
  bool silu{false};
};

__device__ inline void StoreCol(Bf16* out, std::size_t i, float v) {
  out[i] = ToBf16(v);
}
__device__ inline void StoreCol(float* out, std::size_t i, float v) {
  out[i] = v;
}

// im2col of NHWC x [H][W][C] into BF16 (or FP32) rows [count][C * k * k] in
// the PyTorch weight order (c, ky, kx). mode 0: 3x3 stride 1 pad 1; 1: nearest
// 2x upsample then 3x3; 2: 3x3 stride 2 with (0, 1, 0, 1) padding; 3: 1x1.
// The optional GroupNorm (+ SiLU) applies before the zero padding.
template<typename T>
__global__ void Im2col(const float* x, int height, int width, int channels,
                       int mode, NormArgs norm, T* out, std::size_t first,
                       std::size_t count, int out_width) {
  const int kk = mode == 3 ? 1 : 9;
  const std::size_t k_total = static_cast<std::size_t>(channels) * kk;
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= count * k_total)
    return;
  const std::size_t row = i / k_total;
  const int k = static_cast<int>(i % k_total);
  const int c = k / kk, tap = k % kk;
  const std::size_t pixel = first + row;
  const int oy = static_cast<int>(pixel / out_width);
  const int ox = static_cast<int>(pixel % out_width);
  int sy = oy, sx = ox;
  bool inside = true;
  if (mode == 0) {
    sy = oy + tap / 3 - 1;
    sx = ox + tap % 3 - 1;
    inside = sy >= 0 && sx >= 0 && sy < height && sx < width;
  } else if (mode == 1) {
    const int uy = oy + tap / 3 - 1, ux = ox + tap % 3 - 1;
    inside = uy >= 0 && ux >= 0 && uy < 2 * height && ux < 2 * width;
    sy = uy >> 1;
    sx = ux >> 1;
  } else if (mode == 2) {
    sy = oy * 2 + tap / 3;
    sx = ox * 2 + tap % 3;
    inside = sy < height && sx < width;
  }
  float v = 0.0F;
  if (inside) {
    v = x[(static_cast<std::size_t>(sy) * width + sx) * channels + c];
    if (norm.mean != nullptr) {
      const int g = c / norm.per;
      v = (v - norm.mean[g]) * norm.rstd[g] * norm.gamma[c] + norm.beta[c];
      if (norm.silu)
        v = SiluF(v);
    }
  }
  StoreCol(out, i, v);
}

// GroupNorm (no activation) of NHWC x into BF16 tokens.
__global__ void GroupApply(const float* x, std::size_t total, int channels,
                           NormArgs norm, Bf16* out) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= total)
    return;
  const int c = static_cast<int>(i % channels), g = c / norm.per;
  out[i] = ToBf16((x[i] - norm.mean[g]) * norm.rstd[g] * norm.gamma[c] +
                  norm.beta[c]);
}

__global__ void ToBf16Kernel(const float* x, Bf16* y, std::size_t n) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < n)
    y[i] = ToBf16(x[i]);
}

__global__ void GeluBf16(const float* x, Bf16* y, std::size_t n) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i < n) {
    const float v = x[i];
    y[i] = ToBf16(0.5F * v * (1.0F + erff(v * 0.70710678118654752F)));
  }
}

// Row softmax of FP32 scores (already scaled) into BF16 probabilities.
template<int Threads>
__global__ __launch_bounds__(Threads) void SoftmaxRows(const float* s, Bf16* p,
                                                       int cols) {
  __shared__ float shared[Threads / 32 + 1];
  const float* row = s + static_cast<std::size_t>(blockIdx.x) * cols;
  Bf16* out = p + static_cast<std::size_t>(blockIdx.x) * cols;
  float best = -INFINITY;
  for (int c = threadIdx.x; c < cols; c += Threads)
    best = fmaxf(best, row[c]);
  for (int o = warpSize / 2; o > 0; o /= 2)
    best = fmaxf(best, __shfl_down(best, o));
  if (threadIdx.x % warpSize == 0)
    shared[threadIdx.x / warpSize] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = shared[0];
    for (int i = 1; i < (Threads + warpSize - 1) / warpSize; ++i)
      m = fmaxf(m, shared[i]);
    shared[0] = m;
  }
  __syncthreads();
  best = shared[0];
  __syncthreads();
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += Threads)
    sum += __expf(row[c] - best);
  sum = BlockSum<Threads>(sum, shared);
  const float inv = 1.0F / sum;
  for (int c = threadIdx.x; c < cols; c += Threads)
    out[c] = ToBf16(__expf(row[c] - best) * inv);
}

// LayerNorm (no affine, eps 1e-5) * (1 + scale) + shift -> BF16.
template<int Threads>
__global__ __launch_bounds__(Threads) void LayerModulate(
    const float* x, const float* shift, const float* scale, Bf16* out,
    int cols) {
  __shared__ float shared[Threads / 32 + 1];
  const float* row = x + static_cast<std::size_t>(blockIdx.x) * cols;
  float sum = 0.0F;
  for (int c = threadIdx.x; c < cols; c += Threads)
    sum += row[c];
  const float mean = BlockSum<Threads>(sum, shared) / cols;
  float var = 0.0F;
  for (int c = threadIdx.x; c < cols; c += Threads) {
    const float d = row[c] - mean;
    var += d * d;
  }
  const float rstd = rsqrtf(BlockSum<Threads>(var, shared) / cols + 1e-5F);
  Bf16* o = out + static_cast<std::size_t>(blockIdx.x) * cols;
  for (int c = threadIdx.x; c < cols; c += Threads)
    o[c] = ToBf16((row[c] - mean) * rstd * (1.0F + scale[c]) + shift[c]);
}

// Per-head RMSNorm (FP32 epsilon) and interleaved RoPE of FP32 q / k rows
// [n][heads * 128] -> BF16. One 64-thread block per (row, head); thread i
// owns the pair (2i, 2i + 1).
__global__ __launch_bounds__(64) void RmsRope(const float* x, const float* weight,
                                              const float* cosv,
                                              const float* sinv, Bf16* out,
                                              int heads) {
  __shared__ float shared[4];
  const int row = blockIdx.x / heads, head = blockIdx.x % heads;
  const std::size_t base =
      (static_cast<std::size_t>(row) * heads + head) * 128;
  const int i = threadIdx.x;
  const float a = x[base + 2 * i], b = x[base + 2 * i + 1];
  const float total = BlockSum<64>(a * a + b * b, shared);
  const float r = rsqrtf(total / 128.0F + 1.1920928955078125e-07F);
  const float na = a * r * weight[2 * i], nb = b * r * weight[2 * i + 1];
  const float c = cosv[static_cast<std::size_t>(row) * 64 + i];
  const float s = sinv[static_cast<std::size_t>(row) * 64 + i];
  out[base + 2 * i] = ToBf16(c * na - s * nb);
  out[base + 2 * i + 1] = ToBf16(s * na + c * nb);
}

// x[r][c] += gate[c] * (y[r][c] + ybias[c]) + extra[c]
__global__ void GatedResidual(float* x, const float* y, const float* gate,
                              const float* ybias, const float* extra,
                              std::size_t total, int cols) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= total)
    return;
  const int c = static_cast<int>(i % cols);
  float v = y[i] + (ybias != nullptr ? ybias[c] : 0.0F);
  x[i] += gate[c] * v + (extra != nullptr ? extra[c] : 0.0F);
}

// Planar latent [16][H][W] -> BF16 patches [n][64], order (ph, pw, c).
__global__ void Patchify(const float* z, Bf16* out, int height, int width) {
  const int w2 = width / 2;
  const std::size_t total = static_cast<std::size_t>(height / 2) * w2 * 64;
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= total)
    return;
  const int k = static_cast<int>(i % 64);
  const std::size_t token = i / 64;
  const int ti = static_cast<int>(token / w2), tj = static_cast<int>(token % w2);
  const int c = k % 16, pw = (k / 16) % 2, ph = k / 32;
  out[i] = ToBf16(
      z[(static_cast<std::size_t>(c) * height + 2 * ti + ph) * width + 2 * tj + pw]);
}

// o [n][64] (order c, ph, pw) -> planar v [16][H][W]; with z: x0 = z - t v.
__global__ void Unpatchify(const float* o, const float* z, float t, float* out,
                           int height, int width) {
  const std::size_t total = static_cast<std::size_t>(16) * height * width;
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= total)
    return;
  const int x = static_cast<int>(i % width);
  const int y = static_cast<int>((i / width) % height);
  const int c = static_cast<int>(i / (static_cast<std::size_t>(width) * height));
  const std::size_t token = static_cast<std::size_t>(y / 2) * (width / 2) + x / 2;
  const float v = o[token * 64 + c * 4 + (y % 2) * 2 + (x % 2)];
  out[i] = z != nullptr ? z[i] - t * v : v;
}

// Planar RGB [3][H][W] in [0, 1] -> NHWC [P][3] in [-1, 1].
__global__ void PixelsIn(const float* rgb, float* out, std::size_t pixels) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= pixels * 3)
    return;
  const std::size_t p = i / 3;
  const int c = static_cast<int>(i % 3);
  out[i] = rgb[c * pixels + p] * 2.0F - 1.0F;
}

// NHWC [P][3] -> planar [3][H][W], (clamp(-1, 1) + 1) / 2.
__global__ void PixelsOut(const float* x, float* rgb, std::size_t pixels) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= pixels * 3)
    return;
  const int c = static_cast<int>(i / pixels);
  const std::size_t p = i % pixels;
  rgb[i] = (fminf(fmaxf(x[p * 3 + c], -1.0F), 1.0F) + 1.0F) * 0.5F;
}

// Encoder output NHWC [P][32] -> planar latent [16][h][w] * scaling.
__global__ void LatentOut(const float* x, float* z, std::size_t pixels) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= pixels * 16)
    return;
  const int c = static_cast<int>(i / pixels);
  const std::size_t p = i % pixels;
  z[i] = x[p * 32 + c] * 0.3611F;
}

// Planar latent [16][h][w] / scaling -> NHWC [P][16].
__global__ void LatentIn(const float* z, float* x, std::size_t pixels) {
  const std::size_t i = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x;
  if (i >= pixels * 16)
    return;
  const std::size_t p = i / 16;
  const int c = static_cast<int>(i % 16);
  x[i] = z[c * pixels + p] / 0.3611F;
}

// ---------------------------------------------------------------------------
// Memory

struct DeviceBlock {
  void* ptr{nullptr};
  std::size_t bytes{0};
};

class Pool {
public:
  ~Pool() { Trim(); }
  DeviceBlock Acquire(std::size_t bytes) {
    bytes = (bytes + 255) & ~std::size_t(255);
    auto best = free_.end();
    for (auto it = free_.begin(); it != free_.end(); ++it)
      if (it->bytes >= bytes && it->bytes <= bytes * 2 &&
          (best == free_.end() || it->bytes < best->bytes))
        best = it;
    if (best != free_.end()) {
      DeviceBlock b = *best;
      free_.erase(best);
      return b;
    }
    DeviceBlock b;
    b.bytes = bytes;
    hipError_t status = hipMalloc(&b.ptr, bytes);
    if (status != hipSuccess) {
      (void)hipGetLastError();
      Trim();
      Check(hipMalloc(&b.ptr, bytes), "allocation");
    }
    return b;
  }
  void Release(DeviceBlock b) {
    if (b.ptr != nullptr)
      free_.push_back(b);
  }
  void Trim() {
    for (DeviceBlock& b : free_)
      (void)hipFree(b.ptr);
    free_.clear();
  }

private:
  std::vector<DeviceBlock> free_;
};

// Owning view of a pooled block.
class Buffer {
public:
  Buffer() = default;
  Buffer(Pool* pool, std::size_t bytes) : pool_(pool), block_(pool->Acquire(bytes)) {}
  Buffer(Buffer&& o) noexcept : pool_(o.pool_), block_(o.block_) {
    o.block_ = {};
  }
  Buffer& operator=(Buffer&& o) noexcept {
    if (this != &o) {
      Reset();
      pool_ = o.pool_;
      block_ = o.block_;
      o.block_ = {};
    }
    return *this;
  }
  ~Buffer() { Reset(); }
  void Reset() {
    if (pool_ != nullptr && block_.ptr != nullptr)
      pool_->Release(block_);
    block_ = {};
  }
  template<typename T>
  T* as() const {
    return static_cast<T*>(block_.ptr);
  }

private:
  Pool* pool_{nullptr};
  DeviceBlock block_;
};

// Convolutions that run with FP32 operands instead of BF16: the encoder
// input convolution and the full / half resolution encoder levels. The FLUX
// encoder amplifies sub-LSB input changes into the latent: rounding only the
// RGB input of conv_in to BF16 moves the latent by about 10 % relative RMS on
// a smooth test image (2 % on a photo crop), and BF16 activations in levels 0
// and 1 add about 4 %. With these layers in FP32 the latent stays within 1 %
// of the FP32 encoder (`reference.py encode-precision`). The bundle weights
// are BF16, so the FP32 copies are exact. Levels 2 and 3, the mid block and
// the decoder stay BF16.
bool KeepsFp32Operands(std::string_view name) {
  return name.starts_with("encoder.conv_in.") ||
         name.starts_with("encoder.down_blocks.0.") ||
         name.starts_with("encoder.down_blocks.1.");
}

// NHWC activation.
struct Act {
  Buffer data;
  int h{0}, w{0}, c{0};
  std::size_t pixels() const { return static_cast<std::size_t>(h) * w; }
  float* f() const { return data.as<float>(); }
};

}  // namespace

// ---------------------------------------------------------------------------

struct Session::Impl {
  Bundle bundle;
  SessionTelemetry telemetry;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  Pool pool;
  std::vector<void*> owned;                       // weight allocations
  std::map<std::string, Bf16*, std::less<>> matrices;  // BF16 weights
  std::map<std::string, float*, std::less<>> vectors;  // FP32 biases / norms
  std::map<std::string, float*, std::less<>> matrices_f32;  // FP32 convs
  float* out_modulation{nullptr};                 // [T][2D]
  std::size_t chunk_bytes{256ULL << 20U};         // im2col / score chunks

  ~Impl() {
    pool.Trim();
    for (void* p : owned)
      (void)hipFree(p);
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  template<typename T>
  T* Upload(const void* host, std::size_t bytes) {
    void* p = nullptr;
    Check(hipMalloc(&p, bytes), "weight allocation");
    owned.push_back(p);
    Check(hipMemcpy(p, host, bytes, hipMemcpyHostToDevice), "weight upload");
    telemetry.weight_bytes += bytes;
    return static_cast<T*>(p);
  }

  void LoadFile(const std::filesystem::path& path,
                const std::vector<NamedShape>& tensors) {
    std::string error;
    std::unique_ptr<SafetensorsFile> file = SafetensorsFile::Open(path, &error);
    if (file == nullptr)
      throw std::runtime_error(error);
    std::vector<std::uint8_t> raw;
    std::vector<float> values;
    for (const auto& [name, shape] : tensors) {
      const SafetensorsFile::Entry* entry = file->Find(name);
      if (entry == nullptr || entry->shape != shape)
        throw std::runtime_error(path.string() + ": missing or misshaped " + name);
      const bool matrix = shape.size() >= 2 && !name.ends_with("_table");
      if (matrix && KeepsFp32Operands(name)) {
        if (!file->ReadFloat(name, &values, &error))
          throw std::runtime_error(error);
        matrices_f32[name] = Upload<float>(values.data(), values.size() * 4);
      } else if (matrix && entry->dtype == "BF16") {
        raw.resize(entry->bytes);
        if (!file->ReadRaw(*entry, raw.data(), &error))
          throw std::runtime_error(error);
        matrices[name] = Upload<Bf16>(raw.data(), raw.size());
      } else if (matrix) {
        if (!file->ReadFloat(name, &values, &error))
          throw std::runtime_error(error);
        std::vector<Bf16> converted(values.size());
        for (std::size_t i = 0; i < values.size(); ++i) {
          std::uint32_t u = std::bit_cast<std::uint32_t>(values[i]);
          u += 0x7FFFU + ((u >> 16U) & 1U);
          converted[i] = static_cast<Bf16>(u >> 16U);
        }
        matrices[name] = Upload<Bf16>(converted.data(), converted.size() * 2);
      } else {
        if (!file->ReadFloat(name, &values, &error))
          throw std::runtime_error(error);
        vectors[name] = Upload<float>(values.data(), values.size() * 4);
      }
    }
    // Out-layer modulation for every baked timestep, in double on the host:
    // Linear(SiLU(time_embed_table[t])).
    if (path == bundle.transformer) {
      const DitConfig& c = bundle.dit;
      std::vector<float> table, weight, bias;
      if (!file->ReadFloat("time_embed_table", &table, &error) ||
          !file->ReadFloat("out_layer.modulation.out_layer.weight", &weight,
                           &error) ||
          !file->ReadFloat("out_layer.modulation.out_layer.bias", &bias, &error))
        throw std::runtime_error(error);
      const int t_count = static_cast<int>(c.timesteps.size());
      const int out = 2 * c.model_dim;
      std::vector<float> mod(static_cast<std::size_t>(t_count) * out);
      for (int t = 0; t < t_count; ++t) {
        std::vector<double> te(c.time_dim);
        for (int k = 0; k < c.time_dim; ++k) {
          const double v = table[static_cast<std::size_t>(t) * c.time_dim + k];
          te[k] = v / (1.0 + std::exp(-v));
        }
        for (int o = 0; o < out; ++o) {
          double acc = bias[o];
          for (int k = 0; k < c.time_dim; ++k)
            acc += te[k] * weight[static_cast<std::size_t>(o) * c.time_dim + k];
          mod[static_cast<std::size_t>(t) * out + o] = static_cast<float>(acc);
        }
      }
      out_modulation = Upload<float>(mod.data(), mod.size() * 4);
    }
  }

  Bf16* M(const std::string& name) const {
    const auto it = matrices.find(name);
    if (it == matrices.end())
      throw std::runtime_error("missing weight " + name);
    return it->second;
  }
  float* V(const std::string& name) const {
    const auto it = vectors.find(name);
    if (it == vectors.end())
      throw std::runtime_error("missing vector " + name);
    return it->second;
  }

  // C[rows][out] (FP32) = beta * C + X[rows][in] (BF16, ld in) * W[out][in]^T
  void Gemm(const Bf16* w, const Bf16* x, float* c, int rows, int out, int in,
            float beta, float alpha = 1.0F) {
    Check(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in, &alpha,
                        w, HIP_R_16BF, in, x, HIP_R_16BF, in, &beta, c,
                        HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT),
          "gemm");
  }

  // Same as Gemm with FP32 operands.
  void GemmF32(const float* w, const float* x, float* c, int rows, int out,
               int in, float beta) {
    const float alpha = 1.0F;
    Check(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in, &alpha,
                        w, HIP_R_32F, in, x, HIP_R_32F, in, &beta, c,
                        HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                        HIPBLAS_GEMM_DEFAULT),
          "gemm f32");
  }

  void ToBf16(const float* x, Bf16* y, std::size_t n) {
    ToBf16Kernel<<<Blocks(n, 256), 256, 0, stream>>>(x, y, n);
  }

  // Attention over row-major BF16 q / k / v [n][heads * dim] -> FP32 o.
  void Attention(const Bf16* q, const Bf16* k, const Bf16* v, float* o, int n,
                 int heads, int dim) {
    const int ld = heads * dim;
    const std::size_t per_query = static_cast<std::size_t>(heads) * n * 6;
    int chunk = static_cast<int>(std::max<std::size_t>(
        64, std::min<std::size_t>(n, chunk_bytes / per_query)));
    Buffer scores(&pool, static_cast<std::size_t>(heads) * chunk * n * 4);
    Buffer probs(&pool, static_cast<std::size_t>(heads) * chunk * n * 2);
    const float scale = 1.0F / std::sqrt(static_cast<float>(dim));
    const float one = 1.0F, zero = 0.0F;
    for (int q0 = 0; q0 < n; q0 += chunk) {
      const int qc = std::min(chunk, n - q0);
      Check(hipblasGemmStridedBatchedEx(
                blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, qc, dim, &scale, k,
                HIP_R_16BF, ld, dim, q + static_cast<std::size_t>(q0) * ld,
                HIP_R_16BF, ld, dim, &zero, scores.as<float>(), HIP_R_32F, n,
                static_cast<hipblasStride>(qc) * n, heads, HIPBLAS_COMPUTE_32F,
                HIPBLAS_GEMM_DEFAULT),
            "attention scores");
      SoftmaxRows<256><<<heads * qc, 256, 0, stream>>>(scores.as<float>(),
                                                       probs.as<Bf16>(), n);
      Check(hipblasGemmStridedBatchedEx(
                blas, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, qc, n, &one, v,
                HIP_R_16BF, ld, dim, probs.as<Bf16>(), HIP_R_16BF, n,
                static_cast<hipblasStride>(qc) * n, &zero,
                o + static_cast<std::size_t>(q0) * ld, HIP_R_32F, ld, dim,
                heads, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
            "attention values");
    }
  }

  // ------------------------------------------------------------------ VAE

  struct Stats {
    Buffer mean, rstd;
  };

  Stats GroupStats(const Act& x) {
    constexpr int kSlices = 64;
    Stats s{Buffer(&pool, kGroups * 4), Buffer(&pool, kGroups * 4)};
    Buffer partial(&pool, kGroups * kSlices * 8);
    const int per = x.c / kGroups;
    const dim3 block(std::min(per, 16), 256 / std::min(per, 16));
    const double count = static_cast<double>(x.pixels()) * per;
    GroupPartial<<<dim3(kGroups, kSlices), block, 0, stream>>>(
        x.f(), x.pixels(), x.c, kGroups, nullptr, partial.as<double>(), kSlices);
    GroupFinish<<<1, kGroups, 0, stream>>>(partial.as<double>(), kSlices, count,
                                           s.mean.as<float>(), nullptr, false,
                                           kVaeEpsilon);
    GroupPartial<<<dim3(kGroups, kSlices), block, 0, stream>>>(
        x.f(), x.pixels(), x.c, kGroups, s.mean.as<float>(),
        partial.as<double>(), kSlices);
    GroupFinish<<<1, kGroups, 0, stream>>>(partial.as<double>(), kSlices, count,
                                           nullptr, s.rstd.as<float>(), true,
                                           kVaeEpsilon);
    return s;
  }

  NormArgs Norm(const Stats& s, const std::string& prefix, int channels,
                bool silu) {
    NormArgs n;
    n.mean = s.mean.as<float>();
    n.rstd = s.rstd.as<float>();
    n.gamma = V(prefix + ".weight");
    n.beta = V(prefix + ".bias");
    n.per = channels / kGroups;
    n.silu = silu;
    return n;
  }

  // out += conv(x) (GEMM with beta 1); `out` holds bias (+ residual) already.
  void ConvAccumulate(const Act& x, const std::string& prefix, int mode,
                      const NormArgs* norm, float* out, int out_h, int out_w,
                      int cout) {
    const int kk = mode == 3 ? 1 : 9;
    const std::size_t k_total = static_cast<std::size_t>(x.c) * kk;
    const std::size_t pixels = static_cast<std::size_t>(out_h) * out_w;
    const NormArgs args = norm != nullptr ? *norm : NormArgs{};
    if (const auto f32 = matrices_f32.find(prefix + ".weight");
        f32 != matrices_f32.end()) {
      const std::size_t chunk =
          std::max<std::size_t>(256, chunk_bytes / (k_total * 4));
      Buffer cols(&pool, std::min(chunk, pixels) * k_total * 4);
      for (std::size_t first = 0; first < pixels; first += chunk) {
        const std::size_t count = std::min(chunk, pixels - first);
        Im2col<<<Blocks(count * k_total, 256), 256, 0, stream>>>(
            x.f(), x.h, x.w, x.c, mode, args, cols.as<float>(), first, count,
            out_w);
        GemmF32(f32->second, cols.as<float>(), out + first * cout,
                static_cast<int>(count), cout, static_cast<int>(k_total), 1.0F);
      }
      return;
    }
    const std::size_t chunk =
        std::max<std::size_t>(256, chunk_bytes / (k_total * 2));
    Buffer cols(&pool, std::min(chunk, pixels) * k_total * 2);
    const Bf16* w = M(prefix + ".weight");
    for (std::size_t first = 0; first < pixels; first += chunk) {
      const std::size_t count = std::min(chunk, pixels - first);
      Im2col<<<Blocks(count * k_total, 256), 256, 0, stream>>>(
          x.f(), x.h, x.w, x.c, mode, args, cols.as<Bf16>(), first, count,
          out_w);
      Gemm(w, cols.as<Bf16>(), out + first * cout, static_cast<int>(count), cout,
           static_cast<int>(k_total), 1.0F);
    }
  }

  Act Conv(const Act& x, const std::string& prefix, int cout, int mode,
           const NormArgs* norm = nullptr) {
    Act y;
    y.h = mode == 1 ? x.h * 2 : mode == 2 ? x.h / 2 : x.h;
    y.w = mode == 1 ? x.w * 2 : mode == 2 ? x.w / 2 : x.w;
    y.c = cout;
    y.data = Buffer(&pool, y.pixels() * cout * 4);
    FillBias<<<Blocks(y.pixels() * cout, 256), 256, 0, stream>>>(
        y.f(), V(prefix + ".bias"), nullptr, nullptr, y.pixels(), cout);
    ConvAccumulate(x, prefix, mode, norm, y.f(), y.h, y.w, cout);
    return y;
  }

  Act Resnet(const Act& x, const std::string& p, int cout) {
    Stats s1 = GroupStats(x);
    const NormArgs n1 = Norm(s1, p + "norm1", x.c, true);
    Act h = Conv(x, p + "conv1", cout, 0, &n1);
    Stats s2 = GroupStats(h);
    const NormArgs n2 = Norm(s2, p + "norm2", cout, true);
    Act y;
    y.h = x.h;
    y.w = x.w;
    y.c = cout;
    y.data = Buffer(&pool, y.pixels() * cout * 4);
    const bool shortcut = x.c != cout;
    FillBias<<<Blocks(y.pixels() * cout, 256), 256, 0, stream>>>(
        y.f(), V(p + "conv2.bias"), shortcut ? V(p + "conv_shortcut.bias") : nullptr,
        shortcut ? nullptr : x.f(), y.pixels(), cout);
    if (shortcut)
      ConvAccumulate(x, p + "conv_shortcut", 3, nullptr, y.f(), y.h, y.w, cout);
    ConvAccumulate(h, p + "conv2", 0, &n2, y.f(), y.h, y.w, cout);
    return y;
  }

  Act VaeAttention(const Act& x, const std::string& p) {
    const int c = x.c;
    const int n = static_cast<int>(x.pixels());
    Stats s = GroupStats(x);
    const NormArgs norm = Norm(s, p + "group_norm", c, false);
    Buffer tokens(&pool, x.pixels() * c * 2);
    GroupApply<<<Blocks(x.pixels() * c, 256), 256, 0, stream>>>(
        x.f(), x.pixels() * c, c, norm, tokens.as<Bf16>());
    Buffer f32(&pool, x.pixels() * c * 4);
    Buffer q(&pool, x.pixels() * c * 2), k(&pool, x.pixels() * c * 2),
        v(&pool, x.pixels() * c * 2);
    const std::pair<const char*, Buffer*> projections[] = {
        {"to_q", &q}, {"to_k", &k}, {"to_v", &v}};
    for (const auto& [name, target] : projections) {
      FillBias<<<Blocks(x.pixels() * c, 256), 256, 0, stream>>>(
          f32.as<float>(), V(p + name + ".bias"), nullptr, nullptr, x.pixels(), c);
      Gemm(M(p + name + ".weight"), tokens.as<Bf16>(), f32.as<float>(), n, c, c,
           1.0F);
      ToBf16(f32.as<float>(), target->as<Bf16>(), x.pixels() * c);
    }
    Attention(q.as<Bf16>(), k.as<Bf16>(), v.as<Bf16>(), f32.as<float>(), n, 1, c);
    ToBf16(f32.as<float>(), tokens.as<Bf16>(), x.pixels() * c);
    Act y;
    y.h = x.h;
    y.w = x.w;
    y.c = c;
    y.data = Buffer(&pool, x.pixels() * c * 4);
    FillBias<<<Blocks(x.pixels() * c, 256), 256, 0, stream>>>(
        y.f(), V(p + "to_out.0.bias"), nullptr, x.f(), x.pixels(), c);
    Gemm(M(p + "to_out.0.weight"), tokens.as<Bf16>(), y.f(), n, c, c, 1.0F);
    return y;
  }

  // Planar device rgb [3][H][W] -> planar device latent [16][H/8][W/8].
  void EncodeDevice(const float* rgb, int height, int width, float* latent) {
    const std::vector<int>& ch = bundle.vae_config.channels;
    const int levels = static_cast<int>(ch.size());
    Act x;
    x.h = height;
    x.w = width;
    x.c = 3;
    x.data = Buffer(&pool, x.pixels() * 3 * 4);
    PixelsIn<<<Blocks(x.pixels() * 3, 256), 256, 0, stream>>>(rgb, x.f(),
                                                              x.pixels());
    x = Conv(x, "encoder.conv_in", ch[0], 0);
    for (int i = 0; i < levels; ++i) {
      for (int j = 0; j < bundle.vae_config.layers; ++j)
        x = Resnet(x,
                   "encoder.down_blocks." + std::to_string(i) + ".resnets." +
                       std::to_string(j) + ".",
                   ch[i]);
      if (i < levels - 1)
        x = Conv(x,
                 "encoder.down_blocks." + std::to_string(i) +
                     ".downsamplers.0.conv",
                 ch[i], 2);
    }
    x = Resnet(x, "encoder.mid_block.resnets.0.", ch.back());
    x = VaeAttention(x, "encoder.mid_block.attentions.0.");
    x = Resnet(x, "encoder.mid_block.resnets.1.", ch.back());
    Stats s = GroupStats(x);
    const NormArgs n = Norm(s, "encoder.conv_norm_out", x.c, true);
    x = Conv(x, "encoder.conv_out", 2 * kLatentChannels, 0, &n);
    LatentOut<<<Blocks(x.pixels() * 16, 256), 256, 0, stream>>>(x.f(), latent,
                                                                x.pixels());
  }

  // Planar device latent [16][h][w] -> planar device rgb [3][8h][8w].
  void DecodeDevice(const float* latent, int height, int width, float* rgb) {
    const std::vector<int>& ch = bundle.vae_config.channels;
    const int levels = static_cast<int>(ch.size());
    Act x;
    x.h = height;
    x.w = width;
    x.c = kLatentChannels;
    x.data = Buffer(&pool, x.pixels() * 16 * 4);
    LatentIn<<<Blocks(x.pixels() * 16, 256), 256, 0, stream>>>(latent, x.f(),
                                                               x.pixels());
    x = Conv(x, "decoder.conv_in", ch.back(), 0);
    x = Resnet(x, "decoder.mid_block.resnets.0.", ch.back());
    x = VaeAttention(x, "decoder.mid_block.attentions.0.");
    x = Resnet(x, "decoder.mid_block.resnets.1.", ch.back());
    for (int i = 0; i < levels; ++i) {
      const int c = ch[levels - 1 - i];
      for (int j = 0; j < bundle.vae_config.layers + 1; ++j)
        x = Resnet(x,
                   "decoder.up_blocks." + std::to_string(i) + ".resnets." +
                       std::to_string(j) + ".",
                   c);
      if (i < levels - 1)
        x = Conv(x, "decoder.up_blocks." + std::to_string(i) + ".upsamplers.0.conv",
                 c, 1);
    }
    Stats s = GroupStats(x);
    const NormArgs n = Norm(s, "decoder.conv_norm_out", x.c, true);
    x = Conv(x, "decoder.conv_out", 3, 0, &n);
    PixelsOut<<<Blocks(x.pixels() * 3, 256), 256, 0, stream>>>(x.f(), rgb,
                                                               x.pixels());
  }

  // ------------------------------------------------------------------ DiT

  // Planar device latent z [16][H][W] -> planar device out: v, or x0 = z - t
  // v when `t` > 0.
  void DitDevice(const float* z, int height, int width, int t_index, float t,
                 float* out) {
    const DitConfig& c = bundle.dit;
    const int d = c.model_dim, heads = c.heads();
    const int n = (height / 2) * (width / 2);
    const std::size_t nd = static_cast<std::size_t>(n) * d;
    // RoPE tables for this grid.
    std::vector<float> cs(static_cast<std::size_t>(n) * 64), sn(cs.size());
    for (int i = 0; i < height / 2; ++i)
      for (int j = 0; j < width / 2; ++j)
        for (int p = 0; p < 64; ++p) {
          const double a = RopeAngle(p, i, j);
          cs[static_cast<std::size_t>(i * (width / 2) + j) * 64 + p] =
              static_cast<float>(std::cos(a));
          sn[static_cast<std::size_t>(i * (width / 2) + j) * 64 + p] =
              static_cast<float>(std::sin(a));
        }
    Buffer cosv(&pool, cs.size() * 4), sinv(&pool, sn.size() * 4);
    Check(hipMemcpyAsync(cosv.as<float>(), cs.data(), cs.size() * 4,
                         hipMemcpyHostToDevice, stream), "rope upload");
    Check(hipMemcpyAsync(sinv.as<float>(), sn.data(), sn.size() * 4,
                         hipMemcpyHostToDevice, stream), "rope upload");
    Sync();  // the host tables are pageable and die with this call
    Buffer x(&pool, nd * 4), patches(&pool, static_cast<std::size_t>(n) * 64 * 2);
    Patchify<<<Blocks(static_cast<std::size_t>(n) * 64, 256), 256, 0, stream>>>(
        z, patches.as<Bf16>(), height, width);
    FillBias<<<Blocks(nd, 256), 256, 0, stream>>>(
        x.as<float>(), V("visual_embeddings.in_layer.bias"), nullptr, nullptr, n, d);
    Gemm(M("visual_embeddings.in_layer.weight"), patches.as<Bf16>(),
         x.as<float>(), n, d, kPatchValues, 1.0F);
    Buffer hdn(&pool, nd * 2), qf(&pool, nd * 4), kf(&pool, nd * 4),
        vf(&pool, nd * 4), qb(&pool, nd * 2), kb(&pool, nd * 2),
        vb(&pool, nd * 2);
    Buffer ff(&pool, static_cast<std::size_t>(n) * c.ff_dim * 4),
        ffb(&pool, static_cast<std::size_t>(n) * c.ff_dim * 2);
    const std::size_t table_row = static_cast<std::size_t>(t_index);
    for (int b = 0; b < c.blocks; ++b) {
      const std::string p = "visual_transformer_blocks." + std::to_string(b) + ".";
      const float* m = V(p + "visual_modulation_table") + table_row * 6 * d;
      const float* xbias = V(p + "xattn_bias_table") + table_row * d;
      LayerModulate<256><<<n, 256, 0, stream>>>(x.as<float>(), m, m + d,
                                                hdn.as<Bf16>(), d);
      const std::pair<const char*, Buffer*> proj[] = {
          {"to_query", &qf}, {"to_key", &kf}, {"to_value", &vf}};
      for (const auto& [name, target] : proj) {
        const std::string base = p + "self_attention." + name;
        FillBias<<<Blocks(nd, 256), 256, 0, stream>>>(
            target->as<float>(), V(base + ".bias"), nullptr, nullptr, n, d);
        Gemm(M(base + ".weight"), hdn.as<Bf16>(), target->as<float>(), n, d, d,
             1.0F);
      }
      RmsRope<<<n * heads, 64, 0, stream>>>(
          qf.as<float>(), V(p + "self_attention.query_norm.weight"),
          cosv.as<float>(), sinv.as<float>(), qb.as<Bf16>(), heads);
      RmsRope<<<n * heads, 64, 0, stream>>>(
          kf.as<float>(), V(p + "self_attention.key_norm.weight"),
          cosv.as<float>(), sinv.as<float>(), kb.as<Bf16>(), heads);
      ToBf16(vf.as<float>(), vb.as<Bf16>(), nd);
      Attention(qb.as<Bf16>(), kb.as<Bf16>(), vb.as<Bf16>(), qf.as<float>(), n,
                heads, kHeadDim);
      ToBf16(qf.as<float>(), hdn.as<Bf16>(), nd);
      Gemm(M(p + "self_attention.out_layer.weight"), hdn.as<Bf16>(),
           kf.as<float>(), n, d, d, 0.0F);
      GatedResidual<<<Blocks(nd, 256), 256, 0, stream>>>(
          x.as<float>(), kf.as<float>(), m + 2 * d,
          V(p + "self_attention.out_layer.bias"), xbias, nd, d);
      LayerModulate<256><<<n, 256, 0, stream>>>(x.as<float>(), m + 3 * d,
                                                m + 4 * d, hdn.as<Bf16>(), d);
      Gemm(M(p + "feed_forward.in_layer.weight"), hdn.as<Bf16>(),
           ff.as<float>(), n, c.ff_dim, d, 0.0F);
      GeluBf16<<<Blocks(static_cast<std::size_t>(n) * c.ff_dim, 256), 256, 0,
                 stream>>>(ff.as<float>(), ffb.as<Bf16>(),
                           static_cast<std::size_t>(n) * c.ff_dim);
      Gemm(M(p + "feed_forward.out_layer.weight"), ffb.as<Bf16>(),
           kf.as<float>(), n, d, c.ff_dim, 0.0F);
      GatedResidual<<<Blocks(nd, 256), 256, 0, stream>>>(
          x.as<float>(), kf.as<float>(), m + 5 * d, nullptr, nullptr, nd, d);
    }
    const float* mod = out_modulation + table_row * 2 * d;
    LayerModulate<256><<<n, 256, 0, stream>>>(x.as<float>(), mod, mod + d,
                                              hdn.as<Bf16>(), d);
    Buffer o(&pool, static_cast<std::size_t>(n) * kPatchValues * 4);
    FillBias<<<Blocks(static_cast<std::size_t>(n) * kPatchValues, 256), 256, 0,
               stream>>>(o.as<float>(), V("out_layer.out_layer.bias"), nullptr,
                         nullptr, n, kPatchValues);
    Gemm(M("out_layer.out_layer.weight"), hdn.as<Bf16>(), o.as<float>(), n,
         kPatchValues, d, 1.0F);
    Unpatchify<<<Blocks(static_cast<std::size_t>(16) * height * width, 256), 256,
                 0, stream>>>(o.as<float>(), t > 0.0F ? z : nullptr, t, out,
                              height, width);
  }

  void Sync() { Check(hipStreamSynchronize(stream), "synchronize"); }
};

// ---------------------------------------------------------------------------

Session::Session(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Session::~Session() = default;

std::unique_ptr<Session> Session::Load(const Bundle& bundle, std::string* error) {
  auto impl = std::make_unique<Impl>();
  impl->bundle = bundle;
  const double start = Now();
  try {
    std::size_t free_bytes = 0, total_bytes = 0;
    Check(hipMemGetInfo(&free_bytes, &total_bytes), "memory info");
    constexpr std::size_t kNeed = 12ULL << 30U;  // 7.6 GB weights + tiles
    if (free_bytes < kNeed)
      throw std::runtime_error(
          "not enough free GPU memory for Kandinsky-ImageSR-2.0 (" +
          std::to_string(free_bytes >> 20U) + " MiB free, " +
          std::to_string(kNeed >> 20U) + " MiB needed)");
    Check(hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking),
          "stream");
    Check(hipblasCreate(&impl->blas), "create");
    Check(hipblasSetStream(impl->blas, impl->stream), "stream");
    impl->LoadFile(bundle.transformer, DitTensors(bundle.dit));
    impl->LoadFile(bundle.vae, VaeTensors(bundle.vae_config));
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return nullptr;
  }
  impl->telemetry.load_seconds = Now() - start;
  return std::unique_ptr<Session>(new Session(std::move(impl)));
}

const Bundle& Session::bundle() const { return impl_->bundle; }
const SessionTelemetry& Session::telemetry() const { return impl_->telemetry; }
void Session::ResetTimes() {
  SessionTelemetry& t = impl_->telemetry;
  t.prepare_seconds = t.encode_seconds = t.dit_seconds = t.decode_seconds =
      t.blend_seconds = 0;
  t.tiles = 0;
}

namespace {
template<typename F>
bool Guard(std::string* error, F&& body) {
  try {
    body();
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr)
      *error = e.what();
    return false;
  }
}
}  // namespace

bool Session::Encode(std::span<const float> rgb, int height, int width,
                     std::vector<float>* latent, std::string* error) {
  return Guard(error, [&] {
    if (height % 8 || width % 8 ||
        rgb.size() != static_cast<std::size_t>(3) * height * width)
      throw std::runtime_error("encode input must be [3][8k][8m]");
    Impl& s = *impl_;
    Buffer in(&s.pool, rgb.size() * 4);
    const std::size_t lat = static_cast<std::size_t>(16) * (height / 8) * (width / 8);
    Buffer out(&s.pool, lat * 4);
    Check(hipMemcpyAsync(in.as<float>(), rgb.data(), rgb.size() * 4,
                         hipMemcpyHostToDevice, s.stream), "upload");
    s.EncodeDevice(in.as<float>(), height, width, out.as<float>());
    latent->resize(lat);
    Check(hipMemcpyAsync(latent->data(), out.as<float>(), lat * 4,
                         hipMemcpyDeviceToHost, s.stream), "download");
    s.Sync();
  });
}

bool Session::Dit(std::span<const float> latent, int height, int width,
                  int t_index, std::vector<float>* velocity,
                  std::string* error) {
  return Guard(error, [&] {
    if (height % 2 || width % 2 ||
        latent.size() != static_cast<std::size_t>(16) * height * width ||
        t_index < 0 ||
        t_index >= static_cast<int>(impl_->bundle.dit.timesteps.size()))
      throw std::runtime_error("DiT input must be [16][2k][2m] with a baked t");
    Impl& s = *impl_;
    Buffer in(&s.pool, latent.size() * 4), out(&s.pool, latent.size() * 4);
    Check(hipMemcpyAsync(in.as<float>(), latent.data(), latent.size() * 4,
                         hipMemcpyHostToDevice, s.stream), "upload");
    s.DitDevice(in.as<float>(), height, width, t_index, 0.0F, out.as<float>());
    velocity->resize(latent.size());
    Check(hipMemcpyAsync(velocity->data(), out.as<float>(), latent.size() * 4,
                         hipMemcpyDeviceToHost, s.stream), "download");
    s.Sync();
  });
}

bool Session::Decode(std::span<const float> latent, int height, int width,
                     std::vector<float>* rgb, std::string* error) {
  return Guard(error, [&] {
    if (latent.size() != static_cast<std::size_t>(16) * height * width)
      throw std::runtime_error("decode input must be [16][h][w]");
    Impl& s = *impl_;
    const std::size_t pixels = static_cast<std::size_t>(3) * height * width * 64;
    Buffer in(&s.pool, latent.size() * 4), out(&s.pool, pixels * 4);
    Check(hipMemcpyAsync(in.as<float>(), latent.data(), latent.size() * 4,
                         hipMemcpyHostToDevice, s.stream), "upload");
    s.DecodeDevice(in.as<float>(), height, width, out.as<float>());
    rgb->resize(pixels);
    Check(hipMemcpyAsync(rgb->data(), out.as<float>(), pixels * 4,
                         hipMemcpyDeviceToHost, s.stream), "download");
    s.Sync();
  });
}

bool Session::Upscale(const std::uint8_t* rgb24, int width, int height,
                      int factor, int creativity, std::vector<std::uint8_t>* out,
                      std::string* error,
                      const std::function<void(int, int)>& progress) {
  return Guard(error, [&] {
    Impl& s = *impl_;
    const Bundle& b = s.bundle;
    if (std::find(b.factors.begin(), b.factors.end(), factor) == b.factors.end())
      throw std::runtime_error("Kandinsky-ImageSR supports x1, x2 and x4");
    const std::optional<float> t = CreativityTimestep(factor, creativity);
    if (!t)
      throw std::runtime_error("creativity must be 0..8");
    const int t_index = TimestepIndex(b.dit, *t);
    if (t_index < 0)
      throw std::runtime_error("timestep is not baked into this bundle");
    SessionTelemetry& tel = s.telemetry;
    double mark = Now();
    const std::vector<float> image = PlanarFromRgb8(rgb24, width, height);
    const TilePlan plan = PlanTiles(width, height, factor, b.tile_size, b.overlap);
    TileBlender blender(plan);
    const int ts = b.tile_size, lat = ts / kVaeFactor;
    const std::size_t tile_values = static_cast<std::size_t>(3) * ts * ts;
    const std::size_t lat_values = static_cast<std::size_t>(16) * lat * lat;
    std::vector<float> tile(tile_values), result(tile_values);
    Buffer d_tile(&s.pool, tile_values * 4), d_lat(&s.pool, lat_values * 4),
        d_x0(&s.pool, lat_values * 4);
    const int total = static_cast<int>(plan.tops.size() * plan.lefts.size());
    int done = 0;
    tel.prepare_seconds += Now() - mark;
    for (int r = 0; r < static_cast<int>(plan.tops.size()); ++r)
      for (int c = 0; c < static_cast<int>(plan.lefts.size()); ++c) {
        mark = Now();
        PrepareTile(image.data(), width, height, plan, r, c, tile.data());
        Check(hipMemcpyAsync(d_tile.as<float>(), tile.data(), tile_values * 4,
                             hipMemcpyHostToDevice, s.stream), "tile upload");
        double next = Now();
        tel.prepare_seconds += next - mark;
        mark = next;
        s.EncodeDevice(d_tile.as<float>(), ts, ts, d_lat.as<float>());
        s.Sync();
        next = Now();
        tel.encode_seconds += next - mark;
        mark = next;
        s.DitDevice(d_lat.as<float>(), lat, lat, t_index, *t, d_x0.as<float>());
        s.Sync();
        next = Now();
        tel.dit_seconds += next - mark;
        mark = next;
        s.DecodeDevice(d_x0.as<float>(), lat, lat, d_tile.as<float>());
        Check(hipMemcpyAsync(result.data(), d_tile.as<float>(), tile_values * 4,
                             hipMemcpyDeviceToHost, s.stream), "tile download");
        s.Sync();
        next = Now();
        tel.decode_seconds += next - mark;
        mark = next;
        blender.Add(r, c, result.data());
        tel.blend_seconds += Now() - mark;
        ++tel.tiles;
        if (progress)
          progress(++done, total);
      }
    mark = Now();
    *out = blender.FinishRgb8(width, height);
    tel.blend_seconds += Now() - mark;
  });
}

}  // namespace gufo::models::kandinsky_sr
