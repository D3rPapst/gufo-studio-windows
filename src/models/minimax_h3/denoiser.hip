#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/platform/os_info.hpp>
#include "src/models/minimax_h3/denoiser.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/models/minimax_h3/lora.hpp"
#include "src/models/minimax_h3/sparse_plan.hpp"
#include "src/models/minimax_h3/stage_cache.hpp"
#include "src/models/minimax_h3/stage_profile.hip.hpp"

namespace gufo::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kWeightStagingBytes = 16ULL << 20U;
constexpr std::size_t kTensorSector = 4096;
constexpr std::size_t kTensorStagingSlack = 2U * kTensorSector;
constexpr std::size_t kTimeInputWidth = 256;
constexpr std::size_t kTimeHiddenWidth = 5376;
constexpr std::size_t kTimeOutputWidth = 2688;
constexpr std::size_t kDitModalities = 3;
constexpr std::size_t kFinalModulationSlots = 2;
constexpr std::size_t kBlockModulationWidth =
    kDitModalities * kDitModulationSlots * kDitHiddenSize;
constexpr std::size_t kFinalModulationWidth =
    kFinalModulationSlots * kDitHiddenSize;
constexpr std::size_t kRopeFrequencies = 16;
constexpr std::size_t kMaximumRetainedGateRankingBytes = 512ULL << 20U;
constexpr rocblas_int kGfx1151RocblasBf16Solution = -1162085109;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

// GUFO_H3_TRACE=1 prints denoiser setup stages to stderr.
void Trace(const char* stage) {
  TraceStage(stage);
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string HipError(std::string_view operation, hipError_t status) {
  return std::string(operation) + ": " + hipGetErrorString(status);
}

std::uint16_t ToBf16(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return static_cast<std::uint16_t>(bits >> 16U);
}

bool ValidateTarget(int* device, std::string* error) {
  hipError_t status = hipGetDevice(device);
  if (status != hipSuccess) {
    SetError(error, HipError("hipGetDevice", status));
    return false;
  }
  hipDeviceProp_t properties{};
  status = hipGetDeviceProperties(&properties, *device);
  if (status != hipSuccess) {
    SetError(error, HipError("hipGetDeviceProperties", status));
    return false;
  }
  if (!std::string_view(properties.gcnArchName).starts_with("gfx1151") ||
      properties.integrated == 0) {
    SetError(error,
             "MiniMax H3 denoising supports only integrated gfx1151 Gufo "
             "Halo; detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  return true;
}

using Faults = platform::PageFaults;
Faults ReadFaults() {
  return platform::ReadPageFaults();
}

std::uint64_t ReadSwapBytes() {
  std::ifstream status("/proc/self/status");
  std::string key;
  std::uint64_t kib = 0;
  std::string unit;
  while (status >> key) {
    if (key == "VmSwap:") {
      status >> kib >> unit;
      return kib * 1024ULL;
    }
    status.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
  }
  return 0;
}

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
    }
    return *this;
  }

  bool Allocate(std::size_t bytes, std::string* error) {
    Reset();
    if (bytes == 0) {
      return true;
    }
    const hipError_t status = hipMalloc(&data_, bytes);
    if (status != hipSuccess) {
      (void)hipGetLastError();  // no stale error for a later peek
      SetError(error, HipError("hipMalloc MiniMax H3 denoiser (" +
                                   std::to_string(bytes >> 20U) + " MiB)",
                               status));
      return false;
    }
    bytes_ = bytes;
    return true;
  }

  void Reset() noexcept {
    if (data_ != nullptr) {
      (void)hipFree(data_);
      data_ = nullptr;
    }
    bytes_ = 0;
  }

  template<typename T>
  [[nodiscard]] T* As() noexcept {
    return static_cast<T*>(data_);
  }
  template<typename T>
  [[nodiscard]] const T* As() const noexcept {
    return static_cast<const T*>(data_);
  }
  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

private:
  void* data_{nullptr};
  std::size_t bytes_{0};
};

bool HasShape(const TensorDescriptor& descriptor, DType dtype,
              std::initializer_list<std::uint64_t> shape) {
  return descriptor.dtype == dtype &&
         descriptor.shape ==
             std::vector<std::uint64_t>(shape.begin(), shape.end());
}

const TensorDescriptor* RequireTensor(
    const ModelInventory& inventory, std::string_view name, DType dtype,
    std::initializer_list<std::uint64_t> shape, std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    SetError(error,
             "MiniMax H3 denoiser tensor is missing: " + std::string(name));
    return nullptr;
  }
  if (!HasShape(*descriptor, dtype, shape)) {
    SetError(error, "MiniMax H3 denoiser tensor contract differs: " +
                        std::string(name));
    return nullptr;
  }
  return descriptor;
}

bool LoadTensor(const ModelInventory& inventory,
                const TensorDescriptor& descriptor, int device,
                hipStream_t stream, void* staging, std::size_t staging_bytes,
                const CancellationToken* cancellation, DeviceBuffer* output,
                std::string* error) {
  if (descriptor.payload_bytes > std::numeric_limits<std::size_t>::max() ||
      !output->Allocate(static_cast<std::size_t>(descriptor.payload_bytes),
                        error)) {
    return false;
  }
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 shard " + path.string() + ": " +
                        open_error);
    output->Reset();
    return false;
  }
  const std::size_t bytes = output->bytes();
  std::size_t copied = 0;
  bool success = true;
  while (copied < bytes) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 tensor load cancelled");
      success = false;
      break;
    }
    const std::size_t chunk = std::min(staging_bytes, bytes - copied);
    std::size_t read_bytes = 0;
    std::size_t lead = 0;
    // Each chunk is read as its sector-aligned superset with unbuffered
    // parallel readers (the staging buffer has kTensorStagingSlack spare
    // bytes). GUFO_H3_PARALLEL_TENSOR_READ=0 keeps one buffered stream.
    static const bool parallel_read = [] {
      const char* value = std::getenv("GUFO_H3_PARALLEL_TENSOR_READ");
      return value == nullptr || std::atoi(value) != 0;
    }();
    if (parallel_read) {
      const std::uint64_t position = descriptor.file_offset + copied;
      const std::uint64_t aligned = position / kTensorSector * kTensorSector;
      lead = static_cast<std::size_t>(position - aligned);
      const std::size_t span =
          (lead + chunk + kTensorSector - 1U) / kTensorSector * kTensorSector;
      if (platform::ReadFileParallel(file, staging, span, aligned) <
          lead + chunk) {
        SetError(error,
                 "short read loading MiniMax H3 tensor " + descriptor.name);
        success = false;
        break;
      }
      read_bytes = chunk;
    }
    while (read_bytes < chunk) {
      const std::size_t result = platform::ReadFileAt(
          file, static_cast<std::byte*>(staging) + read_bytes,
          chunk - read_bytes, descriptor.file_offset + copied + read_bytes);
      if (result == 0) {
        SetError(error,
                 "short read loading MiniMax H3 tensor " + descriptor.name);
        success = false;
        break;
      }
      read_bytes += static_cast<std::size_t>(result);
    }
    if (!success) {
      break;
    }
    hipError_t status = hipSetDevice(device);
    if (status == hipSuccess) {
      status = hipMemcpyAsync(static_cast<std::byte*>(output->data()) + copied,
                              static_cast<const std::byte*>(staging) + lead,
                              chunk, hipMemcpyHostToDevice, stream);
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("copy MiniMax H3 tensor", status));
      success = false;
      break;
    }
    copied += chunk;
  }
  platform::CloseFile(file);
  if (!success) {
    output->Reset();
  }
  return success;
}

bool ReadTensorHost(const ModelInventory& inventory,
                    const TensorDescriptor& descriptor, void* output,
                    std::size_t bytes, std::string* error) {
  if (bytes != descriptor.payload_bytes) {
    SetError(error, "invalid MiniMax H3 host tensor read size");
    return false;
  }
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 shard " + path.string() + ": " +
                        open_error);
    return false;
  }
  std::size_t completed = 0;
  while (completed < bytes) {
    const std::size_t result = platform::ReadFileAt(
        file, static_cast<std::byte*>(output) + completed, bytes - completed,
        descriptor.file_offset + completed);
    if (result == 0) {
      platform::CloseFile(file);
      SetError(error,
               "short host read loading MiniMax H3 tensor " + descriptor.name);
      return false;
    }
    completed += static_cast<std::size_t>(result);
  }
  platform::CloseFile(file);
  return true;
}

bool CheckLaunch(std::string_view operation, std::string* error) {
  const hipError_t status = hipPeekAtLastError();
  if (status == hipSuccess) {
    return true;
  }
  SetError(error, HipError(operation, status));
  return false;
}

class Bf16Gemm {
private:
  struct Plan {
    std::size_t batch{0};
    std::size_t rows{0};
    std::size_t columns{0};
    bool selected{false};
  };

public:
  Bf16Gemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
    plans_.reserve(8);
  }
  ~Bf16Gemm() { Reset(); }
  void Reset() noexcept {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
      handle_ = nullptr;
    }
    plans_.clear();
  }
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;

  bool Select(const std::uint16_t* weight, const std::uint16_t* input,
              std::uint16_t* output, DeviceBuffer* reference,
              DeviceBuffer* first_mismatch, std::size_t batch, std::size_t rows,
              std::size_t columns, hipStream_t stream, std::string* error) {
    if (!Prepare(batch, rows, columns, error) ||
        !reference->Allocate(batch * rows * sizeof(std::uint16_t), error) ||
        !first_mismatch->Allocate(sizeof(unsigned long long), error) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot prepare MiniMax H3 deterministic BF16 GEMM");
      return false;
    }
    if (Execute(weight, input, output, batch, rows, columns) !=
        rocblas_status_success) {
      // Solution indices belong to a rocBLAS database, not to a matrix
      // shape. Validate the current library's default when that database
      // no longer contains the pinned index (as the DiT GEMM does).
      solution_index_ = 0;
      if (Execute(weight, input, output, batch, rows, columns) !=
          rocblas_status_success) {
        SetError(error,
                 "pinned gfx1151 MiniMax H3 BF16 GEMM solution is unavailable");
        return false;
      }
    }
    hipError_t status =
        hipMemcpyAsync(reference->data(), output, reference->bytes(),
                       hipMemcpyDeviceToDevice, stream);
    if (status == hipSuccess && Execute(weight, input, output, batch, rows,
                                        columns) != rocblas_status_success) {
      status = hipErrorUnknown;
    }
    if (status == hipSuccess) {
      status = hipMemsetAsync(first_mismatch->data(), 0xFF,
                              first_mismatch->bytes(), stream);
    }
    if (status == hipSuccess) {
      dit_ops::LaunchFirstMismatch(
          reference->As<std::uint16_t>(), output, batch * rows,
          first_mismatch->As<unsigned long long>(), stream);
      status = hipPeekAtLastError();
    }
    unsigned long long mismatch = 0;
    if (status == hipSuccess) {
      status = hipMemcpyAsync(&mismatch, first_mismatch->data(),
                              sizeof(mismatch), hipMemcpyDeviceToHost, stream);
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    reference->Reset();
    first_mismatch->Reset();
    if (status != hipSuccess) {
      SetError(error, HipError("validate MiniMax H3 BF16 GEMM", status));
      return false;
    }
    if (mismatch != std::numeric_limits<unsigned long long>::max()) {
      SetError(error, "MiniMax H3 BF16 GEMM is not byte deterministic");
      return false;
    }
    Find(batch, rows, columns)->selected = true;
    return true;
  }

  bool Run(const std::uint16_t* weight, const std::uint16_t* input,
           std::uint16_t* output, std::size_t batch, std::size_t rows,
           std::size_t columns, hipStream_t stream, std::string* error) {
    Plan* plan = Find(batch, rows, columns);
    if (plan == nullptr || !plan->selected ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "MiniMax H3 BF16 GEMM plan is not selected");
      return false;
    }
    const rocblas_status status =
        Execute(weight, input, output, batch, rows, columns);
    if (status != rocblas_status_success) {
      SetError(error, "MiniMax H3 BF16 GEMM dispatch failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  bool Prepare(std::size_t batch, std::size_t rows, std::size_t columns,
               std::string* error) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max())) {
      SetError(error, "invalid MiniMax H3 BF16 GEMM dimensions");
      return false;
    }
    if (Find(batch, rows, columns) == nullptr) {
      plans_.push_back({batch, rows, columns, false});
    }
    return true;
  }

  Plan* Find(std::size_t batch, std::size_t rows, std::size_t columns) {
    for (Plan& plan : plans_) {
      if (plan.batch == batch && plan.rows == rows && plan.columns == columns) {
        return &plan;
      }
    }
    return nullptr;
  }

  rocblas_status Execute(const std::uint16_t* weight,
                         const std::uint16_t* input, std::uint16_t* output,
                         std::size_t batch, std::size_t rows,
                         std::size_t columns) const {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    return rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(rows), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(columns), &alpha, weight,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), input,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), &beta,
        output, rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows), output,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows),
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        solution_index_, 0);
  }

  rocblas_handle handle_{nullptr};
  std::vector<Plan> plans_;
  rocblas_int solution_index_{kGfx1151RocblasBf16Solution};
};

class F32Gemm {
public:
  F32Gemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
  }
  ~F32Gemm() {
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
    }
  }
  F32Gemm(const F32Gemm&) = delete;
  F32Gemm& operator=(const F32Gemm&) = delete;

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    std::size_t bytes = 0;
    if (handle_ != nullptr)
      (void)rocblas_get_device_memory_size(handle_, &bytes);
    return bytes;
  }

  bool Run(const float* weight, const float* input, float* output,
           std::size_t batch, std::size_t rows, std::size_t columns,
           hipStream_t stream, std::string* error) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "invalid MiniMax H3 F32 projection GEMM");
      return false;
    }
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    const rocblas_status status = rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(rows), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(columns), &alpha, weight,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(columns), input,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(columns), &beta,
        output, rocblas_datatype_f32_r, static_cast<rocblas_int>(rows), output,
        rocblas_datatype_f32_r, static_cast<rocblas_int>(rows),
        rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (status != rocblas_status_success) {
      SetError(error, "MiniMax H3 F32 projection GEMM failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  rocblas_handle handle_{nullptr};
};

struct RefinerWeights {
  DeviceBuffer norm1;
  DeviceBuffer norm2;
  DeviceBuffer qkv;
  DeviceBuffer query_norm;
  DeviceBuffer key_norm;
  DeviceBuffer output;
  DeviceBuffer fc1;
  DeviceBuffer fc2;
};

bool LoadRefinerBlock(const ModelInventory& inventory, std::size_t block,
                      int device, hipStream_t stream, void* staging,
                      const CancellationToken* cancellation,
                      const LoraAdapter* lora, RefinerWeights* weights,
                      std::uint64_t* loaded_bytes, std::string* error) {
  const std::string prefix =
      "token_refiner.blocks." + std::to_string(block) + ".";
  const std::array<const TensorDescriptor*, 8> tensors = {
      RequireTensor(inventory, prefix + "norm1.weight", DType::kBFloat16,
                    {kDitHiddenSize}, error),
      RequireTensor(inventory, prefix + "norm2.weight", DType::kBFloat16,
                    {kDitHiddenSize}, error),
      RequireTensor(inventory, prefix + "attn.qkv_proj.weight",
                    DType::kBFloat16, {kDitAttentionWidth * 3U, kDitHiddenSize},
                    error),
      RequireTensor(inventory, prefix + "attn.q_norm.weight", DType::kBFloat16,
                    {kDitHeadDimension}, error),
      RequireTensor(inventory, prefix + "attn.k_norm.weight", DType::kBFloat16,
                    {kDitHeadDimension}, error),
      RequireTensor(inventory, prefix + "attn.out_proj.weight",
                    DType::kBFloat16, {kDitHiddenSize, kDitAttentionWidth},
                    error),
      RequireTensor(inventory, prefix + "mlp.fc1.weight", DType::kBFloat16,
                    {kDitFeedForwardSize * 2U, kDitHiddenSize}, error),
      RequireTensor(inventory, prefix + "mlp.fc2.weight", DType::kBFloat16,
                    {kDitHiddenSize, kDitFeedForwardSize}, error),
  };
  if (std::ranges::any_of(tensors, [](const TensorDescriptor* value) {
        return value == nullptr;
      })) {
    return false;
  }
  const std::array<DeviceBuffer*, 8> buffers = {
      &weights->norm1,    &weights->norm2,  &weights->qkv, &weights->query_norm,
      &weights->key_norm, &weights->output, &weights->fc1, &weights->fc2,
  };
  for (std::size_t index = 0; index < tensors.size(); ++index) {
    if (!LoadTensor(inventory, *tensors[index], device, stream, staging,
                    kWeightStagingBytes, cancellation, buffers[index], error)) {
      return false;
    }
    *loaded_bytes += tensors[index]->payload_bytes;
  }
  return MergeLoraModule(lora, prefix + "attn.qkv_proj", weights->qkv.data(),
                         kDitAttentionWidth * 3U, kDitHiddenSize, stream,
                         error) &&
         MergeLoraModule(lora, prefix + "attn.out_proj", weights->output.data(),
                         kDitHiddenSize, kDitAttentionWidth, stream, error) &&
         MergeLoraModule(lora, prefix + "mlp.fc1", weights->fc1.data(),
                         kDitFeedForwardSize * 2U, kDitHiddenSize, stream,
                         error) &&
         MergeLoraModule(lora, prefix + "mlp.fc2", weights->fc2.data(),
                         kDitHiddenSize, kDitFeedForwardSize, stream, error);
}

bool IsFinite(std::span<const float> values, std::string_view name,
              std::string* first_non_finite) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (!std::isfinite(values[index])) {
      *first_non_finite = std::string(name) + "[" + std::to_string(index) + "]";
      return false;
    }
  }
  return true;
}

// Fun-ControlNet: trunk += scale * skip (BF16, rounded once like
// torch's add_(skip, alpha=scale)).
static __global__ void ScaledAddBf16Kernel(std::uint16_t* values,
                                           const std::uint16_t* skip,
                                           float scale, std::size_t elements) {
  const std::size_t index =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < elements) {
    values[index] = dit_ops::FloatToBf16(
        dit_ops::Bf16ToFloat(values[index]) +
        scale * dit_ops::Bf16ToFloat(skip[index]));
  }
}

void LaunchScaledAddBf16(std::uint16_t* values, const std::uint16_t* skip,
                         float scale, std::size_t elements,
                         hipStream_t stream) {
  if (elements == 0) {
    return;
  }
  constexpr std::size_t kThreads = 256;
  hipLaunchKernelGGL(ScaledAddBf16Kernel,
                     dim3((elements + kThreads - 1U) / kThreads),
                     dim3(kThreads), 0, stream, values, skip, scale, elements);
}

// GUFO_H3_CONTROL_DUMP=<directory>: raw device tensors of one forward
// (GUFO_H3_CONTROL_DUMP_STEP, default 0) for the PyTorch oracle.
bool DumpDevice(const char* name, const void* device, std::size_t bytes,
                hipStream_t stream) {
  const char* directory = std::getenv("GUFO_H3_CONTROL_DUMP");
  if (directory == nullptr || *directory == '\0') {
    return true;
  }
  std::vector<std::byte> host(bytes);
  if (hipStreamSynchronize(stream) != hipSuccess ||
      hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost) !=
          hipSuccess) {
    return false;
  }
  std::ofstream file(std::string(directory) + "/" + name + ".bin",
                     std::ios::binary);
  file.write(reinterpret_cast<const char*>(host.data()),
             static_cast<std::streamsize>(bytes));
  return static_cast<bool>(file);
}

template <typename T>
bool DumpHost(const char* name, std::span<const T> values) {
  const char* directory = std::getenv("GUFO_H3_CONTROL_DUMP");
  if (directory == nullptr || *directory == '\0') {
    return true;
  }
  std::ofstream file(std::string(directory) + "/" + name + ".bin",
                     std::ios::binary);
  file.write(reinterpret_cast<const char*>(values.data()),
             static_cast<std::streamsize>(values.size_bytes()));
  return static_cast<bool>(file);
}

// Rows per pass of the F32 projection scratch; GUFO_H3_PROJECTION_CHUNK_ROWS
// overrides (0: every row in one pass).
std::size_t ProjectionChunkRows() {
  static const std::size_t rows = [] {
    const char* value = std::getenv("GUFO_H3_PROJECTION_CHUNK_ROWS");
    if (value == nullptr || *value == '\0') {
      return kH3ProjectionChunkRows;
    }
    const long long parsed = std::atoll(value);
    return parsed <= 0 ? std::numeric_limits<std::size_t>::max()
                       : static_cast<std::size_t>(parsed);
  }();
  return rows;
}

int ControlDumpStep() {
  const char* directory = std::getenv("GUFO_H3_CONTROL_DUMP");
  if (directory == nullptr || *directory == '\0') {
    return -1;
  }
  const char* step = std::getenv("GUFO_H3_CONTROL_DUMP_STEP");
  return step == nullptr ? 0 : std::atoi(step);
}

}  // namespace

struct DenoiserSession::Impl {
  const ModelInventory* inventory{nullptr};
  // MiniMax-H3-Image: no audio rows, PDD head per step.
  bool image{false};
  GenerationGeometry geometry;
  PackedLayout layout;
  SigmaSchedule schedule;
  TimeRowSchedule time_rows;
  std::vector<EulerStepPlan> euler_plan;
  std::vector<std::uint8_t> text_tags;
  std::vector<std::vector<std::uint32_t>> row_maps;
  std::vector<std::uint16_t> refined_text_host;
  std::vector<std::uint16_t> block0_modulation_host;
  std::vector<std::uint16_t> final_modulation_host;
  std::vector<float> video_rows_host;
  std::vector<float> audio_rows_host;
  std::vector<float> condition_rows_host;
  models::PreviewHook preview;
  std::vector<float> audio_condition_rows_host;
  // Audio noise mask: packed source rows ([2T][32], track-major) and the
  // [begin, end) row ranges they hold clean (empty: none).
  std::vector<float> audio_keep_rows_host;
  std::vector<std::pair<std::size_t, std::size_t>> audio_keep_ranges;
  const LoraAdapter* lora{nullptr};
  std::vector<std::unique_ptr<DitBlockSession>> blocks;
  std::vector<double> forward_history;

  int device{0};
  hipStream_t stream{nullptr};
  void* staging{nullptr};
  Bf16Gemm gemm;
  F32Gemm projection_gemm;

  DeviceBuffer video_patch_weight;
  DeviceBuffer video_patch_bias;
  DeviceBuffer audio_patch_weight;
  DeviceBuffer audio_patch_bias;
  DeviceBuffer final_norm_weight;
  DeviceBuffer final_video_weight;
  DeviceBuffer final_video_bias;
  DeviceBuffer final_audio_weight;
  DeviceBuffer final_audio_bias;
  DeviceBuffer final_modulation;

  DeviceBuffer video_sample;
  DeviceBuffer audio_sample;
  DeviceBuffer condition_sample;
  DeviceBuffer audio_condition_sample;
  DeviceBuffer audio_keep_sample;
  DeviceBuffer projection_scratch_f32;
  // Rows the F32 scratch holds (ProjectRows, ProjectFinalHead).
  std::size_t projection_chunk_rows{kH3ProjectionChunkRows};
  DeviceBuffer hidden_device;
  DeviceBuffer block_row_map;
  DeviceBuffer video_velocity_f32;
  DeviceBuffer audio_velocity_f32;
  DeviceBuffer previous_video_velocity_f32;
  DeviceBuffer previous_audio_velocity_f32;

  DenoiserTelemetry base_telemetry;
  std::optional<StageCacheOptions> stage_cache;
  std::string adaln_cache_key;
  std::vector<std::vector<std::uint16_t>> adaln_cached;
  std::vector<std::vector<std::uint16_t>> adaln_recorded;
  bool adaln_cache_hit{false};
  int active_blocks{static_cast<int>(kDitBlocks)};
  int reuse_interval{1};
  bool row_parallel_attention{true};

  // Block-sparse attention (sparse_plan.hpp, experimental, GUFO_H3_SPARSE):
  // the permuted row order and its inverse on the device; sparse_run points
  // at them while the job is eligible.
  SparseAttentionConfig sparse_config;
  bool sparse_requested{true};
  DeviceBuffer sparse_order;
  DeviceBuffer sparse_position;
  DitSparseRun sparse_run;
  bool sparse_ready{false};

  // Fun-ControlNet (ComfyUI MiniMaxH3FunControlNetApply).
  const DenoiserControl* control{nullptr};
  std::vector<std::size_t> control_layers;
  std::vector<std::unique_ptr<DitBlockSession>> control_blocks;
  std::vector<std::uint8_t> control_active;
  std::unique_ptr<Bf16Gemm> control_gemm;
  DeviceBuffer control_in_weight;
  DeviceBuffer control_in_bias;
  DeviceBuffer control_before_weight;
  DeviceBuffer control_before_bias;
  std::vector<DeviceBuffer> control_after_weight;
  std::vector<DeviceBuffer> control_after_bias;
  DeviceBuffer control_rows_device;
  DeviceBuffer control_pristine;
  DeviceBuffer control_stream;
  DeviceBuffer control_skip;
  // Control blocks [0, control_resident) are in control_blocks; the others
  // take turns in control_slot (PrepareControlSlot), with their host
  // modulations in control_modulations.
  std::size_t control_resident{0};
  std::unique_ptr<DitBlockSession> control_slot;
  int control_slot_index{-1};
  std::vector<std::vector<std::uint16_t>> control_modulations;
  hipEvent_t control_slot_done{nullptr};
  bool control_slot_pending{false};

  // Base block streaming (DenoiserOptions::dit_resident_blocks): `blocks`
  // holds the first selected blocks; the selected blocks after them
  // (dit_streamed, with their host modulations) take turns in dit_slots,
  // streamed block k in slot k % slots (PrepareBlockSlot).
  struct BlockSlot {
    std::unique_ptr<DitBlockSession> session;
    int block{-1};
    hipEvent_t done{nullptr};
    bool pending{false};
  };
  std::size_t dit_resident{kDitBlocks};
  std::size_t dit_slot_count{2};
  std::vector<std::size_t> dit_streamed;
  std::vector<std::vector<std::uint16_t>> dit_streamed_modulations;
  std::vector<BlockSlot> dit_slots;

  bool LoadFrom(const ModelInventory& source, const TensorDescriptor& descriptor,
                DeviceBuffer* output, const CancellationToken* cancellation,
                std::string* error) {
    if (!LoadTensor(source, descriptor, device, stream, staging,
                    kWeightStagingBytes, cancellation, output, error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
    base_telemetry.control_weight_bytes += descriptor.payload_bytes;
    return true;
  }

  // Device bytes of one control block's DiT weights (plus its modulation).
  static std::uint64_t ControlBlockBytes(const ModelInventory& patch,
                                         std::size_t modulation_rows) {
    static constexpr const char* kNames[] = {
        "norm1.weight",        "norm2.weight",        "attn.to_q.weight",
        "attn.to_k.weight",    "attn.to_v.weight",    "attn.norm_q.weight",
        "attn.norm_k.weight",  "attn.to_out.0.weight", "ff.net.0.proj.weight",
        "ff.net.2.weight"};
    std::uint64_t bytes = static_cast<std::uint64_t>(modulation_rows) *
                          kDitModulationSlots * kDitHiddenSize *
                          sizeof(std::uint16_t);
    for (const char* name : kNames) {
      if (const TensorDescriptor* descriptor =
              patch.FindTensor(std::string("control_blocks.0.") + name)) {
        bytes += descriptor->payload_bytes;
      }
    }
    return bytes;
  }

  // How many control blocks stay on the device; the rest take turns in one
  // reloaded slot (RunControl). GUFO_H3_CONTROL_RESIDENT=<n> forces n;
  // GUFO_H3_CONTROL_RESERVE_MIB=<m> keeps as many as fit while m MiB stay
  // free for the heads, the I/O buffers and the driver. Without either, all
  // blocks stay resident as before 2.2.16: on the 64 GB Strix Halo the
  // automatic split with an 8704 MiB reserve ran out of memory even for a
  // 256 x 256 control job (hipMalloc failed with 8.5 GiB still reported
  // free), so streaming stays opt-in until its budget is measured.
  std::size_t ControlResidentBlocks(std::size_t count,
                                    std::uint64_t block_bytes) {
    if (const char* forced = std::getenv("GUFO_H3_CONTROL_RESIDENT")) {
      const long value = std::strtol(forced, nullptr, 10);
      return static_cast<std::size_t>(
          std::clamp<long>(value, 0L, static_cast<long>(count)));
    }
    const char* value = std::getenv("GUFO_H3_CONTROL_RESERVE_MIB");
    if (value == nullptr || *value == '\0') {
      return count;
    }
    const std::uint64_t reserve =
        static_cast<std::uint64_t>(
            std::max(0LL, std::strtoll(value, nullptr, 10)))
        << 20U;
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) != hipSuccess) {
      (void)hipGetLastError();
      return count;  // unknown: keep the previous behaviour
    }
    const std::uint64_t budget =
        free_bytes > reserve ? free_bytes - reserve : 0U;
    // Per block: its weights plus allocation and per-session overhead.
    const std::uint64_t per_block = block_bytes + (32ULL << 20U);
    const std::uint64_t fit = budget / per_block;
    if (fit >= count) {
      return count;
    }
    // One block's room goes to the shared slot; streaming a single block
    // through a slot would save nothing.
    const std::size_t resident =
        fit >= 1U ? static_cast<std::size_t>(fit) - 1U : 0U;
    return resident + 1U >= count ? count : resident;
  }

  bool LoadControl(DeviceBuffer& time_embedding,
                   std::span<const std::uint16_t> rope_cos,
                   std::span<const std::uint16_t> rope_sin,
                   const std::shared_ptr<DitBlockWorkspace>& workspace,
                   const CancellationToken* cancellation, std::string* error) {
    if (control == nullptr) {
      return true;
    }
    const auto begin = Clock::now();
    if (control->inventory == nullptr) {
      SetError(error, "MiniMax H3 control patch has no checkpoint");
      return false;
    }
    const ModelInventory& patch = *control->inventory;
    const std::size_t count = CountControlBlocks(patch);
    control_layers = ControlInjectionLayers(count);
    if (count == 0 || control_layers.size() != count) {
      SetError(error, "MiniMax H3 control checkpoint has no usable blocks");
      return false;
    }
    const std::size_t columns = control->columns;
    if (columns == 0 ||
        control->rows.size() != layout.video_target_rows * columns) {
      SetError(error, "MiniMax H3 control rows differ from the layout");
      return false;
    }
    const TensorDescriptor* in_weight =
        RequireTensor(patch, "control_proj_in.weight", DType::kFloat32,
                      {kDitHiddenSize, columns}, error);
    const TensorDescriptor* in_bias =
        RequireTensor(patch, "control_proj_in.bias", DType::kFloat32,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* before_weight =
        RequireTensor(patch, "control_blocks.0.before_proj.weight",
                      DType::kBFloat16, {kDitHiddenSize, kDitHiddenSize}, error);
    const TensorDescriptor* before_bias =
        RequireTensor(patch, "control_blocks.0.before_proj.bias",
                      DType::kBFloat16, {kDitHiddenSize}, error);
    if (in_weight == nullptr || in_bias == nullptr ||
        before_weight == nullptr || before_bias == nullptr ||
        !LoadFrom(patch, *in_weight, &control_in_weight, cancellation, error) ||
        !LoadFrom(patch, *in_bias, &control_in_bias, cancellation, error) ||
        !LoadFrom(patch, *before_weight, &control_before_weight, cancellation,
                  error) ||
        !LoadFrom(patch, *before_bias, &control_before_bias, cancellation,
                  error)) {
      return false;
    }
    if (time_embedding.bytes() == 0 &&
        !BuildTimeEmbedding(&time_embedding, cancellation, error)) {
      return false;
    }
    control_after_weight.resize(count);
    control_after_bias.resize(count);
    for (std::size_t index = 0; index < count; ++index) {
      const std::string prefix =
          "control_blocks." + std::to_string(index) + ".";
      const TensorDescriptor* after_weight =
          RequireTensor(patch, prefix + "after_proj.weight", DType::kBFloat16,
                        {kDitHiddenSize, kDitHiddenSize}, error);
      const TensorDescriptor* after_bias =
          RequireTensor(patch, prefix + "after_proj.bias", DType::kBFloat16,
                        {kDitHiddenSize}, error);
      if (after_weight == nullptr || after_bias == nullptr ||
          !LoadFrom(patch, *after_weight, &control_after_weight[index],
                    cancellation, error) ||
          !LoadFrom(patch, *after_bias, &control_after_bias[index],
                    cancellation, error)) {
        return false;
      }
    }
    // The row-sized buffers and the before/after GEMM plan come first, so
    // the residency budget below sees what is left for the blocks.
    const std::size_t hidden_bytes =
        layout.rows() * kDitHiddenSize * sizeof(std::uint16_t);
    if (!control_rows_device.Allocate(control->rows.size_bytes(), error) ||
        !control_pristine.Allocate(hidden_bytes, error) ||
        !control_stream.Allocate(hidden_bytes, error) ||
        !control_skip.Allocate(hidden_bytes, error) ||
        !CopyAsync(control_rows_device.data(), control->rows.data(),
                   control->rows.size_bytes(), hipMemcpyHostToDevice,
                   "copy H3 control rows", error)) {
      return false;
    }
    base_telemetry.persistent_bytes += control_rows_device.bytes();
    base_telemetry.scratch_bytes += 3U * hidden_bytes;
    // Fill the trunk-sized buffers before the deterministic GEMM check.
    dit_ops::LaunchFillBf16Pattern(control_stream.As<std::uint16_t>(),
                                   layout.rows() * kDitHiddenSize, 0x3C0001U,
                                   stream);
    {
      DeviceBuffer reference;
      DeviceBuffer mismatch;
      if (!CheckLaunch("fill H3 control stream", error) ||
          !(control_gemm = std::make_unique<Bf16Gemm>())->Select(
                               control_before_weight.As<std::uint16_t>(),
                               control_stream.As<std::uint16_t>(),
                               control_skip.As<std::uint16_t>(), &reference,
                               &mismatch, layout.rows(), kDitHiddenSize,
                               kDitHiddenSize, stream, error)) {
        return false;
      }
      const hipError_t status = hipStreamSynchronize(stream);
      if (status != hipSuccess) {
        SetError(error, HipError("select H3 control GEMM", status));
        return false;
      }
    }
    const std::size_t modulation_rows =
        static_cast<std::size_t>(time_rows.time_rows) * kDitModalities;
    control_resident =
        ControlResidentBlocks(count, ControlBlockBytes(patch, modulation_rows));
    if (std::getenv("GUFO_H3_TRACE") != nullptr) {
      std::fprintf(stderr, "h3 trace: control blocks resident=%zu of %zu%s\n",
                   control_resident, count,
                   control_resident < count ? " (others through one slot)"
                                            : "");
    }
    control_modulations.assign(count, {});
    for (std::size_t index = 0; index < count; ++index) {
      const std::string prefix =
          "control_blocks." + std::to_string(index) + ".";
      std::vector<std::uint16_t> modulation;
      // On an AdaLN cache hit the base blocks never selected this GEMM plan.
      if (!ComputeModulation(prefix + "adaln_proj", kBlockModulationWidth,
                             time_embedding, adaln_cache_hit && index == 0,
                             cancellation, &modulation, error, &patch)) {
        return false;
      }
      const bool resident = index < control_resident;
      // The first streamed block creates the slot; later ones reuse it.
      if (!resident && control_slot != nullptr) {
        control_modulations[index] = std::move(modulation);
        continue;
      }
      auto session = DitBlockSession::Create(
          patch,
          {.block_index = control_layers[index],
           .rows = layout.rows(),
           .modulation_rows = modulation_rows,
           .row_parallel_attention = row_parallel_attention,
           .validate_gemm_plans = false,
           .lora = nullptr,
           .control_index = static_cast<int>(index)},
          workspace, cancellation, error);
      if (session == nullptr ||
          !session->PrepareConstants(modulation, rope_cos, rope_sin,
                                     cancellation, error)) {
        return false;
      }
      base_telemetry.control_weight_bytes += session->weight_bytes();
      base_telemetry.scratch_bytes += session->activation_bytes();
      base_telemetry.cumulative_allocation_bytes +=
          session->weight_bytes() + session->activation_bytes();
      if (resident) {
        control_blocks.push_back(std::move(session));
        continue;
      }
      control_modulations[index] = std::move(modulation);
      control_slot = std::move(session);
      control_slot_index = static_cast<int>(index);
      if (hipEventCreateWithFlags(&control_slot_done, hipEventDisableTiming) !=
          hipSuccess) {
        (void)hipGetLastError();
        control_slot_done = nullptr;
        SetError(error, "cannot create the H3 control slot event");
        return false;
      }
    }
    control_active.assign(static_cast<std::size_t>(schedule.evaluations()), 0U);
    for (int step = 0; step < schedule.evaluations(); ++step) {
      const float sigma = schedule.video[static_cast<std::size_t>(step)];
      control_active[static_cast<std::size_t>(step)] =
          sigma >= control->sigma_end && sigma <= control->sigma_start ? 1U
                                                                       : 0U;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("load H3 control patch", status));
      return false;
    }
    base_telemetry.control_blocks = count;
    base_telemetry.control_resident_blocks = control_resident;
    base_telemetry.control_load_ms = Milliseconds(begin, Clock::now());
    return true;
  }

  // Loads control block `index` into the slot unless it is already there,
  // once the queued run of the slot's previous block has finished. The load
  // overlaps the base blocks already queued on the stream.
  bool PrepareControlSlot(std::size_t index,
                          const CancellationToken* cancellation,
                          std::string* error) {
    if (control_slot == nullptr || index >= control_modulations.size()) {
      SetError(error, "MiniMax H3 control slot is missing");
      return false;
    }
    if (control_slot_index == static_cast<int>(index)) {
      return true;
    }
    const auto begin = Clock::now();
    if (control_slot_pending) {
      const hipError_t status = hipEventSynchronize(control_slot_done);
      if (status != hipSuccess) {
        SetError(error, HipError("wait for the H3 control slot", status));
        return false;
      }
      control_slot_pending = false;
    }
    control_slot_index = -1;
    if (!control_slot->ReloadControl(*control->inventory,
                                     static_cast<int>(index),
                                     control_modulations[index], cancellation,
                                     error)) {
      return false;
    }
    control_slot_index = static_cast<int>(index);
    base_telemetry.control_stream_loads += 1U;
    base_telemetry.control_stream_ms += Milliseconds(begin, Clock::now());
    return true;
  }

  bool DumpControlMeta(int step, std::string* error) {
    const std::vector<std::int64_t> meta = {
        static_cast<std::int64_t>(layout.rows()),
        static_cast<std::int64_t>(layout.text_rows),
        static_cast<std::int64_t>(layout.condition_rows),
        static_cast<std::int64_t>(layout.audio_condition_rows),
        static_cast<std::int64_t>(layout.audio_target_rows),
        static_cast<std::int64_t>(layout.video_target_rows),
        layout.video_latent_frames,
        layout.latent_height,
        layout.latent_width,
        layout.audio_latent_frames,
        static_cast<std::int64_t>(time_rows.time_rows),
        step,
        static_cast<std::int64_t>(control != nullptr ? control->columns : 0),
        static_cast<std::int64_t>(control_layers.size())};
    const std::vector<float> times = TimeValues();
    const std::vector<float> control_values = {
        control != nullptr ? control->strength : 0.0F,
        control != nullptr ? control->sigma_start : 0.0F,
        control != nullptr ? control->sigma_end : 0.0F,
        schedule.video[static_cast<std::size_t>(step)],
        schedule.audio[static_cast<std::size_t>(step)]};
    if (!DumpHost<std::int64_t>("meta", meta) ||
        !DumpHost<float>("time_values", times) ||
        !DumpHost<float>("control_values", control_values) ||
        !DumpHost<std::uint32_t>("row_map",
                                 row_maps[static_cast<std::size_t>(step)]) ||
        !DumpHost<Position3D>("positions", layout.positions) ||
        !DumpHost<std::uint8_t>("text_tags", text_tags) ||
        (control != nullptr && !DumpHost<float>("control_rows", control->rows))) {
      SetError(error, "cannot dump H3 control metadata");
      return false;
    }
    return true;
  }

  // Control block `index` after trunk block control_layers[index]: the
  // first one builds the control stream from the trunk entering block 0
  // (control_pristine), every one adds strength * after_proj(stream) to
  // the trunk outside the audio rows.
  bool RunControl(std::size_t index, std::uint16_t* trunk, bool dump,
                  const CancellationToken* cancellation, std::string* error) {
    const std::size_t rows = layout.rows();
    const std::size_t condition_offset = layout.text_rows;
    const std::size_t audio_begin = layout.text_rows + layout.condition_rows;
    const std::size_t video_begin = audio_begin + layout.audio_condition_rows +
                                    layout.audio_target_rows;
    std::uint16_t* stream_rows = control_stream.As<std::uint16_t>();
    std::uint16_t* skip = control_skip.As<std::uint16_t>();
    if (index == 0) {
      // c = h; c[image rows] = control_proj_in(rows): the image guide rows
      // get a zero control row (the bias alone).
      if (!CopyAsync(stream_rows, control_pristine.data(),
                     control_pristine.bytes(), hipMemcpyDeviceToDevice,
                     "copy H3 control stream", error)) {
        return false;
      }
      if (layout.condition_rows != 0) {
        const std::size_t cleared =
            std::min(layout.condition_rows, projection_chunk_rows);
        if (hipMemsetAsync(projection_scratch_f32.data(), 0,
                           cleared * kDitHiddenSize * sizeof(float),
                           stream) != hipSuccess) {
          SetError(error, "cannot clear H3 control scratch");
          return false;
        }
        for (std::size_t begin = 0; begin < layout.condition_rows;
             begin += cleared) {
          const std::size_t count =
              std::min(cleared, layout.condition_rows - begin);
          dit_ops::LaunchAddBiasF32ToBf16(
              projection_scratch_f32.As<float>(), control_in_bias.As<float>(),
              stream_rows + (condition_offset + begin) * kDitHiddenSize,
              static_cast<std::uint32_t>(count), kDitHiddenSize, stream);
        }
      }
      if (!ProjectRows(control_in_weight.As<float>(),
                       control_in_bias.As<float>(),
                       control_rows_device.As<float>(),
                       layout.video_target_rows, control->columns,
                       stream_rows + video_begin * kDitHiddenSize, error)) {
        return false;
      }
      if (!CheckLaunch("H3 control input projection", error) ||
          (dump && !DumpDevice("control_c_input", stream_rows,
                               control_stream.bytes(), stream)) ||
          !control_gemm->Run(control_before_weight.As<std::uint16_t>(),
                            stream_rows, skip, rows, kDitHiddenSize,
                            kDitHiddenSize, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddBiasBf16(skip, control_before_bias.As<std::uint16_t>(),
                                 static_cast<std::uint32_t>(rows),
                                 kDitHiddenSize, stream);
      dit_ops::LaunchAddSubtract(skip, control_pristine.As<std::uint16_t>(),
                                 stream_rows, rows * kDitHiddenSize, false,
                                 stream);
      if (!CheckLaunch("H3 control before_proj", error) ||
          (dump && !DumpDevice("control_c_init", stream_rows,
                               control_stream.bytes(), stream))) {
        return false;
      }
    }
    DitBlockSession* session = nullptr;
    if (index < control_resident) {
      session = control_blocks[index].get();
    } else {
      if (!PrepareControlSlot(index, cancellation, error)) {
        return false;
      }
      session = control_slot.get();
    }
    DitBlockTelemetry block_telemetry;
    if (!session->RunPreparedDevice(
            stream_rows, block_row_map.As<std::uint32_t>(), stream_rows,
            static_cast<void*>(stream), false, false, cancellation,
            &block_telemetry, error)) {
      return false;
    }
    if (session == control_slot.get()) {
      // The next reload waits for this block's queued run.
      if (hipEventRecord(control_slot_done, stream) != hipSuccess) {
        (void)hipGetLastError();
        SetError(error, "cannot record the H3 control slot event");
        return false;
      }
      control_slot_pending = true;
    }
    if (!control_gemm->Run(control_after_weight[index].As<std::uint16_t>(),
                           stream_rows, skip, rows, kDitHiddenSize,
                           kDitHiddenSize, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasBf16(skip,
                               control_after_bias[index].As<std::uint16_t>(),
                               static_cast<std::uint32_t>(rows),
                               kDitHiddenSize, stream);
    if (dump && index == 0 &&
        (!DumpDevice("control_c_block0", stream_rows, control_stream.bytes(),
                     stream) ||
         !DumpDevice("control_skip0", skip, control_skip.bytes(), stream))) {
      SetError(error, "cannot dump H3 control tensors");
      return false;
    }
    // The skips stay off the audio rows (control_apply_audio = false).
    LaunchScaledAddBf16(trunk, skip, control->strength,
                        audio_begin * kDitHiddenSize, stream);
    LaunchScaledAddBf16(trunk + video_begin * kDitHiddenSize,
                        skip + video_begin * kDitHiddenSize, control->strength,
                        layout.video_target_rows * kDitHiddenSize, stream);
    base_telemetry.dispatches += block_telemetry.dispatches + 4U;
    return CheckLaunch("H3 control skip", error);
  }

  // Creates the next block slot holding base block `block` (the selected
  // block after the resident ones), like a resident block.
  bool CreateBlockSlot(std::size_t block,
                       std::span<const std::uint16_t> modulation,
                       bool validate_gemm_plans,
                       const std::shared_ptr<DitBlockWorkspace>& workspace,
                       std::span<const std::uint16_t> rope_cos,
                       std::span<const std::uint16_t> rope_sin,
                       const CancellationToken* cancellation,
                       std::string* error) {
    const auto begin = Clock::now();
    BlockSlot slot;
    slot.session = DitBlockSession::Create(
        *inventory,
        {.block_index = block,
         .rows = layout.rows(),
         .modulation_rows =
             static_cast<std::size_t>(time_rows.time_rows) * kDitModalities,
         .row_parallel_attention = row_parallel_attention,
         .validate_gemm_plans = validate_gemm_plans,
         .lora = lora},
        workspace, cancellation, error);
    if (slot.session == nullptr ||
        !slot.session->PrepareConstants(modulation, rope_cos, rope_sin,
                                        cancellation, error)) {
      return false;
    }
    if (hipEventCreateWithFlags(&slot.done, hipEventDisableTiming) !=
        hipSuccess) {
      (void)hipGetLastError();
      slot.done = nullptr;
      SetError(error, "cannot create an H3 block slot event");
      return false;
    }
    slot.block = static_cast<int>(block);
    base_telemetry.core_load_ms += Milliseconds(begin, Clock::now());
    base_telemetry.core_weight_bytes += slot.session->weight_bytes();
    base_telemetry.scratch_bytes += slot.session->activation_bytes();
    base_telemetry.core_gemm_plan_validations +=
        slot.session->gemm_plan_validations();
    base_telemetry.cumulative_allocation_bytes +=
        slot.session->weight_bytes() + slot.session->activation_bytes();
    dit_slots.push_back(std::move(slot));
    return true;
  }

  // Records the residency in the telemetry and logs it when blocks stream.
  void ReportStreaming() {
    base_telemetry.dit_resident_blocks = blocks.size();
    base_telemetry.dit_stream_slots = dit_slots.size();
    if (!dit_streamed.empty() || std::getenv("GUFO_H3_TRACE") != nullptr) {
      std::fprintf(stderr, "h3: DiT blocks resident=%zu of %zu",
                   blocks.size(), blocks.size() + dit_streamed.size());
      if (!dit_streamed.empty()) {
        std::fprintf(stderr, " (others through %zu slots)", dit_slots.size());
      }
      std::fprintf(stderr, "\n");
    }
  }

  // Loads streamed block `streamed` (index into dit_streamed) into its slot
  // unless it is already there, once the queued run of the slot's previous
  // block has finished. The load overlaps the blocks already queued.
  DitBlockSession* PrepareBlockSlot(std::size_t streamed,
                                    const CancellationToken* cancellation,
                                    std::string* error) {
    if (dit_slots.empty() || streamed >= dit_streamed.size()) {
      SetError(error, "MiniMax H3 block slot is missing");
      return nullptr;
    }
    BlockSlot& slot = dit_slots[streamed % dit_slots.size()];
    const std::size_t block = dit_streamed[streamed];
    if (slot.block == static_cast<int>(block)) {
      return slot.session.get();
    }
    const auto begin = Clock::now();
    if (slot.pending) {
      const hipError_t status = hipEventSynchronize(slot.done);
      if (status != hipSuccess) {
        SetError(error, HipError("wait for an H3 block slot", status));
        return nullptr;
      }
      slot.pending = false;
    }
    slot.block = -1;
    if (!slot.session->ReloadBlock(*inventory, block, lora,
                                   dit_streamed_modulations[streamed],
                                   cancellation, error)) {
      return nullptr;
    }
    slot.block = static_cast<int>(block);
    base_telemetry.dit_stream_loads += 1U;
    base_telemetry.dit_stream_ms += Milliseconds(begin, Clock::now());
    return slot.session.get();
  }

  ~Impl() {
    for (BlockSlot& slot : dit_slots) {
      if (slot.done != nullptr) {
        (void)hipEventSynchronize(slot.done);
        (void)hipEventDestroy(slot.done);
      }
    }
    if (control_slot_done != nullptr) {
      (void)hipEventSynchronize(control_slot_done);
      (void)hipEventDestroy(control_slot_done);
    }
    if (staging != nullptr) {
      (void)hipHostFree(staging);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }

  bool CopyAsync(void* target, const void* source, std::size_t bytes,
                 hipMemcpyKind kind, std::string_view label,
                 std::string* error) {
    const hipError_t status =
        hipMemcpyAsync(target, source, bytes, kind, stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  }

  // F32 projection of `rows` input rows of `columns` into the BF16 trunk
  // rows at `target` (bias added), projection_chunk_rows rows per pass
  // through the F32 scratch. Every output row depends only on its own input
  // row, so the passes compute what one pass over all rows did.
  bool ProjectRows(const float* weight, const float* bias, const float* input,
                   std::size_t rows, std::size_t columns,
                   std::uint16_t* target, std::string* error) {
    for (std::size_t begin = 0; begin < rows;
         begin += projection_chunk_rows) {
      const std::size_t count = std::min(projection_chunk_rows, rows - begin);
      if (!projection_gemm.Run(weight, input + begin * columns,
                               projection_scratch_f32.As<float>(), count,
                               kDitHiddenSize, columns, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddBiasF32ToBf16(
          projection_scratch_f32.As<float>(), bias,
          target + begin * kDitHiddenSize, static_cast<std::uint32_t>(count),
          kDitHiddenSize, stream);
    }
    return true;
  }

  // Final AdaLN of the trunk rows at `trunk` and the F32 head `weight`
  // ([outputs][hidden]) into `velocity`, in passes like ProjectRows; the
  // bias is added afterwards.
  bool ProjectFinalHead(const std::uint16_t* trunk,
                        std::uint32_t modulation_row, const float* weight,
                        const float* bias, std::size_t rows,
                        std::size_t outputs, float* velocity,
                        std::string_view label, std::string* error) {
    for (std::size_t begin = 0; begin < rows;
         begin += projection_chunk_rows) {
      const std::size_t count = std::min(projection_chunk_rows, rows - begin);
      dit_ops::LaunchFinalAdaLn(
          trunk + begin * kDitHiddenSize, final_norm_weight.As<std::uint16_t>(),
          final_modulation.As<std::uint16_t>(), modulation_row,
          projection_scratch_f32.As<float>(),
          static_cast<std::uint32_t>(count), kDitHiddenSize,
          kFinalModulationSlots, 0, 1, kDitNormEpsilon, stream);
      if (!CheckLaunch(label, error) ||
          !projection_gemm.Run(weight, projection_scratch_f32.As<float>(),
                               velocity + begin * outputs, count, outputs,
                               kDitHiddenSize, stream, error)) {
        return false;
      }
    }
    dit_ops::LaunchAddBiasF32(velocity, bias, static_cast<std::uint32_t>(rows),
                              static_cast<std::uint32_t>(outputs), stream);
    return true;
  }

  bool Load(const TensorDescriptor& descriptor, DeviceBuffer* output,
            const CancellationToken* cancellation, std::string* error) {
    if (!LoadTensor(*inventory, descriptor, device, stream, staging,
                    kWeightStagingBytes, cancellation, output, error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += descriptor.payload_bytes;
    return true;
  }

  bool RefineText(std::span<const std::uint16_t> conditioning,
                  const CancellationToken* cancellation, std::string* error) {
    const auto begin = Clock::now();
    const std::size_t rows = layout.text_rows;
    const std::size_t hidden_elements = rows * kDitHiddenSize;
    const std::size_t attention_elements = rows * kDitAttentionWidth;
    const std::size_t qkv_elements = attention_elements * 3U;
    const std::size_t fc1_elements = rows * kDitFeedForwardSize * 2U;
    const std::size_t activated_elements = rows * kDitFeedForwardSize;

    const TensorDescriptor* condition_weight =
        RequireTensor(*inventory, "condition_proj.weight", DType::kBFloat16,
                      {kDitHiddenSize, kH3TextConditionWidth}, error);
    const TensorDescriptor* condition_bias =
        RequireTensor(*inventory, "condition_proj.bias", DType::kBFloat16,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* final_norm =
        RequireTensor(*inventory, "token_refiner.final_norm.weight",
                      DType::kBFloat16, {kDitHiddenSize}, error);
    if (condition_weight == nullptr || condition_bias == nullptr ||
        final_norm == nullptr) {
      return false;
    }

    DeviceBuffer source;
    DeviceBuffer hidden;
    DeviceBuffer norm;
    DeviceBuffer qkv;
    DeviceBuffer query;
    DeviceBuffer key;
    DeviceBuffer value;
    DeviceBuffer heads;
    DeviceBuffer branch;
    DeviceBuffer fc1;
    DeviceBuffer activated;
    DeviceBuffer condition_weight_device;
    DeviceBuffer condition_bias_device;
    DeviceBuffer final_norm_device;
    DeviceBuffer reference;
    DeviceBuffer mismatch;
    const auto bf16 = [](std::size_t elements) {
      return elements * sizeof(std::uint16_t);
    };
    if (!source.Allocate(conditioning.size_bytes(), error) ||
        !hidden.Allocate(bf16(hidden_elements), error) ||
        !norm.Allocate(bf16(hidden_elements), error) ||
        !qkv.Allocate(bf16(qkv_elements), error) ||
        !query.Allocate(bf16(attention_elements), error) ||
        !key.Allocate(bf16(attention_elements), error) ||
        !value.Allocate(bf16(attention_elements), error) ||
        !heads.Allocate(bf16(attention_elements), error) ||
        !branch.Allocate(bf16(hidden_elements), error) ||
        !fc1.Allocate(bf16(fc1_elements), error) ||
        !activated.Allocate(bf16(activated_elements), error) ||
        !Load(*condition_weight, &condition_weight_device, cancellation,
              error) ||
        !Load(*condition_bias, &condition_bias_device, cancellation, error) ||
        !Load(*final_norm, &final_norm_device, cancellation, error) ||
        !CopyAsync(source.data(), conditioning.data(),
                   conditioning.size_bytes(), hipMemcpyHostToDevice,
                   "copy H3 text conditioning", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes +=
        source.bytes() + hidden.bytes() + norm.bytes() + qkv.bytes() +
        query.bytes() + key.bytes() + value.bytes() + heads.bytes() +
        branch.bytes() + fc1.bytes() + activated.bytes();

    dit_ops::LaunchFillBf16Pattern(hidden.As<std::uint16_t>(), hidden_elements,
                                   0x170001U, stream);
    if (!CheckLaunch("fill H3 text refiner", error) ||
        !gemm.Select(condition_weight_device.As<std::uint16_t>(),
                     source.As<std::uint16_t>(), hidden.As<std::uint16_t>(),
                     &reference, &mismatch, rows, kDitHiddenSize,
                     kH3TextConditionWidth, stream, error)) {
      return false;
    }
    dit_ops::LaunchAddBiasBf16(
        hidden.As<std::uint16_t>(), condition_bias_device.As<std::uint16_t>(),
        static_cast<std::uint32_t>(rows), kDitHiddenSize, stream);
    if (!CheckLaunch("H3 condition projection bias", error)) {
      return false;
    }

    for (std::size_t block = 0; block < 2; ++block) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 text refinement cancelled");
        return false;
      }
      RefinerWeights weights;
      std::uint64_t loaded_bytes = 0;
      if (!LoadRefinerBlock(*inventory, block, device, stream, staging,
                            cancellation, lora, &weights, &loaded_bytes,
                            error)) {
        return false;
      }
      base_telemetry.cumulative_allocation_bytes += loaded_bytes;
      dit_ops::LaunchRmsNorm(
          hidden.As<std::uint16_t>(), weights.norm1.As<std::uint16_t>(),
          norm.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
          kDitHiddenSize, kDitNormEpsilon, stream);
      if (!CheckLaunch("H3 refiner attention norm", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.qkv.As<std::uint16_t>(),
                         norm.As<std::uint16_t>(), qkv.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitAttentionWidth * 3U,
                         kDitHiddenSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.qkv.As<std::uint16_t>(),
                           norm.As<std::uint16_t>(), qkv.As<std::uint16_t>(),
                           rows, kDitAttentionWidth * 3U, kDitHiddenSize,
                           stream, error)) {
        return false;
      }
      dit_ops::LaunchGroupedQkvNormRope(
          qkv.As<std::uint16_t>(), weights.query_norm.As<std::uint16_t>(),
          weights.key_norm.As<std::uint16_t>(), nullptr, nullptr,
          query.As<std::uint16_t>(), key.As<std::uint16_t>(),
          value.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
          kDitAttentionHeads, kDitHeadDimension, 0, kDitNormEpsilon, stream);
      dit_ops::LaunchFullAttention(
          query.As<std::uint16_t>(), key.As<std::uint16_t>(),
          value.As<std::uint16_t>(), heads.As<std::uint16_t>(),
          static_cast<std::uint32_t>(rows), kDitAttentionHeads,
          kDitHeadDimension,
          1.0F / std::sqrt(static_cast<float>(kDitHeadDimension)), stream,
          row_parallel_attention);
      if (!CheckLaunch("H3 text refiner attention", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.output.As<std::uint16_t>(),
                         heads.As<std::uint16_t>(), branch.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitHiddenSize,
                         kDitAttentionWidth, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.output.As<std::uint16_t>(),
                           heads.As<std::uint16_t>(),
                           branch.As<std::uint16_t>(), rows, kDitHiddenSize,
                           kDitAttentionWidth, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddSubtract(
          hidden.As<std::uint16_t>(), branch.As<std::uint16_t>(),
          hidden.As<std::uint16_t>(), hidden_elements, false, stream);
      dit_ops::LaunchRmsNorm(
          hidden.As<std::uint16_t>(), weights.norm2.As<std::uint16_t>(),
          norm.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
          kDitHiddenSize, kDitNormEpsilon, stream);
      if (!CheckLaunch("H3 refiner residual/norm", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(weights.fc1.As<std::uint16_t>(),
                         norm.As<std::uint16_t>(), fc1.As<std::uint16_t>(),
                         &reference, &mismatch, rows, kDitFeedForwardSize * 2U,
                         kDitHiddenSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.fc1.As<std::uint16_t>(),
                           norm.As<std::uint16_t>(), fc1.As<std::uint16_t>(),
                           rows, kDitFeedForwardSize * 2U, kDitHiddenSize,
                           stream, error)) {
        return false;
      }
      dit_ops::LaunchSwiGlu(
          fc1.As<std::uint16_t>(), activated.As<std::uint16_t>(),
          static_cast<std::uint32_t>(rows), kDitFeedForwardSize, stream);
      if (!CheckLaunch("H3 refiner SwiGLU", error)) {
        return false;
      }
      if (block == 0) {
        if (!gemm.Select(
                weights.fc2.As<std::uint16_t>(), activated.As<std::uint16_t>(),
                branch.As<std::uint16_t>(), &reference, &mismatch, rows,
                kDitHiddenSize, kDitFeedForwardSize, stream, error)) {
          return false;
        }
      } else if (!gemm.Run(weights.fc2.As<std::uint16_t>(),
                           activated.As<std::uint16_t>(),
                           branch.As<std::uint16_t>(), rows, kDitHiddenSize,
                           kDitFeedForwardSize, stream, error)) {
        return false;
      }
      dit_ops::LaunchAddSubtract(
          hidden.As<std::uint16_t>(), branch.As<std::uint16_t>(),
          hidden.As<std::uint16_t>(), hidden_elements, false, stream);
      if (!CheckLaunch("H3 refiner MLP residual", error)) {
        return false;
      }
    }
    dit_ops::LaunchRmsNorm(
        hidden.As<std::uint16_t>(), final_norm_device.As<std::uint16_t>(),
        hidden.As<std::uint16_t>(), static_cast<std::uint32_t>(rows),
        kDitHiddenSize, kDitNormEpsilon, stream);
    if (!CheckLaunch("H3 refiner final norm", error)) {
      return false;
    }
    refined_text_host.resize(hidden_elements);
    if (!CopyAsync(refined_text_host.data(), hidden.data(),
                   refined_text_host.size() * sizeof(std::uint16_t),
                   hipMemcpyDeviceToHost, "read H3 refined text", error) ||
        hipStreamSynchronize(stream) != hipSuccess) {
      if (error != nullptr && error->empty()) {
        *error = "cannot synchronize MiniMax H3 text refinement";
      }
      return false;
    }
    base_telemetry.text_refiner_ms = Milliseconds(begin, Clock::now());
    return true;
  }

  bool BuildRope(std::vector<std::uint16_t>* cosine,
                 std::vector<std::uint16_t>* sine, std::string* error) {
    const TensorDescriptor* descriptor =
        RequireTensor(*inventory, "rope.inv_freq", DType::kFloat32,
                      {kRopeFrequencies}, error);
    if (descriptor == nullptr) {
      return false;
    }
    std::array<float, kRopeFrequencies> inverse{};
    if (!ReadTensorHost(*inventory, *descriptor, inverse.data(),
                        sizeof(inverse), error)) {
      return false;
    }
    cosine->resize(layout.rows() * kDitRopeHalf);
    sine->resize(layout.rows() * kDitRopeHalf);
    for (std::size_t row = 0; row < layout.rows(); ++row) {
      const std::array<double, 3> axes = {layout.positions[row].temporal,
                                          layout.positions[row].height,
                                          layout.positions[row].width};
      for (std::size_t axis = 0; axis < axes.size(); ++axis) {
        for (std::size_t frequency = 0; frequency < kRopeFrequencies;
             ++frequency) {
          const std::size_t index =
              row * kDitRopeHalf + axis * kRopeFrequencies + frequency;
          const float angle =
              static_cast<float>(axes[axis]) * inverse[frequency];
          (*cosine)[index] = ToBf16(std::cos(angle));
          (*sine)[index] = ToBf16(std::sin(angle));
        }
      }
    }
    return true;
  }

  // Diffusion time of every timestep row (the only per-job input of the
  // AdaLN modulations).
  std::vector<float> TimeValues() const {
    std::vector<float> times(time_rows.time_rows, 0.0F);
    for (int step = 0; step < schedule.evaluations(); ++step) {
      const std::size_t index = static_cast<std::size_t>(step);
      times[time_rows.video_rows[index]] = 1.0F - schedule.video[index];
      times[time_rows.audio_rows[index]] = 1.0F - schedule.audio[index];
    }
    if (time_rows.condition_row != TimeRowSchedule::kNoConditionRow) {
      times[time_rows.condition_row] = kH3ConditionTime;
    }
    if (time_rows.audio_condition_row != TimeRowSchedule::kNoConditionRow) {
      times[time_rows.audio_condition_row] = kH3AudioConditionTime;
    }
    return times;
  }

  // AdaLN cache (GUFO_H3_CACHE_DIR). Each block's and the final layer's
  // modulation is a function of the timestep rows, the time embedder and
  // AdaLN weights and the BF16 GEMM backend only. The prompt, the canvas
  // and the guides do not enter; a LoRA only when it has AdaLN factors
  // (LoraPatchesAdaLn: file identity and strength of every part, in
  // order). A hit replays the bytes an earlier miss read back from the
  // device and skips reading the ~24 GiB of AdaLN weights.
  std::string AdaLnCacheKey() const {
    StageCacheKey key("gufo.minimax-h3.adaln.v1");
    key.AddText("backend", ComputeBackendIdentity());
    key.AddInteger("pinned_solution", static_cast<std::uint32_t>(
                                          kGfx1151RocblasBf16Solution));
    key.AddInteger("blocks", kDitBlocks);
    key.AddInteger("block_width", kBlockModulationWidth);
    key.AddInteger("final_width", kFinalModulationWidth);
    key.AddInteger("time_input_width", kTimeInputWidth);
    key.AddInteger("time_output_width", kTimeOutputWidth);
    key.AddInteger("time_rows", time_rows.time_rows);
    const std::vector<float> times = TimeValues();
    key.AddValues("times", std::span<const float>(times));
    key.AddInventoryPhase(*inventory, Phase::kAdaLnPrecompute);
    if (LoraPatchesAdaLn(lora)) {
      const auto add_adapter = [&key](const LoraAdapter& adapter) {
        key.AddFileIdentity("adaln_lora", adapter.path());
        const float strength = adapter.strength();
        key.AddValues("adaln_lora_strength",
                      std::span<const float>(&strength, 1));
      };
      if (lora->parts().empty()) {
        add_adapter(*lora);
      } else {
        for (const auto& part : lora->parts()) {
          add_adapter(*part);
        }
      }
    }
    return key.Hex();
  }

  void PrepareAdaLnCache() {
    stage_cache = StageCacheFromEnvironment();
    if (!stage_cache.has_value()) {
      return;
    }
    adaln_cache_key = AdaLnCacheKey();
    const std::size_t block_elements =
        static_cast<std::size_t>(time_rows.time_rows) * kBlockModulationWidth;
    const std::size_t final_elements =
        static_cast<std::size_t>(time_rows.time_rows) * kFinalModulationWidth;
    std::string cache_error;
    auto loaded =
        LoadStageArrays(*stage_cache, "adaln", adaln_cache_key, &cache_error);
    if (!cache_error.empty()) {
      Trace(cache_error.c_str());
    }
    if (loaded.has_value() && loaded->size() == kDitBlocks + 1U &&
        std::all_of(loaded->begin(), loaded->begin() + kDitBlocks,
                    [block_elements](const auto& values) {
                      return values.size() == block_elements;
                    }) &&
        loaded->back().size() == final_elements) {
      adaln_cached = std::move(*loaded);
      adaln_cache_hit = true;
      base_telemetry.adaln_cache_hit = true;
      Trace("AdaLN cache hit");
      return;
    }
    const std::uint64_t entry_bytes =
        (static_cast<std::uint64_t>(block_elements) * kDitBlocks +
         final_elements) *
        sizeof(std::uint16_t);
    if (entry_bytes <= stage_cache->max_bytes / 2U) {
      adaln_recorded.resize(kDitBlocks + 1U);
    }
  }

  // Publishes a complete miss (called after BuildBlocks succeeded) and
  // releases the host copies either way.
  void StoreAdaLnCache() {
    if (stage_cache.has_value() && !adaln_cache_hit &&
        !adaln_recorded.empty() &&
        std::ranges::all_of(adaln_recorded, [](const auto& values) {
          return !values.empty() && AllFiniteBf16(values);
        })) {
      std::string cache_error;
      if (!StoreStageArrays(*stage_cache, "adaln", adaln_cache_key,
                            adaln_recorded, &cache_error)) {
        Trace(cache_error.c_str());
      } else {
        Trace("AdaLN cache stored");
      }
    }
    std::vector<std::vector<std::uint16_t>>().swap(adaln_recorded);
    std::vector<std::vector<std::uint16_t>>().swap(adaln_cached);
  }

  // Modulation of `slot` (a block index, or kDitBlocks for the final
  // layer): from the cache on a hit, otherwise computed and recorded.
  bool Modulation(std::size_t slot, std::string_view prefix,
                  std::size_t output_width, const DeviceBuffer& time_embedding,
                  bool select_plan, const CancellationToken* cancellation,
                  std::vector<std::uint16_t>* host_output, std::string* error) {
    if (PiFlow()) {
      // pi-H3: table lerp -> rank-8 projection + folded bias (no time MLP,
      // no 24 GiB AdaLN stream, no stage cache: a few ms on the host).
      const std::vector<float> times = TimeValues();
      return PiFlowModulation(*lora, slot, times, host_output, error);
    }
    if (adaln_cache_hit) {
      *host_output = adaln_cached[slot];
      return true;
    }
    if (!ComputeModulation(prefix, output_width, time_embedding, select_plan,
                           cancellation, host_output, error)) {
      return false;
    }
    if (!adaln_recorded.empty()) {
      adaln_recorded[slot] = *host_output;
    }
    return true;
  }

  bool BuildTimeEmbedding(DeviceBuffer* output,
                          const CancellationToken* cancellation,
                          std::string* error) {
    const TensorDescriptor* input_weight = RequireTensor(
        *inventory, "time_embedder.proj_in.weight", DType::kFloat32,
        {kTimeHiddenWidth, kTimeInputWidth}, error);
    const TensorDescriptor* input_bias =
        RequireTensor(*inventory, "time_embedder.proj_in.bias", DType::kFloat32,
                      {kTimeHiddenWidth}, error);
    const TensorDescriptor* output_weight = RequireTensor(
        *inventory, "time_embedder.proj_out.weight", DType::kFloat32,
        {kTimeOutputWidth, kTimeHiddenWidth}, error);
    const TensorDescriptor* output_bias =
        RequireTensor(*inventory, "time_embedder.proj_out.bias",
                      DType::kFloat32, {kTimeOutputWidth}, error);
    if (input_weight == nullptr || input_bias == nullptr ||
        output_weight == nullptr || output_bias == nullptr) {
      return false;
    }
    const std::vector<float> times = TimeValues();
    std::vector<float> features(time_rows.time_rows * kTimeInputWidth);
    for (std::size_t row = 0; row < time_rows.time_rows; ++row) {
      for (std::size_t index = 0; index < kTimeInputWidth / 2U; ++index) {
        const float frequency =
            std::exp(-std::log(10000.0F) * static_cast<float>(index) /
                     static_cast<float>(kTimeInputWidth / 2U));
        const float angle = times[row] * frequency;
        features[row * kTimeInputWidth + index] = std::cos(angle);
        features[row * kTimeInputWidth + kTimeInputWidth / 2U + index] =
            std::sin(angle);
      }
    }
    DeviceBuffer input;
    DeviceBuffer hidden;
    DeviceBuffer activated;
    DeviceBuffer projected;
    DeviceBuffer input_weight_device;
    DeviceBuffer input_bias_device;
    DeviceBuffer output_weight_device;
    DeviceBuffer output_bias_device;
    if (!input.Allocate(features.size() * sizeof(float), error) ||
        !hidden.Allocate(time_rows.time_rows * kTimeHiddenWidth * sizeof(float),
                         error) ||
        !activated.Allocate(hidden.bytes(), error) ||
        !projected.Allocate(
            time_rows.time_rows * kTimeOutputWidth * sizeof(float), error) ||
        !output->Allocate(
            time_rows.time_rows * kTimeOutputWidth * sizeof(std::uint16_t),
            error) ||
        !Load(*input_weight, &input_weight_device, cancellation, error) ||
        !Load(*input_bias, &input_bias_device, cancellation, error) ||
        !Load(*output_weight, &output_weight_device, cancellation, error) ||
        !Load(*output_bias, &output_bias_device, cancellation, error) ||
        !CopyAsync(input.data(), features.data(),
                   features.size() * sizeof(float), hipMemcpyHostToDevice,
                   "copy H3 timestep features", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes +=
        input.bytes() + hidden.bytes() + activated.bytes() + projected.bytes() +
        output->bytes();
    dit_ops::LaunchF32Projection(
        input.As<float>(), input_weight_device.As<float>(),
        input_bias_device.As<float>(), hidden.As<float>(), time_rows.time_rows,
        kTimeInputWidth, kTimeHiddenWidth, stream);
    dit_ops::LaunchSiluF32(hidden.As<float>(), activated.As<float>(),
                           time_rows.time_rows * kTimeHiddenWidth, stream);
    dit_ops::LaunchF32Projection(
        activated.As<float>(), output_weight_device.As<float>(),
        output_bias_device.As<float>(), projected.As<float>(),
        time_rows.time_rows, kTimeHiddenWidth, kTimeOutputWidth, stream);
    // The released timestep MLP is F32. Each BF16 AdaLN projection applies
    // SiLU at the timestep embedding's own precision and casts only the
    // activated result. Rounding before SiLU introduces the same coherent
    // modulation bias in every transformer block.
    dit_ops::LaunchSiluF32(projected.As<float>(), hidden.As<float>(),
                           time_rows.time_rows * kTimeOutputWidth, stream);
    dit_ops::LaunchF32ToBf16(hidden.As<float>(), output->As<std::uint16_t>(),
                             time_rows.time_rows * kTimeOutputWidth, stream);
    if (!CheckLaunch("H3 timestep embedding", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 timestep embedding", status));
      return false;
    }
    return true;
  }

  bool ComputeModulation(std::string_view prefix, std::size_t output_width,
                         const DeviceBuffer& time_embedding, bool select_plan,
                         const CancellationToken* cancellation,
                         std::vector<std::uint16_t>* host_output,
                         std::string* error,
                         const ModelInventory* source = nullptr) {
    const ModelInventory& weights = source != nullptr ? *source : *inventory;
    const TensorDescriptor* weight = RequireTensor(
        weights, std::string(prefix) + ".linear.weight", DType::kBFloat16,
        {output_width, kTimeOutputWidth}, error);
    const TensorDescriptor* bias =
        RequireTensor(weights, std::string(prefix) + ".linear.bias",
                      DType::kBFloat16, {output_width}, error);
    if (weight == nullptr || bias == nullptr) {
      return false;
    }
    DeviceBuffer weight_device;
    DeviceBuffer bias_device;
    DeviceBuffer output;
    DeviceBuffer reference;
    DeviceBuffer mismatch;
    // A plain LoRA with AdaLN factors (turbo 8-step v1.2) patches the
    // freshly loaded projection; other prefixes (control blocks) and
    // adapters without them are left alone by MergeLoraModule.
    const LoraAdapter* adaln_lora =
        source == nullptr && lora != nullptr && !lora->pi_flow() ? lora
                                                                 : nullptr;
    if (!LoadTensor(weights, *weight, device, stream, staging,
                    kWeightStagingBytes, cancellation, &weight_device,
                    error) ||
        !MergeLoraModule(adaln_lora, std::string(prefix) + ".linear",
                         weight_device.data(), output_width, kTimeOutputWidth,
                         stream, error) ||
        !LoadTensor(weights, *bias, device, stream, staging,
                    kWeightStagingBytes, cancellation, &bias_device, error) ||
        !output.Allocate(
            time_rows.time_rows * output_width * sizeof(std::uint16_t),
            error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += output.bytes();
    const bool gemm_ok =
        select_plan ? gemm.Select(weight_device.As<std::uint16_t>(),
                                  time_embedding.As<std::uint16_t>(),
                                  output.As<std::uint16_t>(), &reference,
                                  &mismatch, time_rows.time_rows, output_width,
                                  kTimeOutputWidth, stream, error)
                    : gemm.Run(weight_device.As<std::uint16_t>(),
                               time_embedding.As<std::uint16_t>(),
                               output.As<std::uint16_t>(), time_rows.time_rows,
                               output_width, kTimeOutputWidth, stream, error);
    if (!gemm_ok) {
      return false;
    }
    dit_ops::LaunchAddBiasBf16(output.As<std::uint16_t>(),
                               bias_device.As<std::uint16_t>(),
                               time_rows.time_rows, output_width, stream);
    if (!CheckLaunch("H3 AdaLN projection bias", error)) {
      return false;
    }
    host_output->resize(time_rows.time_rows * output_width);
    if (!CopyAsync(host_output->data(), output.data(),
                   host_output->size() * sizeof(std::uint16_t),
                   hipMemcpyDeviceToHost, "read H3 AdaLN projection", error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 AdaLN projection", status));
      return false;
    }
    return true;
  }

  bool BuildBlocks(const CancellationToken* cancellation, std::string* error) {
    DeviceBuffer time_embedding;
    if (PiFlow()) {
      Trace("pi-H3 rank-8 AdaLN (time table)");
    } else {
      PrepareAdaLnCache();
      Trace("time embedding");
      if (!adaln_cache_hit &&
          !BuildTimeEmbedding(&time_embedding, cancellation, error)) {
        return false;
      }
    }
    Trace("rope");
    std::vector<std::uint16_t> rope_cos;
    std::vector<std::uint16_t> rope_sin;
    if (!BuildRope(&rope_cos, &rope_sin, error)) {
      return false;
    }
    std::vector<std::size_t> selected_blocks;
    std::vector<std::vector<std::uint16_t>> ranked_modulations;
    std::vector<std::uint16_t> modulation;
    auto block_workspace = DitBlockWorkspace::Create(
        {.rows = layout.rows(),
         .row_parallel_attention = row_parallel_attention},
        error);
    if (block_workspace == nullptr) {
      return false;
    }

    if (active_blocks == static_cast<int>(kDitBlocks)) {
      selected_blocks.resize(kDitBlocks);
      std::iota(selected_blocks.begin(), selected_blocks.end(), 0);
    } else {
      std::vector<double> gate_scores(kDitBlocks, 0.0);
      const std::size_t modulation_elements =
          static_cast<std::size_t>(time_rows.time_rows) * kBlockModulationWidth;
      const std::size_t ranking_candidates = kDitBlocks - 3;
      const bool retain_modulations =
          modulation_elements <=
              std::numeric_limits<std::size_t>::max() /
                  (ranking_candidates * sizeof(std::uint16_t)) &&
          modulation_elements * ranking_candidates * sizeof(std::uint16_t) <=
              kMaximumRetainedGateRankingBytes;
      if (retain_modulations) {
        ranked_modulations.resize(kDitBlocks);
      }
      for (std::size_t block = 2; block + 1 < kDitBlocks; ++block) {
        if (IsCancelled(cancellation)) {
          SetError(error, "MiniMax H3 gate ranking cancelled");
          return false;
        }
        const std::string prefix =
            "blocks." + std::to_string(block) + ".adaln_proj";
        const auto modulation_begin = Clock::now();
        if (!Modulation(block, prefix, kBlockModulationWidth, time_embedding,
                        block == 2, cancellation, &modulation, error)) {
          return false;
        }
        base_telemetry.adaln_precompute_ms +=
            Milliseconds(modulation_begin, Clock::now());
        const auto score =
            DenoiserGateScore(modulation, time_rows.time_rows, error);
        if (!score.has_value()) {
          return false;
        }
        gate_scores[block] = *score;
        if (retain_modulations) {
          ranked_modulations[block] = std::move(modulation);
        }
      }
      auto selected =
          SelectGateRankedDenoiserBlocks(gate_scores, active_blocks, error);
      if (!selected.has_value()) {
        return false;
      }
      selected_blocks = std::move(*selected);
      if (retain_modulations) {
        std::vector<bool> selected_mask(kDitBlocks, false);
        for (const std::size_t block : selected_blocks) {
          selected_mask[block] = true;
        }
        for (std::size_t block = 2; block + 1 < kDitBlocks; ++block) {
          if (!selected_mask[block]) {
            std::vector<std::uint16_t>().swap(ranked_modulations[block]);
          }
        }
      }
    }

    if (active_blocks == static_cast<int>(kDitBlocks)) {
      struct CoreLoadResult {
        std::vector<std::unique_ptr<DitBlockSession>> sessions;
        double load_ms{0.0};
        std::uint64_t weight_bytes{0};
        std::uint64_t scratch_bytes{0};
        std::uint64_t cumulative_allocation_bytes{0};
        std::uint64_t gemm_plan_validations{0};
        std::string error;
      };
      const std::size_t rows = layout.rows();
      const std::size_t modulation_rows =
          static_cast<std::size_t>(time_rows.time_rows) * kDitModalities;
      // Blocks [0, resident) load here; the others stream (below).
      const std::size_t resident = std::min(dit_resident, kDitBlocks);
      auto core_future = std::async(std::launch::async, [this, rows,
                                                         modulation_rows,
                                                         resident,
                                                         block_workspace,
                                                         cancellation]() {
        CoreLoadResult result;
        const auto load_begin = Clock::now();
        struct WorkerResult {
          std::vector<std::pair<std::size_t, std::unique_ptr<DitBlockSession>>>
              sessions;
          std::uint64_t weight_bytes{0};
          std::uint64_t scratch_bytes{0};
          std::uint64_t cumulative_allocation_bytes{0};
          std::uint64_t gemm_plan_validations{0};
          std::string error;
        };
        std::atomic<std::size_t> next_block{0};
        const auto worker = [&]() {
          WorkerResult worker_result;
          worker_result.sessions.reserve(kDitBlocks / 2U + 1U);
          while (true) {
            const std::size_t block =
                next_block.fetch_add(1, std::memory_order_relaxed);
            if (block >= resident) {
              break;
            }
            if (IsCancelled(cancellation)) {
              worker_result.error = "MiniMax H3 core load cancelled";
              break;
            }
            auto session = DitBlockSession::Create(
                *inventory,
                {.block_index = block,
                 .rows = rows,
                 .modulation_rows = modulation_rows,
                 .row_parallel_attention = row_parallel_attention,
                 .validate_gemm_plans = block == 0,
                 .lora = lora},
                block_workspace, cancellation, &worker_result.error);
            if (session == nullptr) {
              break;
            }
            worker_result.weight_bytes += session->weight_bytes();
            worker_result.scratch_bytes += session->activation_bytes();
            worker_result.gemm_plan_validations +=
                session->gemm_plan_validations();
            worker_result.cumulative_allocation_bytes +=
                session->weight_bytes() + session->activation_bytes();
            worker_result.sessions.emplace_back(block, std::move(session));
          }
          return worker_result;
        };
        // Four block loaders beside the AdaLN precompute keep the disk busy
        // (GUFO_H3_LOAD_WORKERS overrides, 1..8).
        const char* workers_value = std::getenv("GUFO_H3_LOAD_WORKERS");
        const int worker_count = std::clamp(
            workers_value == nullptr ? 4 : std::atoi(workers_value), 1, 8);
        std::vector<std::future<WorkerResult>> others;
        for (int index = 1; index < worker_count; ++index) {
          others.push_back(std::async(std::launch::async, worker));
        }
        std::vector<WorkerResult> workers;
        workers.push_back(worker());
        for (auto& other : others) {
          workers.push_back(other.get());
        }
        result.sessions.resize(resident);
        const auto merge = [&](WorkerResult* worker_result) {
          if (result.error.empty() && !worker_result->error.empty()) {
            result.error = std::move(worker_result->error);
          }
          result.weight_bytes += worker_result->weight_bytes;
          result.scratch_bytes += worker_result->scratch_bytes;
          result.cumulative_allocation_bytes +=
              worker_result->cumulative_allocation_bytes;
          result.gemm_plan_validations += worker_result->gemm_plan_validations;
          for (auto& [block, session] : worker_result->sessions) {
            result.sessions[block] = std::move(session);
          }
        };
        for (WorkerResult& worker_result : workers) {
          merge(&worker_result);
        }
        result.load_ms = Milliseconds(load_begin, Clock::now());
        return result;
      });

      ranked_modulations.resize(kDitBlocks);
      for (const std::size_t block : selected_blocks) {
        if (IsCancelled(cancellation)) {
          SetError(error, "MiniMax H3 AdaLN precompute cancelled");
          return false;
        }
        const std::string prefix =
            "blocks." + std::to_string(block) + ".adaln_proj";
        const auto modulation_begin = Clock::now();
        if (!Modulation(block, prefix, kBlockModulationWidth, time_embedding,
                        block == 0, cancellation, &ranked_modulations[block],
                        error)) {
          return false;
        }
        base_telemetry.adaln_precompute_ms +=
            Milliseconds(modulation_begin, Clock::now());
      }
      Trace("block modulations computed");
      block0_modulation_host = ranked_modulations[0];
      const auto final_begin = Clock::now();
      if (!Modulation(kDitBlocks, "final_layer.adaln_proj",
                      kFinalModulationWidth, time_embedding, true,
                      cancellation, &final_modulation_host, error)) {
        return false;
      }
      base_telemetry.adaln_precompute_ms +=
          Milliseconds(final_begin, Clock::now());

      Trace("final modulation computed; waiting for core load");
      CoreLoadResult loaded = core_future.get();
      Trace(loaded.error.empty() ? "core loaded" : loaded.error.c_str());
      const bool missing_block = std::ranges::any_of(
          loaded.sessions,
          [](const auto& session) { return session == nullptr; });
      if (!loaded.error.empty() || missing_block) {
        SetError(error, loaded.error.empty()
                            ? "MiniMax H3 core load did not return every block"
                            : std::move(loaded.error));
        return false;
      }
      base_telemetry.core_load_ms += loaded.load_ms;
      base_telemetry.core_weight_bytes += loaded.weight_bytes;
      base_telemetry.scratch_bytes += loaded.scratch_bytes;
      base_telemetry.core_gemm_plan_validations += loaded.gemm_plan_validations;
      base_telemetry.cumulative_allocation_bytes +=
          loaded.cumulative_allocation_bytes;
      blocks = std::move(loaded.sessions);
      for (std::size_t index = 0; index < blocks.size(); ++index) {
        const auto prepare_begin = Clock::now();
        if (!blocks[index]->PrepareConstants(ranked_modulations[index],
                                             rope_cos, rope_sin, cancellation,
                                             error)) {
          Trace("prepare constants failed");
          return false;
        }
        base_telemetry.core_load_ms +=
            Milliseconds(prepare_begin, Clock::now());
      }
      // The streamed blocks: the first ones get a slot each.
      for (std::size_t block = resident; block < kDitBlocks; ++block) {
        dit_streamed.push_back(block);
        dit_streamed_modulations.push_back(
            std::move(ranked_modulations[block]));
        if (dit_slots.size() < dit_slot_count &&
            !CreateBlockSlot(block, dit_streamed_modulations.back(),
                             blocks.empty() && dit_slots.empty(),
                             block_workspace, rope_cos, rope_sin,
                             cancellation, error)) {
          return false;
        }
      }
      ReportStreaming();
      return LoadControl(time_embedding, rope_cos, rope_sin, block_workspace,
                         cancellation, error);
    }

    blocks.reserve(selected_blocks.size());
    for (const std::size_t block : selected_blocks) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 core load cancelled");
        return false;
      }
      if (block < ranked_modulations.size() &&
          !ranked_modulations[block].empty()) {
        modulation = std::move(ranked_modulations[block]);
      } else {
        const std::string prefix =
            "blocks." + std::to_string(block) + ".adaln_proj";
        const auto modulation_begin = Clock::now();
        const bool select_plan =
            active_blocks == static_cast<int>(kDitBlocks) && block == 0;
        if (!Modulation(block, prefix, kBlockModulationWidth, time_embedding,
                        select_plan, cancellation, &modulation, error)) {
          return false;
        }
        base_telemetry.adaln_precompute_ms +=
            Milliseconds(modulation_begin, Clock::now());
      }
      if (block == 0) {
        block0_modulation_host = modulation;
      }
      // Selected blocks past the resident ones stream; the first of them
      // get a slot each.
      if (blocks.size() + dit_streamed.size() >= dit_resident) {
        dit_streamed.push_back(block);
        dit_streamed_modulations.push_back(std::move(modulation));
        if (dit_slots.size() < dit_slot_count &&
            !CreateBlockSlot(block, dit_streamed_modulations.back(),
                             blocks.empty() && dit_slots.empty(),
                             block_workspace, rope_cos, rope_sin,
                             cancellation, error)) {
          return false;
        }
        continue;
      }
      const auto load_begin = Clock::now();
      auto session = DitBlockSession::Create(
          *inventory,
          {.block_index = block,
           .rows = layout.rows(),
           .modulation_rows =
               static_cast<std::size_t>(time_rows.time_rows) * kDitModalities,
           .row_parallel_attention = row_parallel_attention,
           .validate_gemm_plans = blocks.empty(),
           .lora = lora},
          block_workspace, cancellation, error);
      if (session == nullptr ||
          !session->PrepareConstants(modulation, rope_cos, rope_sin,
                                     cancellation, error)) {
        return false;
      }
      base_telemetry.core_load_ms += Milliseconds(load_begin, Clock::now());
      base_telemetry.core_weight_bytes += session->weight_bytes();
      base_telemetry.scratch_bytes += session->activation_bytes();
      base_telemetry.core_gemm_plan_validations +=
          session->gemm_plan_validations();
      base_telemetry.cumulative_allocation_bytes +=
          session->weight_bytes() + session->activation_bytes();
      blocks.push_back(std::move(session));
    }
    ReportStreaming();
    const auto final_begin = Clock::now();
    if (!Modulation(kDitBlocks, "final_layer.adaln_proj",
                    kFinalModulationWidth, time_embedding, true, cancellation,
                    &final_modulation_host, error)) {
      return false;
    }
    base_telemetry.adaln_precompute_ms +=
        Milliseconds(final_begin, Clock::now());
    return true;
  }

  // MiniMax-H3-Image: the video patch projection and the shared final norm
  // of the transformer, and the stacked PDD heads [steps][96][5376] /
  // [steps][96] in place of final_layer.video_out (the release never uses
  // that head).
  bool LoadImageHeads(const CancellationToken* cancellation,
                      std::string* error) {
    const std::uint64_t steps =
        static_cast<std::uint64_t>(schedule.evaluations());
    const TensorDescriptor* video_weight =
        RequireTensor(*inventory, "video_patch_proj.weight", DType::kFloat32,
                      {kDitHiddenSize, kH3VideoPatchWidth}, error);
    const TensorDescriptor* video_bias =
        RequireTensor(*inventory, "video_patch_proj.bias", DType::kFloat32,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* final_norm =
        RequireTensor(*inventory, "final_layer.norm.weight", DType::kBFloat16,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* heads_weight =
        RequireTensor(*inventory, "pdd.video_out.weight", DType::kFloat32,
                      {steps, kH3VideoPatchWidth, kDitHiddenSize}, error);
    const TensorDescriptor* heads_bias =
        RequireTensor(*inventory, "pdd.video_out.bias", DType::kFloat32,
                      {steps, kH3VideoPatchWidth}, error);
    if (video_weight == nullptr || video_bias == nullptr ||
        final_norm == nullptr || heads_weight == nullptr ||
        heads_bias == nullptr) {
      return false;
    }
    if (!Load(*video_weight, &video_patch_weight, cancellation, error) ||
        !Load(*video_bias, &video_patch_bias, cancellation, error) ||
        !Load(*final_norm, &final_norm_weight, cancellation, error) ||
        !Load(*heads_weight, &final_video_weight, cancellation, error) ||
        !Load(*heads_bias, &final_video_bias, cancellation, error) ||
        !final_modulation.Allocate(
            final_modulation_host.size() * sizeof(std::uint16_t), error) ||
        !CopyAsync(final_modulation.data(), final_modulation_host.data(),
                   final_modulation.bytes(), hipMemcpyHostToDevice,
                   "copy H3-Image final modulation", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += final_modulation.bytes();
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3-Image heads", status));
      return false;
    }
    return true;
  }

  [[nodiscard]] bool PiFlow() const noexcept {
    return lora != nullptr && lora->pi_flow();
  }

  // pi-H3 replaces the final RMSNorm weight and both output heads (F16 in
  // the adapter, BF16 values as LakonLab runs them). The norm stays BF16 on
  // the device, the heads F32 like the released ones.
  bool ReplacePiFlowHeads(std::string* error) {
    struct Head {
      const char* name;
      std::uint64_t elements;
      DeviceBuffer* buffer;
      bool bf16;
    };
    const std::array<Head, 5> heads = {{
        {"final_layer.norm.weight", kDitHiddenSize, &final_norm_weight, true},
        {"final_layer.video_out.weight", kH3VideoPatchWidth * kDitHiddenSize,
         &final_video_weight, false},
        {"final_layer.video_out.bias", kH3VideoPatchWidth, &final_video_bias,
         false},
        {"final_layer.audio_out.weight",
         kH3AudioLatentChannels * kDitHiddenSize, &final_audio_weight, false},
        {"final_layer.audio_out.bias", kH3AudioLatentChannels,
         &final_audio_bias, false},
    }};
    for (const Head& head : heads) {
      std::vector<float> values;
      if (!lora->ReadTensor(head.name, head.elements, &values, error)) {
        return false;
      }
      const std::size_t bytes =
          values.size() * (head.bf16 ? sizeof(std::uint16_t) : sizeof(float));
      if (head.buffer->bytes() != bytes) {
        SetError(error, std::string("pi-H3 head size differs: ") + head.name);
        return false;
      }
      std::vector<std::uint16_t> narrow;
      if (head.bf16) {
        narrow.resize(values.size());
        for (std::size_t index = 0; index < values.size(); ++index) {
          narrow[index] = RoundToBf16(values[index]);
        }
      }
      const void* source = head.bf16 ? static_cast<const void*>(narrow.data())
                                     : static_cast<const void*>(values.data());
      // Synchronous: the host vectors die at the end of the iteration.
      const hipError_t status = hipMemcpy(head.buffer->data(), source, bytes,
                                          hipMemcpyHostToDevice);
      if (status != hipSuccess) {
        SetError(error, HipError("copy pi-H3 head", status));
        return false;
      }
    }
    return true;
  }

  bool LoadHeads(const CancellationToken* cancellation, std::string* error) {
    if (image) {
      return LoadImageHeads(cancellation, error);
    }
    const TensorDescriptor* video_weight =
        RequireTensor(*inventory, "video_patch_proj.weight", DType::kFloat32,
                      {kDitHiddenSize, kH3VideoPatchWidth}, error);
    const TensorDescriptor* video_bias =
        RequireTensor(*inventory, "video_patch_proj.bias", DType::kFloat32,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* audio_weight =
        RequireTensor(*inventory, "audio_patch_proj.weight", DType::kFloat32,
                      {kDitHiddenSize, kH3AudioLatentChannels}, error);
    const TensorDescriptor* audio_bias =
        RequireTensor(*inventory, "audio_patch_proj.bias", DType::kFloat32,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* final_norm =
        RequireTensor(*inventory, "final_layer.norm.weight", DType::kBFloat16,
                      {kDitHiddenSize}, error);
    const TensorDescriptor* final_video_weight_descriptor = RequireTensor(
        *inventory, "final_layer.video_out.weight", DType::kFloat32,
        {kH3VideoPatchWidth, kDitHiddenSize}, error);
    const TensorDescriptor* final_video_bias_descriptor =
        RequireTensor(*inventory, "final_layer.video_out.bias", DType::kFloat32,
                      {kH3VideoPatchWidth}, error);
    const TensorDescriptor* final_audio_weight_descriptor = RequireTensor(
        *inventory, "final_layer.audio_out.weight", DType::kFloat32,
        {kH3AudioLatentChannels, kDitHiddenSize}, error);
    const TensorDescriptor* final_audio_bias_descriptor =
        RequireTensor(*inventory, "final_layer.audio_out.bias", DType::kFloat32,
                      {kH3AudioLatentChannels}, error);
    if (video_weight == nullptr || video_bias == nullptr ||
        audio_weight == nullptr || audio_bias == nullptr ||
        final_norm == nullptr || final_video_weight_descriptor == nullptr ||
        final_video_bias_descriptor == nullptr ||
        final_audio_weight_descriptor == nullptr ||
        final_audio_bias_descriptor == nullptr) {
      return false;
    }
    if (!Load(*video_weight, &video_patch_weight, cancellation, error) ||
        !Load(*video_bias, &video_patch_bias, cancellation, error) ||
        !Load(*audio_weight, &audio_patch_weight, cancellation, error) ||
        !Load(*audio_bias, &audio_patch_bias, cancellation, error) ||
        !Load(*final_norm, &final_norm_weight, cancellation, error) ||
        !Load(*final_video_weight_descriptor, &final_video_weight, cancellation,
              error) ||
        !Load(*final_video_bias_descriptor, &final_video_bias, cancellation,
              error) ||
        !Load(*final_audio_weight_descriptor, &final_audio_weight, cancellation,
              error) ||
        !Load(*final_audio_bias_descriptor, &final_audio_bias, cancellation,
              error) ||
        !final_modulation.Allocate(
            final_modulation_host.size() * sizeof(std::uint16_t), error) ||
        !CopyAsync(final_modulation.data(), final_modulation_host.data(),
                   final_modulation.bytes(), hipMemcpyHostToDevice,
                   "copy H3 final modulation", error)) {
      return false;
    }
    base_telemetry.cumulative_allocation_bytes += final_modulation.bytes();
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 persistent heads", status));
      return false;
    }
    return !PiFlow() || ReplacePiFlowHeads(error);
  }

  bool AllocateIo(std::string* error) {
    const std::size_t video_elements =
        kH3VideoLatentChannels *
        static_cast<std::size_t>(geometry.temporal.video_latent_frames) *
        static_cast<std::size_t>(geometry.latent_height) *
        static_cast<std::size_t>(geometry.latent_width);
    const std::size_t audio_elements =
        kH3AudioLatentChannels * kH3AudioTracks *
        static_cast<std::size_t>(geometry.temporal.audio_latent_frames);
    const std::size_t video_rows = layout.video_target_rows;
    const std::size_t audio_rows = layout.audio_target_rows;
    const std::size_t hidden_elements = layout.rows() * kDitHiddenSize;
    // The F32 scratch holds one pass of ProjectRows / ProjectFinalHead.
    projection_chunk_rows = std::max<std::size_t>(ProjectionChunkRows(), 1);
    const std::size_t maximum_projection_rows =
        std::min(std::max({video_rows, audio_rows, layout.condition_rows,
                           layout.audio_condition_rows}),
                 projection_chunk_rows);
    const auto bf16 = [](std::size_t elements) {
      return elements * sizeof(std::uint16_t);
    };
    if (!video_sample.Allocate(video_elements * sizeof(float), error) ||
        !audio_sample.Allocate(audio_elements * sizeof(float), error) ||
        !projection_scratch_f32.Allocate(
            maximum_projection_rows * kDitHiddenSize * sizeof(float), error) ||
        !hidden_device.Allocate(bf16(hidden_elements), error) ||
        !block_row_map.Allocate(layout.rows() * sizeof(std::uint32_t), error) ||
        !video_velocity_f32.Allocate(video_elements * sizeof(float), error) ||
        !audio_velocity_f32.Allocate(audio_elements * sizeof(float), error) ||
        (reuse_interval > 1 && (!previous_video_velocity_f32.Allocate(
                                    video_elements * sizeof(float), error) ||
                                !previous_audio_velocity_f32.Allocate(
                                    audio_elements * sizeof(float), error)))) {
      return false;
    }
    if (layout.condition_rows != 0) {
      if (condition_rows_host.size() !=
              layout.condition_rows * kH3VideoPatchWidth ||
          !condition_sample.Allocate(condition_rows_host.size() * sizeof(float),
                                     error)) {
        if (error != nullptr && error->empty()) {
          *error = "MiniMax H3 keyframe rows differ from the layout";
        }
        return false;
      }
      const hipError_t status =
          hipMemcpy(condition_sample.data(), condition_rows_host.data(),
                    condition_sample.bytes(), hipMemcpyHostToDevice);
      if (status != hipSuccess) {
        SetError(error, HipError("copy H3 keyframe rows", status));
        return false;
      }
    }
    if (layout.audio_condition_rows != 0) {
      if (audio_condition_rows_host.size() !=
              layout.audio_condition_rows * kH3AudioLatentChannels ||
          !audio_condition_sample.Allocate(
              audio_condition_rows_host.size() * sizeof(float), error)) {
        if (error != nullptr && error->empty()) {
          *error = "MiniMax H3 audio guide rows differ from the layout";
        }
        return false;
      }
      const hipError_t status = hipMemcpy(
          audio_condition_sample.data(), audio_condition_rows_host.data(),
          audio_condition_sample.bytes(), hipMemcpyHostToDevice);
      if (status != hipSuccess) {
        SetError(error, HipError("copy H3 audio guide rows", status));
        return false;
      }
    }
    if (!audio_keep_ranges.empty()) {
      if (audio_keep_rows_host.size() != audio_elements ||
          !audio_keep_sample.Allocate(audio_elements * sizeof(float), error)) {
        if (error != nullptr && error->empty()) {
          *error = "MiniMax H3 audio mask rows differ from the layout";
        }
        return false;
      }
      const hipError_t status =
          hipMemcpy(audio_keep_sample.data(), audio_keep_rows_host.data(),
                    audio_keep_sample.bytes(), hipMemcpyHostToDevice);
      if (status != hipSuccess) {
        SetError(error, HipError("copy H3 audio mask rows", status));
        return false;
      }
    }
    if (!PrepareSparseAttention(error)) {
      return false;
    }
    video_rows_host.resize(video_elements);
    audio_rows_host.resize(audio_elements);
    forward_history.reserve(static_cast<std::size_t>(schedule.evaluations()) +
                            16U);
    const std::array<const DeviceBuffer*, 9> buffers = {
        &video_sample,
        &audio_sample,
        &projection_scratch_f32,
        &hidden_device,
        &block_row_map,
        &video_velocity_f32,
        &audio_velocity_f32,
        &previous_video_velocity_f32,
        &previous_audio_velocity_f32,
    };
    std::uint64_t bytes = projection_gemm.workspace_bytes() +
                          condition_sample.bytes() +
                          audio_condition_sample.bytes() +
                          sparse_order.bytes() + sparse_position.bytes();
    for (const DeviceBuffer* buffer : buffers) {
      bytes += buffer->bytes();
    }
    base_telemetry.persistent_bytes =
        base_telemetry.core_weight_bytes + video_patch_weight.bytes() +
        video_patch_bias.bytes() + audio_patch_weight.bytes() +
        audio_patch_bias.bytes() + final_norm_weight.bytes() +
        final_video_weight.bytes() + final_video_bias.bytes() +
        final_audio_weight.bytes() + final_audio_bias.bytes() +
        final_modulation.bytes() + bytes;
    base_telemetry.cumulative_allocation_bytes += bytes;
    base_telemetry.peak_live_bytes =
        base_telemetry.persistent_bytes + base_telemetry.scratch_bytes;
    base_telemetry.scratch_address =
        blocks.empty() ? 0 : blocks.front()->scratch_address();
    return true;
  }

  // Block-sparse attention: only generated video rows are routed; they sit
  // at the end of the sequence in (frame, row, column) patch order. Leaves
  // sparse_ready false (dense attention) when not enabled or not eligible.
  bool PrepareSparseAttention(std::string* error) {
    sparse_config = SparseAttentionConfigFromEnvironment(sparse_requested);
    base_telemetry.sparse_requested = sparse_config.enabled;
    base_telemetry.sparse_attention = sparse_config.enabled;
    base_telemetry.sparse_density = sparse_config.density;
    base_telemetry.sparse_warmup_evaluations =
        SparseWarmupEvaluations(sparse_config, schedule.evaluations());
    base_telemetry.sparse_dense_layers = sparse_config.dense_layers;
    const std::size_t rows = layout.rows();
    const std::size_t video_rows = layout.video_target_rows;
    if (!sparse_config.enabled || image || !row_parallel_attention ||
        rows < kSparseMinRows || video_rows == 0 || video_rows > rows ||
        layout.latent_height % 2 != 0 || layout.latent_width % 2 != 0) {
      if (sparse_config.enabled) {
        base_telemetry.sparse_attention = false;
      }
      return true;
    }
    const std::size_t video_begin = rows - video_rows;
    const std::vector<std::uint32_t> order = SparseRowOrder(
        rows, video_begin, layout.video_latent_frames,
        layout.latent_height / 2, layout.latent_width / 2);
    const std::vector<std::uint32_t> position = InvertRowOrder(order);
    if (order.empty() || position.empty() ||
        !MakeSparseGeometry(rows, kDitAttentionHeads, video_begin,
                            sparse_config.density)
             .valid()) {
      base_telemetry.sparse_attention = false;
      return true;
    }
    const std::size_t bytes = rows * sizeof(std::uint32_t);
    if (!sparse_order.Allocate(bytes, error) ||
        !sparse_position.Allocate(bytes, error)) {
      return false;
    }
    hipError_t status = hipMemcpy(sparse_order.data(), order.data(), bytes,
                                  hipMemcpyHostToDevice);
    if (status == hipSuccess) {
      status = hipMemcpy(sparse_position.data(), position.data(), bytes,
                         hipMemcpyHostToDevice);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("copy H3 sparse attention order", status));
      return false;
    }
    sparse_run = {.video_begin = static_cast<std::uint32_t>(video_begin),
                  .order = sparse_order.As<std::uint32_t>(),
                  .position = sparse_position.As<std::uint32_t>(),
                  .density = sparse_config.density,
                  .summaries = sparse_config.summaries};
    sparse_ready = true;
    return true;
  }

  // Audio noise mask: the kept rows back to the clean source (queued on
  // the stream; the caller synchronizes).
  bool RestoreKeptAudio(std::string* error) {
    for (const auto& [begin, end] : audio_keep_ranges) {
      const std::size_t offset = begin * kH3AudioLatentChannels;
      if (!CopyAsync(audio_sample.As<float>() + offset,
                     audio_keep_sample.As<float>() + offset,
                     (end - begin) * kH3AudioLatentChannels * sizeof(float),
                     hipMemcpyDeviceToDevice, "restore H3 kept audio rows",
                     error)) {
        return false;
      }
    }
    return true;
  }

  bool UploadLatents(std::span<const float> video_latent,
                     std::span<const float> audio_latent, std::string* error) {
    if (!PatchifyVideo(video_latent, kH3VideoLatentChannels,
                       geometry.temporal.video_latent_frames,
                       geometry.latent_height, geometry.latent_width,
                       video_rows_host, error) ||
        (!audio_rows_host.empty() &&
         !PackAudio(audio_latent, kH3AudioLatentChannels,
                    geometry.temporal.audio_latent_frames, audio_rows_host,
                    error)) ||
        (audio_rows_host.empty() && !audio_latent.empty()) ||
        !CopyAsync(video_sample.data(), video_rows_host.data(),
                   video_rows_host.size() * sizeof(float),
                   hipMemcpyHostToDevice, "copy H3 video latent", error) ||
        (!audio_rows_host.empty() &&
         !CopyAsync(audio_sample.data(), audio_rows_host.data(),
                    audio_rows_host.size() * sizeof(float),
                    hipMemcpyHostToDevice, "copy H3 audio latent", error)) ||
        !RestoreKeptAudio(error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 latent upload", status));
      return false;
    }
    return true;
  }

  bool ForwardDevice(int step, const CancellationToken* cancellation,
                     bool read_velocity, DenoiserVelocity* velocity,
                     std::string* error) {
    if (step < 0 || step >= schedule.evaluations()) {
      SetError(error, "MiniMax H3 denoiser step is out of range");
      return false;
    }
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 denoiser cancelled before forward");
      return false;
    }
    const auto begin = Clock::now();
    stage_profile::Begin(step, stream);
    const std::size_t condition_offset = layout.text_rows * kDitHiddenSize;
    const std::size_t audio_condition_offset =
        (layout.text_rows + layout.condition_rows) * kDitHiddenSize;
    const std::size_t audio_offset = (layout.text_rows + layout.condition_rows +
                                      layout.audio_condition_rows) *
                                     kDitHiddenSize;
    const std::size_t video_offset =
        audio_offset + layout.audio_target_rows * kDitHiddenSize;
    std::uint16_t* trunk = hidden_device.As<std::uint16_t>();
    // The keyframe rows never change, but the trunk is carried in place, so
    // their projection is rebuilt with the other inputs every step. Audio
    // guide rows take the audio patch projection of the clean guide.
    // Compose the token sequence directly in its first trunk input buffer.
    // Separate projected-token allocations and D2D copies serve no purpose.
    if ((layout.condition_rows != 0 &&
         !ProjectRows(video_patch_weight.As<float>(),
                      video_patch_bias.As<float>(),
                      condition_sample.As<float>(), layout.condition_rows,
                      kH3VideoPatchWidth, trunk + condition_offset, error)) ||
        (layout.audio_condition_rows != 0 &&
         !ProjectRows(audio_patch_weight.As<float>(),
                      audio_patch_bias.As<float>(),
                      audio_condition_sample.As<float>(),
                      layout.audio_condition_rows, kH3AudioLatentChannels,
                      trunk + audio_condition_offset, error)) ||
        !ProjectRows(video_patch_weight.As<float>(),
                     video_patch_bias.As<float>(), video_sample.As<float>(),
                     layout.video_target_rows, kH3VideoPatchWidth,
                     trunk + video_offset, error) ||
        (layout.audio_target_rows != 0 &&
         !ProjectRows(audio_patch_weight.As<float>(),
                      audio_patch_bias.As<float>(), audio_sample.As<float>(),
                      layout.audio_target_rows, kH3AudioLatentChannels,
                      trunk + audio_offset, error))) {
      return false;
    }
    const std::size_t text_bytes =
        refined_text_host.size() * sizeof(std::uint16_t);
    if (!CheckLaunch("H3 patch projections", error) ||
        !CopyAsync(hidden_device.data(), refined_text_host.data(), text_bytes,
                   hipMemcpyHostToDevice, "copy H3 refined text", error) ||
        !CopyAsync(block_row_map.data(),
                   row_maps[static_cast<std::size_t>(step)].data(),
                   block_row_map.bytes(), hipMemcpyHostToDevice,
                   "copy H3 block row map", error)) {
      return false;
    }

    stage_profile::Mark("patch_projections", stream);
    std::uint64_t block_dispatches = 0;
    // A block consumes its input before producing the final gated residual;
    // carry the trunk in place instead of reserving a second full hidden state.
    std::uint16_t* hidden_input = hidden_device.As<std::uint16_t>();
    const bool control_on =
        control != nullptr && control_active[static_cast<std::size_t>(step)];
    const bool dump = step == ControlDumpStep();
    if (dump && !DumpControlMeta(step, error)) {
      return false;
    }
    if (control_on && !CopyAsync(control_pristine.data(), hidden_input,
                                 control_pristine.bytes(),
                                 hipMemcpyDeviceToDevice,
                                 "keep H3 control input", error)) {
      return false;
    }
    if (dump && !DumpDevice("trunk_input", hidden_input,
                            hidden_device.bytes(), stream)) {
      SetError(error, "cannot dump H3 trunk input");
      return false;
    }
    std::size_t next_control = 0;
    bool injected = false;
    // Resident blocks first, then the streamed ones through their slots.
    const std::size_t block_count = blocks.size() + dit_streamed.size();
    for (std::size_t block = 0; block < block_count; ++block) {
      if (IsCancelled(cancellation)) {
        SetError(error, "MiniMax H3 denoiser cancelled after block " +
                            std::to_string(block));
        return false;
      }
      // An injection changes the trunk after the block, so neither that
      // block nor the next one may carry the fused RMS of the trunk.
      const bool inject = control_on &&
                          next_control < control_layers.size() &&
                          control_layers[next_control] == block;
      const bool streamed = block >= blocks.size();
      DitBlockSession* session =
          streamed
              ? PrepareBlockSlot(block - blocks.size(), cancellation, error)
              : blocks[block].get();
      if (session == nullptr) {
        return false;
      }
      DitBlockTelemetry block_telemetry;
      const bool sparse_block =
          sparse_ready &&
          SparseBlockActive(sparse_config, step, schedule.evaluations(),
                            session->block_index(), layout.rows());
      if (!session->RunPreparedDevice(
              hidden_input, block_row_map.As<std::uint32_t>(), hidden_input,
              static_cast<void*>(stream), block != 0 && !injected,
              block + 1U < block_count && !inject, cancellation,
              &block_telemetry, error, sparse_block ? &sparse_run : nullptr)) {
        return false;
      }
      if (block_telemetry.sparse_attention) {
        ++base_telemetry.sparse_blocks;
      } else if (sparse_block) {
        ++base_telemetry.sparse_fallback_blocks;
      }
      if (streamed) {
        // The slot's next reload waits for this queued run.
        BlockSlot& slot =
            dit_slots[(block - blocks.size()) % dit_slots.size()];
        if (hipEventRecord(slot.done, stream) != hipSuccess) {
          (void)hipGetLastError();
          SetError(error, "cannot record an H3 block slot event");
          return false;
        }
        slot.pending = true;
      }
      block_dispatches += block_telemetry.dispatches;
      if (dump && block == 0 &&
          !DumpDevice("trunk_block0", hidden_input, hidden_device.bytes(),
                      stream)) {
        SetError(error, "cannot dump H3 trunk");
        return false;
      }
      if (inject) {
        if (!RunControl(next_control, hidden_input, dump, cancellation,
                        error)) {
          return false;
        }
        ++next_control;
        if (dump && block == 0 &&
            !DumpDevice("trunk_block0_control", hidden_input,
                        hidden_device.bytes(), stream)) {
          SetError(error, "cannot dump H3 trunk");
          return false;
        }
      }
      injected = inject;
    }
    if (dump && !DumpDevice("trunk_output", hidden_input,
                            hidden_device.bytes(), stream)) {
      SetError(error, "cannot dump H3 trunk output");
      return false;
    }

    if (layout.audio_target_rows != 0 &&
        !ProjectFinalHead(hidden_input + audio_offset,
                          time_rows.audio_rows[step],
                          final_audio_weight.As<float>(),
                          final_audio_bias.As<float>(),
                          layout.audio_target_rows, kH3AudioLatentChannels,
                          audio_velocity_f32.As<float>(),
                          "H3 final audio normalization", error)) {
      return false;
    }
    // H3-Image: step `i` projects with PDD head `i`.
    const std::size_t head_offset =
        image ? static_cast<std::size_t>(step) * kH3VideoPatchWidth : 0U;
    if (!ProjectFinalHead(
            hidden_input + video_offset, time_rows.video_rows[step],
            final_video_weight.As<float>() + head_offset * kDitHiddenSize,
            final_video_bias.As<float>() + head_offset,
            layout.video_target_rows, kH3VideoPatchWidth,
            video_velocity_f32.As<float>(), "H3 final video normalization",
            error) ||
        !CheckLaunch("H3 final velocity heads", error)) {
      return false;
    }
    stage_profile::Mark("final_heads", stream);
    if (dump &&
        (!DumpDevice("video_velocity", video_velocity_f32.data(),
                     video_velocity_f32.bytes(), stream) ||
         !DumpDevice("audio_velocity", audio_velocity_f32.data(),
                     audio_velocity_f32.bytes(), stream))) {
      SetError(error, "cannot dump H3 velocity");
      return false;
    }
    if (read_velocity) {
      if (velocity == nullptr ||
          velocity->video.size() !=
              video_velocity_f32.bytes() / sizeof(float) ||
          velocity->audio.size() !=
              audio_velocity_f32.bytes() / sizeof(float)) {
        SetError(error, "MiniMax H3 velocity output shape differs");
        return false;
      }
      if (!CopyAsync(velocity->video.data(), video_velocity_f32.data(),
                     video_velocity_f32.bytes(), hipMemcpyDeviceToHost,
                     "read H3 video velocity", error) ||
          !CopyAsync(velocity->audio.data(), audio_velocity_f32.data(),
                     audio_velocity_f32.bytes(), hipMemcpyDeviceToHost,
                     "read H3 audio velocity", error)) {
        return false;
      }
    }
    const hipError_t status = hipStreamSynchronize(stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 full forward", status));
      return false;
    }
    stage_profile::End();
    if (read_velocity && (!IsFinite(velocity->video, "video_velocity",
                                    &base_telemetry.first_non_finite) ||
                          !IsFinite(velocity->audio, "audio_velocity",
                                    &base_telemetry.first_non_finite))) {
      SetError(error, "MiniMax H3 forward produced non-finite velocity");
      return false;
    }
    forward_history.push_back(Milliseconds(begin, Clock::now()));
    // Two patch projections and their casts; two final norms, projections
    // and biases. Memory copies are not model-kernel dispatches.
    base_telemetry.dispatches += 4 + block_dispatches + 6;
    return true;
  }

  void PublishTelemetry(DenoiserTelemetry* telemetry) const {
    if (telemetry == nullptr) {
      return;
    }
    *telemetry = base_telemetry;
    telemetry->forward_ms = forward_history;
  }
};

DenoiserSession::DenoiserSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DenoiserSession::~DenoiserSession() = default;
DenoiserSession::DenoiserSession(DenoiserSession&&) noexcept = default;
DenoiserSession& DenoiserSession::operator=(DenoiserSession&&) noexcept =
    default;

std::unique_ptr<DenoiserSession> DenoiserSession::Create(
    const ModelInventory& inventory, const DenoiserOptions& options,
    const DenoiserConditioning& conditioning,
    const CancellationToken* cancellation, DenoiserTelemetry* telemetry,
    std::string* error) {
  const auto setup_begin = Clock::now();
  const Faults faults_before = ReadFaults();
  if (options.evaluations < 2 || options.evaluations > kH3MaximumEvaluations ||
      options.active_blocks < 3 ||
      options.active_blocks > static_cast<int>(kDitBlocks) ||
      options.reuse_interval < 1 || options.reuse_interval > 32 ||
      options.text_rows == 0 ||
      conditioning.layer50.size() !=
          options.text_rows * kH3TextConditionWidth ||
      (!conditioning.tags.empty() &&
       conditioning.tags.size() != options.text_rows) ||
      conditioning.keyframe_latents.size() !=
          conditioning.keyframe_frames.size() ||
      IsCancelled(cancellation)) {
    SetError(error, "invalid MiniMax H3 denoiser creation arguments");
    return nullptr;
  }
  if (!conditioning.keyframe_latent_frames.empty() &&
      conditioning.keyframe_latent_frames.size() !=
          conditioning.keyframe_frames.size()) {
    SetError(error, "invalid MiniMax H3 denoiser guide clip arguments");
    return nullptr;
  }
  if (options.control != nullptr &&
      options.active_blocks != static_cast<int>(kDitBlocks)) {
    SetError(error,
             "the MiniMax H3 Fun-ControlNet needs all 50 blocks (preset "
             "exact or a step LoRA)");
    return nullptr;
  }
  std::vector<ImageGuidePlacement> image_placements;
  for (std::size_t index = 0; index < conditioning.keyframe_frames.size();
       ++index) {
    const int latent_frames = conditioning.keyframe_latent_frames.empty()
                                  ? 1
                                  : conditioning.keyframe_latent_frames[index];
    // 5k + 2 latent frames come from 17k + 5 pixel frames.
    const int pixel_frames =
        latent_frames <= 1 ? 1 : ((latent_frames - 2) / 5) * 17 + 5;
    image_placements.push_back({.frame = conditioning.keyframe_frames[index],
                                .latent_frames = latent_frames,
                                .pixel_frames = pixel_frames});
  }
  std::vector<AudioGuidePlacement> audio_placements;
  for (const AudioGuideLatent& guide : conditioning.audio_guides) {
    if (guide.latent_frames < 1 ||
        guide.latent.size() != static_cast<std::size_t>(guide.latent_frames) *
                                   kH3AudioLatentChannels * kH3AudioTracks) {
      SetError(error, "MiniMax H3 audio guide latent has an invalid shape");
      return nullptr;
    }
    audio_placements.push_back(
        {.frame = guide.frame, .latent_frames = guide.latent_frames});
  }
  std::vector<ReferencePlacement> reference_placements;
  bool reference_pictures = false;
  bool reference_sound = false;
  for (const ReferenceLatent& reference : conditioning.references) {
    reference_placements.push_back(reference.placement);
    reference_pictures |= reference.placement.kind != ReferenceKind::kAudio;
    reference_sound |= reference.placement.audio_latent_frames > 0;
  }
  // MiniMax-H3-Image: text and, for an edit, one-frame reference images
  // (BuildImageEditLayout checks them); no guides, control or audio.
  if (options.image &&
      (!image_placements.empty() || !audio_placements.empty() ||
       reference_sound || options.control != nullptr ||
       !conditioning.audio_keep.empty() || options.reuse_interval != 1 ||
       options.sigmas.size() !=
           static_cast<std::size_t>(options.evaluations) + 1U ||
       options.geometry.temporal.video_latent_frames != 1 ||
       options.geometry.temporal.audio_latent_frames != 0)) {
    SetError(error, "invalid MiniMax-H3-Image denoiser arguments");
    return nullptr;
  }
  auto layout =
      options.image
          ? BuildImageEditLayout(options.text_rows, reference_placements,
                                 options.geometry.latent_height,
                                 options.geometry.latent_width, error)
          : BuildReferenceLayout(options.text_rows, options.geometry,
                                 image_placements, audio_placements,
                                 reference_placements, error);
  if (!layout) {
    return nullptr;
  }
  const bool pi_flow = options.lora != nullptr && options.lora->pi_flow();
  // pi-H3 (stage A, VAE adapters): every step on every block, no CFG, no
  // Fun-ControlNet (its AdaLN needs the full time MLP), no Ref2VA (the
  // adapters are distilled for T2VA / FL2VA only), not H3-Image.
  if (pi_flow && (options.image || options.control != nullptr ||
                  options.reuse_interval != 1 ||
                  options.active_blocks != static_cast<int>(kDitBlocks) ||
                  !conditioning.references.empty())) {
    SetError(error,
             "pi-H3 runs T2VA/FL2VA on all 50 blocks without step reuse, "
             "control or references");
    return nullptr;
  }
  auto schedule =
      options.image ? BuildProvidedSchedule(options.sigmas, error)
      : pi_flow     ? BuildPiFlowSchedule(options.evaluations,
                                          options.lora->pi_flow_max_raw_t(),
                                          error, options.video_sigma_shift,
                                          options.audio_sigma_shift)
                    : BuildServingSchedule(options.evaluations, error,
                                           options.video_sigma_shift,
                                           options.audio_sigma_shift);
  if (!schedule) {
    return nullptr;
  }
  auto time_rows = BuildTimeRowSchedule(*schedule, error);
  if (!time_rows) {
    return nullptr;
  }
  if (!conditioning.keyframe_frames.empty() || reference_pictures) {
    AppendConditionTimeRow(&*time_rows);
  }
  // Audio noise mask: rows the mask keeps run on the audio guide's clean
  // timestep (ComfyUI pins them at max(t_audio, 1.0)).
  const std::size_t audio_rows_expected =
      kH3AudioTracks *
      static_cast<std::size_t>(options.geometry.temporal.audio_latent_frames);
  if (!conditioning.audio_keep.empty() &&
      (conditioning.audio_keep.size() != audio_rows_expected ||
       conditioning.audio_mask_latent.size() !=
           audio_rows_expected * kH3AudioLatentChannels)) {
    SetError(error, "MiniMax H3 audio mask differs from the audio track");
    return nullptr;
  }
  const bool keeps_audio =
      std::ranges::any_of(conditioning.audio_keep,
                          [](std::uint8_t keep) { return keep != 0; });
  if (!conditioning.audio_guides.empty() || keeps_audio || reference_sound) {
    AppendAudioConditionTimeRow(&*time_rows);
  }
  auto euler_plan = BuildEulerPlan(*schedule, options.reuse_interval, error);
  if (!euler_plan) {
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->inventory = &inventory;
  impl->image = options.image;
  impl->geometry = options.geometry;
  impl->layout = std::move(*layout);
  impl->schedule = std::move(*schedule);
  impl->time_rows = std::move(*time_rows);
  impl->euler_plan = std::move(*euler_plan);
  impl->active_blocks = options.active_blocks;
  impl->reuse_interval = options.reuse_interval;
  impl->row_parallel_attention = options.row_parallel_attention;
  impl->sparse_requested = options.sparse_attention;
  impl->base_telemetry.row_parallel_attention = options.row_parallel_attention;
  impl->lora = options.lora;
  impl->control = options.control;
  impl->dit_resident = std::min(options.dit_resident_blocks, kDitBlocks);
  impl->dit_slot_count = std::clamp<std::size_t>(options.dit_stream_slots, 1, 2);
  const std::size_t keyframe_elements =
      kH3VideoLatentChannels *
      static_cast<std::size_t>(options.geometry.latent_height) *
      static_cast<std::size_t>(options.geometry.latent_width);
  // Guide clips span several latent frames: [24][latent frames][h][w],
  // patchified frame by frame like the target video.
  impl->condition_rows_host.resize(impl->layout.condition_rows *
                                   kH3VideoPatchWidth);
  {
    std::size_t offset = 0;
    for (std::size_t index = 0; index < conditioning.keyframe_latents.size();
         ++index) {
      const std::vector<float>& latent = conditioning.keyframe_latents[index];
      const int latent_frames = image_placements[index].latent_frames;
      const std::size_t elements =
          keyframe_elements * static_cast<std::size_t>(latent_frames);
      if (latent.size() != elements ||
          offset + elements > impl->condition_rows_host.size() ||
          !PatchifyVideo(latent, kH3VideoLatentChannels, latent_frames,
                         options.geometry.latent_height,
                         options.geometry.latent_width,
                         std::span(impl->condition_rows_host)
                             .subspan(offset, elements),
                         error)) {
        if (error != nullptr && error->empty()) {
          *error = "MiniMax H3 keyframe latent differs from the canvas";
        }
        return nullptr;
      }
      offset += elements;
    }
    // Reference pictures after the guides, each at its own latent size.
    for (const ReferenceLatent& reference : conditioning.references) {
      const ReferencePlacement& placed = reference.placement;
      if (placed.kind == ReferenceKind::kAudio) {
        continue;
      }
      const std::size_t elements =
          kH3VideoLatentChannels *
          static_cast<std::size_t>(placed.latent_frames) *
          static_cast<std::size_t>(placed.latent_height) *
          static_cast<std::size_t>(placed.latent_width);
      if (reference.video.size() != elements ||
          offset + elements > impl->condition_rows_host.size() ||
          !PatchifyVideo(reference.video, kH3VideoLatentChannels,
                         placed.latent_frames, placed.latent_height,
                         placed.latent_width,
                         std::span(impl->condition_rows_host)
                             .subspan(offset, elements),
                         error)) {
        if (error != nullptr && error->empty()) {
          *error = "MiniMax H3 reference latent differs from its placement";
        }
        return nullptr;
      }
      offset += elements;
    }
    if (offset != impl->condition_rows_host.size()) {
      SetError(error, "MiniMax H3 condition rows differ from the layout");
      return nullptr;
    }
  }
  // Audio guide rows in the target audio packing (stereo track major).
  impl->audio_condition_rows_host.resize(impl->layout.audio_condition_rows *
                                         kH3AudioLatentChannels);
  {
    std::size_t offset = 0;
    for (const AudioGuideLatent& guide : conditioning.audio_guides) {
      const std::size_t elements = guide.latent.size();
      if (offset + elements > impl->audio_condition_rows_host.size() ||
          !PackAudio(guide.latent, kH3AudioLatentChannels, guide.latent_frames,
                     std::span(impl->audio_condition_rows_host)
                         .subspan(offset, elements),
                     error)) {
        if (error != nullptr && error->empty()) {
          *error = "MiniMax H3 audio guide differs from the layout";
        }
        return nullptr;
      }
      offset += elements;
    }
    for (const ReferenceLatent& reference : conditioning.references) {
      const int frames = reference.placement.audio_latent_frames;
      if (frames == 0) {
        continue;
      }
      const std::size_t elements = reference.audio.size();
      if (elements != static_cast<std::size_t>(frames) *
                          kH3AudioLatentChannels * kH3AudioTracks ||
          offset + elements > impl->audio_condition_rows_host.size() ||
          !PackAudio(reference.audio, kH3AudioLatentChannels, frames,
                     std::span(impl->audio_condition_rows_host)
                         .subspan(offset, elements),
                     error)) {
        if (error != nullptr && error->empty()) {
          *error = "MiniMax H3 reference audio differs from the layout";
        }
        return nullptr;
      }
      offset += elements;
    }
  }
  impl->text_tags.assign(conditioning.tags.begin(), conditioning.tags.end());
  if (impl->text_tags.empty()) {
    impl->text_tags.assign(options.text_rows, 1);
  }
  impl->row_maps.reserve(static_cast<std::size_t>(options.evaluations));
  for (int step = 0; step < options.evaluations; ++step) {
    auto rows = BuildModulationRowMap(impl->time_rows, step, impl->layout,
                                      impl->text_tags, error);
    if (!rows) {
      return nullptr;
    }
    impl->row_maps.push_back(std::move(*rows));
  }
  if (keeps_audio) {
    const auto target = std::ranges::find_if(
        impl->layout.segments, [](const LayoutSegment& segment) {
          return segment.kind == SegmentKind::kAudioTarget;
        });
    if (target == impl->layout.segments.end() ||
        target->end - target->begin != audio_rows_expected) {
      SetError(error, "MiniMax H3 audio mask differs from the layout");
      return nullptr;
    }
    const std::uint32_t kept_modulation =
        impl->time_rows.audio_condition_row * 3U + 2U;
    for (std::size_t row = 0; row < audio_rows_expected; ++row) {
      if (conditioning.audio_keep[row] == 0) {
        continue;
      }
      for (auto& map : impl->row_maps) {
        map[target->begin + row] = kept_modulation;
      }
      if (impl->audio_keep_ranges.empty() ||
          impl->audio_keep_ranges.back().second != row) {
        impl->audio_keep_ranges.emplace_back(row, row + 1);
      } else {
        impl->audio_keep_ranges.back().second = row + 1;
      }
    }
    impl->audio_keep_rows_host.resize(audio_rows_expected *
                                      kH3AudioLatentChannels);
    if (!PackAudio(conditioning.audio_mask_latent, kH3AudioLatentChannels,
                   options.geometry.temporal.audio_latent_frames,
                   impl->audio_keep_rows_host, error)) {
      return nullptr;
    }
  }
  if (!ValidateTarget(&impl->device, error)) {
    return nullptr;
  }
  hipError_t status =
      hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  if (status == hipSuccess) {
    status =
        hipHostMalloc(&impl->staging, kWeightStagingBytes + kTensorStagingSlack,
                      hipHostMallocDefault);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("create MiniMax H3 denoiser resources", status));
    return nullptr;
  }
  Trace("refine text");
  if (!impl->RefineText(conditioning.layer50, cancellation, error)) {
    Trace(error != nullptr ? error->c_str() : "denoiser stage failed");
    return nullptr;
  }
  if (std::getenv("GUFO_H3_TRACE") != nullptr) {
    std::fprintf(stderr,
                 "h3 trace: rows=%zu text=%zu keyframe=%zu audio_guide=%zu "
                 "audio=%zu video=%zu time_rows=%u\n",
                 impl->layout.rows(), impl->layout.text_rows,
                 impl->layout.condition_rows, impl->layout.audio_condition_rows,
                 impl->layout.audio_target_rows, impl->layout.video_target_rows,
                 impl->time_rows.time_rows);
  }
  Trace("build blocks");
  if (!impl->BuildBlocks(cancellation, error)) {
    Trace(error != nullptr ? error->c_str() : "denoiser stage failed");
    return nullptr;
  }
  impl->StoreAdaLnCache();
  Trace("load heads");
  if (!impl->LoadHeads(cancellation, error)) {
    Trace(error != nullptr ? error->c_str() : "denoiser stage failed");
    return nullptr;
  }
  Trace("allocate io");
  if (!impl->AllocateIo(error)) {
    Trace(error != nullptr ? error->c_str() : "denoiser stage failed");
    return nullptr;
  }
  // Text refinement and modulation precomputation are complete. Inference
  // uses the blocks' shared handle and the FP32 projection handle.
  impl->gemm.Reset();
  (void)hipHostFree(impl->staging);
  impl->staging = nullptr;
  impl->base_telemetry.setup_ms = Milliseconds(setup_begin, Clock::now());
  const Faults faults_after = ReadFaults();
  impl->base_telemetry.minor_page_faults =
      faults_after.minor - faults_before.minor;
  impl->base_telemetry.major_page_faults =
      faults_after.major - faults_before.major;
  impl->base_telemetry.swap_bytes = ReadSwapBytes();
  impl->PublishTelemetry(telemetry);
  return std::unique_ptr<DenoiserSession>(new DenoiserSession(std::move(impl)));
}

std::vector<std::size_t> ControlInjectionLayers(std::size_t blocks) {
  std::vector<std::size_t> layers;
  if (blocks == 0 || blocks > kDitBlocks) {
    return layers;
  }
  const std::size_t stride = kDitBlocks / blocks;
  for (std::size_t layer = 0; layer < kDitBlocks; layer += stride) {
    layers.push_back(layer);
  }
  if (layers.size() != blocks) {
    layers.clear();
  }
  return layers;
}

std::size_t CountControlBlocks(const ModelInventory& inventory) {
  std::size_t blocks = 0;
  while (inventory.FindTensor("control_blocks." + std::to_string(blocks) +
                              ".after_proj.weight") != nullptr) {
    ++blocks;
  }
  return blocks;
}

bool DenoiserSession::Forward(int step, std::span<const float> video_latent,
                              std::span<const float> audio_latent,
                              const CancellationToken* cancellation,
                              DenoiserVelocity* velocity,
                              DenoiserTelemetry* telemetry,
                              std::string* error) {
  const Faults faults_before = ReadFaults();
  if (impl_ == nullptr || velocity == nullptr) {
    SetError(error, "invalid MiniMax H3 forward output");
    return false;
  }
  velocity->video.resize(impl_->video_velocity_f32.bytes() / sizeof(float));
  velocity->audio.resize(impl_->audio_velocity_f32.bytes() / sizeof(float));
  if (!impl_->UploadLatents(video_latent, audio_latent, error) ||
      !impl_->ForwardDevice(step, cancellation, true, velocity, error)) {
    return false;
  }
  std::swap(velocity->video, impl_->video_rows_host);
  std::swap(velocity->audio, impl_->audio_rows_host);
  if (!UnpatchifyVideo(impl_->video_rows_host, kH3VideoLatentChannels,
                       impl_->geometry.temporal.video_latent_frames,
                       impl_->geometry.latent_height,
                       impl_->geometry.latent_width, velocity->video, error) ||
      (!impl_->audio_rows_host.empty() &&
       !UnpackAudio(impl_->audio_rows_host, kH3AudioLatentChannels,
                    impl_->geometry.temporal.audio_latent_frames,
                    velocity->audio, error))) {
    return false;
  }
  const Faults faults_after = ReadFaults();
  impl_->base_telemetry.minor_page_faults +=
      faults_after.minor - faults_before.minor;
  impl_->base_telemetry.major_page_faults +=
      faults_after.major - faults_before.major;
  impl_->base_telemetry.swap_bytes =
      std::max(impl_->base_telemetry.swap_bytes, ReadSwapBytes());
  impl_->PublishTelemetry(telemetry);
  return true;
}

bool DenoiserSession::Denoise(std::span<float> video_latent,
                              std::span<float> audio_latent,
                              const CancellationToken* cancellation,
                              DenoiserTelemetry* telemetry,
                              std::string* error) {
  return DenoiseWithProgress(video_latent, audio_latent, cancellation, nullptr,
                             nullptr, telemetry, error);
}

bool DenoiserSession::DenoiseWithProgress(
    std::span<float> video_latent, std::span<float> audio_latent,
    const CancellationToken* cancellation, DenoiserProgress progress,
    void* progress_opaque, DenoiserTelemetry* telemetry, std::string* error) {
  const Faults faults_before = ReadFaults();
  if (impl_ == nullptr ||
      !impl_->UploadLatents(video_latent, audio_latent, error)) {
    return false;
  }
  double sampler_ms = 0.0;
  double preview_ms = 0.0;
  int previews = 0;
  bool have_velocity = false;
  for (int step = 0; step < impl_->schedule.evaluations(); ++step) {
    const EulerStepPlan& plan =
        impl_->euler_plan[static_cast<std::size_t>(step)];
    if (plan.evaluate) {
      if (have_velocity && impl_->reuse_interval > 1 &&
          (!impl_->CopyAsync(impl_->previous_video_velocity_f32.data(),
                             impl_->video_velocity_f32.data(),
                             impl_->video_velocity_f32.bytes(),
                             hipMemcpyDeviceToDevice,
                             "retain H3 previous video velocity", error) ||
           !impl_->CopyAsync(impl_->previous_audio_velocity_f32.data(),
                             impl_->audio_velocity_f32.data(),
                             impl_->audio_velocity_f32.bytes(),
                             hipMemcpyDeviceToDevice,
                             "retain H3 previous audio velocity", error))) {
        return false;
      }
      if (!impl_->ForwardDevice(step, cancellation, false, nullptr, error)) {
        return false;
      }
      if (!have_velocity && impl_->reuse_interval > 1 &&
          (!impl_->CopyAsync(impl_->previous_video_velocity_f32.data(),
                             impl_->video_velocity_f32.data(),
                             impl_->video_velocity_f32.bytes(),
                             hipMemcpyDeviceToDevice,
                             "initialize H3 previous video velocity", error) ||
           !impl_->CopyAsync(impl_->previous_audio_velocity_f32.data(),
                             impl_->audio_velocity_f32.data(),
                             impl_->audio_velocity_f32.bytes(),
                             hipMemcpyDeviceToDevice,
                             "initialize H3 previous audio velocity", error))) {
        return false;
      }
      have_velocity = true;
    }
    const void* previous_video = impl_->reuse_interval > 1
                                     ? impl_->previous_video_velocity_f32.data()
                                     : impl_->video_velocity_f32.data();
    const void* previous_audio = impl_->reuse_interval > 1
                                     ? impl_->previous_audio_velocity_f32.data()
                                     : impl_->audio_velocity_f32.data();
    // A reused step (no new velocity) would show the previous estimate again.
    if (plan.evaluate &&
        impl_->preview.Wants(step + 1, impl_->schedule.evaluations()) &&
        impl_->video_velocity_f32.bytes() == impl_->video_sample.bytes()) {
      // Denoised estimate as the Euler kernel forms it (without the
      // velocity extrapolation of reused steps), read before the update.
      const auto preview_begin = Clock::now();
      const std::size_t count = impl_->video_sample.bytes() / sizeof(float);
      std::vector<float> sample(count), velocity(count), latent(count);
      if (!impl_->CopyAsync(sample.data(), impl_->video_sample.data(),
                            impl_->video_sample.bytes(), hipMemcpyDeviceToHost,
                            "read H3 preview sample", error) ||
          !impl_->CopyAsync(velocity.data(), impl_->video_velocity_f32.data(),
                            impl_->video_velocity_f32.bytes(),
                            hipMemcpyDeviceToHost, "read H3 preview velocity",
                            error)) {
        return false;
      }
      const hipError_t read = hipStreamSynchronize(impl_->stream);
      if (read != hipSuccess) {
        SetError(error, HipError("synchronize H3 preview read", read));
        return false;
      }
      for (std::size_t i = 0; i < count; ++i)
        sample[i] += plan.video_sigma_from_timestep * velocity[i];
      const auto& g = impl_->geometry;
      if (UnpatchifyVideo(sample, kH3VideoLatentChannels,
                          g.temporal.video_latent_frames, g.latent_height,
                          g.latent_width, latent, nullptr))
        impl_->preview.publish(
            {.step = step + 1,
             .steps = impl_->schedule.evaluations(),
             .frames = g.temporal.video_latent_frames,
             .height = g.latent_height,
             .width = g.latent_width,
             .channels = static_cast<int>(kH3VideoLatentChannels),
             .channel_major = true,
             .data = latent});
      preview_ms += Milliseconds(preview_begin, Clock::now());
      ++previews;
    }
    const auto sampler_begin = Clock::now();
    if (!HipEulerUpdate(impl_->video_sample.data(),
                        impl_->video_sample.bytes() / sizeof(float), 0,
                        impl_->video_velocity_f32.data(), previous_video,
                        impl_->video_velocity_f32.bytes() / sizeof(float),
                        plan.video_sigma_from_timestep, plan.video_ratio,
                        plan.video_extrapolation, impl_->stream, error) ||
        (impl_->audio_sample.bytes() != 0 &&
         !HipEulerUpdate(impl_->audio_sample.data(),
                         impl_->audio_sample.bytes() / sizeof(float), 0,
                         impl_->audio_velocity_f32.data(), previous_audio,
                         impl_->audio_velocity_f32.bytes() / sizeof(float),
                         plan.audio_sigma_from_timestep, plan.audio_ratio,
                         plan.audio_extrapolation, impl_->stream, error)) ||
        !impl_->RestoreKeptAudio(error)) {
      return false;
    }
    const hipError_t status = hipStreamSynchronize(impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError("synchronize H3 Euler step", status));
      return false;
    }
    sampler_ms += Milliseconds(sampler_begin, Clock::now());
    impl_->base_telemetry.dispatches += 2;
    if (progress != nullptr) {
      progress(step + 1, impl_->schedule.evaluations(), progress_opaque);
    }
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 denoiser cancelled after step " +
                          std::to_string(step + 1));
      return false;
    }
  }
  if (!impl_->CopyAsync(impl_->video_rows_host.data(),
                        impl_->video_sample.data(), impl_->video_sample.bytes(),
                        hipMemcpyDeviceToHost, "read H3 final video latent",
                        error) ||
      (impl_->audio_sample.bytes() != 0 &&
       !impl_->CopyAsync(impl_->audio_rows_host.data(),
                         impl_->audio_sample.data(),
                         impl_->audio_sample.bytes(), hipMemcpyDeviceToHost,
                         "read H3 final audio latent", error))) {
    return false;
  }
  const hipError_t status = hipStreamSynchronize(impl_->stream);
  if (status != hipSuccess) {
    SetError(error, HipError("synchronize H3 final latent read", status));
    return false;
  }
  if (!UnpatchifyVideo(impl_->video_rows_host, kH3VideoLatentChannels,
                       impl_->geometry.temporal.video_latent_frames,
                       impl_->geometry.latent_height,
                       impl_->geometry.latent_width, video_latent, error) ||
      (!impl_->audio_rows_host.empty() &&
       !UnpackAudio(impl_->audio_rows_host, kH3AudioLatentChannels,
                    impl_->geometry.temporal.audio_latent_frames, audio_latent,
                    error))) {
    return false;
  }
  if (!IsFinite(video_latent, "video_latent",
                &impl_->base_telemetry.first_non_finite) ||
      !IsFinite(audio_latent, "audio_latent",
                &impl_->base_telemetry.first_non_finite)) {
    SetError(error, "MiniMax H3 denoiser produced non-finite latent");
    return false;
  }
  impl_->base_telemetry.sampler_ms = sampler_ms;
  impl_->base_telemetry.preview_ms = preview_ms;
  impl_->base_telemetry.previews = previews;
  const Faults faults_after = ReadFaults();
  impl_->base_telemetry.minor_page_faults +=
      faults_after.minor - faults_before.minor;
  impl_->base_telemetry.major_page_faults +=
      faults_after.major - faults_before.major;
  impl_->base_telemetry.swap_bytes =
      std::max(impl_->base_telemetry.swap_bytes, ReadSwapBytes());
  impl_->PublishTelemetry(telemetry);
  return true;
}

void DenoiserSession::SetPreview(models::PreviewHook preview) {
  if (impl_ != nullptr)
    impl_->preview = std::move(preview);
}

const GenerationGeometry& DenoiserSession::geometry() const noexcept {
  static const GenerationGeometry empty;
  return impl_ == nullptr ? empty : impl_->geometry;
}

const PackedLayout& DenoiserSession::layout() const noexcept {
  static const PackedLayout empty;
  return impl_ == nullptr ? empty : impl_->layout;
}

const SigmaSchedule& DenoiserSession::schedule() const noexcept {
  static const SigmaSchedule empty;
  return impl_ == nullptr ? empty : impl_->schedule;
}

std::span<const std::uint16_t> DenoiserSession::block0_modulation()
    const noexcept {
  return impl_ == nullptr
             ? std::span<const std::uint16_t>{}
             : std::span<const std::uint16_t>(impl_->block0_modulation_host);
}

std::span<const std::uint16_t> DenoiserSession::refined_text() const noexcept {
  return impl_ == nullptr
             ? std::span<const std::uint16_t>{}
             : std::span<const std::uint16_t>(impl_->refined_text_host);
}

}  // namespace gufo::minimax_h3

#endif  // ENGINE_ENABLE_HIP
