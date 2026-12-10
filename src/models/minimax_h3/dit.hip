#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include <gufo/ext/platform/mapped_file.hpp>
#include "src/models/minimax_h3/attention.hip.hpp"
#include "src/models/minimax_h3/dense.hip.hpp"
#include "src/models/minimax_h3/dit.hpp"
#include "src/models/minimax_h3/dit_ops.hip.hpp"
#include "src/models/minimax_h3/lora.hpp"
#include "src/models/minimax_h3/sparse_attention.hip.hpp"
#include "src/models/minimax_h3/sparse_plan.hpp"
#include "src/models/minimax_h3/stage_profile.hip.hpp"

namespace gufo::minimax_h3 {
namespace {

using Clock = std::chrono::steady_clock;

// Pinned staging per block loader: 32 MiB keep four 8 MiB unbuffered reads
// in flight. Tuning hooks: GUFO_H3_LOAD_STAGING_MB, GUFO_H3_LOAD_READERS
// (parallel readers per chunk, default 4).
constexpr std::size_t kWeightStagingBytes = 32ULL << 20U;

std::size_t EnvSize(const char* name, std::size_t fallback) {
  const char* value = std::getenv(name);
  const long long parsed = value == nullptr ? 0 : std::atoll(value);
  return parsed > 0 ? static_cast<std::size_t>(parsed) : fallback;
}
std::size_t WeightStagingBytes() {
  static const std::size_t bytes =
      EnvSize("GUFO_H3_LOAD_STAGING_MB", kWeightStagingBytes >> 20U) << 20U;
  return bytes;
}
unsigned WeightReaders() {
  static const auto readers =
      static_cast<unsigned>(EnvSize("GUFO_H3_LOAD_READERS", 4));
  return readers;
}
constexpr std::size_t kSector = 4096;
// Sector slack before and after a staged chunk (see LoadWeight).
constexpr std::size_t kWeightStagingSlack = 2U * kSector;
constexpr std::size_t kMaximumAttentionRows = 131'072;
constexpr std::size_t kMaximumScalarAttentionRows = 16'384;
constexpr std::size_t kShortAttentionRows = 4'096;
// Pinned by byte-repeat validation on gfx1151 with ROCm 7.2.3. If a newer
// rocBLAS database removes an index, validate its default before using it.
constexpr rocblas_int kGfx1151RocblasBf16Solution = -1162085109;

// Tuning hook: GUFO_H3_ROCBLAS_SOLUTIONS="ROWSxCOLUMNS=INDEX/..." pins
// rocBLAS solutions per projection shape (validated like the defaults).
std::optional<rocblas_int> SolutionOverride(std::size_t rows,
                                            std::size_t columns) {
  const char* value = std::getenv("GUFO_H3_ROCBLAS_SOLUTIONS");
  if (value == nullptr) {
    return std::nullopt;
  }
  const std::string key =
      std::to_string(rows) + "x" + std::to_string(columns) + "=";
  const std::string text = value;
  for (std::size_t begin = 0; begin < text.size();) {
    std::size_t end = text.find_first_of(",/", begin);
    if (end == std::string::npos) {
      end = text.size();
    }
    const std::string item = text.substr(begin, end - begin);
    if (item.starts_with(key)) {
      return static_cast<rocblas_int>(std::stol(item.substr(key.size())));
    }
    begin = end + 1;
  }
  return std::nullopt;
}

// hipBLASLt solutions (TheRock 10.0 library indices) for the DiT shapes
// where rocBLAS BF16 is slow on gfx1151: the attention output projection
// and fc2 (rocBLAS 17.7 TFLOPS at K = 14336). The index must support the
// problem (matmulIsAlgoSupported); otherwise rocBLAS runs the shape.
// GUFO_H3_DIT_HIPBLASLT="ROWSxCOLUMNS=INDEX/..." overrides; -1 disables.
std::optional<int> HipblasltSolution(std::size_t rows, std::size_t columns) {
  if (const char* value = std::getenv("GUFO_H3_DIT_HIPBLASLT")) {
    const std::string key =
        std::to_string(rows) + "x" + std::to_string(columns) + "=";
    const std::string text = value;
    for (std::size_t begin = 0; begin < text.size();) {
      std::size_t end = text.find_first_of(",/", begin);
      if (end == std::string::npos) {
        end = text.size();
      }
      const std::string item = text.substr(begin, end - begin);
      if (item.starts_with(key)) {
        const int index = std::stoi(item.substr(key.size()));
        return index < 0 ? std::nullopt : std::optional<int>(index);
      }
      begin = end + 1;
    }
  }
  if (rows == kDitHiddenSize && columns == kDitAttentionWidth) {
    return 870;
  }
  if (rows == kDitHiddenSize && columns == kDitFeedForwardSize) {
    return 858;
  }
  return std::nullopt;
}

rocblas_int PinnedBf16Solution(std::size_t batch, std::size_t rows,
                               std::size_t columns) {
  if (const auto solution = SolutionOverride(rows, columns)) {
    return *solution;
  }
  // TheRock 10.0 Tensile solution, ~5% faster than its default for fc1 at
  // ~6k rows (validated like any pin).
  if (rows == kDitFeedForwardSize * 2U && columns == kDitHiddenSize) {
    return -1162086096;
  }
  if (batch == 1872) {
    if (rows == 21504 && columns == 5376) {
      return -1162085131;
    }
    if (rows == 5376 && columns == 7168) {
      return -1162085139;
    }
    if (rows == 28672 && columns == 5376) {
      return -1162085137;
    }
    if (rows == 5376 && columns == 14336) {
      return -1162085127;
    }
  }
  return kGfx1151RocblasBf16Solution;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsCancelled(const CancellationToken* cancellation) {
  return cancellation != nullptr && cancellation->IsCancelled();
}

std::string HipError(std::string_view operation, hipError_t status) {
  return std::string(operation) + ": " + hipGetErrorString(status);
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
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
             "MiniMax H3 DiT supports only integrated gfx1151 Strix Halo; "
             "detected " +
                 std::string(properties.gcnArchName));
    return false;
  }
  if (properties.sharedMemPerBlock <
      kMaximumScalarAttentionRows * sizeof(float)) {
    SetError(error, "gfx1151 reports insufficient shared memory for H3 SDPA");
    return false;
  }
  return true;
}

class DeviceBuffer {
public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { Reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)),
        owned_(std::exchange(other.owned_, false)) {}
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      Reset();
      data_ = std::exchange(other.data_, nullptr);
      bytes_ = std::exchange(other.bytes_, 0);
      owned_ = std::exchange(other.owned_, false);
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
      // Clear the thread's sticky error: a later hipPeekAtLastError (in
      // this job or the next one on this thread) must not report it again.
      (void)hipGetLastError();
      data_ = nullptr;
      SetError(error, HipError("hipMalloc", status));
      return false;
    }
    bytes_ = bytes;
    owned_ = true;
    return true;
  }

  void Alias(void* data, std::size_t bytes) noexcept {
    Reset();
    data_ = data;
    bytes_ = bytes;
    owned_ = false;
  }

  void Reset() noexcept {
    if (data_ != nullptr && owned_) {
      (void)hipFree(data_);
    }
    data_ = nullptr;
    bytes_ = 0;
    owned_ = false;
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
  bool owned_{false};
};

struct WorkspaceRegion {
  std::size_t offset{0};
  std::size_t bytes{0};
};

struct SharedWorkspaceLayout {
  WorkspaceRegion row_map;
  WorkspaceRegion qkv_fc1;
  WorkspaceRegion activated;
  WorkspaceRegion query_modulation_mlp;
  WorkspaceRegion key_modulation_attention;
  WorkspaceRegion normalization;
  std::size_t bytes{0};
};

SharedWorkspaceLayout MakeSharedWorkspaceLayout(std::size_t rows,
                                                std::string* error) {
  constexpr unsigned __int128 kAlignment = 256;
  unsigned __int128 total = 0;
  bool overflow = false;
  const auto add = [&](unsigned __int128 bytes) {
    total = (total + kAlignment - 1U) & ~(kAlignment - 1U);
    const unsigned __int128 offset = total;
    total += bytes;
    if (offset > std::numeric_limits<std::size_t>::max() ||
        bytes > std::numeric_limits<std::size_t>::max() ||
        total > std::numeric_limits<std::size_t>::max()) {
      overflow = true;
      return WorkspaceRegion{};
    }
    return WorkspaceRegion{.offset = static_cast<std::size_t>(offset),
                           .bytes = static_cast<std::size_t>(bytes)};
  };
  const unsigned __int128 row_count = rows;
  const unsigned __int128 bf16 = sizeof(std::uint16_t);
  const unsigned __int128 f32 = sizeof(float);
  const unsigned __int128 attention = row_count * kDitAttentionWidth;
  const unsigned __int128 activated = row_count * kDitFeedForwardSize;

  SharedWorkspaceLayout layout;
  layout.row_map = add(row_count * sizeof(std::uint32_t));
  layout.qkv_fc1 =
      add((rows >= 32'768 ? attention + row_count * kDitHiddenSize
                          : std::max(attention * 3U, activated * 2U)) *
          bf16);
  layout.activated = add(activated * bf16);
  layout.query_modulation_mlp = add(attention * bf16);
  layout.key_modulation_attention = add(attention * bf16);
  layout.normalization = add(row_count * f32);
  if (overflow) {
    SetError(error, "MiniMax H3 shared DiT workspace size overflows");
    return {};
  }
  layout.bytes = static_cast<std::size_t>(total);
  return layout;
}

bool HasShape(const TensorDescriptor& descriptor,
              std::initializer_list<std::uint64_t> shape) {
  return descriptor.dtype == DType::kBFloat16 &&
         descriptor.shape ==
             std::vector<std::uint64_t>(shape.begin(), shape.end());
}

const TensorDescriptor* RequireTensor(
    const ModelInventory& inventory, std::string_view name,
    std::initializer_list<std::uint64_t> shape, std::string* error) {
  const TensorDescriptor* descriptor = inventory.FindTensor(name);
  if (descriptor == nullptr) {
    SetError(error, "MiniMax H3 DiT tensor is missing: " + std::string(name));
    return nullptr;
  }
  if (descriptor->phase != Phase::kDitCore || !HasShape(*descriptor, shape)) {
    SetError(error,
             "MiniMax H3 DiT tensor contract differs: " + std::string(name));
    return nullptr;
  }
  return descriptor;
}

struct LoadedWeight {
  const TensorDescriptor* descriptor{nullptr};
  DeviceBuffer storage;
};

bool LoadWeight(const ModelInventory& inventory,
                const TensorDescriptor& descriptor, int device,
                hipStream_t stream, void* staging, std::size_t staging_bytes,
                const CancellationToken* cancellation, LoadedWeight* output,
                std::string* error) {
  if (descriptor.payload_bytes > std::numeric_limits<std::size_t>::max()) {
    SetError(error, "MiniMax H3 DiT weight exceeds addressable memory");
    return false;
  }
  const auto bytes = static_cast<std::size_t>(descriptor.payload_bytes);
  if (!output->storage.Allocate(bytes, error)) {
    return false;
  }
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 DiT shard " + path.string() + ": " +
                        open_error);
    return false;
  }
  std::size_t copied = 0;
  bool success = true;
  while (copied < bytes) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 DiT weight load cancelled");
      success = false;
      break;
    }
    // The staging buffer has kWeightStagingSlack spare bytes: each chunk is
    // read as its sector-aligned superset so ReadFileParallel can use
    // unbuffered handles; the copy starts at the chunk's first byte.
    const std::size_t chunk = std::min(staging_bytes, bytes - copied);
    const std::uint64_t position = descriptor.file_offset + copied;
    const std::uint64_t aligned = position / kSector * kSector;
    const auto lead = static_cast<std::size_t>(position - aligned);
    const std::size_t span = (lead + chunk + kSector - 1U) / kSector * kSector;
    const std::size_t read_bytes = platform::ReadFileParallel(
        file, staging, span, aligned, WeightReaders());
    if (read_bytes < lead + chunk) {
      SetError(error,
               "short read loading MiniMax H3 DiT tensor " + descriptor.name);
      success = false;
      break;
    }
    hipError_t status = hipSetDevice(device);
    if (status == hipSuccess) {
      status = hipMemcpyAsync(
          static_cast<std::byte*>(output->storage.data()) + copied,
          static_cast<const std::byte*>(staging) + lead, chunk,
          hipMemcpyHostToDevice, stream);
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("copy MiniMax H3 DiT weight", status));
      success = false;
      break;
    }
    copied += chunk;
  }
  platform::CloseFile(file);
  if (!success) {
    output->storage.Reset();
    return false;
  }
  output->descriptor = &descriptor;
  return true;
}

// Reads `descriptor` into device memory that already exists: byte b of the
// tensor lands at target(b / segment_bytes) + b % segment_bytes. Lets a
// tensor be rearranged (per-head QKV fusion, fc1 half swap) while it loads,
// without a second full-size device copy.
bool LoadWeightSegments(const ModelInventory& inventory,
                        const TensorDescriptor& descriptor, int device,
                        hipStream_t stream, void* staging,
                        std::size_t staging_bytes,
                        const CancellationToken* cancellation,
                        std::size_t segment_bytes,
                        const std::function<std::byte*(std::size_t)>& target,
                        std::string* error) {
  if (descriptor.payload_bytes > std::numeric_limits<std::size_t>::max() ||
      segment_bytes == 0 || descriptor.payload_bytes % segment_bytes != 0 ||
      staging == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT segmented load of " +
                        descriptor.name);
    return false;
  }
  const auto bytes = static_cast<std::size_t>(descriptor.payload_bytes);
  const std::filesystem::path path = inventory.model_root() / descriptor.shard;
  std::string open_error;
  const platform::PlatformFile file = platform::OpenReadFile(path, &open_error);
  if (!platform::FileValid(file)) {
    SetError(error, "cannot open MiniMax H3 DiT shard " + path.string() + ": " +
                        open_error);
    return false;
  }
  std::size_t copied = 0;
  bool success = true;
  while (copied < bytes) {
    if (IsCancelled(cancellation)) {
      SetError(error, "MiniMax H3 DiT weight load cancelled");
      success = false;
      break;
    }
    const std::size_t chunk = std::min(staging_bytes, bytes - copied);
    const std::uint64_t position = descriptor.file_offset + copied;
    const std::uint64_t aligned = position / kSector * kSector;
    const auto lead = static_cast<std::size_t>(position - aligned);
    const std::size_t span = (lead + chunk + kSector - 1U) / kSector * kSector;
    const std::size_t read_bytes = platform::ReadFileParallel(
        file, staging, span, aligned, WeightReaders());
    if (read_bytes < lead + chunk) {
      SetError(error,
               "short read loading MiniMax H3 DiT tensor " + descriptor.name);
      success = false;
      break;
    }
    hipError_t status = hipSetDevice(device);
    std::size_t offset = 0;
    while (status == hipSuccess && offset < chunk) {
      const std::size_t absolute = copied + offset;
      const std::size_t segment = absolute / segment_bytes;
      const std::size_t within = absolute % segment_bytes;
      const std::size_t piece = std::min(chunk - offset, segment_bytes - within);
      status = hipMemcpyAsync(
          target(segment) + within,
          static_cast<const std::byte*>(staging) + lead + offset, piece,
          hipMemcpyHostToDevice, stream);
      offset += piece;
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(stream);
    }
    if (status != hipSuccess) {
      SetError(error, HipError("copy MiniMax H3 DiT weight", status));
      success = false;
      break;
    }
    copied += chunk;
  }
  platform::CloseFile(file);
  return success;
}

class Bf16Gemm {
private:
  // hipBLASLt alternative for one projection shape.
  struct LtPlan {
    hipblasLtMatmulDesc_t operation{nullptr};
    hipblasLtMatrixLayout_t weight_layout{nullptr};
    hipblasLtMatrixLayout_t input_layout{nullptr};
    hipblasLtMatrixLayout_t output_layout{nullptr};
    hipblasLtMatmulAlgo_t algorithm{};
    std::size_t workspace_bytes{0};
    ~LtPlan() {
      if (output_layout != nullptr)
        (void)hipblasLtMatrixLayoutDestroy(output_layout);
      if (input_layout != nullptr)
        (void)hipblasLtMatrixLayoutDestroy(input_layout);
      if (weight_layout != nullptr)
        (void)hipblasLtMatrixLayoutDestroy(weight_layout);
      if (operation != nullptr)
        (void)hipblasLtMatmulDescDestroy(operation);
    }
  };
  struct Plan {
    std::size_t batch;
    std::size_t rows;
    std::size_t columns;
    rocblas_int solution_index;
    bool selected;
    std::shared_ptr<LtPlan> lt;
  };
  static constexpr std::size_t kLtWorkspaceBytes = 64ULL << 20U;

public:
  Bf16Gemm() {
    if (rocblas_create_handle(&handle_) != rocblas_status_success) {
      handle_ = nullptr;
      return;
    }
    (void)rocblas_set_atomics_mode(handle_, rocblas_atomics_not_allowed);
    plans_.reserve(4);
  }
  ~Bf16Gemm() {
    plans_.clear();
    if (lt_workspace_ != nullptr) {
      (void)hipFree(lt_workspace_);
    }
    if (lt_handle_ != nullptr) {
      (void)hipblasLtDestroy(lt_handle_);
    }
    if (handle_ != nullptr) {
      (void)rocblas_destroy_handle(handle_);
    }
  }
  Bf16Gemm(const Bf16Gemm&) = delete;
  Bf16Gemm& operator=(const Bf16Gemm&) = delete;

  [[nodiscard]] std::size_t workspace_bytes() const noexcept {
    std::size_t bytes = 0;
    if (handle_ != nullptr)
      (void)rocblas_get_device_memory_size(handle_, &bytes);
    return bytes;
  }

  bool Prepare(std::size_t batch, std::size_t rows, std::size_t columns,
               std::string* error) {
    if (handle_ == nullptr || batch == 0 || rows == 0 || columns == 0 ||
        batch >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        rows >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max()) ||
        columns >
            static_cast<std::size_t>(std::numeric_limits<rocblas_int>::max())) {
      SetError(error, "invalid rocBLAS BF16 DiT matmul dimensions");
      return false;
    }
    if (FindPlan(batch, rows, columns) == nullptr) {
      plans_.push_back({batch, rows, columns,
                        PinnedBf16Solution(batch, rows, columns), false,
                        nullptr});
      if (const auto index = HipblasltSolution(rows, columns)) {
        plans_.back().lt = CreateLtPlan(batch, rows, columns, *index);
      }
    }
    return true;
  }

  bool TrustPinnedSolution(std::size_t batch, std::size_t rows,
                           std::size_t columns, std::string* error) {
    if (!Prepare(batch, rows, columns, error)) {
      return false;
    }
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr) {
      SetError(error, "rocBLAS BF16 DiT plan lookup failed");
      return false;
    }
    plan->selected = true;
    return true;
  }

  bool SelectDeterministic(const std::uint16_t* weight,
                           const std::uint16_t* input, std::uint16_t* output,
                           std::uint16_t* reference,
                           unsigned long long* first_mismatch,
                           std::size_t batch, std::size_t rows,
                           std::size_t columns, hipStream_t stream,
                           std::string* error) {
    if (!Prepare(batch, rows, columns, error) ||
        rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot prepare deterministic rocBLAS DiT solution");
      return false;
    }
    stream_ = stream;
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr) {
      SetError(error, "rocBLAS BF16 DiT plan lookup failed");
      return false;
    }
    const std::size_t output_elements = batch * rows;
    auto status = Execute(weight, input, output, batch, rows, columns,
                          plan->solution_index);
    if (status != rocblas_status_success) {
      // Solution indices belong to a rocBLAS database, not to a matrix
      // shape. Validate the current library's default when that database
      // no longer contains the previously qualified index.
      plan->solution_index = 0;
      status = Execute(weight, input, output, batch, rows, columns,
                       plan->solution_index);
      if (status != rocblas_status_success) {
        SetError(error, "rocBLAS BF16 DiT solution is unavailable: " +
                            std::to_string(static_cast<int>(status)));
        return false;
      }
    }
    hipError_t hip_status = hipMemcpyAsync(
        reference, output, output_elements * sizeof(std::uint16_t),
        hipMemcpyDeviceToDevice, stream);
    if (hip_status == hipSuccess &&
        Execute(weight, input, output, batch, rows, columns,
                plan->solution_index) != rocblas_status_success) {
      hip_status = hipErrorUnknown;
    }
    if (hip_status == hipSuccess) {
      hip_status = hipMemsetAsync(first_mismatch, 0xFF,
                                  sizeof(unsigned long long), stream);
    }
    if (hip_status == hipSuccess) {
      dit_ops::LaunchFirstMismatch(reference, output, output_elements,
                                   first_mismatch, stream);
      hip_status = hipPeekAtLastError();
    }
    unsigned long long host_mismatch = 0;
    if (hip_status == hipSuccess) {
      hip_status =
          hipMemcpyAsync(&host_mismatch, first_mismatch, sizeof(host_mismatch),
                         hipMemcpyDeviceToHost, stream);
    }
    if (hip_status == hipSuccess) {
      hip_status = hipStreamSynchronize(stream);
    }
    if (hip_status != hipSuccess) {
      SetError(error,
               HipError("validate pinned rocBLAS DiT solution", hip_status));
      return false;
    }
    if (host_mismatch != std::numeric_limits<unsigned long long>::max()) {
      SetError(error,
               "pinned gfx1151 rocBLAS BF16 DiT solution is not deterministic");
      return false;
    }
    plan->selected = true;
    return true;
  }

  bool Run(const std::uint16_t* weight, const std::uint16_t* input,
           std::uint16_t* output, std::size_t batch, std::size_t rows,
           std::size_t columns, hipStream_t stream, std::string* error) {
    Plan* plan = FindPlan(batch, rows, columns);
    if (plan == nullptr || !plan->selected) {
      SetError(error, "rocBLAS BF16 DiT solution was not pinned");
      return false;
    }
    if (rocblas_set_stream(handle_, stream) != rocblas_status_success) {
      SetError(error, "cannot set rocBLAS DiT stream");
      return false;
    }
    stream_ = stream;
    const rocblas_status status = Execute(weight, input, output, batch, rows,
                                          columns, plan->solution_index);
    if (status != rocblas_status_success) {
      SetError(error, "rocBLAS BF16 DiT matmul dispatch failed: " +
                          std::to_string(static_cast<int>(status)));
      return false;
    }
    return true;
  }

private:
  Plan* FindPlan(std::size_t batch, std::size_t rows, std::size_t columns) {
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
                         std::size_t columns,
                         rocblas_int solution_index) const {
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    for (const Plan& plan : plans_) {
      if (plan.lt != nullptr && plan.batch == batch && plan.rows == rows &&
          plan.columns == columns) {
        const LtPlan& lt = *plan.lt;
        return hipblasLtMatmul(
                   lt_handle_, lt.operation, &alpha, weight, lt.weight_layout,
                   input, lt.input_layout, &beta, output, lt.output_layout,
                   output, lt.output_layout, &lt.algorithm, lt_workspace_,
                   lt.workspace_bytes, stream_) == HIPBLAS_STATUS_SUCCESS
                   ? rocblas_status_success
                   : rocblas_status_internal_error;
      }
    }
    return rocblas_gemm_ex(
        handle_, rocblas_operation_transpose, rocblas_operation_none,
        static_cast<rocblas_int>(rows), static_cast<rocblas_int>(batch),
        static_cast<rocblas_int>(columns), &alpha, weight,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), input,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(columns), &beta,
        output, rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows), output,
        rocblas_datatype_bf16_r, static_cast<rocblas_int>(rows),
        rocblas_datatype_f32_r, rocblas_gemm_algo_solution_index,
        solution_index, 0);
  }

  // nullptr (rocBLAS runs the shape) when hipBLASLt or the index is
  // unavailable for this problem.
  std::shared_ptr<LtPlan> CreateLtPlan(std::size_t batch, std::size_t rows,
                                       std::size_t columns, int index) {
    if (lt_handle_ == nullptr) {
      if (hipblasLtCreate(&lt_handle_) != HIPBLAS_STATUS_SUCCESS) {
        lt_handle_ = nullptr;
        return nullptr;
      }
      if (hipMalloc(&lt_workspace_, kLtWorkspaceBytes) != hipSuccess) {
        lt_workspace_ = nullptr;
        return nullptr;
      }
    }
    if (lt_workspace_ == nullptr) {
      return nullptr;
    }
    auto plan = std::make_shared<LtPlan>();
    const hipblasOperation_t transpose = HIPBLAS_OP_T;
    if (hipblasLtMatmulDescCreate(&plan->operation, HIPBLAS_COMPUTE_32F,
                                  HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatmulDescSetAttribute(
            plan->operation, HIPBLASLT_MATMUL_DESC_TRANSA, &transpose,
            sizeof(transpose)) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&plan->weight_layout, HIP_R_16BF, columns,
                                    rows, columns) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&plan->input_layout, HIP_R_16BF, columns,
                                    batch, columns) != HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&plan->output_layout, HIP_R_16BF, rows,
                                    batch, rows) != HIPBLAS_STATUS_SUCCESS) {
      return nullptr;
    }
    std::vector<int> indices{index};
    std::vector<hipblasLtMatmulHeuristicResult_t> results;
    if (hipblaslt_ext::getAlgosFromIndex(lt_handle_, indices, results) !=
            HIPBLAS_STATUS_SUCCESS ||
        results.empty()) {
      return nullptr;
    }
    constexpr float alpha = 1.0F;
    constexpr float beta = 0.0F;
    std::size_t workspace = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(
            lt_handle_, plan->operation, &alpha, plan->weight_layout,
            plan->input_layout, &beta, plan->output_layout, plan->output_layout,
            results.front().algo, workspace) != HIPBLAS_STATUS_SUCCESS ||
        workspace > kLtWorkspaceBytes) {
      return nullptr;
    }
    plan->algorithm = results.front().algo;
    plan->workspace_bytes = workspace;
    if (std::getenv("GUFO_H3_TRACE") != nullptr) {
      std::fprintf(stderr, "h3 dit gemm: %zux%zu batch %zu hipBLASLt %d\n",
                   rows, columns, batch, index);
    }
    return plan;
  }

  rocblas_handle handle_{nullptr};
  hipblasLtHandle_t lt_handle_{nullptr};
  void* lt_workspace_{nullptr};
  hipStream_t stream_{nullptr};
  std::vector<Plan> plans_;
};

bool CheckLaunch(std::string_view label, std::string* error) {
  const hipError_t status = hipPeekAtLastError();
  if (status == hipSuccess) {
    return true;
  }
  SetError(error, HipError(label, status));
  return false;
}

std::string FindFirstNonFinite(std::string_view name,
                               std::span<const std::uint16_t> values) {
  for (std::size_t index = 0; index < values.size(); ++index) {
    const std::uint32_t bits = static_cast<std::uint32_t>(values[index]) << 16U;
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    if (!std::isfinite(value)) {
      return std::string(name) + "[" + std::to_string(index) +
             "]=" + std::to_string(value);
    }
  }
  return {};
}

}  // namespace

struct DitBlockWorkspace::Impl {
  std::size_t rows{0};
  bool row_parallel_attention{true};
  SharedWorkspaceLayout layout;
  DeviceBuffer storage;
  DeviceBuffer rope_cos;
  DeviceBuffer rope_sin;
  DeviceBuffer silu_lookup;
  std::unique_ptr<Bf16Gemm> gemm;
  std::mutex gemm_setup_mutex;
  std::mutex rope_mutex;
  std::vector<std::uint16_t> rope_cos_host;
  std::vector<std::uint16_t> rope_sin_host;
  bool rope_prepared{false};
  std::atomic_bool accounting_claimed{false};
};

DitBlockWorkspace::DitBlockWorkspace(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DitBlockWorkspace::~DitBlockWorkspace() = default;

std::shared_ptr<DitBlockWorkspace> DitBlockWorkspace::Create(
    const DitBlockWorkspaceOptions& options, std::string* error) {
  if (options.rows == 0 || options.rows > kMaximumAttentionRows ||
      options.rows > std::numeric_limits<std::uint32_t>::max()) {
    SetError(error, "invalid MiniMax H3 shared DiT workspace options");
    return nullptr;
  }
  auto impl = std::make_unique<Impl>();
  impl->rows = options.rows;
  if (options.rows < 32'768)
    impl->gemm = std::make_unique<Bf16Gemm>();
  impl->row_parallel_attention = options.row_parallel_attention;
  int device = 0;
  if (!ValidateTarget(&device, error)) {
    return nullptr;
  }
  if (!options.row_parallel_attention &&
      options.rows > kMaximumScalarAttentionRows) {
    SetError(error, "MiniMax H3 scalar attention row limit exceeded");
    return nullptr;
  }
  impl->layout = MakeSharedWorkspaceLayout(options.rows, error);
  const std::size_t rope_bytes =
      options.rows * kDitRopeHalf * sizeof(std::uint16_t);
  constexpr std::size_t kBf16SiluLookupBytes = (1ULL << 16U) * sizeof(float);
  if (impl->layout.bytes == 0 ||
      !impl->storage.Allocate(impl->layout.bytes, error) ||
      !impl->rope_cos.Allocate(rope_bytes, error) ||
      !impl->rope_sin.Allocate(rope_bytes, error) ||
      (options.rows >= 32'768 &&
       !impl->silu_lookup.Allocate(kBf16SiluLookupBytes, error))) {
    return nullptr;
  }
  if (impl->silu_lookup.data() != nullptr) {
    hipStream_t lookup_stream = nullptr;
    hipError_t status =
        hipStreamCreateWithFlags(&lookup_stream, hipStreamNonBlocking);
    if (status == hipSuccess) {
      dit_ops::LaunchBf16SiluLookup(impl->silu_lookup.As<float>(),
                                    lookup_stream);
      status = hipPeekAtLastError();
    }
    if (status == hipSuccess) {
      status = hipStreamSynchronize(lookup_stream);
    }
    if (lookup_stream != nullptr) {
      const hipError_t destroy_status = hipStreamDestroy(lookup_stream);
      if (status == hipSuccess) {
        status = destroy_status;
      }
    }
    if (status != hipSuccess) {
      SetError(error, HipError("initialize H3 BF16 SiLU lookup", status));
      return nullptr;
    }
  }
  return std::shared_ptr<DitBlockWorkspace>(
      new DitBlockWorkspace(std::move(impl)));
}

std::size_t DitBlockWorkspace::rows() const noexcept {
  return impl_ == nullptr ? 0 : impl_->rows;
}

std::uint64_t DitBlockWorkspace::bytes() const noexcept {
  return impl_ == nullptr
             ? 0
             : impl_->storage.bytes() + impl_->rope_cos.bytes() +
                   impl_->rope_sin.bytes() + impl_->silu_lookup.bytes() +
                   (impl_->gemm ? impl_->gemm->workspace_bytes() : 0);
}

struct DitBlockSession::Impl {
  std::size_t block_index{0};
  std::size_t rows{0};
  std::size_t modulation_rows{0};
  bool row_parallel_attention{true};
  bool native_projections{false};
  int device{0};
  hipStream_t stream{nullptr};
  hipEvent_t start_event{nullptr};
  hipEvent_t stop_event{nullptr};
  void* staging{nullptr};
  Bf16Gemm* gemm{nullptr};
  std::shared_ptr<DitBlockWorkspace> workspace;

  LoadedWeight norm1;
  LoadedWeight norm2;
  LoadedWeight qkv_weight;
  LoadedWeight query_norm;
  LoadedWeight key_norm;
  LoadedWeight output_weight;
  LoadedWeight fc1_weight;
  LoadedWeight fc2_weight;

  DeviceBuffer hidden;
  DeviceBuffer modulation;
  DeviceBuffer row_map;
  DeviceBuffer rope_cos;
  DeviceBuffer rope_sin;
  DeviceBuffer modulation_attention;
  DeviceBuffer qkv;
  DeviceBuffer query;
  DeviceBuffer key;
  DeviceBuffer value;
  DeviceBuffer normalization_factors;
  DeviceBuffer attention_heads;
  DeviceBuffer attention_output;
  DeviceBuffer gated_attention;
  DeviceBuffer modulation_mlp;
  DeviceBuffer fc1;
  DeviceBuffer activated;
  DeviceBuffer mlp_output;
  DeviceBuffer block_output;
  DeviceBuffer gemm_reference;
  DeviceBuffer gemm_first_mismatch;
  const float* silu_lookup{nullptr};

  std::uint64_t weight_bytes{0};
  std::uint64_t activation_bytes{0};
  std::uint64_t gemm_plan_validations{0};
  double load_ms{0.0};
  bool constants_prepared{false};
  // >= 0: the control block whose weights the buffers hold.
  int control_index{-1};

  ~Impl() {
    if (staging != nullptr) {
      (void)hipHostFree(staging);
    }
    if (start_event != nullptr) {
      (void)hipEventDestroy(start_event);
    }
    if (stop_event != nullptr) {
      (void)hipEventDestroy(stop_event);
    }
    if (stream != nullptr) {
      (void)hipStreamDestroy(stream);
    }
  }
};

DitBlockSession::DitBlockSession(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
DitBlockSession::~DitBlockSession() = default;
DitBlockSession::DitBlockSession(DitBlockSession&&) noexcept = default;
DitBlockSession& DitBlockSession::operator=(DitBlockSession&&) noexcept =
    default;

std::unique_ptr<DitBlockSession> DitBlockSession::Create(
    const ModelInventory& inventory, const DitBlockOptions& options,
    const CancellationToken* cancellation, std::string* error) {
  return Create(inventory, options, nullptr, cancellation, error);
}

std::unique_ptr<DitBlockSession> DitBlockSession::Create(
    const ModelInventory& inventory, const DitBlockOptions& options,
    std::shared_ptr<DitBlockWorkspace> workspace,
    const CancellationToken* cancellation, std::string* error) {
  if (options.block_index >= kDitBlocks || options.rows == 0 ||
      options.rows > kMaximumAttentionRows ||
      options.rows > std::numeric_limits<std::uint32_t>::max() ||
      options.modulation_rows == 0 ||
      options.modulation_rows > std::numeric_limits<std::uint32_t>::max()) {
    SetError(error, "invalid MiniMax H3 DiT block options");
    return nullptr;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT session creation cancelled");
    return nullptr;
  }

  auto impl = std::make_unique<Impl>();
  impl->block_index = options.block_index;
  impl->rows = options.rows;
  impl->native_projections = options.rows >= 32768;
  impl->modulation_rows = options.modulation_rows;
  impl->row_parallel_attention = options.row_parallel_attention;
  if (!ValidateTarget(&impl->device, error)) {
    return nullptr;
  }
  if (!options.row_parallel_attention &&
      options.rows > kMaximumScalarAttentionRows) {
    SetError(error, "MiniMax H3 scalar attention row limit exceeded");
    return nullptr;
  }
  if (workspace != nullptr) {
    const DitBlockWorkspace::Impl* workspace_impl = workspace->impl_.get();
    if (workspace_impl == nullptr || workspace_impl->rows != options.rows ||
        workspace_impl->row_parallel_attention !=
            options.row_parallel_attention) {
      SetError(error, "MiniMax H3 shared DiT workspace contract differs");
      return nullptr;
    }
    impl->workspace = std::move(workspace);
  } else {
    impl->workspace = DitBlockWorkspace::Create(
        {.rows = options.rows,
         .row_parallel_attention = options.row_parallel_attention},
        error);
    if (impl->workspace == nullptr) {
      return nullptr;
    }
  }
  hipError_t status =
      hipStreamCreateWithFlags(&impl->stream, hipStreamNonBlocking);
  if (status == hipSuccess) {
    status = hipEventCreate(&impl->start_event);
  }
  if (status == hipSuccess) {
    status = hipEventCreate(&impl->stop_event);
  }
  if (status == hipSuccess) {
    status = hipHostMalloc(&impl->staging,
                           WeightStagingBytes() + kWeightStagingSlack,
                           hipHostMallocDefault);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("create MiniMax H3 DiT resources", status));
    return nullptr;
  }

  const bool control = options.control_index >= 0;
  if (control && options.lora != nullptr) {
    SetError(error, "a MiniMax H3 control block takes no LoRA");
    return nullptr;
  }
  const std::string prefix =
      control ? "control_blocks." + std::to_string(options.control_index) + "."
              : "blocks." + std::to_string(options.block_index) + ".";
  // The VideoX-Fun (diffusers) names of a control block.
  const char* query_norm_name =
      control ? "attn.norm_q.weight" : "attn.q_norm.weight";
  const char* key_norm_name =
      control ? "attn.norm_k.weight" : "attn.k_norm.weight";
  const char* output_name =
      control ? "attn.to_out.0.weight" : "attn.out_proj.weight";
  const char* fc1_name = control ? "ff.net.0.proj.weight" : "mlp.fc1.weight";
  const char* fc2_name = control ? "ff.net.2.weight" : "mlp.fc2.weight";
  const TensorDescriptor* norm1 = RequireTensor(
      inventory, prefix + "norm1.weight", {kDitHiddenSize}, error);
  const TensorDescriptor* norm2 = RequireTensor(
      inventory, prefix + "norm2.weight", {kDitHiddenSize}, error);
  std::array<const TensorDescriptor*, 3> qkv_parts{};
  const TensorDescriptor* qkv_weight = nullptr;
  if (control) {
    const char* names[3] = {"attn.to_q.weight", "attn.to_k.weight",
                            "attn.to_v.weight"};
    for (std::size_t part = 0; part < 3; ++part) {
      qkv_parts[part] = RequireTensor(inventory, prefix + names[part],
                                      {kDitAttentionWidth, kDitHiddenSize},
                                      error);
      if (qkv_parts[part] == nullptr) {
        return nullptr;
      }
    }
    qkv_weight = qkv_parts[0];
  } else {
    qkv_weight =
        RequireTensor(inventory, prefix + "attn.qkv_proj.weight",
                      {kDitAttentionWidth * 3U, kDitHiddenSize}, error);
  }
  const TensorDescriptor* query_norm = RequireTensor(
      inventory, prefix + query_norm_name, {kDitHeadDimension}, error);
  const TensorDescriptor* key_norm = RequireTensor(
      inventory, prefix + key_norm_name, {kDitHeadDimension}, error);
  const TensorDescriptor* output_weight =
      RequireTensor(inventory, prefix + output_name,
                    {kDitHiddenSize, kDitAttentionWidth}, error);
  const TensorDescriptor* fc1_weight =
      RequireTensor(inventory, prefix + fc1_name,
                    {kDitFeedForwardSize * 2U, kDitHiddenSize}, error);
  const TensorDescriptor* fc2_weight =
      RequireTensor(inventory, prefix + fc2_name,
                    {kDitHiddenSize, kDitFeedForwardSize}, error);
  if (norm1 == nullptr || norm2 == nullptr || qkv_weight == nullptr ||
      query_norm == nullptr || key_norm == nullptr ||
      output_weight == nullptr || fc1_weight == nullptr ||
      fc2_weight == nullptr) {
    return nullptr;
  }

  const auto load_begin = Clock::now();
  impl->control_index = options.control_index;
  if (control) {
    // Arranged into the native layout while loading (no second device copy).
    if (!LoadControlWeights(impl.get(), inventory, options.control_index,
                            true, cancellation, error)) {
      return nullptr;
    }
  } else {
    const std::array<std::pair<const TensorDescriptor*, LoadedWeight*>, 8>
        weights = {{
            {norm1, &impl->norm1},
            {norm2, &impl->norm2},
            {query_norm, &impl->query_norm},
            {key_norm, &impl->key_norm},
            {output_weight, &impl->output_weight},
            {fc1_weight, &impl->fc1_weight},
            {fc2_weight, &impl->fc2_weight},
            {qkv_weight, &impl->qkv_weight},
        }};
    for (const auto& [descriptor, weight] : weights) {
      if (!LoadWeight(inventory, *descriptor, impl->device, impl->stream,
                      impl->staging, WeightStagingBytes(), cancellation,
                      weight, error)) {
        return nullptr;
      }
      impl->weight_bytes += descriptor->payload_bytes;
    }
  }
  (void)hipHostFree(impl->staging);
  impl->staging = nullptr;
  if (options.lora != nullptr) {
    const std::array<
        std::tuple<const char*, LoadedWeight*, std::uint64_t, std::uint64_t>, 4>
        projections = {{
            {"attn.qkv_proj", &impl->qkv_weight, kDitAttentionWidth * 3U,
             kDitHiddenSize},
            {"attn.out_proj", &impl->output_weight, kDitHiddenSize,
             kDitAttentionWidth},
            {"mlp.fc1", &impl->fc1_weight, kDitFeedForwardSize * 2U,
             kDitHiddenSize},
            {"mlp.fc2", &impl->fc2_weight, kDitHiddenSize, kDitFeedForwardSize},
        }};
    for (const auto& [name, weight, rows, columns] : projections) {
      if (!MergeLoraModule(options.lora, prefix + name, weight->storage.data(),
                           rows, columns, impl->stream, error)) {
        return nullptr;
      }
    }
  }
  if (impl->native_projections && !PackNativeProjections(impl.get(), error)) {
    return nullptr;
  }
  impl->load_ms = Milliseconds(load_begin, Clock::now());

  const auto bf16_bytes = [](std::size_t elements) {
    return elements * sizeof(std::uint16_t);
  };
  const std::size_t hidden_elements = options.rows * kDitHiddenSize;
  const std::size_t attention_elements = options.rows * kDitAttentionWidth;
  const std::size_t qkv_elements = impl->native_projections
                                       ? attention_elements + hidden_elements
                                       : attention_elements * 3U;
  const std::size_t value_elements =
      impl->native_projections
          ? ((options.rows + 31U) & ~std::size_t(31U)) * kDitAttentionWidth
          : attention_elements;
  const std::size_t normalization_factor_elements = options.rows;
  const std::size_t fc1_elements =
      impl->native_projections ? hidden_elements
                               : options.rows * kDitFeedForwardSize * 2U;
  const std::size_t activated_elements = options.rows * kDitFeedForwardSize;
  const std::size_t modulation_elements =
      options.modulation_rows * kDitModulationSlots * kDitHiddenSize;
  const std::size_t rope_elements = options.rows * kDitRopeHalf;
  const auto allocate_private = [&](DeviceBuffer* buffer, std::size_t bytes) {
    if (!buffer->Allocate(bytes, error)) {
      return false;
    }
    impl->activation_bytes += bytes;
    return true;
  };
  DitBlockWorkspace::Impl* workspace_impl = impl->workspace->impl_.get();
  impl->gemm = workspace_impl->gemm.get();
  impl->silu_lookup = workspace_impl->silu_lookup.As<float>();
  const auto alias_region = [&](DeviceBuffer* buffer,
                                const WorkspaceRegion& region,
                                std::size_t bytes, std::size_t offset = 0) {
    if (workspace_impl == nullptr ||
        region.offset > workspace_impl->storage.bytes() ||
        region.bytes > workspace_impl->storage.bytes() - region.offset ||
        offset > region.bytes || bytes > region.bytes - offset) {
      SetError(error, "MiniMax H3 shared DiT workspace is undersized");
      return false;
    }
    buffer->Alias(static_cast<std::byte*>(workspace_impl->storage.data()) +
                      region.offset + offset,
                  bytes);
    return true;
  };
  const SharedWorkspaceLayout& layout = workspace_impl->layout;
  // Before the MLP, its activation allocation holds the input residual and V
  // in disjoint regions (H + attention_width <= feed_forward_width). After
  // attention, K becomes the gated residual; dead QKV storage holds branch
  // outputs. No extra full-sequence state or value/output allocation is needed.
  static_assert(kDitHiddenSize + kDitAttentionWidth <= kDitFeedForwardSize);
  if (!alias_region(&impl->hidden, layout.activated,
                    bf16_bytes(hidden_elements)) ||
      !allocate_private(&impl->modulation, bf16_bytes(modulation_elements)) ||
      !alias_region(&impl->row_map, layout.row_map,
                    options.rows * sizeof(std::uint32_t)) ||
      !alias_region(&impl->modulation_attention,
                    impl->native_projections ? layout.qkv_fc1
                                             : layout.key_modulation_attention,
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->qkv, layout.qkv_fc1, bf16_bytes(qkv_elements)) ||
      !alias_region(&impl->query, layout.query_modulation_mlp,
                    bf16_bytes(attention_elements)) ||
      !alias_region(&impl->key, layout.key_modulation_attention,
                    bf16_bytes(attention_elements)) ||
      !alias_region(&impl->value, layout.activated, bf16_bytes(value_elements),
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->normalization_factors, layout.normalization,
                    normalization_factor_elements * sizeof(float)) ||
      !alias_region(&impl->attention_heads, layout.qkv_fc1,
                    bf16_bytes(attention_elements)) ||
      !alias_region(&impl->attention_output, layout.qkv_fc1,
                    bf16_bytes(hidden_elements),
                    bf16_bytes(attention_elements)) ||
      !alias_region(&impl->gated_attention, layout.key_modulation_attention,
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->modulation_mlp, layout.query_modulation_mlp,
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->fc1, layout.qkv_fc1, bf16_bytes(fc1_elements)) ||
      !alias_region(&impl->activated, layout.activated,
                    bf16_bytes(activated_elements)) ||
      !alias_region(&impl->mlp_output, layout.qkv_fc1,
                    bf16_bytes(hidden_elements)) ||
      !alias_region(&impl->block_output, layout.key_modulation_attention,
                    bf16_bytes(hidden_elements))) {
    return nullptr;
  }
  impl->rope_cos.Alias(workspace_impl->rope_cos.data(),
                       bf16_bytes(rope_elements));
  impl->rope_sin.Alias(workspace_impl->rope_sin.data(),
                       bf16_bytes(rope_elements));
  if (!impl->native_projections && options.validate_gemm_plans &&
      (!allocate_private(&impl->gemm_reference,
                         bf16_bytes(std::max(fc1_elements, qkv_elements))) ||
       !allocate_private(&impl->gemm_first_mismatch,
                         sizeof(unsigned long long)))) {
    return nullptr;
  }
  // Weight uploads remain parallel; the shared handle's plan setup,
  // accounting and first-block validation are serialized.
  std::scoped_lock gemm_setup_lock(workspace_impl->gemm_setup_mutex);
  if (!workspace_impl->accounting_claimed.exchange(true,
                                                   std::memory_order_acq_rel)) {
    impl->activation_bytes += impl->workspace->bytes();
  }
  if (impl->native_projections) {
    return std::unique_ptr<DitBlockSession>(
        new DitBlockSession(std::move(impl)));
  }
  if (!impl->gemm->Prepare(options.rows, kDitAttentionWidth * 3U,
                           kDitHiddenSize, error) ||
      !impl->gemm->Prepare(options.rows, kDitHiddenSize, kDitAttentionWidth,
                           error) ||
      !impl->gemm->Prepare(options.rows, kDitFeedForwardSize * 2U,
                           kDitHiddenSize, error) ||
      !impl->gemm->Prepare(options.rows, kDitHiddenSize, kDitFeedForwardSize,
                           error)) {
    return nullptr;
  }
  if (options.validate_gemm_plans) {
    // Validate each fixed orientation once, on the first selected block.
    const auto fill = [&](DeviceBuffer* buffer, std::uint32_t seed) {
      dit_ops::LaunchFillBf16Pattern(buffer->As<std::uint16_t>(),
                                     buffer->bytes() / sizeof(std::uint16_t),
                                     seed, impl->stream);
      return hipPeekAtLastError() == hipSuccess;
    };
    if (!fill(&impl->hidden, 0x169001U) ||
        !fill(&impl->attention_heads, 0x169002U) ||
        !fill(&impl->modulation_mlp, 0x169003U) ||
        !fill(&impl->activated, 0x169004U) ||
        !impl->gemm->SelectDeterministic(
            impl->qkv_weight.storage.As<std::uint16_t>(),
            impl->hidden.As<std::uint16_t>(), impl->qkv.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitAttentionWidth * 3U, kDitHiddenSize, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->output_weight.storage.As<std::uint16_t>(),
            impl->attention_heads.As<std::uint16_t>(),
            impl->attention_output.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitHiddenSize, kDitAttentionWidth, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->fc1_weight.storage.As<std::uint16_t>(),
            impl->modulation_mlp.As<std::uint16_t>(),
            impl->fc1.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitFeedForwardSize * 2U, kDitHiddenSize, impl->stream, error) ||
        !impl->gemm->SelectDeterministic(
            impl->fc2_weight.storage.As<std::uint16_t>(),
            impl->activated.As<std::uint16_t>(),
            impl->mlp_output.As<std::uint16_t>(),
            impl->gemm_reference.As<std::uint16_t>(),
            impl->gemm_first_mismatch.As<unsigned long long>(), options.rows,
            kDitHiddenSize, kDitFeedForwardSize, impl->stream, error)) {
      return nullptr;
    }
    status = hipStreamSynchronize(impl->stream);
    if (status != hipSuccess) {
      SetError(error, HipError("validate MiniMax H3 DiT GEMMs", status));
      return nullptr;
    }
    impl->gemm_plan_validations = 4;
    impl->activation_bytes -=
        impl->gemm_reference.bytes() + impl->gemm_first_mismatch.bytes();
    impl->gemm_reference.Reset();
    impl->gemm_first_mismatch.Reset();
  } else if (!impl->gemm->TrustPinnedSolution(options.rows,
                                              kDitAttentionWidth * 3U,
                                              kDitHiddenSize, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows, kDitHiddenSize,
                                              kDitAttentionWidth, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows,
                                              kDitFeedForwardSize * 2U,
                                              kDitHiddenSize, error) ||
             !impl->gemm->TrustPinnedSolution(options.rows, kDitHiddenSize,
                                              kDitFeedForwardSize, error)) {
    return nullptr;
  }
  return std::unique_ptr<DitBlockSession>(new DitBlockSession(std::move(impl)));
}

bool DitBlockSession::LoadControlWeights(Impl* impl,
                                         const ModelInventory& inventory,
                                         int control_index, bool allocate,
                                         const CancellationToken* cancellation,
                                         std::string* error) {
  if (impl == nullptr || control_index < 0 || impl->staging == nullptr) {
    SetError(error, "invalid MiniMax H3 control block load");
    return false;
  }
  const std::string prefix =
      "control_blocks." + std::to_string(control_index) + ".";
  const auto require = [&](const char* name,
                           std::initializer_list<std::uint64_t> shape) {
    return RequireTensor(inventory, prefix + name, shape, error);
  };
  const TensorDescriptor* norm1 = require("norm1.weight", {kDitHiddenSize});
  const TensorDescriptor* norm2 = require("norm2.weight", {kDitHiddenSize});
  const TensorDescriptor* query_norm =
      require("attn.norm_q.weight", {kDitHeadDimension});
  const TensorDescriptor* key_norm =
      require("attn.norm_k.weight", {kDitHeadDimension});
  const TensorDescriptor* output_weight =
      require("attn.to_out.0.weight", {kDitHiddenSize, kDitAttentionWidth});
  const TensorDescriptor* fc1_weight = require(
      "ff.net.0.proj.weight", {kDitFeedForwardSize * 2U, kDitHiddenSize});
  const TensorDescriptor* fc2_weight =
      require("ff.net.2.weight", {kDitHiddenSize, kDitFeedForwardSize});
  const std::array<const TensorDescriptor*, 3> qkv_parts = {
      require("attn.to_q.weight", {kDitAttentionWidth, kDitHiddenSize}),
      require("attn.to_k.weight", {kDitAttentionWidth, kDitHiddenSize}),
      require("attn.to_v.weight", {kDitAttentionWidth, kDitHiddenSize})};
  if (norm1 == nullptr || norm2 == nullptr || query_norm == nullptr ||
      key_norm == nullptr || output_weight == nullptr ||
      fc1_weight == nullptr || fc2_weight == nullptr ||
      qkv_parts[0] == nullptr || qkv_parts[1] == nullptr ||
      qkv_parts[2] == nullptr) {
    return false;
  }
  // Loads into `weight`, allocating it first unless it already has the
  // tensor's size (reload).
  const auto load_into = [&](const TensorDescriptor& descriptor,
                             LoadedWeight* weight, std::size_t total_bytes,
                             std::size_t segment_bytes,
                             const std::function<std::byte*(std::size_t)>&
                                 target) {
    if (allocate) {
      if (!weight->storage.Allocate(total_bytes, error)) {
        return false;
      }
    } else if (weight->storage.bytes() != total_bytes) {
      SetError(error, "MiniMax H3 control block buffer differs in size: " +
                          descriptor.name);
      return false;
    }
    return LoadWeightSegments(inventory, descriptor, impl->device,
                              impl->stream, impl->staging,
                              WeightStagingBytes(), cancellation,
                              segment_bytes, target, error);
  };
  const auto direct = [&](const TensorDescriptor* descriptor,
                          LoadedWeight* weight) {
    const auto bytes = static_cast<std::size_t>(descriptor->payload_bytes);
    if (!load_into(*descriptor, weight, bytes, bytes,
                   [weight](std::size_t) {
                     return static_cast<std::byte*>(weight->storage.data());
                   })) {
      return false;
    }
    weight->descriptor = descriptor;
    return true;
  };
  if (!direct(norm1, &impl->norm1) || !direct(norm2, &impl->norm2) ||
      !direct(query_norm, &impl->query_norm) ||
      !direct(key_norm, &impl->key_norm) ||
      !direct(output_weight, &impl->output_weight) ||
      !direct(fc2_weight, &impl->fc2_weight)) {
    return false;
  }
  // Native layout: the fused QKV rows interleave per head
  // ([head0: q k v, head1: q k v, ...]) and fc1 is [gate; value], where the
  // VideoX-Fun checkpoint stores to_q/to_k/to_v and [value; gate].
  const std::size_t head_bytes =
      kDitHeadDimension * kDitHiddenSize * sizeof(std::uint16_t);
  const std::size_t qkv_bytes = head_bytes * kDitAttentionHeads * 3U;
  if (allocate && !impl->qkv_weight.storage.Allocate(qkv_bytes, error)) {
    return false;
  }
  if (impl->qkv_weight.storage.bytes() != qkv_bytes) {
    SetError(error, "MiniMax H3 control QKV buffer differs in size");
    return false;
  }
  auto* fused = static_cast<std::byte*>(impl->qkv_weight.storage.data());
  for (std::size_t part = 0; part < 3; ++part) {
    if (!LoadWeightSegments(inventory, *qkv_parts[part], impl->device,
                            impl->stream, impl->staging, WeightStagingBytes(),
                            cancellation, head_bytes,
                            [fused, part](std::size_t head) {
                              return fused + (head * 3U + part) * head_bytes;
                            },
                            error)) {
      return false;
    }
  }
  const std::size_t half_bytes =
      kDitFeedForwardSize * kDitHiddenSize * sizeof(std::uint16_t);
  if (!load_into(*fc1_weight, &impl->fc1_weight, half_bytes * 2U, half_bytes,
                 [impl](std::size_t half) {
                   return static_cast<std::byte*>(
                              impl->fc1_weight.storage.data()) +
                          (half == 0 ? half_bytes : 0U);
                 })) {
    return false;
  }
  impl->fc1_weight.descriptor = fc1_weight;
  if (allocate) {
    for (const TensorDescriptor* descriptor :
         {norm1, norm2, query_norm, key_norm, output_weight, fc1_weight,
          fc2_weight, qkv_parts[0], qkv_parts[1], qkv_parts[2]}) {
      impl->weight_bytes += descriptor->payload_bytes;
    }
  }
  impl->control_index = control_index;
  return true;
}

bool DitBlockSession::PackNativeProjections(Impl* impl, std::string* error) {
  for (LoadedWeight* weight : {&impl->qkv_weight, &impl->output_weight,
                               &impl->fc1_weight, &impl->fc2_weight}) {
    DeviceBuffer packed;
    if (!packed.Allocate(weight->storage.bytes(), error))
      return false;
    if (weight == &impl->fc1_weight)
      dit_ops::LaunchPackFfnUpWeights(weight->storage.As<std::uint16_t>(),
                                      packed.As<std::uint16_t>(),
                                      impl->stream);
    else if (weight == &impl->qkv_weight)
      dit_ops::LaunchPackDense(
          weight->storage.As<std::uint16_t>(), packed.As<std::uint16_t>(),
          kDitAttentionWidth * 3U, kDitHiddenSize, impl->stream);
    else
      dit_ops::LaunchPackDense(weight->storage.As<std::uint16_t>(),
                               packed.As<std::uint16_t>(), kDitHiddenSize,
                               weight == &impl->output_weight
                                   ? kDitAttentionWidth
                                   : kDitFeedForwardSize,
                               impl->stream);
    hipError_t status = hipGetLastError();
    if (status == hipSuccess)
      status = hipStreamSynchronize(impl->stream);
    if (status != hipSuccess) {
      SetError(error, HipError("pack H3 projection weights", status));
      return false;
    }
    weight->storage = std::move(packed);
  }
  return true;
}

bool DitBlockSession::ReloadControl(const ModelInventory& inventory,
                                    int control_index,
                                    std::span<const std::uint16_t> modulation,
                                    const CancellationToken* cancellation,
                                    std::string* error) {
  if (impl_ == nullptr || impl_->control_index < 0 || control_index < 0) {
    SetError(error, "MiniMax H3 ReloadControl needs a control block session");
    return false;
  }
  const std::size_t modulation_elements =
      impl_->modulation_rows * kDitModulationSlots * kDitHiddenSize;
  if (modulation.size() != modulation_elements ||
      impl_->modulation.bytes() != modulation.size_bytes()) {
    SetError(error, "MiniMax H3 control modulation size differs from session");
    return false;
  }
  if (impl_->staging == nullptr) {
    // Kept for the next reload; released with the session.
    const hipError_t status =
        hipHostMalloc(&impl_->staging,
                      WeightStagingBytes() + kWeightStagingSlack,
                      hipHostMallocDefault);
    if (status != hipSuccess) {
      (void)hipGetLastError();
      impl_->staging = nullptr;
      SetError(error, HipError("allocate H3 control reload staging", status));
      return false;
    }
  }
  const auto begin = Clock::now();
  impl_->control_index = -1;  // stale until the reload completes
  if (!LoadControlWeights(impl_.get(), inventory, control_index, false,
                          cancellation, error) ||
      (impl_->native_projections &&
       !PackNativeProjections(impl_.get(), error))) {
    impl_->constants_prepared = false;
    return false;
  }
  hipError_t status = hipMemcpyAsync(impl_->modulation.data(),
                                     modulation.data(), modulation.size_bytes(),
                                     hipMemcpyHostToDevice, impl_->stream);
  if (status == hipSuccess) {
    status = hipStreamSynchronize(impl_->stream);
  }
  if (status != hipSuccess) {
    impl_->constants_prepared = false;
    SetError(error, HipError("copy H3 control modulation", status));
    return false;
  }
  impl_->load_ms = Milliseconds(begin, Clock::now());
  return true;
}

bool DitBlockSession::ReloadBlock(const ModelInventory& inventory,
                                  std::size_t block_index,
                                  const LoraAdapter* lora,
                                  std::span<const std::uint16_t> modulation,
                                  const CancellationToken* cancellation,
                                  std::string* error) {
  if (impl_ == nullptr || impl_->control_index >= 0 ||
      block_index >= kDitBlocks) {
    SetError(error, "MiniMax H3 ReloadBlock needs a base block session");
    return false;
  }
  const std::size_t modulation_elements =
      impl_->modulation_rows * kDitModulationSlots * kDitHiddenSize;
  if (modulation.size() != modulation_elements ||
      impl_->modulation.bytes() != modulation.size_bytes()) {
    SetError(error, "MiniMax H3 block modulation size differs from session");
    return false;
  }
  if (impl_->staging == nullptr) {
    // Kept for the next reload; released with the session.
    const hipError_t status =
        hipHostMalloc(&impl_->staging,
                      WeightStagingBytes() + kWeightStagingSlack,
                      hipHostMallocDefault);
    if (status != hipSuccess) {
      (void)hipGetLastError();
      impl_->staging = nullptr;
      SetError(error, HipError("allocate H3 block reload staging", status));
      return false;
    }
  }
  const auto begin = Clock::now();
  // Stale until the reload completes.
  impl_->constants_prepared = false;
  const std::string prefix = "blocks." + std::to_string(block_index) + ".";
  // The tensors, in the order DitBlockSession::Create loads them.
  const auto load = [&](const char* name,
                        std::initializer_list<std::uint64_t> shape,
                        LoadedWeight* weight) {
    const TensorDescriptor* descriptor =
        RequireTensor(inventory, prefix + name, shape, error);
    if (descriptor == nullptr) {
      return false;
    }
    if (weight->storage.bytes() != descriptor->payload_bytes) {
      SetError(error,
               "MiniMax H3 block buffer differs in size: " + descriptor->name);
      return false;
    }
    if (!LoadWeightSegments(
            inventory, *descriptor, impl_->device, impl_->stream,
            impl_->staging, WeightStagingBytes(), cancellation,
            static_cast<std::size_t>(descriptor->payload_bytes),
            [weight](std::size_t) {
              return static_cast<std::byte*>(weight->storage.data());
            },
            error)) {
      return false;
    }
    weight->descriptor = descriptor;
    return true;
  };
  if (!load("norm1.weight", {kDitHiddenSize}, &impl_->norm1) ||
      !load("norm2.weight", {kDitHiddenSize}, &impl_->norm2) ||
      !load("attn.q_norm.weight", {kDitHeadDimension}, &impl_->query_norm) ||
      !load("attn.k_norm.weight", {kDitHeadDimension}, &impl_->key_norm) ||
      !load("attn.out_proj.weight", {kDitHiddenSize, kDitAttentionWidth},
            &impl_->output_weight) ||
      !load("mlp.fc1.weight", {kDitFeedForwardSize * 2U, kDitHiddenSize},
            &impl_->fc1_weight) ||
      !load("mlp.fc2.weight", {kDitHiddenSize, kDitFeedForwardSize},
            &impl_->fc2_weight) ||
      !load("attn.qkv_proj.weight", {kDitAttentionWidth * 3U, kDitHiddenSize},
            &impl_->qkv_weight)) {
    return false;
  }
  if (lora != nullptr) {
    const std::array<
        std::tuple<const char*, LoadedWeight*, std::uint64_t, std::uint64_t>, 4>
        projections = {{
            {"attn.qkv_proj", &impl_->qkv_weight, kDitAttentionWidth * 3U,
             kDitHiddenSize},
            {"attn.out_proj", &impl_->output_weight, kDitHiddenSize,
             kDitAttentionWidth},
            {"mlp.fc1", &impl_->fc1_weight, kDitFeedForwardSize * 2U,
             kDitHiddenSize},
            {"mlp.fc2", &impl_->fc2_weight, kDitHiddenSize,
             kDitFeedForwardSize},
        }};
    for (const auto& [name, weight, rows, columns] : projections) {
      if (!MergeLoraModule(lora, prefix + name, weight->storage.data(), rows,
                           columns, impl_->stream, error)) {
        return false;
      }
    }
  }
  if (impl_->native_projections && !PackNativeProjections(impl_.get(), error)) {
    return false;
  }
  hipError_t status = hipMemcpyAsync(impl_->modulation.data(),
                                     modulation.data(), modulation.size_bytes(),
                                     hipMemcpyHostToDevice, impl_->stream);
  if (status == hipSuccess) {
    status = hipStreamSynchronize(impl_->stream);
  }
  if (status != hipSuccess) {
    SetError(error, HipError("copy H3 block modulation", status));
    return false;
  }
  impl_->block_index = block_index;
  impl_->constants_prepared = true;
  impl_->load_ms = Milliseconds(begin, Clock::now());
  return true;
}

int DitBlockSession::control_index() const noexcept {
  return impl_ == nullptr ? -1 : impl_->control_index;
}

bool DitBlockSession::PrepareConstants(
    std::span<const std::uint16_t> modulation,
    std::span<const std::uint16_t> rope_cos,
    std::span<const std::uint16_t> rope_sin,
    const CancellationToken* cancellation, std::string* error) {
  if (impl_ == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT constant preparation");
    return false;
  }
  const std::size_t modulation_elements =
      impl_->modulation_rows * kDitModulationSlots * kDitHiddenSize;
  const std::size_t rope_elements = impl_->rows * kDitRopeHalf;
  if (modulation.size() != modulation_elements ||
      rope_cos.size() != rope_elements || rope_sin.size() != rope_elements) {
    SetError(error, "MiniMax H3 DiT constant tensor size differs from session");
    return false;
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT constant preparation cancelled");
    return false;
  }
  const auto copy = [&](void* target, const void* source, std::size_t bytes,
                        std::string_view label) {
    const hipError_t status = hipMemcpyAsync(
        target, source, bytes, hipMemcpyHostToDevice, impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  if (!copy(impl_->modulation.data(), modulation.data(),
            modulation.size_bytes(), "copy H3 DiT modulation constant")) {
    return false;
  }
  DitBlockWorkspace::Impl* workspace = impl_->workspace->impl_.get();
  if (workspace == nullptr) {
    SetError(error, "invalid MiniMax H3 shared RoPE workspace");
    return false;
  }
  std::scoped_lock rope_lock(workspace->rope_mutex);
  if (workspace->rope_prepared) {
    if (!std::ranges::equal(workspace->rope_cos_host, rope_cos) ||
        !std::ranges::equal(workspace->rope_sin_host, rope_sin)) {
      SetError(error, "MiniMax H3 shared RoPE constants differ");
      return false;
    }
  } else {
    workspace->rope_cos_host.assign(rope_cos.begin(), rope_cos.end());
    workspace->rope_sin_host.assign(rope_sin.begin(), rope_sin.end());
    if (!copy(workspace->rope_cos.data(), rope_cos.data(),
              rope_cos.size_bytes(), "copy H3 DiT RoPE cosine constant") ||
        !copy(workspace->rope_sin.data(), rope_sin.data(),
              rope_sin.size_bytes(), "copy H3 DiT RoPE sine constant")) {
      return false;
    }
  }
  const hipError_t status = hipStreamSynchronize(impl_->stream);
  if (status != hipSuccess) {
    SetError(error, HipError("synchronize H3 DiT constants", status));
    return false;
  }
  workspace->rope_prepared = true;
  impl_->constants_prepared = true;
  return true;
}

bool DitBlockSession::RunPrepared(const DitPreparedInput& input,
                                  const CancellationToken* cancellation,
                                  std::span<std::uint16_t> output,
                                  DitBlockTelemetry* telemetry,
                                  std::string* error) {
  return RunInternal(input, cancellation, {}, {}, {}, output, telemetry, error);
}

bool DitBlockSession::RunPreparedDevice(
    const std::uint16_t* hidden_device, const std::uint32_t* row_map_device,
    std::uint16_t* output_device, void* stream, bool input_rms_prepared,
    bool output_rms_required, const CancellationToken* cancellation,
    DitBlockTelemetry* telemetry, std::string* error,
    const DitSparseRun* sparse) {
  if (hidden_device == nullptr || row_map_device == nullptr ||
      output_device == nullptr || stream == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT device run arguments");
    return false;
  }
  return RunInternal({}, cancellation, {}, {}, {}, {}, telemetry, error,
                     hidden_device, row_map_device, output_device, stream,
                     input_rms_prepared, output_rms_required, sparse);
}

bool DitBlockSession::Run(const DitBlockInput& input,
                          const CancellationToken* cancellation,
                          DitBlockRetained* retained,
                          DitBlockTelemetry* telemetry, std::string* error) {
  if (impl_ == nullptr || retained == nullptr || telemetry == nullptr) {
    SetError(error, "invalid MiniMax H3 DiT run arguments");
    return false;
  }
  const std::size_t hidden_elements = impl_->rows * kDitHiddenSize;
  if (input.hidden.size() != hidden_elements ||
      input.row_map.size() != impl_->rows ||
      !PrepareConstants(input.modulation, input.rope_cos, input.rope_sin,
                        cancellation, error)) {
    if (error != nullptr && error->empty()) {
      *error = "MiniMax H3 DiT input tensor size differs from session";
    }
    return false;
  }
  retained->rows = impl_->rows;
  retained->width = kDitHiddenSize;
  retained->modulation_attention.resize(hidden_elements);
  retained->attention_output.resize(hidden_elements);
  retained->modulation_mlp.resize(hidden_elements);
  retained->block_output.resize(hidden_elements);
  return RunInternal({input.hidden, input.row_map}, cancellation,
                     retained->modulation_attention, retained->attention_output,
                     retained->modulation_mlp, retained->block_output,
                     telemetry, error);
}

bool DitBlockSession::RunInternal(
    const DitPreparedInput& input, const CancellationToken* cancellation,
    std::span<std::uint16_t> modulation_attention,
    std::span<std::uint16_t> attention_output,
    std::span<std::uint16_t> modulation_mlp,
    std::span<std::uint16_t> block_output, DitBlockTelemetry* telemetry,
    std::string* error, const std::uint16_t* hidden_device,
    const std::uint32_t* row_map_device, std::uint16_t* output_device,
    void* external_stream, bool input_rms_prepared, bool output_rms_required,
    const DitSparseRun* sparse) {
  if (impl_ == nullptr || telemetry == nullptr || !impl_->constants_prepared) {
    SetError(error, "MiniMax H3 DiT constants are not prepared");
    return false;
  }
  const bool device_run = external_stream != nullptr;
  const std::size_t hidden_elements = impl_->rows * kDitHiddenSize;
  const auto valid_optional = [&](std::span<std::uint16_t> values) {
    return values.empty() || values.size() == hidden_elements;
  };
  if ((!device_run && (input.hidden.size() != hidden_elements ||
                       input.row_map.size() != impl_->rows ||
                       block_output.size() != hidden_elements)) ||
      (device_run && (hidden_device == nullptr || row_map_device == nullptr ||
                      output_device == nullptr)) ||
      !valid_optional(modulation_attention) ||
      !valid_optional(attention_output) || !valid_optional(modulation_mlp) ||
      (device_run &&
       (!modulation_attention.empty() || !attention_output.empty() ||
        !modulation_mlp.empty() || !block_output.empty()))) {
    SetError(error, "MiniMax H3 DiT prepared input size differs from session");
    return false;
  }
  if (!device_run) {
    for (const std::uint32_t row : input.row_map) {
      if (row >= impl_->modulation_rows) {
        SetError(error, "MiniMax H3 DiT row map exceeds modulation rows");
        return false;
      }
    }
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT block cancelled before submission");
    return false;
  }

  *telemetry = {};
  telemetry->weight_bytes = impl_->weight_bytes;
  telemetry->activation_bytes = impl_->activation_bytes;
  telemetry->gemm_workspace_bytes =
      impl_->gemm ? impl_->gemm->workspace_bytes() : 0;
  telemetry->load_ms = impl_->load_ms;
  telemetry->scratch_address =
      reinterpret_cast<std::uintptr_t>(impl_->qkv.data());

  const auto copy = [&](void* target, const void* source, std::size_t bytes,
                        hipMemcpyKind kind, std::string_view label) {
    const hipError_t status =
        hipMemcpyAsync(target, source, bytes, kind, impl_->stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  if (!device_run) {
    if (!copy(impl_->hidden.data(), input.hidden.data(),
              input.hidden.size_bytes(), hipMemcpyHostToDevice,
              "copy H3 DiT hidden") ||
        !copy(impl_->row_map.data(), input.row_map.data(),
              input.row_map.size_bytes(), hipMemcpyHostToDevice,
              "copy H3 DiT row map")) {
      return false;
    }
  }

  const auto rows = static_cast<std::uint32_t>(impl_->rows);
  const hipStream_t run_stream =
      device_run ? static_cast<hipStream_t>(external_stream) : impl_->stream;
  // Block-sparse attention (experimental, sparse_plan.hpp) runs on the
  // row-parallel kernel path only, with its routing and summary buffers in
  // scratch that is dead during attention; otherwise the dense kernel runs.
  void* sparse_scratch = nullptr;
  std::size_t sparse_scratch_bytes = 0;
  if (sparse != nullptr && sparse->order != nullptr &&
      sparse->position != nullptr && impl_->row_parallel_attention &&
      impl_->rows >= kSparseMinRows) {
    if (impl_->native_projections) {
      // Behind the attention plane of qkv_fc1: written only by the output
      // projection after attention.
      sparse_scratch = impl_->attention_output.data();
      sparse_scratch_bytes = impl_->attention_output.bytes();
    } else {
      // qkv holds [attention result | packed values | dead tail].
      const std::size_t used =
          (impl_->rows + ((impl_->rows + 31U) & ~std::size_t(31U))) *
          kDitAttentionWidth * sizeof(std::uint16_t);
      if (impl_->qkv.bytes() > used) {
        sparse_scratch = static_cast<std::byte*>(impl_->qkv.data()) + used;
        sparse_scratch_bytes = impl_->qkv.bytes() - used;
      }
    }
    const SparseGeometry geometry = MakeSparseGeometry(
        impl_->rows, kDitAttentionHeads, sparse->video_begin, sparse->density);
    if (!geometry.valid() ||
        MakeSparseScratchLayout(geometry).bytes > sparse_scratch_bytes) {
      sparse_scratch = nullptr;
    }
  }
  const bool sparse_attention = sparse_scratch != nullptr;
  telemetry->sparse_attention = sparse_attention;
  const auto snapshot = [&](std::span<std::uint16_t> target,
                            const DeviceBuffer& source,
                            std::string_view label) {
    if (target.empty()) {
      return true;
    }
    const hipError_t status =
        hipMemcpyAsync(target.data(), source.data(), target.size_bytes(),
                       hipMemcpyDeviceToHost, run_stream);
    if (status != hipSuccess) {
      SetError(error, HipError(label, status));
      return false;
    }
    return true;
  };
  const std::uint16_t* hidden =
      device_run ? hidden_device : impl_->hidden.As<std::uint16_t>();
  const std::uint32_t* row_map =
      device_run ? row_map_device : impl_->row_map.As<std::uint32_t>();
  std::uint16_t* block_target =
      device_run ? output_device : impl_->block_output.As<std::uint16_t>();
  if (!device_run &&
      hipEventRecord(impl_->start_event, run_stream) != hipSuccess) {
    SetError(error, "cannot record MiniMax H3 DiT start event");
    return false;
  }
  stage_profile::Mark("gap", run_stream);
  if (impl_->native_projections) {
    if (!input_rms_prepared)
      dit_ops::LaunchAttentionRmsInverse(
          hidden, impl_->normalization_factors.As<float>(), rows,
          kDitHiddenSize, kDitNormEpsilon, run_stream);
    dit_ops::LaunchPackedAttentionAdaLn(
        hidden, impl_->norm1.storage.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->normalization_factors.As<float>(),
        impl_->modulation_attention.As<std::uint16_t>(), rows, run_stream);
    if (!modulation_attention.empty()) {
      dit_ops::LaunchUnpackDense(
          impl_->modulation_attention.As<std::uint16_t>(),
          impl_->query.As<std::uint16_t>(), rows, kDitHiddenSize, run_stream);
      if (!snapshot(modulation_attention, impl_->query,
                    "snapshot H3 packed attention modulation"))
        return false;
    }
    dit_ops::LaunchQkv(impl_->qkv_weight.storage.As<std::uint16_t>(),
                       impl_->modulation_attention.As<std::uint16_t>(),
                       impl_->query_norm.storage.As<std::uint16_t>(),
                       impl_->key_norm.storage.As<std::uint16_t>(),
                       impl_->rope_cos.As<std::uint16_t>(),
                       impl_->rope_sin.As<std::uint16_t>(),
                       impl_->query.As<std::uint16_t>(),
                       impl_->key.As<std::uint16_t>(),
                       impl_->value.As<std::uint16_t>(), rows, run_stream,
                       sparse_attention ? sparse->position : nullptr);
    if (!CheckLaunch("H3 fused QKV projection/norm/RoPE", error))
      return false;
  } else {
    if (input_rms_prepared) {
      dit_ops::LaunchAdaLnApplyPrepared(
          hidden, impl_->norm1.storage.As<std::uint16_t>(),
          impl_->modulation.As<std::uint16_t>(), row_map,
          impl_->normalization_factors.As<float>(),
          impl_->modulation_attention.As<std::uint16_t>(), rows, kDitHiddenSize,
          kDitModulationSlots, 0, 1, run_stream);
    } else {
      dit_ops::LaunchAdaLnSplit(
          hidden, impl_->norm1.storage.As<std::uint16_t>(),
          impl_->modulation.As<std::uint16_t>(), row_map,
          impl_->normalization_factors.As<float>(),
          impl_->modulation_attention.As<std::uint16_t>(), rows, kDitHiddenSize,
          kDitModulationSlots, 0, 1, kDitNormEpsilon, run_stream);
    }
    stage_profile::Mark("adaln1", run_stream);
    if (!CheckLaunch("H3 DiT attention AdaLN", error) ||
        !snapshot(modulation_attention, impl_->modulation_attention,
                  "snapshot H3 DiT attention modulation") ||
        !impl_->gemm->Run(impl_->qkv_weight.storage.As<std::uint16_t>(),
                          impl_->modulation_attention.As<std::uint16_t>(),
                          impl_->qkv.As<std::uint16_t>(), impl_->rows,
                          kDitAttentionWidth * 3U, kDitHiddenSize, run_stream,
                          error)) {
      return false;
    }
    stage_profile::Mark("qkv_gemm", run_stream);
    dit_ops::LaunchGroupedQkvNormRope(
        impl_->qkv.As<std::uint16_t>(),
        impl_->query_norm.storage.As<std::uint16_t>(),
        impl_->key_norm.storage.As<std::uint16_t>(),
        impl_->rope_cos.As<std::uint16_t>(),
        impl_->rope_sin.As<std::uint16_t>(), impl_->query.As<std::uint16_t>(),
        impl_->key.As<std::uint16_t>(), impl_->value.As<std::uint16_t>(), rows,
        kDitAttentionHeads, kDitHeadDimension, kDitRopeHalf, kDitNormEpsilon,
        run_stream,
        impl_->row_parallel_attention || impl_->rows > kShortAttentionRows);
    if (!CheckLaunch("H3 DiT grouped QKV norm/RoPE", error)) {
      return false;
    }
  }
  stage_profile::Mark("qkv_norm_rope", run_stream);
  if (sparse_attention) {
    dit_ops::SparseAttentionLaunch launch{
        .query = impl_->query.As<std::uint16_t>(),
        .key = impl_->key.As<std::uint16_t>(),
        .packed_values = impl_->value.As<std::uint16_t>(),
        .output = impl_->attention_heads.As<std::uint16_t>(),
        .packed_output = impl_->native_projections,
        .order = sparse->order,
        .rows = rows,
        .heads = static_cast<std::uint32_t>(kDitAttentionHeads),
        .video_begin = sparse->video_begin,
        .density = sparse->density,
        .summaries = sparse->summaries,
        .scratch = sparse_scratch,
        .scratch_bytes = sparse_scratch_bytes,
    };
    if (!impl_->native_projections) {
      // As the dense path below, with the values packed in permuted order.
      auto* packed_values =
          impl_->qkv.As<std::uint16_t>() + impl_->rows * kDitAttentionWidth;
      dit_ops::LaunchPackValuesOrdered(
          impl_->value.As<std::uint16_t>(), packed_values, sparse->order, rows,
          kDitAttentionHeads, run_stream);
      launch.packed_values = packed_values;
    }
    if (!dit_ops::LaunchSparseAttention(launch, run_stream)) {
      SetError(error, "MiniMax H3 sparse attention launch refused");
      return false;
    }
  } else if (impl_->native_projections) {
    dit_ops::LaunchProjectionAttention(
        impl_->query.As<std::uint16_t>(), impl_->key.As<std::uint16_t>(),
        impl_->value.As<std::uint16_t>(),
        impl_->attention_heads.As<std::uint16_t>(), rows, kDitAttentionHeads,
        run_stream);
  } else if (impl_->row_parallel_attention) {
    // QKV is dead after normalization. The attention result occupies its first
    // plane; pack V after that plane, leaving source values and output
    // disjoint.
    auto* packed_values =
        impl_->qkv.As<std::uint16_t>() + impl_->rows * kDitAttentionWidth;
    dit_ops::LaunchWmmaAttention(
        impl_->query.As<std::uint16_t>(), impl_->key.As<std::uint16_t>(),
        impl_->value.As<std::uint16_t>(),
        impl_->attention_heads.As<std::uint16_t>(), packed_values, rows,
        kDitAttentionHeads, run_stream);
  } else {
    dit_ops::LaunchFullAttention(
        impl_->query.As<std::uint16_t>(), impl_->key.As<std::uint16_t>(),
        impl_->value.As<std::uint16_t>(),
        impl_->attention_heads.As<std::uint16_t>(), rows, kDitAttentionHeads,
        kDitHeadDimension,
        1.0F / std::sqrt(static_cast<float>(kDitHeadDimension)), run_stream,
        false);
  }
  if (!CheckLaunch("H3 DiT full SDPA", error))
    return false;
  stage_profile::Mark("attention", run_stream);
  if (impl_->native_projections) {
    dit_ops::LaunchAttentionOutput(
        impl_->output_weight.storage.As<std::uint16_t>(),
        impl_->attention_heads.As<std::uint16_t>(),
        impl_->attention_output.As<std::uint16_t>(), rows, run_stream);
    if (!CheckLaunch("H3 DiT attention output projection", error))
      return false;
  } else if (!impl_->gemm->Run(impl_->output_weight.storage.As<std::uint16_t>(),
                               impl_->attention_heads.As<std::uint16_t>(),
                               impl_->attention_output.As<std::uint16_t>(),
                               impl_->rows, kDitHiddenSize, kDitAttentionWidth,
                               run_stream, error)) {
    return false;
  }
  stage_profile::Mark("out_gemm", run_stream);
  if (!snapshot(attention_output, impl_->attention_output,
                "snapshot H3 DiT attention output")) {
    return false;
  }
  dit_ops::LaunchGateRmsInverse(
      hidden, impl_->attention_output.As<std::uint16_t>(),
      impl_->modulation.As<std::uint16_t>(), row_map,
      impl_->gated_attention.As<std::uint16_t>(),
      impl_->normalization_factors.As<float>(), rows, kDitHiddenSize,
      kDitModulationSlots, 2, kDitNormEpsilon, run_stream);
  if (!CheckLaunch("H3 DiT attention gated residual", error)) {
    return false;
  }
  stage_profile::Mark("gate1", run_stream);
  if (impl_->native_projections) {
    dit_ops::LaunchPackedMlpAdaLn(
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->norm2.storage.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->normalization_factors.As<float>(),
        impl_->modulation_mlp.As<std::uint16_t>(), rows, run_stream);
  } else {
    dit_ops::LaunchAdaLnApplyPrepared(
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->norm2.storage.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map,
        impl_->normalization_factors.As<float>(),
        impl_->modulation_mlp.As<std::uint16_t>(), rows, kDitHiddenSize,
        kDitModulationSlots, 3, 4, run_stream);
  }
  if (!CheckLaunch("H3 DiT MLP AdaLN", error))
    return false;
  stage_profile::Mark("adaln2", run_stream);
  if (impl_->native_projections) {
    // AdaLN and SwiGLU write directly in the native projection layout.
    // No full gate/up activation tensor or packing copy is retained.
    dit_ops::LaunchFfnUp(impl_->fc1_weight.storage.As<std::uint16_t>(),
                         impl_->modulation_mlp.As<std::uint16_t>(),
                         impl_->activated.As<std::uint16_t>(),
                         impl_->silu_lookup, rows, run_stream);
  } else {
    if (!impl_->gemm->Run(impl_->fc1_weight.storage.As<std::uint16_t>(),
                          impl_->modulation_mlp.As<std::uint16_t>(),
                          impl_->fc1.As<std::uint16_t>(), impl_->rows,
                          kDitFeedForwardSize * 2U, kDitHiddenSize, run_stream,
                          error))
      return false;
    stage_profile::Mark("fc1_gemm", run_stream);
    dit_ops::LaunchSwiGlu(impl_->fc1.As<std::uint16_t>(),
                          impl_->activated.As<std::uint16_t>(), rows,
                          kDitFeedForwardSize, run_stream);
  }
  if (!CheckLaunch("H3 DiT SwiGLU", error))
    return false;
  stage_profile::Mark("swiglu", run_stream);
  if (impl_->native_projections) {
    dit_ops::LaunchFfnDown(impl_->fc2_weight.storage.As<std::uint16_t>(),
                           impl_->activated.As<std::uint16_t>(),
                           impl_->mlp_output.As<std::uint16_t>(), rows,
                           run_stream);
    if (!CheckLaunch("H3 DiT feed-forward output", error))
      return false;
  } else if (!impl_->gemm->Run(impl_->fc2_weight.storage.As<std::uint16_t>(),
                               impl_->activated.As<std::uint16_t>(),
                               impl_->mlp_output.As<std::uint16_t>(),
                               impl_->rows, kDitHiddenSize, kDitFeedForwardSize,
                               run_stream, error)) {
    return false;
  }
  stage_profile::Mark("fc2_gemm", run_stream);
  if (output_rms_required) {
    dit_ops::LaunchGateRmsInverse(
        impl_->gated_attention.As<std::uint16_t>(),
        impl_->mlp_output.As<std::uint16_t>(),
        impl_->modulation.As<std::uint16_t>(), row_map, block_target,
        impl_->normalization_factors.As<float>(), rows, kDitHiddenSize,
        kDitModulationSlots, 5, kDitNormEpsilon, run_stream);
  } else {
    dit_ops::LaunchGate(impl_->gated_attention.As<std::uint16_t>(),
                        impl_->mlp_output.As<std::uint16_t>(),
                        impl_->modulation.As<std::uint16_t>(), row_map,
                        block_target, rows, kDitHiddenSize, kDitModulationSlots,
                        5, run_stream);
  }
  if (!CheckLaunch("H3 DiT MLP gated residual", error)) {
    return false;
  }
  stage_profile::Mark("gate2", run_stream);
  const std::uint32_t attention_dispatches =
      impl_->row_parallel_attention ? (rows > kShortAttentionRows ? 2U : 1U)
                                    : 1U;
  telemetry->dispatches = (input_rms_prepared ? 10U : 11U) +
                          attention_dispatches -
                          (impl_->native_projections ? 3U : 0U);
  if (impl_->native_projections && rows % 128 != 0)
    telemetry->dispatches += 3;  // Attention output, FFN up/down tail tiles.
  if (sparse_attention)
    telemetry->dispatches += 5;  // Means, routing, anchor, summaries.
  telemetry->attention_backend =
      sparse_attention ? "hip_bf16_wmma_sparse"
      : impl_->row_parallel_attention ? "hip_bf16_wmma_flash"
                                      : "scalar";
  if (device_run) {
    return true;
  }
  if (hipEventRecord(impl_->stop_event, run_stream) != hipSuccess) {
    if (error != nullptr && error->empty()) {
      *error = "cannot record MiniMax H3 DiT stop event";
    }
    return false;
  }

  const auto read_optional = [&](std::span<std::uint16_t> target,
                                 const DeviceBuffer& source,
                                 std::string_view label) {
    return target.empty() ||
           copy(target.data(), source.data(), target.size_bytes(),
                hipMemcpyDeviceToHost, label);
  };
  // Run() exposes row-major diagnostic tensors. Reuse dead QKV storage to
  // unpack only when that optional intermediate is requested.
  const DeviceBuffer* retained_mlp = &impl_->modulation_mlp;
  if (impl_->native_projections && !modulation_mlp.empty()) {
    dit_ops::LaunchUnpackDense(impl_->modulation_mlp.As<std::uint16_t>(),
                               impl_->fc1.As<std::uint16_t>(), rows,
                               kDitHiddenSize, impl_->stream);
    if (!CheckLaunch("unpack H3 DiT MLP diagnostic", error))
      return false;
    retained_mlp = &impl_->fc1;
  }
  if (!read_optional(modulation_mlp, *retained_mlp,
                     "read H3 DiT MLP modulation") ||
      !copy(block_output.data(), impl_->block_output.data(),
            block_output.size_bytes(), hipMemcpyDeviceToHost,
            "read H3 DiT block output")) {
    return false;
  }
  const hipError_t synchronize = hipStreamSynchronize(impl_->stream);
  if (synchronize != hipSuccess) {
    SetError(error, HipError("synchronize MiniMax H3 DiT block", synchronize));
    return false;
  }
  float elapsed = 0.0F;
  if (hipEventElapsedTime(&elapsed, impl_->start_event, impl_->stop_event) !=
      hipSuccess) {
    SetError(error, "cannot read MiniMax H3 DiT elapsed time");
    return false;
  }
  telemetry->gpu_ms = elapsed;
  const std::array<std::pair<std::string_view, std::span<std::uint16_t>>, 4>
      retained_tensors = {{
          {"modulation_attention", modulation_attention},
          {"attention_output", attention_output},
          {"modulation_mlp", modulation_mlp},
          {"block_output", block_output},
      }};
  for (const auto& [name, values] : retained_tensors) {
    if (values.empty()) {
      continue;
    }
    telemetry->first_non_finite = FindFirstNonFinite(name, values);
    if (!telemetry->first_non_finite.empty()) {
      SetError(error, "MiniMax H3 DiT produced non-finite value at " +
                          telemetry->first_non_finite);
      return false;
    }
  }
  if (IsCancelled(cancellation)) {
    SetError(error, "MiniMax H3 DiT block cancelled after completion");
    return false;
  }
  return true;
}

std::size_t DitBlockSession::rows() const noexcept {
  return impl_ == nullptr ? 0 : impl_->rows;
}

std::size_t DitBlockSession::block_index() const noexcept {
  return impl_ == nullptr ? 0 : impl_->block_index;
}

std::uintptr_t DitBlockSession::scratch_address() const noexcept {
  return impl_ == nullptr ? 0
                          : reinterpret_cast<std::uintptr_t>(impl_->qkv.data());
}

std::uint64_t DitBlockSession::weight_bytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->weight_bytes;
}

std::uint64_t DitBlockSession::activation_bytes() const noexcept {
  return impl_ == nullptr ? 0 : impl_->activation_bytes;
}

std::uint64_t DitBlockSession::gemm_plan_validations() const noexcept {
  return impl_ == nullptr ? 0 : impl_->gemm_plan_validations;
}

double DitBlockSession::load_ms() const noexcept {
  return impl_ == nullptr ? 0.0 : impl_->load_ms;
}

}  // namespace gufo::minimax_h3

#endif
