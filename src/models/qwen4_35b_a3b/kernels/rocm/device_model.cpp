#include "src/models/qwen4_35b_a3b/kernels/rocm/device_model.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/platform/prefault.hpp>
#include <initializer_list>
#include <iomanip>
#include <sstream>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/models/qwen4_35b_a3b/kernels/rocm/kernels.hpp"
#include "src/models/qwen4_35b_a3b/kernels/rocm/mmq/q4n_mmq.h"

namespace gufo::models::qwen4_35b_a3b::rocm {
namespace {

/// Host conversions (Q6_K/Q5_K/IQ4_NL -> Q8_0, BF16/F16 widening) read the
/// file mapping; on Windows those pages stay in the working set. Qwen4's
/// 36 GB GGUF on the 15.6 GB host (04.12.: 5.9 -> 0.7 GB free in 14 s) needs
/// them dropped once a block is converted.
void ReleaseSource(const void* data, std::size_t bytes) noexcept {
  ::gufo::platform::ReleaseMappedPages(data, bytes);
}

/// The quantized GEMM tier reads whole 256-element k-iterations, so a row
/// whose length is only a multiple of 32 over-reads into the next row and,
/// on the last row, past the tensor. Every upload carries this tail so the
/// over-read stays inside the allocation (the extra bytes meet zeroed
/// activation padding and contribute nothing).
constexpr std::size_t kTailMargin = 4096;

struct Conversion {
  void* source;
  void* destination;
  std::size_t count;
  /// Expands Q8_0 weights to F32 instead of narrowing F32 to F16.
  bool expand_q8{false};
  std::size_t source_bytes{0};
};

/// The trunk and the optional MTP block as one traversal's output.
struct Uploaded {
  DeviceTensor token_embd;
  DeviceTensor output;
  DeviceTensor output_q6k;
  DeviceMixer hc_head;
  std::vector<DeviceLayer> layers;
  DeviceLayer mtp;
};

/// Walks the model's tensors in upload order. With `weights` null the walk
/// only measures: it sums the bytes every allocation would request and does
/// no device work, so the weight placement can be decided from the tensors.
struct Uploader {
  hip::WeightUpload& stager;
  const hip::WeightAllocator* weights;
  std::vector<Conversion>& conversions;
  std::vector<void*>& allocations;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};
  std::uint64_t requested{0};
  /// Routed experts streamed from disk: each trunk layer keeps this many
  /// expert slots on the device instead of every expert (0 keeps all).
  std::uint32_t expert_slots{0};
  /// Trunk layers whose experts are streamed (false for the MTP block).
  bool stream_layer{false};
  /// Per streamed layer: gate, up, down sources and their device pools.
  std::vector<std::array<std::pair<TensorRef, void*>, 3>> streamed;

  [[nodiscard]] bool Measuring() const noexcept { return weights == nullptr; }

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  [[nodiscard]] hipError_t Allocate(void** pointer, std::size_t size) {
    requested += size;
    if (Measuring()) {
      return hipSuccess;
    }
    return weights->Allocate(pointer, size);
  }

  DeviceTensor Copy(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    const std::size_t size = t.SizeBytes();
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    if (!stager.Copy(shard_base + t.shard, t.file_offset, size, ptr, error)) {
      Fail("upload failed for " + std::string(t.name) +
           (error != nullptr ? ": " + *error : std::string()));
      return d;
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.type == core::GgmlType::kBF16 || t.type == core::GgmlType::kF16) {
      max_half_cols = std::max<std::size_t>(max_half_cols, t.cols);
    }
    if (t.type == core::GgmlType::kQ8_0 && t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  /// A Q6_K output head (unsloth UD-Q3_K_XL) has no device kernel here: the
  /// upload requantizes it to Q8_0 once on the host, a chunk of rows at a
  /// time (Q8_0 keeps more bits per weight than Q6_K).
  DeviceTensor CopyQ6KAsQ8(const TensorRef& t) {
    DeviceTensor d;
    if (t.empty() || !ok) {
      return d;
    }
    const std::size_t row_blocks = t.cols / 32;
    const std::size_t row_bytes = row_blocks * sizeof(quant::block_q8_0);
    const std::size_t size = row_bytes * t.rows;
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size) + " bytes)");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    const std::size_t src_row = t.SizeBytes() / t.rows;
    constexpr std::size_t kChunkRows = 4096;
    std::vector<float> values(t.cols);
    std::vector<quant::block_q8_0> host(kChunkRows * row_blocks);
    for (std::size_t r0 = 0; r0 < t.rows; r0 += kChunkRows) {
      const std::size_t n = std::min<std::size_t>(kChunkRows, t.rows - r0);
      for (std::size_t r = 0; r < n; ++r) {
        quant::DequantizeQ6_K(src + (r0 + r) * src_row, values.data(), t.cols);
        for (std::size_t b = 0; b < row_blocks; ++b) {
          const float* x = values.data() + b * 32;
          float amax = 0.0f;
          for (int i = 0; i < 32; ++i) {
            amax = std::max(amax, std::fabs(x[i]));
          }
          const float scale = amax / 127.0f;
          const float inverse = scale != 0.0f ? 1.0f / scale : 0.0f;
          auto& block = host[r * row_blocks + b];
          const __half half = __float2half(scale);
          std::memcpy(&block.d, &half, sizeof(block.d));
          for (int i = 0; i < 32; ++i) {
            block.qs[i] = static_cast<std::int8_t>(std::lround(x[i] * inverse));
          }
        }
      }
      ReleaseSource(src + r0 * src_row, n * src_row);
      if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + r0 * row_bytes,
                    host.data(), n * row_bytes,
                    hipMemcpyHostToDevice) != hipSuccess) {
        Fail("upload failed for " + std::string(t.name));
        return d;
      }
    }
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin,
                         nullptr);
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = 1;
    max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    return d;
  }

  /// Uploads a narrow projection the quantized tier does not cover (the
  /// hyper-connection inject) as F32. A Q8_0 tensor is uploaded as is and
  /// expanded once the disk pipeline drains, so it runs the F32 kernels with
  /// its dequantized values instead of quantizing their activations. A BF16
  /// tensor is widened exactly on the host (see HcInjectUploadFor).
  DeviceTensor CopyF32(const TensorRef& t) {
    if (t.empty() || !ok) {
      return {};
    }
    // The model file's MTP block: Q5_K rows dequantized on the host.
    if (t.type == core::GgmlType::kQ5_K)
      return UploadWidened(t);
    switch (HcInjectUploadFor(t.type)) {
      case HcInjectUpload::kCopy:
        return Copy(t);
      case HcInjectUpload::kWidenBF16:
        return UploadWidened(t);
      case HcInjectUpload::kExpandQ8_0:
        break;
    }
    DeviceTensor d = Copy(t);
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (!ok ||
        Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name));
      return {};
    }
    if (Measuring()) {
      return {};
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    conversions.push_back({d.data, f32, count, true, t.SizeBytes()});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(f32) + count * 4, 0,
                         kTailMargin, nullptr);
    d.data = f32;
    d.type = core::GgmlType::kF32;
    return d;
  }

  /// A projection the executor runs through Dense / Experts (Qwen4-35B-A3B,
  /// upstream #1614): the dense and routed kernels do not decode Q6_K, nor
  /// the dense ones Q5_K (the model file's MTP block); re-encode them as Q8_0.
  DeviceTensor Projection(const TensorRef& t) {
    if (t.empty() || !ok)
      return {};
    if (t.type == core::GgmlType::kQ6_K ||
        (t.type == core::GgmlType::kQ5_K && t.experts == 1))
      return CopyAsQ8_0(t);
    return Copy(t);
  }
  /// A small F16 or BF16 tensor the kernels read as F32 (the PLE conv taps),
  /// widened exactly on the host.
  DeviceTensor Widened(const TensorRef& t) {
    if (t.empty() || !ok) {
      return {};
    }
    if (t.type != core::GgmlType::kF16 && t.type != core::GgmlType::kBF16) {
      return Copy(t);
    }
    return UploadWidened(t);
  }

  /// A tensor in a format the kernels do not decode (IQ4_NL token embedding,
  /// Q6_K output head or routed experts), re-encoded as Q8_0 on the
  /// host. IQ4_NL is exact in Q8_0: both are 32-element blocks with one F16
  /// scale, and the IQ4_NL code book is int8. Q6_K rounds once more.
  DeviceTensor CopyAsQ8_0(const TensorRef& t) {
    if (t.empty() || !ok) {
      return {};
    }
    if (t.type != core::GgmlType::kIQ4_NL && t.type != core::GgmlType::kQ6_K &&
        t.type != core::GgmlType::kQ5_K) {
      return Copy(t);
    }
    constexpr std::size_t kBlock = 32;
    constexpr std::size_t kBlockBytes = 34;
    const std::size_t rows = t.rows * t.experts;
    const std::size_t blocks_per_row = t.cols / kBlock;
    const std::size_t size = rows * blocks_per_row * kBlockBytes;
    DeviceTensor d;
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name) + " (" +
           std::to_string(size + kTailMargin) + " bytes)");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    const std::size_t src_row_bytes = t.RowBytes();
    const std::size_t dst_row_bytes = blocks_per_row * kBlockBytes;
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    // Blocks of rows (~32 MiB of source): convert, drop the source pages from
    // the working set, upload. The host keeps one block, not the tensor.
    const std::size_t block_rows = std::max<std::size_t>(
        1, (std::size_t{32} << 20) / std::max<std::size_t>(src_row_bytes, 1));
    std::vector<std::uint8_t> host(std::min(rows, block_rows) * dst_row_bytes);
    std::size_t base = 0;
    // Rows are independent; a Q6_K expert tensor holds 0.5M rows, so spread
    // them over the host cores (load time, not a numeric choice).
    const auto encode_rows = [&](std::size_t first, std::size_t last) {
      std::vector<float> values(t.cols);
      for (std::size_t r = first; r < last; ++r) {
        std::uint8_t* out = host.data() + (r - base) * dst_row_bytes;
        const std::uint8_t* in = src + r * src_row_bytes;
        if (t.type == core::GgmlType::kIQ4_NL) {
          // 18-byte block: F16 scale, then 16 bytes of nibble pairs holding
          // elements j (low) and j + 16 (high).
          for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const std::uint8_t* q = in + b * 18;
            std::uint8_t* o = out + b * kBlockBytes;
            std::memcpy(o, q, 2);
            auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
            for (std::size_t j = 0; j < 16; ++j) {
              qs[j] = quant::kValuesIq4Nl[q[2 + j] & 0x0F];
              qs[j + 16] = quant::kValuesIq4Nl[q[2 + j] >> 4];
            }
          }
          continue;
        }
        if (t.type == core::GgmlType::kQ5_K) {
          quant::DequantizeQ5_K(in, values.data(), t.cols);
        } else {
          quant::DequantizeQ6_K(in, values.data(), t.cols);
        }
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
          const float* x = values.data() + b * kBlock;
          float amax = 0.0F;
          for (std::size_t j = 0; j < kBlock; ++j) {
            amax = std::max(amax, std::fabs(x[j]));
          }
          const float scale = amax / 127.0F;
          const float inverse = scale != 0.0F ? 1.0F / scale : 0.0F;
          std::uint8_t* o = out + b * kBlockBytes;
          const auto half = static_cast<_Float16>(scale);
          std::memcpy(o, &half, 2);
          auto* qs = reinterpret_cast<std::int8_t*>(o + 2);
          for (std::size_t j = 0; j < kBlock; ++j) {
            qs[j] = static_cast<std::int8_t>(std::lround(x[j] * inverse));
          }
        }
      }
    };
    const std::size_t workers =
        std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 32);
    for (base = 0; base < rows; base += block_rows) {
      const std::size_t end = std::min(rows, base + block_rows);
      const std::size_t n = end - base;
      const std::size_t chunk = (n + workers - 1) / workers;
      std::vector<std::thread> threads;
      for (std::size_t first = base + chunk; first < end; first += chunk) {
        threads.emplace_back(encode_rows, first, std::min(end, first + chunk));
      }
      encode_rows(base, std::min(end, base + chunk));
      for (auto& thread : threads) {
        thread.join();
      }
      ReleaseSource(src + base * src_row_bytes, n * src_row_bytes);
      if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + base * dst_row_bytes,
                    host.data(), n * dst_row_bytes,
                    hipMemcpyHostToDevice) != hipSuccess) {
        Fail("upload failed for " + std::string(t.name));
        return d;
      }
    }
    if (hipMemset(static_cast<std::uint8_t*>(ptr) + size, 0, kTailMargin) !=
        hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = ptr;
    d.type = core::GgmlType::kQ8_0;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    if (t.experts == 1) {
      max_q8_cols = std::max<std::size_t>(max_q8_cols, t.cols);
    }
    return d;
  }

  DeviceTensor UploadWidened(const TensorRef& t) {
    DeviceTensor d;
    const std::size_t count = t.cols * t.rows * t.experts;
    void* f32 = nullptr;
    if (Allocate(&f32, count * sizeof(float) + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for " + std::string(t.name));
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(f32);
    bytes += count * sizeof(float) + kTailMargin;
    std::vector<float> host(count);
    if (t.type == core::GgmlType::kF16) {
      const auto* half = static_cast<const _Float16*>(t.data);
      for (std::size_t i = 0; i < count; ++i) {
        host[i] = static_cast<float>(half[i]);
      }
    } else if (t.type == core::GgmlType::kQ5_K) {
      const auto* src = static_cast<const std::uint8_t*>(t.data);
      for (std::size_t r = 0; r < t.rows * t.experts; ++r) {
        quant::DequantizeQ5_K(src + r * t.RowBytes(), host.data() + r * t.cols,
                              t.cols);
      }
    } else {
      WidenBF16(static_cast<const std::uint16_t*>(t.data), host.data(), count);
    }
    ReleaseSource(t.data, t.SizeBytes());
    if (hipMemcpy(f32, host.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(f32) + count * sizeof(float), 0,
                  kTailMargin) != hipSuccess) {
      Fail("upload failed for " + std::string(t.name));
      return d;
    }
    d.data = f32;
    d.type = core::GgmlType::kF32;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = static_cast<std::uint32_t>(t.experts);
    return d;
  }

  /// Device pool for `expert_slots` experts of a stacked expert tensor,
  /// laid out like the tensor itself; the stream fills it on demand.
  DeviceTensor Pool(const TensorRef& t, void** pool) {
    DeviceTensor d;
    *pool = nullptr;
    if (t.empty() || !ok)
      return d;
    const std::size_t size = t.SizeBytes() / t.experts * expert_slots;
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("device allocation failed for the expert pool of " +
           std::string(t.name));
      return d;
    }
    if (Measuring())
      return d;
    allocations.push_back(ptr);
    bytes += size + kTailMargin;
    (void)hipMemsetAsync(ptr, 0, size + kTailMargin, nullptr);
    d.data = ptr;
    d.type = t.type;
    d.cols = static_cast<std::uint32_t>(t.cols);
    d.rows = static_cast<std::uint32_t>(t.rows);
    d.experts = expert_slots;
    *pool = ptr;
    return d;
  }

  // GGUF packs [fc_embedding | fc_hidden] across each row. Split on a
  // quantization-block boundary without dequantizing or changing any weight.
  void SplitMtpProjection(const TensorRef& t, DeviceTensor& embedding,
                          DeviceTensor& hidden) {
    if (t.empty() || !ok)
      return;
    // A Q5_K block (the model file's own) is re-encoded as Q8_0 first.
    const bool reencode = t.type == core::GgmlType::kQ5_K;
    const auto combined = reencode ? CopyAsQ8_0(t) : Copy(t);
    if (!ok || (!Measuring() && !stager.Finish(error))) {
      Fail("MTP projection upload failed");
      return;
    }
    const std::size_t row_bytes =
        (reencode ? t.cols / 32 * 34 : t.SizeBytes() / t.rows) / 2;
    const std::size_t part_bytes = row_bytes * t.rows;
    for (std::uint32_t part = 0; part < 2; ++part) {
      auto& dst = part == 0 ? embedding : hidden;
      dst = combined;
      dst.cols /= 2;
      if (Allocate(&dst.data, part_bytes + kTailMargin) != hipSuccess) {
        Fail("MTP split projection allocation failed");
        return;
      }
      if (Measuring()) {
        continue;
      }
      allocations.push_back(dst.data);
      bytes += part_bytes + kTailMargin;
      const auto* src =
          static_cast<const std::uint8_t*>(combined.data) + part * row_bytes;
      if (hipMemcpy2D(dst.data, row_bytes, src, 2 * row_bytes, row_bytes,
                      t.rows, hipMemcpyDeviceToDevice) != hipSuccess ||
          hipMemset(static_cast<std::uint8_t*>(dst.data) + part_bytes, 0,
                    kTailMargin) != hipSuccess) {
        Fail("MTP split projection copy failed");
        return;
      }
    }
    if (Measuring()) {
      return;
    }
    std::erase(allocations, combined.data);
    (void)hipFree(combined.data);
    bytes -= t.SizeBytes() + kTailMargin;
  }

  /// Uploads matrices of one type stacked along rows; every input shares
  /// `cols`. An F32 stack (router logits, GDN alpha/beta: the only
  /// unquantized projections) is narrowed to F16, which the wide-batch GEMM
  /// tier runs at speed. A Q8_0 stack merges projections of one input into
  /// a single decode GEMV, unless `expand_q8` asks for the F32 stack's F16
  /// route over its dequantized values. A BF16 stack (GDN alpha/beta in
  /// llama.cpp's Q8_0 conversion) is widened exactly to F32 on the host and
  /// then takes the F32 route.
  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts,
                     bool expand_q8 = false) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    const bool widen = type == core::GgmlType::kBF16;
    for (const TensorRef* t : parts) {
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0 &&
           !widen)) {
        Fail("stacked upload needs F32, BF16 or Q8_0 tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += widen ? t->rows * t->cols * sizeof(float) : t->SizeBytes();
    }
    void* ptr = nullptr;
    if (Allocate(&ptr, size + kTailMargin) != hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (!Measuring()) {
      allocations.push_back(ptr);
      bytes += size + kTailMargin;
      std::size_t offset = 0;
      for (const TensorRef* t : parts) {
        if (widen) {
          const std::size_t count = t->rows * t->cols;
          std::vector<float> host(count);
          WidenBF16(static_cast<const std::uint16_t*>(t->data), host.data(),
                    count);
          ReleaseSource(t->data, t->SizeBytes());
          if (hipMemcpy(static_cast<std::uint8_t*>(ptr) + offset, host.data(),
                        count * sizeof(float),
                        hipMemcpyHostToDevice) != hipSuccess) {
            Fail("upload failed for " + std::string(t->name));
            return d;
          }
          offset += count * sizeof(float);
          continue;
        }
        if (!stager.Copy(shard_base + t->shard, t->file_offset, t->SizeBytes(),
                         static_cast<std::uint8_t*>(ptr) + offset, error)) {
          Fail("upload failed for " + std::string(t->name));
          return d;
        }
        offset += t->SizeBytes();
      }
    }
    if (type == core::GgmlType::kQ8_0 && !expand_q8) {
      if (Measuring()) {
        return d;
      }
      (void)hipMemsetAsync(static_cast<std::uint8_t*>(ptr) + size, 0,
                           kTailMargin, nullptr);
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      return d;
    }
    void* f32 = ptr;
    std::size_t f32_bytes = size;
    if (type == core::GgmlType::kQ8_0) {
      const std::size_t elements = rows * (*parts.begin())->cols;
      f32_bytes = elements * sizeof(float);
      if (Allocate(&f32, f32_bytes + kTailMargin) != hipSuccess) {
        Fail("stacked tensor allocation failed");
        return d;
      }
      if (!Measuring()) {
        allocations.push_back(f32);
        bytes += f32_bytes + kTailMargin;
        conversions.push_back({ptr, f32, elements, true, size});
      }
    }
    const std::size_t count = f32_bytes / sizeof(float);
    void* half = nullptr;
    if (Allocate(&half, count * sizeof(std::uint16_t) + kTailMargin) !=
        hipSuccess) {
      Fail("stacked tensor allocation failed");
      return d;
    }
    if (Measuring()) {
      return d;
    }
    allocations.push_back(half);
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({f32, half, count, false, f32_bytes});
    (void)hipMemsetAsync(static_cast<std::uint8_t*>(half) + count * 2, 0,
                         kTailMargin, nullptr);
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

  DeviceMixer Mixer(const HcMixer& m) {
    const auto dense = [&](const TensorRef& t) {
      return t.type == core::GgmlType::kQ5_K || t.type == core::GgmlType::kQ6_K
                 ? CopyAsQ8_0(t)
                 : Copy(t);
    };
    return {Copy(m.norm), dense(m.down), dense(m.up), CopyF32(m.inject)};
  }

  DeviceLayer Layer(const LayerWeights& l) {
    DeviceLayer d;
    d.linear = l.linear;
    d.hc_attn = Mixer(l.hc_attn);
    d.hc_ffn = Mixer(l.hc_ffn);
    // Projections of one input are stacked into one Q8_0 GEMV where the
    // quantization allows; otherwise they stay separate.
    const auto stackable = [](std::initializer_list<const TensorRef*> parts) {
      for (const TensorRef* t : parts) {
        if (t->empty() || t->type != core::GgmlType::kQ8_0 ||
            t->cols != (*parts.begin())->cols) {
          return false;
        }
      }
      return true;
    };
    if (l.linear && stackable({&l.ssm_qkv, &l.ssm_gate})) {
      d.ssm_in = Stack({&l.ssm_qkv, &l.ssm_gate});
    } else {
      d.ssm_qkv = Copy(l.ssm_qkv);
      d.ssm_gate = Copy(l.ssm_gate);
    }
    d.ssm_conv1d = Copy(l.ssm_conv1d);
    if (l.linear) {
      d.ssm_alpha_beta = Stack({&l.ssm_alpha, &l.ssm_beta}, true);
    }
    d.ssm_dt = Copy(l.ssm_dt);
    d.ssm_a = Copy(l.ssm_a);
    d.ssm_norm = Copy(l.ssm_norm);
    d.ssm_out = Copy(l.ssm_out);
    if (!l.linear && stackable({&l.attn_q, &l.attn_k, &l.attn_v})) {
      d.attn_qkv = Stack({&l.attn_q, &l.attn_k, &l.attn_v});
    } else {
      d.attn_q = Copy(l.attn_q);
      d.attn_k = Copy(l.attn_k);
      d.attn_v = Copy(l.attn_v);
    }
    d.attn_out = Copy(l.attn_out);
    d.attn_q_norm = Copy(l.attn_q_norm);
    d.attn_k_norm = Copy(l.attn_k_norm);
    d.indexer_q = Copy(l.indexer_q);
    d.indexer_k = Copy(l.indexer_k);
    d.indexer_q_norm = Copy(l.indexer_q_norm);
    d.indexer_k_norm = Copy(l.indexer_k_norm);
    d.ple_key = Copy(l.ple_key);
    d.ple_value = Copy(l.ple_value);
    d.ple_norm_key = Copy(l.ple_norm_key);
    d.ple_norm_query = Copy(l.ple_norm_query);
    d.ple_norm_conv = Copy(l.ple_norm_conv);
    d.ple_conv1d = Widened(l.ple_conv1d);
    d.router = Stack({&l.router, &l.shexp_gate_inp});
    if (stream_layer && expert_slots > 0) {
      std::array<std::pair<TensorRef, void*>, 3> sources{
          std::pair{l.ffn_gate_exps, nullptr},
          {l.ffn_up_exps, nullptr},
          {l.ffn_down_exps, nullptr}};
      d.ffn_gate_exps = Pool(l.ffn_gate_exps, &sources[0].second);
      d.ffn_up_exps = Pool(l.ffn_up_exps, &sources[1].second);
      d.ffn_down_exps = Pool(l.ffn_down_exps, &sources[2].second);
      for (auto& source : sources)
        source.first.shard += shard_base;
      streamed.push_back(sources);
    } else {
      d.ffn_gate_exps = Projection(l.ffn_gate_exps);
      d.ffn_up_exps = Projection(l.ffn_up_exps);
      d.ffn_down_exps = Projection(l.ffn_down_exps);
    }
    d.shexp_gate = Projection(l.shexp_gate);
    d.shexp_up = Projection(l.shexp_up);
    d.shexp_down = Projection(l.shexp_down);
    d.nextn_enorm = Copy(l.nextn_enorm);
    d.nextn_hnorm = Copy(l.nextn_hnorm);
    SplitMtpProjection(l.nextn_eh_proj, d.nextn_fc_embedding,
                       d.nextn_fc_hidden);
    d.nextn_head = Mixer(l.nextn_head);
    return d;
  }

  Uploaded Model(const ModelWeights& w, const MtpWeights* mtp,
                 std::uint32_t trunk_shards) {
    Uploaded u;
    // Qwen4-35B-A3B: an IQ4_NL (or Q6_K) token embedding is re-encoded as
    // Q8_0 (IQ4_NL exactly); Q8_0 passes through unchanged.
    u.token_embd = CopyAsQ8_0(w.token_embd);
    u.output = w.output.data == w.token_embd.data ? u.token_embd
               : w.output.type == core::GgmlType::kQ6_K
                   ? CopyQ6KAsQ8(w.output)
                   : Copy(w.output);
    u.hc_head = Mixer(w.hc_head);
    u.layers.reserve(w.layers.size());
    stream_layer = true;
    for (const auto& l : w.layers) {
      u.layers.push_back(Layer(l));
      if (!ok) {
        return u;
      }
    }
    stream_layer = false;
    if (mtp != nullptr) {
      shard_base = trunk_shards;
      u.mtp = Layer(mtp->block);
    }
    return u;
  }
};

}  // namespace

DeviceModel::~DeviceModel() {
  expert_stream_.reset();
  for (auto file : stream_files_)
    platform::CloseFile(file);
  for (void* p : allocations_) {
    (void)hipFree(p);
  }
}

bool DeviceModel::SetDraftVocab(std::uint32_t prefix_rows,
                                std::vector<std::int32_t> specials,
                                std::string* error_msg) {
  const auto fail = [&](const std::string& message) {
    if (error_msg != nullptr)
      *error_msg = message;
    return false;
  };
  if (output_.empty() || output_.rows == 0 || output_bytes_ % output_.rows != 0)
    return fail("draft vocabulary needs a row-addressable output head");
  if (prefix_rows == 0 || prefix_rows >= output_.rows)
    return fail("draft vocabulary prefix must leave rows out");
  for (const auto id : specials) {
    if (id < static_cast<std::int32_t>(prefix_rows) ||
        static_cast<std::uint32_t>(id) >= output_.rows)
      return fail("draft special tokens must lie above the prefix");
  }
  // The prefix is the head's own leading rows: no copy.
  draft_output_ = output_;
  draft_output_.rows = prefix_rows;
  draft_specials_ = std::move(specials);
  return true;
}

void WidenBF16(const std::uint16_t* src, float* dst,
               std::size_t count) noexcept {
  for (std::size_t i = 0; i < count; ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

std::unique_ptr<DeviceModel> DeviceModel::Upload(
    const ModelWeights& w, const core::GgufReader& reader,
    const MtpWeights* mtp, const core::GgufReader* mtp_reader,
    std::string* error_msg, std::uint32_t expert_slots) {
  // Qwen4-35B-A3B: Q6_K token embedding, dense and routed tensors are
  // re-encoded as Q8_0 on upload (CopyAsQ8_0, Projection). Only streamed
  // experts (expert_slots > 0) still need a kernel format.
  const auto supported = [&](const TensorRef& t) {
    if (t.type != core::GgmlType::kQ6_K || expert_slots == 0)
      return true;
    if (error_msg != nullptr)
      *error_msg = "unsupported HIP tensor format Q6_K: " + std::string(t.name);
    return false;
  };
  const auto layer_supported = [&](const LayerWeights& l) {
    return supported(l.ffn_gate_exps) && supported(l.ffn_up_exps) &&
           supported(l.ffn_down_exps);
  };
  // A Q6_K output head is requantized on upload (CopyQ6KAsQ8).
  if (!supported(w.token_embd) ||
      (w.output.type != core::GgmlType::kQ6_K && !supported(w.output)) ||
      !std::all_of(w.layers.begin(), w.layers.end(), layer_supported) ||
      (mtp != nullptr && !layer_supported(mtp->block))) {
    return nullptr;
  }
  std::unique_ptr<DeviceModel> m(new DeviceModel());
  m->config_ = w.config;
  const auto regions = reader.GetMappedRegions();
  std::vector<core::GgufMappedRegion> shards(regions.begin(), regions.end());
  const auto shard_count = static_cast<std::uint32_t>(shards.size());
  if (mtp != nullptr) {
    if (mtp_reader == nullptr) {
      if (error_msg)
        *error_msg = "MTP weights require their bound reader";
      return nullptr;
    }
    const auto extra = mtp_reader->GetMappedRegions();
    shards.insert(shards.end(), extra.begin(), extra.end());
  }
  auto stager = hip::WeightUpload::Create(shards, error_msg);
  if (!stager) {
    return nullptr;
  }
  // Measure first: the placement is decided once, from the bytes this walk
  // will request of the device heap.
  std::uint64_t measured = 0;
  {
    std::vector<Conversion> conversions;
    std::vector<void*> allocations;
    std::size_t bytes = 0;
    std::size_t max_half_cols = 1;
    std::size_t max_q8_cols = 32;
    Uploader measure{*stager, nullptr,       conversions, allocations,
                     bytes,   max_half_cols, max_q8_cols, error_msg};
    measure.expert_slots = expert_slots;
    (void)measure.Model(w, mtp, shard_count);
    if (!measure.ok) {
      return nullptr;
    }
    measured = measure.requested;
  }
  const hip::WeightAllocator weights(measured);
  std::vector<Conversion> conversions;
  Uploader up{*stager,   &weights,          conversions,     m->allocations_,
              m->bytes_, m->max_half_cols_, m->max_q8_cols_, error_msg};
  up.expert_slots = expert_slots;
  Uploaded uploaded = up.Model(w, mtp, shard_count);
  if (!up.ok || !stager->Finish(error_msg)) {
    return nullptr;
  }
  assert(up.requested == measured);
  m->token_embd_ = uploaded.token_embd;
  m->output_ = uploaded.output;
  m->output_bytes_ =
      uploaded.output.type == w.output.type
          ? w.output.SizeBytes()
          : std::size_t{uploaded.output.rows} * (uploaded.output.cols / 32) *
                sizeof(quant::block_q8_0);
  m->hc_head_ = uploaded.hc_head;
  m->layers_ = std::move(uploaded.layers);
  m->mtp_ = uploaded.mtp;
  m->has_mtp_ = mtp != nullptr;
  for (const auto& c : conversions) {
    if (c.expand_q8) {
      ExpandQ8_0(c.source, static_cast<float*>(c.destination), c.count,
                 nullptr);
    } else {
      NarrowActivations(static_cast<const float*>(c.source), c.destination,
                        false, c.count, nullptr);
    }
  }
  const auto status = hipDeviceSynchronize();
  if (status != hipSuccess) {
    if (error_msg != nullptr) {
      *error_msg =
          "weight conversion failed: " + std::string(hipGetErrorString(status));
    }
    return nullptr;
  }
  // Every weight is on the device: release the upload's pinned read buffers
  // (16 x 16 MiB) before the expert stream pins its own staging.
  if (!EagerStaging())
    stager.reset();
  if (expert_slots > 0) {
    // One reopened handle per shard serves the concurrent expert reads.
    for (const auto& shard : shards) {
      bool direct = false;
      auto file = platform::ReopenRandomReadFile(shard.file_descriptor, direct);
      if (platform::FileValid(file) && direct) {
        // Aligned direct reads are not implemented for expert slices.
        platform::CloseFile(file);
        file = platform::kInvalidFile;
      }
      if (!platform::FileValid(file))
        file = platform::DuplicateFile(shard.file_descriptor);
      if (!platform::FileValid(file)) {
        if (error_msg != nullptr)
          *error_msg = "cannot open a model shard for expert streaming";
        return nullptr;
      }
      m->stream_files_.push_back(file);
    }
    std::vector<ExpertStream::Layer> layers;
    for (const auto& sources : up.streamed) {
      ExpertStream::Layer layer;
      for (std::size_t i = 0; i < 3; ++i) {
        const auto& [tensor, pool] = sources[i];
        layer.tensors[i] = {m->stream_files_[tensor.shard], tensor.file_offset,
                            tensor.SizeBytes() / tensor.experts, pool};
      }
      layers.push_back(layer);
    }
    // A verification batch routes at most kMaxStreamRows rows per layer.
    constexpr std::uint32_t kMaxStreamRows = 8;
    // Concurrent shard readers; NVMe drives keep more requests in flight.
    std::uint32_t readers = 8;
    if (const char* env = std::getenv("GUFO_FLASH_NEXT_EXPERT_READERS"))
      readers = std::clamp<std::uint32_t>(
          static_cast<std::uint32_t>(std::strtoul(env, nullptr, 10)), 1, 64);
    m->expert_stream_ = ExpertStream::Create(
        std::move(layers), w.config.num_experts, expert_slots,
        std::min(expert_slots, kMaxStreamRows * w.config.num_experts_used),
        readers, error_msg);
    if (!m->expert_stream_)
      return nullptr;
  }
  for (const auto& c : conversions) {
    std::erase(m->allocations_, c.source);
    (void)hipFree(c.source);
    m->bytes_ -= c.source_bytes + kTailMargin;
  }
  return m;
}

}  // namespace gufo::models::qwen4_35b_a3b::rocm
