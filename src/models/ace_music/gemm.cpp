// Written with AI assistance (Claude Code). Derived from ace_step/gemm.cpp.
#include "src/models/ace_music/gemm.hpp"

#include "src/models/ace_music/kernels.hpp"

#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <map>
#include <tuple>
#include <utility>

namespace gufo::models::ace_music {
namespace {

constexpr std::size_t kWorkspaceBytes = 32U << 20U;
constexpr int kCandidates = 16;

bool Fail(std::string* error, const std::string& operation, int status) {
  if (error != nullptr)
    *error = "ACE Music hipBLASLt " + operation +
             " failed: " + std::to_string(status);
  return false;
}

hipDataType Type(Elem e) {
  switch (e) {
    case Elem::kBf16: return HIP_R_16BF;
    case Elem::kF16: return HIP_R_16F;
    default: return HIP_R_32F;
  }
}

std::size_t Size(Elem e) { return e == Elem::kF32 ? 4 : 2; }

struct Plan {
  hipblasLtMatmulDesc_t op{};
  hipblasLtMatrixLayout_t weight{}, input{}, output{};
  hipblasLtMatmulAlgo_t algo{};
  ~Plan() {
    if (output != nullptr) (void)hipblasLtMatrixLayoutDestroy(output);
    if (input != nullptr) (void)hipblasLtMatrixLayoutDestroy(input);
    if (weight != nullptr) (void)hipblasLtMatrixLayoutDestroy(weight);
    if (op != nullptr) (void)hipblasLtMatmulDescDestroy(op);
  }
};

using Key = std::tuple<int, int, int, bool, int, int, int>;

}  // namespace

struct Gemm::Impl {
  ~Impl() {
    plans.clear();
    if (workspace != nullptr) (void)hipFree(workspace);
    for (hipEvent_t event : events)
      if (event != nullptr) (void)hipEventDestroy(event);
    if (handle != nullptr) (void)hipblasLtDestroy(handle);
  }
  bool Launch(Plan& plan, const hipblasLtMatmulAlgo_t& algo, const void* w,
              const void* bias, const void* in, void* out) {
    if (bias != nullptr) {
      last = hipblasLtMatmulDescSetAttribute(
          plan.op, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
      if (last != HIPBLAS_STATUS_SUCCESS) return false;
    }
    const float alpha = 1, beta = 0;
    last = hipblasLtMatmul(handle, plan.op, &alpha, w, plan.weight, in,
                           plan.input, &beta, out, plan.output, out,
                           plan.output, &algo, workspace, kWorkspaceBytes,
                           stream);
    return last == HIPBLAS_STATUS_SUCCESS;
  }
  Plan* Resolve(const void* w, const void* bias, const void* in, void* out,
                int tokens, int rows, int columns, Elem it, Elem ot, int ldo,
                std::string* error);

  hipblasLtHandle_t handle{};
  hipStream_t stream{};
  void* workspace{nullptr};
  hipEvent_t events[2]{};
  std::map<Key, std::unique_ptr<Plan>> plans;
  hipblasStatus_t last{HIPBLAS_STATUS_SUCCESS};
};

Plan* Gemm::Impl::Resolve(const void* w, const void* bias, const void* in,
                          void* out, int tokens, int rows, int columns,
                          Elem it, Elem ot, int ldo, std::string* error) {
  const Key key{tokens, rows, columns, bias != nullptr, static_cast<int>(it),
                static_cast<int>(ot), ldo};
  if (auto f = plans.find(key); f != plans.end()) return f->second.get();
  auto plan = std::make_unique<Plan>();
  hipblasStatus_t s =
      hipblasLtMatmulDescCreate(&plan->op, HIPBLAS_COMPUTE_32F, HIP_R_32F);
  const hipblasOperation_t transpose = HIPBLAS_OP_T;
  if (s == HIPBLAS_STATUS_SUCCESS)
    s = hipblasLtMatmulDescSetAttribute(plan->op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                        &transpose, sizeof(transpose));
  if (s == HIPBLAS_STATUS_SUCCESS && bias != nullptr) {
    const hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_BIAS;
    const hipDataType bias_type = Type(ot);
    s = hipblasLtMatmulDescSetAttribute(
        plan->op, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue));
    if (s == HIPBLAS_STATUS_SUCCESS)
      s = hipblasLtMatmulDescSetAttribute(
          plan->op, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type,
          sizeof(bias_type));
    if (s == HIPBLAS_STATUS_SUCCESS)
      s = hipblasLtMatmulDescSetAttribute(
          plan->op, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
  }
  if (s == HIPBLAS_STATUS_SUCCESS)
    s = hipblasLtMatrixLayoutCreate(&plan->weight, Type(it), columns, rows,
                                    columns);
  if (s == HIPBLAS_STATUS_SUCCESS)
    s = hipblasLtMatrixLayoutCreate(&plan->input, Type(it), columns, tokens,
                                    columns);
  if (s == HIPBLAS_STATUS_SUCCESS)
    s = hipblasLtMatrixLayoutCreate(&plan->output, Type(ot), rows, tokens,
                                    ldo > 0 ? ldo : rows);
  if (s != HIPBLAS_STATUS_SUCCESS) {
    Fail(error, "plan", s);
    return nullptr;
  }
  hipblasLtMatmulPreference_t pref{};
  std::array<hipblasLtMatmulHeuristicResult_t, kCandidates> cand{};
  int count = 0;
  s = hipblasLtMatmulPreferenceCreate(&pref);
  if (s == HIPBLAS_STATUS_SUCCESS) {
    const std::size_t limit = kWorkspaceBytes;
    s = hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &limit, sizeof(limit));
    if (s == HIPBLAS_STATUS_SUCCESS)
      s = hipblasLtMatmulAlgoGetHeuristic(handle, plan->op, plan->weight,
                                          plan->input, plan->output,
                                          plan->output, pref, kCandidates,
                                          cand.data(), &count);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
  }
  if (s != HIPBLAS_STATUS_SUCCESS || count <= 0) {
    Fail(error, "heuristic " + std::to_string(tokens) + "x" +
                    std::to_string(rows) + "x" + std::to_string(columns),
         s);
    return nullptr;
  }
  float best = -1;
  for (int c = 0; c < count || (best < 0 && c < 2 * count); ++c) {
    if (c == count) (void)hipStreamSynchronize(stream);
    const auto& cd = cand[c % count];
    if (cd.state != HIPBLAS_STATUS_SUCCESS ||
        cd.workspaceSize > kWorkspaceBytes)
      continue;
    if (!Launch(*plan, cd.algo, w, bias, in, out)) continue;
    (void)hipEventRecord(events[0], stream);
    bool ok = true;
    for (int run = 0; run < 2 && ok; ++run)
      ok = Launch(*plan, cd.algo, w, bias, in, out);
    (void)hipEventRecord(events[1], stream);
    float ms = 0;
    if (!ok || hipEventSynchronize(events[1]) != hipSuccess ||
        hipEventElapsedTime(&ms, events[0], events[1]) != hipSuccess)
      continue;
    if (best < 0 || ms < best) {
      best = ms;
      plan->algo = cd.algo;
    }
  }
  if (best < 0) {
    Fail(error, "tuning " + std::to_string(tokens) + "x" +
                    std::to_string(rows) + "x" + std::to_string(columns),
         static_cast<int>(last));
    return nullptr;
  }
  Plan* r = plan.get();
  plans.emplace(key, std::move(plan));
  return r;
}

Gemm::Gemm() : impl_(std::make_unique<Impl>()) {}
Gemm::~Gemm() = default;

bool Gemm::Init(hipStream_t stream, std::string* error) {
  impl_->stream = stream;
  if (const auto s = hipblasLtCreate(&impl_->handle); s != HIPBLAS_STATUS_SUCCESS)
    return Fail(error, "handle", s);
  if (hipMalloc(&impl_->workspace, kWorkspaceBytes) != hipSuccess)
    return Fail(error, "workspace", 0);
  for (hipEvent_t& e : impl_->events)
    if (hipEventCreate(&e) != hipSuccess) return Fail(error, "event", 0);
  return true;
}

bool Gemm::Run(const void* weight, const void* bias, const void* input,
               void* out, int tokens, int rows, int columns, Elem in_type,
               Elem out_type, std::string* error, int ldo) {
  if (tokens == 1 && ldo == 0 && in_type == Elem::kBf16 && out_type != Elem::kF16 &&
      columns % 8 == 0) {
    // One row: a bandwidth-bound GEMV (the language model's decode step).
    LaunchGemvBf16(static_cast<const std::uint16_t*>(weight), bias,
                   static_cast<const std::uint16_t*>(input), out, rows, columns,
                   out_type == Elem::kF32, impl_->stream);
    return true;
  }
  const std::size_t in_size = Size(in_type), out_size = Size(out_type);
  const std::size_t out_stride = ldo > 0 ? ldo : rows;
  for (int first = 0; first < tokens; first += kRowChunk) {
    const int count = std::min(kRowChunk, tokens - first);
    const auto* ci = static_cast<const char*>(input) +
                     static_cast<std::size_t>(first) * columns * in_size;
    auto* co = static_cast<char*>(out) +
               static_cast<std::size_t>(first) * out_stride * out_size;
    Plan* plan = impl_->Resolve(weight, bias, ci, co, count, rows, columns,
                                in_type, out_type, ldo, error);
    if (plan == nullptr) return false;
    if (!impl_->Launch(*plan, plan->algo, weight, bias, ci, co))
      return Fail(error, "matmul", static_cast<int>(impl_->last));
  }
  return true;
}

}  // namespace gufo::models::ace_music
