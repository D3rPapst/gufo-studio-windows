// The output-head LoRA (src/families/qwen/qwen4exp_engine/output_lora.hpp):
// tensor names, shapes, types, metadata, scale and options, and the float64
// reference the HIP kernel is checked against. Fork (gufo-studio-windows),
// KI-unterstützt (Claude Code).
//
// Optional argument: a real adapter GGUF (e.g. LPFchan's Multilingual-Fix,
// rank 37) to check that it parses against the Qwen4-35B-A3B head
// [248320 x 2048].

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/families/qwen/qwen4exp_engine/output_lora.hpp"
#include "tests/fixtures/gguf_builder.hpp"

namespace qfn = gufo::models::qwen4exp;
using gufo::core::GgmlType;
using gufo::core::GgufReader;
using gufo::test_fixture::GgufBuilder;

namespace {

int failures = 0;

void Check(bool condition, const char* what, int line) {
  if (!condition) {
    std::fprintf(stderr, "FAIL line %d: %s\n", line, what);
    ++failures;
  }
}
#define CHECK(x) Check((x), #x, __LINE__)

bool Contains(const std::string& text, std::string_view part) {
  return text.find(part) != std::string::npos;
}

// Exactly representable F16 values and their bit patterns.
constexpr float kValues[] = {1.0F, 0.5F, -1.0F, 2.0F, 0.25F, -0.5F, 1.5F, -2.0F};
constexpr std::uint16_t kBits[] = {0x3C00, 0x3800, 0xBC00, 0x4000,
                                   0x3400, 0xB800, 0x3E00, 0xC000};

struct TensorSpec {
  std::string name;
  std::vector<std::uint64_t> dims;
  GgmlType type{GgmlType::kF16};
  std::size_t seed{0};
};

struct Built {
  std::vector<std::uint8_t> bytes;
  std::unique_ptr<GgufReader> reader;
};

struct Meta {
  bool alpha{true};
  float alpha_value{6.0F};
  std::string general_type{"adapter"};
  std::string adapter_type{"lora"};
  std::string architecture{"qwen4exp"};
};

std::size_t Elements(const TensorSpec& t) {
  std::size_t n = 1;
  for (auto d : t.dims)
    n *= d;
  return n;
}

// Tensor element e of a spec: kValues[(seed + e * 3) % 8].
std::size_t Pattern(const TensorSpec& t, std::size_t e) {
  return (t.seed + e * 3) % 8;
}

Built Build(const std::vector<TensorSpec>& tensors, const Meta& meta = {}) {
  GgufBuilder builder;
  if (!meta.general_type.empty())
    builder.AddMetadataString("general.type", meta.general_type);
  if (!meta.adapter_type.empty())
    builder.AddMetadataString("adapter.type", meta.adapter_type);
  if (!meta.architecture.empty())
    builder.AddMetadataString("general.architecture", meta.architecture);
  if (meta.alpha)
    builder.AddMetadataFloat32("adapter.lora.alpha", meta.alpha_value);
  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    builder.AddTensor(t.name, t.dims, t.type, offset);
    const std::size_t bytes =
        Elements(t) * (t.type == GgmlType::kF32 ? 4 : 2);
    offset += (bytes + 31) / 32 * 32;
  }
  Built built;
  built.bytes = builder.Build();
  // Fill the payload through the tensor offsets the reader reports.
  {
    auto probe = GgufReader::OpenMemory(built.bytes.data(), built.bytes.size());
    if (!probe)
      return built;
    for (const auto& t : tensors) {
      const auto* info = probe->FindTensor(t.name);
      auto* data = built.bytes.data() +
                   (static_cast<const std::uint8_t*>(info->data) -
                    built.bytes.data());
      for (std::size_t e = 0; e < Elements(t); ++e) {
        if (t.type == GgmlType::kF32) {
          const float v = kValues[Pattern(t, e)];
          std::memcpy(data + e * 4, &v, 4);
        } else {
          const std::uint16_t v = kBits[Pattern(t, e)];
          std::memcpy(data + e * 2, &v, 2);
        }
      }
    }
  }
  built.reader = GgufReader::OpenMemory(built.bytes.data(), built.bytes.size());
  return built;
}

constexpr std::uint32_t kHidden = 8;
constexpr std::uint32_t kVocab = 5;
constexpr std::uint32_t kRank = 3;

std::vector<TensorSpec> Valid() {
  return {{"output.weight.lora_a", {kHidden, kRank}, GgmlType::kF16, 1},
          {"output.weight.lora_b", {kRank, kVocab}, GgmlType::kF16, 4}};
}

std::string ParseError(const std::vector<TensorSpec>& tensors,
                       const Meta& meta = {}, float scale = 1.0F) {
  auto built = Build(tensors, meta);
  if (!built.reader)
    return "reader failed";
  qfn::OutputLora lora;
  std::string error;
  if (qfn::ParseOutputLora(*built.reader, kHidden, kVocab, scale, &lora,
                           &error))
    return {};
  return error;
}

void TestValidAndReference() {
  const auto tensors = Valid();
  auto built = Build(tensors);
  CHECK(built.reader != nullptr);
  qfn::OutputLora lora;
  std::string error;
  CHECK(qfn::ParseOutputLora(*built.reader, kHidden, kVocab, 0.5F, &lora,
                             &error));
  CHECK(error.empty());
  CHECK(lora.rank == kRank && lora.hidden == kHidden && lora.vocab == kVocab);
  CHECK(lora.alpha == 6.0F);
  CHECK(lora.user_scale == 0.5F);
  // 0.5 * alpha 6 / rank 3.
  CHECK(lora.scale == 1.0F);
  CHECK(lora.a.size() == kHidden * kRank && lora.b.size() == kVocab * kRank);
  CHECK(lora.a[0] == kBits[Pattern(tensors[0], 0)]);
  CHECK(lora.b[kVocab * kRank - 1] ==
        kBits[Pattern(tensors[1], kVocab * kRank - 1)]);
  CHECK(Contains(lora.Identity(), "output:memory:rank=3:scale=1"));

  // logits += scale * B (A x), in the GGUF layouts A [rank][hidden] and
  // B [vocab][rank], against a hand-written double loop.
  constexpr std::uint32_t kRows = 2;
  std::vector<float> x(kRows * kHidden);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = 0.125F * static_cast<float>(static_cast<int>(i % 7) - 3);
  std::vector<float> logits(kRows * kVocab);
  for (std::size_t i = 0; i < logits.size(); ++i)
    logits[i] = 0.25F * static_cast<float>(i);
  const auto base = logits;
  qfn::ApplyOutputLoraReference(lora, x.data(), logits.data(), kRows);
  for (std::uint32_t r = 0; r < kRows; ++r) {
    double t[kRank];
    for (std::uint32_t k = 0; k < kRank; ++k) {
      t[k] = 0;
      for (std::uint32_t i = 0; i < kHidden; ++i)
        t[k] += double{kValues[Pattern(tensors[0], k * kHidden + i)]} *
                x[r * kHidden + i];
    }
    for (std::uint32_t v = 0; v < kVocab; ++v) {
      double sum = 0;
      for (std::uint32_t k = 0; k < kRank; ++k)
        sum += double{kValues[Pattern(tensors[1], v * kRank + k)]} * t[k];
      const double want = base[r * kVocab + v] + sum;
      CHECK(std::fabs(logits[r * kVocab + v] - want) < 1e-5);
    }
  }
  // Rows are independent: one row alone gives the same values.
  std::vector<float> one(base.begin() + kVocab, base.end());
  qfn::ApplyOutputLoraReference(lora, x.data() + kHidden, one.data(), 1);
  for (std::uint32_t v = 0; v < kVocab; ++v)
    CHECK(one[v] == logits[kVocab + v]);
}

void TestAlphaDefault() {
  Meta meta;
  meta.alpha = false;
  auto built = Build(Valid(), meta);
  qfn::OutputLora lora;
  std::string error;
  CHECK(qfn::ParseOutputLora(*built.reader, kHidden, kVocab, 0.75F, &lora,
                             &error));
  CHECK(lora.alpha == static_cast<float>(kRank));
  CHECK(lora.scale == 0.75F);
  meta.alpha = true;
  meta.alpha_value = -1.0F;
  CHECK(Contains(ParseError(Valid(), meta), "adapter.lora.alpha"));
  meta.alpha_value = NAN;
  CHECK(Contains(ParseError(Valid(), meta), "adapter.lora.alpha"));
}

void TestShapes() {
  auto t = Valid();
  t[0].dims = {kHidden + 1, kRank};  // wrong hidden size
  CHECK(Contains(ParseError(t), "output.weight.lora_a has shape [9, 3]"));
  t = Valid();
  t[0].dims = {kRank, kHidden};  // transposed A
  CHECK(Contains(ParseError(t), "output.weight.lora_a has shape [3, 8]"));
  t = Valid();
  t[1].dims = {kVocab, kRank};  // transposed B
  CHECK(Contains(ParseError(t), "output.weight.lora_b has shape [5, 3]"));
  t = Valid();
  t[1].dims = {kRank, kVocab + 1};  // another vocabulary
  CHECK(Contains(ParseError(t), "expected [3, 5]"));
  t = Valid();
  t[1].dims = {kRank + 1, kVocab};  // ranks differ
  CHECK(Contains(ParseError(t), "output.weight.lora_b has shape [4, 5]"));
  t = Valid();
  t[0].dims = {kHidden, qfn::kMaxOutputLoraRank + 1};
  t[1].dims = {qfn::kMaxOutputLoraRank + 1, kVocab};
  CHECK(Contains(ParseError(t), "1 <= r <= 64"));
  t = Valid();
  t[0].dims = {kHidden, kRank, 1};
  CHECK(Contains(ParseError(t), "expected two dimensions"));
}

void TestTensorsAndTypes() {
  auto t = Valid();
  t[1].type = GgmlType::kF32;
  CHECK(Contains(ParseError(t), "output.weight.lora_b is F32, expected F16"));
  t = Valid();
  t.pop_back();
  CHECK(Contains(ParseError(t), "needs both"));
  t = Valid();
  t.push_back({"blk.0.attn_output.weight.lora_a", {kHidden, kRank},
               GgmlType::kF16, 2});
  CHECK(Contains(ParseError(t), "tensor blk.0.attn_output.weight.lora_a is "
                                "not an output-head factor"));
  t = Valid();
  t.push_back({"token_embd.weight.lora_a", {kHidden, kRank}, GgmlType::kF16, 2});
  CHECK(Contains(ParseError(t), "token_embd.weight.lora_a"));
  // The built-in MTP block's head is not the trunk head.
  t = Valid();
  t[0].name = "blk.40.nextn.shared_head_head.weight.lora_a";
  CHECK(Contains(ParseError(t), "blk.40.nextn.shared_head_head.weight.lora_a"));
}

void TestMetadata() {
  Meta meta;
  meta.general_type = "model";
  CHECK(Contains(ParseError(Valid(), meta), "general.type is 'model'"));
  meta = {};
  meta.adapter_type = "control_vector";
  CHECK(Contains(ParseError(Valid(), meta), "adapter.type is 'control_vector'"));
  meta = {};
  meta.architecture = "qwen3moe";
  CHECK(Contains(ParseError(Valid(), meta), "architecture 'qwen3moe'"));
  // Absent keys are accepted.
  meta.general_type.clear();
  meta.adapter_type.clear();
  meta.architecture.clear();
  CHECK(ParseError(Valid(), meta).empty());
  CHECK(Contains(ParseError(Valid(), {}, INFINITY), "scale must be finite"));
}

void TestOptions() {
  std::string path = "x";
  float scale = 0;
  std::string error;
  gufo::ext::ParsedOptions options;
  CHECK(qfn::OutputLoraFromOptions(options, &path, &scale, &error));
  CHECK(path.empty() && scale == 1.0F);
  options.emplace("--output-lora-scale", 0.5);
  CHECK(!qfn::OutputLoraFromOptions(options, &path, &scale, &error));
  CHECK(Contains(error, "--output-lora-scale needs --output-lora"));
  options.emplace("--output-lora", std::string("D:/a/fix.gguf"));
  error.clear();
  CHECK(qfn::OutputLoraFromOptions(options, &path, &scale, &error));
  CHECK(path == "D:/a/fix.gguf" && scale == 0.5F);
  options["--output-lora-scale"] = 0.0;
  CHECK(qfn::OutputLoraFromOptions(options, &path, &scale, &error));
  CHECK(path.empty());  // scale 0: the stock head, nothing loaded
  options["--output-lora-scale"] = 20.0;
  CHECK(!qfn::OutputLoraFromOptions(options, &path, &scale, &error));
  CHECK(Contains(error, "between -16 and 16"));
  options.erase("--output-lora-scale");
  CHECK(qfn::OutputLoraFromOptions(options, &path, &scale, &error));
  CHECK(path == "D:/a/fix.gguf" && scale == 1.0F);
}

void TestRealFile(const char* path) {
  qfn::OutputLora lora;
  std::string error;
  const bool ok = qfn::LoadOutputLora(path, 2048, 248320, 1.0F, &lora, &error);
  if (!ok)
    std::fprintf(stderr, "%s\n", error.c_str());
  CHECK(ok);
  CHECK(lora.rank == 37 && lora.alpha == 37.0F && lora.scale == 1.0F);
  CHECK(lora.fingerprint.size() == 64);
  std::printf("real adapter: rank %u alpha %g scale %g identity %s\n",
              lora.rank, static_cast<double>(lora.alpha),
              static_cast<double>(lora.scale), lora.Identity().c_str());
  // The same file against a head of another size is refused.
  CHECK(!qfn::LoadOutputLora(path, 2560, 248320, 1.0F, &lora, &error));
  CHECK(Contains(error, "output.weight.lora_a has shape [2048, 37]"));
  CHECK(!qfn::LoadOutputLora(path, 2048, 151936, 1.0F, &lora, &error));
  CHECK(Contains(error, "output.weight.lora_b has shape [37, 248320]"));
}

}  // namespace

int main(int argc, char** argv) {
  TestValidAndReference();
  TestAlphaDefault();
  TestShapes();
  TestTensorsAndTypes();
  TestMetadata();
  TestOptions();
  if (argc > 1)
    TestRealFile(argv[1]);
  if (failures != 0) {
    std::fprintf(stderr, "%d check(s) failed\n", failures);
    return 1;
  }
  std::printf("output_lora_test: ok\n");
  return 0;
}
