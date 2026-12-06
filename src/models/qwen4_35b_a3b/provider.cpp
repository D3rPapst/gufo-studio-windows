#include <gufo/ext/generated/qwen4_35b_a3b_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "src/models/qwen4_35b_a3b/probe.hpp"
#include "src/models/qwen4_35b_a3b/runner.hpp"

namespace gufo::models::qwen4_35b_a3b {

#if defined(ENGINE_ENABLE_HIP)
int RunQwen4Benchmark(
    const ext::TextBenchOptions& opt,
    const std::shared_ptr<const core::GgufReader>& reader,
    std::chrono::steady_clock::time_point model_load_start);

int RunQwen4Prompt(const ext::TextPromptOptions& opt,
                       const core::GgufReader& reader,
                       std::chrono::steady_clock::time_point model_load_start);

int RunQwen4Chat(const ext::TextPromptOptions& opt,
                     const core::GgufReader& reader,
                     std::chrono::steady_clock::time_point model_load_start);
#endif

}  // namespace gufo::models::qwen4_35b_a3b

void qwen4_35b_a3b_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_qwen4_35b_a3b::
                           kProvider_qwen4_35b_a3b_q4);
#if defined(ENGINE_ENABLE_HIP)
  registry.AddTextProvider({
      .id = "qwen4-35b-a3b-q4",
      .probe = &gufo::models::qwen4_35b_a3b::ProbeQwen4,
      .probe_gguf = &gufo::models::qwen4_35b_a3b::ProbeQwen4Gguf,
      .create = &gufo::models::qwen4_35b_a3b::CreateQwen4TextRunner,
      .bench_driver = &gufo::models::qwen4_35b_a3b::RunQwen4Benchmark,
      .prompt_driver = &gufo::models::qwen4_35b_a3b::RunQwen4Prompt,
      .chat_driver = &gufo::models::qwen4_35b_a3b::RunQwen4Chat,
      .sampling_defaults = &gufo::models::qwen4_35b_a3b::Qwen4SamplingDefaults,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 7,
                                .min_draft_tokens = 1}},
  });
#endif
}
