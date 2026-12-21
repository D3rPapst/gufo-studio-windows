#include "src/models/fish_drama3/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/fish_drama3/audio.hpp"
#include "src/models/fish_drama3/prompt.hpp"
#include "src/models/fish_drama3/sampling.hpp"

namespace {

namespace drama3 = gufo::models::fish_drama3;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL fish_drama3_config_test: " << message << "\n";
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

}  // namespace

namespace {

void CheckResampler() {
  // Reference values from torchaudio 2.9.1 transforms.Resample(24000, 44100)
  // on 0.5 sin(1 kHz) + 0.3 sin(7 kHz + 0.3), 240 samples; every 20th output.
  constexpr double kPi = 3.14159265358979323846;
  std::vector<float> x(240);
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double t = static_cast<double>(i) / 24000.0;
    x[i] = static_cast<float>(0.5 * std::sin(2.0 * kPi * 1000.0 * t) +
                              0.3 * std::sin(2.0 * kPi * 7000.0 * t + 0.3));
  }
  const float expected[] = {
      0.090677962F, 0.43990675F, -0.094470188F, 0.25361252F, -0.76053751F, 0.35343173F,
      -0.32221088F, 0.7430402F, -0.25791639F, 0.040832229F, -0.39865246F, -0.095017046F,
      0.41282061F, -0.030835588F, 0.42063013F, -0.73319483F, 0.24736938F, -0.45391196F,
      0.70727402F, -0.10960651F, 0.13936177F, -0.36759338F, -0.24995291F};
  const auto y = drama3::ResampleLikeTorchaudio(x, 24000, 44100);
  Check(y.size() == 441, "24 kHz -> 44.1 kHz length like torchaudio");
  double worst = 0.0;
  for (std::size_t k = 0; k < sizeof(expected) / sizeof(expected[0]); ++k) {
    worst = std::max(worst, std::fabs(static_cast<double>(y[k * 20] - expected[k])));
  }
  Check(worst < 2e-5, "24 kHz -> 44.1 kHz matches torchaudio (max error " +
                          std::to_string(worst) + ")");
  // Anti-aliasing: a 15 kHz tone at 44.1 kHz resampled to 24 kHz (Nyquist
  // 12 kHz) must be removed; linear interpolation would fold it to 9 kHz.
  std::vector<float> high(44100);
  for (std::size_t i = 0; i < high.size(); ++i) {
    high[i] = static_cast<float>(std::sin(2.0 * kPi * 15000.0 * static_cast<double>(i) / 44100.0));
  }
  const auto low = drama3::ResampleLikeTorchaudio(high, 44100, 24000);
  double energy = 0.0;
  std::size_t count = 0;
  for (std::size_t i = 1000; i + 1000 < low.size(); ++i, ++count) {
    energy += static_cast<double>(low[i]) * static_cast<double>(low[i]);
  }
  const double rms = std::sqrt(energy / static_cast<double>(count));
  Check(rms < 0.01, "15 kHz tone above the new Nyquist is filtered (rms " +
                        std::to_string(rms) + ")");
  Check(drama3::ResampleLikeTorchaudio(x, 44100, 44100).size() == x.size(),
        "same rate copies");
}

void CheckSamplingDefaults() {
  // No sampling fields in the request: the core's fill-in values become the
  // fish-speech defaults (sampling.py, 0f8a12e8).
  gufo::ext::TtsSamplingOptions none;
  auto d = drama3::ResolveDrama3Sampling(none);
  Check(d.temperature == 0.7F && d.top_k == 30 && d.top_p == 0.7F,
        "defaults 0.7 / 30 / 0.7 when the client sends none");
  gufo::ext::TtsSamplingOptions mine;
  mine.temperature = 0.5F;
  mine.top_k = 10;
  mine.top_p = 0.9F;
  d = drama3::ResolveDrama3Sampling(mine);
  Check(d.temperature == 0.5F && d.top_k == 10 && d.top_p == 0.9F,
        "explicit values pass through");
  gufo::ext::TtsSamplingOptions partial;
  partial.top_p = 0.95F;
  d = drama3::ResolveDrama3Sampling(partial);
  Check(d.temperature == 0.7F && d.top_k == 30 && d.top_p == 0.95F,
        "only the given field changes");
  gufo::ext::TtsSamplingOptions greedy;
  greedy.sample = false;
  d = drama3::ResolveDrama3Sampling(greedy);
  Check(d.temperature == 0.0F, "sample=false is greedy");
}

}  // namespace

int main() {
  const auto cfg = drama3::ParseModelConfig(R"({
    "model_type": "fish_omni",
    "speech_template_version": "reference-bracket-v1",
    "eos_token_id": 248046,
    "pad_token_id": 248044,
    "audio_pad_token_id": 248076,
    "semantic_start_token_id": 248099,
    "semantic_end_token_id": 252194,
    "text_config": {
      "model_type": "fish_omni_text",
      "vocab_size": 252288,
      "hidden_size": 2048,
      "num_hidden_layers": 40,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 256,
      "rms_norm_eps": 1e-6,
      "layernorm_zero_centered_gamma": true,
      "linear_num_key_heads": 16,
      "linear_num_value_heads": 32,
      "linear_key_head_dim": 128,
      "linear_value_head_dim": 128,
      "linear_conv_kernel_dim": 4,
      "moe_intermediate_size": 512,
      "shared_expert_intermediate_size": 512,
      "num_experts": 256,
      "num_experts_per_tok": 8,
      "rope_parameters": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000000.0
      }
    },
    "audio_decoder_config": {
      "model_type": "fish_qwen3_audio_decoder",
      "decoder_type": "codebook_mtp_shared",
      "vocab_size": 4096,
      "dim": 2048,
      "shared_enrichment_layers": 4,
      "n_head": 16,
      "n_local_heads": 2,
      "head_dim": 256,
      "intermediate_size": 6144,
      "norm_eps": 1e-6,
      "rope_base": 10000000.0,
      "rotary_percent": 0.25,
      "rotary_interleaved": true,
      "layernorm_zero_centered_gamma": true,
      "attention_output_gate": true,
      "num_codebooks": 10
    }
  })");

  Check(cfg.has_value(), "valid Fish Drama-3 configuration parses");
  Check(drama3::IsSupportedModelConfig(*cfg),
        "valid Fish Drama-3 configuration is supported");
  Check(cfg->backbone.num_hidden_layers == 40 &&
            cfg->backbone.num_experts == 256 &&
            cfg->backbone.num_experts_per_tok == 8,
        "MoE backbone dimensions are preserved");
  Check(cfg->tower.shared_layers == 4 && cfg->tower.residual_layers == 9 &&
            cfg->tower.codebook_size == 4096,
        "audio tower dimensions are preserved");
  Check(cfg->codec.sample_rate == 44100 && cfg->codec.frame_length == 2048,
        "44.1 kHz Fish DAC codec defaults are set");
  Check(!drama3::ParseModelConfig("{").has_value(),
        "malformed JSON fails closed");

  const auto wrong_type = drama3::ParseModelConfig(R"({
    "model_type": "qwen3_tts"
  })");
  Check(!wrong_type.has_value() || !drama3::IsSupportedModelConfig(*wrong_type),
        "non-Drama3 model_type is rejected");

  drama3::ValidateDrama3Text("Hello world.", "test");

  drama3::FishDacCodes codes;
  codes.codebooks = 10;
  codes.frames = 2;
  codes.codes.assign(20, 0);
  drama3::ValidateDrama3Codes(codes, cfg->codec.semantic_codebook_size);

  bool threw_on_bad_code = false;
  codes.codes[0] = 5000;
  try {
    drama3::ValidateDrama3Codes(codes, cfg->codec.semantic_codebook_size);
  } catch (const std::exception&) {
    threw_on_bad_code = true;
  }
  Check(threw_on_bad_code, "out-of-range semantic codebook entry is rejected");

  CheckSamplingDefaults();
  CheckResampler();

  std::cout << "PASS fish_drama3_config_test\n";
  return 0;
}
