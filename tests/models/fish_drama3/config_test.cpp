#include "src/models/fish_drama3/config.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/models/fish_drama3/audio.hpp"
#include "src/models/fish_drama3/chunking.hpp"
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

std::string Join(const std::vector<std::string>& parts, const std::string& sep) {
  std::string out;
  for (std::size_t k = 0; k < parts.size(); ++k) {
    out += (k ? sep : std::string()) + parts[k];
  }
  return out;
}

bool EndsWith(const std::string& text, const std::string& tail) {
  return text.size() >= tail.size() &&
         text.compare(text.size() - tail.size(), tail.size(), tail) == 0;
}

std::string Repeat(const std::string& text, int n) {
  std::string out;
  for (int k = 0; k < n; ++k) {
    out += text;
  }
  return out;
}

// Cases of fish-speech tests/test_drama3_chunking.py (0f8a12e8).
void CheckChunking() {
  using drama3::SplitDrama3ByLength;
  Check(SplitDrama3ByLength("  Hello there.  ", 300) ==
            std::vector<std::string>{"  Hello there.  "},
        "short text is one unchanged chunk");
  Check(SplitDrama3ByLength(" \n ", 300).empty(), "blank text has no chunk");

  std::vector<std::string> sentences;
  for (int i = 0; i < 40; ++i) {
    sentences.push_back("Sentence number " + std::to_string(i) + " is here.");
  }
  const std::string text = Join(sentences, " ");
  auto chunks = SplitDrama3ByLength(text, 100);
  Check(chunks.size() > 1, "long text splits");
  for (const auto& c : chunks) {
    Check(c.size() <= 100 && EndsWith(c, "."), "chunks end at sentences: " + c);
  }
  Check(Join(chunks, " ") == text, "sentence chunks rejoin");

  const std::string zh = Repeat("\u4eca\u5929\u5929\u6c14\u5f88\u597d\uff0c\u6211\u4eec\u53bb\u516c\u56ed\u6563\u6b65\u3002", 20);
  chunks = SplitDrama3ByLength(zh, 100);
  for (const auto& c : chunks) {
    Check(c.size() <= 100 && EndsWith(c, "\u3002"), "CJK chunks end at \u3002");
  }
  Check(Join(chunks, "") == zh, "CJK chunks rejoin");

  std::vector<std::string> clause_parts(20, "\u8fd9\u662f\u4e00\u4e2a\u5f88\u957f\u7684\u5206\u53e5");
  const std::string clauses = Join(clause_parts, "\uff0c");
  chunks = SplitDrama3ByLength(clauses, 60);
  for (std::size_t k = 0; k + 1 < chunks.size(); ++k) {
    Check(EndsWith(chunks[k], "\uff0c"), "clause fallback");
  }
  Check(Join(chunks, "") == clauses, "clause chunks rejoin");

  std::vector<std::string> word_list(100, "word");
  const std::string words = Join(word_list, " ");
  chunks = SplitDrama3ByLength(words, 50);
  for (const auto& c : chunks) {
    Check(c.size() <= 50, "space fallback within 50 bytes");
  }
  Check(Join(chunks, " ") == words, "space chunks rejoin");

  const std::string unbroken = Repeat("\u5b57", 100);
  chunks = SplitDrama3ByLength(unbroken, 50);
  for (const auto& c : chunks) {
    Check(c.size() <= 50, "raw length fallback within 50 bytes");
  }
  Check(Join(chunks, "") == unbroken, "raw chunks rejoin");

  const std::string whisper = "<whisper>" + Repeat("secret words. ", 10) + "</whisper>";
  const std::string decimals = Repeat("Pi is 3.14159 roughly. ", 10) + whisper + " [laughing] done.";
  chunks = SplitDrama3ByLength(decimals, 60);
  bool has_whisper = false;
  bool has_laugh = false;
  for (const auto& c : chunks) {
    has_whisper = has_whisper || c == whisper;
    has_laugh = has_laugh || c.find("[laughing]") != std::string::npos;
    Check(!EndsWith(c, "3."), "decimals stay whole");
  }
  Check(has_whisper && whisper.size() > 60, "paired tag span stays whole");
  Check(has_laugh, "bracketed cue kept");

  const auto segments =
      drama3::ParseDrama3SpeakerSegments("intro <|speaker:1|>Hi<|speaker:2|> Yo");
  Check(segments.size() == 3 && segments[0] == std::pair<std::string, std::string>{"0", "intro "} &&
            segments[1] == std::pair<std::string, std::string>{"1", "Hi"} &&
            segments[2] == std::pair<std::string, std::string>{"2", " Yo"},
        "parse speaker segments");

  const auto four = drama3::SplitDrama3Text(
      "<|speaker:0|>A1<|speaker:1|>B1<|speaker:0|>A2<|speaker:2|>C1<|speaker:3|>D1", 300, 3);
  Check(four == std::vector<std::string>{
                    "<|speaker:0|> A1\n<|speaker:1|> B1\n<|speaker:0|> A2\n<|speaker:2|> C1",
                    "<|speaker:3|> D1"},
        "a new chunk starts at the fourth speaker");

  const std::string long_text = Repeat("This sentence is long enough. ", 10);
  const auto tagged = drama3::SplitDrama3Text("<|speaker:0|>" + long_text + "<|speaker:0|>Short.", 100);
  Check(tagged.size() > 2, "long tagged segment is cut");
  for (const auto& c : tagged) {
    std::size_t start = 0;
    while (start <= c.size()) {
      const std::size_t end = c.find('\n', start);
      const std::string line = c.substr(start, end == std::string::npos ? std::string::npos : end - start);
      Check(line.rfind("<|speaker:0|> ", 0) == 0, "each piece keeps its tag");
      if (end == std::string::npos) {
        break;
      }
      start = end + 1;
    }
  }
  Check(EndsWith(tagged.back(), "Short."), "last tagged chunk");
  Check(drama3::SplitDrama3Text("Hello.") == std::vector<std::string>{"Hello."}, "untagged short");
  Check(drama3::SplitDrama3Text("  ").empty(), "blank untagged");
  // German long text: about 300-byte chunks at sentence ends.
  const std::string german = Repeat("Der Wind wehte \u00fcber die Felder, und die V\u00f6gel sangen leise. ", 30);
  const auto de = drama3::SplitDrama3Text(german);
  Check(de.size() > 4, "German long text splits");
  for (const auto& c : de) {
    Check(c.size() <= 300 && EndsWith(c, "."), "German chunk within 300 bytes at a sentence end");
  }

  drama3::Drama3History history(1);
  Check(history.Candidates().size() == 1 && history.Candidates()[0].empty(),
        "empty history has one empty candidate");
  for (int index = 0; index < 3; ++index) {
    drama3::Drama3Take take;
    take.text = "chunk " + std::to_string(index);
    history.Push(take);
  }
  const auto candidates = history.Candidates();
  Check(candidates.size() == 3 && candidates[0].size() == 2 &&
            candidates[0][0].text == "chunk 0" && candidates[0][1].text == "chunk 2" &&
            candidates[1].size() == 1 && candidates[1][0].text == "chunk 0" &&
            candidates[2].empty(),
        "history pins the first chunk and keeps the latest");
}

bool Rejects(const std::string& text) {
  try {
    drama3::ValidateDrama3Text(text, "test");
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void CheckSpeakerTags() {
  // generate.py validate_drama3_text: <|speaker:0|> to <|speaker:15|>, no
  // leading zeroes (str(int(digits)) == digits).
  Check(!Rejects("<|speaker:0|> Hallo"), "speaker 0 accepted");
  Check(!Rejects("<|speaker:5|> Hallo"), "speaker 5 accepted");
  Check(!Rejects("<|speaker:15|> Hallo"), "speaker 15 accepted");
  Check(Rejects("<|speaker:05|> Hallo"), "speaker 05 rejected (leading zero)");
  Check(Rejects("<|speaker:00|> Hallo"), "speaker 00 rejected (leading zero)");
  Check(Rejects("<|speaker:16|> Hallo"), "speaker 16 rejected");
  Check(Rejects("<|speaker:|> Hallo"), "speaker without digits rejected");
  Check(Rejects("<|speaker:123|> Hallo"), "three digits rejected");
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
  CheckChunking();
  CheckSpeakerTags();

  std::cout << "PASS fish_drama3_config_test\n";
  return 0;
}
