// ACE Music V1 Flash song pipeline: plan and music tokens from the looped
// language model, the whole song through the DiT in one pass (the
// non-streaming recipe of acemusic/pipeline.py render_whole), then the audio
// decoder. Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_ACE_MUSIC_PIPELINE_HPP_
#define GUFO_MODELS_ACE_MUSIC_PIPELINE_HPP_

#include <hip/hip_runtime_api.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/models/ace_music/gemm.hpp"
#include "src/models/ace_music/model.hpp"
#include "src/models/ace_music/tokenizer.hpp"

namespace gufo::models::ace_music {

// ---- prompt contract (acemusic/lm/contract.py, conditions.py)
std::string PrepareUserPrompt(const std::string& caption, const std::string& lyrics);
std::string BuildChatPrompt(const std::string& user);
bool IsInstrumentalLyric(const std::string& lyrics);
struct PlanFields {
  std::string caption, bpm, keyscale, timesignature, language;
  std::optional<double> duration;
};
/// Reads the YAML fields of a plan ("<think>\n...\n</think>").
PlanFields ParsePlan(const std::string& plan);
/// Sets (or adds) one plan field, keeping everything else as written.
std::string ReplacePlanField(const std::string& plan, const std::string& key,
                             const std::string& value);
struct Condition {
  std::string caption, lyrics, bpm, timesignature, keyscale, language;
  double duration{0};
};
/// The DiT's caption and lyric texts.
void FormatCondition(const Condition& c, std::string* prompt, std::string* lyric);

struct SongRequest {
  std::string caption;
  std::string lyrics;
  std::string language;  // vocal language code when the plan names none
  double duration{0};    // seconds; 0 = the plan decides (30-600 s)
  std::uint64_t seed{0};
  int steps{16};
  std::string sampler{"midpoint"};
  int max_seconds{600};
};

struct SongResult {
  std::vector<float> pcm;  // interleaved stereo, 48 kHz
  std::string plan, caption, dit_prompt, dit_lyric, language;
  std::vector<int> codes;
  double duration{0};
  double plan_seconds{0}, music_seconds{0}, dit_seconds{0}, decode_seconds{0};
  int plan_tokens{0}, prompt_tokens{0};
  int repeat_recoveries{0};  // RepeatGuard restarts of the music stage
};

struct PipelineOptions {
  int loop_depth{2};
  int capacity{16384};
};

class SongPipeline {
public:
  using Progress = std::function<void(const std::string& phase, double fraction)>;
  bool Load(const std::filesystem::path& models, const PipelineOptions& options,
            std::string* error);
  ~SongPipeline();
  bool Generate(const SongRequest& request, SongResult* result,
                const Progress& progress, const std::atomic<bool>* cancel,
                std::string* error);

  // Stage access for checks.
  LanguageModel& lm() { return lm_; }
  Dit& dit() { return dit_; }
  AudioDecoder& decoder() { return decoder_; }
  Tokenizer& lm_tokenizer() { return *lm_tok_; }
  Tokenizer& dit_tokenizer() { return *dit_tok_; }
  [[nodiscard]] int music_first() const { return music_first_; }

private:
  hipStream_t stream_{};
  std::unique_ptr<Gemm> gemm_;
  std::unique_ptr<Tokenizer> lm_tok_, dit_tok_;
  LanguageModel lm_;
  Dit dit_;
  AudioDecoder decoder_;
  int music_first_{0}, music_last_{0}, eos_{0}, im_end_{0}, think_end_{0};
};

}  // namespace gufo::models::ace_music

#endif  // GUFO_MODELS_ACE_MUSIC_PIPELINE_HPP_
