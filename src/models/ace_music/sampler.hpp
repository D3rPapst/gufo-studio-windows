// ACE Music V1 Flash: seeded noise (MLX Threefry2x32 + erfinv normal), the
// flow solver (midpoint / ab3 / euler) and the language-model token sampler.
// The noise and solver follow src/cpp/src/dit-generate.h of the official
// repository (Apache-2.0). Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_ACE_MUSIC_SAMPLER_HPP_
#define GUFO_MODELS_ACE_MUSIC_SAMPLER_HPP_

#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace gufo::models::ace_music {

/// MLX's float32 normal values for key `seed` (n even).
std::vector<float> SeededNormal(std::size_t n, std::uint64_t seed);

using FlowState = std::vector<float>;
using FlowPredict =
    std::function<bool(const FlowState& x0, const FlowState& eps, double time,
                       FlowState* velocity)>;
/// Integrates from t = 1 to 0 with `forwards` model calls; false when a
/// prediction fails.
bool FlowSample(const std::string& sampler, const FlowPredict& predict,
                const FlowState& noise, int forwards, float shift,
                FlowState* result);
/// Model calls of `steps` solver intervals.
int FlowForwards(const std::string& sampler, int steps);

struct TokenRecipe {
  float temperature{1.0f};
  int top_k{100};
  float top_p{0.95f};
  float penalty{1.0f};
  int window{0};
  /// Logits cover ids [first, first + count); ids outside are impossible.
  int first{0};
  /// Allowed ids: [allow_first, allow_last] plus `stops` when allow_first >=
  /// 0; ids in [block_first, block_last] are excluded.
  int allow_first{-1}, allow_last{-1}, block_first{-1}, block_last{-1};
  std::vector<int> stops;
};

/// Draws one token from `logits` (ids first .. first + size - 1) after the
/// vocabulary limits, the window penalty over `history` (this stage's ids),
/// temperature, top-k and top-p.
int SampleToken(const std::vector<float>& logits, const TokenRecipe& r,
                const std::vector<int>& history, std::mt19937_64& rng);

/// acemusic/lm/stages.py RepeatGuard: a run of one music id this long stops
/// the music stage (16 with a repetition penalty and window, else 10 s);
/// the stage goes on from before the run with seed + 1 + recoveries, at
/// most kRepeatRecoveries times, then the song fails.
inline constexpr int kRepeatLimit = 16;
inline constexpr int kRepeatLimitUnpenalized = 10 * 25;
inline constexpr int kRepeatRecoveries = 3;
[[nodiscard]] int RepeatLimit(const TokenRecipe& recipe);

/// Length of the trailing run of equal ids; Push returns true once the run
/// reaches `limit` (the guard trips).
class RepeatRun {
public:
  explicit RepeatRun(int limit) : limit_(limit) {}
  bool Push(int token) {
    if (length_ > 0 && token == token_) {
      ++length_;
    } else {
      token_ = token;
      length_ = 1;
    }
    return length_ >= limit_;
  }
  [[nodiscard]] int length() const { return length_; }
  [[nodiscard]] int token() const { return token_; }
  void Reset() { length_ = 0; }

private:
  int limit_;
  int token_{0};
  int length_{0};
};

/// Music-token budget of the stage (contract.code_generation_budget): the
/// requested duration, or the maximum (600 s) when the plan chooses the
/// length, so a song ends at the model's end token instead of at the
/// planned length.
[[nodiscard]] int MusicTokenBudget(double requested_seconds, int max_seconds);

}  // namespace gufo::models::ace_music

#endif  // GUFO_MODELS_ACE_MUSIC_SAMPLER_HPP_
