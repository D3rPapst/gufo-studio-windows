#ifndef GUFO_MODELS_FISH_DRAMA3_SAMPLING_HPP_
#define GUFO_MODELS_FISH_DRAMA3_SAMPLING_HPP_

#include <gufo/ext/tts.hpp>

namespace gufo::models::fish_drama3 {

// fish_speech/models/text2semantic/sampling.py (fish-speech 0f8a12e8): the
// official Fish Audio SDK defaults, used by Drama 3 when a request sets none.
inline constexpr float kDefaultTemperature = 0.7F;
inline constexpr float kDefaultTopP = 0.7F;
inline constexpr int kDefaultTopK = 30;

struct Drama3Sampling {
  float temperature = kDefaultTemperature;
  float top_p = kDefaultTopP;
  int top_k = kDefaultTopK;
};

// The core fills fields a client did not send with the Qwen3-TTS defaults of
// ext::TtsSamplingOptions (T 0.9, top_k 50, top_p 1.0). A field equal to that
// fill-in value counts as "not given" and gets the Drama 3 default instead
// (the same rule as the IndexTTS provider). `sample == false` selects greedy
// decoding (temperature 0).
[[nodiscard]] Drama3Sampling ResolveDrama3Sampling(
    const ext::TtsSamplingOptions& sampling);

}  // namespace gufo::models::fish_drama3

#endif  // GUFO_MODELS_FISH_DRAMA3_SAMPLING_HPP_
