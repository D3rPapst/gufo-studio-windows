#ifndef GUFO_MODELS_FISH_DRAMA3_AUDIO_HPP_
#define GUFO_MODELS_FISH_DRAMA3_AUDIO_HPP_

#include <cstdint>
#include <span>
#include <vector>

namespace gufo::models::fish_drama3 {

/// torchaudio.transforms.Resample(from, to) with its defaults
/// (sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99), as
/// fish-speech reference_loader.py load_audio applies to reference voices.
/// Identical rates copy. Same kernel as ace_step::ResampleLikeTorchaudio.
[[nodiscard]] std::vector<float> ResampleLikeTorchaudio(
    std::span<const float> input, std::int64_t from, std::int64_t to);

}  // namespace gufo::models::fish_drama3

#endif  // GUFO_MODELS_FISH_DRAMA3_AUDIO_HPP_
