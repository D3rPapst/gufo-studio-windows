// ACE Music V1 Flash listening output, as acemusic/audio_output.py of the
// official repository (Apache-2.0): one track gain to -16 LUFS (BS.1770
// K-weighting, 400 ms blocks with 75 % overlap, absolute gate -70 LUFS,
// relative gate -10 LU) and the soft clip with 4x oversampling (Hann-windowed
// sinc, exponential knee from -2 dBFS towards -0.01 dBFS). Written with AI
// assistance (Claude Code).
#ifndef GUFO_MODELS_ACE_MUSIC_OUTPUT_HPP_
#define GUFO_MODELS_ACE_MUSIC_OUTPUT_HPP_

#include <cstddef>
#include <span>
#include <vector>

namespace gufo::models::ace_music {

inline constexpr int kOutputRate = 48000;
inline constexpr double kTargetLufs = -16.0;

/// Integrated loudness (LUFS) of interleaved stereo 48 kHz PCM, as
/// track_gain measures it; -inf when nothing passes the gates.
[[nodiscard]] double TrackLoudness(std::span<const float> interleaved);

/// track_gain: the linear gain that brings the track to -16 LUFS (1 when
/// nothing passes the gates).
[[nodiscard]] double TrackGain(std::span<const float> interleaved);

/// write_wav's processing of interleaved stereo PCM: samples times `gain`,
/// the oversampled soft clip in 4 s blocks with 70 samples of context on
/// both sides (processed_range), bounded to [-1, 1]. Decoder samples beyond
/// +-32 or not finite are bridged linearly first (_listening_samples).
[[nodiscard]] std::vector<float> ListeningMaster(std::span<const float> interleaved,
                                                 double gain);

/// soft_clip of one interleaved stereo slice (exposed for tests).
[[nodiscard]] std::vector<float> SoftClip(std::span<const float> interleaved);

}  // namespace gufo::models::ace_music

#endif  // GUFO_MODELS_ACE_MUSIC_OUTPUT_HPP_
