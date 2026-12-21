// RIFF WAV writer for the separated stems: planar float channels in,
// interleaved 16-bit PCM (clamped) or 32-bit float out.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_MUSIC_SEPARATOR_WAV_OUT_HPP_
#define GUFO_MODELS_MUSIC_SEPARATOR_WAV_OUT_HPP_

#include <cstddef>
#include <string>

namespace gufo::models::music_separator {

/// planar[channel][frames] -> WAV bytes.
[[nodiscard]] std::string EncodeWavPlanar(const float* planar, int channels,
                                          std::size_t frames, int sample_rate,
                                          bool float32);

}  // namespace gufo::models::music_separator

#endif  // GUFO_MODELS_MUSIC_SEPARATOR_WAV_OUT_HPP_
