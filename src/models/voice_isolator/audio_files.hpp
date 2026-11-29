// Mono result files of the voice isolator: WAV (16-bit PCM or 32-bit float)
// and FLAC (24-bit, fixed order-2 prediction with Rice-coded residuals,
// verbatim frames where that is smaller). Self-contained, no FFmpeg.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_VOICE_ISOLATOR_AUDIO_FILES_HPP_
#define GUFO_MODELS_VOICE_ISOLATOR_AUDIO_FILES_HPP_

#include <span>
#include <string>

namespace gufo::models::voice_isolator {

enum class WavSamples { kPcm16, kFloat32 };

/// RIFF WAV of mono `samples` (clamped to [-1, 1] for PCM).
[[nodiscard]] std::string EncodeWav(std::span<const float> samples,
                                    int sample_rate, WavSamples format);

/// FLAC stream (STREAMINFO without MD5) of mono `samples` at 24 bits,
/// clamped to [-1, 1]; blocks of 4096 samples.
[[nodiscard]] std::string EncodeFlac(std::span<const float> samples,
                                     int sample_rate);

}  // namespace gufo::models::voice_isolator

#endif  // GUFO_MODELS_VOICE_ISOLATOR_AUDIO_FILES_HPP_
