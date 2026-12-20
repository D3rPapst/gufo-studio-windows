// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_WAN22_WHISPER_ENCODER_HPP_
#define GUFO_MODELS_WAN22_WHISPER_ENCODER_HPP_

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::wan22 {

/// Whisper-large-v3 encoder (32 layers, width 1280, 20 heads of 64, 128 mel
/// bins, 1500 positions) in FP32 (rocBLAS), as LongCat-Video-Avatar 1.5/1.6
/// runs `WhisperModel.encoder(..., output_hidden_states=True)` in FP32.
/// Weights from an encoder safetensors file with `model.encoder.` (Comfy-Org
/// `whisper_large_v3_encoder_fp16`) or `encoder.` keys.
class WhisperEncoder {
public:
  static constexpr int kWidth = 1280;
  static constexpr int kMelBins = 128;
  static constexpr int kMelFrames = 3000;  // one 30 s chunk
  static constexpr int kFrames = 1500;     // 50 Hz
  static constexpr int kGroups = 5;

  [[nodiscard]] static std::unique_ptr<WhisperEncoder> Load(
      const std::filesystem::path& file, std::string* error);
  ~WhisperEncoder();
  WhisperEncoder(const WhisperEncoder&) = delete;
  WhisperEncoder& operator=(const WhisperEncoder&) = delete;

  /// One 30 s chunk: `mel` [128][3000] (WhisperFeatureExtractor output) ->
  /// LongCat's layer groups [1500][5][1280]: means of hidden states 0-7,
  /// 8-15, 16-23, 24-31 and state 32 (after the final layer norm).
  bool EncodeGroups(std::span<const float> mel, std::vector<float>* groups,
                    std::string* error);

private:
  struct Impl;
  explicit WhisperEncoder(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

/// LongCat's get_audio_embedding_whisper for mono 16 kHz speech: 30 s chunks
/// (zero-padded) -> log-mel -> encoder groups, cut to 2 * video_length
/// frames, each group linearly interpolated (align_corners) from 50 Hz to
/// `fps`; video_length = int(seconds * fps). Writes [video_length][5][1280].
bool LongCatAudioFeatures(WhisperEncoder& encoder,
                          std::span<const float> speech16k, int fps,
                          std::vector<float>* features, int* video_length,
                          std::string* error);

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_WHISPER_ENCODER_HPP_
