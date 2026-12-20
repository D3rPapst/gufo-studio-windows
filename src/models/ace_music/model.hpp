// ACE Music V1 Flash (ACE-Music/ACE-Music-V1-Flash): the looped language
// model, the DiT with its two text encoders and the spectral audio decoder on
// HIP, read directly from the release folder (lm/, dit/, decoder/).
// Weights: ACE Music v1 Flash Community License (see docs/models/ace-music.md).
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_ACE_MUSIC_MODEL_HPP_
#define GUFO_MODELS_ACE_MUSIC_MODEL_HPP_

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "src/models/ace_music/gemm.hpp"
#include "src/models/ace_music/tower.hpp"

namespace gufo::models::ace_music {

/// Qwen3.5 2B with layers 8-15 visited `depth` times (prelude, recurrent
/// block, coda) and the orthogonal loop injection.
class LanguageModel {
public:
  bool Load(const std::filesystem::path& lm_dir, int depth, int capacity,
            hipStream_t stream, Gemm* gemm, std::string* error);
  /// Forgets every position.
  void Reset();
  /// Appends `ids` at the current position and returns the logits of the last
  /// one for ids [first, first + count).
  bool Feed(const std::vector<std::uint32_t>& ids, int first, int count,
            std::vector<float>* logits, std::string* error);
  [[nodiscard]] int position() const { return position_; }
  [[nodiscard]] int vocab() const { return vocab_; }
  [[nodiscard]] int depth() const { return depth_; }
  [[nodiscard]] int capacity() const { return capacity_; }

private:
  hipStream_t stream_{};
  Gemm* gemm_{nullptr};
  Tower tower_;
  TowerScratch scratch_;
  std::vector<int> layout_;  // physical layer of each logical visit
  std::vector<LayerCache> caches_;
  DeviceBuffer embed_;       // BF16 [vocab][2048] (tied head)
  DeviceBuffer projection_;  // BF16 [2048][2048]
  DeviceBuffer scale_, decay_, initial_;  // FP32
  DeviceBuffer x_, write_, ids_, logits_, last_;
  float ortho_eps_{0};
  int depth_{2}, capacity_{0}, position_{0}, vocab_{0}, rows_{0};
};

/// The DiT: prompt and lyric encoders (causal) and the bidirectional
/// backbone that predicts the flow velocity of 128-channel latents at 25 Hz.
class Dit {
public:
  bool Load(const std::filesystem::path& dit_dir, hipStream_t stream,
            Gemm* gemm, std::string* error);
  /// Encodes the caption and lyric token ids (the text towers).
  bool Encode(const std::vector<std::uint32_t>& prompt,
              const std::vector<std::uint32_t>& lyric, std::string* error);
  /// Whole-song generation: one latent row per music token.
  bool Generate(const std::vector<int>& codes, std::uint64_t seed, int steps,
                const std::string& sampler, std::vector<float>* latent,
                std::string* error);
  /// One backbone evaluation on `value` [frames][128] at ODE time `time`
  /// (frames = codes.size(), padded rows included by the caller).
  bool Velocity(const std::vector<int>& codes, const std::vector<int>& mask,
                const std::vector<float>& value, float time,
                std::vector<float>* velocity, std::string* error);
  /// Last text encodings (FP32 [tokens][1024]) for checks.
  bool DownloadText(std::vector<float>* prompt, std::vector<float>* lyric,
                    std::string* error);
  [[nodiscard]] double backbone_seconds() const { return backbone_seconds_; }
  [[nodiscard]] int evaluations() const { return evaluations_; }
  [[nodiscard]] const std::vector<float>& silence() const { return silence_; }

private:
  bool PrepareAudio(const std::vector<int>& codes, const std::vector<int>& mask,
                    std::string* error);
  bool EncodeOne(const Tower& t, const DeviceBuffer& table,
                 const std::vector<std::uint32_t>& ids, const DeviceBuffer& w,
                 const DeviceBuffer& b, DeviceBuffer& out_text,
                 DeviceBuffer& out_proj, std::string* error);

  hipStream_t stream_{};
  Gemm* gemm_{nullptr};
  Tower backbone_, prompt_, lyric_;
  TowerScratch scratch_, text_scratch_;
  DeviceBuffer prompt_embed_, lyric_embed_;  // BF16 [248320][1024]
  DeviceBuffer prompt_w_, prompt_b_, lyric_w_, lyric_b_;  // b FP32
  DeviceBuffer target_w_, target_b_;  // b BF16
  DeviceBuffer src_w_, src_b_;        // b BF16
  DeviceBuffer in_target_, in_static_, in_b_;  // b FP32
  DeviceBuffer out_w_, out_b_;        // proj_out (transposed), b BF16
  DeviceBuffer flow_w_, flow_b_;      // b FP32
  DeviceBuffer t0_w_, t0_b_, t2_w_, t2_b_;  // b FP32
  DeviceBuffer music_embed_, music_proj_;
  std::vector<float> mask_embed_, time_embed_, null_vocal_, silence_;
  int time_marks_{0}, silence_rows_{0};
  float shift_{1.0f};
  // Song state.
  DeviceBuffer prompt_text_, lyric_text_, prompt_h_, lyric_h_;
  int prompt_rows_{0}, lyric_rows_{0};
  DeviceBuffer static_h_, x_, value_, target_, hidden_, depatched_, velocity_,
      tail_, codes_dev_, music_, music_bf_, time_in_, time_mid_;
  std::vector<int> prepared_codes_, prepared_mask_;
  double backbone_seconds_{0};
  int evaluations_{0};
};

/// Latents [frames][128] to 48 kHz stereo (interleaved float PCM).
class AudioDecoder {
public:
  bool Load(const std::filesystem::path& decoder_dir, hipStream_t stream,
            Gemm* gemm, std::string* error);
  bool Decode(const std::vector<float>& latent, std::vector<float>* pcm,
              std::string* error);
  /// One chunk (frames <= chunk) to its interleaved stereo samples.
  bool DecodeChunk(const float* latent, int frames, std::vector<float>* pcm,
                   std::string* error);
  [[nodiscard]] int samples_per_latent() const { return samples_per_latent_; }
  double istft_seconds{0};

private:
  struct Block {
    DeviceBuffer alpha, inverse_beta, conv1_w, conv1_b, up_w, up_b, proj_w,
        proj_b;
    int in{0}, out{0}, st{1}, sf{1}, taps_t{3}, taps_f{3};
  };
  bool Conv(const float* x, int T, int F, int C, int kt, int kf,
            const DeviceBuffer& w, const DeviceBuffer& b, int cout, float* out,
            std::string* error);
  bool RunBlock(const Block& b, const float* x, int T, int F, float* out,
                std::string* error);

  hipStream_t stream_{};
  Gemm* gemm_{nullptr};
  DeviceBuffer act_a_, act_ib_, act2_a_, act2_ib_, c1_w_, c1_b_, c2_w_, c2_b_,
      sc_w_, sc_b_, out_w_, out_b_;
  Block blocks_[8];
  int width_{128}, latent_{128}, fft_{4096}, hop_{480}, chunk_{128},
      overlap_{32}, samples_per_latent_{1920};
  DeviceBuffer bufs_[6], patches_, half_, re_, im_;
};

}  // namespace gufo::models::ace_music

#endif  // GUFO_MODELS_ACE_MUSIC_MODEL_HPP_
