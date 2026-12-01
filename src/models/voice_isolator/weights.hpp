// inworld voice-isolator v1 (Apache-2.0, huggingface.co/inworld/voice-isolator)
// for gufo: the architecture from the checkpoint's safetensors metadata and
// the FP32 weights on the host. Only the offline two-sided checkpoint
// (denoiser.safetensors) is served; the causal real-time one is refused.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_VOICE_ISOLATOR_WEIGHTS_HPP_
#define GUFO_MODELS_VOICE_ISOLATOR_WEIGHTS_HPP_

#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::voice_isolator {

inline constexpr int kStates = 16;  // Mamba state size the kernels hold

struct Config {
  int width{512};
  int num_heads{8};
  int n_fft{2048};
  int hop_length{480};
  int sample_rate{48000};
  std::vector<std::pair<int, int>> band_plan;  // (width Hz, up to Hz)
  std::vector<bool> block_is_attention;        // transformer / mamba
  float correction_bound{0.5f};
  double chunk_seconds{8.0};
  double overlap_seconds{2.0};
  bool exclusive_time{true};  // exclusive self attention along time
  bool exclusive_band{false};
  int mamba_state{16};
  int mamba_conv{4};
  int mamba_expand{2};
  int offline_passes{1};

  [[nodiscard]] int bins() const { return n_fft / 2 + 1; }
  [[nodiscard]] int head_dim() const { return width / num_heads; }
  [[nodiscard]] int inner() const { return mamba_expand * width; }
  [[nodiscard]] int dt_rank() const { return (width + 15) / 16; }
};

/// Parses the `config` JSON of the safetensors metadata. False with *error
/// for a value this port does not implement (causal / streaming / FiLM
/// checkpoints, another state or kernel size).
[[nodiscard]] bool ParseConfig(std::string_view json_text, Config* config,
                               std::string* error);

/// Bin ranges [start, end) of the bands (model.band_edges: Python rounding,
/// every bin once).
[[nodiscard]] std::vector<std::pair<int, int>> BandEdges(const Config& config);

struct Linear {
  std::vector<float> weight;  // [out, in], torch layout
  std::vector<float> bias;    // [out] or empty
  int out{0};
  int in{0};
};

struct Norm {
  std::vector<float> weight, bias;
};

struct AttentionBlock {
  // Along time (rotary positions).
  Norm time_norm1, time_norm2;
  Linear time_qkv, time_proj, time_ffn1, time_ffn2;
  // Across bands.
  Norm band_norm1, band_norm2;
  Linear band_qkv, band_out, band_ffn1, band_ffn2;
};

struct MambaLayer {
  Linear in_proj;   // [2 inner, width], no bias
  std::vector<float> conv_weight;  // [inner, kernel]
  std::vector<float> conv_bias;    // [inner]
  Linear x_proj;    // [dt_rank + 2 state, inner], no bias
  Linear dt_proj;   // [inner, dt_rank]
  std::vector<float> a_t;  // -exp(A_log) transposed: [state][inner]
  std::vector<float> d;    // [inner]
  Linear out_proj;  // [width, inner], no bias
};

struct BidirectionalMamba {
  MambaLayer forward, backward;
  Linear output_proj;  // [width, 2 width]
  Norm norm;
};

struct MambaBlock {
  BidirectionalMamba time, band;
};

struct BandHead {
  Norm norm;
  Linear hidden;  // [width, width]
  Linear out;     // [4 bins, width]
};

struct Weights {
  Config config;
  std::vector<std::pair<int, int>> edges;
  std::vector<Norm> encoder_norms;      // per band, 2 * bins wide
  std::vector<Linear> encoder_linears;  // per band [width, 2 bins]
  std::vector<float> band_embedding;    // [bands, width]
  // Per block, in order; exactly one of the two is used.
  std::vector<AttentionBlock> attention;
  std::vector<MambaBlock> mamba;
  std::vector<int> block_index;  // into attention / mamba
  // Decoder FiLM of the fixed controls (1, 0): y = x * (1 + scale) + shift.
  std::vector<float> decoder_scale, decoder_shift;  // [width]
  std::vector<BandHead> heads;

  [[nodiscard]] int bands() const { return static_cast<int>(edges.size()); }
};

/// Reads denoiser.safetensors (FP32). False with *error on a missing or
/// misshapen tensor or an unsupported architecture.
[[nodiscard]] bool LoadWeights(const std::filesystem::path& path,
                               Weights* weights, std::string* error);

}  // namespace gufo::models::voice_isolator

#endif  // GUFO_MODELS_VOICE_ISOLATOR_WEIGHTS_HPP_
