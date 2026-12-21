// Mel-Band RoFormer (Wang et al. 2023; implementation lineage lucidrains
// BS-RoFormer, MIT) for gufo: music source separation (sung vocals versus
// the rest) at 44.1 kHz stereo. The default checkpoint is MelBandRoformer.ckpt
// of huggingface.co/KimberleyJSN/melbandroformer (MIT), converted with
// tools/separate/melband_ckpt_to_safetensors.py into FP32 safetensors whose
// metadata carries the configuration (`config`).
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_MUSIC_SEPARATOR_WEIGHTS_HPP_
#define GUFO_MODELS_MUSIC_SEPARATOR_WEIGHTS_HPP_

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::music_separator {

struct Config {
  int dim{384};
  int depth{6};
  int time_depth{1};
  int freq_depth{1};
  int heads{8};
  int dim_head{64};
  int ff_mult{4};
  int num_bands{60};
  int num_stems{1};
  int mask_depth{2};
  int mlp_expansion{4};
  bool stereo{true};
  int sample_rate{44100};
  int n_fft{2048};
  int hop{441};
  int chunk_size{352800};
  int num_overlap{2};
  std::string target{"vocals"};
  std::string other{"instrumental"};

  [[nodiscard]] int channels() const { return stereo ? 2 : 1; }
  [[nodiscard]] int bins() const { return n_fft / 2 + 1; }
  [[nodiscard]] int inner() const { return heads * dim_head; }
  [[nodiscard]] int ff_inner() const { return dim * ff_mult; }
  [[nodiscard]] int hidden() const { return dim * mlp_expansion; }
};

/// Parses the converter's `config` JSON. False with *error for values this
/// port does not implement (win_length != n_fft, chunk not a multiple of the
/// hop, odd head size).
[[nodiscard]] bool ParseConfig(std::string_view json_text, Config* config,
                               std::string* error);

/// The STFT bins of every band: librosa.filters.mel(sr, n_fft, n_mels =
/// num_bands) (Slaney scale and norm, FP32), entries > 0 after forcing
/// [0][0] and [-1][-1] to 1, as MelBandRoformer.__init__ binarises it. Bands
/// overlap; every bin belongs to at least one.
[[nodiscard]] std::vector<std::vector<int>> MelBandBins(const Config& config);

struct Linear {
  std::vector<float> weight;  // [out, in], torch layout
  std::vector<float> bias;    // [out] or empty
  int out{0};
  int in{0};
};

struct TransformerLayer {
  std::vector<float> attn_norm;  // RMSNorm gamma [dim]
  Linear qkv;                    // [3 inner, dim], no bias
  Linear gates;                  // [heads, dim]
  Linear out;                    // [dim, inner], no bias
  std::vector<float> ff_norm;    // [dim]
  Linear ff1, ff2;               // [ff, dim], [dim, ff]
};

struct Transformer {
  std::vector<TransformerLayer> layers;
  std::vector<float> norm;          // output RMSNorm [dim]
  std::vector<float> rotary_freqs;  // [dim_head / 2]
};

struct Weights {
  Config config;
  std::vector<std::vector<int>> band_bins;  // per band, ascending
  // The network's features per frame: for every band, for every bin of the
  // band, for every channel: re, im. band_offset / band_width index them.
  std::vector<int> band_offset, band_width;
  int features{0};
  std::vector<int> bands_per_bin;  // [bins]
  std::vector<std::vector<float>> split_norm;  // per band [width]
  std::vector<Linear> split;                   // per band [dim, width]
  std::vector<Transformer> time, freq;         // per depth
  // masks[stem][band]: mask_depth + 1 linears, tanh between, GLU after.
  std::vector<std::vector<std::vector<Linear>>> masks;

  [[nodiscard]] int bands() const { return static_cast<int>(band_bins.size()); }
};

/// Reads the FP32 safetensors file. False with *error on a missing or
/// misshapen tensor (the band widths must match the mel bands).
[[nodiscard]] bool LoadWeights(const std::filesystem::path& path,
                               Weights* weights, std::string* error);

}  // namespace gufo::models::music_separator

#endif  // GUFO_MODELS_MUSIC_SEPARATOR_WEIGHTS_HPP_
