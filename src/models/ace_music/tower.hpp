// ACE Music V1 Flash: a stack of Qwen3.5 layers (gated full attention every
// fourth layer, gated delta network otherwise) as the language model, the two
// text encoders and the DiT backbone use it. Written with AI assistance
// (Claude Code).
#ifndef GUFO_MODELS_ACE_MUSIC_TOWER_HPP_
#define GUFO_MODELS_ACE_MUSIC_TOWER_HPP_

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <string>
#include <vector>

#include "src/models/ace_music/gemm.hpp"
#include "src/models/ace_step/weights.hpp"

namespace gufo::models::ace_music {

using ace_step::DeviceBuffer;
using ace_step::SafetensorsFile;

struct TowerShape {
  int hidden{2048};
  int intermediate{6144};
  int layers{24};
  int heads{8};
  int kv_heads{2};
  int head_dim{256};
  int rope_dims{64};
  float theta{1e7f};
  float eps{1e-6f};
  int lin_heads{16};
  int lin_dim{128};
  int full_interval{4};  // layer i is full attention when (i + 1) % 4 == 0
};

struct TowerLayer {
  bool full{false};
  int in_rows{0};
  DeviceBuffer norm1, norm2;  // FP32, 1 + w
  DeviceBuffer w_in;          // BF16: [q+gate; k; v] or [qkv; z; a; b]
  DeviceBuffer w_out;         // BF16 o_proj / out_proj
  DeviceBuffer q_norm, k_norm;  // FP32, 1 + w
  DeviceBuffer conv;          // FP32 [channels][4]
  DeviceBuffer decay, dt_bias, gate_norm;  // FP32
  DeviceBuffer w_gate_up;     // BF16 [2F][hidden]
  DeviceBuffer w_down;        // BF16 [hidden][F]
  bool refiner{false};
  DeviceBuffer ref_key, ref_value;  // BF16 [16][hidden]
  float ref_scale{0};
};

/// Per-layer state of an incremental forward (language model).
struct LayerCache {
  DeviceBuffer keys, values;  // BF16 [capacity][kv_heads * head_dim]
  DeviceBuffer conv;          // FP32 [3][channels]
  DeviceBuffer ssm;           // FP32 [lin_heads][lin_dim][lin_dim]
  int capacity{0};
};

/// Scratch shared by every layer of a forward over up to `rows` tokens.
struct TowerScratch {
  DeviceBuffer normed, y, q, k, attn, out, conv, qn, kn, gb, go, gout, swi,
      refq, refo;
  int rows{0};
};

class Tower {
public:
  /// Loads `prefix`N.* (N < shape.layers) and the final norm `norm_name`
  /// (empty: none).
  bool Load(SafetensorsFile& file, const std::string& prefix,
            const std::string& norm_name, const TowerShape& shape,
            hipStream_t stream, std::string* error);
  [[nodiscard]] const TowerShape& shape() const { return shape_; }
  [[nodiscard]] const TowerLayer& layer(int i) const { return layers_[i]; }

  bool Reserve(TowerScratch& s, int rows, std::string* error) const;
  bool InitCache(LayerCache& c, int layer, int capacity,
                 std::string* error) const;
  void ResetCache(LayerCache& c, hipStream_t stream) const;

  /// One layer on x FP32 [S][hidden] in place. `cache` (nullable) holds the
  /// keys/values of earlier positions and the recurrent state; `pos0` is the
  /// position of the first row. `reverse` scans a GDN layer backwards;
  /// `causal` masks attention. With `audio_start` >= 0 the refiner of the
  /// layer (if any) reads the rows from there on.
  bool Layer(Gemm& gemm, TowerScratch& s, int index, float* x, int S,
             int pos0, LayerCache* cache, bool causal, bool reverse,
             int audio_start, hipStream_t stream, std::string* error) const;
  /// Final RMS norm to BF16 and/or FP32.
  void FinalNorm(const float* x, int rows, std::uint16_t* out_bf16,
                 float* out_f32, hipStream_t stream) const;

private:
  TowerShape shape_;
  std::vector<TowerLayer> layers_;
  DeviceBuffer final_norm_;
};

/// Uploads FP32 values to a new device buffer.
bool UploadF32(const std::vector<float>& values, DeviceBuffer& buffer,
               std::string* error);

}  // namespace gufo::models::ace_music

#endif  // GUFO_MODELS_ACE_MUSIC_TOWER_HPP_
