#ifndef GUFO_MODELS_MINIMAX_H3_LORA_HPP_
#define GUFO_MODELS_MINIMAX_H3_LORA_HPP_

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::minimax_h3 {

/// One low-rank update W += scale * up(out x rank) * down(rank x in).
struct LoraFactor {
  std::uint64_t rank{0};
  std::uint64_t input{0};
  std::uint64_t output{0};
  float scale{0.0F};
  std::uint64_t down_offset{0};
  std::uint64_t up_offset{0};
  std::uint8_t down_dtype{0};
  std::uint8_t up_dtype{0};
  // diffusers stores the SwiGLU fc1 rows as [up | gate], the checkpoint as
  // [gate | up]: Read swaps the two halves of `up` (pi-H3 ff.net.0.proj).
  bool swap_up_halves{false};
  // pi-H3: LakonLab loads the adapter as BF16, so Read rounds both factors
  // to BF16 values (as h3-ncnn-vulkan's cast_bf16).
  bool round_bf16{false};
};

/// A full (non-LoRA) tensor of an adapter or of its pi-H3 base file.
struct AdapterTensor {
  std::uint8_t dtype{0};
  std::vector<std::uint64_t> shape;
  std::uint64_t offset{0};  // absolute file offset of the payload
  std::uint64_t bytes{0};
  bool base_file{false};  // stored in the pi-H3 base file, not the adapter
};

/// Our module name for a diffusers transformer module of a pi-H3 adapter
/// (`transformer_blocks.N.attn.to_out.0` -> `blocks.N.attn.out_proj`,
/// `transformer_blocks.N.ff.net.0.proj` -> `blocks.N.mlp.fc1` with
/// `*swap_up_halves` set, `transformer_blocks.N.ff.net.2` ->
/// `blocks.N.mlp.fc2`). Other names come back unchanged with the flag
/// cleared.
[[nodiscard]] std::string MapDiffusersLoraModule(std::string_view module,
                                                 bool* swap_up_halves);
/// Our name for a full tensor of a pi-H3 adapter, or "" when it is not one
/// (`transformer_blocks.N.adaln_proj.linear.weight` ->
/// `blocks.N.adaln_proj.rank8.weight`, `norm_out.linear.{weight,bias}` ->
/// `final_layer.adaln_proj.rank8.{weight,bias}`, `norm_out.norm.weight` ->
/// `final_layer.norm.weight`, `proj_out` -> `final_layer.video_out`,
/// `audio_proj_out` -> `final_layer.audio_out`).
[[nodiscard]] std::string MapPiFlowFullTensor(std::string_view name);

/// Swaps the first and the second half of the rows of a row-major
/// `rows x columns` matrix in place (rows must be even).
void SwapRowHalves(std::vector<float>* values, std::uint64_t rows,
                   std::uint64_t columns);

/// Options of a pi-H3 adapter (ignored for a plain LoRA).
struct LoraOpenOptions {
  // `time_embedder.table` [1025, 8] and the 50 folded AdaLN biases
  // `transformer_blocks.N.adaln_proj.folded_bias` [96768] of
  // multimodalart/MiniMax-H3-Pruned (h3-ncnn-vulkan's pi-h3.safetensors).
  // Empty: `pi-h3-base.safetensors` beside the adapter or one folder up.
  std::filesystem::path base_path;
  // 0: PiFlowMaxRawT(adapter_steps).
  float max_raw_t{0.0F};
  // Step count the adapter was distilled for (2 or 4; 0 = 4).
  int adapter_steps{0};
};

/// A transformer LoRA in the original H3 / ComfyUI layout
/// (`diffusion_model.blocks.N.attn.qkv_proj.lora_A.weight`, `.lora_B.weight`,
/// optional `.alpha`). Kohya `lora_down`/`lora_up` names are accepted too.
/// Module names are the checkpoint's own, e.g. `blocks.3.mlp.fc1`. The scale
/// of a factor is strength * alpha / rank (alpha defaults to rank).
class LoraAdapter {
public:
  [[nodiscard]] static std::shared_ptr<const LoraAdapter> Open(
      const std::filesystem::path& path, float strength,
      std::string* error = nullptr, const LoraOpenOptions& options = {});
  /// True when the file is a pi-H3 (Lakonik/pi-H3) adapter: it carries
  /// `norm_out.linear.weight`. Reads the header only; false on any error.
  [[nodiscard]] static bool IsPiFlowFile(const std::filesystem::path& path);

  [[nodiscard]] const LoraFactor* Find(std::string_view module) const noexcept;
  /// Reads one factor as F32: down is rank x input, up is output x rank.
  /// Safe to call concurrently.
  [[nodiscard]] bool Read(const LoraFactor& factor, std::vector<float>* down,
                          std::vector<float>* up,
                          std::string* error = nullptr) const;

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }
  [[nodiscard]] float strength() const noexcept { return strength_; }
  [[nodiscard]] std::size_t modules() const noexcept { return factors_.size(); }

  /// pi-H3 adapter: rank-64 LoRAs plus rank-8 AdaLN weights, final norm and
  /// output heads that replace the checkpoint's (no DWD head).
  [[nodiscard]] bool pi_flow() const noexcept { return pi_flow_; }
  [[nodiscard]] float pi_flow_max_raw_t() const noexcept { return max_raw_t_; }
  [[nodiscard]] const std::filesystem::path& base_path() const noexcept {
    return base_path_;
  }
  [[nodiscard]] const AdapterTensor* FindTensor(
      std::string_view name) const noexcept;
  [[nodiscard]] std::size_t tensors() const noexcept { return full_.size(); }
  /// Reads a full tensor as F32 (rounded to BF16 values, as LakonLab casts
  /// the adapter and the pruned base to the transformer's BF16) and checks
  /// its element count.
  [[nodiscard]] bool ReadTensor(std::string_view name, std::uint64_t elements,
                                std::vector<float>* values,
                                std::string* error = nullptr) const;

private:
  std::filesystem::path path_;
  float strength_{1.0F};
  std::uint64_t payload_offset_{0};
  std::unordered_map<std::string, LoraFactor> factors_;
  std::unordered_map<std::string, AdapterTensor> full_;
  std::filesystem::path base_path_;
  bool pi_flow_{false};
  float max_raw_t_{0.0F};
};

/// Round-to-nearest-even BF16 bits of `value`.
[[nodiscard]] std::uint16_t RoundToBf16(float value) noexcept;

/// pi-H3 rank-8 time coordinates (LakonLab MiniMaxH3PrunedTimeEmbedder,
/// h3-ncnn-vulkan make_modulations): the [1025, 8] table rounded to BF16,
/// linear interpolation at clamp(t, 0, 1) * 1024, rounded to BF16 again.
/// `coordinates` gets times.size() rows of 8.
void PiFlowTimeCoordinates(std::span<const float> table,
                           std::span<const float> times,
                           std::vector<float>* coordinates);
/// One AdaLN table: per time row `bias + weight . coordinates` with weight
/// [width, 8] and bias [width] rounded to BF16, accumulated in F32 (fma
/// over the 8 ranks) and rounded once. `output` gets rows x width BF16.
void PiFlowModulationRows(std::span<const float> weight,
                          std::span<const float> bias,
                          std::span<const float> coordinates, std::size_t width,
                          std::vector<std::uint16_t>* output);
/// The modulation of block `slot` (0..49; 50 = final layer) for the
/// diffusion times `times` (1 - sigma per time row): rank-8 weight of the
/// adapter, folded bias of the base file (the final layer's own bias).
/// Replaces silu(time_embedder(t)) -> adaln_proj; no SiLU in the block.
[[nodiscard]] bool PiFlowModulation(const LoraAdapter& adapter,
                                    std::size_t slot,
                                    std::span<const float> times,
                                    std::vector<std::uint16_t>* output,
                                    std::string* error = nullptr);

/// Adds the factor to a row-major BF16 weight (output x input) in device
/// memory. `stream` is a hipStream_t. Synchronizes the stream.
[[nodiscard]] bool HipMergeLoraBf16(void* weight, const LoraFactor& factor,
                                    const std::vector<float>& down,
                                    const std::vector<float>& up, void* stream,
                                    std::string* error = nullptr);

/// Reads and merges the named module's factor when the adapter has one.
/// Returns true without changes when `adapter` is null or lacks the module.
[[nodiscard]] bool MergeLoraModule(const LoraAdapter* adapter,
                                   std::string_view module, void* weight,
                                   std::uint64_t output, std::uint64_t input,
                                   void* stream, std::string* error = nullptr);

}  // namespace gufo::minimax_h3

#endif  // GUFO_MODELS_MINIMAX_H3_LORA_HPP_
