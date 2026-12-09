#ifndef GUFO_MODELS_WAN22_SCHEDULER_HPP_
#define GUFO_MODELS_WAN22_SCHEDULER_HPP_

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::wan22 {

/// Settings of Diffusers' UniPCMultistepScheduler that Wan 2.2 TI2V-5B uses
/// (`scheduler/scheduler_config.json`): flow sigmas with a static shift,
/// flow prediction converted to x0 (predict_x0), the B(h) = expm1 variant
/// ("bh2"), linspace spacing and a zero final sigma.
struct UniPcConfig {
  int train_timesteps{1000};
  double flow_shift{5.0};
  int solver_order{2};
  bool lower_order_final{true};
};

/// Reads and validates scheduler_config.json; only the settings above may
/// vary, every other option must have the value the port implements.
[[nodiscard]] std::optional<UniPcConfig> ReadUniPcConfig(
    const std::filesystem::path& path, std::string* error = nullptr);

/// Host-side UniPC multistep sampler (FP32 arithmetic like the Diffusers
/// reference). One Step per denoising step, as WanPipeline calls it.
class UniPcScheduler {
public:
  UniPcScheduler(const UniPcConfig& config, int steps);

  /// sigmas()[i] belongs to step i; one extra trailing 0.
  [[nodiscard]] const std::vector<float>& sigmas() const { return sigmas_; }
  /// Integer timesteps (truncated sigma * 1000) the transformer receives.
  [[nodiscard]] const std::vector<std::int64_t>& timesteps() const {
    return timesteps_;
  }
  [[nodiscard]] int step_index() const { return step_index_; }

  /// Advances `sample` (in place) by one step given the (guided) flow
  /// prediction of the transformer for the current step. The prediction is
  /// treated as BF16 values, as in the reference.
  void Step(std::span<const float> model_output, std::span<float> sample);

private:
  UniPcConfig config_;
  std::vector<float> sigmas_;
  std::vector<std::int64_t> timesteps_;
  std::vector<float> lambdas_;
  std::vector<float> outputs_[2];  // converted x0 predictions, oldest first
  bool has_output_[2]{false, false};
  std::vector<float> last_sample_;
  bool has_last_sample_{false};
  int step_index_{0};
  int lower_order_nums_{0};
  int this_order_{1};
};

/// DMD few-step sampling as FastVideo's WanDMDPipeline / DmdDenoisingStage
/// does it (FastVideo, Apache-2.0: fastvideo/pipelines/basic/wan/stages/
/// dmd.py, fastvideo/models/utils.py pred_noise_to_pred_video,
/// FlowMatchEulerDiscreteScheduler.add_noise; port written with AI
/// assistance). The model receives the raw integer timestep t of the list
/// (e.g. 1000, 757, 522 for FastWan2.2-TI2V-5B). sigma(t) is not the UniPC
/// schedule: it is the entry of the 1000-step flow-match table with the DMD
/// training shift 8 (DMD_TRAINING_NOISE_SHIFT) whose timestep sigma * 1000
/// is nearest to t, i.e. t / 1000 rounded to that table. Per step:
/// x0 = x_t - sigma(t) * v (FP64, rounded to BF16); between steps
/// x = (1 - sigma(t_next)) * x0 + sigma(t_next) * fresh noise (FP32, rounded
/// to BF16); the last step returns x0. No classifier-free guidance.
inline constexpr int kDmdMaxSteps = 8;
inline constexpr double kDmdTrainingShift = 8.0;

/// 1..kDmdMaxSteps integers in 1..1000, strictly descending.
[[nodiscard]] bool ValidateDmdTimesteps(std::span<const int> timesteps,
                                        std::string* error = nullptr);

/// sigma of the shift-8 flow-match table entry nearest to `timestep`
/// (the first one on a tie, as torch.argmin).
[[nodiscard]] float DmdSigma(int timestep);

/// x0 = BF16(sample - sigma * prediction), computed in FP64.
void DmdDenoise(std::span<const float> sample,
                std::span<const float> prediction, float sigma,
                std::span<float> x0);

/// sample = BF16((1 - sigma) * x0 + sigma * BF16(noise)), FP32 arithmetic.
void DmdRenoise(std::span<const float> x0, std::span<const float> noise,
                float sigma, std::span<float> sample);

/// Seed of the fresh noise added after DMD step `step` (from 0): a
/// splitmix64 mix of the request seed, distinct from the initial noise.
[[nodiscard]] std::uint64_t DmdNoiseSeed(std::uint64_t seed, int step);

}  // namespace gufo::models::wan22

#endif  // GUFO_MODELS_WAN22_SCHEDULER_HPP_
