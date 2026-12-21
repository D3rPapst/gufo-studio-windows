// Written with AI assistance (Claude Code).
// HIP registration of the Wan video providers: the CPU providers from
// extension.cpp plus a runner that decodes the prepared request and runs the
// family's pipeline.
#include <filesystem>
#include <gufo/ext/generated/wan22_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/video.hpp>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/core/logging/logging.hpp"
#include "src/models/wan22/extension.hpp"
#include "src/models/wan22/lightvae.hpp"
#include "src/models/wan22/request.hpp"
#include "src/models/wan22/runners.hpp"
#include "src/models/wan22/user_lora.hpp"

namespace gufo::models::wan22 {
namespace {

class WanRunner : public ext::VideoRunner {
public:
  WanRunner(Family family, std::filesystem::path model_root,
            UserLoraOptions loras = {})
      : family_(family),
        model_root_(std::move(model_root)),
        loras_(std::move(loras)) {}

  bool Generate(const ext::VideoRequest& request,
                const ext::CancellationCheck& is_cancelled,
                ext::VideoProgress progress, void* progress_opaque,
                ext::VideoTelemetry* telemetry, std::string* error) override {
    JobRequest job;
    if (!BuildJobRequest(family_, request, &job, error))
      return false;
    if (job.model_root.empty())
      job.model_root = model_root_;
    // Wan 2.2 I2V A14B: "gufo.lora" -> the registered files per expert.
    if (family_ == Family::kWan22I2V &&
        !ResolveUserLora(loras_, job.i2v_json, &job.user_lora, error))
      return false;
    // Live preview: the host's sink (changes/0.2/live-previews.md).
    job.preview = request.preview;
    JobCallbacks callbacks;
    callbacks.progress = [&](const std::string& phase, int done, int total) {
      if (progress != nullptr)
        progress(phase, done, total, progress_opaque);
    };
    callbacks.keep_going = [&] { return !is_cancelled || !is_cancelled(); };
    switch (family_) {
      case Family::kWan22:
        return RunWan22Job(job, callbacks, telemetry, error);
      case Family::kWan21Uni3C:
        return RunWan21Job(job, callbacks, telemetry, error);
      case Family::kWan21Vace:
      case Family::kWan22FunVace:
        return RunWan21VaceJob(job, callbacks, telemetry, error);
      case Family::kWan21Talk:
        return RunWan21TalkJob(job, callbacks, telemetry, error);
      case Family::kWan22Animate:
        return RunWan22AnimateJob(job, callbacks, telemetry, error);
      case Family::kWan22I2V:
        return RunWan22I2VJob(job, callbacks, telemetry, error);
      case Family::kWan22FunCamera:
        return RunWan22FunCameraJob(job, callbacks, telemetry, error);
      case Family::kLongCatAvatar:
        return RunLongCatAvatarJob(job, callbacks, telemetry, error);
    }
    if (error != nullptr)
      *error = "unknown Wan family";
    return false;
  }

private:
  Family family_;
  std::filesystem::path model_root_;
  UserLoraOptions loras_;
};

template <Family F>
std::unique_ptr<ext::VideoRunner> Create(const std::string& model_root,
                                         std::string*) {
  return std::make_unique<WanRunner>(F, model_root);
}

/// `serve video --vae-decoder SAFETENSORS` (router preset `vae-decoder =`):
/// a LightVAE decoder (lightvae.hpp) for the Wan 2.1 VAE of the model,
/// checked now; takes the option out of `options`. Without it (the default)
/// the Wan 2.1 VAE decoder stays.
bool TakeVaeDecoderOption(
    std::vector<std::pair<std::string, std::string>>* options,
    std::string* error) {
  std::filesystem::path file;
  for (auto it = options->begin(); it != options->end();) {
    if (it->first != "vae-decoder") {
      ++it;
      continue;
    }
    file = it->second;
    it = options->erase(it);
  }
  if (!file.empty()) {
    LightVaeArchitecture architecture;
    std::string check_error;
    std::error_code exists_error;
    if (!std::filesystem::is_regular_file(file, exists_error)) {
      if (error != nullptr)
        *error = "--vae-decoder file not found: " + file.string();
      return false;
    }
    if (!ReadLightVaeArchitecture(file, &architecture, &check_error) ||
        !CheckWan21LightVae(architecture, &check_error)) {
      if (error != nullptr)
        *error = "--vae-decoder " + file.string() + ": " + check_error;
      return false;
    }
    gufo::server::Logger::Info(
        "video", "event=lightvae_decoder file=" + file.string() +
                     " kept_blocks=" +
                     std::to_string(architecture.kept.size()) +
                     " tlr_layers=" + std::to_string(architecture.convs.size()));
  }
  SetLightVaeDecoderFile(file);
  return true;
}

/// Wan 2.1 VAE families: provider options are --vae-decoder only.
template <Family F>
std::unique_ptr<ext::VideoRunner> CreateWithOptions(
    const ext::VideoRunnerOptions& options, std::string* error) {
  auto rest = options.options;
  if (!TakeVaeDecoderOption(&rest, error))
    return nullptr;
  if (!rest.empty()) {
    if (error != nullptr)
      *error = "this Wan model does not take --" + rest.front().first;
    return nullptr;
  }
  return std::make_unique<WanRunner>(F, options.model_root);
}

/// Wan 2.2 I2V A14B with `serve video --lora` (router preset `lora =`):
/// every file is checked against the transformer now (an adapter without
/// any match or with a misshaped module fails startup; unmatched modules
/// are logged), and PrepareRequest checks "gufo.lora" names against them.
std::unique_ptr<ext::VideoRunner> CreateI2V22WithOptions(
    const ext::VideoRunnerOptions& options, std::string* error) {
  UserLoraOptions loras;
  std::string parse_error;
  auto rest = options.options;
  if (!TakeVaeDecoderOption(&rest, error))
    return nullptr;
  if (!ParseUserLoraOptions(rest, &loras, &parse_error)) {
    if (error != nullptr)
      *error = std::move(parse_error);
    return nullptr;
  }
  for (const auto& [name, lora] : loras.loras) {
    gufo::server::Logger::Info(
        "video", "wan22-i2v-a14b event=lora_registered name=" + name +
                     " high=" + (lora.high.empty() ? "-" : lora.high.string()) +
                     " low=" + (lora.low.empty() ? "-" : lora.low.string()));
    if (!lora.warning.empty())
      gufo::server::Logger::Warn("video", lora.warning);
  }
  SetActiveUserLoras(loras);
  return std::make_unique<WanRunner>(Family::kWan22I2V, options.model_root,
                                     std::move(loras));
}

}  // namespace
}  // namespace gufo::models::wan22

namespace generated = gufo::ext::generated::extension_wan22;
using gufo::models::wan22::Family;
using gufo::models::wan22::MakeVideoProvider;

void wan22_ti2v_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_wan22_ti2v_5b);
  registry.AddVideoProvider(MakeVideoProvider(
      Family::kWan22, &gufo::models::wan22::Create<Family::kWan22>));
}

void wan21_uni3c_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_wan21_uni3c);
  auto provider = MakeVideoProvider(
      Family::kWan21Uni3C, &gufo::models::wan22::Create<Family::kWan21Uni3C>);
  provider.create_with_options =
      &gufo::models::wan22::CreateWithOptions<Family::kWan21Uni3C>;
  registry.AddVideoProvider(std::move(provider));
}

void wan21_vace_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_wan21_vace_14b);
  auto provider = MakeVideoProvider(
      Family::kWan21Vace, &gufo::models::wan22::Create<Family::kWan21Vace>);
  provider.create_with_options =
      &gufo::models::wan22::CreateWithOptions<Family::kWan21Vace>;
  registry.AddVideoProvider(std::move(provider));
}

void wan22_fun_vace_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_wan22_fun_vace_a14b);
  auto provider = MakeVideoProvider(
      Family::kWan22FunVace, &gufo::models::wan22::Create<Family::kWan22FunVace>);
  provider.create_with_options =
      &gufo::models::wan22::CreateWithOptions<Family::kWan22FunVace>;
  registry.AddVideoProvider(std::move(provider));
}

void wan22_animate_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_wan22_animate_14b);
  auto provider = MakeVideoProvider(
      Family::kWan22Animate, &gufo::models::wan22::Create<Family::kWan22Animate>);
  provider.create_with_options =
      &gufo::models::wan22::CreateWithOptions<Family::kWan22Animate>;
  registry.AddVideoProvider(std::move(provider));
}

void wan22_i2v_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_wan22_i2v_a14b);
  auto provider = MakeVideoProvider(
      Family::kWan22I2V, &gufo::models::wan22::Create<Family::kWan22I2V>);
  provider.create_with_options = &gufo::models::wan22::CreateI2V22WithOptions;
  registry.AddVideoProvider(std::move(provider));
}

void wan22_fun_camera_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_wan22_fun_camera_5b);
  registry.AddVideoProvider(MakeVideoProvider(
      Family::kWan22FunCamera,
      &gufo::models::wan22::Create<Family::kWan22FunCamera>));
}

void longcat_avatar_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_longcat_avatar_16);
  auto provider = MakeVideoProvider(
      Family::kLongCatAvatar, &gufo::models::wan22::Create<Family::kLongCatAvatar>);
  provider.create_with_options =
      &gufo::models::wan22::CreateWithOptions<Family::kLongCatAvatar>;
  registry.AddVideoProvider(std::move(provider));
}

void wan21_talk_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(generated::kProvider_wan21_infinitetalk_14b);
  auto provider = MakeVideoProvider(
      Family::kWan21Talk, &gufo::models::wan22::Create<Family::kWan21Talk>);
  provider.create_with_options =
      &gufo::models::wan22::CreateWithOptions<Family::kWan21Talk>;
  registry.AddVideoProvider(std::move(provider));
}
