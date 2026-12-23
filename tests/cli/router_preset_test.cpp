#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/router/preset.hpp"
#include "src/cli/serve/serve_options.hpp"

using gufo::router::IsReservedKey;
using gufo::router::LoadPreset;
using gufo::router::ParseRemoteUrl;
using gufo::router::PresetModel;
using gufo::router::RemoteEndpoint;

namespace {

std::filesystem::path WriteFixture(const std::string& name,
                                   const std::string& contents) {
  const auto path = std::filesystem::temp_directory_path() / name;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << contents;
  out.close();
  return path;
}

bool SameModels(const std::vector<PresetModel>& lhs,
                const std::vector<PresetModel>& rhs) {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (lhs[i].modality != rhs[i].modality || lhs[i].id != rhs[i].id ||
        lhs[i].argv != rhs[i].argv) {
      return false;
    }
  }
  return true;
}

constexpr const char* kHappyBody =
    "# comment\n"
    "\n"
    "[llm/a]\n"
    "model = rel/x.gguf\n"
    "sessions = 2\n"
    "log-progress = true\n"
    "vite = false\n"
    "\n"
    "[asr/b]\n"
    "model = rel/asr\n";

}  // namespace

void TestHappyPath() {
  const auto file = WriteFixture("gufo_router_preset_happy.conf", kHappyBody);
  std::vector<PresetModel> models;
  std::string error;
  assert(LoadPreset(file, "/models", &models, &error));
  assert(error.empty());
  assert(models.size() == 2);
  // Relative paths resolve as models_dir / value with the native separator
  // ("/models\\rel/x.gguf" on Windows), exactly as the worker receives them.
  const auto resolved = [](const char* value) {
    return (std::filesystem::path("/models") / value).string();
  };
  const std::vector<std::string> expected_a = {
      "--model",        resolved("rel/x.gguf"), "--sessions", "2",
      "--log-progress", "--served-model-name",  "a"};
  assert(models[0].modality == "llm");
  assert(models[0].id == "a");
  assert(models[0].argv == expected_a);
  const std::vector<std::string> expected_b = {"--model", resolved("rel/asr"),
                                               "--served-model-name", "b"};
  assert(models[1].modality == "asr");
  assert(models[1].id == "b");
  assert(models[1].argv == expected_b);
}

void TestErrorMentionsSectionAndToken(const char* name, const char* body,
                                      const std::string& section_token,
                                      const std::string& offending_token) {
  const auto file = WriteFixture(name, body);
  std::vector<PresetModel> models;
  std::string error;
  assert(!LoadPreset(file, "/models", &models, &error));
  assert(error.find(section_token) != std::string::npos);
  assert(error.find(offending_token) != std::string::npos);
}

void TestErrors() {
  TestErrorMentionsSectionAndToken("gufo_router_preset_bad_modality.conf",
                                   "[sr/x]\nmodel = m\n", "sr/x", "sr");
  TestErrorMentionsSectionAndToken("gufo_router_preset_dup_id.conf",
                                   "[llm/a]\nmodel = m\n[asr/a]\nmodel = m\n",
                                   "asr/a", "duplicate");
  TestErrorMentionsSectionAndToken("gufo_router_preset_reserved.conf",
                                   "[llm/a]\nport = 1\n", "llm/a", "port");
  TestErrorMentionsSectionAndToken("gufo_router_preset_unknown_key.conf",
                                   "[llm/a]\nmodel = m\nbogus = 1\n", "llm/a",
                                   "bogus");
  TestErrorMentionsSectionAndToken("gufo_router_preset_missing_model.conf",
                                   "[llm/a]\nsessions = 2\n", "llm/a",
                                   "--model");
  TestErrorMentionsSectionAndToken("gufo_router_preset_empty_body.conf",
                                   "[llm/a]\n[llm/b]\nmodel = m\n", "llm/a",
                                   "empty");
  TestErrorMentionsSectionAndToken("gufo_router_preset_no_slash.conf",
                                   "[llmx]\nmodel = m\n", "llmx", "section");
}

void TestCrlfAndBomMatchLf() {
  const auto lf = WriteFixture("gufo_router_preset_lf.conf", kHappyBody);
  std::string crlf = "\xEF\xBB\xBF";
  for (const char* p = kHappyBody; *p != '\0'; ++p) {
    if (*p == '\n') {
      crlf.push_back('\r');
    }
    crlf.push_back(*p);
  }
  const auto crlf_file = WriteFixture("gufo_router_preset_crlf_bom.conf", crlf);
  std::vector<PresetModel> lf_models;
  std::vector<PresetModel> crlf_models;
  std::string error;
  assert(LoadPreset(lf, "/models", &lf_models, &error));
  assert(LoadPreset(crlf_file, "/models", &crlf_models, &error));
  assert(SameModels(lf_models, crlf_models));
}

void TestNamedPathValues() {
  // 2.1.6: `<x>-model = NAME=DIR` (gufo serve vision's --depth-model and
  // --find-model) resolves only DIR against the models directory; an
  // absolute DIR stays as it is. `model` itself is always one path.
  const auto command = WriteFixture("gufo_router_preset_named_cmd.exe", "x");
  const std::string body =
      "[external/vision]\n"
      "command = " + command.string() + "\n"
      "args = serve vision\n"
      "depth-model = large=" + (std::filesystem::temp_directory_path() / "dav2").string() + "\n"
      "depth-model = small=rel/dav2-small\n"
      "find-model = rel/llmdet\n"
      "segment-model = a=b/sam\n"
      "find-model = we ird=rel/x\n";
  const auto file = WriteFixture("gufo_router_preset_named.conf", body);
  std::vector<PresetModel> models;
  std::string error;
  assert(LoadPreset(file, "/models", &models, &error));
  assert(models.size() == 1);
  const auto resolved = [](const char* value) {
    return (std::filesystem::path("/models") / value).string();
  };
  const std::vector<std::string>& argv = models[0].argv;
  const auto value_after = [&](std::size_t n) {
    std::size_t seen = 0;
    for (std::size_t i = 0; i + 1 < argv.size(); ++i)
      if (argv[i].starts_with("--") && argv[i].ends_with("-model") && seen++ == n)
        return argv[i + 1];
    return std::string();
  };
  assert(value_after(0) == "large=" + (std::filesystem::temp_directory_path() / "dav2").string());
  assert(value_after(1) == "small=" + resolved("rel/dav2-small"));
  assert(value_after(2) == resolved("rel/llmdet"));
  assert(value_after(3) == "a=" + resolved("b/sam"));
  // A space is no NAME character: the whole value is one relative path.
  assert(value_after(4) == resolved("we ird=rel/x"));
}

void TestEmptyModelsDirPassesValuesThrough() {
  const auto file = WriteFixture("gufo_router_preset_happy.conf", kHappyBody);
  std::vector<PresetModel> models;
  std::string error;
  assert(LoadPreset(file, "", &models, &error));
  assert(models.size() == 2);
  assert(models[0].argv.size() >= 2);
  assert(models[0].argv[1] == "rel/x.gguf");
  assert(models[1].argv[1] == "rel/asr");
}

void TestIsReservedKey() {
  assert(IsReservedKey("host"));
  assert(IsReservedKey("port"));
  assert(IsReservedKey("api-key"));
  assert(!IsReservedKey("model"));
  assert(!IsReservedKey("sessions"));
  assert(!IsReservedKey("hostname"));
}

void SetEnv(const char* name, const char* value) {
#ifdef _WIN32
  assert(::_putenv_s(name, value) == 0);
#else
  assert(::setenv(name, value, 1) == 0);
#endif
}

void TestRemoteSection() {
  SetEnv("GUFO_PRESET_TEST_KEY", "secret-56");
  const auto file = WriteFixture(
      "gufo_router_preset_remote.conf",
      "[llm/a]\nmodel = m\n\n"
      "[remote/qwen-image-2.1]\n"
      "url = http://10.100.0.56:8081\n"
      "modality = image\n"
      "api-key-env = GUFO_PRESET_TEST_KEY\n"
      "connect-timeout-seconds = 2\n"
      "head-timeout-seconds = 30\n"
      "gpu-slot = studio56\n"
      "busy-check-url = http://10.100.0.56:8085/queue\n"
      "queue-timeout-seconds = 60\n"
      "pool-wait-seconds = 20\n"
      "pool-accept-remote = false\n"
      "max-request-bytes = 67108864\n"
      "\n"
      "[remote/tts]\n"
      "url = http://10.0.0.2:9000/\n"
      "modality = tts\n");
  std::vector<PresetModel> models;
  std::string error;
  assert(LoadPreset(file, "/models", &models, &error));
  assert(models.size() == 3);
  assert(!models[0].remote.has_value());
  const PresetModel& image = models[1];
  assert(image.id == "qwen-image-2.1" && image.modality == "image");
  assert(image.argv.empty() && image.command.empty());
  assert(image.remote.has_value());
  const auto& spec = *image.remote;
  assert(spec.url.host == "10.100.0.56" && spec.url.port == 8081);
  assert(spec.url.address == 0x0A640038u && spec.url.path.empty());
  assert(spec.api_key_env == "GUFO_PRESET_TEST_KEY");
  assert(spec.api_key == "secret-56");
  assert(spec.connect_timeout_seconds == 2);
  assert(spec.head_timeout_seconds == 30);
  assert(spec.gpu_slot == "studio56");
  assert(spec.busy_check.has_value() && spec.busy_check->port == 8085 &&
         spec.busy_check->path == "/queue");
  assert(spec.queue_timeout_seconds == 60);
  assert(spec.pool_wait_seconds == 20);
  assert(!spec.pool_accept_remote);
  assert(spec.max_request_bytes == 67108864u);
  const auto& tts = *models[2].remote;
  // Defaults; a bare trailing slash is no path.
  assert(tts.url.path.empty() && tts.api_key.empty());
  assert(tts.connect_timeout_seconds == 3 && tts.head_timeout_seconds == 0);
  assert(tts.gpu_slot.empty() && !tts.busy_check.has_value());
  assert(tts.queue_timeout_seconds == 900 && tts.max_request_bytes == 0);
  assert(tts.pool_wait_seconds == 60);
  assert(tts.pool_accept_remote);
}

void TestRemoteErrors() {
  const auto bad = [](const char* name, const std::string& keys,
                      const std::string& token) {
    TestErrorMentionsSectionAndToken(
        name, ("[remote/r]\n" + keys).c_str(), "remote/r", token);
  };
  bad("gufo_router_preset_remote_no_url.conf", "modality = image\n", "url");
  bad("gufo_router_preset_remote_bad_accept.conf",
      "url = http://10.0.0.2:8081\nmodality = image\n"
      "pool-accept-remote = nein\n",
      "pool-accept-remote");
  bad("gufo_router_preset_remote_no_modality.conf",
      "url = http://10.0.0.2:8081\n", "modality");
  bad("gufo_router_preset_remote_bad_modality.conf",
      "url = http://10.0.0.2:8081\nmodality = remote\n", "modality");
  bad("gufo_router_preset_remote_unknown_modality.conf",
      "url = http://10.0.0.2:8081\nmodality = teleport\n", "modality");
  bad("gufo_router_preset_remote_https.conf",
      "url = https://10.0.0.2:8081\nmodality = image\n", "http://");
  bad("gufo_router_preset_remote_host.conf",
      "url = http://studio.local:8081\nmodality = image\n", "IPv4");
  bad("gufo_router_preset_remote_no_port.conf",
      "url = http://10.0.0.2\nmodality = image\n", "port");
  bad("gufo_router_preset_remote_path.conf",
      "url = http://10.0.0.2:8081/v1\nmodality = image\n", "path");
  bad("gufo_router_preset_remote_hint.conf",
      "url = http://10.0.0.2:8081\nmodality = image\nrouter-gpu-gb = 9\n",
      "router-gpu-gb");
  bad("gufo_router_preset_remote_model.conf",
      "url = http://10.0.0.2:8081\nmodality = image\nremote-model = x\n",
      "same id");
  bad("gufo_router_preset_remote_api_key.conf",
      "url = http://10.0.0.2:8081\nmodality = image\napi-key = x\n",
      "api-key-env");
  bad("gufo_router_preset_remote_unknown.conf",
      "url = http://10.0.0.2:8081\nmodality = image\nmodel = x\n", "model");
  bad("gufo_router_preset_remote_timeout.conf",
      "url = http://10.0.0.2:8081\nmodality = image\n"
      "connect-timeout-seconds = 0\n",
      "connect-timeout-seconds");
  bad("gufo_router_preset_remote_env.conf",
      "url = http://10.0.0.2:8081\nmodality = image\n"
      "api-key-env = GUFO_PRESET_TEST_UNSET_KEY\n",
      "GUFO_PRESET_TEST_UNSET_KEY");
  // One remote section per id (a local twin is allowed, see
  // TestSwitchableTwin).
  TestErrorMentionsSectionAndToken(
      "gufo_router_preset_remote_dup.conf",
      "[remote/a]\nurl = http://10.0.0.2:8081\nmodality = llm\n"
      "[remote/a]\nurl = http://10.0.0.3:8081\nmodality = llm\n",
      "remote/a", "duplicate");
  bad("gufo_router_preset_remote_placement_alone.conf",
      "url = http://10.0.0.2:8081\nmodality = image\nplacement = remote\n",
      "placement");
}

void TestRemoteOnlyForkModalities() {
  // The partner's 3D, isolation and object generation models without a
  // local twin.
  const auto file = WriteFixture(
      "gufo_router_preset_remote_fork_modalities.conf",
      "[remote/hi3d]\nurl = http://10.0.0.2:8081\nmodality = objekt\n\n"
      "[remote/voice-isolator]\nurl = http://10.0.0.2:8081\n"
      "modality = isolate\n\n"
      "[remote/unirig]\nurl = http://10.0.0.2:8081\n"
      "modality = object-generation\n");
  std::vector<PresetModel> models;
  std::string error;
  assert(LoadPreset(file, "/models", &models, &error));
  assert(models.size() == 3);
  assert(models[0].modality == "objekt" && models[0].remote.has_value());
  assert(models[1].modality == "isolate");
  assert(models[2].modality == "object-generation");
}

void TestSwitchableTwin() {
  using gufo::router::Placement;
  // Remote section before and after its local twin; modality optional.
  const auto file = WriteFixture(
      "gufo_router_preset_twin.conf",
      "[remote/b]\nurl = http://10.0.0.2:8081\ngpu-slot = s56\n"
      "placement = remote\n\n"
      "[llm/a]\nmodel = m\n\n"
      "[image/b]\nmodel = b.gguf\n\n"
      "[remote/a]\nurl = http://10.0.0.2:8081\nmodality = llm\n\n"
      "[remote/c]\nurl = http://10.0.0.3:8081\nmodality = tts\n");
  std::vector<PresetModel> models;
  std::string error;
  assert(LoadPreset(file, "/models", &models, &error));
  assert(models.size() == 3);
  // Section order of the local sections; the remote-only one stays put.
  assert(models[0].id == "a" && models[0].modality == "llm");
  assert(models[1].id == "b" && models[1].modality == "image");
  assert(models[2].id == "c" && models[2].modality == "tts");
  assert(models[0].switchable && models[0].remote.has_value());
  assert(models[0].placement == Placement::kLocal);  // default
  assert(!models[0].argv.empty());
  assert(models[1].switchable && models[1].placement == Placement::kRemote);
  assert(models[1].remote->gpu_slot == "s56");
  assert(models[1].remote->url.port == 8081);
  assert(!models[2].switchable && models[2].placement == Placement::kRemote);
  // A twin's modality must match the local section.
  TestErrorMentionsSectionAndToken(
      "gufo_router_preset_twin_modality.conf",
      "[llm/a]\nmodel = m\n[remote/a]\nurl = http://10.0.0.2:8081\n"
      "modality = image\n",
      "remote/a", "differs");
  TestErrorMentionsSectionAndToken(
      "gufo_router_preset_twin_placement.conf",
      "[llm/a]\nmodel = m\n[remote/a]\nurl = http://10.0.0.2:8081\n"
      "placement = elsewhere\n",
      "remote/a", "placement");
  // placement = pool: switchable, served by both machines per request.
  {
    const auto pool_file = WriteFixture(
        "gufo_router_preset_twin_pool.conf",
        "[llm/a]\nmodel = m\n[remote/a]\nurl = http://10.0.0.2:8081\n"
        "placement = pool\n");
    std::vector<PresetModel> pool_models;
    assert(LoadPreset(pool_file, "/models", &pool_models, &error));
    assert(pool_models.size() == 1 && pool_models[0].switchable);
    assert(pool_models[0].placement == Placement::kPool);
    assert(std::string(gufo::router::PlacementName(Placement::kPool)) ==
           "pool");
  }
  // Pool needs a local twin like any placement key.
  TestErrorMentionsSectionAndToken(
      "gufo_router_preset_pool_alone.conf",
      "[remote/a]\nurl = http://10.0.0.2:8081\nmodality = llm\n"
      "placement = pool\n",
      "remote/a", "placement");
  // Two local sections with one id stay a duplicate.
  TestErrorMentionsSectionAndToken(
      "gufo_router_preset_twin_dup_local.conf",
      "[llm/a]\nmodel = m\n[remote/a]\nurl = http://10.0.0.2:8081\n"
      "[image/a]\nmodel = m\n",
      "image/a", "duplicate");
}

void TestParseRemoteUrl() {
  RemoteEndpoint endpoint;
  std::string error;
  assert(ParseRemoteUrl("http://127.0.0.1:65535", false, &endpoint, &error));
  assert(endpoint.address == 0x7F000001u && endpoint.port == 65535);
  assert(ParseRemoteUrl("http://10.1.2.3:8188/queue?x=1", true, &endpoint,
                        &error));
  assert(endpoint.path == "/queue?x=1");
  assert(ParseRemoteUrl("http://10.1.2.3:8188", true, &endpoint, &error));
  assert(endpoint.path == "/");
  for (const char* text :
       {"http://10.1.2:80", "http://10.1.2.3.4:80", "http://256.1.2.3:80",
        "http://10..2.3:80", "http://10.1.2.3:0", "http://10.1.2.3:70000",
        "http://10.1.2.3:", "http://user@10.1.2.3:80", "http://[::1]:80",
        "10.1.2.3:80", "http://10.1.2.3.:80"}) {
    assert(!ParseRemoteUrl(text, true, &endpoint, &error));
  }
}

// serve.cpp installs the real check in the gufo binary; this stand-in rejects
// the one unknown key the tests use and a missing model, with serve's wording.
std::string RejectBogus(std::string_view, const std::vector<std::string>& argv) {
  bool has_model = false;
  for (const std::string& value : argv) {
    if (value == "--bogus")
      return "unknown option: --bogus";
    has_model = has_model || value == "--model";
  }
  if (!has_model)
    return "--model <PATH> is required";
  return {};
}

// #957: extra `served-model-name` values are aliases of the section; the
// section id itself never is one, and repeats collapse.
void TestServedNameAliases() {
  const auto file = WriteFixture("gufo_router_preset_aliases.conf",
                                 "[llm/qwen]\n"
                                 "model = x.gguf\n"
                                 "served-model-name = qwen\n"
                                 "served-model-name = gpt-4o\n"
                                 "served-model-name = gpt-4o\n"
                                 "served-model-name = local\n"
                                 "[tts/voice]\n"
                                 "model = tts\n");
  std::vector<PresetModel> models;
  std::string error;
  assert(LoadPreset(file, "", &models, &error));
  assert(models.size() == 2);
  const std::vector<std::string> aliases = {"gpt-4o", "local"};
  assert(models[0].aliases == aliases);
  assert(models[1].aliases.empty());
}

#if !GUFO_ROUTER_FORK_SERVE
// Without the fork's `gufo serve omni` a local omni section cannot start.
void TestLocalOmniRejected() {
  TestErrorMentionsSectionAndToken("gufo_router_preset_omni.conf",
                                   "[omni/cap]\nmodel = m\n", "[omni/cap]",
                                   "gufo serve omni");
}
#endif

void TestReportedModality() {
  // 2.0.5: an [external/<id>] section reports the modality its leading
  // `args = serve <modality>` names; others keep their own.
  PresetModel m;
  m.modality = "external";
  m.argv = {"serve", "llm", "--model", "x.gguf"};
  assert(gufo::router::ReportedModality(m) == "llm");
  m.argv = {"serve", "tts"};
  assert(gufo::router::ReportedModality(m) == "tts");
  m.argv = {"--model", "x.gguf"};
  assert(gufo::router::ReportedModality(m) == "external");
  m.argv = {"serve", "--help"};
  assert(gufo::router::ReportedModality(m) == "external");
  m.argv = {"serve"};
  assert(gufo::router::ReportedModality(m) == "external");
  m.modality = "image";
  m.argv = {"serve", "llm"};
  assert(gufo::router::ReportedModality(m) == "image");
  // 2.1: a llama.cpp server section (command llama-server, no `args`) is
  // a chat model, as the production preset's qwen3.5-4b/9b sections.
  m.modality = "external";
  m.argv = {"--model", "D:\\x\\Qwen3.5-4B-Q8_0.gguf", "--alias", "qwen3.5-4b"};
  m.command = "C:\\Tools\\WinGet\\Packages\\ggml.llamacpp\\llama-server.exe";
  assert(gufo::router::ReportedModality(m) == "llm");
  m.command = "/usr/local/bin/Llama-Server";
  assert(gufo::router::ReportedModality(m) == "llm");
  m.command = "D:\\gufo\\app\\gufo.exe";
  assert(gufo::router::ReportedModality(m) == "external");
  m.argv = {"serve", "tts"};
  m.command = "D:\\llama-server.exe";
  assert(gufo::router::ReportedModality(m) == "tts");  // args win
  m.modality = "llm";
  m.argv = {};
  m.command = "";
  assert(gufo::router::ReportedModality(m) == "llm");
}

// GET /v1/audio/convert/voices and the voice job reads route by ?model= or
// to the only `serve voice` preset (router.cpp ResolveModel).
// AI-assisted (Claude Code), 2026-11-18.
void TestVoiceConvertRouting() {
  using gufo::router::CapabilityOf;
  using gufo::router::IsVoiceConvertRead;
  using gufo::router::SoleModelWithCapability;
  assert(IsVoiceConvertRead("GET", "/v1/audio/convert/voices"));
  assert(IsVoiceConvertRead("GET", "/v1/audio/convert/vc_3"));
  assert(IsVoiceConvertRead("GET", "/v1/audio/convert/vc_3/content"));
  assert(IsVoiceConvertRead("GET", "/v1/audio/separate/sep_1/vocals"));
  assert(!IsVoiceConvertRead("POST", "/v1/audio/convert/voices"));
  assert(!IsVoiceConvertRead("GET", "/v1/audio/convert"));
  assert(!IsVoiceConvertRead("GET", "/v1/audio/convert/"));
  assert(!IsVoiceConvertRead("GET", "/v1/audio/convertx/voices"));
  assert(!IsVoiceConvertRead("GET", "/v1/audio/voices"));

  PresetModel voice;
  voice.modality = "external";
  voice.id = "gufo-voice-convert";
  voice.argv = {"serve", "voice", "--model", "D:/voiceconv"};
  PresetModel objekt;
  objekt.modality = "external";
  objekt.id = "triposg";
  objekt.argv = {"serve", "objekt", "--model", "D:/triposg"};
  PresetModel llm;
  llm.modality = "llm";
  llm.id = "qwen";
  llm.argv = {"--model", "D:/q.gguf"};
  assert(CapabilityOf(voice) == "voice_convert");
  assert(CapabilityOf(objekt) == "image_to_3d");
  assert(CapabilityOf(llm).empty());

  std::size_t count = 9;
  assert(SoleModelWithCapability({&llm, &voice, &objekt}, "voice_convert",
                                 &count) == "gufo-voice-convert");
  assert(count == 1);
  assert(SoleModelWithCapability({&llm, &objekt}, "voice_convert", &count)
             .empty());
  assert(count == 0);
  PresetModel voice2 = voice;
  voice2.id = "voice-b";
  assert(SoleModelWithCapability({&voice, &voice2}, "voice_convert", &count)
             .empty());
  assert(count == 2);
  assert(SoleModelWithCapability({nullptr, &voice}, "voice_convert") ==
         "gufo-voice-convert");
}

// 2.2.34: `env = NAME=value` and `env-unset = NAME[,NAME...]` of a local
// section change the environment of that section's worker only.
void TestWorkerEnv() {
  using gufo::router::ExpandWorkerEnv;
  using gufo::router::IsReservedWorkerEnv;
  using gufo::router::IsSecretEnvName;
  using gufo::router::IsWorkerEnvName;
  using gufo::router::WorkerEnvText;
  const auto command = WriteFixture("gufo_router_preset_env_cmd.exe", "x");
  const std::string head =
      "[external/muse]\ncommand = " + command.string() + "\nargs = serve llm\n";
  const auto load = [&](const std::string& body,
                        std::vector<PresetModel>* models, std::string* error) {
    const auto file = WriteFixture("gufo_router_preset_env.conf", body);
    return LoadPreset(file, "", models, error);
  };
  std::vector<PresetModel> models;
  std::string error;
  // Valid: several lines, the value as written (spaces, ';', '=', a Windows
  // path), the placeholder kept for the start; a second section without.
  assert(load(head +
                  "env = HIP_DEVICE_LIB_PATH={exe-dir}\\lib\\llvm\\bitcode\n"
                  "env  =  PATH_LIST = C:\\Program Files\\a;D:\\b c ; x=y  \n"
                  "env = EMPTY=\n"
                  "env = ProgramFiles(x86)=p\n"
                  "env-unset = HIP_PATH , ROCM_PATH\n"
                  "model = m\n"
                  "\n[llm/plain]\nmodel = x.gguf\nenv = A_B=1\n",
              &models, &error));
  assert(models.size() == 2);
  const PresetModel& muse = models[0];
  assert(muse.env.size() == 4);
  assert(muse.env[0].first == "HIP_DEVICE_LIB_PATH" &&
         muse.env[0].second == "{exe-dir}\\lib\\llvm\\bitcode");
  assert(muse.env[1].first == "PATH_LIST" &&
         muse.env[1].second == "C:\\Program Files\\a;D:\\b c ; x=y");
  assert(muse.env[2].first == "EMPTY" && muse.env[2].second.empty());
  assert(muse.env[3].first == "ProgramFiles(x86)");
  assert((muse.env_unset ==
          std::vector<std::string>{"HIP_PATH", "ROCM_PATH"}));
  // Neither key reaches the command line.
  assert((muse.argv ==
          std::vector<std::string>{"serve", "llm", "--model", "m"}));
  // A `gufo serve` section takes the keys as well.
  assert(models[1].env.size() == 1 && models[1].env[0].first == "A_B");
  for (const std::string& arg : models[1].argv) {
    assert(arg != "--env" && arg != "A_B=1");
  }
  // A section without the keys has none.
  assert(load(head + "model = m\n", &models, &error));
  assert(models[0].env.empty() && models[0].env_unset.empty());

  // Errors: each names the section and the reason.
  const struct {
    const char* lines;
    const char* token;
  } bad[] = {
      {"env = NOVALUE\n", "NAME=value"},
      {"env = =x\n", "not a variable name"},
      {"env =  \n", "NAME=value"},
      {"env = 1ST=x\n", "not a variable name"},
      {"env = A B=x\n", "not a variable name"},
      {"env = A=1\nenv = A=2\n", "set twice"},
      {"env = Path_X=1\nenv = PATH_X=2\n", "set twice"},
      {"env = GUFO_PORT=1\n", "set by the router itself"},
      {"env = host=1\n", "set by the router itself"},
      {"env = GUFO_ROUTER_WORKER_EXE=x\n", "set by the router itself"},
      {"env-unset = GUFO_HOST\n", "set by the router itself"},
      {"env-unset = A,,B\n", "NAME[,NAME...]"},
      {"env-unset = \n", "NAME[,NAME...]"},
      {"env-unset = A\nenv-unset = a\n", "named twice"},
      {"env = A=1\nenv-unset = a\n", "in env and in env-unset"},
  };
  for (const auto& entry : bad) {
    error.clear();
    const bool ok = load(head + entry.lines + "model = m\n", &models, &error);
    if (ok || error.find("[external/muse]") == std::string::npos ||
        error.find(entry.token) == std::string::npos) {
      std::cerr << "env case '" << entry.lines << "': " << ok << " " << error
                << "\n";
    }
    assert(!ok);
    assert(error.find("[external/muse]") != std::string::npos);
    assert(error.find(entry.token) != std::string::npos);
  }
  // A remote section has no worker: the keys are unknown there.
  assert(!load("[remote/r]\nurl = http://192.168.1.2:8081\nmodality = llm\n"
               "env = A=1\n",
               &models, &error));

  // Names.
  assert(IsWorkerEnvName("HIP_DEVICE_LIB_PATH") && IsWorkerEnvName("a.b-c"));
  assert(!IsWorkerEnvName("") && !IsWorkerEnvName("A=B") &&
         !IsWorkerEnvName("A B") && !IsWorkerEnvName("9A"));
  assert(IsReservedWorkerEnv("HOST") && IsReservedWorkerEnv("port") &&
         IsReservedWorkerEnv("Gufo_Host") && IsReservedWorkerEnv("GUFO_PORT"));
  assert(!IsReservedWorkerEnv("HIP_PATH") &&
         !IsReservedWorkerEnv("GPU_MAX_HW_QUEUES"));
  // Secrets: the value never shows.
  for (const char* name : {"API_KEY", "hf_token", "MySecret", "DB_PASSWORD",
                           "PASSWD", "AWS_CREDENTIALS"}) {
    assert(IsSecretEnvName(name));
    assert(WorkerEnvText(name, "geheim") == std::string(name) + "=<hidden>");
  }
  assert(!IsSecretEnvName("HIP_DEVICE_LIB_PATH") && !IsSecretEnvName("PATH"));
  assert(WorkerEnvText("AMD_LOG_LEVEL", "3") == "AMD_LOG_LEVEL=3");

  // {exe-dir}: the folder of the program, every occurrence, nothing else.
  const std::filesystem::path program =
      std::filesystem::path("root") / "muse" / "gufo.exe";
  const std::string dir = (std::filesystem::path("root") / "muse").string();
  assert(ExpandWorkerEnv("{exe-dir}", program) == dir);
  assert(ExpandWorkerEnv("a;{exe-dir}/x;{exe-dir}", program) ==
         "a;" + dir + "/x;" + dir);
  assert(ExpandWorkerEnv("rel/path {exe} {EXE-DIR}", program) ==
         "rel/path {exe} {EXE-DIR}");
  assert(ExpandWorkerEnv("", program).empty());
}

int main() {
  TestWorkerEnv();
  gufo::cli::SetServeArgvValidator(&RejectBogus);
  TestReportedModality();
  TestVoiceConvertRouting();
  TestServedNameAliases();
#if !GUFO_ROUTER_FORK_SERVE
  TestLocalOmniRejected();
#endif
  TestHappyPath();
  TestErrors();
  TestCrlfAndBomMatchLf();
  TestEmptyModelsDirPassesValuesThrough();
  TestNamedPathValues();
  TestIsReservedKey();
  TestRemoteSection();
  TestRemoteErrors();
  TestSwitchableTwin();
  TestRemoteOnlyForkModalities();
  TestParseRemoteUrl();
  std::cout << "All router preset tests passed.\n";
  return 0;
}
