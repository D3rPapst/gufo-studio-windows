// ACE Music V1 Flash listening output (src/models/ace_music/output):
// BS.1770 loudness and the -16 LUFS track gain, the 4x oversampled soft clip
// and the blockwise master, as acemusic/audio_output.py; the music-token
// budget and the RepeatGuard run rule of acemusic/lm/stages.py. CPU only.
// Written with AI assistance (Claude Code).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/ace_music/output.hpp"
#include "src/models/ace_music/sampler.hpp"

namespace am = gufo::models::ace_music;

namespace {

int failures = 0;

void Check(bool condition, const std::string& what) {
  if (!condition) {
    std::cerr << "FAIL ace_music_output_test: " << what << '\n';
    ++failures;
  }
}

std::vector<float> Sine(double hz, double amplitude, double seconds) {
  constexpr double kPi = 3.14159265358979323846;
  const auto n = static_cast<std::size_t>(seconds * am::kOutputRate);
  std::vector<float> out(2 * n);
  for (std::size_t i = 0; i < n; ++i) {
    const auto v = static_cast<float>(amplitude * std::sin(2.0 * kPi * hz * double(i) / am::kOutputRate));
    out[2 * i] = v;
    out[2 * i + 1] = v;
  }
  return out;
}

void TestLoudness() {
  // BS.1770: a 997 Hz sine at -20 dBFS (amplitude 0.1) on both channels
  // measures -20 LUFS (the K-filter's +0.69 dB at 1 kHz offsets -0.691).
  const auto tone = Sine(997.0, 0.1, 5.0);
  const double lufs = am::TrackLoudness(tone);
  Check(std::fabs(lufs + 20.0) < 0.1, "997 Hz at -20 dBFS stereo = -20 LUFS (got " +
                                          std::to_string(lufs) + ")");
  const double gain = am::TrackGain(tone);
  Check(std::fabs(20.0 * std::log10(gain) - 4.0) < 0.1, "gain to -16 LUFS is +4 dB");
  const std::vector<float> silence(2 * 48000, 0.0F);
  Check(am::TrackGain(silence) == 1.0, "silence keeps gain 1");
  // A short clip (< 400 ms) is padded to four hops.
  const auto blip = Sine(997.0, 0.5, 0.2);
  Check(std::isfinite(am::TrackLoudness(blip)), "short clip measured");
}

void TestSoftClip() {
  // Quiet audio passes the up/down filters almost unchanged.
  const auto quiet = Sine(1000.0, 0.1, 0.5);
  const auto q = am::SoftClip(quiet);
  double worst = 0.0;
  for (std::size_t i = 2 * 1000; i + 2 * 1000 < quiet.size(); ++i)
    worst = std::max(worst, std::fabs(double(q[i]) - double(quiet[i])));
  Check(worst < 1e-3, "quiet audio passes the soft clip (max diff " + std::to_string(worst) + ")");
  // Loud audio: peaks bounded by the knee's ceiling, not hard clipped flat.
  const auto loud = Sine(1000.0, 1.5, 0.5);
  const auto l = am::SoftClip(loud);
  float peak = 0.0F;
  for (const float v : l)
    peak = std::max(peak, std::fabs(v));
  Check(peak <= 1.0F && peak > 0.95F, "loud audio peaks just under full scale (" +
                                         std::to_string(peak) + ")");
}

void TestMaster() {
  // The blockwise master (4 s blocks, 70 samples of context) equals one
  // pass over a short signal and keeps the length; gain is applied.
  const auto tone = Sine(440.0, 0.2, 9.0);
  const auto master = am::ListeningMaster(tone, 2.0);
  Check(master.size() == tone.size(), "master keeps the length");
  double worst = 0.0;
  for (std::size_t i = 2 * 2000; i + 2 * 2000 < tone.size(); ++i)
    worst = std::max(worst, std::fabs(double(master[i]) - 2.0 * double(tone[i])));
  Check(worst < 2e-3, "gain 2 applied across block seams (max diff " + std::to_string(worst) + ")");
  // Corrupt decoder samples are bridged, not passed on.
  auto broken = Sine(440.0, 0.2, 1.0);
  broken[2 * 1000] = 1e9F;
  broken[2 * 1001] = std::nanf("");
  const auto fixed = am::ListeningMaster(broken, 1.0);
  bool bounded = true;
  for (const float v : fixed)
    bounded = bounded && std::isfinite(v) && std::fabs(v) <= 1.0F;
  Check(bounded, "corrupt samples bridged");
}

void TestMusicStageRules() {
  Check(am::MusicTokenBudget(0.0, 600) == 15000, "duration 0: budget of 600 s");
  Check(am::MusicTokenBudget(0.0, 240) == 6000, "duration 0 with a 240 s maximum");
  Check(am::MusicTokenBudget(45.5, 600) == 1137, "requested 45.5 s = floor(45.5 * 25)");
  am::TokenRecipe penalised;
  penalised.penalty = 1.2F;
  penalised.window = 50;
  Check(am::RepeatLimit(penalised) == 16, "limit 16 with a repetition penalty");
  Check(am::RepeatLimit(am::TokenRecipe{}) == 250, "limit 10 s without a penalty");
  am::RepeatRun run(16);
  bool tripped = false;
  for (int i = 0; i < 15; ++i)
    tripped = run.Push(7) || tripped;
  Check(!tripped && run.length() == 15, "15 equal ids do not trip");
  Check(!run.Push(8) && run.length() == 1, "another id resets the run");
  for (int i = 0; i < 15; ++i)
    tripped = run.Push(9) || tripped;
  Check(!tripped, "run of 15 after a reset");
  Check(run.Push(9) && run.length() == 16 && run.token() == 9, "the 16th equal id trips");
}

}  // namespace

int main() {
  TestLoudness();
  TestSoftClip();
  TestMaster();
  TestMusicStageRules();
  if (failures != 0) {
    std::cerr << failures << " ace_music_output_test failure(s)\n";
    return 1;
  }
  std::cout << "ace_music_output_test passed\n";
  return 0;
}
