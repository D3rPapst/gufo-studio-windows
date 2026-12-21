#include "src/models/ace_step/sampler.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <vector>
#include <string_view>
#include <initializer_list>

namespace gufo::models::ace_step {
namespace {

constexpr int kLatents = 64;

std::string Lower(std::string_view text) {
  std::string out(text);
  for (char& c : out)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

std::string Upper(std::string_view text) {
  std::string out(text);
  for (char& c : out)
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  return out;
}

// torch.linspace(a, b, n + 2)[1:-1]: n interior points.
std::vector<float> Interior(double a, double b, std::size_t n) {
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i)
    out[i] = static_cast<float>(a + (b - a) * double(i + 1) / double(n + 1));
  return out;
}

}  // namespace

std::string_view MusicTaskName(MusicTask task) {
  switch (task) {
    case MusicTask::kText2Music:
      return "text2music";
    case MusicTask::kRepaint:
      return "repaint";
    case MusicTask::kCover:
      return "cover";
    case MusicTask::kCoverNoFsq:
      return "cover-nofsq";
    case MusicTask::kExtract:
      return "extract";
    case MusicTask::kLego:
      return "lego";
    case MusicTask::kComplete:
      return "complete";
  }
  return "text2music";
}

bool ParseMusicTask(std::string_view name, MusicTask* task) {
  const std::string key = Lower(name);
  if (key.empty() || key == "text2music") {
    *task = MusicTask::kText2Music;
  } else if (key == "repaint") {
    *task = MusicTask::kRepaint;
  } else if (key == "cover") {
    *task = MusicTask::kCover;
  } else if (key == "cover-nofsq" || key == "cover_nofsq") {
    *task = MusicTask::kCoverNoFsq;
  } else if (key == "extract") {
    *task = MusicTask::kExtract;
  } else if (key == "lego") {
    *task = MusicTask::kLego;
  } else if (key == "complete") {
    *task = MusicTask::kComplete;
  } else {
    return false;
  }
  return true;
}

std::string_view DitVariantName(DitVariant variant) {
  switch (variant) {
    case DitVariant::kTurbo:
      return "turbo";
    case DitVariant::kSft:
      return "sft";
    case DitVariant::kBase:
      return "base";
  }
  return "turbo";
}

bool ParseDitVariant(std::string_view name, DitVariant* variant) {
  const std::string key = Lower(name);
  if (key == "turbo")
    *variant = DitVariant::kTurbo;
  else if (key == "sft")
    *variant = DitVariant::kSft;
  else if (key == "base")
    *variant = DitVariant::kBase;
  else
    return false;
  return true;
}

bool GuessDitVariant(std::string_view text, DitVariant* variant) {
  const std::string key = Lower(text);
  if (key.find("turbo") != std::string::npos)
    *variant = DitVariant::kTurbo;
  else if (key.find("sft") != std::string::npos)
    *variant = DitVariant::kSft;
  else if (key.find("base") != std::string::npos)
    *variant = DitVariant::kBase;
  else
    return false;
  return true;
}

SamplerDefaults DefaultSampler(DitVariant variant) {
  switch (variant) {
    case DitVariant::kTurbo:
      return {8, 3.0F, 1.0F};
    case DitVariant::kSft:
      return {50, 3.0F, 7.0F};
    case DitVariant::kBase:
      return {32, 3.0F, 7.0F};
  }
  return {};
}

std::string TaskUnsupportedReason(MusicTask task, DitVariant variant) {
  if (variant == DitVariant::kBase)
    return {};
  switch (task) {
    case MusicTask::kExtract:
    case MusicTask::kLego:
    case MusicTask::kComplete:
      return "task " + std::string(MusicTaskName(task)) +
             " needs the ACE-Step 1.5 XL base model; the loaded " +
             std::string(DitVariantName(variant)) +
             " model supports text2music, repaint, cover and cover-nofsq";
    default:
      return {};
  }
}

bool TaskNeedsSource(MusicTask task) {
  return task != MusicTask::kText2Music;
}

bool TaskIsCover(MusicTask task) {
  return task == MusicTask::kCover;
}

bool TaskRepaints(MusicTask task) {
  return task == MusicTask::kRepaint || task == MusicTask::kLego;
}

std::string DefaultMusicInstruction() {
  return "Fill the audio semantic mask based on the given conditions:";
}

std::string MusicInstruction(MusicTask task, std::string_view track,
                             std::span<const std::string> track_classes) {
  switch (task) {
    case MusicTask::kText2Music:
      return DefaultMusicInstruction();
    case MusicTask::kRepaint:
      return "Repaint the mask area based on the given conditions:";
    case MusicTask::kCover:
    case MusicTask::kCoverNoFsq:
      return "Generate audio semantic tokens based on the given conditions:";
    case MusicTask::kExtract:
      return track.empty() ? "Extract the track from the audio:"
                           : "Extract the " + Upper(track) +
                                 " track from the audio:";
    case MusicTask::kLego:
      return track.empty()
                 ? "Generate the track based on the audio context:"
                 : "Generate the " + Upper(track) +
                       " track based on the audio context:";
    case MusicTask::kComplete: {
      if (track_classes.empty())
        return "Complete the input track:";
      std::string joined;
      for (const std::string& name : track_classes) {
        if (!joined.empty())
          joined += " | ";
        joined += Upper(name);
      }
      return "Complete the input track with " + joined + ":";
    }
  }
  return DefaultMusicInstruction();
}

std::vector<float> MusicTimesteps(int steps, float shift) {
  steps = std::max(steps, 1);
  std::vector<float> t(std::size_t(steps) + 1);
  for (int i = 0; i <= steps; ++i) {
    // torch.linspace(1, 0, steps + 1) in float32.
    float value = static_cast<float>(1.0 - double(i) / double(steps));
    if (i == steps)
      value = 0.0F;
    if (shift != 1.0F)
      value = shift * value / (1.0F + (shift - 1.0F) * value);
    t[std::size_t(i)] = value;
  }
  return t;
}

void ApgGuidance::Apply(std::span<const float> cond,
                        std::span<const float> uncond, float guidance_scale,
                        int frames, std::vector<float>* out) {
  const std::size_t count = std::size_t(frames) * kLatents;
  out->resize(count);
  if (cond.size() != count || uncond.size() != count) {
    std::copy(cond.begin(), cond.end(), out->begin());
    return;
  }
  if (running_.size() != count)
    running_.assign(count, 0.0);
  // diff with momentum: running = diff + momentum * running.
  std::vector<double> diff(count);
  for (std::size_t i = 0; i < count; ++i) {
    running_[i] = double(cond[i]) - double(uncond[i]) +
                  double(momentum_) * running_[i];
    diff[i] = running_[i];
  }
  // Per channel over time: norm clamp, then the orthogonal projection.
  for (int c = 0; c < kLatents; ++c) {
    double norm = 0;
    for (int f = 0; f < frames; ++f)
      norm += diff[std::size_t(f) * kLatents + c] *
              diff[std::size_t(f) * kLatents + c];
    norm = std::sqrt(norm);
    if (norm_threshold_ > 0 && norm > 0) {
      const double scale = std::min(1.0, double(norm_threshold_) / norm);
      for (int f = 0; f < frames; ++f)
        diff[std::size_t(f) * kLatents + c] *= scale;
    }
    // F.normalize(pred_cond, dim=1): v1 = cond / max(||cond||, 1e-12).
    double cond_norm = 0;
    for (int f = 0; f < frames; ++f)
      cond_norm += double(cond[std::size_t(f) * kLatents + c]) *
                   double(cond[std::size_t(f) * kLatents + c]);
    cond_norm = std::max(std::sqrt(cond_norm), 1e-12);
    double dot = 0;
    for (int f = 0; f < frames; ++f)
      dot += diff[std::size_t(f) * kLatents + c] *
             (double(cond[std::size_t(f) * kLatents + c]) / cond_norm);
    for (int f = 0; f < frames; ++f) {
      const std::size_t i = std::size_t(f) * kLatents + c;
      const double v1 = double(cond[i]) / cond_norm;
      const double parallel = dot * v1;
      const double orthogonal = diff[i] - parallel;
      (*out)[i] = static_cast<float>(double(cond[i]) +
                                     (double(guidance_scale) - 1.0) *
                                         orthogonal);
    }
  }
}

void CfgGuidance(std::span<const float> cond, std::span<const float> uncond,
                 float guidance_scale, std::vector<float>* out) {
  out->resize(cond.size());
  for (std::size_t i = 0; i < cond.size(); ++i)
    (*out)[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i]);
}

FrameRange RepaintFrames(double start_seconds, double end_seconds,
                         int frames) {
  FrameRange range;
  // int(seconds * 48000 // 1920) == floor(seconds * 25).
  int start = static_cast<int>(std::floor(start_seconds * 25.0));
  int end = static_cast<int>(std::floor(end_seconds * 25.0));
  start = std::max(0, std::min(start, frames - 1));
  end = std::max(start + 1, std::min(end, frames));
  range.start = start;
  range.end = end;
  return range;
}

void BuildRepaintContext(const FrameRange& range, int frames, bool lego,
                         std::span<const float> silence,
                         std::vector<float>* src_latents,
                         std::vector<float>* chunk_mask,
                         std::vector<std::uint8_t>* repaint_mask) {
  chunk_mask->assign(std::size_t(frames), 0.0F);
  repaint_mask->assign(std::size_t(frames), 0);
  for (int f = range.start; f < range.end && f < frames; ++f) {
    (*chunk_mask)[std::size_t(f)] = 1.0F;
    (*repaint_mask)[std::size_t(f)] = 1;
  }
  if (lego)
    return;
  for (int f = range.start; f < range.end && f < frames; ++f)
    for (int c = 0; c < kLatents; ++c) {
      const std::size_t i = std::size_t(f) * kLatents + c;
      if (i < src_latents->size() && i < silence.size())
        (*src_latents)[i] = silence[i];
    }
}

void RepaintInjection(std::span<float> x, std::span<const float> clean,
                      std::span<const std::uint8_t> mask, float t_next,
                      std::span<const float> noise) {
  for (std::size_t f = 0; f < mask.size(); ++f) {
    if (mask[f])
      continue;
    for (int c = 0; c < kLatents; ++c) {
      const std::size_t i = f * kLatents + c;
      if (i < x.size())
        x[i] = t_next * noise[i] + (1.0F - t_next) * clean[i];
    }
  }
}

std::vector<float> RepaintBlendWeights(std::span<const std::uint8_t> mask,
                                       int crossfade_frames) {
  const std::size_t frames = mask.size();
  std::vector<float> soft(frames);
  for (std::size_t f = 0; f < frames; ++f)
    soft[f] = mask[f] ? 1.0F : 0.0F;
  if (crossfade_frames <= 0)
    return soft;
  std::size_t first = frames, last = 0;
  for (std::size_t f = 0; f < frames; ++f)
    if (mask[f]) {
      first = std::min(first, f);
      last = f;
    }
  if (first == frames || (first == 0 && last + 1 == frames))
    return soft;  // all zeros or all ones
  const std::size_t left = first, right = last + 1;
  const std::size_t fs =
      left > std::size_t(crossfade_frames) ? left - crossfade_frames : 0;
  if (left > fs) {
    const auto ramp = Interior(0.0, 1.0, left - fs);
    std::copy(ramp.begin(), ramp.end(), soft.begin() + std::ptrdiff_t(fs));
  }
  const std::size_t fe = std::min(right + std::size_t(crossfade_frames), frames);
  if (fe > right) {
    const auto ramp = Interior(1.0, 0.0, fe - right);
    std::copy(ramp.begin(), ramp.end(), soft.begin() + std::ptrdiff_t(right));
  }
  return soft;
}

void RepaintBoundaryBlend(std::span<float> x, std::span<const float> clean,
                          std::span<const std::uint8_t> mask,
                          int crossfade_frames) {
  const auto weights = RepaintBlendWeights(mask, crossfade_frames);
  for (std::size_t f = 0; f < weights.size(); ++f)
    for (int c = 0; c < kLatents; ++c) {
      const std::size_t i = f * kLatents + c;
      if (i < x.size())
        x[i] = weights[f] * x[i] + (1.0F - weights[f]) * clean[i];
    }
}

RepaintConfig ResolveRepaintConfig(std::string_view mode, double strength) {
  strength = std::max(0.0, std::min(1.0, strength));
  const std::string key = Lower(mode);
  if (key == "aggressive")
    return {0.0, 0, 0.0};
  if (key == "conservative")
    return {1.0, 25, 0.05};
  const double inv = 1.0 - strength;
  // Python's round() is round-half-even.
  return {inv, static_cast<int>(std::nearbyint(25.0 * inv)), 0.05 * inv};
}

std::vector<float> WaveformCrossfadeMask(std::size_t total, std::size_t start,
                                         std::size_t end,
                                         std::size_t crossfade) {
  std::vector<float> mask(total, 0.0F);
  for (std::size_t i = start; i < end && i < total; ++i)
    mask[i] = 1.0F;
  if (crossfade == 0)
    return mask;
  const std::size_t fade_start = start > crossfade ? start - crossfade : 0;
  if (start > fade_start) {
    const auto ramp = Interior(0.0, 1.0, start - fade_start);
    std::copy(ramp.begin(), ramp.end(),
              mask.begin() + std::ptrdiff_t(fade_start));
  }
  const std::size_t fade_end = std::min(end + crossfade, total);
  if (fade_end > end) {
    const auto ramp = Interior(1.0, 0.0, fade_end - end);
    std::copy(ramp.begin(), ramp.end(), mask.begin() + std::ptrdiff_t(end));
  }
  return mask;
}

void RepaintWaveformSplice(std::vector<float>* pred_planar,
                           std::span<const float> src_planar,
                           double start_seconds, double end_seconds,
                           int sample_rate, double crossfade_seconds) {
  const std::size_t pred_samples = pred_planar->size() / 2;
  const std::size_t src_samples = src_planar.size() / 2;
  const std::size_t samples = std::min(pred_samples, src_samples);
  if (samples == 0)
    return;
  std::size_t start = static_cast<std::size_t>(
      std::max(0.0, std::floor(start_seconds * sample_rate)));
  std::size_t end = static_cast<std::size_t>(
      std::max(0.0, std::floor(end_seconds * sample_rate)));
  start = std::min(start, samples);
  end = std::max(start, std::min(end, samples));
  if (start == 0 && end >= samples)
    return;
  const auto crossfade =
      static_cast<std::size_t>(std::max(0.0, crossfade_seconds * sample_rate));
  const auto mask = WaveformCrossfadeMask(samples, start, end, crossfade);
  for (int ch = 0; ch < 2; ++ch)
    for (std::size_t i = 0; i < samples; ++i) {
      float& p = (*pred_planar)[std::size_t(ch) * pred_samples + i];
      const float s = src_planar[std::size_t(ch) * src_samples + i];
      p = mask[i] * p + (1.0F - mask[i]) * s;
    }
}

int CoverNoiseStartIndex(std::span<const float> timesteps,
                         float cover_noise_strength) {
  if (cover_noise_strength <= 0.0F || timesteps.size() < 2)
    return 0;
  const float level = 1.0F - cover_noise_strength;
  int best = 0;
  float best_distance = std::fabs(timesteps[0] - level);
  for (std::size_t i = 1; i + 1 < timesteps.size(); ++i) {
    const float distance = std::fabs(timesteps[i] - level);
    if (distance < best_distance) {
      best_distance = distance;
      best = static_cast<int>(i);
    }
  }
  return best;
}

bool ParseDcwMode(std::string_view name, std::string* mode) {
  std::string lower(name);
  for (char& c : lower)
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  if (lower != "low" && lower != "high" && lower != "double" && lower != "pix")
    return false;
  *mode = lower;
  return true;
}

bool DcwActive(const DcwConfig& config) {
  if (!config.enabled)
    return false;
  if (config.mode == "double")
    return config.scaler != 0.0F || config.high_scaler != 0.0F;
  return config.scaler != 0.0F;
}

void DcwCorrect(std::span<float> x, std::span<const float> denoised, float t,
                int frames, int channels, const DcwConfig& config) {
  if (!DcwActive(config) || frames <= 0 || channels <= 0)
    return;
  const std::size_t total = std::size_t(frames) * std::size_t(channels);
  if (x.size() < total || denoised.size() < total)
    return;
  if (config.mode == "pix") {
    for (std::size_t i = 0; i < total; ++i)
      x[i] += config.scaler * (x[i] - denoised[i]);
    return;
  }
  // DWT/IDWT with orthonormal Haar is a per-pair projection: with
  // d = x - denoised on frames (2k, 2k + 1), the low band carries
  // (d0 + d1) / 2 on both frames and the high band +-(d0 - d1) / 2, so
  // x + IDWT(sL * DWT_L(d), sH * DWT_H(d)) is applied pair by pair.
  float low = 0.0F, high = 0.0F;
  if (config.mode == "low") {
    low = t * config.scaler;
  } else if (config.mode == "high") {
    high = (1.0F - t) * config.scaler;
  } else {  // double
    low = t * config.scaler;
    high = (1.0F - t) * config.high_scaler;
  }
  const std::size_t c = std::size_t(channels);
  for (int f = 0; f < frames; f += 2) {
    float* x0 = x.data() + std::size_t(f) * c;
    const float* y0 = denoised.data() + std::size_t(f) * c;
    if (f + 1 < frames) {
      float* x1 = x0 + c;
      const float* y1 = y0 + c;
      for (std::size_t k = 0; k < c; ++k) {
        const float d0 = x0[k] - y0[k];
        const float d1 = x1[k] - y1[k];
        const float mean = 0.5F * (d0 + d1);
        const float half = 0.5F * (d0 - d1);
        x0[k] += low * mean + high * half;
        x1[k] += low * mean - high * half;
      }
    } else {
      // Odd length: zero padding, the padded output frame is dropped.
      for (std::size_t k = 0; k < c; ++k) {
        const float d = x0[k] - y0[k];
        x0[k] += (low + high) * 0.5F * d;
      }
    }
  }
}

void NormalizePeak(std::span<float> audio, float target_db) {
  float peak = 0.0F;
  for (const float v : audio)
    peak = std::max(peak, std::fabs(v));
  if (!(peak >= 1e-6F))
    return;
  const auto gain = static_cast<float>(
      std::pow(10.0, double(target_db) / 20.0) / double(peak));
  for (float& v : audio)
    v *= gain;
}

namespace {

// UTF-8 decode of one code point at `i`; advances `i`. Invalid bytes are
// returned as U+FFFD and skipped one at a time.
char32_t NextCodePoint(std::string_view s, std::size_t* i) {
  const auto b = static_cast<unsigned char>(s[*i]);
  std::size_t width = b < 0x80 ? 1 : (b >> 5) == 0x6 ? 2 : (b >> 4) == 0xe ? 3
                      : (b >> 3) == 0x1e ? 4 : 0;
  if (width == 0 || *i + width > s.size()) {
    ++*i;
    return 0xfffd;
  }
  char32_t c = width == 1 ? b : width == 2 ? (b & 0x1f) : width == 3 ? (b & 0x0f) : (b & 0x07);
  for (std::size_t k = 1; k < width; ++k) {
    const auto n = static_cast<unsigned char>(s[*i + k]);
    if ((n & 0xc0) != 0x80) {
      ++*i;
      return 0xfffd;
    }
    c = (c << 6) | (n & 0x3f);
  }
  *i += width;
  return c;
}

bool IsLatinLetter(char32_t c) {
  return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z') ||
         (c >= 0xc0 && c <= 0x24f && c != 0xd7 && c != 0xf7);
}

}  // namespace

std::string DetectLyricsLanguage(std::string_view lyrics) {
  // Drop [section] tags and (stage directions) of the lyric format.
  std::string text;
  int square = 0, round = 0;
  for (const char ch : lyrics) {
    if (ch == '[') { ++square; continue; }
    if (ch == ']') { square = std::max(0, square - 1); continue; }
    if (ch == '(') { ++round; continue; }
    if (ch == ')') { round = std::max(0, round - 1); continue; }
    if (square == 0 && round == 0)
      text.push_back(ch);
  }
  enum Script { kLatin, kHangul, kKana, kHan, kCyrillic, kGreek, kArabic,
                kHebrew, kDevanagari, kThai, kScripts };
  int counts[kScripts] = {};
  bool ukrainian = false;
  std::vector<std::string> words;
  std::string word;
  for (std::size_t i = 0; i < text.size();) {
    const char32_t c = NextCodePoint(text, &i);
    int script = -1;
    if (IsLatinLetter(c)) script = kLatin;
    else if ((c >= 0xac00 && c <= 0xd7af) || (c >= 0x1100 && c <= 0x11ff) ||
             (c >= 0x3130 && c <= 0x318f)) script = kHangul;
    else if (c >= 0x3040 && c <= 0x30ff) script = kKana;
    else if ((c >= 0x4e00 && c <= 0x9fff) || (c >= 0x3400 && c <= 0x4dbf)) script = kHan;
    else if (c >= 0x400 && c <= 0x4ff) script = kCyrillic;
    else if (c >= 0x370 && c <= 0x3ff) script = kGreek;
    else if (c >= 0x600 && c <= 0x6ff) script = kArabic;
    else if (c >= 0x590 && c <= 0x5ff) script = kHebrew;
    else if (c >= 0x900 && c <= 0x97f) script = kDevanagari;
    else if (c >= 0xe00 && c <= 0xe7f) script = kThai;
    if (script >= 0)
      ++counts[script];
    if (c == 0x456 || c == 0x457 || c == 0x454 || c == 0x491 || c == 0x406 ||
        c == 0x407 || c == 0x404 || c == 0x490)
      ukrainian = true;
    const bool apostrophe = c == U'\'' || c == 0x2019;
    if (script == kLatin || (apostrophe && !word.empty())) {
      // Lower-case ASCII and Latin-1 letters; keep the UTF-8 bytes.
      char32_t lower = c;
      if (c >= U'A' && c <= U'Z') lower = c + 32;
      else if (c >= 0xc0 && c <= 0xde && c != 0xd7) lower = c + 32;
      if (apostrophe) lower = U'\'';
      if (lower < 0x80) {
        word.push_back(static_cast<char>(lower));
      } else {
        word.push_back(static_cast<char>(0xc0 | (lower >> 6)));
        word.push_back(static_cast<char>(0x80 | (lower & 0x3f)));
      }
    } else if (!word.empty()) {
      words.push_back(word);
      word.clear();
    }
  }
  if (!word.empty())
    words.push_back(word);
  int total = 0, best = 0;
  for (int s = 0; s < kScripts; ++s) {
    total += counts[s];
    if (counts[s] > counts[best]) best = s;
  }
  if (total == 0)
    return "unknown";
  if (counts[kKana] > 0 && (best == kHan || best == kKana))
    return "ja";
  switch (best) {
    case kHangul: return "ko";
    case kHan: return "zh";
    case kKana: return "ja";
    case kCyrillic: return ukrainian ? "uk" : "ru";
    case kGreek: return "el";
    case kArabic: return "ar";
    case kHebrew: return "he";
    case kDevanagari: return "hi";
    case kThai: return "th";
    default: break;
  }
  // Latin script: frequent function words, plus letters typical of one
  // language.
  struct Language {
    const char* code;
    std::initializer_list<std::string_view> words;
  };
  static const Language kLanguages[] = {
      {"de", {"der", "die", "das", "und", "ist", "nicht", "ich", "du", "wir", "ihr",
              "ein", "eine", "mit", "f\xc3\xbcr", "auf", "dem", "den", "sich", "auch",
              "noch", "nur", "wie", "wenn", "mein", "dein", "kein", "\xc3\xbc" "ber",
              "bin", "bist", "sind", "mich", "dich", "uns", "zu", "im", "es"}},
      {"en", {"the", "and", "is", "you", "i", "my", "your", "it", "of", "to", "in",
              "that", "this", "me", "we", "be", "are", "was", "for", "with", "on",
              "all", "love", "not", "don't", "can", "i'm", "it's", "oh", "so"}},
      {"es", {"el", "los", "las", "y", "que", "en", "un", "una", "es", "yo", "tu",
              "mi", "por", "con", "para", "como", "pero", "m\xc3\xa1s", "te", "me",
              "del", "lo", "se", "coraz\xc3\xb3n"}},
      {"fr", {"le", "les", "et", "est", "je", "il", "nous", "vous", "des", "une",
              "qui", "pas", "dans", "pour", "sur", "avec", "mon", "ma", "moi", "toi",
              "c'est", "j'ai", "du", "au"}},
      {"it", {"il", "lo", "gli", "che", "di", "non", "io", "per", "come", "ma",
              "sono", "questo", "della", "nel", "mio", "tuo", "cuore", "sei", "una"}},
      {"pt", {"os", "as", "que", "em", "um", "uma", "n\xc3\xa3o", "eu", "voc\xc3\xaa",
              "meu", "minha", "com", "para", "por", "mas", "do", "da", "cora\xc3\xa7\xc3\xa3o"}},
      {"nl", {"het", "een", "en", "is", "niet", "ik", "jij", "je", "we", "zijn",
              "van", "op", "met", "voor", "maar", "dat", "mijn", "jouw", "wat"}},
  };
  constexpr int kCount = static_cast<int>(sizeof(kLanguages) / sizeof(kLanguages[0]));
  double scores[kCount] = {};
  for (const std::string& w : words)
    for (int l = 0; l < kCount; ++l)
      for (const std::string_view candidate : kLanguages[l].words)
        if (w == candidate)
          scores[l] += 1.0;
  for (const std::string& w : words) {
    if (w.find("\xc3\x9f") != std::string::npos || w.find("\xc3\xa4") != std::string::npos ||
        w.find("\xc3\xb6") != std::string::npos || w.find("\xc3\xbc") != std::string::npos)
      scores[0] += 0.5;  // de: ß ä ö ü
    if (w.find("\xc3\xb1") != std::string::npos)
      scores[2] += 0.5;  // es: ñ
    if (w.find("\xc3\xa3") != std::string::npos || w.find("\xc3\xb5") != std::string::npos ||
        w.find("\xc3\xa7\xc3\xa3") != std::string::npos)
      scores[5] += 0.5;  // pt: ã õ
    if (w.find("\xc3\xa8") != std::string::npos || w.find("\xc3\xaa") != std::string::npos)
      scores[3] += 0.25;  // fr: è ê
  }
  int top = 0, second = -1;
  for (int l = 1; l < kCount; ++l) {
    if (scores[l] > scores[top]) {
      second = top;
      top = l;
    } else if (second < 0 || scores[l] > scores[second]) {
      second = l;
    }
  }
  const double runner_up = second >= 0 ? scores[second] : 0.0;
  if (scores[top] >= 2.0 && scores[top] >= 1.5 * runner_up)
    return kLanguages[top].code;
  return "unknown";
}

}  // namespace gufo::models::ace_step
