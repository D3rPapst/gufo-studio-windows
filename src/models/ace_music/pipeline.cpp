// Written with AI assistance (Claude Code). Prompt texts and stage rules
// follow acemusic/lm/contract.py, conditions.py and stages.py (Apache-2.0).
#include "src/models/ace_music/pipeline.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <sstream>

#include "src/models/ace_music/sampler.hpp"

namespace gufo::models::ace_music {
namespace {

using Clock = std::chrono::steady_clock;
double Since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

std::string Trim(const std::string& s) {
  const auto b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const auto e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

std::string StripBom(std::string s) {
  if (s.rfind("\xEF\xBB\xBF", 0) == 0) s.erase(0, 3);
  return s;
}

std::vector<std::string> Lines(const std::string& s) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : s) {
    if (c == '\n') {
      out.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(c);
    }
  }
  out.push_back(cur);
  return out;
}

// First `n` code points of UTF-8 text.
std::string CutCodePoints(const std::string& s, std::size_t n) {
  std::size_t count = 0, i = 0;
  while (i < s.size() && count < n) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    i += c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    ++count;
  }
  return s.substr(0, std::min(i, s.size()));
}

std::string MetaText(const std::string& v) {
  const std::string t = Trim(v);
  if (t.empty() || t == "-1" || t == "None" || t == "none" || t == "null" || t == "N/A") return "N/A";
  return t;
}

std::string Unquote(std::string v) {
  v = Trim(v);
  if (v.size() >= 2 && v.front() == '\'' && v.back() == '\'') {
    v = v.substr(1, v.size() - 2);
    std::string out;
    for (std::size_t i = 0; i < v.size(); ++i) {
      out.push_back(v[i]);
      if (v[i] == '\'' && i + 1 < v.size() && v[i + 1] == '\'') ++i;
    }
    return out;
  }
  if (v.size() >= 2 && v.front() == '"' && v.back() == '"') return v.substr(1, v.size() - 2);
  return v;
}

}  // namespace

bool IsInstrumentalLyric(const std::string& lyrics) {
  for (const auto& raw : Lines(lyrics)) {
    const std::string line = Trim(raw);
    if (line.empty()) continue;
    // Lines made only of [section] tags (and [mm:ss] marks) carry no words.
    bool only_tags = line.front() == '[';
    std::size_t i = 0;
    while (only_tags && i < line.size()) {
      if (line[i] == ' ') {
        ++i;
        continue;
      }
      if (line[i] != '[') {
        only_tags = false;
        break;
      }
      const auto close = line.find(']', i);
      if (close == std::string::npos) {
        only_tags = false;
        break;
      }
      i = close + 1;
    }
    if (!only_tags) return false;
  }
  return true;
}

std::string PrepareUserPrompt(const std::string& caption_in, const std::string& lyrics_in) {
  const std::string caption = Trim(StripBom(caption_in));
  std::string lyrics = StripBom(lyrics_in);
  std::string norm;
  for (std::size_t i = 0; i < lyrics.size(); ++i) {
    if (lyrics[i] == '\r') {
      norm.push_back('\n');
      if (i + 1 < lyrics.size() && lyrics[i + 1] == '\n') ++i;
    } else {
      norm.push_back(lyrics[i]);
    }
  }
  std::string joined;
  const auto lines = Lines(norm);
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i) joined.push_back('\n');
    joined += Trim(lines[i]);
  }
  // splitlines() drops a trailing empty line.
  while (!joined.empty() && joined.back() == '\n') joined.pop_back();
  if (IsInstrumentalLyric(joined)) joined = "[Instrumental]";
  return CutCodePoints("# Caption\n" + caption + "\n\n# Lyric\n" + joined + "\n", 4096);
}

std::string BuildChatPrompt(const std::string& user) {
  std::string system = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
  return "<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + user +
         "<|im_end|>\n<|im_start|>assistant\n";
}

PlanFields ParsePlan(const std::string& plan) {
  std::string body = plan;
  if (const auto a = body.find("<think>"); a != std::string::npos) body = body.substr(a + 7);
  if (const auto b = body.find("</think>"); b != std::string::npos) body = body.substr(0, b);
  PlanFields p;
  std::string key, value;
  auto flush = [&]() {
    if (key.empty()) return;
    const std::string v = Unquote(value);
    if (key == "caption") p.caption = v;
    else if (key == "bpm") p.bpm = v;
    else if (key == "keyscale") p.keyscale = v;
    else if (key == "timesignature") p.timesignature = v;
    else if (key == "language") p.language = v;
    else if (key == "duration") {
      try {
        p.duration = std::stod(v);
      } catch (...) {
      }
    }
    key.clear();
    value.clear();
  };
  for (const auto& line : Lines(body)) {
    if (line.empty()) continue;
    if (line[0] != ' ' && line[0] != '\t') {
      const auto colon = line.find(':');
      if (colon != std::string::npos) {
        flush();
        key = Trim(line.substr(0, colon));
        value = Trim(line.substr(colon + 1));
        continue;
      }
    }
    if (!key.empty()) value += (value.empty() ? "" : " ") + Trim(line);
  }
  flush();
  const std::string c = Trim(p.caption);
  if (c == "N/A" || c == "none" || c == "null" || c == "None") p.caption.clear();
  return p;
}

std::string ReplacePlanField(const std::string& plan, const std::string& key,
                             const std::string& value) {
  const auto end = plan.find("</think>");
  const std::size_t start = plan.find("<think>") == std::string::npos ? 0 : plan.find("<think>") + 7;
  std::string body = plan.substr(start, end == std::string::npos ? std::string::npos : end - start);
  const auto lines = Lines(body);
  std::string out;
  bool done = false, skipping = false;
  for (std::size_t i = 0; i < lines.size(); ++i) {
    const auto& line = lines[i];
    if (skipping && !line.empty() && (line[0] == ' ' || line[0] == '\t')) continue;
    skipping = false;
    std::string text = line;
    if (!done && line.rfind(key + ":", 0) == 0) {
      text = key + ": " + value;
      done = true;
      skipping = true;
    }
    if (i) out.push_back('\n');
    out += text;
  }
  if (!done) {
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    out += "\n" + key + ": " + value + "\n";
  }
  return plan.substr(0, start) + out + (end == std::string::npos ? "" : plan.substr(end));
}

void FormatCondition(const Condition& c, std::string* prompt, std::string* lyric) {
  std::string ts = MetaText(c.timesignature);
  if (ts != "N/A") {
    if (const auto at = ts.find("time signature"); at != std::string::npos) ts.erase(at, 14);
    ts = Trim(ts);
    if (ts.empty()) ts = "N/A";
  }
  std::ostringstream meta;
  meta << "- bpm: " << MetaText(c.bpm) << "\n- timesignature: " << ts
       << "\n- keyscale: " << MetaText(c.keyscale)
       << "\n- duration: " << static_cast<long>(std::ceil(c.duration)) << " seconds\n";
  *prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\n" +
            c.caption + "\n\n# Metas\n" + meta.str() + "<|endoftext|>\n";
  *lyric = "# Languages\n" + c.language + "\n\n# Lyric\n" + c.lyrics + "<|endoftext|>\n";
}

SongPipeline::~SongPipeline() {
  if (stream_ != nullptr) (void)hipStreamDestroy(stream_);
}

bool SongPipeline::Load(const std::filesystem::path& models, const PipelineOptions& o,
                        std::string* error) {
  try {
    lm_tok_ = std::make_unique<Tokenizer>(models / "lm" / "tokenizer.json", 248077);
    dit_tok_ = std::make_unique<Tokenizer>(models / "dit" / "tokenizer" / "tokenizer.json");
  } catch (const std::exception& e) {
    return ace_step::Fail(error, std::string("ACE Music tokenizer: ") + e.what());
  }
  const auto first = lm_tok_->Find("<|00000|>"), last = lm_tok_->Find("<|32767|>"),
             eos = lm_tok_->Find("<|endoftext|>"), im_end = lm_tok_->Find("<|im_end|>"),
             think = lm_tok_->Find("</think>");
  if (!first || !last || *last - *first + 1 != 32768 || !eos || !im_end || !think)
    return ace_step::Fail(error, "ACE Music tokenizer lacks the music tokens");
  music_first_ = static_cast<int>(*first);
  music_last_ = static_cast<int>(*last);
  eos_ = static_cast<int>(*eos);
  im_end_ = static_cast<int>(*im_end);
  think_end_ = static_cast<int>(*think);
  if (!ace_step::Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "stream", error))
    return false;
  gemm_ = std::make_unique<Gemm>();
  return gemm_->Init(stream_, error) &&
         lm_.Load(models / "lm", o.loop_depth, o.capacity, stream_, gemm_.get(), error) &&
         dit_.Load(models / "dit", stream_, gemm_.get(), error) &&
         decoder_.Load(models / "decoder", stream_, gemm_.get(), error);
}

bool SongPipeline::Generate(const SongRequest& req, SongResult* r, const Progress& progress,
                            const std::atomic<bool>* cancel, std::string* error) {
  auto cancelled = [&]() { return cancel && cancel->load(); };
  auto report = [&](const char* phase, double f) {
    if (progress) progress(phase, f);
  };
  *r = SongResult{};
  const std::string user = PrepareUserPrompt(req.caption, req.lyrics);
  const std::string chat = BuildChatPrompt(user + "\n\n# Reference\nnone\nuse_abc: false");
  const std::vector<int> stops = {eos_, im_end_};
  // ---- plan
  report("plan", 0);
  auto t0 = Clock::now();
  std::string plan;
  PlanFields fields;
  bool planned = false;
  for (int attempt = 0; attempt < 5 && !planned; ++attempt) {
    std::mt19937_64 rng(req.seed + static_cast<std::uint64_t>(attempt) * 1000003ULL);
    lm_.Reset();
    TokenRecipe recipe;
    recipe.temperature = 1.0f;
    recipe.top_k = 30;
    recipe.top_p = 0.9f;
    recipe.block_first = music_first_;
    recipe.block_last = music_last_;
    recipe.stops = stops;
    recipe.stops.push_back(think_end_);
    const auto prefix = lm_tok_->Encode(chat);
    r->prompt_tokens = static_cast<int>(prefix.size());
    std::vector<float> logits;
    if (!lm_.Feed(prefix, 0, lm_.vocab(), &logits, error)) return false;
    std::vector<std::uint32_t> ids;
    std::vector<int> history;
    int stop = -1;
    for (int n = 0; n < 1024; ++n) {
      if (cancelled()) return ace_step::Fail(error, "cancelled");
      const int tok = SampleToken(logits, recipe, history, rng);
      if (std::find(recipe.stops.begin(), recipe.stops.end(), tok) != recipe.stops.end()) {
        stop = tok;
        break;
      }
      ids.push_back(static_cast<std::uint32_t>(tok));
      history.push_back(tok);
      if (!lm_.Feed({static_cast<std::uint32_t>(tok)}, 0, lm_.vocab(), &logits, error)) return false;
    }
    r->plan_tokens += static_cast<int>(ids.size());
    plan = lm_tok_->Decode(ids);
    if (stop == think_end_) plan += "</think>";
    if (plan.find("<think>") == std::string::npos || plan.find("</think>") == std::string::npos) continue;
    plan = plan.substr(0, plan.find("</think>") + 8);
    fields = ParsePlan(plan);
    planned = fields.duration.has_value() || req.duration > 0;
  }
  if (!planned) return ace_step::Fail(error, "the language model did not write a usable plan");
  double duration = req.duration > 0 ? req.duration
                                     : std::max(30.0, std::min(*fields.duration, 600.0));
  duration = std::min(duration, static_cast<double>(req.max_seconds));
  if (!fields.duration || *fields.duration != duration) {
    std::ostringstream d;
    d << duration;
    plan = ReplacePlanField(plan, "duration", d.str());
  }
  r->plan = plan;
  r->duration = duration;
  r->plan_seconds = Since(t0);
  // ---- music tokens
  report("music", 0);
  t0 = Clock::now();
  // Budget as contract.code_generation_budget: the requested length, or the
  // maximum when the plan chose it; the song ends at the end token.
  int limit = MusicTokenBudget(req.duration, req.max_seconds);
  {
    TokenRecipe recipe;
    recipe.temperature = 1.0f;
    recipe.top_k = 100;
    recipe.top_p = 0.95f;
    recipe.penalty = 1.2f;
    recipe.window = 50;
    const int range_first = std::min({eos_, im_end_, music_first_});
    recipe.first = range_first;
    recipe.allow_first = music_first_;
    recipe.allow_last = music_last_;
    recipe.stops = stops;
    const int count = music_last_ - range_first + 1;
    const std::vector<std::uint32_t> prefix = lm_tok_->Encode(chat + plan + "\n\n");
    // The LM context holds the prompt and every music token.
    limit = std::min(limit, lm_.capacity() - static_cast<int>(prefix.size()) - 1);
    if (limit < 2) return ace_step::Fail(error, "ACE Music LM context is too small for the song");
    // RepeatGuard (stages.py): 16 equal music ids in a row stop the stage;
    // it goes on from before the run with seed + 1 + recoveries, at most
    // three times.
    for (int recoveries = 0;; ++recoveries) {
      std::mt19937_64 rng(req.seed + 1 + static_cast<std::uint64_t>(recoveries));
      lm_.Reset();
      std::vector<std::uint32_t> feed = prefix;
      std::vector<int> history;
      for (const int code : r->codes) {
        feed.push_back(static_cast<std::uint32_t>(code + music_first_));
        history.push_back(code + music_first_);
      }
      std::vector<float> logits;
      if (!lm_.Feed(feed, range_first, count, &logits, error))
        return false;
      RepeatRun run(RepeatLimit(recipe));
      bool tripped = false;
      for (int n = static_cast<int>(r->codes.size()); n < limit; ++n) {
        if (cancelled()) return ace_step::Fail(error, "cancelled");
        const int tok = SampleToken(logits, recipe, history, rng);
        if (tok < music_first_ || tok > music_last_) break;
        history.push_back(tok);
        r->codes.push_back(tok - music_first_);
        if (run.Push(tok)) {
          tripped = true;
          break;
        }
        if ((n & 31) == 0)
          report("music", std::min(1.0, static_cast<double>(n) / std::max(1.0, duration * 25)));
        if (n + 1 < limit &&
            !lm_.Feed({static_cast<std::uint32_t>(tok)}, range_first, count, &logits, error))
          return false;
      }
      if (!tripped) break;
      r->codes.resize(r->codes.size() - static_cast<std::size_t>(run.length()));
      if (recoveries >= kRepeatRecoveries)
        return ace_step::Fail(
            error, "the language model wrote music token " + std::to_string(run.token()) + " " +
                       std::to_string(run.length()) + " times in a row, " +
                       std::to_string(recoveries + 1) + " times in this song");
      r->repeat_recoveries = recoveries + 1;
    }
  }
  r->music_seconds = Since(t0);
  if (r->codes.size() < 2) return ace_step::Fail(error, "the language model wrote no music tokens");
  // ---- DiT
  report("diffusion", 0);
  t0 = Clock::now();
  Condition c;
  c.caption = fields.caption.empty() ? Trim(req.caption) : fields.caption;
  c.lyrics = req.lyrics;
  c.duration = duration;
  c.bpm = fields.bpm;
  c.timesignature = fields.timesignature;
  c.keyscale = fields.keyscale;
  {
    std::string words = req.lyrics;
    for (std::size_t a; (a = words.find('[')) != std::string::npos;) {
      const auto b = words.find(']', a);
      words.replace(a, b == std::string::npos ? std::string::npos : b - a + 1, " ");
    }
    std::string first = Trim(fields.language.substr(0, fields.language.find(',')));
    static const char* kNone[] = {"unknown", "und", "zxx", "None", "none", "null", "N/A"};
    for (const char* n : kNone)
      if (first == n) first.clear();
    if (Trim(words).empty()) c.language = "zxx";
    else if (!first.empty()) c.language = first;
    else if (!req.language.empty()) c.language = req.language;
    else c.language = "en";
  }
  r->caption = c.caption;
  r->language = c.language;
  FormatCondition(c, &r->dit_prompt, &r->dit_lyric);
  auto prompt_ids = dit_tok_->Encode(r->dit_prompt);
  auto lyric_ids = dit_tok_->Encode(r->dit_lyric);
  if (prompt_ids.size() > 512) prompt_ids.resize(512);
  if (lyric_ids.size() > 2048) lyric_ids.resize(2048);
  std::vector<float> latent;
  if (!dit_.Encode(prompt_ids, lyric_ids, error) ||
      !dit_.Generate(r->codes, req.seed, req.steps, req.sampler, &latent, error))
    return false;
  r->dit_seconds = Since(t0);
  if (cancelled()) return ace_step::Fail(error, "cancelled");
  report("decode", 0);
  t0 = Clock::now();
  if (!decoder_.Decode(latent, &r->pcm, error)) return false;
  r->decode_seconds = Since(t0);
  report("done", 1);
  return true;
}

}  // namespace gufo::models::ace_music
