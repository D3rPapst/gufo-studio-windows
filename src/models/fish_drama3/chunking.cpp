#include "src/models/fish_drama3/chunking.hpp"

#include <algorithm>
#include <cstdint>
#include <string_view>

namespace gufo::models::fish_drama3 {
namespace {

// (text, protected) like chunking.py's Piece; text as code points.
struct Piece {
  std::u32string text;
  bool is_protected = false;
};

bool DecodeUtf8(std::string_view in, std::u32string* out) {
  out->clear();
  out->reserve(in.size());
  std::size_t i = 0;
  while (i < in.size()) {
    const auto first = static_cast<unsigned char>(in[i]);
    char32_t code = 0;
    std::size_t width = 0;
    if (first < 0x80U) {
      code = first;
      width = 1;
    } else if ((first & 0xe0U) == 0xc0U) {
      code = first & 0x1fU;
      width = 2;
    } else if ((first & 0xf0U) == 0xe0U) {
      code = first & 0x0fU;
      width = 3;
    } else if ((first & 0xf8U) == 0xf0U) {
      code = first & 0x07U;
      width = 4;
    } else {
      return false;
    }
    if (i + width > in.size()) {
      return false;
    }
    for (std::size_t k = 1; k < width; ++k) {
      const auto next = static_cast<unsigned char>(in[i + k]);
      if ((next & 0xc0U) != 0x80U) {
        return false;
      }
      code = (code << 6U) | (next & 0x3fU);
    }
    out->push_back(code);
    i += width;
  }
  return true;
}

std::size_t Utf8Width(char32_t c) {
  return c < 0x80U ? 1U : c < 0x800U ? 2U : c < 0x10000U ? 3U : 4U;
}

std::size_t Utf8Len(const std::u32string& text) {
  std::size_t n = 0;
  for (const char32_t c : text) {
    n += Utf8Width(c);
  }
  return n;
}

std::string EncodeUtf8(const std::u32string& text) {
  std::string out;
  out.reserve(Utf8Len(text));
  for (const char32_t c : text) {
    if (c < 0x80U) {
      out.push_back(static_cast<char>(c));
    } else if (c < 0x800U) {
      out.push_back(static_cast<char>(0xc0U | (c >> 6U)));
      out.push_back(static_cast<char>(0x80U | (c & 0x3fU)));
    } else if (c < 0x10000U) {
      out.push_back(static_cast<char>(0xe0U | (c >> 12U)));
      out.push_back(static_cast<char>(0x80U | ((c >> 6U) & 0x3fU)));
      out.push_back(static_cast<char>(0x80U | (c & 0x3fU)));
    } else {
      out.push_back(static_cast<char>(0xf0U | (c >> 18U)));
      out.push_back(static_cast<char>(0x80U | ((c >> 12U) & 0x3fU)));
      out.push_back(static_cast<char>(0x80U | ((c >> 6U) & 0x3fU)));
      out.push_back(static_cast<char>(0x80U | (c & 0x3fU)));
    }
  }
  return out;
}

// generate.py UNICODE_WHITE_SPACE (the Unicode White_Space property).
bool IsWhiteSpace(char32_t c) {
  return (c >= 0x9U && c <= 0xdU) || c == 0x20U || c == 0x85U || c == 0xa0U ||
         c == 0x1680U || (c >= 0x2000U && c <= 0x200aU) || c == 0x2028U ||
         c == 0x2029U || c == 0x202fU || c == 0x205fU || c == 0x3000U;
}

std::u32string Strip(const std::u32string& text) {
  std::size_t begin = 0;
  std::size_t end = text.size();
  while (begin < end && IsWhiteSpace(text[begin])) {
    ++begin;
  }
  while (end > begin && IsWhiteSpace(text[end - 1])) {
    --end;
  }
  return text.substr(begin, end - begin);
}

bool IsBlank(const std::u32string& text) { return Strip(text).empty(); }

bool IsAsciiWord(char32_t c) {
  return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z') ||
         (c >= U'0' && c <= U'9') || c == U'_';
}

bool IsAsciiLetter(char32_t c) {
  return (c >= U'a' && c <= U'z') || (c >= U'A' && c <= U'Z');
}

bool StartsWith(const std::u32string& text, std::size_t at,
                std::u32string_view prefix) {
  return text.size() >= at + prefix.size() &&
         std::u32string_view(text).substr(at, prefix.size()) == prefix;
}

// End of a PROTECTED_SPAN match starting at `i`, or 0 for none:
//   <\|[^|>]*\|>  |  <([A-Za-z][\w-]*)\b[^>]*>.*?</\1>  |  \[[^\[\]]*\]
// (re.S, alternatives tried in order like Python's re).
std::size_t ProtectedSpanEnd(const std::u32string& t, std::size_t i) {
  const std::size_t n = t.size();
  if (t[i] == U'<' && i + 1 < n && t[i + 1] == U'|') {
    std::size_t j = i + 2;
    while (j < n && t[j] != U'|' && t[j] != U'>') {
      ++j;
    }
    if (j + 1 < n && t[j] == U'|' && t[j + 1] == U'>') {
      return j + 2;
    }
  }
  if (t[i] == U'<' && i + 1 < n && IsAsciiLetter(t[i + 1])) {
    std::size_t name_end = i + 2;
    while (name_end < n && (IsAsciiWord(t[name_end]) || t[name_end] == U'-')) {
      ++name_end;
    }
    // Backtrack over the greedy name like the regex engine would.
    for (std::size_t end = name_end; end >= i + 2; --end) {
      const bool word_before = IsAsciiWord(t[end - 1]);
      const bool word_after = end < n && IsAsciiWord(t[end]);
      if (word_before == word_after) {
        continue;  // no \b here
      }
      const std::size_t close = t.find(U'>', end);
      if (close == std::u32string::npos) {
        continue;
      }
      const std::u32string closing =
          U"</" + t.substr(i + 1, end - (i + 1)) + U">";
      const std::size_t found = t.find(closing, close + 1);
      if (found != std::u32string::npos) {
        return found + closing.size();
      }
    }
  }
  if (t[i] == U'[') {
    std::size_t j = i + 1;
    while (j < n && t[j] != U'[' && t[j] != U']') {
      ++j;
    }
    if (j < n && t[j] == U']') {
      return j + 1;
    }
  }
  return 0;
}

std::vector<Piece> ProtectedPieces(const std::u32string& text) {
  std::vector<Piece> pieces;
  std::size_t last = 0;
  std::size_t i = 0;
  while (i < text.size()) {
    const std::size_t end = ProtectedSpanEnd(text, i);
    if (end == 0) {
      ++i;
      continue;
    }
    if (i > last) {
      pieces.push_back({text.substr(last, i - last), false});
    }
    pieces.push_back({text.substr(i, end - i), true});
    last = end;
    i = end;
  }
  if (last < text.size()) {
    pieces.push_back({text.substr(last), false});
  }
  return pieces;
}

constexpr std::u32string_view kSentenceEnds =
    U".!?;\u3002\uff01\uff1f\uff1b\u2026\n";
constexpr std::u32string_view kClauseMarks = U",:\uff0c\uff1a\u3001";
constexpr std::u32string_view kSpaces = U" ";

bool BreaksAt(const std::u32string& text, std::size_t index,
              std::u32string_view marks) {
  if (marks.find(text[index]) == std::u32string_view::npos) {
    return false;
  }
  // Keep decimals such as 3.14 in one piece (ASCII digits; Python's
  // str.isdigit also accepts other Unicode digits).
  const auto digit = [](char32_t c) { return c >= U'0' && c <= U'9'; };
  return !(text[index] == U'.' && index > 0 && index + 1 < text.size() &&
           digit(text[index - 1]) && digit(text[index + 1]));
}

std::vector<Piece> BreakAtMarks(const std::vector<Piece>& pieces,
                                std::size_t length,
                                std::u32string_view marks) {
  std::vector<Piece> out;
  for (const Piece& piece : pieces) {
    if (piece.is_protected || Utf8Len(piece.text) <= length) {
      out.push_back(piece);
      continue;
    }
    std::size_t start = 0;
    for (std::size_t index = 0; index < piece.text.size(); ++index) {
      if (BreaksAt(piece.text, index, marks)) {
        out.push_back({piece.text.substr(start, index + 1 - start), false});
        start = index + 1;
      }
    }
    if (start < piece.text.size()) {
      out.push_back({piece.text.substr(start), false});
    }
  }
  return out;
}

std::vector<Piece> BreakByLength(const std::vector<Piece>& pieces,
                                 std::size_t length) {
  std::vector<Piece> out;
  for (const Piece& piece : pieces) {
    if (piece.is_protected || Utf8Len(piece.text) <= length) {
      out.push_back(piece);
      continue;
    }
    std::u32string current;
    std::size_t size = 0;
    for (const char32_t c : piece.text) {
      if (!current.empty() && size + Utf8Width(c) > length) {
        out.push_back({current, false});
        current.clear();
        size = 0;
      }
      current.push_back(c);
      size += Utf8Width(c);
    }
    out.push_back({current, false});
  }
  return out;
}

std::vector<std::u32string> SplitByLength32(const std::u32string& text,
                                            std::size_t length) {
  if (IsBlank(text)) {
    return {};
  }
  if (Utf8Len(text) <= length) {
    return {text};
  }
  std::vector<Piece> pieces = BreakAtMarks(ProtectedPieces(text), 0, kSentenceEnds);
  for (const auto marks : {kClauseMarks, kSpaces}) {
    pieces = BreakAtMarks(pieces, length, marks);
  }
  pieces = BreakByLength(pieces, length);

  std::vector<std::u32string> chunks;
  std::u32string current;
  for (const Piece& piece : pieces) {
    if (!current.empty() && Utf8Len(current) + Utf8Len(piece.text) > length) {
      chunks.push_back(current);
      current.clear();
    }
    current += piece.text;
  }
  chunks.push_back(current);
  std::vector<std::u32string> out;
  for (const auto& chunk : chunks) {
    std::u32string stripped = Strip(chunk);
    if (!stripped.empty()) {
      out.push_back(std::move(stripped));
    }
  }
  return out;
}

// SPEAKER_TAG_PATTERN <\|speaker:([0-9]+)\|> at `i`: end of the tag and the
// digits, or 0.
std::size_t SpeakerTagEnd(const std::u32string& t, std::size_t i,
                          std::u32string* digits) {
  static constexpr std::u32string_view kOpen = U"<|speaker:";
  if (!StartsWith(t, i, kOpen)) {
    return 0;
  }
  std::size_t j = i + kOpen.size();
  const std::size_t first = j;
  while (j < t.size() && t[j] >= U'0' && t[j] <= U'9') {
    ++j;
  }
  if (j == first || !StartsWith(t, j, U"|>")) {
    return 0;
  }
  if (digits != nullptr) {
    *digits = t.substr(first, j - first);
  }
  return j + 2;
}

// SPEAKER_TAG_PATTERN.split(text): [before, id1, body1, id2, body2, ...].
std::vector<std::u32string> SplitOnSpeakerTags(const std::u32string& t) {
  std::vector<std::u32string> parts;
  std::size_t last = 0;
  std::size_t i = 0;
  while (i < t.size()) {
    std::u32string digits;
    const std::size_t end = SpeakerTagEnd(t, i, &digits);
    if (end == 0) {
      ++i;
      continue;
    }
    parts.push_back(t.substr(last, i - last));
    parts.push_back(std::move(digits));
    last = end;
    i = end;
  }
  parts.push_back(t.substr(last));
  return parts;
}

}  // namespace

std::vector<std::string> SplitDrama3ByLength(const std::string& text,
                                             std::size_t length) {
  std::u32string wide;
  if (!DecodeUtf8(text, &wide)) {
    return {text};
  }
  std::vector<std::string> out;
  for (const auto& chunk : SplitByLength32(wide, length)) {
    out.push_back(EncodeUtf8(chunk));
  }
  return out;
}

std::vector<std::pair<std::string, std::string>> ParseDrama3SpeakerSegments(
    const std::string& text) {
  std::u32string wide;
  if (!DecodeUtf8(text, &wide)) {
    return {{"0", text}};
  }
  const auto parts = SplitOnSpeakerTags(wide);
  std::vector<std::pair<std::string, std::string>> segments;
  if (!IsBlank(parts[0])) {
    segments.emplace_back("0", EncodeUtf8(parts[0]));
  }
  for (std::size_t k = 1; k + 1 < parts.size(); k += 2) {
    if (!IsBlank(parts[k + 1])) {
      segments.emplace_back(EncodeUtf8(parts[k]), EncodeUtf8(parts[k + 1]));
    }
  }
  return segments;
}

std::vector<std::string> SplitDrama3Text(const std::string& text,
                                         std::size_t max_bytes,
                                         std::size_t max_speakers) {
  std::u32string wide;
  if (!DecodeUtf8(text, &wide)) {
    return {text};
  }
  bool tagged = false;
  for (std::size_t i = 0; i < wide.size() && !tagged; ++i) {
    tagged = SpeakerTagEnd(wide, i, nullptr) != 0;
  }
  if (!tagged) {
    return SplitDrama3ByLength(text, max_bytes);
  }

  std::vector<std::pair<std::string, std::string>> segments;
  for (const auto& [speaker, body] : ParseDrama3SpeakerSegments(text)) {
    for (const auto& piece : SplitDrama3ByLength(body, max_bytes)) {
      segments.emplace_back(speaker, "<|speaker:" + speaker + "|> " + piece);
    }
  }

  std::vector<std::string> chunks;
  std::vector<std::string> batch;
  std::vector<std::string> speakers;
  std::size_t size = 0;
  const auto join = [](const std::vector<std::string>& lines) {
    std::string joined;
    for (std::size_t k = 0; k < lines.size(); ++k) {
      if (k > 0) {
        joined.push_back('\n');
      }
      joined += lines[k];
    }
    return joined;
  };
  for (const auto& [speaker, segment] : segments) {
    bool new_speaker =
        std::find(speakers.begin(), speakers.end(), speaker) == speakers.end();
    const bool too_many_speakers = new_speaker && speakers.size() >= max_speakers;
    const bool too_long = !batch.empty() && size + segment.size() > max_bytes;
    if (too_many_speakers || too_long) {
      chunks.push_back(join(batch));
      batch.clear();
      speakers.clear();
      size = 0;
      new_speaker = true;
    }
    batch.push_back(segment);
    if (new_speaker) {
      speakers.push_back(speaker);
    }
    size += segment.size();
  }
  if (!batch.empty()) {
    chunks.push_back(join(batch));
  }
  return chunks;
}

void Drama3History::Push(Drama3Take take) {
  if (!pinned_.has_value()) {
    pinned_ = std::move(take);
    return;
  }
  if (recent_turns_ == 0) {
    return;
  }
  recent_.push_back(std::move(take));
  while (recent_.size() > recent_turns_) {
    recent_.pop_front();
  }
}

std::vector<std::vector<Drama3Take>> Drama3History::Candidates() const {
  std::vector<std::vector<Drama3Take>> out;
  for (std::size_t start = 0; start <= recent_.size(); ++start) {
    std::vector<Drama3Take> turns;
    if (pinned_.has_value()) {
      turns.push_back(*pinned_);
    }
    for (std::size_t k = start; k < recent_.size(); ++k) {
      turns.push_back(recent_[k]);
    }
    out.push_back(std::move(turns));
  }
  if (pinned_.has_value()) {
    out.emplace_back();
  }
  return out;
}

}  // namespace gufo::models::fish_drama3
