#ifndef GUFO_MODELS_FISH_DRAMA3_CHUNKING_HPP_
#define GUFO_MODELS_FISH_DRAMA3_CHUNKING_HPP_

#include <cstddef>
#include <deque>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "src/models/fish_drama3/prompt.hpp"

// Long-text chunking for Drama 3, ported from fish-speech 0f8a12e8
// fish_speech/models/text2semantic/fish_omni/chunking.py: chunks of about 300
// UTF-8 bytes with at most 3 speakers, cut at sentence ends, then clause marks,
// then spaces, then raw length; <|...|> tokens, paired <tag>...</tag> spans and
// [bracketed] cues stay whole. Each chunk is generated on its own; the first
// chunk and the latest one go back into the next prompt as history.
namespace gufo::models::fish_drama3 {

inline constexpr std::size_t kDrama3ChunkBytes = 300;
inline constexpr std::size_t kDrama3ChunkMaxSpeakers = 3;
inline constexpr std::size_t kDrama3HistoryRecentTurns = 1;

/// split_by_length: [] for blank text, the text unchanged when it fits,
/// otherwise white-space-stripped chunks of about `length` bytes. Text that
/// is not valid UTF-8 comes back as one chunk.
[[nodiscard]] std::vector<std::string> SplitDrama3ByLength(
    const std::string& text, std::size_t length = kDrama3ChunkBytes);

/// parse_speaker_segments: (speaker id, text) per <|speaker:N|> segment; text
/// before the first tag is speaker "0"; blank segments are dropped.
[[nodiscard]] std::vector<std::pair<std::string, std::string>>
ParseDrama3SpeakerSegments(const std::string& text);

/// split_drama3_text: generation chunks in order. Tagged text is regrouped
/// into "<|speaker:N|> piece" lines joined by '\n'.
[[nodiscard]] std::vector<std::string> SplitDrama3Text(
    const std::string& text, std::size_t max_bytes = kDrama3ChunkBytes,
    std::size_t max_speakers = kDrama3ChunkMaxSpeakers);

/// Drama3History: the first chunk stays pinned, plus the latest
/// `recent_turns` chunks.
class Drama3History {
public:
  explicit Drama3History(std::size_t recent_turns = kDrama3HistoryRecentTurns)
      : recent_turns_(recent_turns) {}

  void Push(Drama3Take take);

  /// Histories to try, longest first: drop the oldest recent turns, then the
  /// pinned one, ending with no history.
  [[nodiscard]] std::vector<std::vector<Drama3Take>> Candidates() const;

private:
  std::size_t recent_turns_;
  std::optional<Drama3Take> pinned_;
  std::deque<Drama3Take> recent_;
};

}  // namespace gufo::models::fish_drama3

#endif  // GUFO_MODELS_FISH_DRAMA3_CHUNKING_HPP_
