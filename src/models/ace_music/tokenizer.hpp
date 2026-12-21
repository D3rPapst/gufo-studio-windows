// ACE Music V1 Flash: Qwen3.5 byte-level BPE from tokenizer.json.
// Written with AI assistance (Claude Code).
#ifndef GUFO_MODELS_ACE_MUSIC_TOKENIZER_HPP_
#define GUFO_MODELS_ACE_MUSIC_TOKENIZER_HPP_

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/families/qwen/text/tokenizer.hpp"

namespace gufo::models::ace_music {

class Tokenizer {
public:
  /// Added tokens with an id below `special_limit` are matched in text (the
  /// music tokens above it never occur in encoded text).
  explicit Tokenizer(const std::filesystem::path& tokenizer_json,
                     std::uint32_t special_limit = 300000);
  std::vector<std::uint32_t> Encode(std::string_view input) const;
  std::string Decode(std::span<const std::uint32_t> ids) const;
  /// Id of an added token ("<|im_end|>", "</think>", "<|00000|>").
  std::optional<std::uint32_t> Find(std::string_view word) const;

private:
  std::unique_ptr<tokenization::QwenTokenizer> bpe_;
  std::unordered_map<std::string, std::uint32_t> specials_;
  std::unordered_map<std::string, std::uint32_t> added_;
  std::string pattern_;
};

}  // namespace gufo::models::ace_music
#endif  // GUFO_MODELS_ACE_MUSIC_TOKENIZER_HPP_
