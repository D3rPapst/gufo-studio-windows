#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

namespace gufo::models::qwen4_35b_a3b {

bool IsSha256Hex(std::string_view value) noexcept;

std::vector<std::uint8_t> Qwen4CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view mtp_fingerprint,
    bool has_mtp, std::uint32_t max_context, std::uint32_t max_draft_tokens,
    std::uint32_t decode_concurrency, std::string_view position_policy);

std::vector<std::uint8_t> Qwen4ProcessIdentity(
    const void* model, std::uint32_t max_context, bool use_mtp,
    std::uint32_t max_draft_tokens, std::uint32_t decode_concurrency);

}  // namespace gufo::models::qwen4_35b_a3b

namespace gufo::server {
using models::qwen4_35b_a3b::Qwen4CompatibilityIdentity;
using models::qwen4_35b_a3b::Qwen4ProcessIdentity;
}  // namespace gufo::server
