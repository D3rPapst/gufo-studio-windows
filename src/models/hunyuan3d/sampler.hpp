// Hunyuan3D-2.1: flow-matching schedule (FlowMatchEulerDiscreteScheduler with the pipeline's
// sigmas = linspace(0, 1, steps)), the timestep handed to the DiT, and PyTorch's CPU
// torch.randn so a seed reproduces the reference pipeline's start noise
// (diffusers randn_tensor on a CPU generator, dtype float16).
// AI-assisted (Claude Code), 2026-12-03.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "src/models/hunyuan3d/config.hpp"

namespace gufo::hunyuan3d {

// sigma_i = i / (steps - 1) (numpy linspace in float64, stored as float32), then 1.
inline std::vector<float> flow_sigmas(int steps) {
    std::vector<float> s;
    s.reserve(static_cast<std::size_t>(steps) + 1);
    for (int i = 0; i < steps; ++i)
        s.push_back(steps == 1 ? 0.f : static_cast<float>(static_cast<double>(i) / static_cast<double>(steps - 1)));
    s.push_back(1.f);
    return s;
}

// IEEE half round trip (round to nearest even), for the reference's float16 timestep and noise.
inline float round_half(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, 4);
    const std::uint32_t sign = x & 0x80000000u;
    std::uint32_t a = x & 0x7FFFFFFFu;
    std::uint16_t h;
    if (a >= 0x7F800000u) {
        h = static_cast<std::uint16_t>(a > 0x7F800000u ? 0x7E00u : 0x7C00u);
    } else if (a >= 0x47800000u) {  // >= 65536 rounds to inf
        h = 0x7C00u;
    } else if (a < 0x38800000u) {  // subnormal half (or zero)
        const float v = std::fabs(f) * 16777216.f;  // 2^24: units of the smallest subnormal
        h = static_cast<std::uint16_t>(std::nearbyint(v));
    } else {
        const std::uint32_t mant = a & 0x7FFFFFu;
        std::uint32_t r = ((a >> 23) - 112u) << 10 | (mant >> 13);
        const std::uint32_t rest = mant & 0x1FFFu;
        if (rest > 0x1000u || (rest == 0x1000u && (r & 1u))) ++r;
        h = static_cast<std::uint16_t>(r);
    }
    // back to float
    const std::uint32_t e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float out;
    if (e == 0) {
        out = std::ldexp(static_cast<float>(m), -24);
    } else if (e == 31) {
        out = m ? NAN : INFINITY;
    } else {
        const std::uint32_t bits = ((e + 112u) << 23) | (m << 13);
        std::memcpy(&out, &bits, 4);
    }
    return sign ? -out : out;
}

// The DiT input for step i: timesteps = sigma * 1000 (float32), then (float16) t / 1000.
inline float flow_timestep(const std::vector<float>& sigmas, int i) {
    const float t16 = round_half(sigmas[static_cast<std::size_t>(i)] * static_cast<float>(Config::train_timesteps));
    return round_half(t16 / static_cast<float>(Config::train_timesteps));
}

// x <- x + (sigma_{i+1} - sigma_i) * v
inline void euler_step(std::vector<float>& x, const std::vector<float>& v, const std::vector<float>& sigmas, int i) {
    const float dt = sigmas[static_cast<std::size_t>(i) + 1] - sigmas[static_cast<std::size_t>(i)];
    for (std::size_t k = 0; k < x.size(); ++k) x[k] += dt * v[k];
}

// torch.randn(count, generator=torch.Generator('cpu').manual_seed(seed)) for count >= 16
// (ATen normal_fill): mt19937 24-bit uniforms, Box-Muller on blocks of 16 (u1 = 1 - u[j],
// u2 = u[j + 8]); a ragged tail redraws the last 16 values. With `half` every value is
// rounded to float16 like torch.randn(..., dtype=torch.float16) on the CPU.
inline std::vector<float> torch_randn(std::size_t count, std::uint64_t seed, bool half) {
    std::vector<float> d(count);
    std::mt19937 mt(static_cast<std::uint32_t>(seed));
    auto uniform = [&]() { return static_cast<float>(static_cast<double>(mt() & ((1u << 24) - 1u)) * (1.0 / 16777216.0)); };
    auto fill16 = [](float* p) {
        for (int j = 0; j < 8; ++j) {
            const float u1 = 1.f - p[j], u2 = p[j + 8];
            const float radius = std::sqrt(-2.f * std::log(u1));
            const float theta = static_cast<float>(2.0 * 3.14159265358979323846 * static_cast<double>(u2));
            p[j] = radius * std::cos(theta);
            p[j + 8] = radius * std::sin(theta);
        }
    };
    if (count < 16) {  // ATen's serial path is not reproduced; still a valid normal sample
        for (auto& v : d) {
            const float u1 = 1.f - uniform(), u2 = uniform();
            v = std::sqrt(-2.f * std::log(u1)) * std::cos(static_cast<float>(6.283185307179586 * static_cast<double>(u2)));
        }
    } else {
        for (auto& v : d) v = uniform();
        for (std::size_t i = 0; i + 16 <= count; i += 16) fill16(d.data() + i);
        if (count % 16 != 0) {
            float* tail = d.data() + count - 16;
            for (int j = 0; j < 16; ++j) tail[j] = uniform();
            fill16(tail);
        }
    }
    if (half)
        for (auto& v : d) v = round_half(v);
    return d;
}

}  // namespace gufo::hunyuan3d
