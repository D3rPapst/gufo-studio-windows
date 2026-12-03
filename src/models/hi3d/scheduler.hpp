// Hi3D: FlowMatchHeunScheduler (schedulers/schedule.py, flow_match_heun.py), the
// zero-negative guidance schedule and the pipeline's sampling loop (_sample_latents),
// host FP32 like the original (torch float32 schedule tensors).
//   base     = linspace(1, 0, steps + 1)
//   rescaled = r b / (1 + (r - 1) b), r = 2          (TRELLIS rational rescale)
//   warped   = w s / (1 + (w - 1) s), w = clamp((19 n - 20000) / (3 n + 60000), 1, 5)
//   sigma    = sigma_min + (1 - sigma_min) warped
//   gamma    = 0.04 while warped > 0.985 else 0.002 (first `steps` entries)
//   t_i      = sigma_i (1 + gamma_i)  -- the model time (x 1000), no churn noise
//   Heun: v1 = f(x, t_i); x' = x - (t_i - sigma_{i+1}) v1; v2 = f(x', sigma_{i+1});
//         x = x - (t_i - sigma_{i+1}) (v1 + v2) / 2
// Every f is guided: positive pass, plus a pass with the all-zero condition when t >= 0.7,
// pred = neg + s (pos - neg), s = 4 (t >= 1) or 10 t^2.
// The initial noise is torch.randn([n, 32], generator=torch.Generator("cpu").manual_seed(seed))
// (mt19937, Box-Muller in blocks of 16 like at::native normal_fill; count >= 16).
// AI-assisted (Claude Code), 2026-11-29.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "src/models/hi3d/config.hpp"

namespace gufo::hi3d {

struct Schedule {
    float warp = 1.f;
    std::vector<float> sigmas;      // steps + 1
    std::vector<float> timesteps;   // steps (sigma_hat)
};

// torch.linspace(1, 0, count) in float32 (symmetric evaluation as in the CPU kernel).
inline std::vector<float> linspace_desc(int count) {
    std::vector<float> v(static_cast<std::size_t>(count));
    const float start = 1.f, end = 0.f;
    const float step = (end - start) / static_cast<float>(count - 1);
    const int half = count / 2;
    for (int i = 0; i < count; ++i)
        v[static_cast<std::size_t>(i)] =
            i < half ? start + step * static_cast<float>(i) : end - step * static_cast<float>(count - i - 1);
    return v;
}

inline float rational_rescale(float t, float factor) { return factor * t / (1.f + (factor - 1.f) * t); }

inline float token_warp(std::size_t tokens) {
    const float n = static_cast<float>(tokens);
    const float w = (19.f * n - 20000.f) / (3.f * n + 60000.f);
    return std::max(1.f, std::min(5.f, w));
}

inline Schedule make_schedule(int steps, std::size_t tokens, float sigma_min = SamplerConfig::sigma_min,
                              float time_rescale = SamplerConfig::time_rescale) {
    Schedule s;
    s.warp = token_warp(tokens);
    const std::vector<float> base = linspace_desc(steps + 1);
    s.sigmas.resize(base.size());
    s.timesteps.resize(static_cast<std::size_t>(steps));
    std::vector<float> warped(base.size());
    for (std::size_t i = 0; i < base.size(); ++i) {
        warped[i] = rational_rescale(rational_rescale(base[i], time_rescale), s.warp);
        s.sigmas[i] = sigma_min + (1.f - sigma_min) * warped[i];
    }
    for (int i = 0; i < steps; ++i) {
        const float g = warped[static_cast<std::size_t>(i)] > SamplerConfig::gamma_switch ? SamplerConfig::gamma_high
                                                                                         : SamplerConfig::gamma_low;
        s.timesteps[static_cast<std::size_t>(i)] = s.sigmas[static_cast<std::size_t>(i)] * (1.f + g);
    }
    return s;
}

// effective_guidance_scale; 1 means "positive only".
inline float guidance_scale(float t) {
    if (t >= 1.f) return SamplerConfig::guidance_first;
    if (t >= SamplerConfig::guidance_from) return SamplerConfig::guidance_quadratic * t * t;
    return 1.f;
}
inline bool needs_negative(float t) { return t >= SamplerConfig::guidance_from; }

// pos <- neg + s (pos - neg)
inline void apply_guidance(std::vector<float>* pos, const std::vector<float>& neg, float t) {
    const float s = guidance_scale(t);
    for (std::size_t k = 0; k < pos->size(); ++k) (*pos)[k] = neg[k] + s * ((*pos)[k] - neg[k]);
}

// torch.Generator("cpu").manual_seed(seed) and torch.randn(count) on it, float32 (count >= 16
// path of at::native normal_fill: uniforms from mt19937 (24-bit floats), Box-Muller on
// blocks of 16, the tail block recomputed from fresh uniforms over the last 16 entries).
// The generator state carries over between calls like the pipeline's local generator
// (pass 2 noise continues the stream of pass 1).
class TorchCpuGenerator {
public:
    explicit TorchCpuGenerator(std::uint64_t seed) : gen_(static_cast<std::uint32_t>(seed)) {}
    std::vector<float> randn(std::size_t count) {
        std::vector<float> d(count);
        if (count < 16) {
            // torch uses a different (double) path below 16 values; Hi3D never asks for that
            // (n x 32). One block of 16 keeps the function total.
            std::vector<float> block(16);
            for (auto& v : block) v = uniform();
            box_muller16(block.data());
            std::copy(block.begin(), block.begin() + static_cast<std::ptrdiff_t>(count), d.begin());
            return d;
        }
        for (std::size_t i = 0; i < count; ++i) d[i] = uniform();
        for (std::size_t i = 0; i + 16 <= count; i += 16) box_muller16(d.data() + i);
        if (count % 16 != 0) {
            float* tail = d.data() + count - 16;
            for (int i = 0; i < 16; ++i) tail[i] = uniform();
            box_muller16(tail);
        }
        return d;
    }

private:
    float uniform() {
        const std::uint32_t r = gen_();
        return static_cast<float>(r & ((1u << 24) - 1)) * static_cast<float>(1.0 / 16777216.0);
    }
    static void box_muller16(float* p) {
        for (int j = 0; j < 8; ++j) {
            const float u1 = 1.f - p[j];
            const float u2 = p[j + 8];
            const float radius = std::sqrt(-2.f * std::log(u1));
            const float theta = 2.f * static_cast<float>(3.14159265358979323846) * u2;
            p[j] = radius * std::cos(theta);
            p[j + 8] = radius * std::sin(theta);
        }
    }
    std::mt19937 gen_;
};

inline std::vector<float> torch_randn(std::size_t count, std::uint64_t seed) { return TorchCpuGenerator(seed).randn(count); }

// One guided velocity. `velocity(x, t, negative, out)` runs the transformer at model time
// 1000 t with the image condition (negative = false) or the zero condition.
using VelocityFn = std::function<bool(const std::vector<float>& x, float t, bool negative, std::vector<float>* v,
                                      std::string* error)>;

inline bool guided_velocity(const VelocityFn& f, const std::vector<float>& x, float t, std::vector<float>* v,
                            std::string* error) {
    if (!f(x, t, false, v, error)) return false;
    if (!needs_negative(t)) return true;
    std::vector<float> neg;
    if (!f(x, t, true, &neg, error)) return false;
    apply_guidance(v, neg, t);
    return true;
}

// Sampling loop of one pass: x starts as the noise and ends as the normalised latent
// (the caller applies z * std + mean). `on_step(i)` after each update (progress).
inline bool sample_heun(const VelocityFn& f, const Schedule& s, std::vector<float>* x, std::string* error,
                        const std::function<void(int)>& on_step = {}) {
    std::vector<float> v1, v2, pred(x->size());
    for (std::size_t i = 0; i < s.timesteps.size(); ++i) {
        const float t = s.timesteps[i], next = s.sigmas[i + 1];
        const float dt = t - next;
        if (!guided_velocity(f, *x, t, &v1, error)) return false;
        for (std::size_t k = 0; k < x->size(); ++k) pred[k] = (*x)[k] - dt * v1[k];
        if (!guided_velocity(f, pred, next, &v2, error)) return false;
        for (std::size_t k = 0; k < x->size(); ++k) (*x)[k] -= dt * (0.5f * (v1[k] + v2[k]));
        if (on_step) on_step(static_cast<int>(i));
    }
    return true;
}

// Model calls of one pass (for progress / time estimates).
inline int model_calls(const Schedule& s) {
    int calls = 0;
    for (std::size_t i = 0; i < s.timesteps.size(); ++i)
        calls += (needs_negative(s.timesteps[i]) ? 2 : 1) + (needs_negative(s.sigmas[i + 1]) ? 2 : 1);
    return calls;
}

}  // namespace gufo::hi3d
