// Hi3D: FP32 CPU building blocks (see ops_cpu.hpp).
// AI-assisted (Claude Code), 2026-11-29.
#include "src/models/hi3d/ops_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "src/models/hi3d/config.hpp"

namespace gufo::hi3d {

std::vector<float> transpose(const float* m, std::size_t rows, std::size_t cols) {
    std::vector<float> t(rows * cols);
    constexpr std::size_t B = 64;
#pragma omp parallel for schedule(static)
    for (std::int64_t rb = 0; rb < static_cast<std::int64_t>(rows); rb += static_cast<std::int64_t>(B))
        for (std::size_t cb = 0; cb < cols; cb += B)
            for (std::size_t r = static_cast<std::size_t>(rb); r < std::min(rows, static_cast<std::size_t>(rb) + B); ++r)
                for (std::size_t c = cb; c < std::min(cols, cb + B); ++c) t[c * rows + r] = m[r * cols + c];
    return t;
}

namespace {

// y[r, n0:n1] += sum_k x[r, k] * wt[k, n0:n1] for rows [r0, r1), k in [k0, k1).
inline void axpy_block(const float* x, int k, const float* wt, int n, float* y, int r0, int r1, int k0, int k1, int n0,
                       int n1) {
    const int len = n1 - n0;
    for (int r = r0; r < r1; ++r) {
        const float* xr = x + static_cast<std::size_t>(r) * k;
        float* yr = y + static_cast<std::size_t>(r) * n + n0;
        for (int kk = k0; kk < k1; ++kk) {
            const float a = xr[kk];
            if (a == 0.f) continue;
            const float* w = wt + static_cast<std::size_t>(kk) * n + n0;
            for (int j = 0; j < len; ++j) yr[j] += a * w[j];
        }
    }
}

}  // namespace

void gemm(const float* x, int m, int k, const float* wt, const float* b, int n, float* y, bool accumulate) {
    constexpr int MB = 8, KB = 256, NB = 512;
    if (!accumulate) {
#pragma omp parallel for schedule(static)
        for (int r = 0; r < m; ++r) {
            float* yr = y + static_cast<std::size_t>(r) * n;
            if (b) std::memcpy(yr, b, sizeof(float) * static_cast<std::size_t>(n));
            else std::memset(yr, 0, sizeof(float) * static_cast<std::size_t>(n));
        }
    } else if (b) {
#pragma omp parallel for schedule(static)
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < n; ++j) y[static_cast<std::size_t>(r) * n + j] += b[j];
    }
    if (m < 64) {
        // Few rows (time embedding, tests): split the columns.
        const int blocks = (n + NB - 1) / NB;
#pragma omp parallel for schedule(dynamic, 1)
        for (int bi = 0; bi < blocks; ++bi) {
            const int n0 = bi * NB, n1 = std::min(n, n0 + NB);
            for (int k0 = 0; k0 < k; k0 += KB) axpy_block(x, k, wt, n, y, 0, m, k0, std::min(k, k0 + KB), n0, n1);
        }
        return;
    }
    const int blocks = (m + MB - 1) / MB;
#pragma omp parallel for schedule(dynamic, 4)
    for (int bi = 0; bi < blocks; ++bi) {
        const int r0 = bi * MB, r1 = std::min(m, r0 + MB);
        for (int n0 = 0; n0 < n; n0 += NB)
            for (int k0 = 0; k0 < k; k0 += KB)
                axpy_block(x, k, wt, n, y, r0, r1, k0, std::min(k, k0 + KB), n0, std::min(n, n0 + NB));
    }
}

void sparse_conv3(const float* in, int n, int ci, const std::int32_t* neighbours, const float* wt, const float* b,
                  int co, float* out) {
    constexpr int RB = 16, CB = 64;
    const int blocks = (n + RB - 1) / RB;
#pragma omp parallel for schedule(dynamic, 8)
    for (int bi = 0; bi < blocks; ++bi) {
        const int r0 = bi * RB, r1 = std::min(n, r0 + RB);
        for (int r = r0; r < r1; ++r) {
            float* yr = out + static_cast<std::size_t>(r) * co;
            if (b) std::memcpy(yr, b, sizeof(float) * static_cast<std::size_t>(co));
            else std::memset(yr, 0, sizeof(float) * static_cast<std::size_t>(co));
        }
        for (int t = 0; t < trellis2::kTaps; ++t) {
            const float* wtap = wt + static_cast<std::size_t>(t) * ci * co;
            for (int c0 = 0; c0 < ci; c0 += CB) {
                const int c1 = std::min(ci, c0 + CB);
                for (int r = r0; r < r1; ++r) {
                    const std::int32_t src = neighbours[static_cast<std::size_t>(r) * trellis2::kTaps + t];
                    if (src < 0) continue;
                    const float* xr = in + static_cast<std::size_t>(src) * ci;
                    float* yr = out + static_cast<std::size_t>(r) * co;
                    for (int c = c0; c < c1; ++c) {
                        const float a = xr[c];
                        if (a == 0.f) continue;
                        const float* w = wtap + static_cast<std::size_t>(c) * co;
                        for (int j = 0; j < co; ++j) yr[j] += a * w[j];
                    }
                }
            }
        }
    }
}

void layer_norm(const float* x, int rows, int cols, const float* w, const float* b, float eps, float* y) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        const float* row = x + static_cast<std::size_t>(r) * cols;
        float* dst = y + static_cast<std::size_t>(r) * cols;
        double sum = 0;
        for (int c = 0; c < cols; ++c) sum += row[c];
        const double mean = sum / cols;
        double sq = 0;
        for (int c = 0; c < cols; ++c) sq += (row[c] - mean) * (row[c] - mean);
        const double inv = 1.0 / std::sqrt(sq / cols + eps);
        for (int c = 0; c < cols; ++c) {
            double v = (row[c] - mean) * inv;
            if (w) v = v * w[c] + (b ? b[c] : 0.0);
            dst[c] = static_cast<float>(v);
        }
    }
}

void group_norm_points(const float* x, std::size_t n, int c, int groups, const float* w, const float* b, float eps,
                       float* y) {
    const int cp = c / groups;
    std::vector<double> sum(static_cast<std::size_t>(groups), 0.0), sq(static_cast<std::size_t>(groups), 0.0);
#pragma omp parallel
    {
        std::vector<double> ls(static_cast<std::size_t>(groups), 0.0), lq(static_cast<std::size_t>(groups), 0.0);
#pragma omp for schedule(static)
        for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
            const float* row = x + static_cast<std::size_t>(i) * c;
            for (int g = 0; g < groups; ++g)
                for (int j = 0; j < cp; ++j) {
                    const double v = row[g * cp + j];
                    ls[static_cast<std::size_t>(g)] += v;
                    lq[static_cast<std::size_t>(g)] += v * v;
                }
        }
#pragma omp critical
        for (int g = 0; g < groups; ++g) {
            sum[static_cast<std::size_t>(g)] += ls[static_cast<std::size_t>(g)];
            sq[static_cast<std::size_t>(g)] += lq[static_cast<std::size_t>(g)];
        }
    }
    std::vector<float> mean(static_cast<std::size_t>(groups)), inv(static_cast<std::size_t>(groups));
    const double count = static_cast<double>(n) * cp + eps;
    for (int g = 0; g < groups; ++g) {
        const double m = sum[static_cast<std::size_t>(g)] / count;
        const double var = sq[static_cast<std::size_t>(g)] / count - m * m;
        mean[static_cast<std::size_t>(g)] = static_cast<float>(m);
        inv[static_cast<std::size_t>(g)] = static_cast<float>(1.0 / std::sqrt(var + eps));
    }
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(n); ++i) {
        const float* row = x + static_cast<std::size_t>(i) * c;
        float* dst = y + static_cast<std::size_t>(i) * c;
        for (int ch = 0; ch < c; ++ch) {
            const int g = ch / cp;
            dst[ch] = (row[ch] - mean[static_cast<std::size_t>(g)]) * inv[static_cast<std::size_t>(g)] * w[ch] + b[ch];
        }
    }
}

void silu(float* x, std::size_t count) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(count); ++i) x[i] = x[i] / (1.f + std::exp(-x[i]));
}

void gelu_tanh(float* x, std::size_t count) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(count); ++i) {
        const float e = x[i];
        x[i] = 0.5f * e * (1.f + std::tanh(0.7978845608028654f * (e + 0.044715f * e * e * e)));
    }
}

void gelu_erf(float* x, std::size_t count) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(count); ++i)
        x[i] = 0.5f * x[i] * (1.f + std::erf(x[i] * 0.7071067811865476f));
}

void attention(const float* q, int tq, int q_stride, const float* k, const float* v, int tk, int kv_stride, int heads,
               int d, float scale, float* out, int out_stride) {
    // K transposed per head: kt[(h*d + c) * tk + j] = k[j, h*d + c].
    const int hd = heads * d;
    std::vector<float> kt(static_cast<std::size_t>(hd) * tk);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < tk; ++j)
        for (int c = 0; c < hd; ++c)
            kt[static_cast<std::size_t>(c) * tk + j] = k[static_cast<std::size_t>(j) * kv_stride + c];
    const bool parallel = static_cast<std::int64_t>(tq) * tk * hd > 4096 * 64;
#pragma omp parallel if (parallel)
    {
        std::vector<float> s(static_cast<std::size_t>(tk));
#pragma omp for schedule(dynamic, 8) collapse(2)
        for (int i = 0; i < tq; ++i)
            for (int h = 0; h < heads; ++h) {
                const float* qi = q + static_cast<std::size_t>(i) * q_stride + static_cast<std::size_t>(h) * d;
                std::fill(s.begin(), s.end(), 0.f);
                for (int c = 0; c < d; ++c) {
                    const float a = qi[c] * scale;
                    const float* kr = kt.data() + static_cast<std::size_t>(h * d + c) * tk;
                    for (int j = 0; j < tk; ++j) s[static_cast<std::size_t>(j)] += a * kr[j];
                }
                float m = -INFINITY;
                for (int j = 0; j < tk; ++j) m = std::max(m, s[static_cast<std::size_t>(j)]);
                double sum = 0;
                for (int j = 0; j < tk; ++j) {
                    s[static_cast<std::size_t>(j)] = std::exp(s[static_cast<std::size_t>(j)] - m);
                    sum += s[static_cast<std::size_t>(j)];
                }
                const float inv = static_cast<float>(1.0 / sum);
                float* o = out + static_cast<std::size_t>(i) * out_stride + static_cast<std::size_t>(h) * d;
                for (int c = 0; c < d; ++c) o[c] = 0.f;
                for (int j = 0; j < tk; ++j) {
                    const float p = s[static_cast<std::size_t>(j)] * inv;
                    const float* vj = v + static_cast<std::size_t>(j) * kv_stride + static_cast<std::size_t>(h) * d;
                    for (int c = 0; c < d; ++c) o[c] += p * vj[c];
                }
            }
    }
}

Downsampled downsample_coords(const std::vector<Coord>& fine) {
    Downsampled d;
    const std::size_t n = fine.size();
    d.inverse.resize(n);
    if (n == 0) return d;
    int ex = 0, ey = 0, ez = 0;
    for (const Coord& c : fine) {
        ex = std::max(ex, c.x / 2 + 1);
        ey = std::max(ey, c.y / 2 + 1);
        ez = std::max(ez, c.z / 2 + 1);
    }
    std::vector<std::int64_t> code(n);
    for (std::size_t i = 0; i < n; ++i)
        code[i] = (static_cast<std::int64_t>(fine[i].x / 2) * ey + fine[i].y / 2) * ez + fine[i].z / 2;
    std::vector<std::int64_t> uniq = code;
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    d.coords.resize(uniq.size());
    for (std::size_t u = 0; u < uniq.size(); ++u) {
        const std::int64_t c = uniq[u];
        d.coords[u] = Coord{static_cast<int>(c / (static_cast<std::int64_t>(ey) * ez)), static_cast<int>((c / ez) % ey),
                            static_cast<int>(c % ez)};
    }
    for (std::size_t i = 0; i < n; ++i)
        d.inverse[i] = static_cast<std::int32_t>(std::lower_bound(uniq.begin(), uniq.end(), code[i]) - uniq.begin());
    return d;
}

void downsample_feats(const float* fine, int channels, const Downsampled& d, float* coarse) {
    const std::size_t m = d.coords.size();
    std::vector<double> acc(m * static_cast<std::size_t>(channels), 0.0);
    std::vector<int> count(m, kDownsampleMeanIncludesZero ? 1 : 0);
    for (std::size_t i = 0; i < d.inverse.size(); ++i) {
        const std::size_t u = static_cast<std::size_t>(d.inverse[i]);
        ++count[u];
        const float* src = fine + i * static_cast<std::size_t>(channels);
        double* dst = acc.data() + u * static_cast<std::size_t>(channels);
        for (int c = 0; c < channels; ++c) dst[c] += src[c];
    }
    for (std::size_t u = 0; u < m; ++u)
        for (int c = 0; c < channels; ++c)
            coarse[u * static_cast<std::size_t>(channels) + static_cast<std::size_t>(c)] =
                static_cast<float>(acc[u * static_cast<std::size_t>(channels) + static_cast<std::size_t>(c)] / count[u]);
}

void upsample_feats(const float* coarse, int channels, const std::vector<std::int32_t>& inverse, float* fine) {
#pragma omp parallel for schedule(static)
    for (std::int64_t i = 0; i < static_cast<std::int64_t>(inverse.size()); ++i)
        std::memcpy(fine + static_cast<std::size_t>(i) * channels,
                    coarse + static_cast<std::size_t>(inverse[static_cast<std::size_t>(i)]) * channels,
                    sizeof(float) * static_cast<std::size_t>(channels));
}

std::vector<std::int32_t> neighbour_table(const std::vector<Coord>& coords) {
    trellis2::VoxelHashMap map;
    map.Build(coords);
    return trellis2::build_neighbour_table(coords, map);
}

std::uint64_t morton_code(int x, int y, int z) {
    std::uint64_t key = 0;
    for (int i = 0; i < 16; ++i) {
        const std::uint64_t m = 1ull << i;
        key |= ((static_cast<std::uint64_t>(x) & m) << (2 * i + 2)) | ((static_cast<std::uint64_t>(y) & m) << (2 * i + 1)) |
               ((static_cast<std::uint64_t>(z) & m) << (2 * i));
    }
    return key;
}

}  // namespace gufo::hi3d
