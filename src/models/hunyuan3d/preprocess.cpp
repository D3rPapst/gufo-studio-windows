// Hunyuan3D-2.1: image preprocessing (see preprocess.hpp).
// AI-assisted (Claude Code), 2026-12-03.
#include "preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "src/models/hunyuan3d/config.hpp"

namespace gufo::hunyuan3d {
namespace {

std::uint8_t saturate_round(float v) {  // OpenCV saturate_cast<uchar>(float): cvRound (ties to even)
    const int r = static_cast<int>(std::nearbyint(v));
    return static_cast<std::uint8_t>(std::clamp(r, 0, 255));
}

struct AreaTab {
    int di, si;
    float alpha;
};

// OpenCV computeResizeAreaTab.
std::vector<AreaTab> area_tab(int ssize, int dsize, double scale) {
    std::vector<AreaTab> tab;
    for (int dx = 0; dx < dsize; ++dx) {
        const double fsx1 = dx * scale, fsx2 = fsx1 + scale;
        const double cell = std::min(scale, ssize - fsx1);
        int sx1 = static_cast<int>(std::ceil(fsx1)), sx2 = static_cast<int>(std::floor(fsx2));
        sx2 = std::min(sx2, ssize - 1);
        sx1 = std::min(sx1, sx2);
        if (sx1 - fsx1 > 1e-3) tab.push_back({dx, sx1 - 1, static_cast<float>((sx1 - fsx1) / cell)});
        for (int sx = sx1; sx < sx2; ++sx) tab.push_back({dx, sx, static_cast<float>(1.0 / cell)});
        if (fsx2 - sx2 > 1e-3)
            tab.push_back({dx, sx2, static_cast<float>(std::min(std::min(fsx2 - sx2, 1.0), cell) / cell)});
    }
    return tab;
}

// OpenCV INTER_AREA when enlarging (INTER_LINEAR with "area" coefficients), in float
// (OpenCV uses 11-bit fixed point here; differences stay below one grey level).
std::vector<std::uint8_t> resize_area_up(const std::uint8_t* src, int sw, int sh, int cn, int dw, int dh) {
    auto coeffs = [](int ssize, int dsize, std::vector<int>* ofs, std::vector<float>* f) {
        const double scale = static_cast<double>(ssize) / dsize, inv = static_cast<double>(dsize) / ssize;
        ofs->resize(static_cast<std::size_t>(dsize));
        f->resize(static_cast<std::size_t>(dsize));
        for (int d = 0; d < dsize; ++d) {
            int s = static_cast<int>(std::floor(d * scale));
            float fx = static_cast<float>((d + 1) - (s + 1) * inv);
            fx = fx <= 0 ? 0.f : fx - std::floor(fx);
            if (s >= ssize - 1) { s = ssize - 1; fx = 0.f; }
            (*ofs)[static_cast<std::size_t>(d)] = s;
            (*f)[static_cast<std::size_t>(d)] = fx;
        }
    };
    std::vector<int> xo, yo;
    std::vector<float> xf, yf;
    coeffs(sw, dw, &xo, &xf);
    coeffs(sh, dh, &yo, &yf);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(dw) * dh * cn);
    for (int y = 0; y < dh; ++y) {
        const int y0 = yo[static_cast<std::size_t>(y)], y1 = std::min(y0 + 1, sh - 1);
        const float b = yf[static_cast<std::size_t>(y)];
        for (int x = 0; x < dw; ++x) {
            const int x0 = xo[static_cast<std::size_t>(x)], x1 = std::min(x0 + 1, sw - 1);
            const float a = xf[static_cast<std::size_t>(x)];
            for (int c = 0; c < cn; ++c) {
                auto px = [&](int yy, int xx) { return static_cast<float>(src[(static_cast<std::size_t>(yy) * sw + xx) * cn + c]); };
                const float top = px(y0, x0) * (1 - a) + px(y0, x1) * a;
                const float bot = px(y1, x0) * (1 - a) + px(y1, x1) * a;
                out[(static_cast<std::size_t>(y) * dw + x) * cn + c] = saturate_round(top * (1 - b) + bot * b);
            }
        }
    }
    return out;
}

// OpenCV interpolateCubic (A = -0.75), float.
void cubic_coeffs(float x, float* c) {
    const float A = -0.75f;
    c[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    c[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    c[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    c[3] = 1.f - c[0] - c[1] - c[2];
}

}  // namespace

std::vector<std::uint8_t> resize_area_u8(const std::uint8_t* src, int sw, int sh, int cn, int dw, int dh) {
    const double sx = static_cast<double>(sw) / dw, sy = static_cast<double>(sh) / dh;
    if (sx < 1 || sy < 1) return resize_area_up(src, sw, sh, cn, dw, dh);
    const std::vector<AreaTab> xtab = area_tab(sw, dw, sx), ytab = area_tab(sh, dh, sy);
    std::vector<std::uint8_t> out(static_cast<std::size_t>(dw) * dh * cn);
    const std::size_t row = static_cast<std::size_t>(dw) * cn;
    std::vector<float> buf(row), sum(row, 0.f);
    int prev = ytab.empty() ? 0 : ytab[0].di;
    auto flush = [&](int dy) {
        for (std::size_t i = 0; i < row; ++i) out[static_cast<std::size_t>(dy) * row + i] = saturate_round(sum[i]);
    };
    for (const AreaTab& yt : ytab) {
        std::fill(buf.begin(), buf.end(), 0.f);
        const std::uint8_t* s = src + static_cast<std::size_t>(yt.si) * sw * cn;
        for (const AreaTab& xt : xtab)
            for (int c = 0; c < cn; ++c)
                buf[static_cast<std::size_t>(xt.di) * cn + c] += static_cast<float>(s[static_cast<std::size_t>(xt.si) * cn + c]) * xt.alpha;
        if (yt.di != prev) {
            flush(prev);
            for (std::size_t i = 0; i < row; ++i) sum[i] = yt.alpha * buf[i];
            prev = yt.di;
        } else {
            for (std::size_t i = 0; i < row; ++i) sum[i] += yt.alpha * buf[i];
        }
    }
    flush(prev);
    return out;
}

std::vector<std::uint8_t> resize_cubic_u8(const std::uint8_t* src, int sw, int sh, int cn, int dw, int dh) {
    constexpr int kScale = 2048;  // INTER_RESIZE_COEF_SCALE
    auto table = [](int ssize, int dsize, std::vector<int>* ofs, std::vector<short>* coef) {
        const double scale = static_cast<double>(ssize) / dsize;
        ofs->resize(static_cast<std::size_t>(dsize));
        coef->resize(static_cast<std::size_t>(dsize) * 4);
        for (int d = 0; d < dsize; ++d) {
            float f = static_cast<float>((d + 0.5) * scale - 0.5);
            const int s = static_cast<int>(std::floor(f));
            f -= static_cast<float>(s);
            float c[4];
            cubic_coeffs(f, c);
            (*ofs)[static_cast<std::size_t>(d)] = s;
            for (int k = 0; k < 4; ++k)
                (*coef)[static_cast<std::size_t>(d) * 4 + k] =
                    static_cast<short>(std::clamp(static_cast<int>(std::nearbyint(c[k] * kScale)), -32768, 32767));
        }
    };
    std::vector<int> xo, yo;
    std::vector<short> xc, yc;
    table(sw, dw, &xo, &xc);
    table(sh, dh, &yo, &yc);
    // Horizontal pass on every source row a destination row needs (all of them here).
    std::vector<int> horiz(static_cast<std::size_t>(sh) * dw * cn);
    for (int y = 0; y < sh; ++y) {
        const std::uint8_t* s = src + static_cast<std::size_t>(y) * sw * cn;
        int* h = horiz.data() + static_cast<std::size_t>(y) * dw * cn;
        for (int x = 0; x < dw; ++x)
            for (int c = 0; c < cn; ++c) {
                int acc = 0;
                for (int k = 0; k < 4; ++k) {
                    const int sx = std::clamp(xo[static_cast<std::size_t>(x)] + k - 1, 0, sw - 1);
                    acc += static_cast<int>(s[static_cast<std::size_t>(sx) * cn + c]) * xc[static_cast<std::size_t>(x) * 4 + k];
                }
                h[static_cast<std::size_t>(x) * cn + c] = acc;
            }
    }
    std::vector<std::uint8_t> out(static_cast<std::size_t>(dw) * dh * cn);
    for (int y = 0; y < dh; ++y)
        for (int i = 0; i < dw * cn; ++i) {
            long long acc = 0;
            for (int k = 0; k < 4; ++k) {
                const int sy = std::clamp(yo[static_cast<std::size_t>(y)] + k - 1, 0, sh - 1);
                acc += static_cast<long long>(horiz[static_cast<std::size_t>(sy) * dw * cn + static_cast<std::size_t>(i)]) *
                       yc[static_cast<std::size_t>(y) * 4 + k];
            }
            const long long v = (acc + (1LL << 21)) >> 22;
            out[static_cast<std::size_t>(y) * dw * cn + static_cast<std::size_t>(i)] =
                static_cast<std::uint8_t>(std::clamp<long long>(v, 0, 255));
        }
    return out;
}

std::vector<float> resize_bilinear_aa(const float* src, int channels, int sh, int sw, int dh, int dw) {
    struct Taps {
        std::vector<int> start, count;
        std::vector<float> w;  // count weights per output, padded to `stride`
        int stride = 0;
    };
    auto taps = [](int in, int out) {
        Taps t;
        const float scale = static_cast<float>(in) / static_cast<float>(out);
        const float support = scale >= 1.f ? scale : 1.f;
        const float invscale = scale >= 1.f ? 1.f / scale : 1.f;
        t.stride = static_cast<int>(std::ceil(support)) * 2 + 1;
        t.start.resize(static_cast<std::size_t>(out));
        t.count.resize(static_cast<std::size_t>(out));
        t.w.assign(static_cast<std::size_t>(out) * t.stride, 0.f);
        for (int i = 0; i < out; ++i) {
            const float center = scale * (static_cast<float>(i) + 0.5f);
            const int xmin = std::max(static_cast<int>(center - support + 0.5f), 0);
            const int xsize = std::min(static_cast<int>(center + support + 0.5f), in) - xmin;
            float total = 0.f;
            float* w = t.w.data() + static_cast<std::size_t>(i) * t.stride;
            for (int j = 0; j < xsize && j < t.stride; ++j) {
                float x = (static_cast<float>(j + xmin) - center + 0.5f) * invscale;
                x = std::fabs(x);
                w[j] = x < 1.f ? 1.f - x : 0.f;
                total += w[j];
            }
            if (total != 0.f)
                for (int j = 0; j < xsize && j < t.stride; ++j) w[j] /= total;
            t.start[static_cast<std::size_t>(i)] = xmin;
            t.count[static_cast<std::size_t>(i)] = std::min(xsize, t.stride);
        }
        return t;
    };
    const Taps tx = taps(sw, dw), ty = taps(sh, dh);
    std::vector<float> mid(static_cast<std::size_t>(channels) * sh * dw), out(static_cast<std::size_t>(channels) * dh * dw);
    for (int c = 0; c < channels; ++c)
        for (int y = 0; y < sh; ++y) {
            const float* s = src + (static_cast<std::size_t>(c) * sh + y) * sw;
            float* m = mid.data() + (static_cast<std::size_t>(c) * sh + y) * dw;
            for (int x = 0; x < dw; ++x) {
                const float* w = tx.w.data() + static_cast<std::size_t>(x) * tx.stride;
                float acc = 0.f;
                for (int j = 0; j < tx.count[static_cast<std::size_t>(x)]; ++j) acc += s[tx.start[static_cast<std::size_t>(x)] + j] * w[j];
                m[x] = acc;
            }
        }
    for (int c = 0; c < channels; ++c)
        for (int y = 0; y < dh; ++y) {
            const float* w = ty.w.data() + static_cast<std::size_t>(y) * ty.stride;
            float* o = out.data() + (static_cast<std::size_t>(c) * dh + y) * dw;
            for (int x = 0; x < dw; ++x) {
                float acc = 0.f;
                for (int j = 0; j < ty.count[static_cast<std::size_t>(y)]; ++j)
                    acc += mid[(static_cast<std::size_t>(c) * sh + static_cast<std::size_t>(ty.start[static_cast<std::size_t>(y)] + j)) * dw + x] * w[j];
                o[x] = acc;
            }
        }
    return out;
}

bool preprocess_rgba(const std::uint8_t* rgba, int width, int height, Preprocessed* out, std::string* error) {
    if (!rgba || width <= 0 || height <= 0) {
        if (error) *error = "empty image";
        return false;
    }
    // 1. recenter
    int x_min = height, x_max = -1, y_min = width, y_max = -1;  // x = row, y = column (numpy naming)
    for (int r = 0; r < height; ++r)
        for (int c = 0; c < width; ++c)
            if (rgba[(static_cast<std::size_t>(r) * width + c) * 4 + 3] != 0) {
                x_min = std::min(x_min, r); x_max = std::max(x_max, r);
                y_min = std::min(y_min, c); y_max = std::max(y_max, c);
            }
    const int h = x_max - x_min, w = y_max - y_min;
    if (x_max < 0 || h == 0 || w == 0) {
        if (error) *error = "input image is empty (no visible pixels in the alpha channel)";
        return false;
    }
    const int size = std::max(width, height);
    const int desired = static_cast<int>(size * (1.0 - 0.15));  // Python: int(size * (1 - border_ratio))
    const double scale = static_cast<double>(desired) / std::max(h, w);
    const int h2 = static_cast<int>(h * scale), w2 = static_cast<int>(w * scale);
    const int x2 = (size - h2) / 2, y2 = (size - w2) / 2;
    std::vector<std::uint8_t> crop(static_cast<std::size_t>(h) * w * 4);
    for (int r = 0; r < h; ++r)
        std::copy(rgba + (static_cast<std::size_t>(x_min + r) * width + y_min) * 4,
                  rgba + (static_cast<std::size_t>(x_min + r) * width + y_min + w) * 4,
                  crop.begin() + static_cast<std::ptrdiff_t>(r) * w * 4);
    const std::vector<std::uint8_t> scaled = resize_area_u8(crop.data(), w, h, 4, w2, h2);
    out->recentered_size = size;
    out->recentered.assign(static_cast<std::size_t>(size) * size * 3, 255);  // alpha 0 -> white
    for (int r = 0; r < h2; ++r)
        for (int c = 0; c < w2; ++c) {
            const std::uint8_t* p = scaled.data() + (static_cast<std::size_t>(r) * w2 + c) * 4;
            const float m = static_cast<float>(p[3]) / 255.f;
            std::uint8_t* q = out->recentered.data() + (static_cast<std::size_t>(x2 + r) * size + (y2 + c)) * 3;
            for (int k = 0; k < 3; ++k) {
                const float v = static_cast<float>(p[k]) * m + 255.f * (1.f - m);
                q[k] = static_cast<std::uint8_t>(std::clamp(v, 0.f, 255.f));  // astype(uint8) truncates
            }
        }
    out->bbox[0] = y_min; out->bbox[1] = x_min; out->bbox[2] = w; out->bbox[3] = h;
    // 2. cv2 INTER_CUBIC to 512
    const int S = Config::processor_size;
    out->rgb512 = resize_cubic_u8(out->recentered.data(), size, size, 3, S, S);
    // 3. [-1, 1] -> [0, 1] -> 518 bilinear AA -> normalise
    std::vector<float> chw(static_cast<std::size_t>(3) * S * S);
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < S * S; ++i) {
            const float v = static_cast<float>(out->rgb512[static_cast<std::size_t>(i) * 3 + c]) / 255.f * 2.f - 1.f;
            chw[static_cast<std::size_t>(c) * S * S + i] = (v + 1.f) / 2.f;
        }
    const int D = Config::image_size;
    out->pixels = resize_bilinear_aa(chw.data(), 3, S, S, D, D);
    const float mean[3] = {0.485f, 0.456f, 0.406f}, stdv[3] = {0.229f, 0.224f, 0.225f};
    for (int c = 0; c < 3; ++c)
        for (int i = 0; i < D * D; ++i) {
            float& v = out->pixels[static_cast<std::size_t>(c) * D * D + i];
            v = (v - mean[c]) / stdv[c];
        }
    return true;
}

}  // namespace gufo::hunyuan3d
