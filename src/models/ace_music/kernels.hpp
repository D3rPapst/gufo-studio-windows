// ACE Music V1 Flash: HIP kernels for the Qwen3.5 layers (gated attention with
// head size 128/256, gated delta network), the loop boundary of the language
// model and the convolutional audio decoder. Written with AI assistance
// (Claude Code).
#ifndef GUFO_MODELS_ACE_MUSIC_KERNELS_HPP_
#define GUFO_MODELS_ACE_MUSIC_KERNELS_HPP_

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::ace_music {

/// y = rms_norm(x) * w (w FP32 [width], null = 1) of FP32 rows; BF16 and/or
/// FP32 output.
void LaunchRmsNorm(const float* x, const float* w, int rows, int width,
                   float eps, std::uint16_t* out_bf16, float* out_f32,
                   hipStream_t stream);

/// Splits the fused attention projection y [rows][ystride] (per query head
/// D query values then D gate values, then kv_heads keys of D): RMS norm per
/// head (weights FP32 [D], already 1 + w), rotary positions on the first
/// `rope_dims` values (pairs d / d + rope_dims / 2, position pos0 + row) and
/// writes q [rows][heads * D] and k [rows][kv_heads * D] (BF16).
void LaunchQkPrep(const std::uint16_t* y, int ystride, int rows, int heads,
                  int kv_heads, int head_dim, const float* q_norm,
                  const float* k_norm, int rope_dims, float theta, int pos0,
                  float eps, std::uint16_t* q, std::uint16_t* k,
                  hipStream_t stream);

struct AttentionArgs {
  const std::uint16_t* q{nullptr};
  long q_row{0}, q_head{0};
  const std::uint16_t* k{nullptr};
  long k_row{0}, k_head{0};
  const std::uint16_t* v{nullptr};
  long v_row{0}, v_head{0};
  std::uint16_t* out{nullptr};
  long out_row{0};  // output head stride is head_dim
  const std::uint16_t* gate{nullptr};  // optional sigmoid gate
  long gate_row{0}, gate_head{0};
  int rows{0}, keys{0}, heads{0}, kv_heads{0}, head_dim{0};
  bool causal{false};
  int causal_offset{0};  // query row r sees keys <= r + causal_offset
  float scale{1.0f};
};
/// Softmax attention (FP32 scores and accumulation) with grouped key/value
/// heads; head_dim 128 or 256.
void LaunchAttention(const AttentionArgs& a, hipStream_t stream);

/// Causal depthwise convolution (4 taps) + SiLU over the first `channels`
/// columns of y [S][ystride] in scan order (reversed when `reverse`), starting
/// from `state` [3][channels] (FP32, oldest first; null = zeros). Writes FP32
/// out [S][channels] at the original token positions.
void LaunchGdnConv(const std::uint16_t* y, int ystride, int S, int channels,
                   const float* conv_w, const float* state, bool reverse,
                   float* out, hipStream_t stream);
/// state <- the last three inputs of the scan (with the old state in front).
void LaunchGdnConvState(const std::uint16_t* y, int ystride, int S,
                        int channels, float* state, bool reverse,
                        hipStream_t stream);
/// Unit-length queries (times 1/sqrt(dim)) and keys per head from the
/// convolution output, plus per (token, head) g = decay * softplus(a +
/// dt_bias) and beta = sigmoid(b) (a, b at columns a_col / b_col of y).
void LaunchGdnPrep(const float* conv, int S, int heads, int dim,
                   const std::uint16_t* y, int ystride, int a_col, int b_col,
                   const float* decay, const float* dt_bias, float* qn,
                   float* kn, float* gb, hipStream_t stream);
/// Gated delta rule over S tokens in scan order; state [heads][dim][dim]
/// (key, value) FP32, updated in place (null = start from zeros, not kept).
/// Values are read at column v_col of conv [S][conv_stride]; out [S][heads *
/// dim] FP32.
void LaunchGdnScan(const float* qn, const float* kn, const float* gb,
                   const float* conv, int conv_stride, int v_col, int S,
                   int heads, int dim, bool reverse, float* state, float* out,
                   hipStream_t stream);
/// out = rms_norm(o) * w * silu(z) per head (z BF16 at column z_col of y).
void LaunchGdnOut(const float* o, int S, int heads, int dim, const float* w,
                  float eps, const std::uint16_t* y, int ystride, int z_col,
                  std::uint16_t* out, hipStream_t stream);

/// out[rows] = W [rows][cols] * x (+ bias), BF16 weights and input (cols a
/// multiple of 8, 16-byte aligned); output and bias FP32 or BF16.
void LaunchGemvBf16(const std::uint16_t* w, const void* bias,
                    const std::uint16_t* x, void* out, int rows, int cols,
                    bool out_f32, hipStream_t stream);
/// hidden += y (BF16 [rows][width] with row stride ystride) * scale.
void LaunchAddBf16(float* hidden, const std::uint16_t* y, int ystride,
                   int rows, int width, float scale, hipStream_t stream);
/// out = silu(x[:, :F]) * x[:, F:] (BF16).
void LaunchSwiGlu(const std::uint16_t* x, int rows, int features,
                  std::uint16_t* out, hipStream_t stream);
/// out[r] = FP32 of BF16 table[ids[r]] (ids on the device).
void LaunchGather(const std::uint16_t* table, const int* ids, int rows,
                  int width, float* out, hipStream_t stream);
void LaunchToBf16(const float* x, std::size_t n, std::uint16_t* out,
                  hipStream_t stream);
void LaunchToF16(const float* x, std::size_t n, std::uint16_t* out,
                 hipStream_t stream);
void LaunchBf16ToF32(const std::uint16_t* x, std::size_t n, float* out,
                     hipStream_t stream);

/// Loop boundary: when `first`, write = bf16 projection * scale is stored to
/// `write` and the state is initial[pos0 + row]; then x = r - write * <r,
/// write> / (|write|^2 + eps) + write with r = state * decay.
void LaunchLoopBoundary(float* x, const std::uint16_t* projected,
                        float* write, const float* scale, const float* decay,
                        const float* initial, int pos0, int rows, int width,
                        float eps, bool first, hipStream_t stream);

// ---- audio decoder: activations FP32 [time][freq][channels]

/// y = x + ib * sin(x * a)^2; the factors per frequency (`per_freq`, index
/// position % freq) or per channel. Writes FP32 (`out`) or FP16 (`out16`).
void LaunchSnake(const float* x, std::size_t positions, int freq,
                 int channels, const float* a, const float* ib, bool per_freq,
                 float* out, std::uint16_t* out16, hipStream_t stream);
/// FP16 patches [count][kt][kf][C] of output positions [first, first + count)
/// of a stride-1 convolution with padding (pt, pf) on x FP32 [T][F][C].
void LaunchIm2Col(const float* x, int T, int F, int C, int kt, int kf, int pt,
                  int pf, long first, long count, std::uint16_t* out,
                  hipStream_t stream);
/// x[p][c] += bias[c].
void LaunchAddBias(float* x, std::size_t positions, int channels,
                   const float* bias, hipStream_t stream);
/// out [T*st][F*sf][C] = interleaved phases of conv [T2][F2][C*st*sf]
/// (phase channel fs + sf * (ts + st * c), cropped by s/2 on strided axes)
/// + nearest-upsampled shortcut [T][F][C] + bias[C].
void LaunchPhaseScatter(const float* conv, int T2, int F2, int T, int F,
                        int C, int st, int sf, const float* shortcut,
                        const float* bias, float* out, hipStream_t stream);
/// out[t][f][c] = z[t][c * bins + f].
void LaunchBinSplit(const float* z, int T, int bins, int C, float* out,
                    hipStream_t stream);
/// Copies channels [c0, c0 + C) of x [P][Ctotal] to out [P][C].
void LaunchChannelSlice(const float* x, std::size_t positions, int ctotal,
                        int c0, int C, float* out, hipStream_t stream);
/// 7x7 convolution, padding 3, C inputs to 2 outputs: real [T][F], imag [T][F]
/// (weights FP32 [2][7][7][C]).
void LaunchOutputConv(const float* x, int T, int F, int C, const float* w,
                      const float* b, float* real, float* imag,
                      hipStream_t stream);

}  // namespace gufo::models::ace_music

#endif  // GUFO_MODELS_ACE_MUSIC_KERNELS_HPP_
