// Kernel bodies shared by cpu_kernels_avx512.cpp and cpu_kernels_generic.cpp
// (see cpu_kernels.hpp). The including file defines
//   VI_LANES  floats per vector (16 or 4)
//   VI_MR     rows of the GEMM micro-tile
//   VI_FMA(a, b, c)  a * b + c on vectors
// and includes this inside an anonymous namespace, so nothing here is
// shared between the two instruction sets (no inline function or template
// of the standard library is used either: the linker could otherwise pick
// an AVX-512 copy for the portable path).
// Written with AI assistance (Claude Code).

typedef float vf __attribute__((ext_vector_type(VI_LANES)));
typedef float vfu __attribute__((ext_vector_type(VI_LANES), aligned(4)));
typedef int vi __attribute__((ext_vector_type(VI_LANES)));

constexpr int kL = VI_LANES;
constexpr int kMR = VI_MR;
constexpr int kNV = 2;
constexpr int kNR = kL * kNV;
constexpr int kKC = 256;
constexpr int kMC = 128;   // multiple of kMR
constexpr int kNC = 2048;  // multiple of kNR
constexpr int kNT = 4 * kNR;  // columns of one parallel tile

inline int Min(int a, int b) { return a < b ? a : b; }

inline vf Load(const float* p) { return *reinterpret_cast<const vfu*>(p); }
inline void Store(float* p, vf v) { *reinterpret_cast<vfu*>(p) = v; }
inline vf Splat(float x) { return (vf)(x); }

// exp(x) to ~1 ulp (Cephes expf): 2^n * p(r), r = x - n ln2. Below
// -87.3 the result is 0 (no denormals), above 88.7 +inf.
inline vf Exp(vf x) {
  const vf hi = Splat(88.72283905206835f);
  const vf lo = Splat(-87.33654475055310f);
  vi under = x < lo;
  x = __builtin_elementwise_minnum(__builtin_elementwise_maxnum(x, lo), hi);
  // Round to nearest even by the 1.5 * 2^23 trick (|x log2 e| < 2^22).
  vf n = (x * Splat(1.44269504088896341f) + Splat(12582912.0f)) -
         Splat(12582912.0f);
  vf r = VI_FMA(n, Splat(-0.693359375f), x);
  r = VI_FMA(n, Splat(2.12194440e-4f), r);
  vf p = Splat(1.9875691500E-4f);
  p = VI_FMA(p, r, Splat(1.3981999507E-3f));
  p = VI_FMA(p, r, Splat(8.3334519073E-3f));
  p = VI_FMA(p, r, Splat(4.1665795894E-2f));
  p = VI_FMA(p, r, Splat(1.6666665459E-1f));
  p = VI_FMA(p, r, Splat(5.0000001201E-1f));
  p = VI_FMA(p * r, r, r) + Splat(1.0f);
  vi e = (__builtin_convertvector(n, vi) + 127) << 23;
  vf scaled = p * (vf)e;
  return (vf)((vi)scaled & ~under);
}

inline float SumLanes(vf v) {
  float s = 0;
  for (int i = 0; i < kL; ++i)
    s += v[i];
  return s;
}

inline float MaxLanes(vf v) {
  float s = v[0];
  for (int i = 1; i < kL; ++i)
    s = v[i] > s ? v[i] : s;
  return s;
}

// C tile [mr, nr] (+)= A panel [kc][kMR] * B panel [kc][kNR] (+ bias).
void Micro(int kc, const float* a, const float* b, float* c, int ldc, int mr,
           int nr, const float* bias, bool add) {
  vf acc[kMR][kNV];
  for (int r = 0; r < kMR; ++r)
    for (int v = 0; v < kNV; ++v)
      acc[r][v] = Splat(0.0f);
  for (int k = 0; k < kc; ++k) {
    vf bv[kNV];
    for (int v = 0; v < kNV; ++v)
      bv[v] = Load(b + k * kNR + v * kL);
    for (int r = 0; r < kMR; ++r) {
      const vf av = Splat(a[k * kMR + r]);
      for (int v = 0; v < kNV; ++v)
        acc[r][v] = VI_FMA(av, bv[v], acc[r][v]);
    }
  }
  if (mr == kMR && nr == kNR) {
    for (int r = 0; r < kMR; ++r)
      for (int v = 0; v < kNV; ++v) {
        float* p = c + static_cast<long long>(r) * ldc + v * kL;
        vf value = acc[r][v];
        if (bias != nullptr)
          value = value + Load(bias + v * kL);
        if (add)
          value = value + Load(p);
        Store(p, value);
      }
    return;
  }
  float tile[kMR][kNR];
  for (int r = 0; r < kMR; ++r)
    for (int v = 0; v < kNV; ++v)
      Store(&tile[r][v * kL], acc[r][v]);
  for (int r = 0; r < mr; ++r)
    for (int j = 0; j < nr; ++j) {
      float value = tile[r][j];
      if (bias != nullptr)
        value += bias[j];
      float* p = c + static_cast<long long>(r) * ldc + j;
      *p = add ? *p + value : value;
    }
}

void PackA(const float* a, int lda, int rows, int kc, float* out) {
  for (int ir = 0; ir < rows; ir += kMR) {
    const int mr = Min(kMR, rows - ir);
    float* panel = out + static_cast<long long>(ir) * kc;
    for (int r = 0; r < kMR; ++r) {
      if (r < mr) {
        const float* row = a + static_cast<long long>(ir + r) * lda;
        for (int k = 0; k < kc; ++k)
          panel[k * kMR + r] = row[k];
      } else {
        for (int k = 0; k < kc; ++k)
          panel[k * kMR + r] = 0.0f;
      }
    }
  }
}

// One kNR-wide panel of B (columns j0.., k-range pc..pc+kc).
void PackBPanel(const float* b, int ldb, bool b_nk, int n, int j0, int pc,
                int kc, float* panel) {
  const int nr = Min(kNR, n - j0);
  if (b_nk) {
    for (int j = 0; j < kNR; ++j) {
      if (j < nr) {
        const float* row = b + static_cast<long long>(j0 + j) * ldb + pc;
        for (int k = 0; k < kc; ++k)
          panel[k * kNR + j] = row[k];
      } else {
        for (int k = 0; k < kc; ++k)
          panel[k * kNR + j] = 0.0f;
      }
    }
  } else {
    for (int k = 0; k < kc; ++k) {
      const float* row = b + static_cast<long long>(pc + k) * ldb + j0;
      for (int j = 0; j < kNR; ++j)
        panel[k * kNR + j] = j < nr ? row[j] : 0.0f;
    }
  }
}

// Pack buffers, per thread, reused between calls.
struct Scratch {
  float* data{nullptr};
  long long size{0};
  float* Get(long long count) {
    if (count > size) {
      ::operator delete[](data);
      data = static_cast<float*>(::operator new[](
          static_cast<unsigned long long>(count) * sizeof(float)));
      size = count;
    }
    return data;
  }
  ~Scratch() { ::operator delete[](data); }
};

void Gemm(int m, int n, int k, const float* a, int lda, const float* b,
          int ldb, bool b_nk, float* c, int ldc, const float* bias,
          bool accumulate, bool parallel) {
  if (m <= 0 || n <= 0)
    return;
  static thread_local Scratch packed_b_local;
  static Scratch packed_b_shared;
  if (k <= 0) {
    for (int i = 0; i < m; ++i)
      for (int j = 0; j < n; ++j) {
        float* p = c + static_cast<long long>(i) * ldc + j;
        const float value = bias != nullptr ? bias[j] : 0.0f;
        *p = accumulate ? *p + value : value;
      }
    return;
  }
  // A shared B pack only from outside a parallel region; one GEMM at a time
  // runs with parallel = true (the network is single-stream).
  Scratch& packed_b = parallel ? packed_b_shared : packed_b_local;
  for (int jc = 0; jc < n; jc += kNC) {
    const int nc = Min(kNC, n - jc);
    const int panels = (nc + kNR - 1) / kNR;
    for (int pc = 0; pc < k; pc += kKC) {
      const int kc = Min(kKC, k - pc);
      float* bp = packed_b.Get(static_cast<long long>(panels) * kNR * kKC);
      const bool first = pc == 0;
      const bool add = !first || accumulate;
      const float* bias_block = first ? bias : nullptr;
      const int row_blocks = (m + kMC - 1) / kMC;
      const int col_tiles = (nc + kNT - 1) / kNT;
      const int tiles = row_blocks * col_tiles;
      auto run_tile = [&](int tile, float* ap) {
        const int ib = tile / col_tiles;
        const int jt = tile % col_tiles;
        const int ic = ib * kMC;
        const int mc = Min(kMC, m - ic);
        PackA(a + static_cast<long long>(ic) * lda + pc, lda, mc, kc, ap);
        const int j_end = Min(nc, (jt + 1) * kNT);
        for (int jr = jt * kNT; jr < j_end; jr += kNR) {
          const int nr = Min(kNR, nc - jr);
          const float* bpanel = bp + static_cast<long long>(jr / kNR) * kNR * kc;
          for (int ir = 0; ir < mc; ir += kMR) {
            Micro(kc, ap + static_cast<long long>(ir) * kc, bpanel,
                  c + static_cast<long long>(ic + ir) * ldc + jc + jr, ldc,
                  Min(kMR, mc - ir), nr,
                  bias_block != nullptr ? bias_block + jc + jr : nullptr, add);
          }
        }
      };
      if (parallel && tiles > 1) {
#pragma omp parallel
        {
#pragma omp for schedule(static)
          for (int p = 0; p < panels; ++p)
            PackBPanel(b, ldb, b_nk, n, jc + p * kNR, pc, kc,
                       bp + static_cast<long long>(p) * kNR * kc);
          static thread_local Scratch packed_a;
          float* ap = packed_a.Get(static_cast<long long>(kMC) * kKC);
#pragma omp for schedule(dynamic, 1)
          for (int tile = 0; tile < tiles; ++tile)
            run_tile(tile, ap);
        }
      } else {
        for (int p = 0; p < panels; ++p)
          PackBPanel(b, ldb, b_nk, n, jc + p * kNR, pc, kc,
                     bp + static_cast<long long>(p) * kNR * kc);
        static thread_local Scratch packed_a;
        float* ap = packed_a.Get(static_cast<long long>(kMC) * kKC);
        for (int tile = 0; tile < tiles; ++tile)
          run_tile(tile, ap);
      }
    }
  }
}

void Softmax(float* x, int rows, int n, int ld, float scale) {
  const vf vscale = Splat(scale);
  for (int r = 0; r < rows; ++r) {
    float* row = x + static_cast<long long>(r) * ld;
    float mx = row[0];
    int j = 0;
    if (n >= kL) {
      vf vm = Load(row);
      for (j = kL; j + kL <= n; j += kL)
        vm = __builtin_elementwise_maxnum(vm, Load(row + j));
      mx = MaxLanes(vm);
    } else {
      j = 1;
    }
    for (; j < n; ++j)
      mx = row[j] > mx ? row[j] : mx;
    const vf shift = Splat(mx * scale);
    vf vs = Splat(0.0f);
    for (j = 0; j + kL <= n; j += kL) {
      const vf e = Exp(Load(row + j) * vscale - shift);
      Store(row + j, e);
      vs = vs + e;
    }
    float sum = SumLanes(vs);
    if (j < n) {
      vf tail = Splat(-1e30f);
      for (int t = 0; j + t < n; ++t)
        tail[t] = row[j + t] * scale - mx * scale;
      const vf e = Exp(tail);
      for (int t = 0; j + t < n; ++t) {
        row[j + t] = e[t];
        sum += e[t];
      }
    }
    const float inv = 1.0f / sum;
    for (j = 0; j + kL <= n; j += kL)
      Store(row + j, Load(row + j) * Splat(inv));
    for (; j < n; ++j)
      row[j] *= inv;
  }
}

void Scan(int length, int channels, int c_begin, int c_end, const float* u,
          int ldu, const float* delta, int ldd, const float* b,
          const float* c, int ldbc, const float* a_t, const float* d,
          const float* z, int ldz, float* y, int ldy, bool reverse) {
  constexpr int kStates = 16;
  for (int c0 = c_begin; c0 < c_end; c0 += kL) {
    vf h[kStates];
    for (int s = 0; s < kStates; ++s)
      h[s] = Splat(0.0f);
    const vf skip = Load(d + c0);
    for (int step = 0; step < length; ++step) {
      const int t = reverse ? length - 1 - step : step;
      const long long tt = t;
      const vf dt = Load(delta + tt * ldd + c0);
      const vf x = Load(u + tt * ldu + c0);
      const vf drive = dt * x;
      const float* bt = b + tt * ldbc;
      const float* ct = c + tt * ldbc;
      vf out = Splat(0.0f);
      for (int s = 0; s < kStates; ++s) {
        const vf decay = Exp(dt * Load(a_t + static_cast<long long>(s) * channels + c0));
        h[s] = VI_FMA(drive, Splat(bt[s]), decay * h[s]);
        out = VI_FMA(h[s], Splat(ct[s]), out);
      }
      out = VI_FMA(x, skip, out);
      const vf g = Load(z + tt * ldz + c0);
      out = out * (g / (Splat(1.0f) + Exp(-g)));
      Store(y + tt * ldy + c0, out);
    }
  }
}
