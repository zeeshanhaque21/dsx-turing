// q6k_hmma75_host_emu.cpp: runs the real q6k_act_f16_75 + q6k_gemm_hmma75_{m16,m32}_{r64,r32,r16} source on the host.
//
// The kernel text is the region between the `q6h:begin` and `q6h:end` markers of nvidia/src/kernels/turing_custom.cuh (q6k_hmma75_host_emu.sh
// extracts it to q6h_region.inc), compiled unchanged. This file is only the CUDA shim around it: every CUDA thread of a block is a host thread,
// __syncthreads / __shfl_xor_sync / mma.sync.m16n8k8 are emulated (the PTX fragment layout: A rows g, g + 8 x k pair 2c, 2c + 1; B k pair 2c, 2c + 1 x column g;
// D rows g, g + 8 x columns 2c, 2c + 1), so the bit unpacking, the A / B slot map, the smem staging, the K split, the d fold and the epilogue all run as written.
// Not emulated: timing, bank conflicts, register allocation (use nvcc -Xptxas=-v for those).
//
// Checks, per shape / T / BN: (1) the output against a double model of what the kernel promises (weights decoded by the independent q6.rs code(),
// (code - 32) * sc rounded to f16, x scaled by its power of two and rounded to f16, d in fp32): only fp32 summation order may differ; (2) against the exact
// decode with exact f32 x (the accuracy the model sees); (3) impulse tests: one weight per row, so every weight slot (row, k) must land on its own
// activation; (4) m8, m16 and m32 give identical bits for a row (the same K order: m8 reads a 256-weight chunk per pass, m16 / m32 two passes of 128);
// (5) the real K of every dense Q6 matrix of the model at T = 1, 4, 8 (rows capped at 80 unless FULL=1: a block does not look at the other blocks' rows), every one
// of the 64 codes, negative and positive d and scales.
// Wave 11B: (6) q6k_gemm_hmma75_m8_r16_pair (two plain GEMVs over one x in one launch) is bit for bit the two single-matrix m8_r16 launches, for row counts that are not
// a multiple of 16 (the pair's boundary block), and writes nothing past either output; (7) q6k_gemm_hmma75_m8_r16_swiglu (gate + up + SwiGLU in one launch) writes
// bf16(silu(min(g, lim)) * clamp(u, -lim, lim)) of the single-matrix m8_r16 outputs bit for bit, and within the bf16 rounding of a double model; (8) the k512 kernels
// (q6k_gemm_hmma75_m8_{r32,r16}_k512, two chunks per pass) give the bits of m8 / m16 / m32 of the same BN (check()'s bitwise comparison) wherever k % 512 == 0.
// Wave 12B: (9) q6k_gemm_hmma75_m8_r16_pair_k512 is bit for bit the two single-matrix m8_r16 launches too; (10) q6k_gemm_hmma75_m8_{r32,r16}_k512t (k512 that also takes k % 512 == 256: a last
// pass of one chunk) gives the bits of m8 / m16 / m32 of the same BN at every k % 256 == 0 (check()'s bitwise comparison, the impulses); (11) every global load of the kernel text must fall
// inside a buffer the case registered (an out-of-bounds read is a failure, with or without ASan: the half pass of a k tail must not read past a row's weights or x).
// Env: FULL=1 real row counts (slow), Q6EMU_FAILFAST=1 exit at the first failure (the mutation runs of q6k_hmma75_host_emu.sh).
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>
using std::max;
using std::min;

// ------------------------------------------------------------------ CUDA shim
#define __global__
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __align__(n) __attribute__((aligned(n)))
#define __shared__ static  // one block runs at a time
#define DSX_TURING 1

struct uint2 { uint32_t x, y; };
struct uint4 { uint32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
static inline uint2 make_uint2(uint32_t x, uint32_t y) { return {x, y}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
struct __half { _Float16 v; };
struct __half2 { __half x, y; };
static inline __half2 __half2half2(__half h) { return {h, h}; }
static inline __half __short2half_rn(short s) { return {(_Float16)(int)s}; }
static inline __half2 __float2half2_rn(float f) { return {{(_Float16)f}, {(_Float16)f}}; }
static inline __half2 __floats2half2_rn(float a, float b) { return {{(_Float16)a}, {(_Float16)b}}; }
static inline __half2 __hsub2(__half2 a, __half2 b) { return {{(_Float16)(a.x.v - b.x.v)}, {(_Float16)(a.y.v - b.y.v)}}; }
static inline __half2 __hmul2(__half2 a, __half2 b) { return {{(_Float16)(a.x.v * b.x.v)}, {(_Float16)(a.y.v * b.y.v)}}; }
static inline float __half2float(__half h) { return (float)h.v; }
static inline __half __ushort_as_half(unsigned short u) { __half h; std::memcpy(&h, &u, 2); return h; }
static inline uint32_t pack_f16(float a, float b) { __half2 v = __floats2half2_rn(a, b); uint32_t r; std::memcpy(&r, &v, 4); return r; }
// every global load of the kernel text goes through __ldg / __ldcs: it must fall inside a buffer the case registered with reg() (an out-of-bounds read of the emulated kernel)
struct Span { const char *b, *e; };
static std::vector<Span> g_spans;
static std::atomic<int> g_oob{0};
static void reg(const void *p, size_t bytes) { g_spans.push_back({(const char *)p, (const char *)p + bytes}); }
static inline void chk_read(const void *p, size_t n) {
  const char *c = (const char *)p;
  for (const Span &s : g_spans) if (c >= s.b && c + n <= s.e) return;
  if (g_oob.fetch_add(1) == 0) std::printf("OUT-OF-BOUNDS global load of %zu bytes at %p\n", n, p);
}
template <class T> static inline T __ldg(const T *p) { chk_read(p, sizeof(T)); return *p; }
template <class T> static inline T __ldcs(const T *p) { chk_read(p, sizeof(T)); return *p; }
static inline uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
  const uint64_t v = ((uint64_t)y << 32) | x;
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) {
    const uint32_t sel = (s >> (4 * i)) & 0xf;
    uint32_t b = (uint32_t)(v >> (8 * (sel & 7))) & 0xff;
    if (sel & 8) b = (b & 0x80) ? 0xff : 0;
    r |= b << (8 * i);
  }
  return r;
}

// dsx.cu's bf16r: round to the nearest even bfloat16 and back
static inline float bf16r(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return f;  // NaN
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Dim { unsigned x, y, z; };
static thread_local Dim threadIdx, blockIdx;
static Dim gridDim, blockDim;
static thread_local int t_lane, t_warp;

struct Bar {
  int n;
  std::atomic<int> cnt{0}, gen{0};
  explicit Bar(int n_) : n(n_) {}
  void wait() {
    const int g = gen.load(std::memory_order_acquire);
    if (cnt.fetch_add(1) == n - 1) {
      cnt.store(0);
      gen.fetch_add(1, std::memory_order_release);
    } else {
      while (gen.load(std::memory_order_acquire) == g) std::this_thread::yield();
    }
  }
};
static Bar *g_bar;
static std::vector<Bar *> g_wbar;
static float g_shfl[32][32];
struct MmaSlot { uint32_t a0, a1, b0; };
static MmaSlot g_mma[32][32];

static inline void __syncthreads() { g_bar->wait(); }
static inline float __shfl_xor_sync(unsigned, float v, int o) {
  g_shfl[t_warp][t_lane] = v;
  g_wbar[t_warp]->wait();
  const float r = g_shfl[t_warp][t_lane ^ o];
  g_wbar[t_warp]->wait();
  return r;
}
static inline float warp_max(float v) {
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}
// mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32: products are exact in f32, summed here in double and rounded once
static inline void mma_f16_k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  g_mma[t_warp][t_lane] = {a0, a1, b0};
  g_wbar[t_warp]->wait();
  const int g = t_lane >> 2, cc = t_lane & 3;
  auto hf = [](uint32_t w, int j) {
    const uint16_t u = (uint16_t)(w >> (16 * j));
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return (double)h;
  };
  for (int e = 0; e < 2; e++) {
    const int n = 2 * cc + e;
    double top = c[e], bot = c[2 + e];
    for (int kk = 0; kk < 8; kk++) {
      const MmaSlot &A = g_mma[t_warp][g * 4 + (kk >> 1)], &B = g_mma[t_warp][n * 4 + (kk >> 1)];
      const double bv = hf(B.b0, kk & 1);
      top += hf(A.a0, kk & 1) * bv;
      bot += hf(A.a1, kk & 1) * bv;
    }
    c[e] = (float)top;
    c[2 + e] = (float)bot;
  }
  g_wbar[t_warp]->wait();
}

static void note_fail();
template <class F> static void launch(int grid, int block, F kernel) {
  blockDim = {(unsigned)block, 1, 1};
  gridDim = {(unsigned)grid, 1, 1};
  for (int b = 0; b < grid; b++) {  // one block at a time: the kernels' `static` shared arrays are the block's smem
    Bar bar(block);
    g_bar = &bar;
    g_wbar.clear();
    for (int w = 0; w < block / 32; w++) g_wbar.push_back(new Bar(32));
    std::vector<std::thread> th;
    for (int t = 0; t < block; t++)
      th.emplace_back([&, t] {
        threadIdx = {(unsigned)t, 0, 0};
        blockIdx = {(unsigned)b, 0, 0};
        t_lane = t & 31;
        t_warp = t >> 5;
        kernel();
      });
    for (auto &x : th) x.join();
    for (auto *w : g_wbar) delete w;
  }
  if (g_oob.exchange(0)) note_fail();
}

// ------------------------------------------------------------------ the kernel under test
#include "q6h_region.inc"

// ------------------------------------------------------------------ reference
namespace ref {
// q6.rs put / code (independent of the kernel's unpacking)
static void put(uint8_t *lo, uint8_t *hi, size_t g, uint8_t c) {
  lo[(g >> 3) * 4 + (g & 3)] |= (c & 15) << (4 * ((g >> 2) & 1));
  hi[(g >> 4) * 4 + (g & 3)] |= (c >> 4) << (2 * ((g >> 2) & 3));
}
static uint8_t code(const uint8_t *lo, const uint8_t *hi, size_t g) {
  return ((lo[(g >> 3) * 4 + (g & 3)] >> (4 * ((g >> 2) & 1))) & 15) | (((hi[(g >> 4) * 4 + (g & 3)] >> (2 * ((g >> 2) & 3))) & 3) << 4);
}
static double h2d(uint16_t u) { _Float16 h; std::memcpy(&h, &u, 2); return (double)h; }
static uint16_t d2h(double v) { _Float16 h = (_Float16)v; uint16_t u; std::memcpy(&u, &h, 2); return u; }
static double rnd16(double v) { return (double)(_Float16)v; }
}  // namespace ref

struct Rng {
  uint64_t s = 0x9e3779b97f4a7c15ull;
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  double uni() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
  double gauss() { double u = std::max(uni(), 1e-300), v = uni(); return std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v); }
};

struct Planes {
  int rows, k;
  std::vector<uint8_t> lo, hi;
  std::vector<int8_t> sc;
  std::vector<uint16_t> d;
  Planes(int r, int kk) : rows(r), k(kk), lo((size_t)r * kk / 2), hi((size_t)r * kk / 4), sc((size_t)r * kk / 16), d((size_t)r * kk / 256) {}
  // weight (r, c) decoded the way the q6.rs dequant does, in double; `f16prod`: the kernel's f16 (code - 32) * sc
  double w(int r, int c, bool f16prod) const {
    const size_t g = (size_t)r * k + c;
    const double q = (double)ref::code(lo.data() + (size_t)r * k / 2, hi.data() + (size_t)r * k / 4, c) - 32.0;
    const double s = sc[g / 16];
    const double prod = f16prod ? ref::rnd16(q * s) : q * s;
    return ref::h2d(d[g / 256]) * prod;
  }
};

static Planes random_planes(int rows, int k, Rng &rng, int mode) {
  Planes P(rows, k);
  for (int r = 0; r < rows; r++) {
    for (int c = 0; c < k; c++) {
      uint8_t q = (uint8_t)(rng.next() & 63);
      if (mode == 1) q = (rng.next() & 1) ? 0 : 63;  // extreme codes
      if (mode == 2) q = (uint8_t)((r + c) & 63);   // every one of the 64 codes in every row and every 16-weight sub-block
      ref::put(P.lo.data() + (size_t)r * k / 2, P.hi.data() + (size_t)r * k / 4, c, q);
    }
    for (int i = 0; i < k / 16; i++) {
      int s = (int)(rng.next() % 256) - 128;  // the full int8 range, -128 included
      if (mode == 1) s = (rng.next() & 1) ? -128 : 127;
      if (mode == 2) s = ((r + i) & 1 ? -1 : 1) * (1 + (int)((r * 7 + i * 13) % 127));  // both signs, 1 .. 127
      P.sc[(size_t)r * (k / 16) + i] = (int8_t)s;
    }
    for (int i = 0; i < k / 256; i++) {
      P.d[(size_t)r * (k / 256) + i] = ref::d2h((rng.next() & 1 ? -1.0 : 1.0) * 1e-4 * std::exp(rng.uni() * 4.6));  // llama.cpp's Q6_K d is usually negative
      if (mode == 2) P.d[(size_t)r * (k / 256) + i] = ref::d2h(((r + i) & 1 ? -1.0 : 1.0) * 0.0123 * (1 + i % 5));      // negative d on every other row and chunk
    }
  }
  return P;
}

struct Case {
  int rows, k, T, rpg, xgs, ldx;  // x row t, group gi at x[t * ldx + gi * xgs + c]
  int xmode;                      // 0 gaussian, 1 gaussian + outlier channels, 2 huge (1e30), 3 tiny (1e-30), 4 zero row, 5 one inf, 6 one NaN
};

static int g_fail = 0;
static void note_fail() {
  g_fail++;
  if (std::getenv("Q6EMU_FAILFAST")) { std::printf("FAILED (first failure, Q6EMU_FAILFAST)\n"); std::exit(1); }
}

// runs one kernel variant (bn: 64 / 32 / 16) on the case; returns y [T][rows]
static std::vector<__half> act16(const std::vector<float> &x, int T, int ldx) {
  std::vector<__half> x16((size_t)T * ldx + (size_t)(2 * T));  // the scale floats follow the f16 rows
  g_spans.clear();
  reg(x.data(), x.size() * 4);
  reg(x16.data(), x16.size() * 2);
  launch(T, 256, [&] { q6k_act_f16_75(x.data(), x16.data(), ldx); });
  return x16;
}

static void reg_planes(const Planes &P) {
  reg(P.lo.data(), P.lo.size());
  reg(P.hi.data(), P.hi.size());
  reg(P.sc.data(), P.sc.size());
  reg(P.d.data(), P.d.size() * 2);
}

// tile: 8 / 16 / 32 = m8 / m16 / m32, 51 = m8 with 512-weight passes (k512), 52 = k512 with the k tail (k512t)
static std::vector<float> run_gemm(const Planes &P, const std::vector<float> &x, const Case &cs, int bn, int tile) {
  const int T = cs.T;
  std::vector<__half> x16 = act16(x, T, cs.ldx);
  const float *xs = (const float *)(x16.data() + (size_t)T * cs.ldx);
  std::vector<float> y((size_t)T * cs.rows, -777.f);
  const int grid = (cs.rows + bn - 1) / bn;
  g_spans.clear();
  reg_planes(P);
  reg(x16.data(), x16.size() * 2);
  auto call = [&](auto kern) {
    launch(grid, 128, [&] { kern(P.lo.data(), x16.data(), xs, y.data(), cs.rows, cs.k, T, cs.ldx, cs.rows, P.hi.data(), P.sc.data(), (const __half *)P.d.data(), cs.rpg, cs.xgs); });
  };
  if (tile == 8) { bn == 32 ? call(q6k_gemm_hmma75_m8_r32) : call(q6k_gemm_hmma75_m8_r16); }  // no m8_r64
  else if (tile == 51) { bn == 32 ? call(q6k_gemm_hmma75_m8_r32_k512) : call(q6k_gemm_hmma75_m8_r16_k512); }
  else if (tile == 52) { bn == 32 ? call(q6k_gemm_hmma75_m8_r32_k512t) : call(q6k_gemm_hmma75_m8_r16_k512t); }
  else if (tile == 16) { bn == 64 ? call(q6k_gemm_hmma75_m16_r64) : bn == 32 ? call(q6k_gemm_hmma75_m16_r32) : call(q6k_gemm_hmma75_m16_r16); }
  else { bn == 64 ? call(q6k_gemm_hmma75_m32_r64) : bn == 32 ? call(q6k_gemm_hmma75_m32_r32) : call(q6k_gemm_hmma75_m32_r16); }
  return y;
}

static std::vector<float> make_x(const Case &cs, Rng &rng) {
  std::vector<float> x((size_t)cs.T * cs.ldx);
  for (auto &v : x) v = (float)rng.gauss();
  if (cs.xmode == 1) for (int t = 0; t < cs.T; t++) for (int j : {3, 77, 130}) x[(size_t)t * cs.ldx + (j % cs.ldx)] *= 1.5e4f;
  if (cs.xmode == 2) for (auto &v : x) v *= 1e30f;
  if (cs.xmode == 3) for (auto &v : x) v *= 1e-30f;
  if (cs.xmode == 4) for (int j = 0; j < cs.ldx; j++) x[j] = 0.f;  // token 0 is all zero
  if (cs.xmode == 5) x[(size_t)(cs.T - 1) * cs.ldx + 5] = std::numeric_limits<float>::infinity();
  if (cs.xmode == 6) x[(size_t)(cs.T - 1) * cs.ldx + 5] = std::nanf("");
  return x;
}

// the exact model of the kernel (model = true) or of the true product (model = false)
static double ref_dot(const Planes &P, const std::vector<float> &x, const Case &cs, int t, int r, bool model, double scale_t) {
  double s = 0;
  const float *xr = x.data() + (size_t)t * cs.ldx + (size_t)(r / cs.rpg) * cs.xgs;
  for (int c = 0; c < cs.k; c++) {
    double xv = xr[c];
    if (model) xv = ref::rnd16(xv * scale_t) / scale_t;
    s += P.w(r, c, model) * xv;
  }
  return s;
}

static void check(const char *name, const Case &cs, Rng &rng, int mode, bool real = false) {
  const Planes P = random_planes(cs.rows, cs.k, rng, mode);
  const std::vector<float> x = make_x(cs, rng);
  // per-token scale 2^e as q6k_act_f16_75 picks it
  std::vector<double> sct(cs.T);
  for (int t = 0; t < cs.T; t++) {
    float m = 0;
    for (int i = 0; i < cs.ldx; i++) m = std::max(m, std::fabs(x[(size_t)t * cs.ldx + i]));
    int e = (m > 0.f && m < INFINITY) ? std::max(-126, std::min(126, 14 - ilogbf(m))) : 0;
    sct[t] = std::ldexp(1.0, e);
  }
  std::vector<std::vector<float>> outs;
  std::vector<int> keys;  // bn * 100 + tile
  for (int bn : {64, 32, 16}) {
    if (cs.rpg % bn != 0 && cs.rpg < cs.rows) continue;  // the host only picks a BN that divides rpg
    for (int tile : {8, 16, 32, 51, 52}) {
      if (tile == 16 && cs.T > 16) continue;
      if (tile == 8 && (cs.T > 8 || bn == 64)) continue;
      if (tile == 51 && (cs.T > 8 || bn == 64 || cs.k % 512 != 0)) continue;  // k512: m8 only, whole 512-weight passes
      if (tile == 52 && (cs.T > 8 || bn == 64)) continue;                     // k512t: m8 only, any k % 256 == 0
      if (real && (bn == 64 || tile == 32)) continue;  // the real shapes: the decode step's kernels (m8 / m16, r32 / r16); m32 and r64 run on the small cases
      const std::vector<float> y = run_gemm(P, x, cs, bn, tile);
      double e_model = 0, n_model = 0, e_true = 0, n_true = 0;
      bool nonfinite = false;
      for (int t = 0; t < cs.T; t++) {
        const bool bad_row = (cs.xmode == 5 || cs.xmode == 6) && t == cs.T - 1;
        for (int r = 0; r < cs.rows; r++) {
          const float got = y[(size_t)t * cs.rows + r];
          if (bad_row) { if (std::isfinite(got) && cs.xmode == 6) nonfinite = true; continue; }  // a NaN input must come out as NaN; an inf row has no defined size
          const double m = ref_dot(P, x, cs, t, r, true, sct[t]), tr = ref_dot(P, x, cs, t, r, false, 1.0);
          e_model += (got - m) * (got - m);
          n_model += m * m;
          e_true += (got - tr) * (got - tr);
          n_true += tr * tr;
        }
      }
      const double nm = std::sqrt(e_model / std::max(n_model, 1e-300)), nt = std::sqrt(e_true / std::max(n_true, 1e-300));
      const bool ok = !nonfinite && nm < 5e-6 && nt < 1e-3;
      std::printf("%-34s rows %4d k %4d T %2d rpg %4d  r%-2d m%-2d  nrms vs model %.2e, vs exact %.2e  %s\n", name, cs.rows, cs.k, cs.T, cs.rpg, bn, tile, nm, nt, ok ? "ok" : "FAIL");
      if (!ok) note_fail();
      outs.push_back(y);
      keys.push_back(bn * 100 + tile);
    }
  }
  // a row is the same bits whatever the token tile and the pass width: m8, m16 and m32 of the same BN (same K order)
  for (size_t i = 0; i < outs.size(); i++)
    for (size_t j = i + 1; j < outs.size(); j++)
      if (keys[i] / 100 == keys[j] / 100 && cs.xmode < 5 && std::memcmp(outs[i].data(), outs[j].data(), outs[i].size() * 4) != 0) {
        std::printf("  FAIL: m%d and m%d differ bitwise (%s, r%d)\n", keys[i] % 100, keys[j] % 100, name, keys[i] / 100);
        note_fail();
      }
}

// every weight slot lands on its own activation: row r has a single weight (code 33 = +1, sc 1, d 1) at column (r * 37 + 11) % k, the others are code 32 (= 0)
static void impulses(int rows, int k, int T, int bn, int tile) {
  Planes P(rows, k);
  for (int r = 0; r < rows; r++) {
    for (int c = 0; c < k; c++) ref::put(P.lo.data() + (size_t)r * k / 2, P.hi.data() + (size_t)r * k / 4, c, (c == (r * 37 + 11) % k) ? 33 : 32);
    for (int i = 0; i < k / 16; i++) P.sc[(size_t)r * (k / 16) + i] = 1;
    for (int i = 0; i < k / 256; i++) P.d[(size_t)r * (k / 256) + i] = ref::d2h(1.0);
  }
  Case cs{rows, k, T, rows, 0, k, 0};
  std::vector<float> x((size_t)T * k);
  for (int t = 0; t < T; t++) for (int c = 0; c < k; c++) x[(size_t)t * k + c] = (float)(((t * 131 + c * 17) % 509) - 254) * 0.25f;  // exact in f16, distinct
  const std::vector<float> y = run_gemm(P, x, cs, bn, tile);
  int bad = 0;
  for (int t = 0; t < T; t++) for (int r = 0; r < rows; r++) if (y[(size_t)t * rows + r] != x[(size_t)t * k + (r * 37 + 11) % k]) bad++;
  std::printf("impulse rows %3d k %4d T %2d r%-2d m%-2d: %d wrong of %d  %s\n", rows, k, T, bn, tile, bad, T * rows, bad ? "FAIL" : "ok");
  if (bad) note_fail();
}


static const uint32_t SENT = 0x7fc00001u;  // a NaN payload no kernel produces: the guard words after an output
static std::vector<float> sentinel_vec(size_t n) { std::vector<float> v(n); for (auto &f : v) std::memcpy(&f, &SENT, 4); return v; }
static bool guard_intact(const std::vector<float> &y, size_t n) {
  for (size_t i = n; i < y.size(); i++) { uint32_t u; std::memcpy(&u, &y[i], 4); if (u != SENT) return false; }
  return true;
}
static bool same_bits(const float *a, const float *b, size_t n) { return std::memcmp(a, b, n * 4) == 0; }

// q6k_gemm_hmma75_m8_r16_pair: two plain GEMVs (rows0 / rows1 rows, one k, one x) in one launch are bit for bit the two single-matrix m8_r16 launches, and
// nothing is written past either output (the guard words after each)
static void check_pair(const char *name, int rows0, int rows1, int k, int T, Rng &rng, int mode, int xmode = 0, bool k512 = false) {
  const Planes P0 = random_planes(rows0, k, rng, mode), P1 = random_planes(rows1, k, rng, mode);
  const Case c0{rows0, k, T, rows0, 0, k, xmode}, c1{rows1, k, T, rows1, 0, k, xmode};
  const std::vector<float> x = make_x(c0, rng);
  const std::vector<float> w0 = run_gemm(P0, x, c0, 16, 8), w1 = run_gemm(P1, x, c1, 16, 8);  // the single-matrix kernel (checked against the model by check())
  std::vector<__half> x16 = act16(x, T, k);
  const float *xs = (const float *)(x16.data() + (size_t)T * k);
  std::vector<float> y0 = sentinel_vec((size_t)T * rows0 + 64), y1 = sentinel_vec((size_t)T * rows1 + 64);
  const int grid = (rows0 + 15) / 16 + (rows1 + 15) / 16;
  g_spans.clear();
  reg_planes(P0);
  reg_planes(P1);
  reg(x16.data(), x16.size() * 2);
  launch(grid, 128, [&] {
    auto run = [&](auto kern) {
      kern(P0.lo.data(), P0.hi.data(), P0.sc.data(), (const __half *)P0.d.data(), y0.data(), rows0, P1.lo.data(), P1.hi.data(), P1.sc.data(), (const __half *)P1.d.data(), y1.data(), rows1,
           x16.data(), xs, k, T, k);
    };
    if (k512) run(q6k_gemm_hmma75_m8_r16_pair_k512); else run(q6k_gemm_hmma75_m8_r16_pair);
  });
  const bool ok = same_bits(y0.data(), w0.data(), (size_t)T * rows0) && same_bits(y1.data(), w1.data(), (size_t)T * rows1) && guard_intact(y0, (size_t)T * rows0) && guard_intact(y1, (size_t)T * rows1);
  std::printf("pair%s %-30s rows %4d + %4d k %4d T %2d  bit for bit with two m8_r16 launches, guards intact: %s\n", k512 ? "_k512" : "", name, rows0, rows1, k, T, ok ? "ok" : "FAIL");
  if (!ok) note_fail();
}

// q6k_gemm_hmma75_m8_r16_swiglu: h = bf16(silu(min(g, lim)) * clamp(u, -lim, lim)) of the gate / up the single-matrix m8_r16 launches write, bit for bit
// (the same expf and bf16 round on the host), and within the bf16 rounding of a double model of the whole thing
// xscale < 1 brings gate and up down to O(1) (the planes' rms weight is ~3.4): the interior of the clamps, where every accumulator bit moves h; the run FAILS if less than a fifth of
// the (gate, up) pairs are interior there, so the check cannot silently go vacuous
static void check_swiglu(const char *name, int rows, int k, int T, float lim, Rng &rng, int mode, int xmode = 0, double xscale = 1.0) {
  const Planes PG = random_planes(rows, k, rng, mode), PU = random_planes(rows, k, rng, mode);
  const Case cs{rows, k, T, rows, 0, k, xmode};
  std::vector<float> x = make_x(cs, rng);
  if (xscale != 1.0) for (auto &v : x) v = (float)(v * xscale);
  const std::vector<float> g1 = run_gemm(PG, x, cs, 16, 8), u1 = run_gemm(PU, x, cs, 16, 8);
  std::vector<__half> x16 = act16(x, T, k);
  const float *xs = (const float *)(x16.data() + (size_t)T * k);
  std::vector<float> h = sentinel_vec((size_t)T * rows + 64);
  g_spans.clear();
  reg_planes(PG);
  reg_planes(PU);
  reg(x16.data(), x16.size() * 2);
  launch((rows + 15) / 16, 128, [&] {
    q6k_gemm_hmma75_m8_r16_swiglu(PG.lo.data(), PG.hi.data(), PG.sc.data(), (const __half *)PG.d.data(), PU.lo.data(), PU.hi.data(), PU.sc.data(), (const __half *)PU.d.data(), x16.data(), xs,
                                  h.data(), rows, k, T, k, lim);
  });
  // the dsx.cu swiglu kernel's arithmetic on the two GEMMs' outputs
  size_t bad = 0, off = 0, inside = 0;
  double worst_rel = 0;
  std::vector<double> sct(T);
  for (int tk = 0; tk < T; tk++) {
    float m = 0;
    for (int i = 0; i < k; i++) m = std::max(m, std::fabs(x[(size_t)tk * k + i]));
    sct[tk] = std::ldexp(1.0, (m > 0.f && m < INFINITY) ? std::max(-126, std::min(126, 14 - ilogbf(m))) : 0);
  }
  for (int tk = 0; tk < T; tk++)
    for (int r = 0; r < rows; r++) {
      const size_t i = (size_t)tk * rows + r;
      inside += std::fabs(g1[i]) < lim && std::fabs(u1[i]) < lim;
      const float gv = std::fmin(g1[i], lim), uv = std::fmin(std::fmax(u1[i], -lim), lim);
      const float want = bf16r(gv / (1.f + expf(-gv)) * uv);
      if (std::memcmp(&want, &h[i], 4) != 0 && !(std::isnan(want) && std::isnan(h[i]))) bad++;
      if (cs.xmode == 0) {  // the double model, from the model dots of both matrices
        const double gd = std::min((double)ref_dot(PG, x, cs, tk, r, true, sct[tk]), (double)lim), ud = std::min(std::max((double)ref_dot(PU, x, cs, tk, r, true, sct[tk]), -(double)lim), (double)lim);
        const double hd = gd / (1.0 + std::exp(-gd)) * ud;
        worst_rel = std::max(worst_rel, std::fabs(h[i] - hd) / (std::fabs(hd) + 1e-3));
        if (std::fabs(h[i] - hd) > 8e-3 * std::fabs(hd) + 1e-4) off++;  // bf16: 2^-9 relative, plus the fp32 sum order of the two dots
      }
    }
  const bool vacuous = xscale != 1.0 && inside * 5 < (size_t)T * rows;
  const bool ok = bad == 0 && off == 0 && !vacuous && guard_intact(h, (size_t)T * rows);
  std::printf("swiglu %-28s rows %4d k %4d T %2d lim %5.2f  vs single GEMMs + swiglu: %zu bit differences, vs the double model: %zu off (worst rel %.1e), %.0f%% of the pairs inside the clamps, guards %s  %s\n", name, rows, k, T,
              lim, bad, off, worst_rel, 100.0 * inside / ((double)T * rows), guard_intact(h, (size_t)T * rows) ? "intact" : "WRITTEN", vacuous ? "VACUOUS" : ok ? "ok" : "FAIL");
  if (!ok) note_fail();
}

int main() {
  Rng rng;
  const bool full = std::getenv("FULL") != nullptr;
  for (int bn : {64, 32, 16}) {
    impulses(96, 512, 5, bn, 16);
    impulses(96, 512, 32, bn, 32);
    if (bn != 64) { impulses(96, 512, 5, bn, 8); impulses(96, 768, 8, bn, 8); impulses(50, 1280, 1, bn, 8); }
  }
  impulses(37, 768, 16, 32, 16);
  impulses(37, 768, 8, 32, 8);
  impulses(37, 512, 3, 16, 8);
  for (int bn : {32, 16}) { impulses(40, 512, 8, bn, 51); impulses(37, 1536, 3, bn, 51); impulses(50, 1024, 1, bn, 51); }
  // Wave 12B: k512t, the whole passes (k % 512 == 0) and the k tail (k % 512 == 256: one chunk, 1.5 / 2.5 / 4.5 passes), down to a single chunk
  for (int bn : {32, 16}) {
    impulses(40, 512, 8, bn, 52); impulses(50, 1024, 1, bn, 52);
    impulses(37, 256, 5, bn, 52); impulses(37, 768, 3, bn, 52); impulses(50, 1280, 1, bn, 52); impulses(40, 1280, 8, bn, 52); impulses(33, 2304, 4, bn, 52);
  }
  // random planes: plain GEMVs (rpg = rows) and grouped ones, at emulation scale
  const char *names[] = {"gaussian", "outlier channels", "huge x (1e30)", "tiny x (1e-30)", "zero token row", "inf element", "nan element"};
  check("plain", Case{96, 512, 8, 96, 0, 512, 0}, rng, 0);
  check("plain T=1", Case{50, 256, 1, 50, 0, 256, 0}, rng, 0);
  check("plain T=4 k=768 (odd chunks)", Case{40, 768, 4, 40, 0, 768, 0}, rng, 0);
  check("plain T=9 odd rows", Case{37, 768, 9, 37, 0, 768, 0}, rng, 0);
  check("plain T=17", Case{64, 512, 17, 64, 0, 512, 0}, rng, 0);
  check("plain T=31 k=1280 (q_b like)", Case{64, 1280, 31, 64, 0, 1280, 0}, rng, 0);
  check("plain T=8 k=1280 (q_b like)", Case{50, 1280, 8, 50, 0, 1280, 0}, rng, 0);                 // Wave 12B: k512t, a 2.5-pass k
  check("plain T=8 k=1280 extreme codes", Case{37, 1280, 8, 37, 0, 1280, 0}, rng, 1);
  check("plain T=5 k=2304 all codes (sh_down)", Case{40, 2304, 5, 40, 0, 2304, 0}, rng, 2);   // 4.5 passes
  check("plain T=1 k=768 neg d", Case{33, 768, 1, 33, 0, 768, 0}, rng, 2);
  for (int xm = 1; xm <= 6; xm++) check(names[xm], Case{40, 768, 8, 40, 0, 768, xm}, rng, 0);  // the k tail under every activation mode
  check("plain T=32 extreme codes/scales", Case{64, 512, 32, 64, 0, 512, 0}, rng, 1);
  check("all 64 codes, +- d, +- sc T=8", Case{64, 768, 8, 64, 0, 768, 0}, rng, 2);
  check("all 64 codes, +- d, +- sc T=5", Case{48, 512, 5, 48, 0, 512, 0}, rng, 2);
  // grouped o_a: groups of rpg rows read x at gi * xgs, k = the group's width
  check("grouped (o_a like) T=8", Case{128, 256, 8, 32, 256, 1024, 0}, rng, 0);
  check("grouped (o_a like) T=32", Case{128, 512, 32, 64, 512, 1024, 0}, rng, 0);
  for (int xm = 1; xm <= 6; xm++) check(names[xm], Case{64, 512, 16, 64, 0, 512, xm}, rng, 0);
  for (int xm = 1; xm <= 6; xm++) check(names[xm], Case{64, 512, 8, 64, 0, 512, xm}, rng, 0);
  // Wave 11B: the pair (q_a + kv: 1280 + 512 rows, sh_gate + sh_up: 2304 + 2304, scaled down), including the boundary block of a row count that is not a multiple of 16
  const int pair_rows[][2] = {{80, 32}, {37, 50}, {16, 16}, {1, 1}, {33, 17}, {48, 16}, {5, 100}, {64, 64}};
  for (int T : {1, 4, 8})
    for (const auto &pr : pair_rows) check_pair("q_a/kv-like k=768", pr[0], pr[1], 768, T, rng, T == 8 ? 2 : 0);
  check_pair("k=512 extreme codes", 40, 24, 512, 8, rng, 1);
  check_pair("k=5120 (the real K)", 48, 32, 5120, 8, rng, 0);
  check_pair("k=5120 T=5", 80, 32, 5120, 5, rng, 2);
  check_pair("k=256 (one chunk)", 20, 10, 256, 3, rng, 0);
  for (int xm = 1; xm <= 4; xm++) check_pair(names[xm], 40, 24, 768, 8, rng, 0, xm);
  // Wave 12B: the same pair with 512-weight passes (k % 512 == 0: q_a + kv and sh_gate + sh_up at their real k = 5120)
  for (int T : {1, 4, 8})
    for (const auto &pr : pair_rows) check_pair("q_a/kv-like k=1024", pr[0], pr[1], 1024, T, rng, T == 8 ? 2 : 0, 0, true);
  check_pair("k=512 extreme codes", 40, 24, 512, 8, rng, 1, 0, true);
  check_pair("k=5120 (the real K)", 48, 32, 5120, 8, rng, 0, 0, true);
  check_pair("k=5120 T=5 all codes", 80, 32, 5120, 5, rng, 2, 0, true);
  check_pair("k=5120 T=1", 37, 50, 5120, 1, rng, 0, 0, true);
  for (int xm = 1; xm <= 4; xm++) check_pair(names[xm], 40, 24, 1024, 8, rng, 0, xm, true);
  // the fused gate + up + swiglu: lim 10 (clamps rarely), 0.7 (clamps both sides often)
  for (int T : {1, 4, 8})
    for (float lim : {10.f, 0.7f}) {
      check_swiglu("rows 64", 64, 768, T, lim, rng, 0);
      check_swiglu("rows 37 (boundary block)", 37, 512, T, lim, rng, T == 8 ? 2 : 0);
      check_swiglu("rows 5", 5, 256, T, lim, rng, 0);
    }
  // gate and up O(1): the interior of the clamps (and no clamp at all: 1e30), where every accumulator bit moves h
  for (int T : {1, 4, 8})
    for (float lim : {1e30f, 2.f, 1.f}) {
      check_swiglu("unsaturated rows 64", 64, 768, T, lim, rng, 0, 0, 1.0 / (3.4 * std::sqrt(768.0)));
      check_swiglu("unsaturated rows 37", 37, 512, T, lim, rng, 0, 0, 1.0 / (3.4 * std::sqrt(512.0)));
    }
  check_swiglu("unsaturated k=5120", 48, 5120, 8, 2.f, rng, 0, 0, 1.0 / (3.4 * std::sqrt(5120.0)));
  check_swiglu("k=5120 (the real K)", 48, 5120, 8, 10.f, rng, 0);
  check_swiglu("k=5120 T=5 all codes", 40, 5120, 5, 7.f, rng, 2);
  check_swiglu("extreme codes", 32, 512, 8, 3.f, rng, 1);
  for (int xm = 1; xm <= 4; xm++) check_swiglu(names[xm], 32, 768, 8, 10.f, rng, 0, xm);
  // the real matrices of a decode step (rows x k): the model's dense Q6 planes. The K loop, the pass count and the d fold are the real ones; rows are capped
  // (a block never reads another block's rows) to 80 = 5 tiles of 16 = 2.5 of 32, so the half-empty last r32 block and the tail rows are in the run
  struct Real { const char *name; int rows, k, groups; };
  const Real shapes[] = {
      {"576x5120", 576, 5120, 1},  {"1536x5120", 1536, 5120, 1}, {"2304x5120 sh_gate/up", 2304, 5120, 1}, {"5120x2304 sh_down", 5120, 2304, 1}, {"5120x8192 o_b", 5120, 8192, 1},
      {"512x5120 kv", 512, 5120, 1}, {"1280x5120 q_a", 1280, 5120, 1}, {"32768x1280 q_b", 32768, 1280, 1}, {"129280x5120 head", 129280, 5120, 1}, {"8192x4096 o_a (8 groups)", 8192, 4096, 8},
  };
  for (const Real &sh : shapes) {
    for (int T : {1, 4, 8}) {
      const int rows = full ? sh.rows : std::min(sh.rows, sh.groups > 1 ? 64 : 80);
      const int rpg = sh.groups > 1 ? (full ? sh.rows / sh.groups : 32) : rows;
      const int ldx = sh.groups > 1 ? (rows / rpg) * sh.k : sh.k;
      const int xgs = sh.groups > 1 ? sh.k : 0;
      char nm[96];
      std::snprintf(nm, sizeof nm, "real %s", sh.name);
      check(nm, Case{rows, sh.k, T, rpg, xgs, ldx, 0}, rng, sh.k == 5120 && T == 8 ? 2 : 0, true);
    }
  }
  std::printf("\n%s (%d failures)\n", g_fail ? "FAILED" : "ALL OK", g_fail);
  return g_fail ? 1 : 0;
}
