// wave12c_host_emu.cpp: runs the Wave 12C kernels (batch32_kernels.cuh: sparse_attn_merge_rf_batch12c, kv_norm_rope_store_batch12c) and the originals they
// stand beside (sparse_attn_merge_rf_batch, kv_norm_rope_store_batch) on the host, from the kernel source text as it is in the tree (wave12c_host_emu.sh
// extracts the functions and #includes them here; a MUTANT run injects one bug into the new kernels' text and the run must fail).
//
// This file is only the CUDA shim (the one of wave10a_host_emu.cpp): every CUDA thread of a block is a fiber (ucontext) of one host thread, scheduled
// round robin; __syncthreads, __syncwarp and __shfl_xor_sync are emulated. Not emulated: timing, register allocation, shared memory limits, the device's
// expf / sincosf (the host's differ in the last ulps, but old and new kernels run the same function here, so any difference is the kernels'). Run it
// with -ffp-contract=off and =fast: both kernels' `a += b * c` must contract alike, as nvcc's default --fmad=true does.
//
// Checks (exit 1 if any fails; each compares the bytes of every output buffer, NaN payloads included, old launch against new):
//  1. merge  sparse_attn_merge_rf_batch12c = sparse_attn_merge_rf_batch   B = 1, 4, 8, 16, 32 streams, S = 0, 1, 2, 4, 7, 8, 9, 16, 17, 33, 64 splits (all
//     alike), a different S per stream (mixed K), plain / edge-value / inf and NaN data, splits that attend nothing (m = -1e30, l = 0) or have m = -inf,
//     the last split holding the maximum, equal maxima; the split slots past S hold garbage that must not be read
//  2. pack   kv_norm_rope_store_batch12c = kv_norm_rope_store_batch (+ the host's upload of the descriptors)   B = 1..32: x, every window ring, the 40
//     bytes of each descriptor on the device (pad word included), and the descriptors past B left alone
#define _XOPEN_SOURCE 700  // ucontext (macOS needs it)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <ucontext.h>
#include <vector>
using std::max;
using std::min;

// ------------------------------------------------------------------ CUDA shim
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static  // one block runs at a time; kernels initialise their shared arrays themselves, as on the device
#define __restrict__

struct Dim3 { unsigned x = 1, y = 1, z = 1; };
static Dim3 threadIdx, blockIdx, blockDim, gridDim;
static int t_lane, t_warp;

struct float4 { float x, y, z, w; };
struct uint4 { unsigned x, y, z, w; };
static inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
typedef uint16_t __half;
typedef uint16_t __nv_bfloat16;
struct __half2 { uint16_t lo, hi; };

static inline uint16_t f2h(float f) {  // IEEE binary16, round to nearest even (cvt.rn.f16.f32)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int32_t exp = (int32_t)((u >> 23) & 0xff);
  uint32_t man = u & 0x7fffffu;
  if (exp == 0xff) return (uint16_t)(sign | 0x7c00u | (man ? 0x200u | (man >> 13) : 0));
  int32_t e = exp - 127 + 15;
  if (e >= 31) return (uint16_t)(sign | 0x7c00u);
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign;
    man |= 0x800000u;
    const int shift = 14 - e;
    uint32_t h = man >> shift;
    const uint32_t rem = man & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1))) h++;
    return (uint16_t)(sign | h);
  }
  uint32_t h = ((uint32_t)e << 10) | (man >> 13);
  const uint32_t rem = man & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1))) h++;
  return (uint16_t)(sign | h);
}
static inline __half2 __floats2half2_rn(float a, float b) { return {f2h(a), f2h(b)}; }
static inline __nv_bfloat16 __float2bfloat16(float f) {  // round to nearest even; NaN stays a quiet NaN
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if (std::isnan(f)) return (uint16_t)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
static inline float __bfloat162float(__nv_bfloat16 h) {
  const uint32_t u = (uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline float __ldcg(const float *p) { return *p; }
static inline float4 __ldg(const float4 *p) { return *p; }
static inline void __threadfence() {}
static inline float __fmul_rn(float a, float b) { volatile float r = a * b; return r; }  // never contracted into an FMA
static inline unsigned atomicAdd(unsigned *a, unsigned v) { const unsigned o = *a; *a += v; return o; }  // one fiber runs at a time

struct Fiber {
  ucontext_t ctx;
  bool done = false, blocked = false;
};
static ucontext_t g_sched;
static std::vector<Fiber> g_fib;
static int g_cur;
struct Bar {
  int n, cnt = 0;
  std::vector<int> waiting;
  explicit Bar(int n_) : n(n_) {}
  void wait() {
    if (++cnt == n) {
      cnt = 0;
      for (int f : waiting) g_fib[f].blocked = false;
      waiting.clear();
    } else {
      waiting.push_back(g_cur);
      g_fib[g_cur].blocked = true;
      swapcontext(&g_fib[g_cur].ctx, &g_sched);
    }
  }
};
static Bar *g_bar;
static std::vector<Bar *> g_wbar;
static uint64_t g_ex[32][32];
static inline void __syncthreads() { g_bar->wait(); }
static inline void __syncwarp() { g_wbar[t_warp]->wait(); }
template <class T> static inline T shfl_from(T v, int src_of_xor, bool is_xor) {
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(T));
  g_ex[t_warp][t_lane] = u;
  g_wbar[t_warp]->wait();
  const int src = is_xor ? (t_lane ^ src_of_xor) : src_of_xor;
  const uint64_t r = g_ex[t_warp][src];
  g_wbar[t_warp]->wait();
  T out;
  std::memcpy(&out, &r, sizeof(T));
  return out;
}
static inline float __shfl_xor_sync(unsigned, float v, int o) { return shfl_from(v, o, true); }
static inline float __shfl_sync(unsigned, float v, int src) { return shfl_from(v, src, false); }
struct float2 { float x, y; };
static inline float2 make_float2(float x, float y) { return {x, y}; }
static inline float __fmaf_rn(float a, float b, float c) { return std::fma(a, b, c); }
static inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
static inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline void emu_sincosf(float a, float *s, float *c) { *s = std::sin(a); *c = std::cos(a); }
#define sincosf emu_sincosf

// ------------------------------------------------------------------ the kernel text under test (wave12c_host_emu.sh writes it)
#include WAVE12C_GEN

// ------------------------------------------------------------------ launcher
static std::function<void()> g_kernel;
static void fiber_main() {
  g_kernel();
  g_fib[g_cur].done = true;
}
static bool g_shuffle = true;
static std::mt19937 g_rng(20261219);
static bool g_fail_fast = false;
static int g_fail = 0, g_checks = 0;

static void launch(Dim3 grid, unsigned block, std::function<void()> kern) {
  gridDim = grid;
  blockDim = {block, 1, 1};
  g_kernel = std::move(kern);
  static std::vector<char *> stacks;
  if (stacks.empty())
    for (int t = 0; t < 1024; t++) stacks.push_back(new char[64 * 1024]);
  std::vector<unsigned> order(grid.x * grid.y * grid.z);
  std::iota(order.begin(), order.end(), 0u);
  if (g_shuffle) std::shuffle(order.begin(), order.end(), g_rng);
  for (unsigned lin : order) {
    blockIdx = {lin % grid.x, (lin / grid.x) % grid.y, lin / (grid.x * grid.y)};
    Bar bar((int)block);
    g_bar = &bar;
    g_wbar.clear();
    for (unsigned w = 0; w < (block + 31) / 32; w++) g_wbar.push_back(new Bar(32));
    g_fib.assign(block, Fiber());
    for (unsigned t = 0; t < block; t++) {
      Fiber &f = g_fib[t];
      getcontext(&f.ctx);
      f.ctx.uc_stack.ss_sp = stacks[t];
      f.ctx.uc_stack.ss_size = 64 * 1024;
      f.ctx.uc_link = &g_sched;
      makecontext(&f.ctx, fiber_main, 0);
    }
    unsigned left = block;
    while (left) {
      bool ran = false;
      for (unsigned t = 0; t < block; t++) {
        Fiber &f = g_fib[t];
        if (f.done || f.blocked) continue;
        g_cur = (int)t;
        threadIdx = {t, 0, 0};
        t_lane = (int)(t & 31);
        t_warp = (int)(t >> 5);
        ran = true;
        swapcontext(&g_sched, &f.ctx);
        if (f.done) left--;
      }
      if (!ran) {
        std::fprintf(stderr, "DEADLOCK: block (%u,%u,%u) of grid (%u,%u,%u): %u threads left, none runnable\n", blockIdx.x, blockIdx.y, blockIdx.z, grid.x, grid.y, grid.z, left);
        std::exit(2);
      }
    }
    for (Bar *b : g_wbar) delete b;
    g_wbar.clear();
  }
}
static Dim3 D(unsigned x, unsigned y = 1, unsigned z = 1) { return {x, y, z}; }

// ------------------------------------------------------------------ data
static void check(const char *what, const void *a, const void *b, size_t bytes) {
  g_checks++;
  if (std::memcmp(a, b, bytes) == 0) return;
  g_fail++;
  const unsigned char *pa = (const unsigned char *)a, *pb = (const unsigned char *)b;
  size_t i = 0;
  while (pa[i] == pb[i]) i++;
  std::printf("FAIL %s: first differing byte %zu of %zu (old %02x, new %02x)\n", what, i, bytes, pa[i], pb[i]);
  if (g_fail_fast) std::exit(1);
}
// kinds of f32 test data: 0 plain, 1 with edge values (zeros, subnormals, huge, +-limit), 2 also inf / NaN
static float rnd(float scale, int kind) {
  static std::normal_distribution<float> nd(0.f, 1.f);
  static std::uniform_real_distribution<float> ud(0.f, 1.f);
  if (kind) {
    const float p = ud(g_rng);
    if (p < 0.03f) return 0.f;
    if (p < 0.04f) return -0.f;
    if (p < 0.07f) return (ud(g_rng) < 0.5f ? 1.f : -1.f) * 1e-40f * ud(g_rng);  // subnormals
    if (p < 0.10f) return (ud(g_rng) < 0.5f ? 1.f : -1.f) * std::ldexp(1.f, 80 + (int)(ud(g_rng) * 46));  // huge, up to 2^126
    if (p < 0.12f) return (ud(g_rng) < 0.5f ? 1.f : -1.f) * scale * 1e4f;
    if (kind > 1 && p < 0.13f) return std::numeric_limits<float>::infinity() * (ud(g_rng) < 0.5f ? 1.f : -1.f);
    if (kind > 1 && p < 0.14f) return std::numeric_limits<float>::quiet_NaN();
  }
  return nd(g_rng) * scale;
}
static std::vector<float> rvec(size_t n, float scale, int kind) {
  std::vector<float> v(n);
  for (auto &x : v) x = rnd(scale, kind);
  return v;
}
static const unsigned BATCHES[] = {1, 2, 3, 4, 7, 8, 9, 16, 32};

// ------------------------------------------------------------------ 1. the merge
static const int SLOTS = 64, HD = 512, RD = 64;  // splits a stream's partial slot holds (ATTN_SPLITS_MAIN), head dim, rope dim
static std::vector<float> make_freqs() {
  std::vector<float> f(RD / 2);
  for (int p = 0; p < RD / 2; p++) f[p] = std::pow(10000.f, -(float)p / (RD / 2));
  return f;
}
// shape: 0 random maxima, 1 the last split holds the maximum (ramp), 2 equal maxima, 3 splits that attend nothing (m = -1e30, l = 0) and m = -inf
static void run_merge(const char *tag, unsigned B, int H, const std::vector<int> &S, int kind, int shape) {
  const size_t zs = (size_t)H * (HD + 2), ld = SLOTS * zs;
  std::vector<float> part(B * ld);
  for (auto &x : part) x = rnd(3.f, 1);  // garbage in every slot: the splits past S must not be read
  for (unsigned t = 0; t < B; t++) {
    for (int z = 0; z < S[t]; z++) {
      for (int h = 0; h < H; h++) {
        float *p = &part[t * ld + z * zs + (size_t)h * (HD + 2)];
        for (int i = 0; i < HD; i++) p[i] = rnd(1.f, kind);
        float m = rnd(6.f, kind), l = std::fabs(rnd(20.f, kind));
        if (shape == 1) m = -5.f + 0.5f * z + 0.001f * h;
        if (shape == 2) m = 1.25f;
        if (shape == 3 && (t == 0 || z % 3 == 0)) {
          m = -1e30f;
          l = 0.f;
          for (int i = 0; i < HD; i++) p[i] = 0.f;
        } else if (shape == 3 && z % 5 == 1) {
          m = -std::numeric_limits<float>::infinity();
          l = 0.f;
        }
        p[HD] = m;
        p[HD + 1] = l;
      }
    }
  }
  std::vector<BatchAttn> d(B);
  for (unsigned t = 0; t < B; t++) d[t] = {nullptr, nullptr, nullptr, 0, S[t], (int)(g_rng() % 300000u), 0};
  auto sinks = rvec(H, 2.f, kind == 2 ? 1 : 0);
  auto freqs = make_freqs();
  const unsigned sentinel = 0xFFC0FFEEu;
  std::vector<float> oa((size_t)B * H * HD), ob = oa;
  std::memcpy(oa.data(), std::vector<unsigned>(oa.size(), sentinel).data(), oa.size() * 4);
  ob = oa;
  const int ldp = (int)ld;
  launch(D(B, H), 256, [&] { sparse_attn_merge_rf_batch(part.data(), ldp, sinks.data(), oa.data(), H, HD, freqs.data(), RD, d.data()); });
  launch(D(B, H), 256, [&] { sparse_attn_merge_rf_batch12c(part.data(), ldp, sinks.data(), ob.data(), H, HD, freqs.data(), RD, d.data()); });
  char nm[160];
  std::snprintf(nm, sizeof nm, "merge %s B %u H %d kind %d shape %d: o", tag, B, H, kind, shape);
  check(nm, oa.data(), ob.data(), oa.size() * 4);
}
static void test_merge() {
  const unsigned Bs[] = {1, 4, 8, 16, 32};
  const int splits[] = {0, 1, 2, 4, 7, 8, 9, 16, 17, 33, 64};
  for (unsigned B : Bs) {
    const int H = B >= 16 ? 2 : 4;
    for (int s : splits) {
      run_merge("S all alike", B, H, std::vector<int>(B, s), 0, 0);
      if (s == 1 || s == 8 || s == 33) {
        run_merge("S all alike", B, H, std::vector<int>(B, s), 1, 0);
        run_merge("S all alike", B, H, std::vector<int>(B, s), 2, 0);
      }
      if (s == 2 || s == 9 || s == 64) {
        for (int shape = 1; shape <= 3; shape++) run_merge("S all alike", B, H, std::vector<int>(B, s), 0, shape);
      }
    }
    for (int rep = 0; rep < 3; rep++) {  // a different S per stream, as the descriptors of a step with mixed K have
      std::vector<int> S(B);
      for (auto &s : S) s = 1 + (int)(g_rng() % SLOTS);
      run_merge("S mixed", B, H, S, rep == 2 ? 1 : 0, rep);
    }
  }
}

// ------------------------------------------------------------------ 2. the descriptors as an argument
static void test_pack() {
  const int n = 512, rd = 64, W = 128;
  const unsigned Bs[] = {1, 2, 3, 8, 9, 16, 32};
  for (unsigned B : Bs) {
    std::vector<std::vector<uint16_t>> ring_a(B), ring_b(B);
    std::vector<BatchAttn> da(B), db(B);
    for (unsigned t = 0; t < B; t++) {
      ring_a[t].assign((size_t)W * n, (uint16_t)(0x1234 ^ t));
      ring_b[t] = ring_a[t];
      const int pos = (int)(g_rng() % 100000u), s = 1 + (int)(g_rng() % 64);
      const __nv_bfloat16 *comp = (const __nv_bfloat16 *)(uintptr_t)(0xC0DE0000u + 16 * t);
      const int *idx = (const int *)(uintptr_t)(0x1D0000u + 4 * t);
      da[t] = {ring_a[t].data(), comp, idx, (int)t, s, pos, (int)(0xBEEF0000u + t)};
      db[t] = {ring_b[t].data(), comp, idx, (int)t, s, pos, (int)(0xBEEF0000u + t)};
    }
    auto xa = rvec((size_t)B * n, 1.f, 0), w = rvec(n, 1.f, 0), freqs = make_freqs();
    for (auto &v : w) v = std::fabs(v);
    auto xb = xa;
    launch(D(B), 1024, [&] { kv_norm_rope_store_batch(xa.data(), w.data(), n, 1e-6f, freqs.data(), rd, da.data(), W); });
    BatchAttnPack pk;
    std::memset(&pk, 0, sizeof pk);
    std::memcpy(pk.a, db.data(), B * sizeof(BatchAttn));
    std::vector<BatchAttn> dev(B + 3);
    std::memset(dev.data(), 0xAB, dev.size() * sizeof(BatchAttn));
    std::vector<BatchAttn> want = dev;
    std::memcpy(want.data(), db.data(), B * sizeof(BatchAttn));
    launch(D(B), 1024, [&] { kv_norm_rope_store_batch12c(xb.data(), w.data(), n, 1e-6f, freqs.data(), rd, pk, dev.data(), W); });
    char nm[128];
    std::snprintf(nm, sizeof nm, "pack B %u: x", B);
    check(nm, xa.data(), xb.data(), xa.size() * 4);
    for (unsigned t = 0; t < B; t++) {
      std::snprintf(nm, sizeof nm, "pack B %u: window ring of stream %u", B, t);
      check(nm, ring_a[t].data(), ring_b[t].data(), ring_a[t].size() * 2);
    }
    std::snprintf(nm, sizeof nm, "pack B %u: the descriptors on the device (and the ones past B untouched)", B);
    check(nm, want.data(), dev.data(), want.size() * sizeof(BatchAttn));
  }
}

int main(int argc, char **argv) {
  g_fail_fast = std::getenv("EMU_FAIL_FAST") != nullptr;
  const std::string only = argc > 1 ? argv[1] : "";
  struct { const char *name; void (*fn)(); } tests[] = {{"merge", test_merge}, {"pack", test_pack}};
  for (auto &t : tests) {
    if (!only.empty() && only != t.name) continue;
    const int before = g_fail, nc = g_checks;
    t.fn();
    std::printf("%-8s %5d checks, %d failed\n", t.name, g_checks - nc, g_fail - before);
    std::fflush(stdout);
  }
  std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
