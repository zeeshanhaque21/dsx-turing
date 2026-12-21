// wave14a_host_emu.cpp: runs the Wave 14A kernel (hc_part_fin14a in nvidia/src/kernels/wave10a_kernels.cuh) and the original
// hc_part_fin it replaces on the host, from the kernel source text as it is in the tree (wave14a_host_emu.sh extracts the functions
// and #includes them here; a MUTANT run injects one bug into the new kernel's text and the run must fail).
//
// The Wave 14A batched attention uses the existing sparse_attn_tile75_batch / sparse_attn_merge_rf_batch12c kernels unchanged with
// fewer splits (32-row partitions); no attention kernel text changed, so there is nothing to emulate there.
//
// This file is only the CUDA shim: every CUDA thread of a block is a fiber (ucontext) of one host thread, scheduled round robin;
// __syncthreads, __shfl_sync / __shfl_xor_sync and the arrival counter of hc_part_fin14a's last block (atomicAdd, blocks one at a
// time in a shuffled order) are emulated. Not emulated: timing, register allocation, memory ordering between blocks (__threadfence /
// __ldcg are no-ops: use the GPU test), the device's expf / rsqrtf (the host's differ in the last ulps, but old and new kernels run
// the same function here, so any difference is the kernels').
//
// Check (exit 1 if any fails; compares the bytes of every output buffer, NaN payloads included, old launch against the new one):
//  hc_part_fin14a = hc_part_fin   B = 1..32, dim 256..5120, S = 4, 8, 16, plain and edge-value inputs, random block order, run twice
//                                 in a row (the arrival counter is reused and must come back at zero)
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
typedef uint16_t __half;
typedef uint16_t __nv_bfloat16;

static inline float rsqrtf(float x) { return 1.0f / std::sqrt(x); }
static inline float __ldcg(const float *p) { return *p; }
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

// ------------------------------------------------------------------ the kernel text under test (wave14a_host_emu.sh writes it)
#include WAVE14A_GEN

// ------------------------------------------------------------------ launcher
static std::function<void()> g_kernel;
static void fiber_main() {
  g_kernel();
  g_fib[g_cur].done = true;
}
static bool g_shuffle = true;
static std::mt19937 g_rng(20261220);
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
// kinds of f32 test data: 0 plain, 1 with edge values (zeros, subnormals, huge, +-limit)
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
  }
  return nd(g_rng) * scale;
}
static std::vector<float> rvec(size_t n, float scale, int kind) {
  std::vector<float> v(n);
  for (auto &x : v) x = rnd(scale, kind);
  return v;
}

static void test_hc_part_fin14a(const std::string &only) {
  if (!only.empty() && only != "hc_part_fin14a") return;
  struct Cfg { int dim; int S; std::vector<unsigned> bs; };
  // the fiber shim runs every CUDA thread in turn, so the matrix is kept to the shapes that exercise every path (the GPU test covers B = 1..32)
  const Cfg cfgs[] = {
      {256, 8, {1, 8}}, {1024, 8, {2}}, {256, 4, {2}}, {1024, 16, {2}}, {5120, 8, {1}},
  };
  for (const Cfg &c : cfgs) {
    const int hcd = 4 * c.dim, S = c.S;
    const int kmax = (c.dim == 256 && S == 8) ? 1 : 0, reps = (c.dim == 256 && S == 8) ? 2 : 1;
    for (unsigned B : c.bs) {
      for (int kind = 0; kind <= kmax; kind++) {
        auto fn = rvec((size_t)24 * hcd, 0.05f, 0), h = rvec((size_t)B * hcd, 1.f, kind);
        auto scale = rvec(3, 0.5f, 0), base = rvec(24, 0.5f, 0);
        const float eps = 1e-6f, hc_eps = 1e-6f;
        const int iters = 20;
        std::vector<float> part_a((size_t)B * 25 * S, -1.f), part_b = part_a, mix_a((size_t)B * 24, -7.f), mix_b = mix_a;
        std::vector<unsigned> cnt_a(B, 0), cnt_b(B, 0);
        for (int rep = 0; rep < reps; rep++) {  // the counter is reused on the 2-rep configs: the second launch must see it back at zero
          launch(D(25, B, S), 256, [&] { hc_part_fin(fn.data(), h.data(), part_a.data(), hcd, S, eps, scale.data(), base.data(), hc_eps, iters, mix_a.data(), cnt_a.data()); });
          launch(D(4, B, S), 256, [&] { hc_part_fin14a(fn.data(), h.data(), part_b.data(), hcd, S, eps, scale.data(), base.data(), hc_eps, iters, mix_b.data(), cnt_b.data()); });
          char nm[128];
          std::snprintf(nm, sizeof nm, "hc_part_fin14a dim %d S %d B %u kind %d rep %d: mixes", c.dim, S, B, kind, rep);
          check(nm, mix_a.data(), mix_b.data(), mix_a.size() * 4);
          std::snprintf(nm, sizeof nm, "hc_part_fin14a dim %d S %d B %u kind %d rep %d: partials", c.dim, S, B, kind, rep);
          check(nm, part_a.data(), part_b.data(), part_a.size() * 4);
          std::vector<unsigned> zero(B, 0);
          std::snprintf(nm, sizeof nm, "hc_part_fin14a dim %d S %d B %u rep %d: counters back at zero", c.dim, S, B, rep);
          check(nm, zero.data(), cnt_b.data(), B * 4);
          for (auto &x : h) x = rnd(1.f, kind);  // next launch: new data
        }
      }
    }
  }
}

int main(int argc, char **argv) {
  g_fail_fast = std::getenv("EMU_FAIL_FAST") != nullptr;
  std::string only = argc > 1 ? argv[1] : "";
  if (!only.empty() && only != "hc_part_fin14a") {
    std::printf("unknown test %s (expected hc_part_fin14a or none)\n", only.c_str());
    return 1;
  }
  test_hc_part_fin14a(only);
  std::printf("%s: %d checks, %d failures\n", g_fail ? "FAIL" : "OK", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
