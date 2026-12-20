// wave10a_host_emu.cpp: runs the Wave 10A fused kernels (nvidia/src/kernels/wave10a_kernels.cuh, repack_expert in expert_fast.cuh) and the original
// kernels they replace on the host, from the kernel source text as it is in the tree (wave10a_host_emu.sh extracts the functions and #includes them
// here; a MUTANT run injects one bug into the new kernels' text and the run must fail).
//
// This file is only the CUDA shim: every CUDA thread of a block is a fiber (ucontext) of one host thread, scheduled round robin; __syncthreads, __syncwarp,
// __shfl_sync / __shfl_xor_sync and the arrival counter of hc_part_fin's last block (atomicAdd, blocks one at a time in a shuffled order) are emulated.
// Not emulated: timing, register allocation, memory ordering between blocks (__threadfence / __ldcg are no-ops: use the GPU test), the device's expf /
// rsqrtf (the host's differ in the last ulps, but old and new kernels run the same function here, so any difference is the kernels').
//
// Checks (exit 1 if any fails; each compares the bytes of every output buffer, NaN payloads included, old launches against the fused one):
//  1. hc_part_fin    = hc_part + hc_reduce + hc_finish_w          B = 1..32, dim 256 / 1024 / 4096, random block order, run twice in a row (the counter)
//  2. combine_post_rows = [hc_add_post_rows] + combine_experts + hc_post   B = 1..32, dim 8..4096, cpu_mask 0..7, 0..2 aux, with and without injection
//  3. swiglu_act_f16 = swiglu + q6k_act_f16_75                    B = 1..32, inter 8..4096, limits, negative / subnormal / huge / inf / NaN inputs
//  4. round_act_f16  = round_bf16 + q6k_act_f16_75                B = 1..32, rows 8..8192
//  5. rms_act_f16    = rmsnorm (in place and not, rounded or not) + q6k_act_f16_75
//  6. hc_pre_norm_act_rows = hc_pre_norm_rows + q6k_act_f16_75    B = 1..32, d 8..8192, rounded or not
//  7. repack_expert  = repack_expert_ref (the original kernel)    Q2_K, IQ3_XXS, IQ2_XXS, IQ1_S, IQ2_XS, IQ2_S and types the new kernel hands back
//     (Q8_0, Q3_K), partial last blocks, sources 2 bytes off any 4-byte boundary, every destination byte compared (unwritten bytes included)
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

// ------------------------------------------------------------------ the kernel text under test (wave10a_host_emu.sh writes it)
#include WAVE10A_GEN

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

// ------------------------------------------------------------------ 1. hc_part_fin
static void test_hc_part_fin() {
  struct Cfg { int dim; std::vector<unsigned> bs; };
  const Cfg cfgs[] = {{256, {1, 2, 3, 8, 32}}, {1024, {1, 2, 4, 9, 16, 32}}, {4096, {2, 8}}};
  for (const Cfg &c : cfgs) {
    const int hcd = 4 * c.dim, S = 8;
    for (unsigned B : c.bs) {
      for (int kind = 0; kind <= 1; kind++) {
        auto fn = rvec((size_t)24 * hcd, 0.05f, 0), h = rvec((size_t)B * hcd, 1.f, kind);
        auto scale = rvec(3, 0.5f, 0), base = rvec(24, 0.5f, 0);
        const float eps = 1e-6f, hc_eps = 1e-6f;
        const int iters = 20;
        std::vector<float> part_a((size_t)B * 25 * S, -1.f), part_b = part_a, mix_a((size_t)B * 24, -7.f), mix_b = mix_a;
        std::vector<unsigned> cnt(B, 0);
        for (int rep = 0; rep < 2; rep++) {  // the counter is reused: the second launch must see it back at zero
          launch(D(25, B, S), 256, [&] { hc_part(fn.data(), h.data(), part_a.data(), hcd, S); });
          launch(D(B), 32, [&] { hc_reduce(part_a.data(), mix_a.data(), hcd, S, eps); });
          launch(D((B + 3) / 4), 128, [&] { hc_finish_w(mix_a.data(), scale.data(), base.data(), hc_eps, iters, (int)B); });
          launch(D(25, B, S), 256, [&] { hc_part_fin(fn.data(), h.data(), part_b.data(), hcd, S, eps, scale.data(), base.data(), hc_eps, iters, mix_b.data(), cnt.data()); });
          char nm[96];
          std::snprintf(nm, sizeof nm, "hc_part_fin dim %d B %u kind %d rep %d: mixes", c.dim, B, kind, rep);
          check(nm, mix_a.data(), mix_b.data(), mix_a.size() * 4);
          std::snprintf(nm, sizeof nm, "hc_part_fin dim %d B %u kind %d rep %d: partials", c.dim, B, kind, rep);
          check(nm, part_a.data(), part_b.data(), part_a.size() * 4);
          std::vector<unsigned> zero(B, 0);
          std::snprintf(nm, sizeof nm, "hc_part_fin dim %d B %u rep %d: counters back at zero", c.dim, B, rep);
          check(nm, zero.data(), cnt.data(), B * 4);
          for (auto &x : h) x = rnd(1.f, kind);  // next launch: new data
        }
      }
    }
  }
}

// ------------------------------------------------------------------ 2. combine_post_rows
static void test_combine() {
  const int dims[] = {8, 256, 1000, 4096};
  for (int dim : dims) {
    for (unsigned B : BATCHES) {
      if (dim == 4096 && B > 8) continue;
      for (int cpu_mask = 0; cpu_mask < 8; cpu_mask += (dim == 4096 ? 3 : 1)) {
        for (int n_aux = 0; n_aux <= 2; n_aux++) {
          for (int inj = 0; inj <= 1; inj++) {
            const int kind = (cpu_mask + n_aux + inj) % 3;
            const size_t slot = XCH_SLOT(dim), xsz = XCH_X + 6 * slot;
            std::vector<unsigned char> xch(xsz);
            for (size_t i = 0; i + 4 <= xsz; i += 4) {
              const float f = rnd(2.f, kind == 2 ? 1 : 0);
              std::memcpy(&xch[i], &f, 4);
            }
            const int cpu2_off = (int)XCH_Y_AUX(2, dim), cpu3_off = (int)XCH_Y_AUX(3, dim), inj_off = inj ? (int)XCH_Y_AUX(1, dim) : -1;
            auto a0 = rvec((size_t)B * dim, 1.f, kind), out0 = rvec((size_t)B * dim, 1.f, kind), h0 = rvec((size_t)B * 4 * dim, 1.f, kind);
            auto prev = rvec((size_t)B * 24, 0.5f, 0), mixes = rvec((size_t)B * 24, 0.5f, 0);
            // the old launches (the deferred injection first, then the combine, then the closing hc_post)
            auto a_a = a0, h_a = h0, a_b = a0, h_b = h0;
            if (inj) launch(D((dim + 255) / 256, B), 256, [&] { hc_add_post_rows(h_a.data(), (const float *)(xch.data() + inj_off), prev.data() + 4, dim); });
            launch(D((B * dim + 255) / 256), 256, [&] { combine_experts(a_a.data(), out0.data(), xch.data(), dim, cpu_mask, n_aux, (int)B, cpu2_off, cpu3_off); });
            launch(D(B), 256, [&] { hc_post(h_a.data(), a_a.data(), mixes.data(), dim); });
            launch(D((dim + 255) / 256, B), 256, [&] { combine_post_rows(a_b.data(), out0.data(), xch.data(), dim, cpu_mask, n_aux, cpu2_off, cpu3_off, h_b.data(), inj_off, prev.data() + 4, mixes.data()); });
            char nm[128];
            std::snprintf(nm, sizeof nm, "combine_post_rows dim %d B %u mask %d aux %d inj %d: a", dim, B, cpu_mask, n_aux, inj);
            check(nm, a_a.data(), a_b.data(), a_a.size() * 4);
            std::snprintf(nm, sizeof nm, "combine_post_rows dim %d B %u mask %d aux %d inj %d: h", dim, B, cpu_mask, n_aux, inj);
            check(nm, h_a.data(), h_b.data(), h_a.size() * 4);
          }
        }
      }
    }
  }
}

// ------------------------------------------------------------------ 3-6. the activation conversions
// q6k_act_f16_75's buffer: [T][ldx] f16, then T f32 scales
struct Act {
  std::vector<uint16_t> y;
  Act(unsigned T, int ldx) : y(((size_t)T * ldx * 2 + (size_t)T * 4 + 1) / 2, 0xA5A5) {}
};
static void check_act(const char *what, unsigned B, int ldx, const Act &a, const Act &b) {
  char nm[160];
  std::snprintf(nm, sizeof nm, "%s B %u ldx %d: f16 rows + scales", what, B, ldx);
  check(nm, a.y.data(), b.y.data(), a.y.size() * 2);
}
static void test_swiglu() {
  const int inters[] = {8, 16, 264, 2304, 4096};
  const float lims[] = {7.f, 1e-3f, 1e30f};
  for (int inter : inters) {
    for (unsigned B : BATCHES) {
      if (inter >= 2304 && B > 8) continue;
      for (float lim : lims) {
        for (int kind = 0; kind <= 2; kind++) {
          const int ldgu = inter + (kind == 1 ? 8 : 0);
          auto g = rvec((size_t)B * ldgu, 3.f, kind), u = rvec((size_t)B * ldgu, 3.f, kind);
          std::vector<float> h_a((size_t)B * inter, -3.f), h_b = h_a;
          Act a(B, inter), b(B, inter);
          launch(D((inter + 255) / 256, B), 256, [&] { swiglu(g.data(), u.data(), ldgu, nullptr, h_a.data(), inter, lim); });
          launch(D(B), 256, [&] { q6k_act_f16_75(h_a.data(), (__half *)a.y.data(), inter); });
          launch(D(B), 256, [&] { swiglu_act_f16(g.data(), u.data(), ldgu, h_b.data(), (__half *)b.y.data(), inter, lim); });
          char nm[96];
          std::snprintf(nm, sizeof nm, "swiglu_act_f16 B %u inter %d lim %g kind %d: h", B, inter, lim, kind);
          check(nm, h_a.data(), h_b.data(), h_a.size() * 4);
          check_act("swiglu_act_f16", B, inter, a, b);
        }
      }
    }
  }
}
static void test_round() {
  const int ldxs[] = {8, 24, 1024, 8192};
  for (int ldx : ldxs) {
    for (unsigned B : BATCHES) {
      if (ldx >= 8192 && B > 8) continue;
      for (int kind = 0; kind <= 2; kind++) {
        auto x0 = rvec((size_t)B * ldx, 2.f, kind);
        auto x_a = x0, x_b = x0;
        Act a(B, ldx), b(B, ldx);
        launch(D((B * ldx + 255) / 256), 256, [&] { round_bf16(x_a.data(), (int)(B * ldx)); });
        launch(D(B), 256, [&] { q6k_act_f16_75(x_a.data(), (__half *)a.y.data(), ldx); });
        launch(D(B), 256, [&] { round_act_f16(x_b.data(), (__half *)b.y.data(), ldx); });
        char nm[96];
        std::snprintf(nm, sizeof nm, "round_act_f16 B %u ldx %d kind %d: x", B, ldx, kind);
        check(nm, x_a.data(), x_b.data(), x_a.size() * 4);
        check_act("round_act_f16", B, ldx, a, b);
      }
    }
  }
}
static void test_rms() {
  const int ns[] = {8, 1016, 1024, 4096};
  for (int n : ns) {
    for (unsigned B : BATCHES) {
      if (n >= 4096 && B > 8) continue;
      for (int round = 0; round <= 1; round++) {
        for (int inplace = 0; inplace <= 1; inplace++) {
          const int kind = (round + inplace + (int)B) % 3;
          auto x0 = rvec((size_t)B * n, 2.f, kind), w = rvec(n, 1.f, 0);
          const float eps = 1e-6f;
          auto x_a = x0, x_b = x0;
          std::vector<float> o_a(inplace ? 0 : (size_t)B * n, 5.f), o_b = o_a;
          float *oa = inplace ? x_a.data() : o_a.data(), *ob = inplace ? x_b.data() : o_b.data();
          Act a(B, n), b(B, n);
          launch(D(B), 1024, [&] { rmsnorm(x_a.data(), w.data(), oa, n, n, n, eps, round); });
          launch(D(B), 256, [&] { q6k_act_f16_75(oa, (__half *)a.y.data(), n); });
          launch(D(B), 1024, [&] { rms_act_f16(x_b.data(), w.data(), ob, (__half *)b.y.data(), n, eps, round); });
          char nm[96];
          std::snprintf(nm, sizeof nm, "rms_act_f16 B %u n %d round %d inplace %d: out", B, n, round, inplace);
          check(nm, inplace ? x_a.data() : o_a.data(), inplace ? x_b.data() : o_b.data(), (size_t)B * n * 4);
          check_act("rms_act_f16", B, n, a, b);
        }
      }
    }
  }
}
static void test_hc_pre_norm_act() {
  const int ds[] = {8, 1024, 1032, 2048, 4096, 8192};
  for (int d : ds) {
    for (unsigned B : BATCHES) {
      if (d >= 4096 && B > 4) continue;
      for (int round = 0; round <= 1; round++) {
        const int kind = (round + (int)B) % 3;
        auto h = rvec((size_t)B * 4 * d, 1.f, kind), w = rvec(d, 1.f, 0), mixes = rvec((size_t)B * 24, 0.7f, 0);
        const float eps = 1e-6f;
        std::vector<float> y_a((size_t)B * d, 9.f), y_b = y_a;
        Act a(B, d), b(B, d);
        launch(D((d + 1023) / 1024, B), 1024, [&] { hc_pre_norm_rows(h.data(), mixes.data(), y_a.data(), w.data(), d, eps, round); });
        launch(D(B), 256, [&] { q6k_act_f16_75(y_a.data(), (__half *)a.y.data(), d); });
        launch(D((d + 1023) / 1024, B), 1024, [&] { hc_pre_norm_act_rows(h.data(), mixes.data(), y_b.data(), w.data(), d, eps, round, (__half *)b.y.data()); });
        char nm[96];
        std::snprintf(nm, sizeof nm, "hc_pre_norm_act_rows B %u d %d round %d: y", B, d, round);
        check(nm, y_a.data(), y_b.data(), y_a.size() * 4);
        check_act("hc_pre_norm_act_rows", B, d, a, b);
      }
    }
  }
}

// ------------------------------------------------------------------ 7. repack_expert
static void test_repack() {
  struct Ty { int id; int bs; const char *name; };
  // bs: bytes 256 weights take in the source (Q8_0: 8 blocks of 34; Q3_K 110)
  const Ty tys[] = {{10, 84, "Q2_K"}, {18, 98, "IQ3_XXS"}, {16, 66, "IQ2_XXS"}, {19, 50, "IQ1_S"}, {17, 74, "IQ2_XS"}, {22, 82, "IQ2_S"}, {8, 34 * 8, "Q8_0 (old path)"}, {11, 110, "Q3_K (old path)"}};
  const int ks[] = {256, 512, 4096};
  const int rowss[] = {1, 3, 16, 255, 256, 257, 1000};
  for (const Ty &t : tys) {
    for (int k : ks) {
      for (int rows : rowss) {
        const size_t nb = (size_t)rows * (k / 256), bytes = nb * t.bs;
        if (nb > 20000) continue;
        for (int off : {0, 2}) {  // a source 2 bytes off a 4-byte boundary
          std::vector<unsigned char> raw(bytes + 8), da(bytes + 16, 0xAA), db(bytes + 16, 0xAA);
          for (auto &c : raw) c = (unsigned char)(g_rng() & 0xff);
          const unsigned char *src = raw.data() + off;
          const unsigned blocks = (unsigned)(t.id == 8 ? (size_t)rows * (k / 32) : nb);
          const unsigned grid = (blocks + 255) / 256;
          launch(D(grid), 256, [&] { repack_expert_ref(t.id, src, da.data(), rows, k); });
          launch(D(grid), 256, [&] { repack_expert(t.id, src, db.data(), rows, k); });
          char nm[128];
          std::snprintf(nm, sizeof nm, "repack_expert %s rows %d k %d src+%d", t.name, rows, k, off);
          check(nm, da.data(), db.data(), da.size());
        }
      }
    }
  }
}

int main(int argc, char **argv) {
  g_fail_fast = std::getenv("EMU_FAIL_FAST") != nullptr;
  const std::string only = argc > 1 ? argv[1] : "";
  struct { const char *name; void (*fn)(); } tests[] = {{"hc_part_fin", test_hc_part_fin}, {"combine", test_combine},       {"swiglu", test_swiglu},
                                                        {"round", test_round},             {"rms", test_rms},               {"hc_pre_norm_act", test_hc_pre_norm_act},
                                                        {"repack", test_repack}};
  for (auto &t : tests) {
    if (!only.empty() && only != t.name) continue;
    const int before = g_fail, nc = g_checks;
    t.fn();
    std::printf("%-18s %5d checks, %d failed\n", t.name, g_checks - nc, g_fail - before);
    std::fflush(stdout);
  }
  std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
