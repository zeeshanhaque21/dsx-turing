// sample_host_emu.cpp: runs the real sample_f32_batch source (nvidia/src/kernels/sample.cuh, included unchanged) on the host.
//
// This file is only the CUDA shim around it: every CUDA thread of a block is a host thread, __syncthreads / __syncthreads_or / __shfl_xor_sync /
// __shfl_up_sync / atomicMin / atomicMax are emulated, so the argmax reduction, the slice split, the inclusive scan, the winner search and the walk
// all run as written. Not emulated: timing, register allocation, the device's expf (the host's differs in the last ulps: the checks below allow
// for it), bank conflicts (use nvcc -Xptxas=-v and the GPU test for those).
//
// Checks (exit 1 if any fails, every failure class printed):
//  1. greedy: token and non-finite flag against the CPU's `sample::argmax` (lowest id among equal logits, NaN never wins, all -inf / all NaN -> 0) over
//     vocabulary sizes around the thread-count boundaries, ties across slice and warp boundaries, +-inf, NaN, strided rows (ld > n), draws = null;
//  2. sampled: the token against an independent model of `Sampler::dist` + `Sampler::sample` (f64 weights, the CPU's walk): the same token except
//     within 5e-5 of a boundary between two tokens' mass (counted), never a token under the 30 T cutoff, tokens monotone in u, a stratified sweep
//     whose per-token counts match the exact probabilities, u = 0 -> the first candidate, u >= 1 -> the last candidate (the rounding fallback),
//     a candidate exactly at the cutoff (and one at -25 against a -20 cutoff) reachable only by the right threshold;
//  3. degenerate draws: temperature 0 / negative / NaN / inf / 1e-39 (1 / T overflows), +inf maximum, all -inf, all NaN -> the argmax, no NaN token;
//  4. mixed rows in one launch (greedy and sampled streams side by side).
#define _XOPEN_SOURCE 700  // ucontext (macOS needs it)
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <ucontext.h>
#include <vector>
using std::isfinite;
using std::isnan;
using std::min;

// ------------------------------------------------------------------ CUDA shim
// Every CUDA thread of a block is a fiber (ucontext) of one host thread, scheduled round robin; a barrier parks the fibers that arrive until the last one
// does. Host threads would do the same, 100 times slower: the 1024-thread barriers dominate.
#define __global__
#define __device__
#define __launch_bounds__(...)
#define __shared__ static  // one block runs at a time

struct Dim { unsigned x, y, z; };
static Dim threadIdx, blockIdx;  // the running fiber's (set by the scheduler)
static int t_lane, t_warp;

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
    if (++cnt == n) {  // the last to arrive releases the others and goes on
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
static int g_or[1024];

static inline void __syncthreads() { g_bar->wait(); }
static inline int __syncthreads_or(int p) {
  g_or[threadIdx.x] = p;
  g_bar->wait();
  int r = 0;
  for (int i = 0; i < 1024; i++) r |= g_or[i];
  g_bar->wait();
  return r;
}
template <class T> static inline T shfl_from(T v, int off, bool up) {
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(T));
  g_ex[t_warp][t_lane] = u;
  g_wbar[t_warp]->wait();
  const int src = up ? (t_lane >= off ? t_lane - off : t_lane) : (t_lane ^ off);
  const uint64_t r = g_ex[t_warp][src];
  g_wbar[t_warp]->wait();
  T out;
  std::memcpy(&out, &r, sizeof(T));
  return out;
}
static inline float __shfl_xor_sync(unsigned, float v, int o) { return shfl_from(v, o, false); }
static inline int __shfl_xor_sync(unsigned, int v, int o) { return shfl_from(v, o, false); }
static inline double __shfl_up_sync(unsigned, double v, unsigned d) { return shfl_from(v, (int)d, true); }
static inline int atomicMin(int *a, int v) { int o = *a; if (v < o) *a = v; return o; }  // one fiber runs at a time
static inline int atomicMax(int *a, int v) { int o = *a; if (v > o) *a = v; return o; }
static inline float __fsub_rn(float a, float b) { volatile float r = a - b; return r; }
static inline float __fmul_rn(float a, float b) { volatile float r = a * b; return r; }

#include SAMPLE_CUH  // the kernel text under test (sample_host_emu.sh passes the path, or a mutated copy)

static struct { const float *logits; int n, ld; const SampleDraw *draws; unsigned *out; int rows; } g_args;

static void fiber_main() {
  for (int b = 0; b < g_args.rows; b++) {  // the block's `static` shared arrays are re-initialised by the kernel itself, as on the device
    blockIdx = {(unsigned)b, 0, 0};
    sample_f32_batch(g_args.logits, g_args.n, g_args.ld, g_args.draws, g_args.out);
    g_bar->wait();
  }
  g_fib[g_cur].done = true;
}

static void launch(const float *logits, int n, int ld, const SampleDraw *draws, unsigned *out, int rows) {
  Bar bar(1024);
  g_bar = &bar;
  g_wbar.clear();
  for (int w = 0; w < 32; w++) g_wbar.push_back(new Bar(32));
  g_args = {logits, n, ld, draws, out, rows};
  static std::vector<char *> stacks;  // allocated once: a launch only re-makes the contexts
  if (stacks.empty())
    for (int t = 0; t < 1024; t++) stacks.push_back(new char[64 * 1024]);
  g_fib.assign(1024, Fiber());
  for (int t = 0; t < 1024; t++) {
    Fiber &f = g_fib[t];
    getcontext(&f.ctx);
    f.ctx.uc_stack.ss_sp = stacks[t];
    f.ctx.uc_stack.ss_size = 64 * 1024;
    f.ctx.uc_link = &g_sched;
    makecontext(&f.ctx, fiber_main, 0);
  }
  int left = 1024;
  while (left) {
    bool ran = false;
    for (int t = 0; t < 1024; t++) {
      Fiber &f = g_fib[t];
      if (f.done || f.blocked) continue;
      g_cur = t;
      threadIdx = {(unsigned)t, 0, 0};
      t_lane = t & 31;
      t_warp = t >> 5;
      swapcontext(&g_sched, &f.ctx);
      ran = true;
      if (f.done) left--;
    }
    if (!ran) { std::printf("DEADLOCK: every fiber is parked on a barrier\n"); std::exit(2); }
  }
  for (auto *b : g_wbar) delete b;
}

// ------------------------------------------------------------------ reference models (independent of the kernel text)
static int g_fail = 0, g_checks = 0;
#define CHECK(c, ...) do { g_checks++; if (!(c)) { g_fail++; if (g_fail <= 40) { std::printf("FAIL %d: ", __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } if (std::getenv("EMU_FAIL_FAST")) { std::printf("%d checks, %d failed (stopped at the first failure)\n", g_checks, g_fail); std::exit(1); } } } while (0)

static uint64_t rs = 0x9E3779B97F4A7C15ull;
static uint64_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double unif() { return (rnd() >> 11) / 9007199254740992.0; }
static float normal() { double s = 0; for (int i = 0; i < 12; i++) s += unif(); return (float)(s - 6.0); }

// core/src/server/sample.rs `argmax`: best = (0, -inf); v > best
static unsigned ref_argmax(const float *v, int n) {
  float bv = -INFINITY;
  int bi = 0;
  for (int i = 0; i < n; i++)
    if (v[i] > bv) { bv = v[i]; bi = i; }
  return (unsigned)bi;
}
static int ref_bad(const float *v, int n) {
  for (int i = 0; i < n; i++)
    if (!std::isfinite(v[i])) return 1;
  return 0;
}

struct Cdf {
  bool greedy = true;
  float th = 0;
  std::vector<int> idx;
  std::vector<long double> cum;  // cum[j] = mass of candidates 0..j
};
// Sampler::dist at top_p >= 1: candidates within 30 T of the maximum in index order, weights exp((l - mx) as f64 / T)
static Cdf ref_cdf(const float *v, int n, float T) {
  Cdf c;
  if (!(T > 0) || !std::isfinite(T) || !std::isfinite(1.0f / T)) return c;  // the kernel's overflow guard: such a draw is the argmax
  float mx = -INFINITY;
  for (int i = 0; i < n; i++)
    if (!std::isnan(v[i])) mx = std::max(mx, v[i]);
  if (!std::isfinite(mx)) return c;
  volatile float t30 = 30.f * T;
  volatile float th = mx - t30;
  c.th = th;
  const double inv_t = 1.0 / (double)T;
  long double acc = 0;
  for (int i = 0; i < n; i++) {
    if (v[i] >= c.th) {
      volatile float d = v[i] - mx;
      acc += std::exp((double)d * inv_t);
      c.idx.push_back(i);
      c.cum.push_back(acc);
    }
  }
  c.greedy = false;
  return c;
}
// Sampler::sample's walk: the first candidate whose cumulative mass passes r
static unsigned ref_pick(const Cdf &c, const float *v, int n, double u) {
  if (c.greedy) return ref_argmax(v, n);
  const long double r = (long double)u * c.cum.back();
  for (size_t j = 0; j < c.cum.size(); j++)
    if (r < c.cum[j]) return (unsigned)c.idx[j];
  return (unsigned)c.idx.back();
}
// whether `tok` is the pick for some r within eps * total of u * total
static bool near_pick(const Cdf &c, unsigned tok, double u, long double eps) {
  if (c.greedy) return false;
  const long double tot = c.cum.back(), r = (long double)u * tot;
  for (size_t j = 0; j < c.idx.size(); j++)
    if ((unsigned)c.idx[j] == tok) {
      const long double lo = j ? c.cum[j - 1] : 0, hi = c.cum[j];
      return r >= lo - eps * tot && r < hi + eps * tot;
    }
  return false;
}

static std::vector<float> make_row(int n, int kind) {
  std::vector<float> v(n);
  for (int i = 0; i < n; i++) {
    switch (kind) {
      case 0: v[i] = normal() * 2.f + 1.f; break;                           // plain
      case 1: v[i] = (float)((int)(rnd() % 7) - 3) * 0.5f; break;           // few levels: ties everywhere
      case 2: v[i] = -(float)(1 + rnd() % 50); break;                       // negative only
      case 3: v[i] = -INFINITY; break;                                      // all -inf
      case 4: v[i] = (rnd() % 5 == 0) ? NAN : normal(); break;              // NaN sprinkled
      case 5: v[i] = (rnd() % 9 == 0) ? -INFINITY : normal() * 3.f; break;  // -inf sprinkled
      case 6: v[i] = NAN; break;                                            // all NaN
      case 7: v[i] = 0.f; break;                                            // flat: the argmax is index 0, every token a candidate
      case 8: v[i] = i == 0 ? NAN : -INFINITY; break;                       // a NaN first, then only -inf: the CPU's argmax stays at 0
      case 9: v[i] = i % 3 == 0 ? NAN : -INFINITY; break;                   // NaN and -inf only
      default: v[i] = normal(); break;
    }
  }
  return v;
}

// ------------------------------------------------------------------ 1. greedy
static void test_greedy() {
  const int ns[] = {1, 2, 31, 32, 33, 1023, 1024, 1025, 2047, 4097, 129279, 129280};
  for (int n : ns) {
    for (int kind = 0; kind <= 9; kind++) {
      const int rows = n >= 100000 ? 4 : 8, ld = n + 3;
      std::vector<float> buf((size_t)rows * ld, 7777.f);
      std::vector<std::vector<float>> rv(rows);
      for (int r = 0; r < rows; r++) {
        rv[r] = make_row(n, kind);
        if (kind == 1) {  // the maximum tied across the slice and warp boundaries and at both ends
          const int pos[] = {0, 31, 32, 1023, 1024, 1025, n - 1, n / 2};
          for (int p : pos)
            if (p < n) rv[r][p] = 2.5f;
        }
        if (kind == 4 && n > 5) rv[r][n / 2] = 100.f;  // NaN neighbours must not hide the maximum
        if (kind == 5 && n > 5) rv[r][n - 1] = 50.f;   // the maximum in the last slice
        if (r == 1 && n > 8 && kind == 0) { rv[r][n - 2] = INFINITY; rv[r][3] = INFINITY; }  // +inf twice: the first one
        std::copy(rv[r].begin(), rv[r].end(), buf.begin() + (size_t)r * ld);
      }
      std::vector<unsigned> out(rows * 2, 0xdeadbeef);
      launch(buf.data(), n, ld, nullptr, out.data(), rows);
      for (int r = 0; r < rows; r++) {
        CHECK(out[2 * r] == ref_argmax(rv[r].data(), n), "greedy n %d kind %d row %d: got %u want %u", n, kind, r, out[2 * r], ref_argmax(rv[r].data(), n));
        CHECK((int)out[2 * r + 1] == ref_bad(rv[r].data(), n), "greedy flag n %d kind %d row %d: got %u want %d", n, kind, r, out[2 * r + 1], ref_bad(rv[r].data(), n));
      }
    }
  }
  std::printf("greedy: done (%d checks so far)\n", g_checks);
}

// ------------------------------------------------------------------ 2. sampled
static SampleDraw draw(float T, double u) { return SampleDraw{T, 1, u}; }

static void test_sampled() {
  // random rows, temperatures and uniforms: the CPU model's token or a neighbour across a boundary; never under the cutoff
  int exact = 0, total = 0;
  for (int cfg = 0; cfg < 6; cfg++) {
    const int n = cfg < 3 ? 5000 : 129280, rows = cfg < 3 ? 16 : 6, ld = n + 1;
    const float Ts[] = {0.05f, 0.3f, 0.7f, 1.0f, 1.0f, 2.5f};
    const float T = Ts[cfg];
    std::vector<float> buf((size_t)rows * ld);
    std::vector<std::vector<float>> rv(rows);
    std::vector<SampleDraw> dr(rows);
    std::vector<double> us(rows);
    for (int r = 0; r < rows; r++) {
      rv[r] = make_row(n, r % 3 == 0 ? 0 : (r % 3 == 1 ? 5 : 4));
      std::copy(rv[r].begin(), rv[r].end(), buf.begin() + (size_t)r * ld);
      us[r] = (r == 0) ? 0.0 : unif();
      dr[r] = draw(T, us[r]);
    }
    std::vector<unsigned> out(rows * 2);
    launch(buf.data(), n, ld, dr.data(), out.data(), rows);
    for (int r = 0; r < rows; r++) {
      Cdf c = ref_cdf(rv[r].data(), n, T);
      const unsigned want = ref_pick(c, rv[r].data(), n, us[r]), got = out[2 * r];
      total++;
      exact += got == want;
      CHECK(got < (unsigned)n && !std::isnan(rv[r][got]) && rv[r][got] >= c.th, "sampled n %d T %g row %d: token %u is not a candidate (th %g)", n, T, r, got, c.th);
      CHECK(got == want || near_pick(c, got, us[r], 5e-5L), "sampled n %d T %g row %d u %.17g: got %u want %u", n, T, r, us[r], got, want);
    }
  }
  CHECK(exact * 100 >= total * 98, "sampled: only %d of %d draws equal the CPU model's token", exact, total);
  std::printf("sampled: %d of %d draws equal the f64 CPU model's token exactly\n", exact, total);

  // a stratified sweep over u on one row: monotone tokens, per-token counts = exact probabilities (within a draw and a half)
  for (int cfg = 0; cfg < 2; cfg++) {
    const int n = cfg ? 3000 : 129280, N = 1024, rows = 32;
    const float T = cfg ? 0.8f : 1.0f;
    std::vector<float> row = make_row(n, cfg ? 5 : 0);
    for (int i = 0; i < 20; i++) row[(size_t)i * (n / 20) + 3] += 6.f;  // a few heavy tokens spread over all slices
    std::vector<float> buf((size_t)rows * n);
    for (int r = 0; r < rows; r++) std::copy(row.begin(), row.end(), buf.begin() + (size_t)r * n);
    Cdf c = ref_cdf(row.data(), n, T);
    std::vector<unsigned> toks;
    for (int base = 0; base < N; base += rows) {
      std::vector<SampleDraw> dr(rows);
      for (int r = 0; r < rows; r++) dr[r] = draw(T, (base + r + 0.5) / N);
      std::vector<unsigned> out(rows * 2);
      launch(buf.data(), n, n, dr.data(), out.data(), rows);
      for (int r = 0; r < rows; r++) toks.push_back(out[2 * r]);
    }
    bool mono = true;
    for (int k = 1; k < N; k++) mono &= toks[k] >= toks[k - 1];
    CHECK(mono, "sweep n %d: tokens are not monotone in u", n);
    const long double tot = c.cum.back();
    for (size_t j = 0; j < c.idx.size(); j++) {
      const long double p = (c.cum[j] - (j ? c.cum[j - 1] : 0)) / tot;
      if (p < 0.5L / N) continue;
      const int cnt = (int)std::count(toks.begin(), toks.end(), (unsigned)c.idx[j]);
      CHECK(std::fabs((double)(cnt - p * N)) <= 1.5, "sweep n %d: token %d has %d of %d draws, exact %.3Lf", n, c.idx[j], cnt, N, p * N);
    }
  }

  // the ends of the range: u = 0 is the first candidate, u >= 1 (outside the contract; the rounding fallback) the last
  {
    const int n = 2500;
    std::vector<float> row = make_row(n, 0);
    row[1500] = 40.f;
    row[2400] = 20.f;
    for (float T : {1.0f, 0.5f}) {
      Cdf c = ref_cdf(row.data(), n, T);
      SampleDraw d3[3] = {draw(T, 0.0), draw(T, 1.0), draw(T, 2.0)};
      std::vector<float> b3;
      for (int i = 0; i < 3; i++) b3.insert(b3.end(), row.begin(), row.end());
      unsigned out[6];
      launch(b3.data(), n, n, d3, out, 3);
      CHECK(out[0] == (unsigned)c.idx.front(), "u = 0: got %u, the first candidate is %d", out[0], c.idx.front());
      CHECK(out[2] == (unsigned)c.idx.back(), "u = 1: got %u, the last candidate is %d", out[2], c.idx.back());
      CHECK(out[4] == (unsigned)c.idx.back(), "u = 2: got %u, the last candidate is %d", out[4], c.idx.back());
    }
  }

  // the cutoff exactly: A at the maximum, B at max - 30 T (weight e^-30 ~ 9e-14), B reachable only for u within 1e-13 of 1
  {
    const int n = 2048;
    const float T = 1.0f, mx = 10.f;
    const double u = 1.0 - 1.1102230246251565e-16;  // the largest u below 1
    for (int variant = 0; variant < 2; variant++) {
      std::vector<float> row(n, -1000.f);
      row[100] = mx;
      const int bpos = 1800;
      row[bpos] = variant == 0 ? mx - 30.f * T : mx - 25.f * T;  // 0: exactly at the cutoff (a candidate), 1: inside it (weight 1.4e-11)
      Cdf c = ref_cdf(row.data(), n, T);
      CHECK(c.idx.size() == 2, "cutoff variant %d: the model has %zu candidates", variant, c.idx.size());
      std::vector<float> b2(row);
      b2.insert(b2.end(), row.begin(), row.end());
      SampleDraw d2[2] = {draw(T, u), draw(T, 0.5)};
      unsigned out[4];
      launch(b2.data(), n, n, d2, out, 2);
      CHECK(out[0] == ref_pick(c, row.data(), n, u), "cutoff variant %d: u = 1 - 2^-53 gave %u, the model %u", variant, out[0], ref_pick(c, row.data(), n, u));
      CHECK(out[2] == 100u, "cutoff variant %d: u = 0.5 gave %u", variant, out[2]);
      // a token just under the cutoff is never drawn, even for u near 1
      row[bpos] = mx - 30.f * T - 0.01f;
      SampleDraw d1 = draw(T, u);
      unsigned o1[2];
      launch(row.data(), n, n, &d1, o1, 1);
      CHECK(o1[0] == 100u, "under the cutoff: got %u, not the maximum", o1[0]);
    }
    // a cutoff of 20 T instead of 30 T would drop B = max - 25: u = 1 - 5e-12 reaches it only with the right cutoff
    std::vector<float> row(n, -1000.f);
    row[100] = 10.f;
    row[1800] = -15.f;
    Cdf c = ref_cdf(row.data(), n, 1.0f);
    const double u2 = 1.0 - 5e-12;
    SampleDraw d = draw(1.0f, u2);
    unsigned o[2];
    launch(row.data(), n, n, &d, o, 1);
    CHECK(o[0] == ref_pick(c, row.data(), n, u2) && o[0] == 1800u, "cutoff 30: u = 1 - 5e-12 gave %u, want 1800", o[0]);
  }
  std::printf("sampled: done (%d checks so far)\n", g_checks);
}

// ------------------------------------------------------------------ 3. degenerate draws, 4. mixed rows
static void test_degenerate() {
  const int n = 4096;
  struct Case { float T; int active; const char *what; };
  const Case cases[] = {{0.f, 1, "T = 0"}, {-1.f, 1, "T < 0"}, {NAN, 1, "T = NaN"}, {INFINITY, 1, "T = inf"}, {1e-39f, 1, "T = 1e-39 (1 / T overflows)"}, {1.f, 0, "inactive"}};
  for (const Case &cs : cases) {
    for (int kind : {0, 1, 4}) {
      std::vector<float> row = make_row(n, kind);
      SampleDraw d{cs.T, cs.active, 0.7};
      unsigned out[2];
      launch(row.data(), n, n, &d, out, 1);
      CHECK(out[0] == ref_argmax(row.data(), n), "%s kind %d: got %u want the argmax %u", cs.what, kind, out[0], ref_argmax(row.data(), n));
    }
  }
  // all -inf and all NaN with an active draw: token 0, the flag set
  for (int kind : {3, 6}) {
    std::vector<float> row = make_row(n, kind);
    SampleDraw d{1.f, 1, 0.3};
    unsigned out[2];
    launch(row.data(), n, n, &d, out, 1);
    CHECK(out[0] == 0u && out[1] == 1u, "kind %d active: got token %u flag %u", kind, out[0], out[1]);
  }
  {  // a +inf maximum is no distribution: the argmax (the first +inf) and the flag
    std::vector<float> row = make_row(n, 0);
    row[900] = INFINITY;
    row[2000] = INFINITY;
    SampleDraw d{1.f, 1, 0.3};
    unsigned out[2];
    launch(row.data(), n, n, &d, out, 1);
    CHECK(out[0] == 900u && out[1] == 1u, "+inf maximum: got token %u flag %u, want 900 / 1", out[0], out[1]);
  }
  {  // NaN among the candidates: never drawn, the flag set
    std::vector<float> row = make_row(n, 0);
    for (int i = 0; i < n; i += 3) row[i] = NAN;
    Cdf c = ref_cdf(row.data(), n, 1.f);
    SampleDraw d{1.f, 1, 0.42};
    unsigned out[2];
    launch(row.data(), n, n, &d, out, 1);
    CHECK(out[1] == 1u && !std::isnan(row[out[0]]) && near_pick(c, out[0], 0.42, 5e-5L), "NaN neighbours: token %u flag %u", out[0], out[1]);
  }
  {  // mixed rows in one launch: greedy (inactive draw), sampled at different temperatures
    const int rows = 8, ld = n + 1;
    std::vector<float> buf((size_t)rows * ld);
    std::vector<std::vector<float>> rv(rows);
    std::vector<SampleDraw> dr(rows);
    for (int r = 0; r < rows; r++) {
      rv[r] = make_row(n, r % 2 ? 0 : 5);
      std::copy(rv[r].begin(), rv[r].end(), buf.begin() + (size_t)r * ld);
      dr[r] = (r % 3 == 0) ? SampleDraw{0.f, 0, 0.9} : draw(0.4f + 0.2f * r, unif());
    }
    std::vector<unsigned> out(rows * 2);
    launch(buf.data(), n, ld, dr.data(), out.data(), rows);
    for (int r = 0; r < rows; r++) {
      if (!dr[r].active) {
        CHECK(out[2 * r] == ref_argmax(rv[r].data(), n), "mixed row %d (greedy): got %u want %u", r, out[2 * r], ref_argmax(rv[r].data(), n));
      } else {
        Cdf c = ref_cdf(rv[r].data(), n, dr[r].temperature);
        CHECK(near_pick(c, out[2 * r], dr[r].uniform, 5e-5L), "mixed row %d (T %g): got %u want %u", r, dr[r].temperature, out[2 * r], ref_pick(c, rv[r].data(), n, dr[r].uniform));
      }
    }
  }
  std::printf("degenerate + mixed: done (%d checks so far)\n", g_checks);
}

int main() {
  test_greedy();
  test_sampled();
  test_degenerate();
  std::printf("%d checks, %d failed\n", g_checks, g_fail);
  return g_fail ? 1 : 0;
}
