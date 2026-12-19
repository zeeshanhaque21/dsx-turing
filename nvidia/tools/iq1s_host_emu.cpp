// iq1s_host_emu.cpp: runs the real IQ1_S decode path of expert_fast.cuh on the host.
//
// iq1s_host_emu.sh extracts, unchanged, from the working tree: tile_iq1s + iq1s_fill (the text between `iq1s:begin` / `iq1s:end`), the helpers it
// calls (XQ, comp4, Lane, load_x, mma32t, ks_sum), the IQ1_S grid tables and iq1s_value (iq2grid.cuh) and repack_expert; and from git BASE the previous
// tile_iq1s. This file is only the CUDA shim around them: every CUDA thread of a block is a host thread, __syncthreads and the warp-wide imma8816
// (mma.sync m8n8k16 s8: A row-major thread T = row T / 4, k 4 (T % 4) ..; B col-major thread T = column T / 4, same k; D thread T = row T / 4, columns
// 2 (T % 4), +1) are barrier based, so the bit unpacking, the shared-table fill, the lookups, the scale / delta terms and the k split run as written.
// Not emulated: timing, bank conflicts, register allocation (use nvcc -Xptxas=-v and cuobjdump for those).
//
// Checks: (1) repack_expert's IQ1_S output against the layout written out independently (bodies, then d); (2) the nibble table iq1s_grid4 against the
// byte table iq1s_grid, and iq1s_value against an independent decoder; (3) per shape, token count and row tile: the repacked matrix through the new tile
// against a double-precision model of the GGUF blocks and the quantized activations (only float summation order may differ), and bit for bit against
// the previous tile, and a second tile run after the first in the same block with fill = false (the table reuse of ROWT > 1 and of the
// 32-token kernels' later groups) against the standalone runs. Matrices: every grid index (2048), every scale 0..7 x delta sign at every position, negative / zero / extreme / subnormal d,
// activations with outliers, all-zero and +-127 tokens, and shapes with a partial last row tile.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
using std::vector;

// ------------------------------------------------------------------ CUDA shim
#define __global__
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __launch_bounds__(...)
#define __restrict__ __restrict
#define __align__(n) __attribute__((aligned(n)))
#define __shared__ static  // one block runs at a time
#define DSX_TURING 1       // the sm_75 path of mma32t: four imma8816
#define ABL 0
#define KS 2
#define ROWT 1

struct int4 { int x, y, z, w; };
struct uint4 { uint32_t x, y, z, w; };
static inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return {x, y, z, w}; }
struct __half { uint16_t bits; };
static inline float __half2float(__half h) { _Float16 v; std::memcpy(&v, &h.bits, 2); return (float)v; }
template <class T> static inline T __ldg(const T *p) { return *p; }
static inline unsigned __funnelshift_l(unsigned lo, unsigned hi, unsigned s) { s &= 31; return s ? (hi << s) | (lo >> (32 - s)) : hi; }

struct Dim { unsigned x, y, z; };
static thread_local Dim threadIdx, blockIdx;
static Dim blockDim = {256, 1, 1};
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
static Bar *g_wbar[KS];
static unsigned g_a[KS][32], g_b[KS][32];
static inline void __syncthreads() { g_bar->wait(); }

static inline int8_t sbyte(unsigned w, int i) { return (int8_t)(w >> (8 * i)); }
// mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32: c0, c1 += D[g][2q], D[g][2q + 1]
static inline void imma8816(int &c0, int &c1, unsigned a, unsigned b) {
  g_a[t_warp][t_lane] = a;
  g_b[t_warp][t_lane] = b;
  g_wbar[t_warp]->wait();
  const int g = t_lane >> 2, q = t_lane & 3;
  int d0 = 0, d1 = 0;
  for (int kk = 0; kk < 16; kk++) {
    const int av = sbyte(g_a[t_warp][g * 4 + kk / 4], kk % 4);
    d0 += av * sbyte(g_b[t_warp][(2 * q) * 4 + kk / 4], kk % 4);
    d1 += av * sbyte(g_b[t_warp][(2 * q + 1) * 4 + kk / 4], kk % 4);
  }
  g_wbar[t_warp]->wait();
  c0 += d0;
  c1 += d1;
}
static void mma32(int (&)[4], unsigned, unsigned, unsigned, unsigned, int, int) { std::abort(); }  // sm_80+ only, never instantiated here

static unsigned iq_tab_mem[2048 + 64];  // the block's dynamic shared memory (8 KB used)
#define iq_tab iq_tab_mem

// ------------------------------------------------------------------ the kernel source
#include "grid.inc"
#include "helpers.inc"
#include "tile_new.inc"
namespace old_impl {
#include "tile_old.inc"
}
#include "repack.inc"

// ------------------------------------------------------------------ independent model
struct Rng {
  uint64_t s;
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
};
static uint16_t f16_bits(float f) { _Float16 h = (_Float16)f; uint16_t b; std::memcpy(&b, &h, 2); return b; }
static double f16_val(uint16_t b) { _Float16 h; std::memcpy(&h, &b, 2); return (double)(float)h; }

// rows x (k / 256) GGUF IQ1_S blocks: d f16, qs[32], qh u16[8]
static vector<uint8_t> make_matrix(int rows, int k, Rng &rg) {
  static const uint16_t special_d[] = {0x7bff, 0x0400, 0x0001, 0x0000, 0x8000, 0xfbff, 0x3c00, 0xbc00, 0x2e66};
  const size_t nbk = (size_t)rows * (k / 256);
  vector<uint8_t> v(nbk * 50);
  for (size_t b = 0; b < nbk; b++) {
    uint8_t *p = &v[b * 50];
    const uint64_t r = rg.next();
    uint16_t d;
    if (r % 11 == 0) d = special_d[(r >> 8) % 9];
    else d = f16_bits(std::ldexp(1.0f + (float)((r >> 16) & 1023) / 1024.0f, (int)((r >> 32) % 13) - 8) * (((r >> 50) & 1) ? -1.f : 1.f));
    p[0] = d & 255;
    p[1] = d >> 8;
    for (int i = 0; i < 32; i++) p[2 + i] = (uint8_t)rg.next();
    for (int ib = 0; ib < 8; ib++) {
      unsigned qh = (unsigned)rg.next() & 0xffff;
      for (int l = 0; l < 4; l++) {  // a sweep: every grid index appears, in every position
        const unsigned idx = (unsigned)((b * 32 + ib * 4 + l) % 2048);
        p[2 + 4 * ib + l] = idx & 255;
        qh = (qh & ~(7u << (3 * l))) | (idx >> 8) << (3 * l);
      }
      const unsigned ls = (unsigned)((b + ib) & 7), sg = (unsigned)(((b + ib) >> 3) & 1);  // every scale x delta sign at every ib
      qh = (qh & 0x0fff) | ls << 12 | sg << 15;
      p[34 + 2 * ib] = qh & 255;
      p[35 + 2 * ib] = qh >> 8;
    }
  }
  return v;
}

// weight e (0..255) of a GGUF block, from the format alone: d (2 s + 1) (g + delta)
static double ref_weight(const uint8_t *p, int e) {
  const int ib = e >> 5, l = (e >> 3) & 3, j = e & 7;
  const unsigned qh = p[34 + 2 * ib] | p[35 + 2 * ib] << 8;
  const unsigned idx = p[2 + 4 * ib + l] | ((qh >> (3 * l)) & 7) << 8;
  const int g = (int8_t)((iq1s_grid[idx] >> (8 * j)) & 255);
  return f16_val(p[0] | p[1] << 8) * (2 * ((qh >> 12) & 7) + 1) * (g + ((qh & 0x8000) ? -0.125 : 0.125));
}

struct Act {
  int T, k;
  vector<int8_t> q;  // [T][k] permuted (expert_fast.cuh header)
  vector<float> d;   // [T][k / 256]
  vector<short> s;   // [T][k / 64]
  vector<double> v;  // [T][k] dequantized, natural order
};
static Act make_act(int T, int k, Rng &rg) {
  Act a{T, k, vector<int8_t>((size_t)T * k), vector<float>((size_t)T * k / 256), vector<short>((size_t)T * k / 64), vector<double>((size_t)T * k)};
  for (int t = 0; t < T; t++)
    for (int xb = 0; xb < k / 256; xb++) {
      float x[256];
      for (int i = 0; i < 256; i++) {
        x[i] = ((float)(rg.next() % 2001) / 1000.f - 1.f) * (((xb * 256 + i) % 97 == 0) ? 3.f : 1.f);
        if (t % 4 == 2) x[i] = 0.f;                       // all-zero token
        if (t % 4 == 3) x[i] = (i & 1) ? -1.f : 1.f;       // +-127 everywhere
        if (t == 5 && i == 17) x[i] = 1000.f;              // outlier: the other values quantize to 0 / +-1
      }
      float amax = 0.f;
      for (int i = 0; i < 256; i++) amax = std::max(amax, std::fabs(x[i]));
      const float d = amax / 127.f, id = d > 0.f ? 1.f / d : 0.f;
      a.d[(size_t)t * (k / 256) + xb] = d;
      for (int h = 0; h < 4; h++) {
        int sum = 0;
        for (int w = 0; w < 64; w++) {
          const int qv = std::max(-127, std::min(127, (int)std::nearbyintf(x[h * 64 + w] * id)));
          const int sg = w / 16, qq = (w % 16) / 4, i = w % 4;  // weight 16 s + 4 q + i sits at byte 16 q + 4 s + i of its chunk
          a.q[(size_t)t * k + xb * 256 + h * 64 + 16 * qq + 4 * sg + i] = (int8_t)qv;
          a.v[(size_t)t * k + xb * 256 + h * 64 + w] = (double)d * qv;
          sum += qv;
        }
        a.s[(size_t)t * (k / 64) + xb * 4 + h] = (short)sum;
      }
    }
  return a;
}

// ------------------------------------------------------------------ one block, one tile
template <int NM, class Fn>
static void run_block(Fn tile, const uint8_t *const (&m)[NM], int rows, int k, int T, const XQ &x, int tile_idx, vector<float> &out, int tile2 = -1) {
  const int NT = 32 * KS;
  Bar blk(NT), w0(32), w1(32);
  g_bar = &blk;
  g_wbar[0] = &w0;
  g_wbar[1] = &w1;
  std::memset(iq_tab_mem, 0xAA, sizeof(iq_tab_mem));  // poison: a missing fill or barrier shows
  vector<std::thread> th;
  for (int id = 0; id < NT; id++)
    th.emplace_back([&, id] {
      threadIdx = {(unsigned)id, 0, 0};
      blockIdx = {(unsigned)tile_idx, 0, 0};
      t_lane = id & 31;
      t_warp = id >> 5;
      const int lane = id & 31, g = lane >> 2, q = lane & 3;
      Lane L{q, g < T ? g : -1, 2 * q < T ? 2 * q : -1, 2 * q + 1 < T ? 2 * q + 1 : -1, id >> 5};
      for (int pass = 0; pass < (tile2 >= 0 ? 2 : 1); pass++) {
        const int r0 = (pass ? tile2 : tile_idx) * 16;
        const int ra = std::min(r0 + g, rows - 1), rb = std::min(r0 + g + 8, rows - 1);
        float acc[NM][4];
        for (int j = 0; j < NM; j++)
          for (int i = 0; i < 4; i++) acc[j][i] = 0.f;
        tile(m, rows, k, ra, rb, x, L, acc, pass == 0);  // the second tile of a block finds the table filled by the first
        if (ks_sum<NM>(acc))
          for (int j = 0; j < NM; j++)
            for (int i = 0; i < 4; i++) {
              const int r = r0 + g + (i >> 1) * 8, t = (i & 1) ? L.c1 : L.c0;
              if (t >= 0 && r < rows) out[((size_t)j * T + t) * rows + r] = acc[j][i];
            }
        if (tile2 >= 0) __syncthreads();  // ks_sum's shared sums are rewritten by the next tile
      }
    });
  for (auto &t : th) t.join();
}

static long g_checked = 0, g_bits_equal = 0, g_fail = 0, g_reuse = 0;
static double g_max_rel_new = 0, g_max_rel_old = 0;

static bool bits_eq(float a, float b) { uint32_t x, y; std::memcpy(&x, &a, 4); std::memcpy(&y, &b, 4); return x == y; }

template <int NM>
static void new_tile(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x, const Lane &L, float (&acc)[NM][4], bool fill) {
  tile_iq1s<NM, true>(m, rows, k, ra, rb, x, L, acc, fill);
}
template <int NM>
static void old_tile(const uint8_t *const (&m)[NM], int rows, int k, int ra, int rb, const XQ &x, const Lane &L, float (&acc)[NM][4], bool) {
  old_impl::tile_iq1s<NM, true>(m, rows, k, ra, rb, x, L, acc);
}
template <int NM>
static void run_shape(const char *name, int rows, int k, const vector<int> &Ts, bool full, Rng &rg) {
  const int ntiles = (rows + 15) / 16, nb = k / 256;
  vector<vector<uint8_t>> gguf(NM), rp(NM);
  const uint8_t *m[NM];
  for (int j = 0; j < NM; j++) {
    gguf[j] = make_matrix(rows, k, rg);
    rp[j].assign(gguf[j].size(), 0xEE);
    const size_t blocks = (size_t)rows * nb;
    for (size_t bx = 0; bx < (blocks + 255) / 256; bx++)
      for (unsigned tx = 0; tx < 256; tx++) {
        blockIdx = {(unsigned)bx, 0, 0};
        threadIdx = {tx, 0, 0};
        repack_expert(19, gguf[j].data(), rp[j].data(), rows, k);
      }
    // (1) the layout, written out independently: bodies [rows][nb][48], then d f16 [rows][nb]
    for (size_t b = 0; b < blocks; b++) {
      for (int i = 0; i < 48; i++)
        if (rp[j][b * 48 + i] != gguf[j][b * 50 + 2 + i]) { g_fail++; std::printf("FAIL repack body %s block %zu byte %d\n", name, b, i); b = blocks; break; }
    }
    for (size_t b = 0; b < blocks; b++)
      if (rp[j][blocks * 48 + b * 2] != gguf[j][b * 50] || rp[j][blocks * 48 + b * 2 + 1] != gguf[j][b * 50 + 1]) { g_fail++; std::printf("FAIL repack d %s block %zu\n", name, b); break; }
    m[j] = rp[j].data();
  }
  vector<int> tiles;
  if (full || ntiles <= 8) for (int t = 0; t < ntiles; t++) tiles.push_back(t);
  else for (int t : {0, 1, ntiles / 2, ntiles - 2, ntiles - 1}) tiles.push_back(t);
  const uint8_t *const (&mm)[NM] = m;
  for (int T : Ts) {
    Act a = make_act(T, k, rg);
    XQ x{a.q.data(), a.d.data(), a.s.data()};
    for (int ti : tiles) {
      vector<float> o_new((size_t)NM * T * rows, std::nanf("")), o_old = o_new;
      run_block<NM>(new_tile<NM>, mm, rows, k, T, x, ti, o_new);
      run_block<NM>(old_tile<NM>, mm, rows, k, T, x, ti, o_old);
      // a block that runs this tile and then another one with fill = false (ROWT > 1; the 32-token kernels' later groups) must give the same bits
      if (tiles.size() > 1) {
        const int tj = tiles[(&ti - &tiles[0] + 1) % tiles.size()];
        vector<float> o_re((size_t)NM * T * rows, std::nanf("")), o_tj = o_re;
        run_block<NM>(new_tile<NM>, mm, rows, k, T, x, ti, o_re, tj);
        run_block<NM>(new_tile<NM>, mm, rows, k, T, x, tj, o_tj);
        for (int j = 0; j < NM; j++)
          for (int t = 0; t < T; t++)
            for (int tl : {ti, tj})
              for (int r = tl * 16; r < std::min(rows, tl * 16 + 16); r++) {
                const size_t at = ((size_t)j * T + t) * rows + r;
                const float want = tl == ti ? o_new[at] : o_tj[at];
                g_reuse++;
                if (bits_eq(o_re[at], want)) {}
                else { if (g_fail < 12) std::printf("FAIL reuse %s T=%d tiles %d,%d m%d t%d r%d: %.9g vs %.9g\n", name, T, ti, tj, j, t, r, o_re[at], want); g_fail++; }
              }
      }
      for (int j = 0; j < NM; j++)
        for (int t = 0; t < T; t++)
          for (int r = ti * 16; r < std::min(rows, ti * 16 + 16); r++) {
            double ref = 0, mag = 0;
            for (int b = 0; b < nb; b++) {
              double s = 0;
              for (int e = 0; e < 256; e++) s += ref_weight(&gguf[j][((size_t)r * nb + b) * 50], e) * a.v[(size_t)t * k + b * 256 + e];
              ref += s;
              mag += std::fabs(s);
            }
            const size_t at = ((size_t)j * T + t) * rows + r;
            const double tol = 1e-5 * mag;
            const double en = std::fabs((double)o_new[at] - ref), eo = std::fabs((double)o_old[at] - ref);
            g_checked++;
            if (bits_eq(o_new[at], o_old[at])) g_bits_equal++;
            else if (g_fail < 12) std::printf("FAIL %s T=%d tile %d m%d t%d r%d: new %.9g old %.9g ref %.9g\n", name, T, ti, j, t, r, o_new[at], o_old[at], ref);
            if (mag > 0) { g_max_rel_new = std::max(g_max_rel_new, en / mag); g_max_rel_old = std::max(g_max_rel_old, eo / mag); }
            if (!(en <= tol) || !(eo <= tol) || !bits_eq(o_new[at], o_old[at])) {
              if (g_fail < 12 && (en > tol || eo > tol)) std::printf("FAIL %s T=%d tile %d m%d t%d r%d: new err %.3g old err %.3g tol %.3g\n", name, T, ti, j, t, r, en, eo, tol);
              g_fail++;
            }
          }
    }
  }
  std::printf("%-22s NM=%d rows %d k %d: tiles %zu of %d, T in", name, NM, rows, k, tiles.size(), ntiles);
  for (int T : Ts) std::printf(" %d", T);
  std::printf("  (running: %ld outputs, %ld bit-identical to the previous tile, %ld failures)\n", g_checked, g_bits_equal, g_fail);
}

int main() {
  const bool full = std::getenv("FULL") != nullptr;
  Rng rg{0x1b5e7a11c0def00dull};
  // (2) the tables and the device decoder
  long bad = 0;
  for (int i = 0; i < 2048; i++)
    for (int j = 0; j < 8; j++) {
      const int g = (int8_t)((iq1s_grid[i] >> (8 * j)) & 255), nib = (iq1s_grid4[i] >> (8 * (j & 3) + 4 * (j >> 2))) & 15;
      if (nib != g + 1) bad++;
    }
  std::printf("iq1s_grid4 vs iq1s_grid: %ld mismatching nibbles of 16384\n", bad);
  g_fail += bad;
  {
    vector<uint8_t> v = make_matrix(8, 2048, rg);
    long dbad = 0;
    for (size_t b = 0; b < v.size() / 50; b++)
      for (int e = 0; e < 256; e++)
        if ((double)iq1s_value(&v[b * 50], e) != ref_weight(&v[b * 50], e)) dbad++;
    std::printf("iq1s_value vs the independent decoder: %ld mismatching weights of %zu\n", dbad, v.size() / 50 * 256);
    g_fail += dbad;
  }
  // (1) + (3): small shapes with a partial last tile and odd x-block counts (all tiles), then the Maya shapes
  run_shape<2>("small gate/up", 40, 768, {1, 2, 3, 4, 5, 8}, true, rg);
  run_shape<1>("small down", 37, 512, {1, 4, 7, 8}, true, rg);
  run_shape<2>("gate/up 2304x5120", 2304, 5120, {1, 4, 8}, full, rg);
  run_shape<1>("down 5120x2304", 5120, 2304, {1, 4, 8}, full, rg);
  std::printf("max |err| / sum |block terms|: new tile %.2e, previous tile %.2e (bound 1e-5)\n", g_max_rel_new, g_max_rel_old);
  std::printf("%s: %ld outputs checked against the model and bit for bit against the previous tile (%ld identical), %ld more from blocks that reuse the table with fill = false, %ld failures\n", g_fail ? "FAIL" : "PASS", g_checked, g_bits_equal, g_reuse, g_fail);
  return g_fail ? 1 : 0;
}
