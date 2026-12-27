// FITQ 2.0.1 sm_75 kernels: all 15 fq codes (fq0p5..fq6).
// CODE indices are ladder order: 0 fq0p5, 1 fq0p75, 2 fq1, 3 fq1p25,
// 4 fq1p5, 5 fq1p75, 6 fq2, 7 fq2p5, 8 fq3, 9 fq3p5, 10 fq4, 11 fq4p5,
// 12 fq5, 13 fq5p5, 14 fq6. f_bits > 0 iff CODE >= 8; the tile is
// [Wc coarse words][Wf planar fine words]. q > 127 (fq5/fq5p5/fq6)
// decodes through the signed-s8 xor lowering (decode_quad) with
// centre - 128 in the factored epilogue.
// Ported from the winning Phase-4 reference kernels (fitq_gpu_opt_v4.cu):
//   * decode_quad: single-quad decode (one quad per lane per step)
//   * fitq2_m8_xnv_kernel<CODE, WARPS, 4>: M=8, 4 row-tiles per warp, no __shfl,
//     mma.sync m8n8k16; M=4 batches pad to M=8 by the caller (batch 4 tokens
//     into 8 with a zero token -- see fitq2.rs / fitq2_gpu.rs).
//   * fitq2_m1_x2_kernel<CODE, WARPS>: M=1, 2 row-tiles per warp, __dp4a.
//   * fitq2_m4_kernel<CODE, WARPS>: M=4 __dp4a (decode reused across 4 tokens).
//   * quantize_kernel: block-128 A8 activations + optional packed-B (bp).
//   * decode_kernel: tile decode check (qout[tile*256 + linear position]).
// Standalone translation unit: compiled into a separate fatbin by build.rs
// (FITQ2 archs, default sm_75 only) and loaded through the same driver-API
// path as dsx.cu. No symbol is shared with the IQ1_S kernels in dsx.cu.
// Include order: this file is a self-contained .cu (not a .cuh include).
#include <cstdint>
#include <cstring>

template <int CODE>
__device__ __forceinline__ void step_params(int t, int& idx, int& nxt, int& off,
                                            uint32_t& K0v, uint32_t& K1v) {
  constexpr int kS = (CODE == 0) ? 8 : (CODE == 1) ? 12 : (CODE == 2) ? 8 : (CODE == 3) ? 10
                   : (CODE == 4) ? 12 : (CODE == 5) ? 7 : (CODE == 6) ? 8 : (CODE == 7) ? 10
                   : (CODE == 8) ? 8 : (CODE == 9) ? 6 : (CODE == 10) ? 8 : (CODE == 11) ? 10
                   : (CODE == 12) ? 8 : (CODE == 13) ? 6 : 8;
  // Coarse words Wc (256-value ring). Window indices wrap over Wc, not
  // the total W: fine words follow the coarse ring in the tile.
  constexpr int W  = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 10
                   : (CODE == 4) ? 12 : (CODE == 5) ? 14 : (CODE == 6) ? 16 : (CODE == 7) ? 20
                   : (CODE == 8) ? 16 : (CODE == 9) ? 12 : (CODE == 10) ? 16 : (CODE == 11) ? 20
                   : (CODE == 12) ? 16 : (CODE == 13) ? 12 : 16;
  static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  static const uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
  constexpr int L = (CODE == 9 || CODE == 13) ? 24 : 32;
  int e = kS * (t + 1);
  off = e & 31;
  idx = ((e >> 5) + W - 1) % W;
  nxt = (idx + 1) % W;
  K0v = K0[t & 3];
  K1v = K1[t & 3];
}

template <int CODE>
__device__ __forceinline__ void decode_step_words(uint32_t w_idx, uint32_t w_nxt, int off,
                                                  uint32_t K0v, uint32_t K1v, uint32_t cw[4]) {
  uint32_t st = (off == 0) ? w_idx
                           : __funnelshift_l(w_nxt, w_idx, (unsigned)off);
  if (CODE == 9 || CODE == 13) st &= 0x00FFFFFFu;  // L = 24
  // Coarse families (FORMAT.md §2.1), dispatched on the ladder mode:
  // 19=V16_LIN, 17=V16_TERN, 16=U4_V8, 1=Q2, 2=Q3, 3=Q4. Fine words
  // are applied by the caller (decode_quad_fine); cw[] holds coarse
  // values only. V=16 codes have 4 quads, V=8 have 2, V=4 have 1.
  if (CODE == 0) {  // fq0p5 V16_LIN
    uint32_t A = st * K0v;
    cw[0] = (A >> 0) & 0x03030303u;
    cw[1] = (A >> 2) & 0x03030303u;
    cw[2] = (A >> 4) & 0x03030303u;
    cw[3] = (A >> 6) & 0x03030303u;
  } else if (CODE == 1) {  // fq0p75 V16_TERN
    uint32_t S = st * K0v;
    S = S - ((S >> 1) & 0x55555555u);
    cw[0] = (S >> 0) & 0x03030303u;
    cw[1] = (S >> 2) & 0x03030303u;
    cw[2] = (S >> 4) & 0x03030303u;
    cw[3] = (S >> 6) & 0x03030303u;
  } else if (CODE == 2) {  // fq1 U4_V8
    uint32_t A = st * K0v;
    cw[0] = A & 0x0F0F0F0Fu;
    cw[1] = (A >> 4) & 0x0F0F0F0Fu;
    cw[2] = cw[3] = 0;
  } else if (CODE == 3 || CODE == 4 || CODE == 5 || CODE == 8 || CODE == 9) {  // Q2
    uint32_t A = st * K0v, B = st * K1v;
    cw[0] = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    cw[1] = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
    cw[2] = cw[3] = 0;
  } else if (CODE == 6 || CODE == 7 || CODE == 10 || CODE == 11 || CODE == 12 || CODE == 13) {  // Q3
    uint32_t A = st * K0v, B = st * K1v;
    cw[0] = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    cw[1] = cw[2] = cw[3] = 0;
  } else {  // fq6 Q4
    uint32_t A = st * K0v, B = st * K1v;
    cw[0] = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
    cw[1] = cw[2] = cw[3] = 0;
  }
}

template <int CODE>
__device__ __forceinline__ void decode_step(const uint32_t* __restrict__ w,
                                            int idx, int nxt, int off,
                                            uint32_t K0v, uint32_t K1v, uint32_t cw[4]) {
  decode_step_words<CODE>(__ldg(w + idx), __ldg(w + nxt), off, K0v, K1v, cw);
}
template <int CODE>
__device__ __forceinline__ void decode_step4_words(uint32_t w_idx, uint32_t w_nxt, int off,
                                                   uint32_t K0v, uint32_t K1v, uint32_t cw[4]) {
  uint32_t st = (off == 0) ? w_idx
                           : __funnelshift_l(w_nxt, w_idx, (unsigned)off);
  uint32_t A = st * K0v;
  if (CODE == 1) A = A - ((A >> 1) & 0x55555555u);  // V16_TERN (CODE 0/1 only)
  #pragma unroll
  for (int qi = 0; qi < 4; qi++) cw[qi] = (A >> (2 * qi)) & 0x03030303u;
}
template <int CODE>
__device__ __forceinline__ void decode_step4(const uint32_t* __restrict__ w,
                                             int idx, int nxt, int off,
                                             uint32_t K0v, uint32_t K1v, uint32_t cw[4]) {
  decode_step4_words<CODE>(__ldg(w + idx), __ldg(w + nxt), off, K0v, K1v, cw);
}

// Phase 3 #1: decode the lo/hi step pair for warp lane `lane` (g = lane>>2,
// tid = lane&3) with shfl dedup. __shfl_sync's srcLane is a full warp lane,
// and the shuffled register must use a FIXED index (cw[tid] would shuffle
// the wrong slot).
//   V16: tid==0 (lane 4g) decodes lo, tid==1 (lane 4g+4) decodes hi;
//        each lane takes cw[tid] of its group's decoder.
//   V8:  tid 0,2 (lanes 4g, 4g+2) decode their own step; odd lanes take
//        cw[qi] from the even lane beside them.
//   V4:  every lane's steps are distinct -> direct decode (as Phase 2).
template <int CODE, int SHFL>
__device__ __forceinline__ void decode_pair(uint32_t w_idx1, uint32_t w_nxt1, int off1,
                                            uint32_t K0v1, uint32_t K1v1,
                                            uint32_t w_idx2, uint32_t w_nxt2, int off2,
                                            uint32_t K0v2, uint32_t K1v2,
                                            int lane, int qi_lo, int qi_hi,
                                            uint32_t& a_lo, uint32_t& a_hi) {
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3 || CODE == 4) ? 8 : 4;
  const int tid = lane & 3;
  if (SHFL && V == 16) {
    uint32_t cw[4] = {0u, 0u, 0u, 0u};
    if (tid == 0) decode_step_words<CODE>(w_idx1, w_nxt1, off1, K0v1, K1v1, cw);
    uint32_t b0 = __shfl_sync(0xffffffffu, cw[0], lane & ~3);
    uint32_t b1 = __shfl_sync(0xffffffffu, cw[1], lane & ~3);
    uint32_t b2 = __shfl_sync(0xffffffffu, cw[2], lane & ~3);
    uint32_t b3 = __shfl_sync(0xffffffffu, cw[3], lane & ~3);
    a_lo = (tid == 0) ? b0 : (tid == 1) ? b1 : (tid == 2) ? b2 : b3;
    if (tid == 1) decode_step_words<CODE>(w_idx2, w_nxt2, off2, K0v2, K1v2, cw);
    // hi decoder is tid==1 IN THE SAME 4-lane group: lane (lane & ~3) + 1.
    // (+4 would be the tid==0 lane of the NEXT token's group -- wrong step.)
    b0 = __shfl_sync(0xffffffffu, cw[0], (lane & ~3) + 1);
    b1 = __shfl_sync(0xffffffffu, cw[1], (lane & ~3) + 1);
    b2 = __shfl_sync(0xffffffffu, cw[2], (lane & ~3) + 1);
    b3 = __shfl_sync(0xffffffffu, cw[3], (lane & ~3) + 1);
    a_hi = (tid == 0) ? b0 : (tid == 1) ? b1 : (tid == 2) ? b2 : b3;
  } else if (SHFL && V == 8) {
    uint32_t cw[4] = {0u, 0u, 0u, 0u};
    if ((tid & 1) == 0) decode_step_words<CODE>(w_idx1, w_nxt1, off1, K0v1, K1v1, cw);
    uint32_t b0 = __shfl_sync(0xffffffffu, cw[0], lane & ~1);
    uint32_t b1 = __shfl_sync(0xffffffffu, cw[1], lane & ~1);
    a_lo = (qi_lo == 0) ? b0 : b1;
    if ((tid & 1) == 0) decode_step_words<CODE>(w_idx2, w_nxt2, off2, K0v2, K1v2, cw);
    b0 = __shfl_sync(0xffffffffu, cw[0], lane & ~1);
    b1 = __shfl_sync(0xffffffffu, cw[1], lane & ~1);
    a_hi = (qi_hi == 0) ? b0 : b1;
  } else {
    uint32_t cw[4];
    decode_step_words<CODE>(w_idx1, w_nxt1, off1, K0v1, K1v1, cw);
    a_lo = cw[qi_lo];
    decode_step_words<CODE>(w_idx2, w_nxt2, off2, K0v2, K1v2, cw);
    a_hi = cw[qi_hi];
  }
}

// ---------- block-128 A8 quantizer (Phase 3: also writes packed B) ----------
// bp layout: bp[m][ktile*32 + lane], lane = mma lane (g*4 + tid) whose word
// covers k = ktile*16 + tid*4 + e. In quantize, thread t<32 packs word
// w=t covering k=kb*128+w*4, i.e. ktile = kb*8 + (w>>2), tid = w&3,
// so the mma lane is m*4 + (w&3).

// ---------- mma m8n8k16 (s8 -> s32) ----------
__device__ __forceinline__ void mma_m8n8k16(int32_t d[2], uint32_t a, uint32_t b, int32_t c[2]) {
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
               : "=r"(d[0]), "=r"(d[1]) : "r"(a), "r"(b), "r"(c[0]), "r"(c[1]));
}
template <int CODE>
__device__ __forceinline__ void row_tid_to_step(int row, int tid, int& t, int& qi) {
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3 || CODE == 4) ? 8 : 4;
  if (V == 16)      { t = row;         qi = tid; }
  else if (V == 8)  { t = 2 * row + (tid >> 1); qi = tid & 1; }
  else              { t = 4 * row + tid; qi = 0; }
}

// ---------- block-128 A8 quantizer + packed B ----------
__global__ void __launch_bounds__(128)
quantize_kernel(const float* __restrict__ x, uint32_t* __restrict__ a32,
                uint32_t* __restrict__ bp, float* __restrict__ scales,
                int* __restrict__ sum_a, double* __restrict__ centre_term,
                int K, int M) {
  const int num_kb = K >> 7;
  const int m = blockIdx.x / num_kb;
  const int kb = blockIdx.x - m * num_kb;
  const int t = threadIdx.x;
  const float* xb = x + (size_t)m * K + (size_t)kb * 128;
  float amax = fabsf(__ldg(xb + t));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  __shared__ float sh_max[4];
  if ((t & 31) == 0) sh_max[t >> 5] = amax;
  __syncthreads();
  if (t == 0) {
    float mx = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
    sh_max[0] = fmaxf(mx, 1e-8f);
  }
  __syncthreads();
  const float amaxf = sh_max[0];
  const float s_inv = 127.0f / amaxf;
  if (t < 32) {
    const int w = t;
    uint32_t word = 0;
    int ssum = 0;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      float r = rintf(__ldg(xb + w * 4 + e) * s_inv);
      r = fminf(127.0f, fmaxf(-127.0f, r));
      int8_t av = (int8_t)(int)r;
      ssum += (int)av;
      word |= (uint32_t)(uint8_t)av << (8 * e);
    }
    a32[(size_t)m * (K >> 2) + (size_t)kb * 32 + w] = word;
    if (bp != nullptr)
      bp[(size_t)m * ((size_t)(K >> 4) * 32) + (size_t)(kb * 8 + (w >> 2)) * 32 + (size_t)m * 4 + (w & 3)] = word;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ssum += __shfl_xor_sync(0xffffffffu, ssum, o);
    if (t == 0) {
      scales[(size_t)m * num_kb + kb] = amaxf / 127.0f;
      sum_a[(size_t)m * num_kb + kb] = ssum;
      atomicAdd(&centre_term[m], (double)(amaxf / 127.0f) * (double)ssum);
    }
  }
}

// ---------- M=1 __dp4a, warp-per-tile, K split across WARPS warps ----------

// ---------- Phase-4 single-quad decode ----------
template <int CODE>
__device__ __forceinline__ uint32_t decode_quad(uint32_t w_idx, uint32_t w_nxt, int off,
                                                 uint32_t K0v, uint32_t K1v, int qi) {
  uint32_t st = __funnelshift_l(w_nxt, w_idx, (unsigned)off);
  if (CODE == 9 || CODE == 13) st &= 0x00FFFFFFu;  // L = 24
  if (CODE == 0) { uint32_t A = st * K0v; return (A >> (2 * qi)) & 0x03030303u; }
  if (CODE == 1) { uint32_t S = st * K0v; S = S - ((S >> 1) & 0x55555555u);
                   return (S >> (2 * qi)) & 0x03030303u; }
  if (CODE == 2) { uint32_t A = st * K0v; return (A >> (4 * qi)) & 0x0F0F0F0Fu; }
  if (CODE == 3 || CODE == 4 || CODE == 5 || CODE == 8 || CODE == 9) {  // Q2
    if (qi == 0) { uint32_t A = st * K0v; return A - 15u * ((A >> 4) & 0x0F0F0F0Fu); }
    uint32_t B = st * K1v; return B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
  }
  if (CODE == 6 || CODE == 7 || CODE == 10 || CODE == 11 || CODE == 12 || CODE == 13) {  // Q3
    uint32_t A = st * K0v, B = st * K1v;
    return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
  }
  uint32_t A = st * K0v, B = st * K1v;  // fq6 Q4
  return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u * ((B >> 4) & 0x0F0F0F0Fu));
}

// Planar fine word for step t, byte v = lane v (FORMAT.md \u00a72.2). Reads
// the fine words at `pw + Wc` (coarse ring first in the tile).
template <int CODE>
__device__ __forceinline__ uint32_t fine_word(const uint32_t* __restrict__ pw, int t) {
  if (CODE == 8) {  // f_bits=1
    return (pw[t >> 3] >> (t & 7)) & 0x01010101u;
  }
  if (CODE == 9 || CODE == 10 || CODE == 11) {  // f_bits=2
    return (pw[t >> 2] >> (2 * (t & 3))) & 0x03030303u;
  }
  if (CODE == 12) {  // f_bits=3, 3 words per 8 steps
    const int g = t >> 3, s = t & 7;
    if (s == 0) return pw[3 * g] & 0x07070707u;
    if (s == 1) return (pw[3 * g] >> 3) & 0x07070707u;
    if (s == 2) return pw[3 * g + 1] & 0x07070707u;
    if (s == 3) return (pw[3 * g + 1] >> 3) & 0x07070707u;
    if (s == 4) return pw[3 * g + 2] & 0x07070707u;
    if (s == 5) return (pw[3 * g + 2] >> 3) & 0x07070707u;
    if (s == 6) return ((pw[3 * g] >> 6) & 0x03030303u) | ((pw[3 * g + 1] >> 4) & 0x04040404u);
    return ((pw[3 * g + 1] >> 7) & 0x01010101u) | ((pw[3 * g + 2] >> 5) & 0x06060606u);
  }
  return (pw[t >> 1] >> (4 * (t & 1))) & 0x0F0F0F0Fu;  // f_bits=4 (fq5p5, fq6)
}

// Coarse quad + fine epilogue. sc/delta are code constants (see table in
// header); for f_bits == 0 codes this is exactly decode_quad. Byte v of the
// result is q = sc * coarse + delta * fine for V=4 codes (qi == 0 only).
// For V=8/V=16 codes (all f_bits == 0) the fine term is absent.
template <int CODE>
__device__ __forceinline__ uint32_t decode_quad_fine(const uint32_t* __restrict__ w,
                                                     int idx, int nxt, int off,
                                                     uint32_t K0v, uint32_t K1v, int qi, int t) {
  uint32_t cw = decode_quad<CODE>(__ldg(w + idx), __ldg(w + nxt), off, K0v, K1v, qi);
  if (CODE < 8) return cw;
  constexpr int Wc = (CODE == 8) ? 16 : (CODE == 9) ? 12 : (CODE == 10) ? 16 : (CODE == 11) ? 20 : (CODE == 12) ? 16 : (CODE == 13) ? 12 : 16;
  constexpr int SC = (CODE == 12) ? 4 : (CODE == 13 || CODE == 14) ? 3 : 1;  // fq6 sc=3 (was 1: every fq6 q byte wrong)
  constexpr int DELTA = (CODE == 8) ? 8 : (CODE == 9) ? 4 : (CODE == 10) ? 4 : (CODE == 11) ? 4 : (CODE == 12) ? 7 : (CODE == 13) ? 4 : 4;
  uint32_t fw = fine_word<CODE>(w + Wc, t);
  // Per-byte combine: q_byte = SC * c_byte + DELTA * f_byte.
  uint32_t r = 0;
  #pragma unroll
  for (int e = 0; e < 4; e++) {
    uint32_t qv = SC * ((cw >> (8 * e)) & 0xFFu) + DELTA * ((fw >> (8 * e)) & 0xFFu);
    r |= qv << (8 * e);
  }
  return r;
}

// Signed-s8 lowering for q > 127 (fq5/fq5p5/fq6): dp4a/mma need s8 inputs.
// (q ^ 0x80) reinterpreted as int8 is exactly q - 128 for every q, so
// sum_s8 = sum_q - 128 * sum(a8) = sum_q - 128 * centre_term[tok], and
// the factored epilogue is exact with centre_eff = centre - 128:
//   sum_q - centre*ct == sum_s8 - (centre - 128)*ct.
// Signed-s8 lowering for q > 127 (fq5/fq5p5/fq6): dp4a/mma need s8 inputs.
// (q ^ 0x80) reinterpreted as int8 is exactly q - 128 for every q, so
// sum_s8 = sum_q - 128 * sum(a8) = sum_q - 128 * centre_term[tok], and
// the factored epilogue is exact with centre_eff = centre - 128:
//   sum_q - centre*ct == sum_s8 - (centre - 128)*ct.
template <int CODE>
__device__ __forceinline__ uint32_t decode_quad_s8(const uint32_t* __restrict__ w,
                                                   int idx, int nxt, int off,
                                                   uint32_t K0v, uint32_t K1v, int qi, int t) {
  if (CODE >= 12) return decode_quad_fine<CODE>(w, idx, nxt, off, K0v, K1v, qi, t) ^ 0x80808080u;
  if (CODE >= 8) return decode_quad_fine<CODE>(w, idx, nxt, off, K0v, K1v, qi, t);
  return decode_quad<CODE>(__ldg(w + idx), __ldg(w + nxt), off, K0v, K1v, qi);
}

// ---------- M=8 xN no-shfl (winner: XTILES=4) ----------
template <int CODE, int WARPS, int XTILES>
__global__ void __launch_bounds__(32 * WARPS)
fitq2_m8_xnv_kernel(const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
                    const uint32_t* __restrict__ bp, const float* __restrict__ scales,
                    const double* __restrict__ centre_term, float unit, float centre,
                    int N, int K, size_t streams_expert_stride, size_t srow_expert_stride,
                    size_t out_expert_stride, float* __restrict__ out) {
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 10 : (CODE == 4) ? 12 : (CODE == 5) ? 14 : (CODE == 6) ? 16 : (CODE == 7) ? 20 : (CODE == 8) ? 24 : (CODE == 9) ? 28 : (CODE == 10) ? 32 : (CODE == 11) ? 36 : (CODE == 12) ? 40 : (CODE == 13) ? 44 : 48;
  const float centre_eff = (CODE >= 12) ? (centre - 128.0f) : centre;  // s8 xor lowering
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x * XTILES;
  const int e = blockIdx.y;
  const int num_ntiles = N >> 4;
  const int num_kb = K >> 7;
  const int ntg = K >> 4;
  const uint32_t* wtiles = streams + (size_t)e * streams_expert_stride;
  const int per = ntg / WARPS;
  const int j0 = warp * per;
  const int g = lane >> 2, tid = lane & 3;
  int t_lo, qi_lo, t_hi, qi_hi;
  row_tid_to_step<CODE>(g, tid, t_lo, qi_lo);
  row_tid_to_step<CODE>(g + 8, tid, t_hi, qi_hi);
  int idx1, nxt1, off1, idx2, nxt2, off2;
  uint32_t K0v1, K1v1, K0v2, K1v2;
  step_params<CODE>(t_lo, idx1, nxt1, off1, K0v1, K1v1);
  step_params<CODE>(t_hi, idx2, nxt2, off2, K0v2, K1v2);
  const uint32_t* bpp = bp + (size_t)g * ((size_t)ntg * 32) + (size_t)j0 * 32 + lane;
  __shared__ double smem[WARPS][XTILES][16][8];
  __syncthreads();
  const size_t stride_j = (size_t)num_ntiles * W;
  uint32_t cur[XTILES][4];  // [tile][idx1,nxt1,idx2,nxt2]
  uint32_t nxt_buf[XTILES][4];
  // Fine words are loaded per (tile, step) on demand inside decode_quad_fine
  // via the tile base pointer; keep the base for the current ktile.
  const uint32_t* tile_base[XTILES];
  const uint32_t* tile_base_next[XTILES];
  #pragma unroll
  for (int s = 0; s < XTILES; s++) {
    const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
    tile_base[s] = wp;
    cur[s][0] = __ldg(wp + idx1); cur[s][1] = __ldg(wp + nxt1);
    cur[s][2] = __ldg(wp + idx2); cur[s][3] = __ldg(wp + nxt2);
    if (j0 + 1 < j0 + per) {
      nxt_buf[s][0] = __ldg(wp + stride_j + idx1); nxt_buf[s][1] = __ldg(wp + stride_j + nxt1);
      nxt_buf[s][2] = __ldg(wp + stride_j + idx2); nxt_buf[s][3] = __ldg(wp + stride_j + nxt2);
    } else { nxt_buf[s][0]=cur[s][0]; nxt_buf[s][1]=cur[s][1]; nxt_buf[s][2]=cur[s][2]; nxt_buf[s][3]=cur[s][3]; }
  }
  double facc[XTILES][4];
  #pragma unroll
  for (int s = 0; s < XTILES; s++) facc[s][0] = facc[s][1] = facc[s][2] = facc[s][3] = 0.0;
  for (int kb = j0 >> 3; kb < (j0 + per) >> 3; kb++) {
    int32_t d[XTILES][4];
    #pragma unroll
    for (int s = 0; s < XTILES; s++) d[s][0] = d[s][1] = d[s][2] = d[s][3] = 0;
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      uint32_t b = __ldg(bpp); bpp += 32;
      #pragma unroll
      for (int s = 0; s < XTILES; s++) {
        uint32_t a_lo = decode_quad_s8<CODE>(tile_base[s], idx1, nxt1, off1, K0v1, K1v1, qi_lo, t_lo);
        uint32_t a_hi = decode_quad_s8<CODE>(tile_base[s], idx2, nxt2, off2, K0v2, K1v2, qi_hi, t_hi);
        int32_t lo[2] = {d[s][0], d[s][1]}, hi[2] = {d[s][2], d[s][3]};
        mma_m8n8k16(lo, b, a_lo, lo);
        mma_m8n8k16(hi, b, a_hi, hi);
        d[s][0] = lo[0]; d[s][1] = lo[1]; d[s][2] = hi[0]; d[s][3] = hi[1];
        // advance one ktile: load next stage for tile s. The +2 lookahead
        // feeds nxt_buf (the kt+2 tile), while tile_base must advance by
        // only +1: decode_quad_s8 reads fine words from tile_base[s] and
        // must see the same ktile as the coarse words in cur[] / the
        // activation word b. (A +2 advance here decoded kt+2 weights
        // against kt+1 activations: pre-fix real-tensor parity failed for
        // every V=4 code in fitq2_m8_xnv_kernel.)
        uint32_t p[4] = {cur[s][0], cur[s][1], cur[s][2], cur[s][3]};
        const int abs_kt = (kb << 3) + kt;
if (abs_kt + 2 < j0 + per) {
          const uint32_t* wp = wtiles + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                               + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)(i + s) * W;
          p[0] = __ldg(wp + idx1); p[1] = __ldg(wp + nxt1);
          p[2] = __ldg(wp + idx2); p[3] = __ldg(wp + nxt2);
          tile_base_next[s] = wp;
        } else {
          tile_base_next[s] = tile_base[s];
        }
        cur[s][0] = nxt_buf[s][0]; cur[s][1] = nxt_buf[s][1];
        cur[s][2] = nxt_buf[s][2]; cur[s][3] = nxt_buf[s][3];
        nxt_buf[s][0] = p[0]; nxt_buf[s][1] = p[1];
        nxt_buf[s][2] = p[2]; nxt_buf[s][3] = p[3];
        // tile_base advances by exactly one ktile: it is the base of the
        // tile just loaded into cur[] (stride_j = one ktile). Assigning
        // tile_base_next (kt+2) here decoded fine words from the wrong
        // tile. See the advance comment above.
        tile_base[s] = tile_base[s] + stride_j;
      }
    }
    double sc = (double)scales[(size_t)g * num_kb + kb];
    #pragma unroll
    for (int s = 0; s < XTILES; s++)
      #pragma unroll
      for (int k = 0; k < 4; k++) facc[s][k] += sc * (double)d[s][k];
  }
  #pragma unroll
  for (int s = 0; s < XTILES; s++) {
    smem[warp][s][2 * tid][g]         = facc[s][0];
    smem[warp][s][2 * tid + 1][g]     = facc[s][1];
    smem[warp][s][8 + 2 * tid][g]     = facc[s][2];
    smem[warp][s][8 + 2 * tid + 1][g] = facc[s][3];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < XTILES * 128; idx += (int)blockDim.x) {
    int r = (idx & 127) >> 3, tok = idx & 7;
    int s = idx >> 7;
    double sum = 0.0;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++) sum += smem[w2][s][r][tok];
    float sr = __ldg(s_row + (size_t)e * srow_expert_stride + (size_t)(i + s) * 16 + r);
    out[((size_t)e * 8 + tok) * out_expert_stride + (size_t)(i + s) * 16 + r] =
        (float)(sr * unit * (sum - (double)centre_eff * centre_term[tok]));
  }
}

// M=1 x2: two row-tiles (i, i+1) per warp; a32 loaded once per lane pair.
// Uses decode_quad; V16 uses __dp4a on the single quad per lane-pair.

// ---------- M=1 x2 __dp4a ----------
template <int CODE, int WARPS>
__global__ void __launch_bounds__(32 * WARPS)
fitq2_m1_x2_kernel(const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
                   const uint32_t* __restrict__ a32, const float* __restrict__ scales,
                   const double* __restrict__ centre_term, float unit, float centre,
                   int N, int K, size_t streams_expert_stride, size_t srow_expert_stride,
                   size_t out_expert_stride, float* __restrict__ out) {
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 10 : (CODE == 4) ? 12 : (CODE == 5) ? 14 : (CODE == 6) ? 16 : (CODE == 7) ? 20 : (CODE == 8) ? 24 : (CODE == 9) ? 28 : (CODE == 10) ? 32 : (CODE == 11) ? 36 : (CODE == 12) ? 40 : (CODE == 13) ? 44 : 48;
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3 || CODE == 4) ? 8 : 4;
  const float centre_eff = (CODE >= 12) ? (centre - 128.0f) : centre;  // s8 xor lowering
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = (blockIdx.x << 1), e = blockIdx.y;
  const int num_ntiles = N >> 4;
  const int ntg = K >> 4;
  const uint32_t* wtiles = streams + (size_t)e * streams_expert_stride;
  const int per = ntg / WARPS;
  const int j0 = warp * per;
  const int row = (V == 16 || V == 8) ? (lane >> 1) : (lane >> 2);
  int idx1, nxt1, off1, idx2, nxt2, off2;
  uint32_t K0v1, K1v1, K0v2, K1v2;
  if (V == 16) { step_params<CODE>(row, idx1, nxt1, off1, K0v1, K1v1); }
  else if (V == 8) { step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1); }
  else {
    step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
    step_params<CODE>(lane + 32, idx2, nxt2, off2, K0v2, K1v2);
  }
  __shared__ double smem[WARPS][32][4];
  if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < 32; r++)
      #pragma unroll
      for (int k = 0; k < 4; k++) smem[warp][r][k] = 0.0;
  }
  __syncthreads();
  const size_t stride_j = (size_t)num_ntiles * W;
  uint32_t cur[2][4], nxtb[2][4];
  const uint32_t* tb[2]; const uint32_t* tb_next[2];
  #pragma unroll
  for (int s = 0; s < 2; s++) {
    const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
    tb[s] = wp;
    cur[s][0] = __ldg(wp + idx1); cur[s][1] = __ldg(wp + nxt1);
    if (V == 4) { cur[s][2] = __ldg(wp + idx2); cur[s][3] = __ldg(wp + nxt2); }
    if (j0 + 1 < j0 + per) {
      nxtb[s][0] = __ldg(wp + stride_j + idx1); nxtb[s][1] = __ldg(wp + stride_j + nxt1);
      if (V == 4) { nxtb[s][2] = __ldg(wp + stride_j + idx2); nxtb[s][3] = __ldg(wp + stride_j + nxt2); }
    } else { nxtb[s][0]=cur[s][0]; nxtb[s][1]=cur[s][1]; nxtb[s][2]=cur[s][2]; nxtb[s][3]=cur[s][3]; }
  }
  const uint32_t* ap = a32 + (size_t)j0 * 4;
  double my_acc[2][2] = {{0.0, 0.0}, {0.0, 0.0}};
  for (int kb = j0 >> 3; kb < (j0 + per) >> 3; kb++) {
    int acc[2][2] = {{0, 0}, {0, 0}};
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      #pragma unroll
      for (int s = 0; s < 2; s++) {
        uint32_t p[4] = {cur[s][0], cur[s][1], cur[s][2], cur[s][3]};
        const int abs_kt = (kb << 3) + kt;
        // The +2 lookahead feeds nxtb (the kt+2 tile). tb must advance by
        // only +1 below: decode_quad_s8 reads fine words from tb[s] and
        // must see the same ktile as cur[] / the activation word ap.
        // (Assigning the kt+2 pointer to tb[s] here decoded kt+2 weights
        // against kt+1 activations: pre-fix real-tensor parity failed for
        // every V=4 code in fitq2_m1_x2_kernel.)
if (abs_kt + 2 < j0 + per) {
          const uint32_t* wp = wtiles + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                               + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)(i + s) * W;
          p[0] = __ldg(wp + idx1); p[1] = __ldg(wp + nxt1);
          if (V == 4) { p[2] = __ldg(wp + idx2); p[3] = __ldg(wp + nxt2); }
        }
        // V=16/8 never have f_bits; V=4 (fine codes) use the s8 epilogue
        // with centre shifted by 128 in the kernel epilogue below.
        if (V == 16) {
          int half = lane & 1;
          uint32_t q1 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 2 * half);
          uint32_t q2 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 2 * half + 1);
          acc[s][0] = __dp4a((int)q1, (int)__ldg(ap + 2 * half), acc[s][0]);
          acc[s][0] = __dp4a((int)q2, (int)__ldg(ap + 2 * half + 1), acc[s][0]);
        } else if (V == 8) {
          int half = lane & 1;
          uint32_t q1 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 0);
          uint32_t q2 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 1);
          acc[s][0] = __dp4a((int)q1, (int)__ldg(ap + 2 * half), acc[s][0]);
          acc[s][0] = __dp4a((int)q2, (int)__ldg(ap + 2 * half + 1), acc[s][0]);
        } else {
          int aw = lane & 3;
          uint32_t q1 = decode_quad_s8<CODE>(tb[s], idx1, nxt1, off1, K0v1, K1v1, 0, lane);
          uint32_t q2 = decode_quad_s8<CODE>(tb[s], idx2, nxt2, off2, K0v2, K1v2, 0, lane + 32);
          acc[s][0] = __dp4a((int)q1, (int)__ldg(ap + aw), acc[s][0]);
          acc[s][1] = __dp4a((int)q2, (int)__ldg(ap + aw), acc[s][1]);
        }
        cur[s][0] = nxtb[s][0]; cur[s][1] = nxtb[s][1];
        cur[s][2] = nxtb[s][2]; cur[s][3] = nxtb[s][3];
        nxtb[s][0] = p[0]; nxtb[s][1] = p[1]; nxtb[s][2] = p[2]; nxtb[s][3] = p[3];
        // tb advances by exactly one ktile (stride_j), to the tile just
        // loaded into cur[]. See the advance comment above.
        tb[s] = tb[s] + stride_j;
      }
      ap += 4;
    }
    if (V == 4) {
      #pragma unroll
      for (int s = 0; s < 2; s++) {
        acc[s][0] += __shfl_xor_sync(0xffffffffu, acc[s][0], 1);
        acc[s][0] += __shfl_xor_sync(0xffffffffu, acc[s][0], 2);
        acc[s][1] += __shfl_xor_sync(0xffffffffu, acc[s][1], 1);
        acc[s][1] += __shfl_xor_sync(0xffffffffu, acc[s][1], 2);
        if ((lane & 3) == 0) {
          my_acc[s][0] += (double)scales[kb] * (double)acc[s][0];
          my_acc[s][1] += (double)scales[kb] * (double)acc[s][1];
        }
      }
    } else {
      #pragma unroll
      for (int s = 0; s < 2; s++) {
        acc[s][0] += __shfl_xor_sync(0xffffffffu, acc[s][0], 1);
        if ((lane & 1) == 0) my_acc[s][0] += (double)scales[kb] * (double)acc[s][0];
      }
    }
  }
  if (V == 4) {
    if ((lane & 3) == 0) {
      #pragma unroll
      for (int s = 0; s < 2; s++) { smem[warp][row][2 * s] = my_acc[s][0]; smem[warp][row][2 * s + 1] = my_acc[s][1]; }
    }
  } else {
    if ((lane & 1) == 0) {
      #pragma unroll
      for (int s = 0; s < 2; s++) smem[warp][row][s] = my_acc[s][0];
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 32; idx += (int)blockDim.x) {
    int s = idx >> 4, r = idx & 15;
    {
      double sum = 0.0;
      #pragma unroll
      for (int w2 = 0; w2 < WARPS; w2++)
        sum += (V == 4) ? smem[w2][r & 7][2 * s + ((r >> 3) & 1)] : smem[w2][r][s];
      float sr = __ldg(s_row + (size_t)e * srow_expert_stride + (size_t)(i + s) * 16 + r);
      out[(size_t)e * out_expert_stride + (size_t)(i + s) * 16 + r] =
          (float)(sr * unit * (sum - (double)centre_eff * centre_term[0]));
    }
  }
}

// M=4: __dp4a, warp-per-tile. One decoded quad is reused across all 4 tokens
// (4 dp4a per quad), so decode cost per weight is 1/4 of M=1. m8n4k16 does
// not exist on sm_75 (s8 n>=8), so dp4a is the correct M=4 primitive here.

// ---------- M=4 __dp4a ----------
template <int CODE, int WARPS>
__global__ void __launch_bounds__(32 * WARPS)
fitq2_m4_kernel(const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
                const uint32_t* __restrict__ a32, const float* __restrict__ scales,
                const double* __restrict__ centre_term, float unit, float centre,
                int N, int K, size_t streams_expert_stride, size_t srow_expert_stride,
                size_t out_expert_stride, float* __restrict__ out) {
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 10 : (CODE == 4) ? 12 : (CODE == 5) ? 14 : (CODE == 6) ? 16 : (CODE == 7) ? 20 : (CODE == 8) ? 24 : (CODE == 9) ? 28 : (CODE == 10) ? 32 : (CODE == 11) ? 36 : (CODE == 12) ? 40 : (CODE == 13) ? 44 : 48;
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3 || CODE == 4) ? 8 : 4;
  const float centre_eff = (CODE >= 12) ? (centre - 128.0f) : centre;  // s8 xor lowering
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x, e = blockIdx.y;
  const int num_ntiles = N >> 4;
  const int ntg = K >> 4;
  const uint32_t* wtiles = streams + (size_t)e * streams_expert_stride;
  const int per = ntg / WARPS;
  const int j0 = warp * per;
  const int row = (V == 16 || V == 8) ? (lane >> 1) : (lane >> 2);
  int idx1, nxt1, off1, idx2, nxt2, off2;
  uint32_t K0v1, K1v1, K0v2, K1v2;
  if (V == 16) { step_params<CODE>(row, idx1, nxt1, off1, K0v1, K1v1); }
  else if (V == 8) { step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1); }
  else {
    step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
    step_params<CODE>(lane + 32, idx2, nxt2, off2, K0v2, K1v2);
  }
  __shared__ double smem[WARPS][16][4];
  if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < 16; r++)
      #pragma unroll
      for (int m = 0; m < 4; m++) smem[warp][r][m] = 0.0;
  }
  __syncthreads();
  const size_t stride_j = (size_t)num_ntiles * W;
  const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)i * W;
  uint32_t w_idx1 = __ldg(wp + idx1), w_nxt1 = __ldg(wp + nxt1);
  uint32_t w_idx2 = (V == 4) ? __ldg(wp + idx2) : 0, w_nxt2 = (V == 4) ? __ldg(wp + nxt2) : 0;
  const uint32_t* wp1 = wp + stride_j;
  uint32_t a_idx1 = __ldg(wp1 + idx1), a_nxt1 = __ldg(wp1 + nxt1);
  uint32_t a_idx2 = (V == 4) ? __ldg(wp1 + idx2) : 0, a_nxt2 = (V == 4) ? __ldg(wp1 + nxt2) : 0;
  const uint32_t* wp2 = wp1 + stride_j;
  uint32_t b_idx1 = __ldg(wp2 + idx1), b_nxt1 = __ldg(wp2 + nxt1);
  uint32_t b_idx2 = (V == 4) ? __ldg(wp2 + idx2) : 0, b_nxt2 = (V == 4) ? __ldg(wp2 + nxt2) : 0;
  const uint32_t* ap = a32 + (size_t)j0 * 4;  // per token: ap + tok*(K>>2)
  double my_acc[4] = {0.0, 0.0, 0.0, 0.0};
  double my_acc2[4] = {0.0, 0.0, 0.0, 0.0};
  for (int kb = j0 >> 3; kb < (j0 + per) >> 3; kb++) {
    int acc[4] = {0, 0, 0, 0}, acc2[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      const uint32_t* wnext = wp2 + stride_j;
      uint32_t p_idx1 = __ldg(wnext + idx1), p_nxt1 = __ldg(wnext + nxt1);
      uint32_t p_idx2 = (V == 4) ? __ldg(wnext + idx2) : 0, p_nxt2 = (V == 4) ? __ldg(wnext + nxt2) : 0;
      wp = wp1; wp1 = wp2; wp2 = wnext;
      #pragma unroll
      for (int m = 0; m < 4; m++) {
        const uint32_t* am = ap + (size_t)m * (K >> 2);
        if (V == 16) {
          int half = lane & 1;
          uint32_t q1 = decode_quad<CODE>(w_idx1, w_nxt1, off1, K0v1, K1v1, 2 * half);
          uint32_t q2 = decode_quad<CODE>(w_idx1, w_nxt1, off1, K0v1, K1v1, 2 * half + 1);
          acc[m] = __dp4a((int)q1, (int)__ldg(am + 2 * half), acc[m]);
          acc[m] = __dp4a((int)q2, (int)__ldg(am + 2 * half + 1), acc[m]);
        } else if (V == 8) {
          int half = lane & 1;
          uint32_t q1 = decode_quad<CODE>(w_idx1, w_nxt1, off1, K0v1, K1v1, 0);
          uint32_t q2 = decode_quad<CODE>(w_idx1, w_nxt1, off1, K0v1, K1v1, 1);
          acc[m] = __dp4a((int)q1, (int)__ldg(am + 2 * half), acc[m]);
          acc[m] = __dp4a((int)q2, (int)__ldg(am + 2 * half + 1), acc[m]);
        } else {
          int aw = lane & 3;
          uint32_t q1 = decode_quad<CODE>(w_idx1, w_nxt1, off1, K0v1, K1v1, 0);
          uint32_t q2 = decode_quad<CODE>(w_idx2, w_nxt2, off2, K0v2, K1v2, 0);
          acc[m]  = __dp4a((int)q1, (int)__ldg(am + aw), acc[m]);
          acc2[m] = __dp4a((int)q2, (int)__ldg(am + aw), acc2[m]);
        }
      }
      w_idx1 = a_idx1; w_nxt1 = a_nxt1; w_idx2 = a_idx2; w_nxt2 = a_nxt2;
      a_idx1 = b_idx1; a_nxt1 = b_nxt1; a_idx2 = b_idx2; a_nxt2 = b_nxt2;
      b_idx1 = p_idx1; b_nxt1 = p_nxt1; b_idx2 = p_idx2; b_nxt2 = p_nxt2;
      ap += 4;
    }
    if (V == 4) {
      #pragma unroll
      for (int m = 0; m < 4; m++) {
        acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
        acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 2);
        acc2[m] += __shfl_xor_sync(0xffffffffu, acc2[m], 1);
        acc2[m] += __shfl_xor_sync(0xffffffffu, acc2[m], 2);
        if ((lane & 3) == 0) {
          my_acc[m]  += (double)scales[(size_t)m * (K >> 7) + kb] * (double)acc[m];
          my_acc2[m] += (double)scales[(size_t)m * (K >> 7) + kb] * (double)acc2[m];
        }
      }
    } else {
      #pragma unroll
      for (int m = 0; m < 4; m++) {
        acc[m] += __shfl_xor_sync(0xffffffffu, acc[m], 1);
        if ((lane & 1) == 0) my_acc[m] += (double)scales[(size_t)m * (K >> 7) + kb] * (double)acc[m];
      }
    }
  }
  if (V == 4) {
    if ((lane & 3) == 0) {
      #pragma unroll
      for (int m = 0; m < 4; m++) { smem[warp][row][m] = my_acc[m]; smem[warp][row + 8][m] = my_acc2[m]; }
    }
  } else {
    if ((lane & 1) == 0) {
      #pragma unroll
      for (int m = 0; m < 4; m++) smem[warp][row][m] = my_acc[m];
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 64; idx += (int)blockDim.x) {
    int r = idx >> 2, tok = idx & 3;
    double s = 0.0;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++) s += smem[w2][r][tok];
    float sr = __ldg(s_row + (size_t)e * srow_expert_stride + (size_t)i * 16 + r);
    out[((size_t)e * 4 + tok) * out_expert_stride + (size_t)i * 16 + r] =
        (float)(sr * unit * (s - (double)centre_eff * centre_term[tok]));
  }
}

// ---------- tile decode (parity check) ----------
template <int CODE>
__global__ void decode_kernel(const uint32_t* __restrict__ streams, uint8_t* __restrict__ qout,
                              int ntiles) {
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 10 : (CODE == 4) ? 12 : (CODE == 5) ? 14 : (CODE == 6) ? 16 : (CODE == 7) ? 20 : (CODE == 8) ? 24 : (CODE == 9) ? 28 : (CODE == 10) ? 32 : (CODE == 11) ? 36 : (CODE == 12) ? 40 : (CODE == 13) ? 44 : 48;
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3 || CODE == 4) ? 8 : 4;
  const int tile = blockIdx.x;
  const int lane = threadIdx.x;
  if (tile >= ntiles) return;
  const uint32_t* w = streams + (size_t)tile * W;
  uint8_t* out = qout + (size_t)tile * 256;
  int idx1, nxt1, off1, idx2, nxt2, off2;
  uint32_t K0v1, K1v1, K0v2, K1v2;
  if (V == 16) {
    int t = lane >> 1;
    step_params<CODE>(t, idx1, nxt1, off1, K0v1, K1v1);
    uint32_t cw[4];
    decode_step4<CODE>(w, idx1, nxt1, off1, K0v1, K1v1, cw);
    int half = lane & 1;
    #pragma unroll
    for (int p = 0; p < 2; p++)
      #pragma unroll
      for (int e2 = 0; e2 < 4; e2++)
        out[t * 16 + 8 * half + 4 * p + e2] = (uint8_t)(cw[2 * half + p] >> (8 * e2)) & 0xFFu;
  } else if (V == 8) {
    step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
    uint32_t cw[4];
    decode_step<CODE>(w, idx1, nxt1, off1, K0v1, K1v1, cw);
    #pragma unroll
    for (int p = 0; p < 2; p++)
      #pragma unroll
      for (int e2 = 0; e2 < 4; e2++)
        out[lane * 8 + 4 * p + e2] = (uint8_t)(cw[p] >> (8 * e2)) & 0xFFu;
  } else {
    step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
    step_params<CODE>(lane + 32, idx2, nxt2, off2, K0v2, K1v2);
    uint32_t c1 = decode_quad_fine<CODE>(w, idx1, nxt1, off1, K0v1, K1v1, 0, lane);
    uint32_t c2 = decode_quad_fine<CODE>(w, idx2, nxt2, off2, K0v2, K1v2, 0, lane + 32);
    #pragma unroll
    for (int e2 = 0; e2 < 4; e2++) out[lane * 4 + e2] = (uint8_t)(c1 >> (8 * e2)) & 0xFFu;
    #pragma unroll
    for (int e2 = 0; e2 < 4; e2++) out[(lane + 32) * 4 + e2] = (uint8_t)(c2 >> (8 * e2)) & 0xFFu;
  }
}

// Explicit instantiations: templates emit no code until instantiated, so
// without these the fatbin carried only quantize_kernel and the driver
// lookup for decode_kernel / fitq2_m8_xnv_kernel / fitq2_m1_x2_kernel /
// fitq2_m4_kernel failed at load. WARPS=4 matches fitq2_gpu::default_warps;
// CODE 0..14 = fq0p5..fq6 (fitq2_gpu::code_index). All 13 codes used by
// the 2.60bpw checkpoint are instantiated; fq4p5 (11) is included for
// completeness even though the checkpoint does not use it.
template __global__ void decode_kernel<0>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<1>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<2>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<3>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<4>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<5>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<6>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<7>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<8>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<9>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<10>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<11>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<12>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<13>(const uint32_t*, uint8_t*, int);
template __global__ void decode_kernel<14>(const uint32_t*, uint8_t*, int);
template __global__ void fitq2_m8_xnv_kernel<0, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<1, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<2, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<3, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<4, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<5, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<6, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<7, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<8, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<9, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<10, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<11, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<12, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<13, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m8_xnv_kernel<14, 4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<0, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<1, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<2, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<3, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<5, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<6, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<7, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<8, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<9, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<10, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<11, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<12, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<13, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m1_x2_kernel<14, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<0, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<1, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<2, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<3, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<4, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<5, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<6, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<7, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<8, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<9, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<10, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<11, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<12, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<13, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);
template __global__ void fitq2_m4_kernel<14, 4>(const uint32_t*, const float*, const uint32_t*, const float*, const double*, float, float, int, int, size_t, size_t, size_t, float*);

// ---------------------------------------------------------------------------
// Utility kernels for the dual-GPU FITQ2 engine (all extern "C", plain names)
// ---------------------------------------------------------------------------
#include <cuda_fp16.h>

__device__ __forceinline__ float fq2_round_bf16_d(float x) {
  uint32_t b = __float_as_uint(x);
  if ((b & 0x7f800000u) == 0x7f800000u) return x;
  uint32_t lsb = (b >> 16) & 1u;
  b += 0x7fffu + lsb;
  return __uint_as_float(b & 0xffff0000u);
}

__device__ __forceinline__ float fq2_rne_d(float v, float step) {
  float q = v / step;
  float r = rintf(q);  // round-to-nearest-even
  return r * step;
}

__device__ __forceinline__ float fq2_e4m3_d(float v) {
  if (v == 0.0f) return 0.0f;
  if (!isfinite(v)) return isnan(v) ? v : copysignf(448.0f, v);
  float a = fabsf(v);
  float q;
  if (a < 0.015625f) {  // 2^-6
    q = fq2_rne_d(a, 0.001953125f);  // 2^-9
  } else {
    int e = (int)floorf(log2f(a));
    q = fq2_rne_d(a, ldexpf(1.0f, e - 3));
  }
  return copysignf(fminf(q, 448.0f), v);
}

__device__ __forceinline__ float fq2_pow2_ceil_d(float x) {
  uint32_t b = __float_as_uint(x);
  int e = (int)((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) ? 1 : 0);
  return __uint_as_float(((uint32_t)(e + 127)) << 23);
}

__device__ __forceinline__ float fq2_e2m1_d(float v) {
  const float tbl[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  float a = fminf(fabsf(v), 6.0f);
  int best = 0;
  float db = fabsf(a - tbl[0]);
  #pragma unroll
  for (int i = 1; i < 8; i++) {
    float d = fabsf(a - tbl[i]);
    if (d < db || (d == db && (i & 1) == 0 && (best & 1) == 1)) {
      best = i;
      db = d;
    }
  }
  return copysignf(tbl[best], v);
}

extern "C" __global__ void fitq2_f32_to_f16(const float* __restrict__ x, __half* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half_rn(x[i]);
}

extern "C" __global__ void fitq2_f16_to_f32(const __half* __restrict__ x, float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __half2float(x[i]);
}

extern "C" __global__ void fitq2_round_bf16(float* __restrict__ x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = fq2_round_bf16_d(x[i]);
}

extern "C" __global__ void fitq2_add_rows(float* __restrict__ dst, const float* __restrict__ src, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

extern "C" __global__ void fitq2_rmsnorm_rows(const float* __restrict__ x, const float* __restrict__ w,
                                              float* __restrict__ out, int rows, int d, float eps, int bf16_round) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * d;
  float* yr = out + (size_t)r * d;
  float s = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float v = xr[i];
    s += v * v;
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
  __shared__ float sm[8];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) sm[warp] = s;
  __syncthreads();
  if (threadIdx.x == 0) {
    float tot = 0.0f;
    int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; i++) tot += sm[i];
    sm[0] = rsqrtf(tot / (float)d + eps);
  }
  __syncthreads();
  float inv = sm[0];
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float v = xr[i] * inv * w[i];
    yr[i] = bf16_round ? fq2_round_bf16_d(v) : v;
  }
}

extern "C" __global__ void fitq2_rope_batch(float* __restrict__ x, const float* __restrict__ freqs,
                                            int rows, int heads, int hd, int rd, int pos0, int inverse) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int pairs = rd >> 1;
  int tot = rows * heads * pairs;
  if (idx >= tot) return;
  int p = idx % pairs;
  int tmp = idx / pairs;
  int h = tmp % heads;
  int r = tmp / heads;
  float ang = (float)(pos0 + r) * freqs[p];
  float s, c;
  sincosf(ang, &s, &c);
  if (inverse) s = -s;
  float* xp = x + ((size_t)r * heads + h) * hd + (hd - rd) + 2 * p;
  float a = xp[0], b = xp[1];
  xp[0] = a * c - b * s;
  xp[1] = a * s + b * c;
}

extern "C" __global__ void fitq2_fake_fp8_rows(float* __restrict__ x, int total_elems) {
  int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  int base = blk * 32;
  if (base >= total_elems) return;
  float v = x[base + lane];
  float amax = fabsf(v);
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  amax = fmaxf(amax, 1e-4f);
  float s = fq2_pow2_ceil_d(amax / 448.0f);
  float q = fminf(fmaxf(v / s, -448.0f), 448.0f);
  x[base + lane] = fq2_e4m3_d(q) * s;
}

extern "C" __global__ void fitq2_fake_fp4_rows(float* __restrict__ x, int total_elems, int block, int e4m3_scale) {
  int blk = blockIdx.x;
  int base = blk * block;
  if (base >= total_elems) return;
  int lane = threadIdx.x;
  if (lane >= block) return;
  float v = x[base + lane];
  float amax = fabsf(v);
  if (block == 32) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  } else {
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  }
  float s = e4m3_scale
      ? fq2_e4m3_d(fmaxf(amax, 6.0f * ldexpf(1.0f, -9)) / 6.0f)
      : fq2_pow2_ceil_d(fmaxf(amax, 6.0f * ldexpf(1.0f, -126)) / 6.0f);
  float q = fminf(fmaxf(v / s, -6.0f), 6.0f);
  x[base + lane] = fq2_e2m1_d(q) * s;
}

// Block-128 Walsh-Hadamard + sign multiply + zero-padding tail (pad_cols >= cols)
// sign_first == 1: y = H(s * x)  (input rotation U = H diag(s_in))
// sign_first == 0: y = s * H(x)  (output unrotation V^T = diag(s_out) H)
extern "C" __global__ void __launch_bounds__(128)
fitq2_had128_sign_pad(const float* __restrict__ x, const float* __restrict__ signs,
                      float* __restrict__ y, int rows, int cols, int pad_cols, int sign_first) {
  int nb_in = cols >> 7;
  int nb_out = pad_cols >> 7;
  int r = blockIdx.x / nb_out;
  int b = blockIdx.x - r * nb_out;
  if (r >= rows) return;
  int t = threadIdx.x;
  if (b >= nb_in) {
    y[(size_t)r * pad_cols + (size_t)b * 128 + t] = 0.0f;
    return;
  }
  __shared__ float sh[128];
  int off = b * 128 + t;
  float v = x[(size_t)r * cols + off];
  sh[t] = sign_first ? (v * signs[off]) : v;
  __syncthreads();
  #pragma unroll
  for (int h = 1; h < 128; h <<= 1) {
    int j = (t & (h - 1)) | ((t & ~(h - 1)) << 1);
    if (j < 128) {
      float a = sh[j], c = sh[j + h];
      sh[j] = a + c;
      sh[j + h] = a - c;
    }
    __syncthreads();
  }
  const float inv = 0.08838834764831845f;  // 1 / sqrt(128)
  float outv = sh[t] * inv;
  y[(size_t)r * pad_cols + off] = sign_first ? outv : (outv * signs[off]);
}

// Gather rows x[tok_idx[m], :] into out[m, :] (for routed expert inputs), zero for m >= n_valid
extern "C" __global__ void fitq2_gather_rows(const float* __restrict__ x, const int* __restrict__ idx,
                                             float* __restrict__ out, int n_valid, int n_pad, int d) {
  int m = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= n_pad || i >= d) return;
  if (m < n_valid) {
    out[(size_t)m * d + i] = x[(size_t)idx[m] * d + i];
  } else {
    out[(size_t)m * d + i] = 0.0f;
  }
}

// Fused SwiGLU on unsplit gate_up output [rows, 2*inter] -> [rows, inter]
// gate is [0..inter], up is [inter..2*inter], optional per-row weight wts[r]
extern "C" __global__ void fitq2_swiglu_gate_up(const float* __restrict__ gu, const float* __restrict__ wts,
                                                float* __restrict__ out, int rows, int inter, float lim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * inter) return;
  int r = idx / inter;
  int j = idx - r * inter;
  float g = fminf(gu[(size_t)r * (2 * inter) + j], lim);
  float u = fminf(fmaxf(gu[(size_t)r * (2 * inter) + inter + j], -lim), lim);
  float wt = (wts != nullptr) ? wts[r] : 1.0f;
  float silu_g = g / (1.0f + expf(-g));
  out[(size_t)r * inter + j] = fq2_round_bf16_d(silu_g * u * wt);
}

// Fused SwiGLU for separate gate/up buffers (shared expert)
extern "C" __global__ void fitq2_swiglu_sep(const float* __restrict__ g, const float* __restrict__ u,
                                            float* __restrict__ out, int n, float lim) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float gv = fminf(g[i], lim);
  float uv = fminf(fmaxf(u[i], -lim), lim);
  float silu_g = gv / (1.0f + expf(-gv));
  out[i] = fq2_round_bf16_d(silu_g * uv);
}

// Scatter-add src[m, d] into dst[idx[m], d] for m in 0..n_valid
extern "C" __global__ void fitq2_scatter_add_rows(const float* __restrict__ src, const int* __restrict__ idx,
                                                  float* __restrict__ dst, int n_valid, int d) {
  int m = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= n_valid || i >= d) return;
  atomicAdd(&dst[(size_t)idx[m] * d + i], src[(size_t)m * d + i]);
}

// Exact sparse attention batch:
// q[M, nh, hd] against window_kv[win_len, hd] + comp_cache[comp_len, hd] selected by topk[M, max_k]
// (window rows are included if their absolute index <= pos0 + m and >= pos0 + m + 1 - window_size).
// One block of 128 threads per (m, h).
// Fast warp-per-(m, h) sparse attention: ZERO __syncthreads(), float4 vectorized loads!
// Block: 128 threads = 4 warps -> 4 (m, h) pairs per block.
// Each lane owns 4 float4s = 16 floats of head_dim=512 (32 lanes * 16 = 512).
extern "C" __global__ void __launch_bounds__(128)
fitq2_attn_batch_f32(const float* __restrict__ q,
                     const float* __restrict__ win_kv, int win_cap,
                     const float* __restrict__ comp_kv, int comp_cap,
                     const int* __restrict__ topk, int max_k,
                     const float* __restrict__ sinks,
                     float* __restrict__ out,
                     int M, int nh, int hd, int pos0, int win_size, float scale) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int bh = blockIdx.x * 4 + warp;
  if (bh >= M * nh) return;
  const int m = bh / nh;
  const int h = bh - m * nh;
  const int t = pos0 + m;
  const float4* qh4 = reinterpret_cast<const float4*>(q + ((size_t)m * nh + h) * hd);
  float4* oh4 = reinterpret_cast<float4*>(out + ((size_t)m * nh + h) * hd);
  const int hd4 = hd >> 2;  // 128 float4s for hd=512
  float4 qv[4], acc[4];
  #pragma unroll
  for (int e = 0; e < 4; e++) {
    int idx = lane + e * 32;
    qv[e] = (idx < hd4) ? qh4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
    acc[e] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float mx = sinks[h];
  float den = 1.0f;

  // Window tokens: oldest .. current
  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start; pos <= t; pos++) {
    const float4* kv4 = reinterpret_cast<const float4*>(win_kv + (size_t)(pos % win_cap) * hd);
    float4 kv_r[4];
    float dot = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      kv_r[e] = (idx < hd4) ? __ldg(kv4 + idx) : make_float4(0.f, 0.f, 0.f, 0.f);
      dot += qv[e].x * kv_r[e].x + qv[e].y * kv_r[e].y + qv[e].z * kv_r[e].z + qv[e].w * kv_r[e].w;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    float sc = dot * scale;
    float nmx = fmaxf(mx, sc);
    float alpha = __expf(mx - nmx);
    float p = __expf(sc - nmx);
    den = den * alpha + p;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      acc[e].x = acc[e].x * alpha + p * kv_r[e].x;
      acc[e].y = acc[e].y * alpha + p * kv_r[e].y;
      acc[e].z = acc[e].z * alpha + p * kv_r[e].z;
      acc[e].w = acc[e].w * alpha + p * kv_r[e].w;
    }
    mx = nmx;
  }
  // Compressed top-k rows (if any)
  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    const int* tk = topk + (size_t)m * max_k;
    for (int ki = 0; ki < max_k; ki++) {
      int ci = __ldg(tk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const float4* kv4 = reinterpret_cast<const float4*>(comp_kv + (size_t)ci * hd);
      float4 kv_r[4];
      float dot = 0.0f;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int idx = lane + e * 32;
        kv_r[e] = (idx < hd4) ? __ldg(kv4 + idx) : make_float4(0.f, 0.f, 0.f, 0.f);
        dot += qv[e].x * kv_r[e].x + qv[e].y * kv_r[e].y + qv[e].z * kv_r[e].z + qv[e].w * kv_r[e].w;
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
      float sc = dot * scale;
      float nmx = fmaxf(mx, sc);
      float alpha = __expf(mx - nmx);
      float p = __expf(sc - nmx);
      den = den * alpha + p;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        acc[e].x = acc[e].x * alpha + p * kv_r[e].x;
        acc[e].y = acc[e].y * alpha + p * kv_r[e].y;
        acc[e].z = acc[e].z * alpha + p * kv_r[e].z;
        acc[e].w = acc[e].w * alpha + p * kv_r[e].w;
      }
      mx = nmx;
    }
  }
  float inv = 1.0f / den;
  #pragma unroll
  for (int e = 0; e < 4; e++) {
    int idx = lane + e * 32;
    if (idx < hd4) {
      oh4[idx] = make_float4(
          fq2_round_bf16_d(acc[e].x * inv),
          fq2_round_bf16_d(acc[e].y * inv),
          fq2_round_bf16_d(acc[e].z * inv),
          fq2_round_bf16_d(acc[e].w * inv));
    }
  }
}

// GPU indexer scoring: score[m, s] = sum_h max(0, q[m,h] . k[s]) * round_bf16(wts[m,h] * wscale)
// Grid: (ceil(end/32), M), Block: 32 (one thread per key s)
extern "C" __global__ void fitq2_indexer_score_f32(const float* __restrict__ q,
                                                   const float* __restrict__ k_cache,
                                                   const float* __restrict__ wts,
                                                   float* __restrict__ scores,
                                                   int M, int end, int nh, int id, float wscale) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  int m = blockIdx.y;
  if (m >= M || s >= end) return;
  const float* ks = k_cache + (size_t)s * id;
  float tot = 0.0f;
  for (int h = 0; h < nh; h++) {
    const float* qh = q + ((size_t)m * nh + h) * id;
    float d = 0.0f;
    for (int i = 0; i < id; i++) d += qh[i] * ks[i];
    if (d > 0.0f) {
      tot += d * fq2_round_bf16_d(wts[(size_t)m * nh + h] * wscale);
    }
  }
  scores[(size_t)m * end + s] = tot;
}

// Per-group wo_a matvec/GEMM helper is just gemm_f16 in a loop over o_groups=8.
// Engram gating: h[m, k, d] = round_bf16(h[m, k, d] + gate * value[m, d])
extern "C" __global__ void __launch_bounds__(256)
fitq2_engram_gate_f32(float* __restrict__ h, const float* __restrict__ kv,
                      const float* __restrict__ qk, int M, int hc, int d, float eps) {
  int mk = blockIdx.x;
  int m = mk / hc;
  int k = mk - m * hc;
  if (m >= M) return;
  float* hm = h + ((size_t)m * hc + k) * d;
  const float* km = kv + (size_t)m * ((hc + 1) * d) + (size_t)k * d;
  const float* vm = kv + (size_t)m * ((hc + 1) * d) + (size_t)(hc * d);
  const float* wqk = qk + (size_t)k * d;
  float sh_sum = 0.0f, sk_sum = 0.0f, dot = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float hv = hm[i], kvv = km[i];
    sh_sum += hv * hv;
    sk_sum += kvv * kvv;
    dot += hv * wqk[i] * kvv;
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sh_sum += __shfl_xor_sync(0xffffffffu, sh_sum, o);
    sk_sum += __shfl_xor_sync(0xffffffffu, sk_sum, o);
    dot += __shfl_xor_sync(0xffffffffu, dot, o);
  }
  __shared__ float s_h[8], s_k[8], s_d[8];
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) { s_h[warp] = sh_sum; s_k[warp] = sk_sum; s_d[warp] = dot; }
  __syncthreads();
  if (threadIdx.x == 0) {
    float th = 0.0f, tk = 0.0f, td = 0.0f;
    for (int w = 0; w < 8; w++) { th += s_h[w]; tk += s_k[w]; td += s_d[w]; }
    float rh = rsqrtf(th / (float)d + eps);
    float rk = rsqrtf(tk / (float)d + eps);
    float dt = td * rh * rk * rsqrtf((float)d);
    float mag = sqrtf(fmaxf(fabsf(dt), 1e-6f));
    float sgn = copysignf(mag, dt);
    s_d[0] = 1.0f / (1.0f + expf(-sgn));
  }
  __syncthreads();
  float g = s_d[0];
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    hm[i] = fq2_round_bf16_d(hm[i] + g * vm[i]);
  }
}

// Extract compacted row slices: dst[m, :] = src[m, 0..d] (for unpadding? not needed)
// Compress ratio mean-score pooling is trivial for ratio=2; done in one kernel:
extern "C" __global__ void fitq2_comp_pool_f32(const float* __restrict__ kv0, const float* __restrict__ kv1,
                                               const float* __restrict__ sc0, const float* __restrict__ sc1,
                                               float* __restrict__ out, int hd) {
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= hd) return;
  float s0 = sc0[j], s1 = sc1[j];
  float mx = fmaxf(s0, s1);
  float e0 = expf(s0 - mx), e1 = expf(s1 - mx);
  float v = (kv0[j] * e0 + kv1[j] * e1) / (e0 + e1);
  out[j] = fq2_round_bf16_d(v);
}

// Vectorized pack helper for gate_up + down quantized streams upload
extern "C" __global__ void fitq2_zero_f32(float* __restrict__ x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = 0.0f;
}

extern "C" __global__ void fitq2_zero_f64(double* __restrict__ x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = 0.0;
}

// Extract o[m, group_off .. group_off + group_d] (f32) -> dst[m, 0 .. group_d] (f16)
// Eliminates 8x PCIe dtoh/htod round-trips per layer for grouped wo_a.
extern "C" __global__ void fitq2_extract_group_f16(const float* __restrict__ src, __half* __restrict__ dst,
                                                   int M, int full_d, int group_off, int group_d) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = M * group_d;
  if (idx >= tot) return;
  int r = idx / group_d;
  int j = idx - r * group_d;
  dst[idx] = __float2half_rn(src[(size_t)r * full_d + group_off + j]);
}

// Insert src[m, 0 .. group_d] (f32) -> dst[m, group_off .. group_off + group_d] (f32)
extern "C" __global__ void fitq2_insert_group_f32(const float* __restrict__ src, float* __restrict__ dst,
                                                  int M, int full_d, int group_off, int group_d) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int tot = M * group_d;
  if (idx >= tot) return;
  int r = idx / group_d;
  int j = idx - r * group_d;
  dst[(size_t)r * full_d + group_off + j] = src[idx];
}

// Byte-swap helper for kernel6 big-endian repacked tiles streamed straight from CPU RAM
__device__ __forceinline__ uint32_t fq2_bswap(uint32_t x, int be_swap) {
  return be_swap ? __byte_perm(x, 0u, 0x0123u) : x;
}

// Fast single-pass GPU dequant of any of the 15 FITQ2 codes straight into FP16 [N, K].
// Used by cuBLAS gemm_f16 Tensor Cores for BOTH GPU-resident experts (M>=2) AND
// PCIe-streamed CPU-RAM overflow experts during prefill (be_swap=1).
// Grid: (N/16, K/16, 1), Block: 32 (one warp per 16x16 tile).
template <int CODE>
__global__ void fitq2_dequant_to_f16_kernel(const uint32_t* __restrict__ streams,
                                            const float* __restrict__ s_row,
                                            __half* __restrict__ out,
                                            float unit, float centre,
                                            int N, int K, int be_swap) {
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 10
                  : (CODE == 4) ? 12 : (CODE == 5) ? 14 : (CODE == 6) ? 16 : (CODE == 7) ? 20
                  : (CODE == 8) ? 24 : (CODE == 9) ? 28 : (CODE == 10) ? 32 : (CODE == 11) ? 36
                  : (CODE == 12) ? 40 : (CODE == 13) ? 44 : 48;
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3 || CODE == 4) ? 8 : 4;
  const int nt = blockIdx.x;
  const int kt = blockIdx.y;
  const int num_nt = N >> 4;
  const int lane = threadIdx.x;
  __shared__ uint32_t tw[W];
  const uint32_t* src = streams + ((size_t)kt * num_nt + nt) * W;
  if (lane < W) tw[lane] = fq2_bswap(__ldg(src + lane), be_swap);
  if (W > 32 && lane + 32 < W) tw[lane + 32] = fq2_bswap(__ldg(src + lane + 32), be_swap);
  __syncwarp();

  const int row0 = nt * 16;
  const int col0 = kt * 16;
  int idx1, nxt1, off1, idx2, nxt2, off2;
  uint32_t K0v1, K1v1, K0v2, K1v2;

  if (V == 16) {
    int t = lane >> 1;
    step_params<CODE>(t, idx1, nxt1, off1, K0v1, K1v1);
    uint32_t cw[4];
    decode_step4_words<CODE>(tw[idx1], tw[nxt1], off1, K0v1, K1v1, cw);
    int half = lane & 1;
    float sr = __ldg(s_row + row0 + t) * unit;
    __half* dst = out + (size_t)(row0 + t) * K + col0 + 8 * half;
    #pragma unroll
    for (int p = 0; p < 2; p++)
      #pragma unroll
      for (int e2 = 0; e2 < 4; e2++) {
        uint8_t q = (uint8_t)((cw[2 * half + p] >> (8 * e2)) & 0xFFu);
        dst[4 * p + e2] = __float2half_rn(((float)q - centre) * sr);
      }
  } else if (V == 8) {
    step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
    uint32_t cw[4];
    decode_step_words<CODE>(tw[idx1], tw[nxt1], off1, K0v1, K1v1, cw);
    int r = lane >> 1;
    int c0 = (lane & 1) * 8;
    float sr = __ldg(s_row + row0 + r) * unit;
    __half* dst = out + (size_t)(row0 + r) * K + col0 + c0;
    #pragma unroll
    for (int p = 0; p < 2; p++)
      #pragma unroll
      for (int e2 = 0; e2 < 4; e2++) {
        uint8_t q = (uint8_t)((cw[p] >> (8 * e2)) & 0xFFu);
        dst[4 * p + e2] = __float2half_rn(((float)q - centre) * sr);
      }
  } else {
    step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
    step_params<CODE>(lane + 32, idx2, nxt2, off2, K0v2, K1v2);
    auto dec_smem = [&](int idx, int nxt, int off, uint32_t k0, uint32_t k1, int t) -> uint32_t {
      uint32_t cw = decode_quad<CODE>(tw[idx], tw[nxt], off, k0, k1, 0);
      if (CODE < 8) return cw;
      constexpr int Wc = (CODE == 8) ? 16 : (CODE == 9) ? 12 : (CODE == 10) ? 16 : (CODE == 11) ? 20 : (CODE == 12) ? 16 : (CODE == 13) ? 12 : 16;
      constexpr int SC = (CODE == 12) ? 4 : (CODE == 13 || CODE == 14) ? 3 : 1;
      constexpr int DELTA = (CODE == 8) ? 8 : (CODE == 9) ? 4 : (CODE == 10) ? 4 : (CODE == 11) ? 4 : (CODE == 12) ? 7 : (CODE == 13) ? 4 : 4;
      uint32_t fw = fine_word<CODE>(tw + Wc, t);
      uint32_t r = 0;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        uint32_t qv = SC * ((cw >> (8 * e)) & 0xFFu) + DELTA * ((fw >> (8 * e)) & 0xFFu);
        r |= qv << (8 * e);
      }
      return r;
    };
    uint32_t c1 = dec_smem(idx1, nxt1, off1, K0v1, K1v1, lane);
    uint32_t c2 = dec_smem(idx2, nxt2, off2, K0v2, K1v2, lane + 32);
    int r1 = lane >> 2, c1_0 = (lane & 3) * 4;
    int r2 = (lane + 32) >> 2, c2_0 = ((lane + 32) & 3) * 4;
    float sr1 = __ldg(s_row + row0 + r1) * unit;
    float sr2 = __ldg(s_row + row0 + r2) * unit;
    __half* dst1 = out + (size_t)(row0 + r1) * K + col0 + c1_0;
    __half* dst2 = out + (size_t)(row0 + r2) * K + col0 + c2_0;
    #pragma unroll
    for (int e2 = 0; e2 < 4; e2++) {
      uint8_t q1 = (uint8_t)((c1 >> (8 * e2)) & 0xFFu);
      uint8_t q2 = (uint8_t)((c2 >> (8 * e2)) & 0xFFu);
      dst1[e2] = __float2half_rn(((float)q1 - centre) * sr1);
      dst2[e2] = __float2half_rn(((float)q2 - centre) * sr2);
    }
  }
}

template __global__ void fitq2_dequant_to_f16_kernel<0>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<1>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<2>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<3>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<4>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<5>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<6>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<7>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<8>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<9>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<10>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<11>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<12>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<13>(const uint32_t*, const float*, __half*, float, float, int, int, int);
template __global__ void fitq2_dequant_to_f16_kernel<14>(const uint32_t*, const float*, __half*, float, float, int, int, int);

// ---------------------------------------------------------------------------
// On-GPU Hyper-Connection kernels (eliminates 785 s CPU hc_ms & host copies!)
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(768)
fitq2_hc_mixes(const float* __restrict__ fn, const float* __restrict__ h,
               const float* __restrict__ scale, const float* __restrict__ base,
               float* __restrict__ out, int hcd, float eps, float hc_eps, int iters) {
  __shared__ float sh[32];
  __shared__ float mix[24];
  int t = blockIdx.x, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* x = h + (size_t)t * hcd;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < hcd; i += blockDim.x) ss += x[i] * x[i];
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) sh[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (int)(blockDim.x >> 5)) ? sh[lane] : 0.0f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    sh[0] = v;
  }
  __syncthreads();
  float r = rsqrtf(sh[0] / (float)hcd + eps);
  {
    const float* row = fn + (size_t)wid * hcd;
    float acc = 0.0f;
    for (int i = lane * 4; i < hcd; i += 128) {
      float4 wv = *reinterpret_cast<const float4*>(row + i);
      float4 xv = *reinterpret_cast<const float4*>(x + i);
      acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) mix[wid] = acc * r;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int hc = 4;
    float* o = out + (size_t)t * 24;
    for (int j = 0; j < hc; j++) o[j] = 1.0f / (1.0f + expf(-(mix[j] * scale[0] + base[j]))) + hc_eps;
    for (int j = 0; j < hc; j++) o[4 + j] = 2.0f / (1.0f + expf(-(mix[j + hc] * scale[1] + base[j + hc])));
    float c[16];
    for (int j = 0; j < 16; j++) c[j] = mix[j + 2 * hc] * scale[2] + base[j + 2 * hc];
    for (int j = 0; j < hc; j++) {
      float mx = -INFINITY;
      for (int k = 0; k < hc; k++) mx = fmaxf(mx, c[j * hc + k]);
      float s = 0.0f;
      for (int k = 0; k < hc; k++) { c[j * hc + k] = expf(c[j * hc + k] - mx); s += c[j * hc + k]; }
      for (int k = 0; k < hc; k++) c[j * hc + k] = c[j * hc + k] / s + hc_eps;
    }
    for (int k = 0; k < hc; k++) {
      float s = 0.0f;
      for (int j = 0; j < hc; j++) s += c[j * hc + k];
      for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps;
    }
    for (int it = 0; it < iters - 1; it++) {
      for (int j = 0; j < hc; j++) {
        float s = 0.0f;
        for (int k = 0; k < hc; k++) s += c[j * hc + k];
        for (int k = 0; k < hc; k++) c[j * hc + k] /= s + hc_eps;
      }
      for (int k = 0; k < hc; k++) {
        float s = 0.0f;
        for (int j = 0; j < hc; j++) s += c[j * hc + k];
        for (int j = 0; j < hc; j++) c[j * hc + k] /= s + hc_eps;
      }
    }
    for (int j = 0; j < 16; j++) o[8 + j] = c[j];
  }
}

extern "C" __global__ void fitq2_hc_pre(const float* __restrict__ h, const float* __restrict__ mixes,
                                        int moff, float* __restrict__ y, int d) {
  int t = blockIdx.x;
  const float* m = mixes + (size_t)t * 24 + moff;
  const float* ht = h + (size_t)t * 4 * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    y[(size_t)t * d + i] = fq2_round_bf16_d(
        m[0] * ht[i] + m[1] * ht[d + i] + m[2] * ht[2 * d + i] + m[3] * ht[3 * d + i]);
  }
}

extern "C" __global__ void fitq2_hc_post(float* __restrict__ h, const float* __restrict__ x,
                                         const float* __restrict__ mixes, int d) {
  int t = blockIdx.x;
  const float* m = mixes + (size_t)t * 24;
  float* ht = h + (size_t)t * 4 * d;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float r0 = ht[i], r1 = ht[d + i], r2 = ht[2 * d + i], r3 = ht[3 * d + i];
    float xv = x[(size_t)t * d + i];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      ht[k * d + i] = fq2_round_bf16_d(
          m[4 + k] * xv + m[8 + k] * r0 + m[8 + 4 + k] * r1 + m[8 + 8 + k] * r2 + m[8 + 12 + k] * r3);
    }
  }
}
