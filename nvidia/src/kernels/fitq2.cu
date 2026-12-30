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

// Fused pair decode for V=8 codes (fq1 CODE=2, fq1p5 CODE=4): ONE funnelshift for both quads!
template <int CODE>
__device__ __forceinline__ void decode_quad_pair(uint32_t w_idx, uint32_t w_nxt, int off,
                                                 uint32_t K0v, uint32_t K1v,
                                                 uint32_t& q1, uint32_t& q2) {
  uint32_t st = __funnelshift_l(w_nxt, w_idx, (unsigned)off);
  if (CODE == 2) {
    uint32_t A = st * K0v;
    q1 = A & 0x0F0F0F0Fu;
    q2 = (A >> 4) & 0x0F0F0F0Fu;
  } else {
    uint32_t A = st * K0v;
    uint32_t B = st * K1v;
    q1 = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    q2 = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
  }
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
  __shared__ float smem[WARPS][XTILES][16][8];
  const size_t stride_j = (size_t)num_ntiles * W;
  const uint32_t* tile_base[XTILES];
  #pragma unroll
  for (int s = 0; s < XTILES; s++) {
    tile_base[s] = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
  }
  float facc[XTILES][4];
  #pragma unroll
  for (int s = 0; s < XTILES; s++) facc[s][0] = facc[s][1] = facc[s][2] = facc[s][3] = 0.0f;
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
        tile_base[s] = tile_base[s] + stride_j;
      }
    }
    float sc = __ldg(scales + (size_t)g * num_kb + kb);
    #pragma unroll
    for (int s = 0; s < XTILES; s++)
      #pragma unroll
      for (int k = 0; k < 4; k++) facc[s][k] = fmaf(sc, (float)d[s][k], facc[s][k]);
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
    float sum = 0.0f;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++) sum += smem[w2][s][r][tok];
    float sr = __ldg(s_row + (size_t)e * srow_expert_stride + (size_t)(i + s) * 16 + r);
    out[((size_t)e * 8 + tok) * out_expert_stride + (size_t)(i + s) * 16 + r] =
        sr * unit * (sum - centre_eff * (float)centre_term[tok]);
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
  __shared__ float smem[WARPS][16][4];
  const size_t stride_j = (size_t)num_ntiles * W;
  uint32_t cur[2][2], nxtb[2][2];
  const uint32_t* tb[2];
  #pragma unroll
  for (int s = 0; s < 2; s++) {
    const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
    tb[s] = wp;
    if (V != 4) {
      cur[s][0] = __ldg(wp + idx1); cur[s][1] = __ldg(wp + nxt1);
      if (j0 + 1 < j0 + per) {
        nxtb[s][0] = __ldg(wp + stride_j + idx1); nxtb[s][1] = __ldg(wp + stride_j + nxt1);
      } else { nxtb[s][0] = cur[s][0]; nxtb[s][1] = cur[s][1]; }
    }
  }
  const uint32_t* ap = a32 + (size_t)j0 * 4;
  float my_acc[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  for (int kb = j0 >> 3; kb < (j0 + per) >> 3; kb++) {
    int acc[2][2] = {{0, 0}, {0, 0}};
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      if (V == 4) {
        int a_v4 = (int)__ldg(ap + (lane & 3));
        #pragma unroll
        for (int s = 0; s < 2; s++) {
          uint32_t q1 = decode_quad_s8<CODE>(tb[s], idx1, nxt1, off1, K0v1, K1v1, 0, lane);
          uint32_t q2 = decode_quad_s8<CODE>(tb[s], idx2, nxt2, off2, K0v2, K1v2, 0, lane + 32);
          acc[s][0] = __dp4a((int)q1, a_v4, acc[s][0]);
          acc[s][1] = __dp4a((int)q2, a_v4, acc[s][1]);
          tb[s] = tb[s] + stride_j;
        }
      } else {
        int half = lane & 1;
        int a0 = (int)__ldg(ap + 2 * half);
        int a1 = (int)__ldg(ap + 2 * half + 1);
        const int abs_kt = (kb << 3) + kt;
        #pragma unroll
        for (int s = 0; s < 2; s++) {
          uint32_t p0 = cur[s][0], p1 = cur[s][1];
          if (abs_kt + 2 < j0 + per) {
            const uint32_t* wp = wtiles + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                                 + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)(i + s) * W;
            p0 = __ldg(wp + idx1); p1 = __ldg(wp + nxt1);
          }
          uint32_t q1, q2;
          if (V == 16) {
            q1 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 2 * half);
            q2 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 2 * half + 1);
          } else {
            q1 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 0);
            q2 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 1);
          }
          acc[s][0] = __dp4a((int)q1, a0, acc[s][0]);
          acc[s][0] = __dp4a((int)q2, a1, acc[s][0]);
          cur[s][0] = nxtb[s][0]; cur[s][1] = nxtb[s][1];
          nxtb[s][0] = p0; nxtb[s][1] = p1;
        }
      }
      ap += 4;
    }
    float sck = __ldg(scales + kb);
    if (V == 4) {
      #pragma unroll
      for (int s = 0; s < 2; s++) {
        acc[s][0] += __shfl_xor_sync(0xffffffffu, acc[s][0], 1);
        acc[s][0] += __shfl_xor_sync(0xffffffffu, acc[s][0], 2);
        acc[s][1] += __shfl_xor_sync(0xffffffffu, acc[s][1], 1);
        acc[s][1] += __shfl_xor_sync(0xffffffffu, acc[s][1], 2);
        if ((lane & 3) == 0) {
          my_acc[s][0] = fmaf(sck, (float)acc[s][0], my_acc[s][0]);
          my_acc[s][1] = fmaf(sck, (float)acc[s][1], my_acc[s][1]);
        }
      }
    } else {
      #pragma unroll
      for (int s = 0; s < 2; s++) {
        acc[s][0] += __shfl_xor_sync(0xffffffffu, acc[s][0], 1);
        if ((lane & 1) == 0) my_acc[s][0] = fmaf(sck, (float)acc[s][0], my_acc[s][0]);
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
    float sum = 0.0f;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++)
      sum += (V == 4) ? smem[w2][r & 7][2 * s + ((r >> 3) & 1)] : smem[w2][r][s];
    float sr = __ldg(s_row + (size_t)e * srow_expert_stride + (size_t)(i + s) * 16 + r);
    out[(size_t)e * out_expert_stride + (size_t)(i + s) * 16 + r] =
        sr * unit * (sum - centre_eff * (float)centre_term[0]);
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

// opt14: Fast M=1 single-tile-per-block V=8 kernel (fq1 CODE=2, fq1p5 CODE=4) in FP32!
// On TU102 (FP64 is 1/32 of FP32), switching from double->float + 2x more blocks (288/320 on 68 SMs)
// + 16x less SMEM (256 B) + deleting serial lane==0 SMEM zeroing unlocks much higher HBM bandwidth.
template <int CODE, int WARPS, int BE = 0>
__device__ __forceinline__ void
fitq2_m1_fast_v8_kernel(const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
                        const uint32_t* __restrict__ a32, const float* __restrict__ scales,
                        const double* __restrict__ centre_term, float unit, float centre,
                        int N, int K, size_t streams_expert_stride, size_t srow_expert_stride,
                        size_t out_expert_stride, float* __restrict__ out) {
  constexpr int W = (CODE == 2) ? 8 : (CODE == 3) ? 10 : 12;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x;
  const int e = blockIdx.y;
  const int num_ntiles = N >> 4;
  const int ntg = K >> 4;
  const uint32_t* wtiles = streams + (size_t)e * streams_expert_stride;
  const int num_kb = K >> 7;
  const int kb0 = (warp * num_kb) / WARPS;
  const int kb1 = ((warp + 1) * num_kb) / WARPS;
  const int j0 = kb0 << 3;
  const int j1 = kb1 << 3;
  const int row = lane >> 1;
  const int half = lane & 1;
  int idx1, nxt1, off1;
  uint32_t K0v1, K1v1;
  step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
  auto ldw = [&](const uint32_t* p) -> uint32_t {
    uint32_t v = __ldg(p);
    return BE ? __byte_perm(v, 0u, 0x0123u) : v;
  };
  __shared__ float smem[WARPS][16];
  const size_t stride_j = (size_t)num_ntiles * W;
  const uint32_t* wp0 = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)i * W;
  uint32_t c0 = ldw(wp0 + idx1);
  uint32_t c1 = ldw(wp0 + nxt1);
  uint32_t n0 = c0, n1 = c1;
  if (j0 + 1 < j1) {
    n0 = ldw(wp0 + stride_j + idx1);
    n1 = ldw(wp0 + stride_j + nxt1);
  }
  const uint32_t* ap = a32 + (size_t)j0 * 4;
  float my_acc = 0.0f;
  for (int kb = kb0; kb < kb1; kb++) {
    int acc = 0;
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      const int abs_kt = (kb << 3) + kt;
      uint32_t p0 = c0, p1 = c1;
      if (abs_kt + 2 < j1) {
        const uint32_t* wp = wtiles + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                             + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)i * W;
        p0 = ldw(wp + idx1);
        p1 = ldw(wp + nxt1);
      }
      uint32_t q1, q2;
      decode_quad_pair<CODE>(c0, c1, off1, K0v1, K1v1, q1, q2);
      acc = __dp4a((int)q1, (int)__ldg(ap + 2 * half), acc);
      acc = __dp4a((int)q2, (int)__ldg(ap + 2 * half + 1), acc);
      c0 = n0; c1 = n1;
      n0 = p0; n1 = p1;
      ap += 4;
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    if (half == 0) my_acc = fmaf(__ldg(scales + kb), (float)acc, my_acc);
  }
  if (half == 0) smem[warp][row] = my_acc;
  __syncthreads();
  if (threadIdx.x < 16) {
    int r = threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++) sum += smem[w2][r];
    float sr = __ldg(s_row + (size_t)e * srow_expert_stride + (size_t)i * 16 + r);
    out[(size_t)e * out_expert_stride + (size_t)i * 16 + r] =
        sr * unit * (sum - centre * (float)centre_term[0]);
  }
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_m1_fast_fq1(const uint32_t* s, const float* sr, const uint32_t* a, const float* sc, const double* ct,
                  float u, float c, int N, int K, size_t ss, size_t srs, size_t os, float* o) {
  fitq2_m1_fast_v8_kernel<2, 4, 0>(s, sr, a, sc, ct, u, c, N, K, ss, srs, os, o);
}
extern "C" __global__ void __launch_bounds__(128)
fitq2_m1_fast_fq1p5(const uint32_t* s, const float* sr, const uint32_t* a, const float* sc, const double* ct,
                    float u, float c, int N, int K, size_t ss, size_t srs, size_t os, float* o) {
  fitq2_m1_fast_v8_kernel<4, 4, 0>(s, sr, a, sc, ct, u, c, N, K, ss, srs, os, o);
}
extern "C" __global__ void __launch_bounds__(128)
fitq2_m1_fast_fq1_be(const uint32_t* s, const float* sr, const uint32_t* a, const float* sc, const double* ct,
                     float u, float c, int N, int K, size_t ss, size_t srs, size_t os, float* o) {
  fitq2_m1_fast_v8_kernel<2, 4, 1>(s, sr, a, sc, ct, u, c, N, K, ss, srs, os, o);
}
extern "C" __global__ void __launch_bounds__(128)
fitq2_m1_fast_fq1p5_be(const uint32_t* s, const float* sr, const uint32_t* a, const float* sc, const double* ct,
                       float u, float c, int N, int K, size_t ss, size_t srs, size_t os, float* o) {
  fitq2_m1_fast_v8_kernel<4, 4, 1>(s, sr, a, sc, ct, u, c, N, K, ss, srs, os, o);
}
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

extern "C" __global__ void __launch_bounds__(256)
fitq2_rmsnorm_rows(const float* __restrict__ x, const float* __restrict__ w,
                   float* __restrict__ out, int rows, int d, float eps, int bf16_round) {
  int r = blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * d;
  float* yr = out + (size_t)r * d;
  float s = 0.0f;
  if ((d & 3) == 0 && (((uintptr_t)xr | (uintptr_t)yr | (uintptr_t)w) & 15) == 0) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    int d4 = d >> 2;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
      float4 v = x4[i];
      s = fmaf(v.x, v.x, s); s = fmaf(v.y, v.y, s);
      s = fmaf(v.z, v.z, s); s = fmaf(v.w, v.w, s);
    }
  } else {
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
      float v = xr[i];
      s = fmaf(v, v, s);
    }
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
  if ((d & 3) == 0 && (((uintptr_t)xr | (uintptr_t)yr | (uintptr_t)w) & 15) == 0) {
    const float4* x4 = reinterpret_cast<const float4*>(xr);
    const float4* w4 = reinterpret_cast<const float4*>(w);
    float4* y4 = reinterpret_cast<float4*>(yr);
    int d4 = d >> 2;
    for (int i = threadIdx.x; i < d4; i += blockDim.x) {
      float4 xv = x4[i];
      float4 wv = __ldg(w4 + i);
      float4 ov;
      ov.x = xv.x * inv * wv.x;
      ov.y = xv.y * inv * wv.y;
      ov.z = xv.z * inv * wv.z;
      ov.w = xv.w * inv * wv.w;
      if (bf16_round) {
        ov.x = fq2_round_bf16_d(ov.x); ov.y = fq2_round_bf16_d(ov.y);
        ov.z = fq2_round_bf16_d(ov.z); ov.w = fq2_round_bf16_d(ov.w);
      }
      y4[i] = ov;
    }
  } else {
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
      float v = xr[i] * inv * __ldg(w + i);
      yr[i] = bf16_round ? fq2_round_bf16_d(v) : v;
    }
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

// opt31: 0-barrier, 0-SMEM, 100%-register float4 __shfl_xor_sync block-128 Walsh-Hadamard!
__device__ __forceinline__ float4 had128_warp_f4(float4 v) {
  // Bits 0, 1 intra-thread
  float t0 = v.x + v.y, t1 = v.x - v.y, t2 = v.z + v.w, t3 = v.z - v.w;
  v.x = t0 + t2; v.y = t1 + t3; v.z = t0 - t2; v.w = t1 - t3;
  // Bits 2..6 (lane xor 1, 2, 4, 8, 16)
  const int lane = threadIdx.x & 31;
  #pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
    float ox = __shfl_xor_sync(0xffffffffu, v.x, m);
    float oy = __shfl_xor_sync(0xffffffffu, v.y, m);
    float oz = __shfl_xor_sync(0xffffffffu, v.z, m);
    float ow = __shfl_xor_sync(0xffffffffu, v.w, m);
    bool hi = (lane & m) != 0;
    v.x = hi ? (ox - v.x) : (v.x + ox);
    v.y = hi ? (oy - v.y) : (v.y + oy);
    v.z = hi ? (oz - v.z) : (v.z + oz);
    v.w = hi ? (ow - v.w) : (v.w + ow);
  }
  return v;
}

// Block-128 Walsh-Hadamard + sign multiply + zero-padding tail (pad_cols >= cols)
// sign_first == 1: y = H(s * x)  (input rotation U = H diag(s_in))
// sign_first == 0: y = s * H(x)  (output unrotation V^T = diag(s_out) H)
// Launched with block=32 (1 warp per 128-elem block, zero SMEM, zero __syncthreads()!)
extern "C" __global__ void __launch_bounds__(32)
fitq2_had128_sign_pad(const float* __restrict__ x, const float* __restrict__ signs,
                      float* __restrict__ y, int rows, int cols, int pad_cols, int sign_first) {
  int nb_in = cols >> 7;
  int nb_out = pad_cols >> 7;
  int r = blockIdx.x / nb_out;
  int b = blockIdx.x - r * nb_out;
  if (r >= rows) return;
  int lane = threadIdx.x & 31;
  float4* yp = reinterpret_cast<float4*>(y + (size_t)r * pad_cols + (size_t)b * 128);
  if (b >= nb_in) {
    yp[lane] = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }
  int off4 = b * 32 + lane;
  float4 v = reinterpret_cast<const float4*>(x + (size_t)r * cols)[off4];
  float4 s = __ldg(reinterpret_cast<const float4*>(signs) + off4);
  if (sign_first) { v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w; }
  v = had128_warp_f4(v);
  const float inv = 0.08838834764831845f;  // 1 / sqrt(128)
  v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
  if (!sign_first) { v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w; }
  yp[lane] = v;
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
// Fast shared-KV 2-heads-per-warp sparse attention: ZERO __syncthreads(), float4 vectorized loads!
// Block: 128 threads = 4 warps -> 4 (m, h_pair) pairs per block.
// Each warp loads every win_kv / comp_kv row ONCE and updates 2 heads (2x less KV bandwidth & __ldg!).
// Each lane owns 4 float4s = 16 floats of head_dim=512 (32 lanes * 16 = 512).
__device__ __forceinline__ float4 load_kv_f16_as_f4(const __half* __restrict__ row, int idx, int hd4) {
  if (idx >= hd4) return make_float4(0.f, 0.f, 0.f, 0.f);
  uint2 pk = __ldg(reinterpret_cast<const uint2*>(row) + idx);
  __half2 h0 = *reinterpret_cast<const __half2*>(&pk.x);
  __half2 h1 = *reinterpret_cast<const __half2*>(&pk.y);
  float2 f0 = __half22float2(h0);
  float2 f1 = __half22float2(h1);
  return make_float4(f0.x, f0.y, f1.x, f1.y);
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_attn_batch_f32(const float* __restrict__ q,
                     const __half* __restrict__ win_kv, int win_cap,
                     const __half* __restrict__ comp_kv, int comp_cap,
                     const int* __restrict__ topk, int max_k,
                     const float* __restrict__ sinks,
                     float* __restrict__ out,
                     int M, int nh, int hd, int pos0, int win_size, float scale) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nh_pairs = (nh + 1) >> 1;
  const int bp = blockIdx.x * 4 + warp;
  if (bp >= M * nh_pairs) return;
  const int m = bp / nh_pairs;
  const int h0 = (bp - m * nh_pairs) * 2;
  const int h1 = h0 + 1;
  const bool has_h1 = (h1 < nh);
  const int t = pos0 + m;
  const int hd4 = hd >> 2;  // 128 float4s for hd=512

  const float4* qh0 = reinterpret_cast<const float4*>(q + ((size_t)m * nh + h0) * hd);
  const float4* qh1 = has_h1 ? reinterpret_cast<const float4*>(q + ((size_t)m * nh + h1) * hd) : nullptr;
  float4* oh0 = reinterpret_cast<float4*>(out + ((size_t)m * nh + h0) * hd);
  float4* oh1 = has_h1 ? reinterpret_cast<float4*>(out + ((size_t)m * nh + h1) * hd) : nullptr;

  float4 q0[4], q1[4], a0[4], a1[4];
  #pragma unroll
  for (int e = 0; e < 4; e++) {
    int idx = lane + e * 32;
    q0[e] = (idx < hd4) ? qh0[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
    q1[e] = (has_h1 && idx < hd4) ? qh1[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
    a0[e] = make_float4(0.f, 0.f, 0.f, 0.f);
    a1[e] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float mx0 = sinks[h0], den0 = 1.0f;
  float mx1 = has_h1 ? sinks[h1] : -1e30f, den1 = 1.0f;

  // Window tokens: oldest .. current
  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start; pos <= t; pos++) {
    const __half* kv_row = win_kv + (size_t)(pos % win_cap) * hd;
    float4 kv_r[4];
    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
      d0 += q0[e].x * kv_r[e].x + q0[e].y * kv_r[e].y + q0[e].z * kv_r[e].z + q0[e].w * kv_r[e].w;
      if (has_h1) {
        d1 += q1[e].x * kv_r[e].x + q1[e].y * kv_r[e].y + q1[e].z * kv_r[e].z + q1[e].w * kv_r[e].w;
      }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, o);
      if (has_h1) d1 += __shfl_xor_sync(0xffffffffu, d1, o);
    }
    float sc0 = d0 * scale;
    float nm0 = fmaxf(mx0, sc0);
    float al0 = __expf(mx0 - nm0);
    float p0 = __expf(sc0 - nm0);
    den0 = den0 * al0 + p0;
    mx0 = nm0;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      a0[e].x = a0[e].x * al0 + p0 * kv_r[e].x;
      a0[e].y = a0[e].y * al0 + p0 * kv_r[e].y;
      a0[e].z = a0[e].z * al0 + p0 * kv_r[e].z;
      a0[e].w = a0[e].w * al0 + p0 * kv_r[e].w;
    }
    if (has_h1) {
      float sc1 = d1 * scale;
      float nm1 = fmaxf(mx1, sc1);
      float al1 = __expf(mx1 - nm1);
      float p1 = __expf(sc1 - nm1);
      den1 = den1 * al1 + p1;
      mx1 = nm1;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        a1[e].x = a1[e].x * al1 + p1 * kv_r[e].x;
        a1[e].y = a1[e].y * al1 + p1 * kv_r[e].y;
        a1[e].z = a1[e].z * al1 + p1 * kv_r[e].z;
        a1[e].w = a1[e].w * al1 + p1 * kv_r[e].w;
      }
    }
  }
  // Compressed top-k rows (if any)
  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    const int* tk = topk + (size_t)m * max_k;
    for (int ki = 0; ki < max_k; ki++) {
      int ci = __ldg(tk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const __half* kv_row = comp_kv + (size_t)ci * hd;
      float4 kv_r[4];
      float d0 = 0.0f, d1 = 0.0f;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int idx = lane + e * 32;
        kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
        d0 += q0[e].x * kv_r[e].x + q0[e].y * kv_r[e].y + q0[e].z * kv_r[e].z + q0[e].w * kv_r[e].w;
        if (has_h1) {
          d1 += q1[e].x * kv_r[e].x + q1[e].y * kv_r[e].y + q1[e].z * kv_r[e].z + q1[e].w * kv_r[e].w;
        }
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        if (has_h1) d1 += __shfl_xor_sync(0xffffffffu, d1, o);
      }
      float sc0 = d0 * scale;
      float nm0 = fmaxf(mx0, sc0);
      float al0 = __expf(mx0 - nm0);
      float p0 = __expf(sc0 - nm0);
      den0 = den0 * al0 + p0;
      mx0 = nm0;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        a0[e].x = a0[e].x * al0 + p0 * kv_r[e].x;
        a0[e].y = a0[e].y * al0 + p0 * kv_r[e].y;
        a0[e].z = a0[e].z * al0 + p0 * kv_r[e].z;
        a0[e].w = a0[e].w * al0 + p0 * kv_r[e].w;
      }
      if (has_h1) {
        float sc1 = d1 * scale;
        float nm1 = fmaxf(mx1, sc1);
        float al1 = __expf(mx1 - nm1);
        float p1 = __expf(sc1 - nm1);
        den1 = den1 * al1 + p1;
        mx1 = nm1;
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          a1[e].x = a1[e].x * al1 + p1 * kv_r[e].x;
          a1[e].y = a1[e].y * al1 + p1 * kv_r[e].y;
          a1[e].z = a1[e].z * al1 + p1 * kv_r[e].z;
          a1[e].w = a1[e].w * al1 + p1 * kv_r[e].w;
        }
      }
    }
  }
  float inv0 = 1.0f / den0;
  float inv1 = 1.0f / den1;
  #pragma unroll
  for (int e = 0; e < 4; e++) {
    int idx = lane + e * 32;
    if (idx < hd4) {
      oh0[idx] = make_float4(
          fq2_round_bf16_d(a0[e].x * inv0), fq2_round_bf16_d(a0[e].y * inv0),
          fq2_round_bf16_d(a0[e].z * inv0), fq2_round_bf16_d(a0[e].w * inv0));
      if (has_h1) {
        oh1[idx] = make_float4(
            fq2_round_bf16_d(a1[e].x * inv1), fq2_round_bf16_d(a1[e].y * inv1),
            fq2_round_bf16_d(a1[e].z * inv1), fq2_round_bf16_d(a1[e].w * inv1));
      }
    }
  }
}

// Fast coalesced warp-per-key float4 GPU indexer scoring!
// score[m, s] = sum_h max(0, q[m,h] . k[s]) * round_bf16(wts[m,h] * wscale)
// Grid: (ceil(end/4), M), Block: 128 (4 warps = 4 keys s per block)
// For id=128: each lane holds exactly 1 float4 of k_cache[s] in registers (coalesced 512B read!).
extern "C" __global__ void __launch_bounds__(128)
fitq2_indexer_score_f32(const float* __restrict__ q,
                        const float* __restrict__ k_cache,
                        const float* __restrict__ wts,
                        float* __restrict__ scores,
                        int M, int end, int nh, int id, float wscale) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int s = blockIdx.x * 4 + warp;
  const int m = blockIdx.y;
  if (m >= M || s >= end) return;
  const int id4 = id >> 2;
  const float4* k4 = reinterpret_cast<const float4*>(k_cache + (size_t)s * id);
  const float4 kv = (lane < id4) ? __ldg(k4 + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
  const float4* qm4 = reinterpret_cast<const float4*>(q + (size_t)m * nh * id);
  const float* wm = wts + (size_t)m * nh;
  float tot = 0.0f;
  if (id == 128) {
    for (int h = 0; h < nh; h++) {
      float4 qv = __ldg(qm4 + h * 32 + lane);
      float d = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      if (lane == 0 && d > 0.0f) {
        tot += d * fq2_round_bf16_d(wm[h] * wscale);
      }
    }
  } else {
    for (int h = 0; h < nh; h++) {
      float d = 0.0f;
      const float4* qh4 = qm4 + h * id4;
      for (int i = lane; i < id4; i += 32) {
        float4 qv = __ldg(qh4 + i);
        float4 kv2 = __ldg(k4 + i);
        d += qv.x * kv2.x + qv.y * kv2.y + qv.z * kv2.z + qv.w * kv2.w;
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      if (lane == 0 && d > 0.0f) {
        tot += d * fq2_round_bf16_d(wm[h] * wscale);
      }
    }
  }
  if (lane == 0) {
    scores[(size_t)m * end + s] = tot;
  }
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
// Grid: (ceil((N/16)/8), K/16, 1), Block: 256 (8 warps = 8 16x16 tiles per block, 100% SM occupancy on sm_75!).
template <int CODE>
__global__ void __launch_bounds__(256)
fitq2_dequant_to_f16_kernel(const uint32_t* __restrict__ streams,
                                            const float* __restrict__ s_row,
                                            __half* __restrict__ out,
                                            float unit, float centre,
                                            int N, int K, int be_swap) {
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 10
                  : (CODE == 4) ? 12 : (CODE == 5) ? 14 : (CODE == 6) ? 16 : (CODE == 7) ? 20
                  : (CODE == 8) ? 24 : (CODE == 9) ? 28 : (CODE == 10) ? 32 : (CODE == 11) ? 36
                  : (CODE == 12) ? 40 : (CODE == 13) ? 44 : 48;
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3 || CODE == 4) ? 8 : 4;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nt = blockIdx.x * 8 + warp;
  const int kt = blockIdx.y;
  const int num_nt = N >> 4;
  if (nt >= num_nt) return;
  __shared__ uint32_t tw_all[8][W];
  uint32_t* tw = tw_all[warp];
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
    uint4 pk;
    __half2* h2 = reinterpret_cast<__half2*>(&pk);
    #pragma unroll
    for (int p = 0; p < 2; p++) {
      float q0 = (float)((uint8_t)(cw[p] & 0xFFu)) - centre;
      float q1 = (float)((uint8_t)((cw[p] >> 8) & 0xFFu)) - centre;
      float q2 = (float)((uint8_t)((cw[p] >> 16) & 0xFFu)) - centre;
      float q3 = (float)((uint8_t)((cw[p] >> 24) & 0xFFu)) - centre;
      h2[2 * p]     = __floats2half2_rn(q0 * sr, q1 * sr);
      h2[2 * p + 1] = __floats2half2_rn(q2 * sr, q3 * sr);
    }
    *reinterpret_cast<uint4*>(out + (size_t)(row0 + r) * K + col0 + c0) = pk;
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

extern "C" __global__ void __launch_bounds__(256)
fitq2_hc_pre(const float* __restrict__ h, const float* __restrict__ mixes,
             int moff, float* __restrict__ y, int d) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int t = blockIdx.y;
  if (i >= d) return;
  const float* m = mixes + (size_t)t * 24 + moff;
  const float* ht = h + (size_t)t * 4 * d;
  y[(size_t)t * d + i] = fq2_round_bf16_d(
      m[0] * ht[i] + m[1] * ht[d + i] + m[2] * ht[2 * d + i] + m[3] * ht[3 * d + i]);
}

extern "C" __global__ void __launch_bounds__(256)
fitq2_hc_post(float* __restrict__ h, const float* __restrict__ x,
              const float* __restrict__ mixes, int d) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int t = blockIdx.y;
  if (i >= d) return;
  const float* m = mixes + (size_t)t * 24;
  float* ht = h + (size_t)t * 4 * d;
  float r0 = ht[i], r1 = ht[d + i], r2 = ht[2 * d + i], r3 = ht[3 * d + i];
  float xv = x[(size_t)t * d + i];
  #pragma unroll
  for (int k = 0; k < 4; k++) {
    ht[k * d + i] = fq2_round_bf16_d(
        m[4 + k] * xv + m[8 + k] * r0 + m[8 + 4 + k] * r1 + m[8 + 8 + k] * r2 + m[8 + 12 + k] * r3);
  }
}

// Fast bandwidth-bound 128-bit vectorized FP16-weight x FP32-act GEMV for decode (M=1).
// Grid: (ceil(out/4), 1, 1), Block: 128 (4 warps = 4 output rows per block).
// Uses uint4 (8 halfs = 128b) loads when inp % 8 == 0 to saturate Turing HBM (~500+ GB/s).
extern "C" __global__ void __launch_bounds__(128)
fitq2_gemv_f16(const __half* __restrict__ w,
               const float* __restrict__ x,
               float* __restrict__ y,
               int out, int inp) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= out) return;
  float acc = 0.0f;
  if ((inp & 7) == 0) {
    const uint4* w8 = reinterpret_cast<const uint4*>(w + (size_t)row * inp);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int n8 = inp >> 3;
    for (int i = lane; i < n8; i += 32) {
      uint4 pk = __ldg(w8 + i);
      const __half2* h2 = reinterpret_cast<const __half2*>(&pk);
      float4 xv0 = __ldg(x4 + i * 2);
      float4 xv1 = __ldg(x4 + i * 2 + 1);
      float2 wf0 = __half22float2(h2[0]);
      float2 wf1 = __half22float2(h2[1]);
      float2 wf2 = __half22float2(h2[2]);
      float2 wf3 = __half22float2(h2[3]);
      acc = fmaf(wf0.x, xv0.x, acc); acc = fmaf(wf0.y, xv0.y, acc);
      acc = fmaf(wf1.x, xv0.z, acc); acc = fmaf(wf1.y, xv0.w, acc);
      acc = fmaf(wf2.x, xv1.x, acc); acc = fmaf(wf2.y, xv1.y, acc);
      acc = fmaf(wf3.x, xv1.z, acc); acc = fmaf(wf3.y, xv1.w, acc);
    }
  } else {
    const __half2* wr2 = reinterpret_cast<const __half2*>(w + (size_t)row * inp);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    const int inp2 = inp >> 1;
    for (int i = lane; i < inp2; i += 32) {
      float2 wf = __half22float2(__ldg(wr2 + i));
      float2 xv = __ldg(x2 + i);
      acc = fmaf(wf.x, xv.x, acc); acc = fmaf(wf.y, xv.y, acc);
    }
    if ((inp & 1) && lane == 0) {
      acc += __half2float(__ldg(w + (size_t)row * inp + inp - 1)) * __ldg(x + inp - 1);
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) y[row] = acc;
}

// Fast decode (M=1) sparse attention: 1 BLOCK per head (nh blocks -> saturates ALL 68 SMs on 2080 Ti!).
// 4 warps cooperate to split the window + top-k keys in parallel, then merge online softmax in SMEM!
extern "C" __global__ void __launch_bounds__(128)
fitq2_attn_m1_f32(const float* __restrict__ q,
                  const __half* __restrict__ win_kv, int win_cap,
                  const __half* __restrict__ comp_kv, int comp_cap,
                  const int* __restrict__ topk, int max_k,
                  const float* __restrict__ sinks,
                  float* __restrict__ out,
                  int nh, int hd, int t, int win_size, float scale) {
  const int h = blockIdx.x;
  if (h >= nh) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hd4 = hd >> 2;
  const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)h * hd);
  float4 qv[4], acc[4];
  #pragma unroll
  for (int e = 0; e < 4; e++) {
    int idx = lane + e * 32;
    qv[e] = (idx < hd4) ? qh4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
    acc[e] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float mx = -1e30f;
  float den = 0.0f;

  // Stride window keys across 4 warps
  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start + warp; pos <= t; pos += 4) {
    const __half* kv_row = win_kv + (size_t)(pos % win_cap) * hd;
    float4 kv_r[4];
    float dot = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
      dot = fmaf(qv[e].x, kv_r[e].x, dot); dot = fmaf(qv[e].y, kv_r[e].y, dot);
      dot = fmaf(qv[e].z, kv_r[e].z, dot); dot = fmaf(qv[e].w, kv_r[e].w, dot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    float sc = dot * scale;
    float nm = fmaxf(mx, sc);
    float al = (den > 0.f) ? __expf(mx - nm) : 0.f;
    float p = __expf(sc - nm);
    den = den * al + p;
    mx = nm;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      acc[e].x = acc[e].x * al + p * kv_r[e].x;
      acc[e].y = acc[e].y * al + p * kv_r[e].y;
      acc[e].z = acc[e].z * al + p * kv_r[e].z;
      acc[e].w = acc[e].w * al + p * kv_r[e].w;
    }
  }
  // Stride compressed top-k keys across 4 warps
  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    for (int ki = warp; ki < max_k; ki += 4) {
      int ci = __ldg(topk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const __half* kv_row = comp_kv + (size_t)ci * hd;
      float4 kv_r[4];
      float dot = 0.0f;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int idx = lane + e * 32;
        kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
        dot = fmaf(qv[e].x, kv_r[e].x, dot); dot = fmaf(qv[e].y, kv_r[e].y, dot);
        dot = fmaf(qv[e].z, kv_r[e].z, dot); dot = fmaf(qv[e].w, kv_r[e].w, dot);
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
      float sc = dot * scale;
      float nm = fmaxf(mx, sc);
      float al = (den > 0.f) ? __expf(mx - nm) : 0.f;
      float p = __expf(sc - nm);
      den = den * al + p;
      mx = nm;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        acc[e].x = acc[e].x * al + p * kv_r[e].x;
        acc[e].y = acc[e].y * al + p * kv_r[e].y;
        acc[e].z = acc[e].z * al + p * kv_r[e].z;
        acc[e].w = acc[e].w * al + p * kv_r[e].w;
      }
    }
  }
  // Merge 4 warps + attention sink in shared memory
  __shared__ float s_mx[4];
  __shared__ float s_den[4];
  __shared__ float4 s_acc[4][128];
  if (lane == 0) { s_mx[warp] = mx; s_den[warp] = den; }
  #pragma unroll
  for (int e = 0; e < 4; e++) s_acc[warp][lane + e * 32] = acc[e];
  __syncthreads();
  if (warp == 0) {
    float gmx = sinks[h];
    for (int w = 0; w < 4; w++) if (s_den[w] > 0.f) gmx = fmaxf(gmx, s_mx[w]);
    float gden = __expf(sinks[h] - gmx);
    float w_sc[4];
    for (int w = 0; w < 4; w++) {
      w_sc[w] = (s_den[w] > 0.f) ? __expf(s_mx[w] - gmx) : 0.f;
      gden += s_den[w] * w_sc[w];
    }
    float inv = 1.0f / gden;
    float4* oh4 = reinterpret_cast<float4*>(out + (size_t)h * hd);
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      if (idx < hd4) {
        float x = 0.f, y = 0.f, z = 0.f, ww = 0.f;
        for (int w = 0; w < 4; w++) {
          float4 v = s_acc[w][idx];
          x = fmaf(v.x, w_sc[w], x); y = fmaf(v.y, w_sc[w], y);
          z = fmaf(v.z, w_sc[w], z); ww = fmaf(v.w, w_sc[w], ww);
        }
        oh4[idx] = make_float4(
            fq2_round_bf16_d(x * inv), fq2_round_bf16_d(y * inv),
            fq2_round_bf16_d(z * inv), fq2_round_bf16_d(ww * inv));
      }
    }
  }
}


// Fast warp-per-group-128 activation quantizer (float32 -> int8 + f32 scale) for __dp4a dense GEMV.
// Grid: (inp/128, rows, 1), Block: 32. Supports strided input (e.g. grouped wo_a) -> contiguous x_q.
extern "C" __global__ void __launch_bounds__(32)
fitq2_quant_x_i8(const float* __restrict__ x,
                 signed char* __restrict__ x_q,
                 float* __restrict__ x_s,
                 int inp, int n_groups, int x_stride) {
  const int g = blockIdx.x;
  const int r = blockIdx.y;
  const int lane = threadIdx.x;
  const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)r * x_stride + (size_t)g * 128);
  float4 v = __ldg(x4 + lane);
  float mx = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float s = (mx > 0.0f) ? (mx / 127.0f) : 1.0f;
  float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
  if (lane == 0) x_s[(size_t)r * n_groups + g] = s;
  signed char* q = x_q + (size_t)r * inp + (size_t)g * 128 + lane * 4;
  q[0] = (signed char)__float2int_rn(v.x * inv);
  q[1] = (signed char)__float2int_rn(v.y * inv);
  q[2] = (signed char)__float2int_rn(v.z * inv);
  q[3] = (signed char)__float2int_rn(v.w * inv);
}

// Fast batched __dp4a INT8 x INT8 dense GEMV with per-group-128 FP16 weight scales (rows = 1..8).
// Uses 128-bit uint4 coalesced loads (4x MLP, 4 groups = 512B per warp iter, 8 lanes per 128-elem group!)
// and accumulates 4 __dp4a instructions in int32 before ONE scale multiply -> approaches HBM peak!
// Supports strided output (y_stride) for grouped wo_a.
// Grid: (ceil(out/4), 1, 1), Block: 128 (4 warps = 4 output rows per block).
extern "C" __global__ void __launch_bounds__(128)
fitq2_gemv_i8_dp4a(const signed char* __restrict__ w,
                   const __half* __restrict__ w_scale,
                   const signed char* __restrict__ x_q,
                   const float* __restrict__ x_s,
                   float* __restrict__ y,
                   int out, int inp, int rows, int n_groups, int y_stride) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= out) return;
  const uint4* w16 = reinterpret_cast<const uint4*>(w + (size_t)row * inp);
  const __half* ws_row = w_scale + (size_t)row * n_groups;
  const int grp_off = lane >> 3;  // 0..3
  const int sub = lane & 7;       // 0..7 (8 * 16B = 128B group)
  const int n16 = inp >> 4;       // n_groups * 8

  if (rows == 1) {
    const uint4* x16 = reinterpret_cast<const uint4*>(x_q);
    float acc = 0.0f;
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 wi = __ldg(w16 + idx);
      uint4 xi = __ldg(x16 + idx);
      int dot = __dp4a((int)wi.x, (int)xi.x, 0);
      dot = __dp4a((int)wi.y, (int)xi.y, dot);
      dot = __dp4a((int)wi.z, (int)xi.z, dot);
      dot = __dp4a((int)wi.w, (int)xi.w, dot);
      float sc = __half2float(__ldg(ws_row + g)) * __ldg(x_s + g);
      acc = fmaf((float)dot, sc, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
    return;
  }
  if (rows == 2) {
    const uint4* x0 = reinterpret_cast<const uint4*>(x_q);
    const uint4* x1 = reinterpret_cast<const uint4*>(x_q + inp);
    float a0 = 0.0f, a1 = 0.0f;
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 wi = __ldg(w16 + idx);
      uint4 i0 = __ldg(x0 + idx);
      uint4 i1 = __ldg(x1 + idx);
      int d0 = __dp4a((int)wi.x, (int)i0.x, __dp4a((int)wi.y, (int)i0.y, __dp4a((int)wi.z, (int)i0.z, __dp4a((int)wi.w, (int)i0.w, 0))));
      int d1 = __dp4a((int)wi.x, (int)i1.x, __dp4a((int)wi.y, (int)i1.y, __dp4a((int)wi.z, (int)i1.z, __dp4a((int)wi.w, (int)i1.w, 0))));
      float ws = __half2float(__ldg(ws_row + g));
      a0 = fmaf((float)d0, ws * __ldg(x_s + g), a0);
      a1 = fmaf((float)d1, ws * __ldg(x_s + n_groups + g), a1);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, o);
      a1 += __shfl_xor_sync(0xffffffffu, a1, o);
    }
    if (lane == 0) { y[row] = a0; y[y_stride + row] = a1; }
    return;
  }
  if (rows == 4) {
    const uint4* x0 = reinterpret_cast<const uint4*>(x_q);
    const uint4* x1 = reinterpret_cast<const uint4*>(x_q + inp);
    const uint4* x2 = reinterpret_cast<const uint4*>(x_q + 2 * inp);
    const uint4* x3 = reinterpret_cast<const uint4*>(x_q + 3 * inp);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 wi = __ldg(w16 + idx);
      uint4 i0 = __ldg(x0 + idx), i1 = __ldg(x1 + idx), i2 = __ldg(x2 + idx), i3 = __ldg(x3 + idx);
      int d0 = __dp4a((int)wi.x, (int)i0.x, __dp4a((int)wi.y, (int)i0.y, __dp4a((int)wi.z, (int)i0.z, __dp4a((int)wi.w, (int)i0.w, 0))));
      int d1 = __dp4a((int)wi.x, (int)i1.x, __dp4a((int)wi.y, (int)i1.y, __dp4a((int)wi.z, (int)i1.z, __dp4a((int)wi.w, (int)i1.w, 0))));
      int d2 = __dp4a((int)wi.x, (int)i2.x, __dp4a((int)wi.y, (int)i2.y, __dp4a((int)wi.z, (int)i2.z, __dp4a((int)wi.w, (int)i2.w, 0))));
      int d3 = __dp4a((int)wi.x, (int)i3.x, __dp4a((int)wi.y, (int)i3.y, __dp4a((int)wi.z, (int)i3.z, __dp4a((int)wi.w, (int)i3.w, 0))));
      float ws = __half2float(__ldg(ws_row + g));
      a0 = fmaf((float)d0, ws * __ldg(x_s + g), a0);
      a1 = fmaf((float)d1, ws * __ldg(x_s + n_groups + g), a1);
      a2 = fmaf((float)d2, ws * __ldg(x_s + 2 * n_groups + g), a2);
      a3 = fmaf((float)d3, ws * __ldg(x_s + 3 * n_groups + g), a3);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, o);
      a1 += __shfl_xor_sync(0xffffffffu, a1, o);
      a2 += __shfl_xor_sync(0xffffffffu, a2, o);
      a3 += __shfl_xor_sync(0xffffffffu, a3, o);
    }
    if (lane == 0) {
      y[row] = a0; y[y_stride + row] = a1;
      y[2 * y_stride + row] = a2; y[3 * y_stride + row] = a3;
    }
    return;
  }
  if (rows == 8) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 wi = __ldg(w16 + idx);
      float ws = __half2float(__ldg(ws_row + g));
      {
        uint4 i0 = __ldg(reinterpret_cast<const uint4*>(x_q + 0 * (size_t)inp) + idx);
        uint4 i1 = __ldg(reinterpret_cast<const uint4*>(x_q + 1 * (size_t)inp) + idx);
        uint4 i2 = __ldg(reinterpret_cast<const uint4*>(x_q + 2 * (size_t)inp) + idx);
        uint4 i3 = __ldg(reinterpret_cast<const uint4*>(x_q + 3 * (size_t)inp) + idx);
        a0 = fmaf((float)__dp4a((int)wi.x, (int)i0.x, __dp4a((int)wi.y, (int)i0.y, __dp4a((int)wi.z, (int)i0.z, __dp4a((int)wi.w, (int)i0.w, 0)))), ws * __ldg(x_s + 0 * n_groups + g), a0);
        a1 = fmaf((float)__dp4a((int)wi.x, (int)i1.x, __dp4a((int)wi.y, (int)i1.y, __dp4a((int)wi.z, (int)i1.z, __dp4a((int)wi.w, (int)i1.w, 0)))), ws * __ldg(x_s + 1 * n_groups + g), a1);
        a2 = fmaf((float)__dp4a((int)wi.x, (int)i2.x, __dp4a((int)wi.y, (int)i2.y, __dp4a((int)wi.z, (int)i2.z, __dp4a((int)wi.w, (int)i2.w, 0)))), ws * __ldg(x_s + 2 * n_groups + g), a2);
        a3 = fmaf((float)__dp4a((int)wi.x, (int)i3.x, __dp4a((int)wi.y, (int)i3.y, __dp4a((int)wi.z, (int)i3.z, __dp4a((int)wi.w, (int)i3.w, 0)))), ws * __ldg(x_s + 3 * n_groups + g), a3);
      }
      {
        uint4 i4 = __ldg(reinterpret_cast<const uint4*>(x_q + 4 * (size_t)inp) + idx);
        uint4 i5 = __ldg(reinterpret_cast<const uint4*>(x_q + 5 * (size_t)inp) + idx);
        uint4 i6 = __ldg(reinterpret_cast<const uint4*>(x_q + 6 * (size_t)inp) + idx);
        uint4 i7 = __ldg(reinterpret_cast<const uint4*>(x_q + 7 * (size_t)inp) + idx);
        a4 = fmaf((float)__dp4a((int)wi.x, (int)i4.x, __dp4a((int)wi.y, (int)i4.y, __dp4a((int)wi.z, (int)i4.z, __dp4a((int)wi.w, (int)i4.w, 0)))), ws * __ldg(x_s + 4 * n_groups + g), a4);
        a5 = fmaf((float)__dp4a((int)wi.x, (int)i5.x, __dp4a((int)wi.y, (int)i5.y, __dp4a((int)wi.z, (int)i5.z, __dp4a((int)wi.w, (int)i5.w, 0)))), ws * __ldg(x_s + 5 * n_groups + g), a5);
        a6 = fmaf((float)__dp4a((int)wi.x, (int)i6.x, __dp4a((int)wi.y, (int)i6.y, __dp4a((int)wi.z, (int)i6.z, __dp4a((int)wi.w, (int)i6.w, 0)))), ws * __ldg(x_s + 6 * n_groups + g), a6);
        a7 = fmaf((float)__dp4a((int)wi.x, (int)i7.x, __dp4a((int)wi.y, (int)i7.y, __dp4a((int)wi.z, (int)i7.z, __dp4a((int)wi.w, (int)i7.w, 0)))), ws * __ldg(x_s + 7 * n_groups + g), a7);
      }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0 += __shfl_xor_sync(0xffffffffu, a0, o); a1 += __shfl_xor_sync(0xffffffffu, a1, o);
      a2 += __shfl_xor_sync(0xffffffffu, a2, o); a3 += __shfl_xor_sync(0xffffffffu, a3, o);
      a4 += __shfl_xor_sync(0xffffffffu, a4, o); a5 += __shfl_xor_sync(0xffffffffu, a5, o);
      a6 += __shfl_xor_sync(0xffffffffu, a6, o); a7 += __shfl_xor_sync(0xffffffffu, a7, o);
    }
    if (lane == 0) {
      y[0 * y_stride + row] = a0; y[1 * y_stride + row] = a1;
      y[2 * y_stride + row] = a2; y[3 * y_stride + row] = a3;
      y[4 * y_stride + row] = a4; y[5 * y_stride + row] = a5;
      y[6 * y_stride + row] = a6; y[7 * y_stride + row] = a7;
    }
    return;
  }
  float acc[8];
  #pragma unroll
  for (int r = 0; r < 8; r++) acc[r] = 0.0f;
  for (int g = grp_off; g < n_groups; g += 4) {
    int idx = g * 8 + sub;
    uint4 wi = __ldg(w16 + idx);
    float ws = __half2float(__ldg(ws_row + g));
    for (int r = 0; r < rows; r++) {
      uint4 xi = __ldg(reinterpret_cast<const uint4*>(x_q + (size_t)r * inp) + idx);
      int dot = __dp4a((int)wi.x, (int)xi.x, __dp4a((int)wi.y, (int)xi.y, __dp4a((int)wi.z, (int)xi.z, __dp4a((int)wi.w, (int)xi.w, 0))));
      acc[r] = fmaf((float)dot, ws * __ldg(x_s + (size_t)r * n_groups + g), acc[r]);
    }
  }
  (void)n16;
  for (int r = 0; r < rows; r++) {
    float v = acc[r];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) y[(size_t)r * y_stride + row] = v;
  }
}

// Fallback batched INT8-weight x FP32-act GEMV (for rows <= 8 when inp % 128 != 0).
extern "C" __global__ void __launch_bounds__(128)
fitq2_gemv_i8(const signed char* __restrict__ w,
              const __half* __restrict__ w_scale,
              const float* __restrict__ x,
              float* __restrict__ y,
              int out, int inp, int rows, int gs, int n_groups) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp;
  if (row >= out) return;
  const signed char* wr = w + (size_t)row * inp;
  const __half* ws_row = w_scale + (size_t)row * n_groups;
  float acc[8];
  #pragma unroll
  for (int r = 0; r < 8; r++) acc[r] = 0.0f;
  for (int i = lane; i < inp; i += 32) {
    float wf = (float)__ldg(wr + i) * __half2float(__ldg(ws_row + (i / gs)));
    for (int r = 0; r < rows; r++) {
      acc[r] = fmaf(wf, __ldg(x + (size_t)r * inp + i), acc[r]);
    }
  }
  for (int r = 0; r < rows; r++) {
    float v = acc[r];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) y[(size_t)r * out + row] = v;
  }
}

// Coalesced per-row uint4 INT8 -> FP16 dequant (zero integer division!) for prefill (rows > 8).
// Grid: (ceil(inp/16/256), out, 1) when (inp & 15) == 0; else scalar per-row.
extern "C" __global__ void __launch_bounds__(256)
fitq2_dequant_i8_to_f16(const signed char* __restrict__ w,
                        const __half* __restrict__ w_scale,
                        __half* __restrict__ out_f16,
                        int out, int inp, int gs, int n_groups) {
  const int r = blockIdx.y;
  if (r >= out) return;
  const __half* ws_row = w_scale + (size_t)r * n_groups;
  if ((inp & 15) == 0 && (gs & 15) == 0) {
    const int n16 = inp >> 4;
    const int c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c16 >= n16) return;
    const int col = c16 << 4;
    const int g = col / gs;
    float s = __half2float(__ldg(ws_row + g));
    uint4 pk = __ldg(reinterpret_cast<const uint4*>(w + (size_t)r * inp) + c16);
    const signed char* b = reinterpret_cast<const signed char*>(&pk);
    uint4 o0, o1;
    __half2* h0 = reinterpret_cast<__half2*>(&o0);
    __half2* h1 = reinterpret_cast<__half2*>(&o1);
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      h0[k] = __floats2half2_rn((float)b[2 * k] * s, (float)b[2 * k + 1] * s);
      h1[k] = __floats2half2_rn((float)b[8 + 2 * k] * s, (float)b[8 + 2 * k + 1] * s);
    }
    uint4* dst = reinterpret_cast<uint4*>(out_f16 + (size_t)r * inp + col);
    dst[0] = o0;
    dst[1] = o1;
  } else {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= inp) return;
    float s = __half2float(__ldg(ws_row + (col / gs)));
    out_f16[(size_t)r * inp + col] = __float2half_rn((float)__ldg(w + (size_t)r * inp + col) * s);
  }
}

// 24-SM parallel HC mixes part 1: grid=(24, M), block=256.
// Each block reads h[t] from L2 + 1 row of fn[24, hcd] at full HBM (24x more SMs than old 1-block kernel!).
extern "C" __global__ void __launch_bounds__(256)
fitq2_hc_mixes_p1(const float* __restrict__ fn, const float* __restrict__ h,
                  float* __restrict__ mix_out, int hcd, float eps) {
  const int j = blockIdx.x;
  const int t = blockIdx.y;
  const float4* x4 = reinterpret_cast<const float4*>(h + (size_t)t * hcd);
  const float4* w4 = reinterpret_cast<const float4*>(fn + (size_t)j * hcd);
  const int n4 = hcd >> 2;
  float ss = 0.0f, acc = 0.0f;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    float4 xv = __ldg(x4 + i);
    float4 wv = __ldg(w4 + i);
    ss = fmaf(xv.x, xv.x, ss); ss = fmaf(xv.y, xv.y, ss);
    ss = fmaf(xv.z, xv.z, ss); ss = fmaf(xv.w, xv.w, ss);
    acc = fmaf(wv.x, xv.x, acc); acc = fmaf(wv.y, xv.y, acc);
    acc = fmaf(wv.z, xv.z, acc); acc = fmaf(wv.w, xv.w, acc);
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
    acc += __shfl_xor_sync(0xffffffffu, acc, o);
  }
  __shared__ float s_ss[8], s_acc[8];
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) { s_ss[wid] = ss; s_acc[wid] = acc; }
  __syncthreads();
  if (wid == 0) {
    float v_ss = (lane < 8) ? s_ss[lane] : 0.0f;
    float v_ac = (lane < 8) ? s_acc[lane] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      v_ss += __shfl_xor_sync(0xffffffffu, v_ss, o);
      v_ac += __shfl_xor_sync(0xffffffffu, v_ac, o);
    }
    if (lane == 0) {
      mix_out[(size_t)t * 24 + j] = v_ac * rsqrtf(v_ss / (float)hcd + eps);
    }
  }
}

// HC mixes part 2: grid=(M, 1), block=32 (just computes sigmoid + Sinkhorn on 24 floats in-place!).
extern "C" __global__ void __launch_bounds__(32)
fitq2_hc_mixes_p2(const float* __restrict__ scale,
                  const float* __restrict__ base,
                  float* __restrict__ out,
                  float hc_eps, int iters) {
  // Warp-parallel 4x4 Sinkhorn using __shfl_xor_sync (replaces 1-thread serial loop: 25.4us -> ~2us!)
  const int lane = threadIdx.x;
  float* o = out + (size_t)blockIdx.x * 24;
  // Pre (lanes 0..3) and post (lanes 4..7) in parallel
  if (lane < 4) {
    o[lane] = 1.0f / (1.0f + __expf(-(o[lane] * __ldg(scale) + __ldg(base + lane)))) + hc_eps;
  } else if (lane < 8) {
    o[lane] = 2.0f / (1.0f + __expf(-(o[lane] * __ldg(scale + 1) + __ldg(base + lane))));
  }
  // 4x4 comb matrix across lanes 0..15 (row = lane >> 2, col = lane & 3)
  float c = 0.0f;
  if (lane < 16) {
    c = o[8 + lane] * __ldg(scale + 2) + __ldg(base + 8 + lane);
  }
  // Row-wise softmax with max stabilization
  float mx = c;
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  c = (lane < 16) ? __expf(c - mx) : 0.0f;
  float rs = c;
  rs += __shfl_xor_sync(0xffffffffu, rs, 1);
  rs += __shfl_xor_sync(0xffffffffu, rs, 2);
  c = (lane < 16) ? (c / rs + hc_eps) : 0.0f;
  // Column normalize (iter 0)
  float cs = c;
  cs += __shfl_xor_sync(0xffffffffu, cs, 4);
  cs += __shfl_xor_sync(0xffffffffu, cs, 8);
  c = (lane < 16) ? (c / (cs + hc_eps)) : 0.0f;
  // Remaining Sinkhorn iterations (100% register + warp shuffle, zero SMEM/barriers!)
  for (int it = 0; it < iters - 1; it++) {
    rs = c;
    rs += __shfl_xor_sync(0xffffffffu, rs, 1);
    rs += __shfl_xor_sync(0xffffffffu, rs, 2);
    c = (lane < 16) ? (c / (rs + hc_eps)) : 0.0f;
    cs = c;
    cs += __shfl_xor_sync(0xffffffffu, cs, 4);
    cs += __shfl_xor_sync(0xffffffffu, cs, 8);
    c = (lane < 16) ? (c / (cs + hc_eps)) : 0.0f;
  }
  if (lane < 16) o[8 + lane] = c;
}

// Fused M=1 SwiGLU(gate,up)*wt + BF16 round + dn_in_signs + H_128 + A8 block-128 quant + atomicAdd(ct).
// Grid: (pad_k/128, 1, 1) — runs ALL 20 blocks in parallel across 20 SMs! (vs 1-SM serial loop!)
// Replaces 3 kernel launches (swiglu_gate_up, had128_sign_pad, quantize) + 2 global round-trips!
extern "C" __global__ void __launch_bounds__(128)
fitq2_swiglu_had128_quant_m1(const float* __restrict__ gu,
                             const float* __restrict__ wts,
                             const float* __restrict__ dn_in_signs,
                             unsigned int* __restrict__ a32_out,
                             float* __restrict__ scales_out,
                             int* __restrict__ suma_out,
                             double* __restrict__ ct_out,
                             int inter, int pad_k, float lim) {
  __shared__ float sh[128];
  __shared__ float sh_abs[128];
  __shared__ int sh_q[128];
  __shared__ int s_sum[4];
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int off = b * 128 + t;
  if (off >= pad_k) return;
  const float wt = __ldg(wts);
  const float inv_s = 0.08838834764831845f; // 1 / sqrt(128)

  float v = 0.0f;
  if (off < inter) {
    float g = fminf(__ldg(gu + off), lim);
    float u = fminf(fmaxf(__ldg(gu + inter + off), -lim), lim);
    float m = fq2_round_bf16_d((g / (1.0f + expf(-g))) * u * wt);
    v = m * __ldg(dn_in_signs + off);
  }
  sh[t] = v;
  __syncthreads();
  for (int step = 1; step < 128; step <<= 1) {
    int mate = t ^ step;
    float o = sh[mate];
    __syncthreads();
    sh[t] = (t < mate) ? (sh[t] + o) : (o - sh[t]);
    __syncthreads();
  }
  float rot = sh[t] * inv_s;
  sh_abs[t] = fabsf(rot);
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (t < s) sh_abs[t] = fmaxf(sh_abs[t], sh_abs[t + s]);
    __syncthreads();
  }
  float amax = fmaxf(sh_abs[0], 1e-8f);
  float scale = amax / 127.0f;
  float s_inv = 127.0f / amax;
  int q = (int)fminf(127.0f, fmaxf(-127.0f, rintf(rot * s_inv)));
  sh_q[t] = q;
  __syncthreads();
  if (t < 32) {
    unsigned int w = ((unsigned int)(sh_q[t * 4 + 0] & 0xFF))
                   | ((unsigned int)(sh_q[t * 4 + 1] & 0xFF) << 8)
                   | ((unsigned int)(sh_q[t * 4 + 2] & 0xFF) << 16)
                   | ((unsigned int)(sh_q[t * 4 + 3] & 0xFF) << 24);
    a32_out[b * 32 + t] = w;
  }
  int lane = t & 31;
  int wid = t >> 5;
  int qs = q;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
  if (lane == 0) s_sum[wid] = qs;
  __syncthreads();
  if (t == 0) {
    int total_sum = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    scales_out[b] = scale;
    suma_out[b] = total_sum;
    atomicAdd(ct_out, (double)total_sum * (double)scale);
  }
}

// ---------------------------------------------------------------------------
// Fused FITQ2 (fq1 CODE=2 / fq1p25 CODE=3 / fq1p5 CODE=4) -> HMMA Tensor-Core prefill kernel!
// Eliminates the 47.2 MiB global FP16 scratch write/read between dequant_to_f16 and cuBLAS gemm_f16.
// Zero codebook SMEM (pure ALU decode), supports BOTH GPU-resident (be_swap=0) and
// PCIe-streamed CPU experts (be_swap=1). Factor s_row * unit into the FP32 epilogue!
// Block: 128 (4 warps -> BN=64 rows/block), BM = TT*8 tokens/block (TT=2->16, 4->32, 8->64).
// Grid: (N/64, ceil(M/BM), 1). Requires K % 32 == 0 and N % 64 == 0.
// ---------------------------------------------------------------------------
template <int CODE>
__device__ __forceinline__ uint32_t fq2_hmma_pair(const uint32_t* tw, int r, int half, int c, float centre) {
  int idx, nxt, off;
  uint32_t K0v, K1v;
  step_params<CODE>(r * 2 + half, idx, nxt, off, K0v, K1v);
  uint32_t cw[4];
  decode_step_words<CODE>(tw[idx], tw[nxt], off, K0v, K1v, cw);
  // Extract bytes (2*c, 2*c+1) from cw[c>>1]
  uint32_t word = cw[c >> 1];
  int sh = (c & 1) * 16;
  float q0 = (float)((uint8_t)((word >> sh) & 0xFFu)) - centre;
  float q1 = (float)((uint8_t)((word >> (sh + 8)) & 0xFFu)) - centre;
  __half2 h2 = __floats2half2_rn(q0, q1);
  return *reinterpret_cast<uint32_t*>(&h2);
}

template <int CODE, int TT>
__device__ __forceinline__ void fitq2_hmma75_impl(const uint32_t* __restrict__ streams,
                                                  const float* __restrict__ s_row,
                                                  const __half* __restrict__ x,
                                                  float* __restrict__ y,
                                                  float unit, float centre,
                                                  int M, int N, int K, int be_swap) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
  constexpr int W = (CODE == 2) ? 8 : (CODE == 3) ? 10 : 12;
  constexpr int BM = TT * 8;
  constexpr int XS_STRIDE = 40; // 32 cols + 8 halfs pad -> bank-conflict-free
  __shared__ __align__(16) uint32_t Ws[2][4][W]; // 2 kt-tiles x 4 warps (64 rows) x W words
  __shared__ __align__(16) __half Xs[BM][XS_STRIDE];

  const int tid = threadIdx.x;
  const int wid = tid >> 5;   // 0..3 -> 16-row tile within BN=64
  const int lane = tid & 31;
  const int g = lane >> 2;    // 0..7
  const int c = lane & 3;     // 0..3
  const int num_nt = N >> 4;
  const int nt0 = blockIdx.x * 4;
  const int tok0 = blockIdx.y * BM;

  float acc[TT][4];
  #pragma unroll
  for (int tt = 0; tt < TT; tt++) acc[tt][0] = acc[tt][1] = acc[tt][2] = acc[tt][3] = 0.0f;

  // Iterate over K in chunks of 32 (2 kt-tiles of 16 cols)
  const int n_k32 = K >> 5;
  for (int k32 = 0; k32 < n_k32; k32++) {
    const int kt0 = k32 * 2;
    // Stage 2 kt-tiles x 4 nt-tiles x W words = 8*W u32s into SMEM
    for (int i = tid; i < 8 * W; i += 128) {
      int w_idx = i % W;
      int tmp = i / W;
      int nt_loc = tmp & 3;
      int kt_loc = tmp >> 2;
      const uint32_t* src = streams + ((size_t)(kt0 + kt_loc) * num_nt + (nt0 + nt_loc)) * W;
      Ws[kt_loc][nt_loc][w_idx] = fq2_bswap(__ldg(src + w_idx), be_swap);
    }
    // Stage Xs[BM][32] from x[tok0..tok0+BM, k32*32..k32*32+32] using uint4 (8 halfs)
    const int total_u4 = BM * 4;
    for (int i = tid; i < total_u4; i += 128) {
      int t_loc = i >> 2;
      int k_u4 = i & 3;
      int tok = tok0 + t_loc;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (tok < M) {
        v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)tok * K + (k32 << 5)) + k_u4);
      }
      *reinterpret_cast<uint4*>(&Xs[t_loc][k_u4 * 8]) = v;
    }
    __syncthreads();

    // Compute 4 m16n8k8 steps (kt=0 half=0, kt=0 half=1, kt=1 half=0, kt=1 half=1)
    #pragma unroll
    for (int kt_loc = 0; kt_loc < 2; kt_loc++) {
      const uint32_t* tw = Ws[kt_loc][wid];
      #pragma unroll
      for (int half = 0; half < 2; half++) {
        uint32_t a0 = fq2_hmma_pair<CODE>(tw, g,     half, c, centre);
        uint32_t a1 = fq2_hmma_pair<CODE>(tw, g + 8, half, c, centre);
        int k_col = kt_loc * 16 + half * 8 + c * 2;
        #pragma unroll
        for (int tt = 0; tt < TT; tt++) {
          uint32_t b0 = *reinterpret_cast<const uint32_t*>(&Xs[tt * 8 + g][k_col]);
          asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                       : "+f"(acc[tt][0]), "+f"(acc[tt][1]), "+f"(acc[tt][2]), "+f"(acc[tt][3])
                       : "r"(a0), "r"(a1), "r"(b0));
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: multiply by s_row[row] * unit in FP32!
  const int row0 = (nt0 + wid) * 16 + g;
  const int row1 = row0 + 8;
  const float sr0 = (row0 < N) ? (__ldg(s_row + row0) * unit) : 0.0f;
  const float sr1 = (row1 < N) ? (__ldg(s_row + row1) * unit) : 0.0f;
  #pragma unroll
  for (int tt = 0; tt < TT; tt++) {
    #pragma unroll
    for (int e = 0; e < 2; e++) {
      int tok = tok0 + tt * 8 + 2 * c + e;
      if (tok < M) {
        if (row0 < N) y[(size_t)tok * N + row0] = acc[tt][e] * sr0;
        if (row1 < N) y[(size_t)tok * N + row1] = acc[tt][2 + e] * sr1;
      }
    }
  }
#else
  (void)streams; (void)s_row; (void)x; (void)y; (void)unit; (void)centre; (void)M; (void)N; (void)K; (void)be_swap;
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_hmma75_fq1_t16(const uint32_t* s, const float* sr, const __half* x, float* y, float u, float c, int M, int N, int K, int bs) { fitq2_hmma75_impl<2, 2>(s, sr, x, y, u, c, M, N, K, bs); }
extern "C" __global__ void __launch_bounds__(128)
fitq2_hmma75_fq1_t32(const uint32_t* s, const float* sr, const __half* x, float* y, float u, float c, int M, int N, int K, int bs) { fitq2_hmma75_impl<2, 4>(s, sr, x, y, u, c, M, N, K, bs); }
extern "C" __global__ void __launch_bounds__(128)
fitq2_hmma75_fq1_t64(const uint32_t* s, const float* sr, const __half* x, float* y, float u, float c, int M, int N, int K, int bs) { fitq2_hmma75_impl<2, 8>(s, sr, x, y, u, c, M, N, K, bs); }
extern "C" __global__ void __launch_bounds__(128)
fitq2_hmma75_fq1p5_t16(const uint32_t* s, const float* sr, const __half* x, float* y, float u, float c, int M, int N, int K, int bs) { fitq2_hmma75_impl<4, 2>(s, sr, x, y, u, c, M, N, K, bs); }
extern "C" __global__ void __launch_bounds__(128)
fitq2_hmma75_fq1p5_t32(const uint32_t* s, const float* sr, const __half* x, float* y, float u, float c, int M, int N, int K, int bs) { fitq2_hmma75_impl<4, 4>(s, sr, x, y, u, c, M, N, K, bs); }
extern "C" __global__ void __launch_bounds__(128)
fitq2_hmma75_fq1p5_t64(const uint32_t* s, const float* sr, const __half* x, float* y, float u, float c, int M, int N, int K, int bs) { fitq2_hmma75_impl<4, 8>(s, sr, x, y, u, c, M, N, K, bs); }

// ---------------------------------------------------------------------------
// opt10: BF16 GPU-resident super-batch kernels (exact lossless round_bf16!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ unsigned short fq2_f32_to_bf16_u16(float x) {
  uint32_t b = __float_as_uint(x);
  if ((b & 0x7f800000u) == 0x7f800000u) return (unsigned short)(b >> 16);
  uint32_t lsb = (b >> 16) & 1u;
  return (unsigned short)((b + 0x7fffu + lsb) >> 16);
}

extern "C" __global__ void fitq2_f32_to_bf16(const float* __restrict__ src, unsigned short* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = fq2_f32_to_bf16_u16(src[i]);
}

extern "C" __global__ void fitq2_bf16_to_f32(const unsigned short* __restrict__ src, float* __restrict__ dst, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __uint_as_float(((uint32_t)src[i]) << 16);
}

extern "C" __global__ void fitq2_gather_rows_bf16(const unsigned short* __restrict__ x, const int* __restrict__ idx,
                                                  float* __restrict__ out, int n_valid, int n_pad, int d) {
  int m = blockIdx.y;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= n_pad || i >= d) return;
  if (m < n_valid) {
    out[(size_t)m * d + i] = __uint_as_float(((uint32_t)x[(size_t)idx[m] * d + i]) << 16);
  } else {
    out[(size_t)m * d + i] = 0.0f;
  }
}

extern "C" __global__ void fitq2_hc_post_bf16(unsigned short* __restrict__ h, const float* __restrict__ x,
                                              const float* __restrict__ mixes, int d) {
  int t = blockIdx.x;
  const float* m = mixes + (size_t)t * 24;
  unsigned short* ht = h + (size_t)t * 4 * d;
  const float* xt = x + (size_t)t * d;
  const float p0 = m[4], p1 = m[5], p2 = m[6], p3 = m[7];
  const float c00 = m[8],  c01 = m[9],  c02 = m[10], c03 = m[11];
  const float c10 = m[12], c11 = m[13], c12 = m[14], c13 = m[15];
  const float c20 = m[16], c21 = m[17], c22 = m[18], c23 = m[19];
  const float c30 = m[20], c31 = m[21], c32 = m[22], c33 = m[23];
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    float r0 = __uint_as_float(((uint32_t)ht[i]) << 16);
    float r1 = __uint_as_float(((uint32_t)ht[d + i]) << 16);
    float r2 = __uint_as_float(((uint32_t)ht[2 * d + i]) << 16);
    float r3 = __uint_as_float(((uint32_t)ht[3 * d + i]) << 16);
    float xi = fq2_round_bf16_d(xt[i]);
    ht[i]         = fq2_f32_to_bf16_u16(p0 * xi + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3);
    ht[d + i]     = fq2_f32_to_bf16_u16(p1 * xi + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3);
    ht[2 * d + i] = fq2_f32_to_bf16_u16(p2 * xi + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3);
    ht[3 * d + i] = fq2_f32_to_bf16_u16(p3 * xi + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3);
  }
}

extern "C" __global__ void fitq2_expand_pre4_to_24(const float* __restrict__ pre4, float* __restrict__ mix24, int m) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= m * 4) return;
  int r = i >> 2, c = i & 3;
  mix24[(size_t)r * 24 + c] = pre4[i];
}

extern "C" __global__ void fitq2_extract_pre4_from_mix24(const float* __restrict__ mix24, float* __restrict__ pre4, int n_tok) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_tok * 4) return;
  int r = i >> 2, c = i & 3;
  pre4[i] = mix24[(size_t)r * 24 + c];
}

// ---------------------------------------------------------------------------
// opt12: Tensor-Core FlashAttention-2 (sm_75 mma.sync.m16n8k8) + Phase A helpers
// ---------------------------------------------------------------------------
extern "C" __global__ void fitq2_rope_batch_stride(float* __restrict__ x, const float* __restrict__ freqs,
                                                   int rows, int hd, int rd, int pos0, int pos_step) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int pairs = rd >> 1;
  if (idx >= rows * pairs) return;
  int p = idx % pairs;
  int r = idx / pairs;
  float ang = (float)(pos0 + r * pos_step) * freqs[p];
  float s, c;
  sincosf(ang, &s, &c);
  float* xp = x + (size_t)r * hd + (hd - rd) + 2 * p;
  float a = xp[0], b = xp[1];
  xp[0] = a * c - b * s;
  xp[1] = a * s + b * c;
}

extern "C" __global__ void fitq2_fill_causal_topk(int* __restrict__ tk, int m, int topk,
                                                  int pos0, int ratio, int comp_len) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= m * topk) return;
  int r = idx / topk;
  int ki = idx - r * topk;
  int end_r = (pos0 + r + 1) / ratio;
  if (end_r > comp_len) end_r = comp_len;
  tk[idx] = (ki < end_r) ? ki : -1;
}

extern "C" __global__ void fitq2_indexer_reduce_f32(const float* __restrict__ dots,
                                                    const float* __restrict__ wts,
                                                    float* __restrict__ scores,
                                                    int M, int end, int nh, float wscale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= M * end) return;
  int m = idx / end;
  int s = idx - m * end;
  const float* wm = wts + (size_t)m * nh;
  float tot = 0.0f;
  size_t base = (size_t)m * nh * end + s;
  for (int h = 0; h < nh; h++) {
    float d = dots[base + (size_t)h * end];
    if (d > 0.0f) {
      tot += d * fq2_round_bf16_d(wm[h] * wscale);
    }
  }
  scores[idx] = tot;
}

// Fused sparse FlashAttention-2 on Turing sm_75 Tensor Cores (mma.sync.aligned.m16n8k8).
// Grid: (M, nh/16, 1), Block: 128 (4 warps; warp wid owns 128-dim slice of hd=512).
// Each block loads every KV row ONCE for all 16 heads (8x less KV bandwidth vs 2-heads/warp)
// and computes QK^T + PV on FP16 Tensor Cores with FP32 online softmax & FP32 O accumulation.
extern "C" __global__ void __launch_bounds__(128)
fitq2_attn_batch_tc_f16(const float* __restrict__ q,
                        const __half* __restrict__ win_kv, int win_cap,
                        const __half* __restrict__ comp_kv, int comp_cap,
                        const int* __restrict__ topk, int max_k,
                        const float* __restrict__ sinks,
                        float* __restrict__ out,
                        int M, int nh, int hd, int pos0, int win_size, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
  constexpr int HD = 512;
  constexpr int KV_STRIDE = 520;
  __shared__ __align__(16) __half smem_kv[16][KV_STRIDE];
  __shared__ float smem_s[4][16][16];
  __shared__ __half smem_p[16][16];
  __shared__ int smem_valid[16];
  __shared__ float smem_al[16];

  const int m = blockIdx.x;
  const int h_base = blockIdx.y * 16;
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int c = lane & 3;
  const int d_base = wid * 128;
  const int t = pos0 + m;

  // Load Q[h_base..+16, d_base..+128] into FP16 packed registers once.
  uint32_t q_reg[16][2];
  const float* q0p = q + ((size_t)m * nh + h_base + g) * HD + d_base;
  const float* q1p = q + ((size_t)m * nh + h_base + g + 8) * HD + d_base;
  #pragma unroll
  for (int ks = 0; ks < 16; ks++) {
    int col = ks * 8 + c * 2;
    __half2 h0 = __floats2half2_rn(q0p[col], q0p[col + 1]);
    __half2 h1 = __floats2half2_rn(q1p[col], q1p[col + 1]);
    q_reg[ks][0] = *reinterpret_cast<uint32_t*>(&h0);
    q_reg[ks][1] = *reinterpret_cast<uint32_t*>(&h1);
  }

  float o_acc[16][4];
  #pragma unroll
  for (int ns = 0; ns < 16; ns++) {
    o_acc[ns][0] = 0.f; o_acc[ns][1] = 0.f; o_acc[ns][2] = 0.f; o_acc[ns][3] = 0.f;
  }

  float mx = 0.f, den = 1.f;
  if (tid < 16) mx = sinks[h_base + tid];

  const int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  const int total_win = t - w_start + 1;
  const int use_comp = (max_k > 0 && comp_kv != nullptr && topk != nullptr) ? max_k : 0;
  const int total_kv = total_win + use_comp;
  const int* tk_row = use_comp ? (topk + (size_t)m * max_k) : nullptr;

  for (int base = 0; base < total_kv; base += 16) {
    // 1. Direct uint4 FP16 copy into smem_kv (2x less HBM traffic, ZERO fp32->fp16 conversion!)
    for (int i = tid; i < 16 * 64; i += 128) {
      int tk = i >> 6;        // 0..15
      int d8 = i & 63;        // 0..63 uint4s (8 halfs each = 512 halfs!)
      int idx = base + tk;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (idx < total_win) {
        int pos = w_start + idx;
        v = __ldg(reinterpret_cast<const uint4*>(win_kv + (size_t)(pos % win_cap) * HD) + d8);
      } else if (idx < total_kv) {
        int ci = __ldg(tk_row + (idx - total_win));
        if (ci >= 0 && ci < comp_cap) {
          v = __ldg(reinterpret_cast<const uint4*>(comp_kv + (size_t)ci * HD) + d8);
        }
      }
      *reinterpret_cast<uint4*>(&smem_kv[tk][d8 * 8]) = v;
    }
    if (tid < 16) {
      int idx = base + tid;
      int ok = 0;
      if (idx < total_win) {
        ok = 1;
      } else if (idx < total_kv) {
        int ci = __ldg(tk_row + (idx - total_win));
        ok = (ci >= 0 && ci < comp_cap) ? 1 : 0;
      }
      smem_valid[tid] = ok;
    }
    __syncthreads();

    // 2. QK^T partial dot products for this warp's 128-dim slice using mma.sync m16n8k8.
    float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
    float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;
    #pragma unroll
    for (int ks = 0; ks < 16; ks++) {
      int kcol = d_base + ks * 8 + c * 2;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_kv[g][kcol]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_kv[8 + g][kcol]);
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                   : "+f"(s00), "+f"(s01), "+f"(s02), "+f"(s03)
                   : "r"(q_reg[ks][0]), "r"(q_reg[ks][1]), "r"(b0));
      asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                   : "+f"(s10), "+f"(s11), "+f"(s12), "+f"(s13)
                   : "r"(q_reg[ks][0]), "r"(q_reg[ks][1]), "r"(b1));
    }
    smem_s[wid][g][c * 2]         = s00;
    smem_s[wid][g][c * 2 + 1]     = s01;
    smem_s[wid][g + 8][c * 2]     = s02;
    smem_s[wid][g + 8][c * 2 + 1] = s03;
    smem_s[wid][g][8 + c * 2]         = s10;
    smem_s[wid][g][8 + c * 2 + 1]     = s11;
    smem_s[wid][g + 8][8 + c * 2]     = s12;
    smem_s[wid][g + 8][8 + c * 2 + 1] = s13;
    __syncthreads();

    // 3. Reduce across 4 warps & online softmax (1 thread per head, tid < 16).
    if (tid < 16) {
      float scores[16];
      float nm = mx;
      #pragma unroll
      for (int kk = 0; kk < 16; kk++) {
        if (smem_valid[kk]) {
          float v = (smem_s[0][tid][kk] + smem_s[1][tid][kk] + smem_s[2][tid][kk] + smem_s[3][tid][kk]) * scale;
          scores[kk] = v;
          nm = fmaxf(nm, v);
        } else {
          scores[kk] = -1e30f;
        }
      }
      float al = __expf(mx - nm);
      float psum = 0.f;
      #pragma unroll
      for (int kk = 0; kk < 16; kk++) {
        float pv = smem_valid[kk] ? __expf(scores[kk] - nm) : 0.f;
        psum += pv;
        smem_p[tid][kk] = __float2half_rn(pv);
      }
      den = den * al + psum;
      mx = nm;
      smem_al[tid] = al;
    }
    __syncthreads();

    // 4. Rescale O and accumulate P[16,16] @ V[16,128] on Tensor Cores.
    float al0 = smem_al[g];
    float al1 = smem_al[g + 8];
    #pragma unroll
    for (int ns = 0; ns < 16; ns++) {
      o_acc[ns][0] *= al0; o_acc[ns][1] *= al0;
      o_acc[ns][2] *= al1; o_acc[ns][3] *= al1;
    }
    #pragma unroll
    for (int ks = 0; ks < 2; ks++) {
      int k_off = ks * 8;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smem_p[g][k_off + c * 2]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smem_p[g + 8][k_off + c * 2]);
      #pragma unroll
      for (int ns = 0; ns < 16; ns++) {
        int d = d_base + ns * 8 + g;
        __half2 bh = __halves2half2(smem_kv[k_off + c * 2][d], smem_kv[k_off + c * 2 + 1][d]);
        uint32_t b0 = *reinterpret_cast<uint32_t*>(&bh);
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                     : "+f"(o_acc[ns][0]), "+f"(o_acc[ns][1]), "+f"(o_acc[ns][2]), "+f"(o_acc[ns][3])
                     : "r"(a0), "r"(a1), "r"(b0));
      }
    }
    __syncthreads();
  }

  // 5. Normalize & BF16-round output.
  if (tid < 16) smem_al[tid] = 1.0f / den;
  __syncthreads();
  float inv0 = smem_al[g];
  float inv1 = smem_al[g + 8];
  float* o0p = out + ((size_t)m * nh + h_base + g) * HD + d_base;
  float* o1p = out + ((size_t)m * nh + h_base + g + 8) * HD + d_base;
  #pragma unroll
  for (int ns = 0; ns < 16; ns++) {
    int col = ns * 8 + c * 2;
    o0p[col]     = fq2_round_bf16_d(o_acc[ns][0] * inv0);
    o0p[col + 1] = fq2_round_bf16_d(o_acc[ns][1] * inv0);
    o1p[col]     = fq2_round_bf16_d(o_acc[ns][2] * inv1);
    o1p[col + 1] = fq2_round_bf16_d(o_acc[ns][3] * inv1);
  }
#else
  (void)q; (void)win_kv; (void)win_cap; (void)comp_kv; (void)comp_cap;
  (void)topk; (void)max_k; (void)sinks; (void)out;
  (void)M; (void)nh; (void)hd; (void)pos0; (void)win_size; (void)scale;
  __trap();
#endif
}

// ---------------------------------------------------------------------------
// opt15: INT8 Tensor Core (Turing IMMA: 2x FP16 peak + 2x less scratch HBM!)
// For fq1 (CODE=2, centre=7.5 -> 2q-15 in [-15,15]) and fq1p5 (CODE=4, centre=11.5 -> 2q-23 in [-23,23]).
// Exact integer representation with zero s_row work inside dequant!
// ---------------------------------------------------------------------------
template <int CODE>
__device__ __forceinline__ void
fitq2_dequant_to_i8_v8_impl(const uint32_t* __restrict__ streams,
                            signed char* __restrict__ out,
                            int centre2, int N, int K, int be_swap) {
  constexpr int W = (CODE == 2) ? 8 : (CODE == 3) ? 10 : 12;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int nt = blockIdx.x;
  const int kt_base = blockIdx.y * 8;
  const int kt = kt_base + warp;
  const int num_nt = N >> 4;
  const int num_kt = K >> 4;
  if (nt >= num_nt) return;
  __shared__ uint32_t tw_all[8][W];
  __shared__ __align__(16) uint4 sm[16][8];
  if (kt < num_kt) {
    uint32_t* tw = tw_all[warp];
    const uint32_t* src = streams + ((size_t)kt * num_nt + nt) * W;
    if (lane < W) tw[lane] = fq2_bswap(__ldg(src + lane), be_swap);
    __syncwarp();
    int idx1, nxt1, off1;
    uint32_t K0v1, K1v1;
    step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
    uint32_t cw[4];
    decode_step_words<CODE>(tw[idx1], tw[nxt1], off1, K0v1, K1v1, cw);
    int r = lane >> 1;
    int half = lane & 1;
    uint2 pk;
    signed char* b = reinterpret_cast<signed char*>(&pk);
    #pragma unroll
    for (int p = 0; p < 2; p++) {
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int q = (int)((cw[p] >> (8 * e)) & 0xFFu);
        b[4 * p + e] = (signed char)(q * 2 - centre2);
      }
    }
    reinterpret_cast<uint2*>(&sm[r][warp])[half] = pk;
  }
  __syncthreads();
  // Flush 128-byte coalesced uint4 rows along K (100% cache-line coalescing vs 12.5%!)
  if (threadIdx.x < 128) {
    int rr = threadIdx.x >> 3;
    int w8 = threadIdx.x & 7;
    int out_kt = kt_base + w8;
    if (out_kt < num_kt) {
      *reinterpret_cast<uint4*>(out + (size_t)(nt * 16 + rr) * K + out_kt * 16) = sm[rr][w8];
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
fitq2_dequant_to_i8_fq1(const uint32_t* s, signed char* o, int c2, int N, int K, int bs) {
  fitq2_dequant_to_i8_v8_impl<2>(s, o, c2, N, K, bs);
}
extern "C" __global__ void __launch_bounds__(256)
fitq2_dequant_to_i8_fq1p5(const uint32_t* s, signed char* o, int c2, int N, int K, int bs) {
  fitq2_dequant_to_i8_v8_impl<4>(s, o, c2, N, K, bs);
}

extern "C" __global__ void __launch_bounds__(256)
fitq2_quant_rows_i8_f32(const float* __restrict__ x, signed char* __restrict__ out_q,
                        float* __restrict__ out_s, int rows, int rows_pad, int k) {
  int r = blockIdx.x;
  if (r >= rows_pad) return;
  signed char* qo = out_q + (size_t)r * k;
  if (r >= rows) {
    for (int i = threadIdx.x; i < k; i += 256) qo[i] = 0;
    if (threadIdx.x == 0) out_s[r] = 0.0f;
    return;
  }
  const float* xr = x + (size_t)r * k;
  float amax = 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) amax = fmaxf(amax, fabsf(xr[i]));
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  __shared__ float sh_max[8];
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) sh_max[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < 8) ? sh_max[lane] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) sh_max[0] = v;
  }
  __syncthreads();
  float mx = sh_max[0];
  float inv = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
  if (threadIdx.x == 0) out_s[r] = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
  for (int i = threadIdx.x; i < k; i += 256) {
    int q = __float2int_rn(xr[i] * inv);
    q = max(-127, min(127, q));
    qo[i] = (signed char)q;
  }
}

extern "C" __global__ void __launch_bounds__(256)
fitq2_i32_epilogue_f32(void* __restrict__ y_buf, const float* __restrict__ x_s,
                       const float* __restrict__ s_row, float unit_half, int rows, int n) {
  int r = blockIdx.y;
  int c = blockIdx.x * 256 + threadIdx.x;
  if (r >= rows || c >= n) return;
  size_t idx = (size_t)r * n + c;
  int iv = reinterpret_cast<const int*>(y_buf)[idx];
  float sc = x_s[r] * __ldg(s_row + c) * unit_half;
  reinterpret_cast<float*>(y_buf)[idx] = (float)iv * sc;
}

// ---------------------------------------------------------------------------
// opt16: Multi-expert batched B=1 decode (grid.y = n_exp <= 6 in ONE launch!)
// Kills ~36 launches/layer (1,680 -> 240/tok!), eliminates the 65% down tail wave
// (160 -> 960 blocks on 68 SMs) and 29% swiglu_had128_quant SM util (20 -> 120 blocks)!
// ---------------------------------------------------------------------------
struct __align__(8) M1BatchArgs {
  const uint32_t* streams[6];
  const float* srow[6];
  const float* signs[6];
  float unit[6];
  float centre[6];
};

template <int CODE, int WARPS>
__device__ __forceinline__ void
fitq2_m1_x2_batch_impl(M1BatchArgs args,
                       const uint32_t* __restrict__ a32_base,
                       const float* __restrict__ scales_base,
                       const double* __restrict__ ct_base,
                       int N, int K,
                       size_t a32_stride, size_t scales_stride, size_t ct_stride,
                       size_t out_stride,
                       float* __restrict__ out_base) {
  constexpr int W = (CODE == 2) ? 8 : (CODE == 3) ? 10 : 12;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = (blockIdx.x << 1);
  const int e = blockIdx.y;
  const int num_ntiles = N >> 4;
  const int ntg = K >> 4;
  const uint32_t* wtiles = args.streams[e];
  const float* s_row = args.srow[e];
  const float unit = args.unit[e];
  const float centre = args.centre[e];
  const uint32_t* a32 = a32_base + (size_t)e * a32_stride;
  const float* scales = scales_base + (size_t)e * scales_stride;
  const double* centre_term = ct_base + (size_t)e * ct_stride;
  float* out = out_base + (size_t)e * out_stride;

  const int per = ntg / WARPS;
  const int j0 = warp * per;
  const int row = lane >> 1;
  const int half = lane & 1;
  int idx1, nxt1, off1;
  uint32_t K0v1, K1v1;
  step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
  __shared__ float smem[WARPS][16][2];
  const size_t stride_j = (size_t)num_ntiles * W;
  uint32_t cur[2][2], nxtb[2][2];
  #pragma unroll
  for (int s = 0; s < 2; s++) {
    const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
    cur[s][0] = __ldg(wp + idx1); cur[s][1] = __ldg(wp + nxt1);
    if (j0 + 1 < j0 + per) {
      nxtb[s][0] = __ldg(wp + stride_j + idx1); nxtb[s][1] = __ldg(wp + stride_j + nxt1);
    } else { nxtb[s][0] = cur[s][0]; nxtb[s][1] = cur[s][1]; }
  }
  const uint32_t* ap = a32 + (size_t)j0 * 4;
  float my_acc[2] = {0.0f, 0.0f};
  for (int kb = j0 >> 3; kb < (j0 + per) >> 3; kb++) {
    int acc[2] = {0, 0};
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      int a0 = (int)__ldg(ap + 2 * half);
      int a1 = (int)__ldg(ap + 2 * half + 1);
      #pragma unroll
      for (int s = 0; s < 2; s++) {
        uint32_t p0 = cur[s][0], p1 = cur[s][1];
        const int abs_kt = (kb << 3) + kt;
        if (abs_kt + 2 < j0 + per) {
          const uint32_t* wp = wtiles + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                               + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)(i + s) * W;
          p0 = __ldg(wp + idx1); p1 = __ldg(wp + nxt1);
        }
        uint32_t q1, q2;
        decode_quad_pair<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, q1, q2);
        acc[s] = __dp4a((int)q1, a0, acc[s]);
        acc[s] = __dp4a((int)q2, a1, acc[s]);
        cur[s][0] = nxtb[s][0]; cur[s][1] = nxtb[s][1];
        nxtb[s][0] = p0; nxtb[s][1] = p1;
      }
      ap += 4;
    }
    float sck = __ldg(scales + kb);
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      acc[s] += __shfl_xor_sync(0xffffffffu, acc[s], 1);
      if (half == 0) my_acc[s] = fmaf(sck, (float)acc[s], my_acc[s]);
    }
  }
  if (half == 0) {
    smem[warp][row][0] = my_acc[0];
    smem[warp][row][1] = my_acc[1];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 32; idx += (int)blockDim.x) {
    int s = idx >> 4, r = idx & 15;
    float sum = 0.0f;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++) sum += smem[w2][r][s];
    float sr = __ldg(s_row + (size_t)(i + s) * 16 + r);
    out[(size_t)(i + s) * 16 + r] = sr * unit * (sum - centre * (float)centre_term[0]);
  }
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_m1_batch_fq1(M1BatchArgs args, const uint32_t* a, const float* sc, const double* ct,
                   int N, int K, size_t as, size_t ss, size_t cs, size_t os, float* o) {
  fitq2_m1_x2_batch_impl<2, 4>(args, a, sc, ct, N, K, as, ss, cs, os, o);
}
extern "C" __global__ void __launch_bounds__(128)
fitq2_m1_batch_fq1p5(M1BatchArgs args, const uint32_t* a, const float* sc, const double* ct,
                     int N, int K, size_t as, size_t ss, size_t cs, size_t os, float* o) {
  fitq2_m1_x2_batch_impl<4, 4>(args, a, sc, ct, N, K, as, ss, cs, os, o);
}

// Batched unrotate (sign_first = 0: y = s_out * H_128(x)) across n_exp <= 6 experts in ONE launch!
extern "C" __global__ void __launch_bounds__(128)
fitq2_had128_unrot_batch(float* __restrict__ buf, M1BatchArgs args, int cols, size_t row_stride) {
  __shared__ float sh[128];
  const int b = blockIdx.x;
  const int e = blockIdx.y;
  const float* signs = args.signs[e];
  if (signs == nullptr) return;
  const int t = threadIdx.x;
  const int off = b * 128 + t;
  if (off >= cols) return;
  float* xp = buf + (size_t)e * row_stride;
  sh[t] = xp[off];
  __syncthreads();
  for (int step = 1; step < 128; step <<= 1) {
    int mate = t ^ step;
    float o = sh[mate];
    __syncthreads();
    sh[t] = (t < mate) ? (sh[t] + o) : (o - sh[t]);
    __syncthreads();
  }
  xp[off] = sh[t] * 0.08838834764831845f * __ldg(signs + off);
}

// Batched M=1 SwiGLU + dn_in_signs + H_128 + A8 block-128 quant + atomicAdd(ct[e])!
// Grid: (pad_k/128, n_exp, 1) -> 120 blocks on 68 SMs instead of 20 blocks (29% GPU util)!
extern "C" __global__ void __launch_bounds__(128)
fitq2_swiglu_had128_quant_m1_batch(const float* __restrict__ gu_base,
                                   const float* __restrict__ wts,
                                   M1BatchArgs args,
                                   unsigned int* __restrict__ a32_base,
                                   float* __restrict__ scales_base,
                                   int* __restrict__ suma_base,
                                   double* __restrict__ ct_base,
                                   int inter, int pad_k, float lim) {
  __shared__ float sh[128];
  __shared__ float sh_abs[128];
  __shared__ int sh_q[128];
  __shared__ int s_sum[4];
  const int b = blockIdx.x;
  const int e = blockIdx.y;
  const int t = threadIdx.x;
  const int off = b * 128 + t;
  if (off >= pad_k) return;
  const float* gu = gu_base + (size_t)e * (2 * inter);
  const float* dn_in_signs = args.signs[e];
  unsigned int* a32_out = a32_base + (size_t)e * (pad_k >> 2);
  float* scales_out = scales_base + (size_t)e * (pad_k >> 7);
  int* suma_out = suma_base + (size_t)e * (pad_k >> 7);
  double* ct_out = ct_base + e;
  const float wt = __ldg(wts + e);
  const float inv_s = 0.08838834764831845f;

  float v = 0.0f;
  if (off < inter) {
    float g = fminf(__ldg(gu + off), lim);
    float u = fminf(fmaxf(__ldg(gu + inter + off), -lim), lim);
    float m = fq2_round_bf16_d((g / (1.0f + expf(-g))) * u * wt);
    v = m * __ldg(dn_in_signs + off);
  }
  sh[t] = v;
  __syncthreads();
  for (int step = 1; step < 128; step <<= 1) {
    int mate = t ^ step;
    float o = sh[mate];
    __syncthreads();
    sh[t] = (t < mate) ? (sh[t] + o) : (o - sh[t]);
    __syncthreads();
  }
  float rot = sh[t] * inv_s;
  sh_abs[t] = fabsf(rot);
  __syncthreads();
  for (int s = 64; s > 0; s >>= 1) {
    if (t < s) sh_abs[t] = fmaxf(sh_abs[t], sh_abs[t + s]);
    __syncthreads();
  }
  float amax = fmaxf(sh_abs[0], 1e-8f);
  float scale = amax / 127.0f;
  float s_inv = 127.0f / amax;
  int q = (int)fminf(127.0f, fmaxf(-127.0f, rintf(rot * s_inv)));
  sh_q[t] = q;
  __syncthreads();
  if (t < 32) {
    unsigned int w = ((unsigned int)(sh_q[t * 4 + 0] & 0xFF))
                   | ((unsigned int)(sh_q[t * 4 + 1] & 0xFF) << 8)
                   | ((unsigned int)(sh_q[t * 4 + 2] & 0xFF) << 16)
                   | ((unsigned int)(sh_q[t * 4 + 3] & 0xFF) << 24);
    a32_out[b * 32 + t] = w;
  }
  int lane = t & 31, wid = t >> 5;
  int qs = q;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) qs += __shfl_xor_sync(0xffffffffu, qs, o);
  if (lane == 0) s_sum[wid] = qs;
  __syncthreads();
  if (t == 0) {
    int total_sum = s_sum[0] + s_sum[1] + s_sum[2] + s_sum[3];
    scales_out[b] = scale;
    suma_out[b] = total_sum;
    atomicAdd(ct_out, (double)total_sum * (double)scale);
  }
}

// Fused unrotate + sum ALL n_exp <= 6 experts' down outputs into moe_y in ONE launch!
extern "C" __global__ void __launch_bounds__(128)
fitq2_unrot_reduce_m1_batch(const float* __restrict__ dn_base,
                            M1BatchArgs args,
                            float* __restrict__ moe_y,
                            int dim, int n_exp) {
  __shared__ float sh[128];
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int off = b * 128 + t;
  if (off >= dim) return;
  float acc = 0.0f;
  for (int e = 0; e < n_exp; e++) {
    const float* xp = dn_base + (size_t)e * dim;
    const float* signs = args.signs[e];
    if (signs != nullptr) {
      sh[t] = xp[off];
      __syncthreads();
      for (int step = 1; step < 128; step <<= 1) {
        int mate = t ^ step;
        float o = sh[mate];
        __syncthreads();
        sh[t] = (t < mate) ? (sh[t] + o) : (o - sh[t]);
        __syncthreads();
      }
      acc += sh[t] * 0.08838834764831845f * __ldg(signs + off);
      __syncthreads();
    } else {
      acc += xp[off];
    }
  }
  moe_y[off] += acc;
}

// Cross-token batched B=1 routed experts: up to 6 arbitrary (token, expert) pairs in ONE launch!
// Eliminates per-token htod_sync stalls and lifts ne=1..3 tail waves to full ne=6 waves (864/960 blocks).
struct __align__(8) M1XTokArgs {
  const uint32_t* streams[6];
  const float* srow[6];
  const float* signs[6];
  float unit[6];
  float centre[6];
  int tok[6];
};

template <int CODE, int WARPS>
__device__ __forceinline__ void
fitq2_m1_x2_xtok_batch_impl(M1XTokArgs args,
                            const uint32_t* __restrict__ a32_base,
                            const float* __restrict__ scales_base,
                            const double* __restrict__ ct_base,
                            int N, int K,
                            size_t a32_stride, size_t scales_stride, size_t ct_stride,
                            size_t out_stride,
                            float* __restrict__ out_base) {
  constexpr int W = (CODE == 2) ? 8 : (CODE == 3) ? 10 : 12;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = (blockIdx.x << 1);
  const int e = blockIdx.y;
  const int ti = args.tok[e];
  const int num_ntiles = N >> 4;
  const int ntg = K >> 4;
  const uint32_t* wtiles = args.streams[e];
  const float* s_row = args.srow[e];
  const float unit = args.unit[e];
  const float centre = args.centre[e];
  const uint32_t* a32 = a32_base + (size_t)ti * a32_stride;
  const float* scales = scales_base + (size_t)ti * scales_stride;
  const double* centre_term = ct_base + (size_t)ti * ct_stride;
  float* out = out_base + (size_t)e * out_stride;

  const int per = ntg / WARPS;
  const int j0 = warp * per;
  const int row = lane >> 1;
  const int half = lane & 1;
  int idx1, nxt1, off1;
  uint32_t K0v1, K1v1;
  step_params<CODE>(lane, idx1, nxt1, off1, K0v1, K1v1);
  __shared__ float smem[WARPS][16][2];
  const size_t stride_j = (size_t)num_ntiles * W;
  uint32_t cur[2][2], nxtb[2][2];
  #pragma unroll
  for (int s = 0; s < 2; s++) {
    const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
    cur[s][0] = __ldg(wp + idx1); cur[s][1] = __ldg(wp + nxt1);
    if (j0 + 1 < j0 + per) {
      nxtb[s][0] = __ldg(wp + stride_j + idx1); nxtb[s][1] = __ldg(wp + stride_j + nxt1);
    } else { nxtb[s][0] = cur[s][0]; nxtb[s][1] = cur[s][1]; }
  }
  const uint32_t* ap = a32 + (size_t)j0 * 4;
  float my_acc[2] = {0.0f, 0.0f};
  for (int kb = j0 >> 3; kb < (j0 + per) >> 3; kb++) {
    int acc[2] = {0, 0};
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      int a0 = (int)__ldg(ap + 2 * half);
      int a1 = (int)__ldg(ap + 2 * half + 1);
      #pragma unroll
      for (int s = 0; s < 2; s++) {
        uint32_t p0 = cur[s][0], p1 = cur[s][1];
        const int abs_kt = (kb << 3) + kt;
        if (abs_kt + 2 < j0 + per) {
          const uint32_t* wp = wtiles + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                               + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)(i + s) * W;
          p0 = __ldg(wp + idx1); p1 = __ldg(wp + nxt1);
        }
        uint32_t q1, q2;
        decode_quad_pair<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, q1, q2);
        acc[s] = __dp4a((int)q1, a0, acc[s]);
        acc[s] = __dp4a((int)q2, a1, acc[s]);
        cur[s][0] = nxtb[s][0]; cur[s][1] = nxtb[s][1];
        nxtb[s][0] = p0; nxtb[s][1] = p1;
      }
      ap += 4;
    }
    float sck = __ldg(scales + kb);
    #pragma unroll
    for (int s = 0; s < 2; s++) {
      acc[s] += __shfl_xor_sync(0xffffffffu, acc[s], 1);
      if (half == 0) my_acc[s] = fmaf(sck, (float)acc[s], my_acc[s]);
    }
  }
  if (half == 0) {
    smem[warp][row][0] = my_acc[0];
    smem[warp][row][1] = my_acc[1];
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < 32; idx += (int)blockDim.x) {
    int s = idx >> 4, r = idx & 15;
    float sum = 0.0f;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++) sum += smem[w2][r][s];
    float sr = __ldg(s_row + (size_t)(i + s) * 16 + r);
    out[(size_t)(i + s) * 16 + r] = sr * unit * (sum - centre * (float)centre_term[0]);
  }
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_m1_xtok_batch_fq1(M1XTokArgs args, const uint32_t* a, const float* sc, const double* ct,
                        int N, int K, size_t as, size_t ss, size_t cs, size_t os, float* o) {
  fitq2_m1_x2_xtok_batch_impl<2, 4>(args, a, sc, ct, N, K, as, ss, cs, os, o);
}
extern "C" __global__ void __launch_bounds__(128)
fitq2_m1_xtok_batch_fq1p5(M1XTokArgs args, const uint32_t* a, const float* sc, const double* ct,
                          int N, int K, size_t as, size_t ss, size_t cs, size_t os, float* o) {
  fitq2_m1_x2_xtok_batch_impl<4, 4>(args, a, sc, ct, N, K, as, ss, cs, os, o);
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_unrot_reduce_m1_xtok_batch(const float* __restrict__ dn_base,
                                 M1XTokArgs args,
                                 float* __restrict__ moe_y,
                                 int dim, int n_exp) {
  __shared__ float sh[128];
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int off = b * 128 + t;
  if (off >= dim) return;
  for (int e = 0; e < n_exp; e++) {
    const float* xp = dn_base + (size_t)e * dim;
    const float* signs = args.signs[e];
    float v;
    if (signs != nullptr) {
      sh[t] = xp[off];
      __syncthreads();
      for (int step = 1; step < 128; step <<= 1) {
        int mate = t ^ step;
        float o = sh[mate];
        __syncthreads();
        sh[t] = (t < mate) ? (sh[t] + o) : (o - sh[t]);
        __syncthreads();
      }
      v = sh[t] * 0.08838834764831845f * __ldg(signs + off);
      __syncthreads();
    } else {
      v = xp[off];
    }
    moe_y[(size_t)args.tok[e] * dim + off] += v;
  }
}

// ---------------------------------------------------------------------------
// opt18: Multi-expert batched M=8 xnv (B=2,4,8 decode!) — grid=(N/32, ne<=6)!
// Fixes 12.5% SM occupancy (72/80 blocks at 1.06 blocks/SM -> 864/960 blocks!)
// and cuts ~60 launches per 6 experts down to ~7 using idle dense_w_f16 scratch!
// ---------------------------------------------------------------------------
template <int CODE, int WARPS, int XTILES>
__device__ __forceinline__ void
fitq2_m8_xnv_batch_impl(M1BatchArgs args,
                        const uint32_t* __restrict__ bp_base,
                        const float* __restrict__ scales_base,
                        const double* __restrict__ ct_base,
                        int N, int K,
                        size_t bp_stride, size_t scales_stride, size_t ct_stride,
                        size_t out_stride,
                        float* __restrict__ out_base) {
  constexpr int W = (CODE == 2) ? 8 : (CODE == 3) ? 10 : 12;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x * XTILES;
  const int e = blockIdx.y;
  const int num_ntiles = N >> 4;
  const int num_kb = K >> 7;
  const int ntg = K >> 4;
  const uint32_t* wtiles = args.streams[e];
  const float* s_row = args.srow[e];
  const float unit = args.unit[e];
  const float centre = args.centre[e];
  const uint32_t* bp = bp_base + (size_t)e * bp_stride;
  const float* scales = scales_base + (size_t)e * scales_stride;
  const double* centre_term = ct_base + (size_t)e * ct_stride;
  float* out = out_base + (size_t)e * out_stride;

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
  __shared__ float smem[WARPS][XTILES][16][8];
  const size_t stride_j = (size_t)num_ntiles * W;
  uint32_t cur[XTILES][4], nxt_buf[XTILES][4];
  #pragma unroll
  for (int s = 0; s < XTILES; s++) {
    const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
    cur[s][0] = __ldg(wp + idx1); cur[s][1] = __ldg(wp + nxt1);
    cur[s][2] = __ldg(wp + idx2); cur[s][3] = __ldg(wp + nxt2);
    if (j0 + 1 < j0 + per) {
      nxt_buf[s][0] = __ldg(wp + stride_j + idx1); nxt_buf[s][1] = __ldg(wp + stride_j + nxt1);
      nxt_buf[s][2] = __ldg(wp + stride_j + idx2); nxt_buf[s][3] = __ldg(wp + stride_j + nxt2);
    } else {
      nxt_buf[s][0] = cur[s][0]; nxt_buf[s][1] = cur[s][1];
      nxt_buf[s][2] = cur[s][2]; nxt_buf[s][3] = cur[s][3];
    }
  }
  float facc[XTILES][4];
  #pragma unroll
  for (int s = 0; s < XTILES; s++) facc[s][0] = facc[s][1] = facc[s][2] = facc[s][3] = 0.0f;
  for (int kb = j0 >> 3; kb < (j0 + per) >> 3; kb++) {
    int32_t d[XTILES][4];
    #pragma unroll
    for (int s = 0; s < XTILES; s++) d[s][0] = d[s][1] = d[s][2] = d[s][3] = 0;
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      uint32_t b = __ldg(bpp); bpp += 32;
      #pragma unroll
      for (int s = 0; s < XTILES; s++) {
        uint32_t a_lo = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, qi_lo);
        uint32_t a_hi = decode_quad<CODE>(cur[s][2], cur[s][3], off2, K0v2, K1v2, qi_hi);
        int32_t lo[2] = {d[s][0], d[s][1]}, hi[2] = {d[s][2], d[s][3]};
        mma_m8n8k16(lo, b, a_lo, lo);
        mma_m8n8k16(hi, b, a_hi, hi);
        d[s][0] = lo[0]; d[s][1] = lo[1]; d[s][2] = hi[0]; d[s][3] = hi[1];
        uint32_t p[4] = {cur[s][0], cur[s][1], cur[s][2], cur[s][3]};
        const int abs_kt = (kb << 3) + kt;
        if (abs_kt + 2 < j0 + per) {
          const uint32_t* wp = wtiles + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                               + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)(i + s) * W;
          p[0] = __ldg(wp + idx1); p[1] = __ldg(wp + nxt1);
          p[2] = __ldg(wp + idx2); p[3] = __ldg(wp + nxt2);
        }
        cur[s][0] = nxt_buf[s][0]; cur[s][1] = nxt_buf[s][1];
        cur[s][2] = nxt_buf[s][2]; cur[s][3] = nxt_buf[s][3];
        nxt_buf[s][0] = p[0]; nxt_buf[s][1] = p[1];
        nxt_buf[s][2] = p[2]; nxt_buf[s][3] = p[3];
      }
    }
    float sc = __ldg(scales + (size_t)g * num_kb + kb);
    #pragma unroll
    for (int s = 0; s < XTILES; s++)
      #pragma unroll
      for (int k = 0; k < 4; k++) facc[s][k] = fmaf(sc, (float)d[s][k], facc[s][k]);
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
    float sum = 0.0f;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++) sum += smem[w2][s][r][tok];
    float sr = __ldg(s_row + (size_t)(i + s) * 16 + r);
    out[(size_t)tok * N + (size_t)(i + s) * 16 + r] =
        sr * unit * (sum - centre * (float)centre_term[tok]);
  }
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_m8_batch_fq1(M1BatchArgs args, const uint32_t* bp, const float* sc, const double* ct,
                   int N, int K, size_t bs, size_t ss, size_t cs, size_t os, float* o) {
  fitq2_m8_xnv_batch_impl<2, 4, 2>(args, bp, sc, ct, N, K, bs, ss, cs, os, o);
}
extern "C" __global__ void __launch_bounds__(128)
fitq2_m8_batch_fq1p5(M1BatchArgs args, const uint32_t* bp, const float* sc, const double* ct,
                     int N, int K, size_t bs, size_t ss, size_t cs, size_t os, float* o) {
  fitq2_m8_xnv_batch_impl<4, 4, 2>(args, bp, sc, ct, N, K, bs, ss, cs, os, o);
}

// Batched had128 with per-expert signs across (cols/128, 8, ne).
// sign_first == 1: y = H_128(s_in * x) with zero-padding from in_cols -> pad_cols
// sign_first == 0: y = s_out * H_128(x) in-place (in_cols == pad_cols)
extern "C" __global__ void __launch_bounds__(32)
fitq2_had128_sign_batch_m8(const float* __restrict__ x_base,
                           M1BatchArgs args,
                           float* __restrict__ y_base,
                           int in_cols, int pad_cols, int sign_first) {
  const int b = blockIdx.x;
  const int r = blockIdx.y; // 0..7
  const int e = blockIdx.z; // 0..ne-1
  const float* signs = args.signs[e];
  if (signs == nullptr) return;
  const int lane = threadIdx.x & 31;
  const int off = b * 128 + lane * 4;
  if (off >= pad_cols) return;
  float4* yp = reinterpret_cast<float4*>(y_base + ((size_t)e * 8 + r) * pad_cols + off);
  if (off >= in_cols) {
    yp[0] = make_float4(0.f, 0.f, 0.f, 0.f);
    return;
  }
  float4 v = reinterpret_cast<const float4*>(x_base + ((size_t)e * 8 + r) * in_cols + off)[0];
  float4 s = __ldg(reinterpret_cast<const float4*>(signs + off));
  if (sign_first) { v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w; }
  v = had128_warp_f4(v);
  const float inv = 0.08838834764831845f;
  v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
  if (!sign_first) { v.x *= s.x; v.y *= s.y; v.z *= s.z; v.w *= s.w; }
  yp[0] = v;
}

// Batched SwiGLU for ne experts x 8 rows with per-expert shared wts[r]
extern "C" __global__ void __launch_bounds__(256)
fitq2_swiglu_m8_batch(const float* __restrict__ gu_base,
                      const float* __restrict__ wts_base,
                      float* __restrict__ mid_base,
                      int ne, int inter, float lim) {
  int idx = blockIdx.x * 256 + threadIdx.x;
  int total = ne * 8 * inter;
  if (idx >= total) return;
  int j = idx % inter;
  int tmp = idx / inter;
  int r = tmp & 7;
  int e = tmp >> 3;
  const float* gu = gu_base + ((size_t)e * 8 + r) * (2 * inter);
  float g = fminf(gu[j], lim);
  float u = fminf(fmaxf(gu[inter + j], -lim), lim);
  float wt = __ldg(wts_base + (size_t)e * 8 + r);
  mid_base[idx] = fq2_round_bf16_d((g / (1.0f + expf(-g))) * u * wt);
}

// Scatter-add ne experts x n_valid rows from dn_base into moe_y[idx[r], :] in ONE launch!
extern "C" __global__ void __launch_bounds__(256)
fitq2_scatter_add_m8_batch(const float* __restrict__ dn_base,
                           const int* __restrict__ idx_row,
                           float* __restrict__ moe_y,
                           int ne, int n_valid, int dim) {
  int c = blockIdx.x * 256 + threadIdx.x;
  int r = blockIdx.y;
  if (r >= n_valid || c >= dim) return;
  float acc = 0.0f;
  for (int e = 0; e < ne; e++) {
    acc += dn_base[((size_t)e * 8 + r) * dim + c];
  }
  atomicAdd(&moe_y[(size_t)idx_row[r] * dim + c], acc);
}

// ---------------------------------------------------------------------------
// opt26: 1-warp/row dp4a GEMV (4x more blocks on 68 SMs for out <= 1280!)
// Fixes under-occupied gate_w (96->384), wkv (128->512), wo_a (256->1024), wq_a (320->1280).
// ---------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(32)
fitq2_gemv_i8_dp4a_1r(const signed char* __restrict__ w,
                      const __half* __restrict__ w_scale,
                      const signed char* __restrict__ x_q,
                      const float* __restrict__ x_s,
                      float* __restrict__ y,
                      int out, int inp, int rows, int n_groups, int y_stride) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  if (row >= out) return;
  const uint4* w16 = reinterpret_cast<const uint4*>(w + (size_t)row * inp);
  const __half* ws_row = w_scale + (size_t)row * n_groups;
  const int grp_off = lane >> 3;
  const int sub = lane & 7;
  if (rows == 1) {
    const uint4* x16 = reinterpret_cast<const uint4*>(x_q);
    float acc = 0.0f;
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 wi = __ldg(w16 + idx);
      uint4 xi = __ldg(x16 + idx);
      int dot = __dp4a((int)wi.x, (int)xi.x, __dp4a((int)wi.y, (int)xi.y, __dp4a((int)wi.z, (int)xi.z, __dp4a((int)wi.w, (int)xi.w, 0))));
      acc = fmaf((float)dot, __half2float(__ldg(ws_row + g)) * __ldg(x_s + g), acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) y[row] = acc;
    return;
  }
  if (rows == 8) {
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 wi = __ldg(w16 + idx);
      float ws = __half2float(__ldg(ws_row + g));
      {
        uint4 i0=__ldg(reinterpret_cast<const uint4*>(x_q + 0*(size_t)inp)+idx);
        uint4 i1=__ldg(reinterpret_cast<const uint4*>(x_q + 1*(size_t)inp)+idx);
        uint4 i2=__ldg(reinterpret_cast<const uint4*>(x_q + 2*(size_t)inp)+idx);
        uint4 i3=__ldg(reinterpret_cast<const uint4*>(x_q + 3*(size_t)inp)+idx);
        a0=fmaf((float)__dp4a((int)wi.x,(int)i0.x,__dp4a((int)wi.y,(int)i0.y,__dp4a((int)wi.z,(int)i0.z,__dp4a((int)wi.w,(int)i0.w,0)))),ws*__ldg(x_s+0*n_groups+g),a0);
        a1=fmaf((float)__dp4a((int)wi.x,(int)i1.x,__dp4a((int)wi.y,(int)i1.y,__dp4a((int)wi.z,(int)i1.z,__dp4a((int)wi.w,(int)i1.w,0)))),ws*__ldg(x_s+1*n_groups+g),a1);
        a2=fmaf((float)__dp4a((int)wi.x,(int)i2.x,__dp4a((int)wi.y,(int)i2.y,__dp4a((int)wi.z,(int)i2.z,__dp4a((int)wi.w,(int)i2.w,0)))),ws*__ldg(x_s+2*n_groups+g),a2);
        a3=fmaf((float)__dp4a((int)wi.x,(int)i3.x,__dp4a((int)wi.y,(int)i3.y,__dp4a((int)wi.z,(int)i3.z,__dp4a((int)wi.w,(int)i3.w,0)))),ws*__ldg(x_s+3*n_groups+g),a3);
      }
      {
        uint4 i4=__ldg(reinterpret_cast<const uint4*>(x_q + 4*(size_t)inp)+idx);
        uint4 i5=__ldg(reinterpret_cast<const uint4*>(x_q + 5*(size_t)inp)+idx);
        uint4 i6=__ldg(reinterpret_cast<const uint4*>(x_q + 6*(size_t)inp)+idx);
        uint4 i7=__ldg(reinterpret_cast<const uint4*>(x_q + 7*(size_t)inp)+idx);
        a4=fmaf((float)__dp4a((int)wi.x,(int)i4.x,__dp4a((int)wi.y,(int)i4.y,__dp4a((int)wi.z,(int)i4.z,__dp4a((int)wi.w,(int)i4.w,0)))),ws*__ldg(x_s+4*n_groups+g),a4);
        a5=fmaf((float)__dp4a((int)wi.x,(int)i5.x,__dp4a((int)wi.y,(int)i5.y,__dp4a((int)wi.z,(int)i5.z,__dp4a((int)wi.w,(int)i5.w,0)))),ws*__ldg(x_s+5*n_groups+g),a5);
        a6=fmaf((float)__dp4a((int)wi.x,(int)i6.x,__dp4a((int)wi.y,(int)i6.y,__dp4a((int)wi.z,(int)i6.z,__dp4a((int)wi.w,(int)i6.w,0)))),ws*__ldg(x_s+6*n_groups+g),a6);
        a7=fmaf((float)__dp4a((int)wi.x,(int)i7.x,__dp4a((int)wi.y,(int)i7.y,__dp4a((int)wi.z,(int)i7.z,__dp4a((int)wi.w,(int)i7.w,0)))),ws*__ldg(x_s+7*n_groups+g),a7);
      }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0+=__shfl_xor_sync(0xffffffffu,a0,o); a1+=__shfl_xor_sync(0xffffffffu,a1,o);
      a2+=__shfl_xor_sync(0xffffffffu,a2,o); a3+=__shfl_xor_sync(0xffffffffu,a3,o);
      a4+=__shfl_xor_sync(0xffffffffu,a4,o); a5+=__shfl_xor_sync(0xffffffffu,a5,o);
      a6+=__shfl_xor_sync(0xffffffffu,a6,o); a7+=__shfl_xor_sync(0xffffffffu,a7,o);
    }
    if (lane == 0) {
      y[0*y_stride+row]=a0; y[1*y_stride+row]=a1; y[2*y_stride+row]=a2; y[3*y_stride+row]=a3;
      y[4*y_stride+row]=a4; y[5*y_stride+row]=a5; y[6*y_stride+row]=a6; y[7*y_stride+row]=a7;
    }
    return;
  }
  float acc[8];
  #pragma unroll
  for (int r = 0; r < 8; r++) acc[r] = 0.0f;
  for (int g = grp_off; g < n_groups; g += 4) {
    int idx = g * 8 + sub;
    uint4 wi = __ldg(w16 + idx);
    float ws = __half2float(__ldg(ws_row + g));
    for (int r = 0; r < rows; r++) {
      uint4 xi = __ldg(reinterpret_cast<const uint4*>(x_q + (size_t)r * inp) + idx);
      int dot = __dp4a((int)wi.x,(int)xi.x,__dp4a((int)wi.y,(int)xi.y,__dp4a((int)wi.z,(int)xi.z,__dp4a((int)wi.w,(int)xi.w,0))));
      acc[r] = fmaf((float)dot, ws * __ldg(x_s + (size_t)r * n_groups + g), acc[r]);
    }
  }
  for (int r = 0; r < rows; r++) {
    float v = acc[r];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) y[(size_t)r * y_stride + row] = v;
  }
}

// opt28: 1-warp/row dp4a GEMV with explicit x_stride & xs_stride (enables 1 quant_x_i8 for B=2..8 wo_a!)
extern "C" __global__ void __launch_bounds__(32)
fitq2_gemv_i8_dp4a_1r_xstr(const signed char* __restrict__ w,
                           const __half* __restrict__ w_scale,
                           const signed char* __restrict__ x_q,
                           const float* __restrict__ x_s,
                           float* __restrict__ y,
                           int out, int inp, int rows, int n_groups, int y_stride,
                           int x_stride, int xs_stride) {
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  if (row >= out) return;
  const uint4* w16 = reinterpret_cast<const uint4*>(w + (size_t)row * inp);
  const __half* ws_row = w_scale + (size_t)row * n_groups;
  const int grp_off = lane >> 3;
  const int sub = lane & 7;
  if (rows == 8) {
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 wi = __ldg(w16 + idx);
      float ws = __half2float(__ldg(ws_row + g));
      {
        uint4 i0=__ldg(reinterpret_cast<const uint4*>(x_q + 0*(size_t)x_stride)+idx);
        uint4 i1=__ldg(reinterpret_cast<const uint4*>(x_q + 1*(size_t)x_stride)+idx);
        uint4 i2=__ldg(reinterpret_cast<const uint4*>(x_q + 2*(size_t)x_stride)+idx);
        uint4 i3=__ldg(reinterpret_cast<const uint4*>(x_q + 3*(size_t)x_stride)+idx);
        a0=fmaf((float)__dp4a((int)wi.x,(int)i0.x,__dp4a((int)wi.y,(int)i0.y,__dp4a((int)wi.z,(int)i0.z,__dp4a((int)wi.w,(int)i0.w,0)))),ws*__ldg(x_s+0*xs_stride+g),a0);
        a1=fmaf((float)__dp4a((int)wi.x,(int)i1.x,__dp4a((int)wi.y,(int)i1.y,__dp4a((int)wi.z,(int)i1.z,__dp4a((int)wi.w,(int)i1.w,0)))),ws*__ldg(x_s+1*xs_stride+g),a1);
        a2=fmaf((float)__dp4a((int)wi.x,(int)i2.x,__dp4a((int)wi.y,(int)i2.y,__dp4a((int)wi.z,(int)i2.z,__dp4a((int)wi.w,(int)i2.w,0)))),ws*__ldg(x_s+2*xs_stride+g),a2);
        a3=fmaf((float)__dp4a((int)wi.x,(int)i3.x,__dp4a((int)wi.y,(int)i3.y,__dp4a((int)wi.z,(int)i3.z,__dp4a((int)wi.w,(int)i3.w,0)))),ws*__ldg(x_s+3*xs_stride+g),a3);
      }
      {
        uint4 i4=__ldg(reinterpret_cast<const uint4*>(x_q + 4*(size_t)x_stride)+idx);
        uint4 i5=__ldg(reinterpret_cast<const uint4*>(x_q + 5*(size_t)x_stride)+idx);
        uint4 i6=__ldg(reinterpret_cast<const uint4*>(x_q + 6*(size_t)x_stride)+idx);
        uint4 i7=__ldg(reinterpret_cast<const uint4*>(x_q + 7*(size_t)x_stride)+idx);
        a4=fmaf((float)__dp4a((int)wi.x,(int)i4.x,__dp4a((int)wi.y,(int)i4.y,__dp4a((int)wi.z,(int)i4.z,__dp4a((int)wi.w,(int)i4.w,0)))),ws*__ldg(x_s+4*xs_stride+g),a4);
        a5=fmaf((float)__dp4a((int)wi.x,(int)i5.x,__dp4a((int)wi.y,(int)i5.y,__dp4a((int)wi.z,(int)i5.z,__dp4a((int)wi.w,(int)i5.w,0)))),ws*__ldg(x_s+5*xs_stride+g),a5);
        a6=fmaf((float)__dp4a((int)wi.x,(int)i6.x,__dp4a((int)wi.y,(int)i6.y,__dp4a((int)wi.z,(int)i6.z,__dp4a((int)wi.w,(int)i6.w,0)))),ws*__ldg(x_s+6*xs_stride+g),a6);
        a7=fmaf((float)__dp4a((int)wi.x,(int)i7.x,__dp4a((int)wi.y,(int)i7.y,__dp4a((int)wi.z,(int)i7.z,__dp4a((int)wi.w,(int)i7.w,0)))),ws*__ldg(x_s+7*xs_stride+g),a7);
      }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      a0+=__shfl_xor_sync(0xffffffffu,a0,o); a1+=__shfl_xor_sync(0xffffffffu,a1,o);
      a2+=__shfl_xor_sync(0xffffffffu,a2,o); a3+=__shfl_xor_sync(0xffffffffu,a3,o);
      a4+=__shfl_xor_sync(0xffffffffu,a4,o); a5+=__shfl_xor_sync(0xffffffffu,a5,o);
      a6+=__shfl_xor_sync(0xffffffffu,a6,o); a7+=__shfl_xor_sync(0xffffffffu,a7,o);
    }
    if (lane == 0) {
      y[0*y_stride+row]=a0; y[1*y_stride+row]=a1; y[2*y_stride+row]=a2; y[3*y_stride+row]=a3;
      y[4*y_stride+row]=a4; y[5*y_stride+row]=a5; y[6*y_stride+row]=a6; y[7*y_stride+row]=a7;
    }
    return;
  }
  float acc[8];
  #pragma unroll
  for (int r = 0; r < 8; r++) acc[r] = 0.0f;
  for (int g = grp_off; g < n_groups; g += 4) {
    int idx = g * 8 + sub;
    uint4 wi = __ldg(w16 + idx);
    float ws = __half2float(__ldg(ws_row + g));
    for (int r = 0; r < rows; r++) {
      uint4 xi = __ldg(reinterpret_cast<const uint4*>(x_q + (size_t)r * x_stride) + idx);
      int dot = __dp4a((int)wi.x,(int)xi.x,__dp4a((int)wi.y,(int)xi.y,__dp4a((int)wi.z,(int)xi.z,__dp4a((int)wi.w,(int)xi.w,0))));
      acc[r] = fmaf((float)dot, ws * __ldg(x_s + (size_t)r * xs_stride + g), acc[r]);
    }
  }
  for (int r = 0; r < rows; r++) {
    float v = acc[r];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) y[(size_t)r * y_stride + row] = v;
  }
}

// Batched decode sparse attention across B<=8 streams in ONE launch: grid=(nh, B, 1)!
struct AttnBatchArgs {
  const __half* win_kv[8];
  const __half* comp_kv[8];
};

extern "C" __global__ void __launch_bounds__(128)
fitq2_attn_m1_batch_f32(const float* __restrict__ q_base,
                        AttnBatchArgs args, int win_cap,
                        int comp_cap,
                        const int* __restrict__ topk_base, int max_k,
                        const float* __restrict__ sinks,
                        float* __restrict__ out_base,
                        int nh, int hd, int t, int win_size, float scale) {
  const int h = blockIdx.x;
  const int s_i = blockIdx.y;
  if (h >= nh) return;
  const __half* win_kv = args.win_kv[s_i];
  const __half* comp_kv = args.comp_kv[s_i];
  const float* q = q_base + (size_t)s_i * nh * hd;
  float* out = out_base + (size_t)s_i * nh * hd;
  const int* topk = (topk_base != nullptr && max_k > 0) ? (topk_base + (size_t)s_i * max_k) : nullptr;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hd4 = hd >> 2;
  const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)h * hd);
  float4 qv[4], acc[4];
  #pragma unroll
  for (int e = 0; e < 4; e++) {
    int idx = lane + e * 32;
    qv[e] = (idx < hd4) ? qh4[idx] : make_float4(0.f, 0.f, 0.f, 0.f);
    acc[e] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  float mx = -1e30f;
  float den = 0.0f;
  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start + warp; pos <= t; pos += 4) {
    const __half* kv_row = win_kv + (size_t)(pos % win_cap) * hd;
    float4 kv_r[4];
    float dot = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
      dot = fmaf(qv[e].x, kv_r[e].x, dot); dot = fmaf(qv[e].y, kv_r[e].y, dot);
      dot = fmaf(qv[e].z, kv_r[e].z, dot); dot = fmaf(qv[e].w, kv_r[e].w, dot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    float sc = dot * scale;
    float nm = fmaxf(mx, sc);
    float al = (den > 0.f) ? __expf(mx - nm) : 0.f;
    float p = __expf(sc - nm);
    den = den * al + p; mx = nm;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      acc[e].x = acc[e].x * al + p * kv_r[e].x; acc[e].y = acc[e].y * al + p * kv_r[e].y;
      acc[e].z = acc[e].z * al + p * kv_r[e].z; acc[e].w = acc[e].w * al + p * kv_r[e].w;
    }
  }
  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    for (int ki = warp; ki < max_k; ki += 4) {
      int ci = __ldg(topk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const __half* kv_row = comp_kv + (size_t)ci * hd;
      float4 kv_r[4];
      float dot = 0.0f;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int idx = lane + e * 32;
        kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
        dot = fmaf(qv[e].x, kv_r[e].x, dot); dot = fmaf(qv[e].y, kv_r[e].y, dot);
        dot = fmaf(qv[e].z, kv_r[e].z, dot); dot = fmaf(qv[e].w, kv_r[e].w, dot);
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
      float sc = dot * scale;
      float nm = fmaxf(mx, sc);
      float al = (den > 0.f) ? __expf(mx - nm) : 0.f;
      float p = __expf(sc - nm);
      den = den * al + p; mx = nm;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        acc[e].x = acc[e].x * al + p * kv_r[e].x; acc[e].y = acc[e].y * al + p * kv_r[e].y;
        acc[e].z = acc[e].z * al + p * kv_r[e].z; acc[e].w = acc[e].w * al + p * kv_r[e].w;
      }
    }
  }
  __shared__ float s_mx[4];
  __shared__ float s_den[4];
  __shared__ float4 s_acc[4][128];
  if (lane == 0) { s_mx[warp] = mx; s_den[warp] = den; }
  #pragma unroll
  for (int e = 0; e < 4; e++) s_acc[warp][lane + e * 32] = acc[e];
  __syncthreads();
  if (warp == 0) {
    float gmx = sinks[h];
    for (int w = 0; w < 4; w++) if (s_den[w] > 0.f) gmx = fmaxf(gmx, s_mx[w]);
    float gden = __expf(sinks[h] - gmx);
    float w_sc[4];
    for (int w = 0; w < 4; w++) {
      w_sc[w] = (s_den[w] > 0.f) ? __expf(s_mx[w] - gmx) : 0.f;
      gden += s_den[w] * w_sc[w];
    }
    float inv = 1.0f / gden;
    float4* oh4 = reinterpret_cast<float4*>(out + (size_t)h * hd);
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      if (idx < hd4) {
        float x = 0.f, y = 0.f, z = 0.f, ww = 0.f;
        for (int w = 0; w < 4; w++) {
          float4 v = s_acc[w][idx];
          x = fmaf(v.x, w_sc[w], x); y = fmaf(v.y, w_sc[w], y);
          z = fmaf(v.z, w_sc[w], z); ww = fmaf(v.w, w_sc[w], ww);
        }
        oh4[idx] = make_float4(
            fq2_round_bf16_d(x * inv), fq2_round_bf16_d(y * inv),
            fq2_round_bf16_d(z * inv), fq2_round_bf16_d(ww * inv));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// opt29: 4-warp/block dp4a GEMV (breaks sm_75 16-blocks/SM = 50% occupancy cap!),
// multi-output-row 2out/4out (2x-4x less x_q L1 traffic on B=2..8!), batched wo_a,
// and 4-heads/block shared-KV MLA decode attention (4x less win_kv/comp_kv traffic!).
// ---------------------------------------------------------------------------

// Helper: 1 warp computes OUT_R consecutive output rows for `rows` batch rows (1, 2, 4, or 8).
template <int OUT_R>
__device__ __forceinline__ void
dp4a_multi_out_rows(const signed char* __restrict__ w,
                    const __half* __restrict__ w_scale,
                    const signed char* __restrict__ x_q,
                    const float* __restrict__ x_s,
                    float* __restrict__ y,
                    int row0, int out, int inp, int rows, int n_groups, int y_stride,
                    int x_stride, int xs_stride) {
  const int lane = threadIdx.x & 31;
  const int grp_off = lane >> 3;
  const int sub = lane & 7;
  const int valid = min(OUT_R, out - row0);
  if (valid <= 0) return;
  const uint4* wp[OUT_R];
  const __half* wsp[OUT_R];
  #pragma unroll
  for (int o = 0; o < OUT_R; o++) {
    int rr = (o < valid) ? (row0 + o) : row0;
    wp[o] = reinterpret_cast<const uint4*>(w + (size_t)rr * inp);
    wsp[o] = w_scale + (size_t)rr * n_groups;
  }
  if (rows == 1) {
    const uint4* x16 = reinterpret_cast<const uint4*>(x_q);
    float acc[OUT_R];
    #pragma unroll
    for (int o = 0; o < OUT_R; o++) acc[o] = 0.0f;
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 xi = __ldg(x16 + idx);
      float xs = __ldg(x_s + g);
      #pragma unroll
      for (int o = 0; o < OUT_R; o++) {
        uint4 wi = __ldg(wp[o] + idx);
        int dot = __dp4a((int)wi.x, (int)xi.x, __dp4a((int)wi.y, (int)xi.y, __dp4a((int)wi.z, (int)xi.z, __dp4a((int)wi.w, (int)xi.w, 0))));
        acc[o] = fmaf((float)dot, __half2float(__ldg(wsp[o] + g)) * xs, acc[o]);
      }
    }
    #pragma unroll
    for (int o = 0; o < OUT_R; o++) {
      float v = acc[o];
      #pragma unroll
      for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
      if (lane == 0 && o < valid) y[row0 + o] = v;
    }
    return;
  }
  if (rows == 8) {
    float a[OUT_R][8];
    #pragma unroll
    for (int o = 0; o < OUT_R; o++) {
      #pragma unroll
      for (int r = 0; r < 8; r++) a[o][r] = 0.0f;
    }
    for (int g = grp_off; g < n_groups; g += 4) {
      int idx = g * 8 + sub;
      uint4 wi[OUT_R];
      float ws[OUT_R];
      #pragma unroll
      for (int o = 0; o < OUT_R; o++) {
        wi[o] = __ldg(wp[o] + idx);
        ws[o] = __half2float(__ldg(wsp[o] + g));
      }
      {
        uint4 i0 = __ldg(reinterpret_cast<const uint4*>(x_q + 0 * (size_t)x_stride) + idx);
        uint4 i1 = __ldg(reinterpret_cast<const uint4*>(x_q + 1 * (size_t)x_stride) + idx);
        uint4 i2 = __ldg(reinterpret_cast<const uint4*>(x_q + 2 * (size_t)x_stride) + idx);
        uint4 i3 = __ldg(reinterpret_cast<const uint4*>(x_q + 3 * (size_t)x_stride) + idx);
        float s0 = __ldg(x_s + 0 * xs_stride + g);
        float s1 = __ldg(x_s + 1 * xs_stride + g);
        float s2 = __ldg(x_s + 2 * xs_stride + g);
        float s3 = __ldg(x_s + 3 * xs_stride + g);
        #pragma unroll
        for (int o = 0; o < OUT_R; o++) {
          uint4 wv = wi[o];
          float wsc = ws[o];
          a[o][0] = fmaf((float)__dp4a((int)wv.x,(int)i0.x,__dp4a((int)wv.y,(int)i0.y,__dp4a((int)wv.z,(int)i0.z,__dp4a((int)wv.w,(int)i0.w,0)))), wsc * s0, a[o][0]);
          a[o][1] = fmaf((float)__dp4a((int)wv.x,(int)i1.x,__dp4a((int)wv.y,(int)i1.y,__dp4a((int)wv.z,(int)i1.z,__dp4a((int)wv.w,(int)i1.w,0)))), wsc * s1, a[o][1]);
          a[o][2] = fmaf((float)__dp4a((int)wv.x,(int)i2.x,__dp4a((int)wv.y,(int)i2.y,__dp4a((int)wv.z,(int)i2.z,__dp4a((int)wv.w,(int)i2.w,0)))), wsc * s2, a[o][2]);
          a[o][3] = fmaf((float)__dp4a((int)wv.x,(int)i3.x,__dp4a((int)wv.y,(int)i3.y,__dp4a((int)wv.z,(int)i3.z,__dp4a((int)wv.w,(int)i3.w,0)))), wsc * s3, a[o][3]);
        }
      }
      {
        uint4 i4 = __ldg(reinterpret_cast<const uint4*>(x_q + 4 * (size_t)x_stride) + idx);
        uint4 i5 = __ldg(reinterpret_cast<const uint4*>(x_q + 5 * (size_t)x_stride) + idx);
        uint4 i6 = __ldg(reinterpret_cast<const uint4*>(x_q + 6 * (size_t)x_stride) + idx);
        uint4 i7 = __ldg(reinterpret_cast<const uint4*>(x_q + 7 * (size_t)x_stride) + idx);
        float s4 = __ldg(x_s + 4 * xs_stride + g);
        float s5 = __ldg(x_s + 5 * xs_stride + g);
        float s6 = __ldg(x_s + 6 * xs_stride + g);
        float s7 = __ldg(x_s + 7 * xs_stride + g);
        #pragma unroll
        for (int o = 0; o < OUT_R; o++) {
          uint4 wv = wi[o];
          float wsc = ws[o];
          a[o][4] = fmaf((float)__dp4a((int)wv.x,(int)i4.x,__dp4a((int)wv.y,(int)i4.y,__dp4a((int)wv.z,(int)i4.z,__dp4a((int)wv.w,(int)i4.w,0)))), wsc * s4, a[o][4]);
          a[o][5] = fmaf((float)__dp4a((int)wv.x,(int)i5.x,__dp4a((int)wv.y,(int)i5.y,__dp4a((int)wv.z,(int)i5.z,__dp4a((int)wv.w,(int)i5.w,0)))), wsc * s5, a[o][5]);
          a[o][6] = fmaf((float)__dp4a((int)wv.x,(int)i6.x,__dp4a((int)wv.y,(int)i6.y,__dp4a((int)wv.z,(int)i6.z,__dp4a((int)wv.w,(int)i6.w,0)))), wsc * s6, a[o][6]);
          a[o][7] = fmaf((float)__dp4a((int)wv.x,(int)i7.x,__dp4a((int)wv.y,(int)i7.y,__dp4a((int)wv.z,(int)i7.z,__dp4a((int)wv.w,(int)i7.w,0)))), wsc * s7, a[o][7]);
        }
      }
    }
    #pragma unroll
    for (int o = 0; o < OUT_R; o++) {
      #pragma unroll
      for (int r = 0; r < 8; r++) {
        float v = a[o][r];
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
        if (lane == 0 && o < valid) y[(size_t)r * y_stride + row0 + o] = v;
      }
    }
    return;
  }
  float a[OUT_R][8];
  #pragma unroll
  for (int o = 0; o < OUT_R; o++) {
    #pragma unroll
    for (int r = 0; r < 8; r++) a[o][r] = 0.0f;
  }
  for (int g = grp_off; g < n_groups; g += 4) {
    int idx = g * 8 + sub;
    uint4 wi[OUT_R];
    float ws[OUT_R];
    #pragma unroll
    for (int o = 0; o < OUT_R; o++) {
      wi[o] = __ldg(wp[o] + idx);
      ws[o] = __half2float(__ldg(wsp[o] + g));
    }
    for (int r = 0; r < rows; r++) {
      uint4 xi = __ldg(reinterpret_cast<const uint4*>(x_q + (size_t)r * x_stride) + idx);
      float xs = __ldg(x_s + (size_t)r * xs_stride + g);
      #pragma unroll
      for (int o = 0; o < OUT_R; o++) {
        uint4 wv = wi[o];
        int dot = __dp4a((int)wv.x,(int)xi.x,__dp4a((int)wv.y,(int)xi.y,__dp4a((int)wv.z,(int)xi.z,__dp4a((int)wv.w,(int)xi.w,0))));
        a[o][r] = fmaf((float)dot, ws[o] * xs, a[o][r]);
      }
    }
  }
  #pragma unroll
  for (int o = 0; o < OUT_R; o++) {
    for (int r = 0; r < rows; r++) {
      float v = a[o][r];
      #pragma unroll
      for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
      if (lane == 0 && o < valid) y[(size_t)r * y_stride + row0 + o] = v;
    }
  }
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_gemv_i8_dp4a_1r_4w(const signed char* __restrict__ w, const __half* __restrict__ w_scale,
                         const signed char* __restrict__ x_q, const float* __restrict__ x_s,
                         float* __restrict__ y, int out, int inp, int rows, int n_groups, int y_stride) {
  int row0 = blockIdx.x * 4 + (threadIdx.x >> 5);
  dp4a_multi_out_rows<1>(w, w_scale, x_q, x_s, y, row0, out, inp, rows, n_groups, y_stride, inp, n_groups);
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_gemv_i8_dp4a_2out_4w(const signed char* __restrict__ w, const __half* __restrict__ w_scale,
                           const signed char* __restrict__ x_q, const float* __restrict__ x_s,
                           float* __restrict__ y, int out, int inp, int rows, int n_groups, int y_stride) {
  int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 2;
  dp4a_multi_out_rows<2>(w, w_scale, x_q, x_s, y, row0, out, inp, rows, n_groups, y_stride, inp, n_groups);
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_gemv_i8_dp4a_4out_4w(const signed char* __restrict__ w, const __half* __restrict__ w_scale,
                           const signed char* __restrict__ x_q, const float* __restrict__ x_s,
                           float* __restrict__ y, int out, int inp, int rows, int n_groups, int y_stride) {
  int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 4;
  dp4a_multi_out_rows<4>(w, w_scale, x_q, x_s, y, row0, out, inp, rows, n_groups, y_stride, inp, n_groups);
}

struct __align__(8) WoAGroupArgs {
  const signed char* w[8];
  const __half* ws[8];
};

// opt33: OUT_R=8, W=2 (grid=(ceil(o_lora/16), o_groups), block=64) beats OUT_R=4/1 on 8x1024x4096 wo_a
// (150.4 -> 90.1 us in standalone sm_75 micro-bench: 1.67x faster by cutting 256 KiB x_q L1 thrashing!).
extern "C" __global__ void __launch_bounds__(64)
fitq2_gemv_i8_dp4a_wo_a_batch(WoAGroupArgs args,
                              const signed char* __restrict__ x_q_base,
                              const float* __restrict__ x_s_base,
                              float* __restrict__ y_base,
                              int o_lora, int gsz, int rows, int n_g,
                              int full_r, int full_o, int full_ng) {
  int gi = blockIdx.y;
  int row0 = (blockIdx.x * 2 + (threadIdx.x >> 5)) * 8;
  dp4a_multi_out_rows<8>(
      args.w[gi], args.ws[gi],
      x_q_base + (size_t)gi * gsz,
      x_s_base + (size_t)gi * n_g,
      y_base + (size_t)gi * o_lora,
      row0, o_lora, gsz, rows, n_g, full_r, full_o, full_ng);
}

// opt34: OUT_R=4, W=4 wo_a_batch for B=1..4 (avoids OUT_R=8 dynamic loop overhead at small B!)
extern "C" __global__ void __launch_bounds__(128)
fitq2_gemv_i8_dp4a_wo_a_batch_4(WoAGroupArgs args,
                                const signed char* __restrict__ x_q_base,
                                const float* __restrict__ x_s_base,
                                float* __restrict__ y_base,
                                int o_lora, int gsz, int rows, int n_g,
                                int full_r, int full_o, int full_ng) {
  int gi = blockIdx.y;
  int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * 4;
  dp4a_multi_out_rows<4>(
      args.w[gi], args.ws[gi],
      x_q_base + (size_t)gi * gsz,
      x_s_base + (size_t)gi * n_g,
      y_base + (size_t)gi * o_lora,
      row0, o_lora, gsz, rows, n_g, full_r, full_o, full_ng);
}

// opt30: Constant-pos0 RoPE across all B streams (forward or inverse) -> 33 -> 3 launches/layer!
extern "C" __global__ void fitq2_rope_batch_pos0(float* __restrict__ x, const float* __restrict__ freqs,
                                                 int rows, int heads, int hd, int rd, int pos0, int inverse) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int pairs = rd >> 1;
  int tot = rows * heads * pairs;
  if (idx >= tot) return;
  int p = idx % pairs;
  int tmp = idx / pairs;
  int h = tmp % heads;
  int r = tmp / heads;
  float ang = (float)pos0 * freqs[p];
  float s, c;
  sincosf(ang, &s, &c);
  if (inverse) s = -s;
  float* xp = x + ((size_t)r * heads + h) * hd + (hd - rd) + 2 * p;
  float a = xp[0], b = xp[1];
  xp[0] = a * c - b * s;
  xp[1] = a * s + b * c;
}

// opt30: Shared-h HC mixes part 1 — processes CPB rows j per block (24 in prefill, 6 in decode!)
// Eliminates 24x redundant reads of h[t, 0..hcd] (2,205 ms in B=8 prefill, 0.86 ms/step in decode!).
template <int CPB>
__device__ __forceinline__ void
fitq2_hc_mixes_p1_sh_impl(const float* __restrict__ fn, const float* __restrict__ h,
                          float* __restrict__ mix_out, int hcd, float eps) {
  const int j0 = blockIdx.x * CPB;
  const int t = blockIdx.y;
  const float4* x4 = reinterpret_cast<const float4*>(h + (size_t)t * hcd);
  const int n4 = hcd >> 2;
  float ss = 0.0f;
  float acc[CPB];
  #pragma unroll
  for (int c = 0; c < CPB; c++) acc[c] = 0.0f;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    float4 xv = __ldg(x4 + i);
    ss = fmaf(xv.x, xv.x, ss); ss = fmaf(xv.y, xv.y, ss);
    ss = fmaf(xv.z, xv.z, ss); ss = fmaf(xv.w, xv.w, ss);
    #pragma unroll
    for (int c = 0; c < CPB; c++) {
      const float4* w4 = reinterpret_cast<const float4*>(fn + (size_t)(j0 + c) * hcd);
      float4 wv = __ldg(w4 + i);
      acc[c] = fmaf(wv.x, xv.x, acc[c]); acc[c] = fmaf(wv.y, xv.y, acc[c]);
      acc[c] = fmaf(wv.z, xv.z, acc[c]); acc[c] = fmaf(wv.w, xv.w, acc[c]);
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
    #pragma unroll
    for (int c = 0; c < CPB; c++) acc[c] += __shfl_xor_sync(0xffffffffu, acc[c], o);
  }
  __shared__ float s_ss[8];
  __shared__ float s_acc[CPB][8];
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) {
    s_ss[wid] = ss;
    #pragma unroll
    for (int c = 0; c < CPB; c++) s_acc[c][wid] = acc[c];
  }
  __syncthreads();
  if (wid == 0) {
    float v_ss = (lane < 8) ? s_ss[lane] : 0.0f;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) v_ss += __shfl_xor_sync(0xffffffffu, v_ss, o);
    float inv = rsqrtf(__shfl_sync(0xffffffffu, v_ss, 0) / (float)hcd + eps);
    #pragma unroll
    for (int c = 0; c < CPB; c++) {
      float v = (lane < 8) ? s_acc[c][lane] : 0.0f;
      #pragma unroll
      for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
      if (lane == 0) mix_out[(size_t)t * 24 + j0 + c] = v * inv;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
fitq2_hc_mixes_p1_sh6(const float* __restrict__ fn, const float* __restrict__ h,
                      float* __restrict__ mix_out, int hcd, float eps) {
  fitq2_hc_mixes_p1_sh_impl<6>(fn, h, mix_out, hcd, eps);
}

extern "C" __global__ void __launch_bounds__(256)
fitq2_hc_mixes_p1_sh24(const float* __restrict__ fn, const float* __restrict__ h,
                       float* __restrict__ mix_out, int hcd, float eps) {
  fitq2_hc_mixes_p1_sh_impl<24>(fn, h, mix_out, hcd, eps);
}

// 4-heads-per-block shared-KV MLA decode attention: grid=(nh/4, B, 1), block=256 (8 warps, opt30)!
// Loads win_kv, comp_kv, and topk ONCE per 4 heads -> 4x less KV traffic & 2x higher SM occupancy!
extern "C" __global__ void __launch_bounds__(256)
fitq2_attn_m1_batch_mh4_f32(const float* __restrict__ q_base,
                            AttnBatchArgs args, int win_cap,
                            int comp_cap,
                            const int* __restrict__ topk_base, int max_k,
                            const float* __restrict__ sinks,
                            float* __restrict__ out_base,
                            int nh, int hd, int t, int win_size, float scale) {
  const int hg = blockIdx.x;
  const int s_i = blockIdx.y;
  const int h_base = hg * 4;
  if (h_base >= nh) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hd4 = hd >> 2;
  const __half* win_kv = args.win_kv[s_i];
  const __half* comp_kv = args.comp_kv[s_i];
  const float* q = q_base + (size_t)s_i * nh * hd;
  float* out = out_base + (size_t)s_i * nh * hd;
  const int* topk = (topk_base != nullptr && max_k > 0) ? (topk_base + (size_t)s_i * max_k) : nullptr;

  __shared__ float4 s_q[4][128];
  __shared__ float s_mx[4][8];
  __shared__ float s_den[4][8];
  __shared__ float4 s_acc[8][128];

  // Cooperative load of 4 query heads (hd4 <= 128) into shared memory (broadcast-friendly).
  for (int idx = threadIdx.x; idx < hd4; idx += 256) {
    #pragma unroll
    for (int hi = 0; hi < 4; hi++) {
      s_q[hi][idx] = reinterpret_cast<const float4*>(q + (size_t)(h_base + hi) * hd)[idx];
    }
  }
  __syncthreads();

  float4 acc[4][4];
  float mx[4];
  float den[4];
  #pragma unroll
  for (int hi = 0; hi < 4; hi++) {
    mx[hi] = -1e30f;
    den[hi] = 0.0f;
    #pragma unroll
    for (int e = 0; e < 4; e++) acc[hi][e] = make_float4(0.f, 0.f, 0.f, 0.f);
  }

  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start + warp; pos <= t; pos += 8) {
    const __half* kv_row = win_kv + (size_t)(pos % win_cap) * hd;
    float4 kv_r[4];
    float dot[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
      #pragma unroll
      for (int hi = 0; hi < 4; hi++) {
        float4 qv = s_q[hi][idx];
        dot[hi] = fmaf(qv.x, kv_r[e].x, dot[hi]);
        dot[hi] = fmaf(qv.y, kv_r[e].y, dot[hi]);
        dot[hi] = fmaf(qv.z, kv_r[e].z, dot[hi]);
        dot[hi] = fmaf(qv.w, kv_r[e].w, dot[hi]);
      }
    }
    #pragma unroll
    for (int hi = 0; hi < 4; hi++) {
      float d = dot[hi];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      float sc = d * scale;
      float nm = fmaxf(mx[hi], sc);
      float al = (den[hi] > 0.f) ? __expf(mx[hi] - nm) : 0.f;
      float p = __expf(sc - nm);
      den[hi] = den[hi] * al + p;
      mx[hi] = nm;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        acc[hi][e].x = acc[hi][e].x * al + p * kv_r[e].x;
        acc[hi][e].y = acc[hi][e].y * al + p * kv_r[e].y;
        acc[hi][e].z = acc[hi][e].z * al + p * kv_r[e].z;
        acc[hi][e].w = acc[hi][e].w * al + p * kv_r[e].w;
      }
    }
  }

  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    for (int ki = warp; ki < max_k; ki += 8) {
      int ci = __ldg(topk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const __half* kv_row = comp_kv + (size_t)ci * hd;
      float4 kv_r[4];
      float dot[4] = {0.f, 0.f, 0.f, 0.f};
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int idx = lane + e * 32;
        kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
        #pragma unroll
        for (int hi = 0; hi < 4; hi++) {
          float4 qv = s_q[hi][idx];
          dot[hi] = fmaf(qv.x, kv_r[e].x, dot[hi]);
          dot[hi] = fmaf(qv.y, kv_r[e].y, dot[hi]);
          dot[hi] = fmaf(qv.z, kv_r[e].z, dot[hi]);
          dot[hi] = fmaf(qv.w, kv_r[e].w, dot[hi]);
        }
      }
      #pragma unroll
      for (int hi = 0; hi < 4; hi++) {
        float d = dot[hi];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        float sc = d * scale;
        float nm = fmaxf(mx[hi], sc);
        float al = (den[hi] > 0.f) ? __expf(mx[hi] - nm) : 0.f;
        float p = __expf(sc - nm);
        den[hi] = den[hi] * al + p;
        mx[hi] = nm;
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          acc[hi][e].x = acc[hi][e].x * al + p * kv_r[e].x;
          acc[hi][e].y = acc[hi][e].y * al + p * kv_r[e].y;
          acc[hi][e].z = acc[hi][e].z * al + p * kv_r[e].z;
          acc[hi][e].w = acc[hi][e].w * al + p * kv_r[e].w;
        }
      }
    }
  }

  if (lane == 0) {
    #pragma unroll
    for (int hi = 0; hi < 4; hi++) {
      s_mx[hi][warp] = mx[hi];
      s_den[hi][warp] = den[hi];
    }
  }
  for (int hi = 0; hi < 4; hi++) {
    #pragma unroll
    for (int e = 0; e < 4; e++) s_acc[warp][lane + e * 32] = acc[hi][e];
    __syncthreads();
    if (warp == 0) {
      int h = h_base + hi;
      float gmx = sinks[h];
      for (int w = 0; w < 8; w++) if (s_den[hi][w] > 0.f) gmx = fmaxf(gmx, s_mx[hi][w]);
      float gden = __expf(sinks[h] - gmx);
      float w_sc[8];
      for (int w = 0; w < 8; w++) {
        w_sc[w] = (s_den[hi][w] > 0.f) ? __expf(s_mx[hi][w] - gmx) : 0.f;
        gden += s_den[hi][w] * w_sc[w];
      }
      float inv = 1.0f / gden;
      float4* oh4 = reinterpret_cast<float4*>(out + (size_t)h * hd);
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int idx = lane + e * 32;
        if (idx < hd4) {
          float x = 0.f, y = 0.f, z = 0.f, ww = 0.f;
          for (int w = 0; w < 8; w++) {
            float4 v = s_acc[w][idx];
            x = fmaf(v.x, w_sc[w], x);
            y = fmaf(v.y, w_sc[w], y);
            z = fmaf(v.z, w_sc[w], z);
            ww = fmaf(v.w, w_sc[w], ww);
          }
          oh4[idx] = make_float4(
              fq2_round_bf16_d(x * inv), fq2_round_bf16_d(y * inv),
              fq2_round_bf16_d(z * inv), fq2_round_bf16_d(ww * inv));
        }
      }
    }
    if (hi < 3) __syncthreads();
  }
}


// opt31: 2-heads-per-block shared-KV MLA decode attention (grid=(nh/2, B), block=256).
// 100% register qv/acc (zero s_q SMEM!), 256 blocks = 3.76 blocks/SM on RTX 2080 Ti!
extern "C" __global__ void __launch_bounds__(256)
fitq2_attn_m1_batch_mh2_f32(const float* __restrict__ q_base,
                            AttnBatchArgs args, int win_cap,
                            int comp_cap,
                            const int* __restrict__ topk_base, int max_k,
                            const float* __restrict__ sinks,
                            float* __restrict__ out_base,
                            int nh, int hd, int t, int win_size, float scale) {
  const int h_base = blockIdx.x * 2;
  const int s_i = blockIdx.y;
  if (h_base >= nh) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int hd4 = hd >> 2;
  const __half* win_kv = args.win_kv[s_i];
  const __half* comp_kv = args.comp_kv[s_i];
  const float* q = q_base + (size_t)s_i * nh * hd;
  float* out = out_base + (size_t)s_i * nh * hd;
  const int* topk = (topk_base != nullptr && max_k > 0) ? (topk_base + (size_t)s_i * max_k) : nullptr;

  float4 qv[2][4];
  float4 acc[2][4];
  #pragma unroll
  for (int hi = 0; hi < 2; hi++) {
    const float4* qh4 = reinterpret_cast<const float4*>(q + (size_t)(h_base + hi) * hd);
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      qv[hi][e] = (idx < hd4) ? __ldg(qh4 + idx) : make_float4(0.f, 0.f, 0.f, 0.f);
      acc[hi][e] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
  }
  float mx0 = -1e30f, mx1 = -1e30f, den0 = 0.f, den1 = 0.f;
  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start + warp; pos <= t; pos += 8) {
    const __half* kv_row = win_kv + (size_t)(pos % win_cap) * hd;
    float4 kv_r[4];
    float d0 = 0.f, d1 = 0.f;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      int idx = lane + e * 32;
      kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
      d0 = fmaf(qv[0][e].x, kv_r[e].x, d0); d0 = fmaf(qv[0][e].y, kv_r[e].y, d0);
      d0 = fmaf(qv[0][e].z, kv_r[e].z, d0); d0 = fmaf(qv[0][e].w, kv_r[e].w, d0);
      d1 = fmaf(qv[1][e].x, kv_r[e].x, d1); d1 = fmaf(qv[1][e].y, kv_r[e].y, d1);
      d1 = fmaf(qv[1][e].z, kv_r[e].z, d1); d1 = fmaf(qv[1][e].w, kv_r[e].w, d1);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      d0 += __shfl_xor_sync(0xffffffffu, d0, o);
      d1 += __shfl_xor_sync(0xffffffffu, d1, o);
    }
    float s0 = d0 * scale, nm0 = fmaxf(mx0, s0);
    float al0 = (den0 > 0.f) ? __expf(mx0 - nm0) : 0.f, p0 = __expf(s0 - nm0);
    den0 = den0 * al0 + p0; mx0 = nm0;
    float s1 = d1 * scale, nm1 = fmaxf(mx1, s1);
    float al1 = (den1 > 0.f) ? __expf(mx1 - nm1) : 0.f, p1 = __expf(s1 - nm1);
    den1 = den1 * al1 + p1; mx1 = nm1;
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      acc[0][e].x = acc[0][e].x * al0 + p0 * kv_r[e].x; acc[0][e].y = acc[0][e].y * al0 + p0 * kv_r[e].y;
      acc[0][e].z = acc[0][e].z * al0 + p0 * kv_r[e].z; acc[0][e].w = acc[0][e].w * al0 + p0 * kv_r[e].w;
      acc[1][e].x = acc[1][e].x * al1 + p1 * kv_r[e].x; acc[1][e].y = acc[1][e].y * al1 + p1 * kv_r[e].y;
      acc[1][e].z = acc[1][e].z * al1 + p1 * kv_r[e].z; acc[1][e].w = acc[1][e].w * al1 + p1 * kv_r[e].w;
    }
  }
  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    for (int ki = warp; ki < max_k; ki += 8) {
      int ci = __ldg(topk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const __half* kv_row = comp_kv + (size_t)ci * hd;
      float4 kv_r[4];
      float d0 = 0.f, d1 = 0.f;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int idx = lane + e * 32;
        kv_r[e] = load_kv_f16_as_f4(kv_row, idx, hd4);
        d0 = fmaf(qv[0][e].x, kv_r[e].x, d0); d0 = fmaf(qv[0][e].y, kv_r[e].y, d0);
        d0 = fmaf(qv[0][e].z, kv_r[e].z, d0); d0 = fmaf(qv[0][e].w, kv_r[e].w, d0);
        d1 = fmaf(qv[1][e].x, kv_r[e].x, d1); d1 = fmaf(qv[1][e].y, kv_r[e].y, d1);
        d1 = fmaf(qv[1][e].z, kv_r[e].z, d1); d1 = fmaf(qv[1][e].w, kv_r[e].w, d1);
      }
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        d0 += __shfl_xor_sync(0xffffffffu, d0, o);
        d1 += __shfl_xor_sync(0xffffffffu, d1, o);
      }
      float s0 = d0 * scale, nm0 = fmaxf(mx0, s0);
      float al0 = (den0 > 0.f) ? __expf(mx0 - nm0) : 0.f, p0 = __expf(s0 - nm0);
      den0 = den0 * al0 + p0; mx0 = nm0;
      float s1 = d1 * scale, nm1 = fmaxf(mx1, s1);
      float al1 = (den1 > 0.f) ? __expf(mx1 - nm1) : 0.f, p1 = __expf(s1 - nm1);
      den1 = den1 * al1 + p1; mx1 = nm1;
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        acc[0][e].x = acc[0][e].x * al0 + p0 * kv_r[e].x; acc[0][e].y = acc[0][e].y * al0 + p0 * kv_r[e].y;
        acc[0][e].z = acc[0][e].z * al0 + p0 * kv_r[e].z; acc[0][e].w = acc[0][e].w * al0 + p0 * kv_r[e].w;
        acc[1][e].x = acc[1][e].x * al1 + p1 * kv_r[e].x; acc[1][e].y = acc[1][e].y * al1 + p1 * kv_r[e].y;
        acc[1][e].z = acc[1][e].z * al1 + p1 * kv_r[e].z; acc[1][e].w = acc[1][e].w * al1 + p1 * kv_r[e].w;
      }
    }
  }
  __shared__ float s_mx[2][8];
  __shared__ float s_den[2][8];
  __shared__ float4 s_acc[8][128];
  if (lane == 0) { s_mx[0][warp] = mx0; s_den[0][warp] = den0; s_mx[1][warp] = mx1; s_den[1][warp] = den1; }
  for (int hi = 0; hi < 2; hi++) {
    #pragma unroll
    for (int e = 0; e < 4; e++) s_acc[warp][lane + e * 32] = acc[hi][e];
    __syncthreads();
    if (warp == 0) {
      int h = h_base + hi;
      float gmx = sinks[h];
      for (int w = 0; w < 8; w++) if (s_den[hi][w] > 0.f) gmx = fmaxf(gmx, s_mx[hi][w]);
      float gden = __expf(sinks[h] - gmx);
      float w_sc[8];
      for (int w = 0; w < 8; w++) {
        w_sc[w] = (s_den[hi][w] > 0.f) ? __expf(s_mx[hi][w] - gmx) : 0.f;
        gden += s_den[hi][w] * w_sc[w];
      }
      float inv = 1.0f / gden;
      float4* oh4 = reinterpret_cast<float4*>(out + (size_t)h * hd);
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        int idx = lane + e * 32;
        if (idx < hd4) {
          float x = 0.f, y = 0.f, z = 0.f, ww = 0.f;
          for (int w = 0; w < 8; w++) {
            float4 v = s_acc[w][idx];
            x = fmaf(v.x, w_sc[w], x); y = fmaf(v.y, w_sc[w], y);
            z = fmaf(v.z, w_sc[w], z); ww = fmaf(v.w, w_sc[w], ww);
          }
          oh4[idx] = make_float4(
              fq2_round_bf16_d(x * inv), fq2_round_bf16_d(y * inv),
              fq2_round_bf16_d(z * inv), fq2_round_bf16_d(ww * inv));
        }
      }
    }
    if (hi == 0) __syncthreads();
  }
}

// opt31: GPU greedy argmax (32 B D2H instead of 4.13 MB logits D2H + 1M-float CPU scan!).
extern "C" __global__ void __launch_bounds__(256)
fitq2_argmax_rows_f32(const float* __restrict__ logits, unsigned int* __restrict__ out_ids, int vocab) {
  const int row = blockIdx.x;
  const float* x = logits + (size_t)row * vocab;
  float best_v = -3.402823466e+38f;
  unsigned int best_i = 0u;
  for (int i = threadIdx.x; i < vocab; i += 256) {
    float v = __ldg(x + i);
    if (v > best_v || (v == best_v && (unsigned int)i < best_i)) {
      best_v = v;
      best_i = (unsigned int)i;
    }
  }
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
    unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
    if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
  }
  __shared__ float s_v[8];
  __shared__ unsigned int s_i[8];
  int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
  __syncthreads();
  if (wid == 0) {
    float bv = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
    unsigned int bi = (lane < 8) ? s_i[lane] : 0xffffffffu;
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids[row] = bi;
  }
}

// opt33: 4-heads-per-block __hfma2 FP16 QK-dot + FP32 softmax + FP32 PV accumulation!
// Micro-bench on sm_75 (B=8, win=512, topk=512): 608.7 us (FP32 dot) -> 227.0 us (__hfma2 = 2.68x faster!).
extern "C" __global__ void __launch_bounds__(256)
fitq2_attn_m1_batch_mh4_h2(const float* __restrict__ q_base,
                           AttnBatchArgs args, int win_cap,
                           int comp_cap,
                           const int* __restrict__ topk_base, int max_k,
                           const float* __restrict__ sinks,
                           float* __restrict__ out_base,
                           int nh, int hd, int t, int win_size, float scale) {
  const int h_base = blockIdx.x * 4;
  const int s_i = blockIdx.y;
  if (h_base >= nh) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float* q = q_base + (size_t)s_i * nh * hd;
  float* out = out_base + (size_t)s_i * nh * hd;
  const int* topk = (topk_base != nullptr && max_k > 0) ? (topk_base + (size_t)s_i * max_k) : nullptr;
  const __half* win_kv = args.win_kv[s_i];
  const __half* comp_kv = args.comp_kv[s_i];

  __shared__ __half2 s_q[4][256];
  for (int idx = threadIdx.x; idx < 256; idx += 256) {
    #pragma unroll
    for (int hi = 0; hi < 4; hi++) {
      const float2* qp = reinterpret_cast<const float2*>(q + (size_t)(h_base + hi) * hd);
      s_q[hi][idx] = __float22half2_rn(qp[idx]);
    }
  }
  __syncthreads();

  float acc[4][16];
  float mx[4], den[4];
  #pragma unroll
  for (int hi = 0; hi < 4; hi++) {
    mx[hi] = -1e30f; den[hi] = 0.f;
    #pragma unroll
    for (int e = 0; e < 16; e++) acc[hi][e] = 0.f;
  }

  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start + warp; pos <= t; pos += 8) {
    const uint4* kr = reinterpret_cast<const uint4*>(win_kv + (size_t)(pos % win_cap) * hd);
    uint4 kv0 = __ldg(kr + lane);
    uint4 kv1 = __ldg(kr + lane + 32);
    const __half2* hk0 = reinterpret_cast<const __half2*>(&kv0);
    const __half2* hk1 = reinterpret_cast<const __half2*>(&kv1);
    float dot[4];
    #pragma unroll
    for (int hi = 0; hi < 4; hi++) {
      __half2 dh = __float2half2_rn(0.f);
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        dh = __hfma2(s_q[hi][lane * 4 + e], hk0[e], dh);
        dh = __hfma2(s_q[hi][(lane + 32) * 4 + e], hk1[e], dh);
      }
      float2 df = __half22float2(dh);
      dot[hi] = df.x + df.y;
    }
    float kf[16];
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 a = __half22float2(hk0[e]), b = __half22float2(hk1[e]);
      kf[2 * e] = a.x; kf[2 * e + 1] = a.y;
      kf[8 + 2 * e] = b.x; kf[8 + 2 * e + 1] = b.y;
    }
    #pragma unroll
    for (int hi = 0; hi < 4; hi++) {
      float d = dot[hi];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      float sc = d * scale, nm = fmaxf(mx[hi], sc);
      float al = (den[hi] > 0.f) ? __expf(mx[hi] - nm) : 0.f, p = __expf(sc - nm);
      den[hi] = den[hi] * al + p; mx[hi] = nm;
      #pragma unroll
      for (int e = 0; e < 16; e++) acc[hi][e] = fmaf(p, kf[e], acc[hi][e] * al);
    }
  }

  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    for (int ki = warp; ki < max_k; ki += 8) {
      int ci = __ldg(topk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const uint4* kr = reinterpret_cast<const uint4*>(comp_kv + (size_t)ci * hd);
      uint4 kv0 = __ldg(kr + lane);
      uint4 kv1 = __ldg(kr + lane + 32);
      const __half2* hk0 = reinterpret_cast<const __half2*>(&kv0);
      const __half2* hk1 = reinterpret_cast<const __half2*>(&kv1);
      float dot[4];
      #pragma unroll
      for (int hi = 0; hi < 4; hi++) {
        __half2 dh = __float2half2_rn(0.f);
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          dh = __hfma2(s_q[hi][lane * 4 + e], hk0[e], dh);
          dh = __hfma2(s_q[hi][(lane + 32) * 4 + e], hk1[e], dh);
        }
        float2 df = __half22float2(dh);
        dot[hi] = df.x + df.y;
      }
      float kf[16];
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        float2 a = __half22float2(hk0[e]), b = __half22float2(hk1[e]);
        kf[2 * e] = a.x; kf[2 * e + 1] = a.y;
        kf[8 + 2 * e] = b.x; kf[8 + 2 * e + 1] = b.y;
      }
      #pragma unroll
      for (int hi = 0; hi < 4; hi++) {
        float d = dot[hi];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        float sc = d * scale, nm = fmaxf(mx[hi], sc);
        float al = (den[hi] > 0.f) ? __expf(mx[hi] - nm) : 0.f, p = __expf(sc - nm);
        den[hi] = den[hi] * al + p; mx[hi] = nm;
        #pragma unroll
        for (int e = 0; e < 16; e++) acc[hi][e] = fmaf(p, kf[e], acc[hi][e] * al);
      }
    }
  }

  __shared__ float s_mx[4][8], s_den[4][8], s_acc[8][512];
  if (lane == 0) {
    #pragma unroll
    for (int hi = 0; hi < 4; hi++) { s_mx[hi][warp] = mx[hi]; s_den[hi][warp] = den[hi]; }
  }
  for (int hi = 0; hi < 4; hi++) {
    #pragma unroll
    for (int e = 0; e < 8; e++) {
      s_acc[warp][lane * 8 + e] = acc[hi][e];
      s_acc[warp][(lane + 32) * 8 + e] = acc[hi][8 + e];
    }
    __syncthreads();
    if (warp == 0) {
      int h = h_base + hi;
      float gmx = sinks[h];
      for (int w = 0; w < 8; w++) if (s_den[hi][w] > 0.f) gmx = fmaxf(gmx, s_mx[hi][w]);
      float gden = __expf(sinks[h] - gmx), w_sc[8];
      for (int w = 0; w < 8; w++) {
        w_sc[w] = (s_den[hi][w] > 0.f) ? __expf(s_mx[hi][w] - gmx) : 0.f;
        gden += s_den[hi][w] * w_sc[w];
      }
      float inv = 1.0f / gden;
      float* oh = out + (size_t)h * hd;
      for (int i = lane; i < 512; i += 32) {
        float x = 0.f;
        for (int w = 0; w < 8; w++) x = fmaf(s_acc[w][i], w_sc[w], x);
        oh[i] = fq2_round_bf16_d(x * inv);
      }
    }
    if (hi < 3) __syncthreads();
  }
}

// opt34: 2-heads-per-block __hfma2 FP16 QK-dot + FP32 softmax/PV (256 blocks = 3.76/SM, zero s_q SMEM!)
extern "C" __global__ void __launch_bounds__(256)
fitq2_attn_m1_batch_mh2_h2(const float* __restrict__ q_base,
                           AttnBatchArgs args, int win_cap,
                           int comp_cap,
                           const int* __restrict__ topk_base, int max_k,
                           const float* __restrict__ sinks,
                           float* __restrict__ out_base,
                           int nh, int hd, int t, int win_size, float scale) {
  const int h_base = blockIdx.x * 2;
  const int s_i = blockIdx.y;
  if (h_base >= nh) return;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float* q = q_base + (size_t)s_i * nh * hd;
  float* out = out_base + (size_t)s_i * nh * hd;
  const int* topk = (topk_base != nullptr && max_k > 0) ? (topk_base + (size_t)s_i * max_k) : nullptr;
  const __half* win_kv = args.win_kv[s_i];
  const __half* comp_kv = args.comp_kv[s_i];

  __half2 qh[2][8];
  #pragma unroll
  for (int hi = 0; hi < 2; hi++) {
    const float2* qp = reinterpret_cast<const float2*>(q + (size_t)(h_base + hi) * hd);
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      qh[hi][e] = __float22half2_rn(qp[lane * 4 + e]);
      qh[hi][4 + e] = __float22half2_rn(qp[(lane + 32) * 4 + e]);
    }
  }
  float acc[2][16] = {};
  float mx[2] = {-1e30f, -1e30f};
  float den[2] = {0.f, 0.f};

  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start + warp; pos <= t; pos += 8) {
    const uint4* kr = reinterpret_cast<const uint4*>(win_kv + (size_t)(pos % win_cap) * hd);
    uint4 kv0 = __ldg(kr + lane);
    uint4 kv1 = __ldg(kr + lane + 32);
    const __half2* hk0 = reinterpret_cast<const __half2*>(&kv0);
    const __half2* hk1 = reinterpret_cast<const __half2*>(&kv1);
    float dot[2];
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
      __half2 dh = __float2half2_rn(0.f);
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        dh = __hfma2(qh[hi][e], hk0[e], dh);
        dh = __hfma2(qh[hi][4 + e], hk1[e], dh);
      }
      float2 df = __half22float2(dh);
      dot[hi] = df.x + df.y;
    }
    float kf[16];
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 a = __half22float2(hk0[e]), b = __half22float2(hk1[e]);
      kf[2 * e] = a.x; kf[2 * e + 1] = a.y;
      kf[8 + 2 * e] = b.x; kf[8 + 2 * e + 1] = b.y;
    }
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
      float d = dot[hi];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      float sc = d * scale, nm = fmaxf(mx[hi], sc);
      float al = (den[hi] > 0.f) ? __expf(mx[hi] - nm) : 0.f, p = __expf(sc - nm);
      den[hi] = den[hi] * al + p; mx[hi] = nm;
      #pragma unroll
      for (int e = 0; e < 16; e++) acc[hi][e] = fmaf(p, kf[e], acc[hi][e] * al);
    }
  }
  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    for (int ki = warp; ki < max_k; ki += 8) {
      int ci = __ldg(topk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const uint4* kr = reinterpret_cast<const uint4*>(comp_kv + (size_t)ci * hd);
      uint4 kv0 = __ldg(kr + lane);
      uint4 kv1 = __ldg(kr + lane + 32);
      const __half2* hk0 = reinterpret_cast<const __half2*>(&kv0);
      const __half2* hk1 = reinterpret_cast<const __half2*>(&kv1);
      float dot[2];
      #pragma unroll
      for (int hi = 0; hi < 2; hi++) {
        __half2 dh = __float2half2_rn(0.f);
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          dh = __hfma2(qh[hi][e], hk0[e], dh);
          dh = __hfma2(qh[hi][4 + e], hk1[e], dh);
        }
        float2 df = __half22float2(dh);
        dot[hi] = df.x + df.y;
      }
      float kf[16];
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        float2 a = __half22float2(hk0[e]), b = __half22float2(hk1[e]);
        kf[2 * e] = a.x; kf[2 * e + 1] = a.y;
        kf[8 + 2 * e] = b.x; kf[8 + 2 * e + 1] = b.y;
      }
      #pragma unroll
      for (int hi = 0; hi < 2; hi++) {
        float d = dot[hi];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        float sc = d * scale, nm = fmaxf(mx[hi], sc);
        float al = (den[hi] > 0.f) ? __expf(mx[hi] - nm) : 0.f, p = __expf(sc - nm);
        den[hi] = den[hi] * al + p; mx[hi] = nm;
        #pragma unroll
        for (int e = 0; e < 16; e++) acc[hi][e] = fmaf(p, kf[e], acc[hi][e] * al);
      }
    }
  }
  __shared__ float s_mx[2][8], s_den[2][8], s_acc[8][512];
  if (lane == 0) {
    s_mx[0][warp] = mx[0]; s_den[0][warp] = den[0];
    s_mx[1][warp] = mx[1]; s_den[1][warp] = den[1];
  }
  for (int hi = 0; hi < 2; hi++) {
    #pragma unroll
    for (int e = 0; e < 8; e++) {
      s_acc[warp][lane * 8 + e] = acc[hi][e];
      s_acc[warp][(lane + 32) * 8 + e] = acc[hi][8 + e];
    }
    __syncthreads();
    if (warp == 0) {
      int h = h_base + hi;
      float gmx = sinks[h];
      for (int w = 0; w < 8; w++) if (s_den[hi][w] > 0.f) gmx = fmaxf(gmx, s_mx[hi][w]);
      float gden = __expf(sinks[h] - gmx), w_sc[8];
      for (int w = 0; w < 8; w++) {
        w_sc[w] = (s_den[hi][w] > 0.f) ? __expf(s_mx[hi][w] - gmx) : 0.f;
        gden += s_den[hi][w] * w_sc[w];
      }
      float inv = 1.0f / gden;
      float* oh = out + (size_t)h * hd;
      for (int i = lane; i < 512; i += 32) {
        float x = 0.f;
        for (int w = 0; w < 8; w++) x = fmaf(s_acc[w][i], w_sc[w], x);
        oh[i] = fq2_round_bf16_d(x * inv);
      }
    }
    if (hi == 0) __syncthreads();
  }
}

// Causal single-stream speculative verify attention: exact clone of fitq2_attn_m1_batch_mh2_h2
// with t = pos0 + s_i and single win_kv / comp_kv pointers (2-heads/block __hfma2 FP16 QK-dot + FP32 softmax/PV!).
extern "C" __global__ void __launch_bounds__(256)
fitq2_attn_verify_mh2_h2(const float* __restrict__ q_base,
                         const __half* __restrict__ win_kv, int win_cap,
                         const __half* __restrict__ comp_kv, int comp_cap,
                         const int* __restrict__ topk_base, int max_k,
                         const float* __restrict__ sinks,
                         float* __restrict__ out_base,
                         int nh, int hd, int pos0, int win_size, float scale) {
  const int h_base = blockIdx.x * 2;
  const int s_i = blockIdx.y;
  if (h_base >= nh) return;
  const int t = pos0 + s_i;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float* q = q_base + (size_t)s_i * nh * hd;
  float* out = out_base + (size_t)s_i * nh * hd;
  const int* topk = (topk_base != nullptr && max_k > 0) ? (topk_base + (size_t)s_i * max_k) : nullptr;

  __half2 qh[2][8];
  #pragma unroll
  for (int hi = 0; hi < 2; hi++) {
    const float2* qp = reinterpret_cast<const float2*>(q + (size_t)(h_base + hi) * hd);
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      qh[hi][e] = __float22half2_rn(qp[lane * 4 + e]);
      qh[hi][4 + e] = __float22half2_rn(qp[(lane + 32) * 4 + e]);
    }
  }
  float acc[2][16] = {};
  float mx[2] = {-1e30f, -1e30f};
  float den[2] = {0.f, 0.f};

  int w_start = (t + 1 > win_size) ? (t + 1 - win_size) : 0;
  for (int pos = w_start + warp; pos <= t; pos += 8) {
    const uint4* kr = reinterpret_cast<const uint4*>(win_kv + (size_t)(pos % win_cap) * hd);
    uint4 kv0 = __ldg(kr + lane);
    uint4 kv1 = __ldg(kr + lane + 32);
    const __half2* hk0 = reinterpret_cast<const __half2*>(&kv0);
    const __half2* hk1 = reinterpret_cast<const __half2*>(&kv1);
    float dot[2];
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
      __half2 dh = __float2half2_rn(0.f);
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        dh = __hfma2(qh[hi][e], hk0[e], dh);
        dh = __hfma2(qh[hi][4 + e], hk1[e], dh);
      }
      float2 df = __half22float2(dh);
      dot[hi] = df.x + df.y;
    }
    float kf[16];
    #pragma unroll
    for (int e = 0; e < 4; e++) {
      float2 a = __half22float2(hk0[e]), b = __half22float2(hk1[e]);
      kf[2 * e] = a.x; kf[2 * e + 1] = a.y;
      kf[8 + 2 * e] = b.x; kf[8 + 2 * e + 1] = b.y;
    }
    #pragma unroll
    for (int hi = 0; hi < 2; hi++) {
      float d = dot[hi];
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      float sc = d * scale, nm = fmaxf(mx[hi], sc);
      float al = (den[hi] > 0.f) ? __expf(mx[hi] - nm) : 0.f, p = __expf(sc - nm);
      den[hi] = den[hi] * al + p; mx[hi] = nm;
      #pragma unroll
      for (int e = 0; e < 16; e++) acc[hi][e] = fmaf(p, kf[e], acc[hi][e] * al);
    }
  }
  if (max_k > 0 && comp_kv != nullptr && topk != nullptr) {
    for (int ki = warp; ki < max_k; ki += 8) {
      int ci = __ldg(topk + ki);
      if (ci < 0 || ci >= comp_cap) continue;
      const uint4* kr = reinterpret_cast<const uint4*>(comp_kv + (size_t)ci * hd);
      uint4 kv0 = __ldg(kr + lane);
      uint4 kv1 = __ldg(kr + lane + 32);
      const __half2* hk0 = reinterpret_cast<const __half2*>(&kv0);
      const __half2* hk1 = reinterpret_cast<const __half2*>(&kv1);
      float dot[2];
      #pragma unroll
      for (int hi = 0; hi < 2; hi++) {
        __half2 dh = __float2half2_rn(0.f);
        #pragma unroll
        for (int e = 0; e < 4; e++) {
          dh = __hfma2(qh[hi][e], hk0[e], dh);
          dh = __hfma2(qh[hi][4 + e], hk1[e], dh);
        }
        float2 df = __half22float2(dh);
        dot[hi] = df.x + df.y;
      }
      float kf[16];
      #pragma unroll
      for (int e = 0; e < 4; e++) {
        float2 a = __half22float2(hk0[e]), b = __half22float2(hk1[e]);
        kf[2 * e] = a.x; kf[2 * e + 1] = a.y;
        kf[8 + 2 * e] = b.x; kf[8 + 2 * e + 1] = b.y;
      }
      #pragma unroll
      for (int hi = 0; hi < 2; hi++) {
        float d = dot[hi];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        float sc = d * scale, nm = fmaxf(mx[hi], sc);
        float al = (den[hi] > 0.f) ? __expf(mx[hi] - nm) : 0.f, p = __expf(sc - nm);
        den[hi] = den[hi] * al + p; mx[hi] = nm;
        #pragma unroll
        for (int e = 0; e < 16; e++) acc[hi][e] = fmaf(p, kf[e], acc[hi][e] * al);
      }
    }
  }
  __shared__ float s_mx[2][8], s_den[2][8], s_acc[8][512];
  if (lane == 0) {
    s_mx[0][warp] = mx[0]; s_den[0][warp] = den[0];
    s_mx[1][warp] = mx[1]; s_den[1][warp] = den[1];
  }
  for (int hi = 0; hi < 2; hi++) {
    #pragma unroll
    for (int e = 0; e < 8; e++) {
      s_acc[warp][lane * 8 + e] = acc[hi][e];
      s_acc[warp][(lane + 32) * 8 + e] = acc[hi][8 + e];
    }
    __syncthreads();
    if (warp == 0) {
      int h = h_base + hi;
      float gmx = sinks[h];
      for (int w = 0; w < 8; w++) if (s_den[hi][w] > 0.f) gmx = fmaxf(gmx, s_mx[hi][w]);
      float gden = __expf(sinks[h] - gmx), w_sc[8];
      for (int w = 0; w < 8; w++) {
        w_sc[w] = (s_den[hi][w] > 0.f) ? __expf(s_mx[hi][w] - gmx) : 0.f;
        gden += s_den[hi][w] * w_sc[w];
      }
      float inv = 1.0f / gden;
      float* oh = out + (size_t)h * hd;
      for (int i = lane; i < 512; i += 32) {
        float x = 0.f;
        for (int w = 0; w < 8; w++) x = fmaf(s_acc[w][i], w_sc[w], x);
        oh[i] = fq2_round_bf16_d(x * inv);
      }
    }
    if (hi == 0) __syncthreads();
  }
}

static __device__ __forceinline__ unsigned short fq2_f32_to_bf16_bits(float v) {
  unsigned int u = __float_as_uint(v);
  unsigned int rb = ((u >> 16) & 1u) + 0x7fffu;
  return (unsigned short)((u + rb) >> 16);
}
static __device__ __forceinline__ float fq2_bf16_bits_to_f32(unsigned short b) {
  return __uint_as_float(((unsigned int)b) << 16);
}

// Gather target FP16 window rows [win_start..=pos] + compressed rows comp_kv[topk[0..n_k]] into a contiguous BF16 buffer
// on GPU 1 in ONE kernel launch (kills 1,920 synchronous dtoh+sync stalls per DFly2-B6 draft!).
extern "C" __global__ void __launch_bounds__(256)
fitq2_gather_ctx_f16_to_bf16(const __half* __restrict__ win_kv, int win_cap, int win_start, int win_n,
                             const __half* __restrict__ comp_kv, int comp_len,
                             const int* __restrict__ topk, int n_k,
                             unsigned short* __restrict__ out_bf16, int hd) {
  int row = blockIdx.x;
  int total = win_n + n_k;
  if (row >= total) return;
  const __half* src = nullptr;
  if (row < win_n) {
    int slot = (win_start + row) % win_cap;
    src = win_kv + (size_t)slot * hd;
  } else {
    int idx = (topk != nullptr) ? topk[row - win_n] : -1;
    if (idx >= 0 && idx < comp_len && comp_kv != nullptr) {
      src = comp_kv + (size_t)idx * hd;
    }
  }
  unsigned short* dst = out_bf16 + (size_t)row * hd;
  for (int i = threadIdx.x; i < hd; i += 256) {
    float v = (src != nullptr) ? __half2float(src[i]) : 0.0f;
    dst[i] = fq2_f32_to_bf16_bits(v);
  }
}

// GPU attentive_correction for DFly2-B6: 1 block per head (grid=(nh, 1, 1), block=256).
// Reads context BF16 rows [0..n_ctx) with attn_sink[h] + gated block BF16 keys [0..n_bk) with block_rel_bias and block_sink[h].
extern "C" __global__ void __launch_bounds__(256)
fitq2_dfly2_corr_attn_f32(const float* __restrict__ q_all,            // [nh, hd]
                          const unsigned short* __restrict__ ctx,     // [n_ctx, hd]
                          int n_ctx,
                          const float* __restrict__ attn_sink,        // [nh]
                          const unsigned short* __restrict__ blk,     // [n_bk, hd]
                          int n_bk,
                          int slot,
                          const float* __restrict__ blk_rel_bias,     // [nh, max_block_slots]
                          int max_block_slots,
                          const float* __restrict__ blk_sink,         // [nh]
                          const float* __restrict__ bg_raw,           // [nh]
                          const float* __restrict__ bg_bias,          // [nh, max_block_slots]
                          float* __restrict__ out_all,                // [nh, hd]
                          int hd, float scale) {
  int h = blockIdx.x;
  int lane = threadIdx.x & 31;
  int wid = threadIdx.x >> 5;
  const float* qh = q_all + (size_t)h * hd;
  float* oh = out_all + (size_t)h * hd;

  __shared__ float s_q[512];
  for (int i = threadIdx.x; i < hd; i += 256) s_q[i] = qh[i];
  __syncthreads();

  // Parallel online softmax across 8 warps for context rows
  float mx = -3.402823466e+38f;
  float den = 0.0f;
  float acc[16];
  #pragma unroll
  for (int e = 0; e < 16; e++) acc[e] = 0.0f;
  for (int j = wid; j < n_ctx; j += 8) {
    const unsigned short* kj = ctx + (size_t)j * hd;
    float dot = 0.0f;
    float kv[16];
    #pragma unroll
    for (int e = 0; e < 16; e++) {
      int idx = lane + e * 32;
      float v = (idx < hd) ? fq2_bf16_bits_to_f32(kj[idx]) : 0.0f;
      kv[e] = v;
      dot = fmaf(s_q[idx], v, dot);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    float sc = dot * scale;
    float nm = fmaxf(mx, sc);
    float al = (den > 0.0f) ? __expf(mx - nm) : 0.0f;
    float p = __expf(sc - nm);
    den = den * al + p;
    mx = nm;
    #pragma unroll
    for (int e = 0; e < 16; e++) acc[e] = fmaf(p, kv[e], acc[e] * al);
  }
  __shared__ float s_mx[8], s_den[8], s_acc[8][512];
  if (lane == 0) { s_mx[wid] = mx; s_den[wid] = den; }
  #pragma unroll
  for (int e = 0; e < 16; e++) s_acc[wid][lane + e * 32] = acc[e];
  __syncthreads();

  if (wid == 0) {
    float gmx = attn_sink[h];
    for (int w = 0; w < 8; w++) if (s_den[w] > 0.0f) gmx = fmaxf(gmx, s_mx[w]);
    float gden = __expf(attn_sink[h] - gmx);
    float wsc[8];
    for (int w = 0; w < 8; w++) {
      wsc[w] = (s_den[w] > 0.0f) ? __expf(s_mx[w] - gmx) : 0.0f;
      gden += s_den[w] * wsc[w];
    }
    float inv = (n_ctx > 0) ? (1.0f / fmaxf(gden, 1e-20f)) : 0.0f;
    for (int i = lane; i < hd; i += 32) {
      float x = 0.0f;
      for (int w = 0; w < 8; w++) x = fmaf(s_acc[w][i], wsc[w], x);
      oh[i] = x * inv;
    }

    // Gated block read over tiny blk[0..n_bk) (n_bk <= 6)
    float b_mx = blk_sink[h];
    float b_sc[16];
    for (int j = 0; j < n_bk; j++) {
      const unsigned short* kj = blk + (size_t)j * hd;
      float dot = 0.0f;
      for (int i = lane; i < hd; i += 32) dot = fmaf(s_q[i], fq2_bf16_bits_to_f32(kj[i]), dot);
      #pragma unroll
      for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
      int back = min(slot - j, max_block_slots - 1);
      float sc = dot * scale + blk_rel_bias[(size_t)h * max_block_slots + back];
      b_sc[j] = sc;
      if (sc > b_mx) b_mx = sc;
    }
    float b_den = __expf(blk_sink[h] - b_mx);
    for (int j = 0; j < n_bk; j++) {
      b_sc[j] = __expf(b_sc[j] - b_mx);
      b_den += b_sc[j];
    }
    float gate = tanhf(bg_raw[h] + bg_bias[(size_t)h * max_block_slots + min(slot, max_block_slots - 1)]);
    float b_inv = gate / fmaxf(b_den, 1e-20f);
    for (int i = lane; i < hd; i += 32) {
      float bx = 0.0f;
      for (int j = 0; j < n_bk; j++) bx = fmaf(b_sc[j], fq2_bf16_bits_to_f32(blk[(size_t)j * hd + i]), bx);
      oh[i] += bx * b_inv;
    }
  }
}

extern "C" __global__ void __launch_bounds__(256)
fitq2_bswap32_inplace(unsigned int* __restrict__ x, int n_words) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n_words) {
    x[i] = __byte_perm(x[i], 0u, 0x0123u);
  }
}


// Fast FP32 BE-swap M=8 MMA kernel for PCIe-streamed CPU-RAM fq1/fq1p5 experts (n_tok = 2..8).
// Replaces 141 us FP16 HMMA t16 on small streamed buckets with ~50-65 us INT8 mma.sync m8n8k16!
template <int CODE, int WARPS, int XTILES>
__device__ __forceinline__ void
fitq2_m8_xnv_v8_be_impl(const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
                        const uint32_t* __restrict__ bp, const float* __restrict__ scales,
                        const double* __restrict__ centre_term, float unit, float centre,
                        int N, int K, float* __restrict__ out) {
  constexpr int W = (CODE == 2) ? 8 : (CODE == 3) ? 10 : 12;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int i = blockIdx.x * XTILES;
  const int num_ntiles = N >> 4;
  const int num_kb = K >> 7;
  const int ntg = K >> 4;
  const int kb0 = (warp * num_kb) / WARPS;
  const int kb1 = ((warp + 1) * num_kb) / WARPS;
  const int j0 = kb0 << 3;
  const int j1 = kb1 << 3;
  const int g = lane >> 2, tid = lane & 3;
  int t_lo, qi_lo, t_hi, qi_hi;
  row_tid_to_step<CODE>(g, tid, t_lo, qi_lo);
  row_tid_to_step<CODE>(g + 8, tid, t_hi, qi_hi);
  int idx1, nxt1, off1, idx2, nxt2, off2;
  uint32_t K0v1, K1v1, K0v2, K1v2;
  step_params<CODE>(t_lo, idx1, nxt1, off1, K0v1, K1v1);
  step_params<CODE>(t_hi, idx2, nxt2, off2, K0v2, K1v2);
  auto ldb = [&](const uint32_t* p) -> uint32_t {
    return __byte_perm(__ldg(p), 0u, 0x0123u);
  };
  const uint32_t* bpp = bp + (size_t)g * ((size_t)ntg * 32) + (size_t)j0 * 32 + lane;
  __shared__ float smem[WARPS][XTILES][16][8];
  const size_t stride_j = (size_t)num_ntiles * W;
  uint32_t cur[XTILES][4], nxt_buf[XTILES][4];
  #pragma unroll
  for (int s = 0; s < XTILES; s++) {
    const uint32_t* wp = streams + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
    cur[s][0] = ldb(wp + idx1); cur[s][1] = ldb(wp + nxt1);
    cur[s][2] = ldb(wp + idx2); cur[s][3] = ldb(wp + nxt2);
    if (j0 + 1 < j1) {
      nxt_buf[s][0] = ldb(wp + stride_j + idx1); nxt_buf[s][1] = ldb(wp + stride_j + nxt1);
      nxt_buf[s][2] = ldb(wp + stride_j + idx2); nxt_buf[s][3] = ldb(wp + stride_j + nxt2);
    } else {
      nxt_buf[s][0] = cur[s][0]; nxt_buf[s][1] = cur[s][1];
      nxt_buf[s][2] = cur[s][2]; nxt_buf[s][3] = cur[s][3];
    }
  }
  float facc[XTILES][4];
  #pragma unroll
  for (int s = 0; s < XTILES; s++) facc[s][0] = facc[s][1] = facc[s][2] = facc[s][3] = 0.0f;
  for (int kb = kb0; kb < kb1; kb++) {
    int32_t d[XTILES][4];
    #pragma unroll
    for (int s = 0; s < XTILES; s++) d[s][0] = d[s][1] = d[s][2] = d[s][3] = 0;
    #pragma unroll
    for (int kt = 0; kt < 8; kt++) {
      uint32_t b = __ldg(bpp); bpp += 32;
      #pragma unroll
      for (int s = 0; s < XTILES; s++) {
        uint32_t a_lo = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, qi_lo);
        uint32_t a_hi = decode_quad<CODE>(cur[s][2], cur[s][3], off2, K0v2, K1v2, qi_hi);
        int32_t lo[2] = {d[s][0], d[s][1]}, hi[2] = {d[s][2], d[s][3]};
        mma_m8n8k16(lo, b, a_lo, lo);
        mma_m8n8k16(hi, b, a_hi, hi);
        d[s][0] = lo[0]; d[s][1] = lo[1]; d[s][2] = hi[0]; d[s][3] = hi[1];
        uint32_t p[4] = {cur[s][0], cur[s][1], cur[s][2], cur[s][3]};
        const int abs_kt = (kb << 3) + kt;
        if (abs_kt + 2 < j1) {
          const uint32_t* wp = streams + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                               + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)(i + s) * W;
          p[0] = ldb(wp + idx1); p[1] = ldb(wp + nxt1);
          p[2] = ldb(wp + idx2); p[3] = ldb(wp + nxt2);
        }
        cur[s][0] = nxt_buf[s][0]; cur[s][1] = nxt_buf[s][1];
        cur[s][2] = nxt_buf[s][2]; cur[s][3] = nxt_buf[s][3];
        nxt_buf[s][0] = p[0]; nxt_buf[s][1] = p[1];
        nxt_buf[s][2] = p[2]; nxt_buf[s][3] = p[3];
      }
    }
    float sc = __ldg(scales + (size_t)g * num_kb + kb);
    #pragma unroll
    for (int s = 0; s < XTILES; s++)
      #pragma unroll
      for (int k = 0; k < 4; k++) facc[s][k] = fmaf(sc, (float)d[s][k], facc[s][k]);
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
    float sum = 0.0f;
    #pragma unroll
    for (int w2 = 0; w2 < WARPS; w2++) sum += smem[w2][s][r][tok];
    float sr = __ldg(s_row + (size_t)(i + s) * 16 + r);
    out[(size_t)tok * N + (size_t)(i + s) * 16 + r] =
        sr * unit * (sum - centre * (float)centre_term[tok]);
  }
}

extern "C" __global__ void __launch_bounds__(128)
fitq2_m8_xnv_fq1_be(const uint32_t* s, const float* sr, const uint32_t* bp, const float* sc,
                    const double* ct, float u, float c, int N, int K, float* o) {
  fitq2_m8_xnv_v8_be_impl<2, 4, 2>(s, sr, bp, sc, ct, u, c, N, K, o);
}
extern "C" __global__ void __launch_bounds__(128)
fitq2_m8_xnv_fq1p5_be(const uint32_t* s, const float* sr, const uint32_t* bp, const float* sc,
                      const double* ct, float u, float c, int N, int K, float* o) {
  fitq2_m8_xnv_v8_be_impl<4, 4, 2>(s, sr, bp, sc, ct, u, c, N, K, o);
}
