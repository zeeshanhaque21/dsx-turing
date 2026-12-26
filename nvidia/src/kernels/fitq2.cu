// FITQ 2.0.1 sm_75 kernels: fq0p5, fq0p75, fq1, fq1p5, fq2.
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
  constexpr int kS = (CODE == 0) ? 8 : (CODE == 1) ? 12 : (CODE == 2) ? 8 : (CODE == 3) ? 12 : 8;
  constexpr int W  = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 12 : 16;
  static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
  static const uint32_t K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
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
  } else if (CODE == 3) {  // fq1p5 Q2
    uint32_t A = st * K0v, B = st * K1v;
    cw[0] = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    cw[1] = B - 15u * ((B >> 4) & 0x0F0F0F0Fu);
  } else {  // fq2 Q3
    uint32_t A = st * K0v, B = st * K1v;
    cw[0] = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
    cw[1] = 0;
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
  if (CODE == 1) A = A - ((A >> 1) & 0x55555555u);  // V16_TERN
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
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3) ? 8 : 4;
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
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3) ? 8 : 4;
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
  if (CODE == 0) { uint32_t A = st * K0v; return (A >> (2 * qi)) & 0x03030303u; }
  if (CODE == 1) { uint32_t S = st * K0v; S = S - ((S >> 1) & 0x55555555u);
                   return (S >> (2 * qi)) & 0x03030303u; }
  if (CODE == 2) { uint32_t A = st * K0v; return (A >> (4 * qi)) & 0x0F0F0F0Fu; }
  if (CODE == 3) { if (qi == 0) { uint32_t A = st * K0v; return A - 15u * ((A >> 4) & 0x0F0F0F0Fu); }
                   uint32_t B = st * K1v; return B - 15u * ((B >> 4) & 0x0F0F0F0Fu); }
  uint32_t A = st * K0v, B = st * K1v;
  return (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu);
}


// ---------- M=8 xN no-shfl (winner: XTILES=4) ----------
template <int CODE, int WARPS, int XTILES>
__global__ void __launch_bounds__(32 * WARPS)
fitq2_m8_xnv_kernel(const uint32_t* __restrict__ streams, const float* __restrict__ s_row,
                    const uint32_t* __restrict__ bp, const float* __restrict__ scales,
                    const double* __restrict__ centre_term, float unit, float centre,
                    int N, int K, size_t streams_expert_stride, size_t srow_expert_stride,
                    size_t out_expert_stride, float* __restrict__ out) {
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 12 : 16;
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
  #pragma unroll
  for (int s = 0; s < XTILES; s++) {
    const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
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
        uint32_t a_lo = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, qi_lo);
        uint32_t a_hi = decode_quad<CODE>(cur[s][2], cur[s][3], off2, K0v2, K1v2, qi_hi);
        int32_t lo[2] = {d[s][0], d[s][1]}, hi[2] = {d[s][2], d[s][3]};
        mma_m8n8k16(lo, b, a_lo, lo);
        mma_m8n8k16(hi, b, a_hi, hi);
        d[s][0] = lo[0]; d[s][1] = lo[1]; d[s][2] = hi[0]; d[s][3] = hi[1];
        // advance one ktile: load next stage for tile s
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
        (float)(sr * unit * (sum - (double)centre * centre_term[tok]));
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
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 12 : 16;
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3) ? 8 : 4;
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
  #pragma unroll
  for (int s = 0; s < 2; s++) {
    const uint32_t* wp = wtiles + (size_t)(j0 >> 3) * (8 * num_ntiles * W) + (size_t)(i + s) * W;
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
if (abs_kt + 2 < j0 + per) {
          const uint32_t* wp = wtiles + (size_t)((abs_kt + 2) >> 3) * (8 * num_ntiles * W)
                               + (size_t)((abs_kt + 2) & 7) * num_ntiles * W + (size_t)(i + s) * W;
          p[0] = __ldg(wp + idx1); p[1] = __ldg(wp + nxt1);
          if (V == 4) { p[2] = __ldg(wp + idx2); p[3] = __ldg(wp + nxt2); }
        }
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
          uint32_t q1 = decode_quad<CODE>(cur[s][0], cur[s][1], off1, K0v1, K1v1, 0);
          uint32_t q2 = decode_quad<CODE>(cur[s][2], cur[s][3], off2, K0v2, K1v2, 0);
          acc[s][0] = __dp4a((int)q1, (int)__ldg(ap + aw), acc[s][0]);
          acc[s][1] = __dp4a((int)q2, (int)__ldg(ap + aw), acc[s][1]);
        }
        cur[s][0] = nxtb[s][0]; cur[s][1] = nxtb[s][1];
        cur[s][2] = nxtb[s][2]; cur[s][3] = nxtb[s][3];
        nxtb[s][0] = p[0]; nxtb[s][1] = p[1]; nxtb[s][2] = p[2]; nxtb[s][3] = p[3];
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
          (float)(sr * unit * (sum - (double)centre * centre_term[0]));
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
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 12 : 16;
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3) ? 8 : 4;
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
        (float)(sr * unit * (s - (double)centre * centre_term[tok]));
  }
}

// ---------- tile decode (parity check) ----------
template <int CODE>
__global__ void decode_kernel(const uint32_t* __restrict__ streams, uint8_t* __restrict__ qout,
                              int ntiles) {
  constexpr int W = (CODE == 0) ? 4 : (CODE == 1) ? 6 : (CODE == 2) ? 8 : (CODE == 3) ? 12 : 16;
  constexpr int V = (CODE == 0 || CODE == 1) ? 16 : (CODE == 2 || CODE == 3) ? 8 : 4;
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
    uint32_t cw[4];
    decode_step<CODE>(w, idx1, nxt1, off1, K0v1, K1v1, cw);
    #pragma unroll
    for (int e2 = 0; e2 < 4; e2++) out[lane * 4 + e2] = (uint8_t)(cw[0] >> (8 * e2)) & 0xFFu;
    decode_step<CODE>(w, idx2, nxt2, off2, K0v2, K1v2, cw);
    #pragma unroll
    for (int e2 = 0; e2 < 4; e2++) out[(lane + 32) * 4 + e2] = (uint8_t)(cw[0] >> (8 * e2)) & 0xFFu;
  }
}
