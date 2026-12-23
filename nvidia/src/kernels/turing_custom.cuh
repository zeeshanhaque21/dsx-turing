#pragma once
// Custom Turing (sm_75, RTX 2080 Ti) kernels. Included from dsx.cu after every helper they use (warp_max / warp_sum /
// bf16r from dsx.cu, the mma / ldmatrix / pack wrappers from sm75.cuh).
//
//   indexer_score_tc75  prefill sparse indexer on fp16 m16n8k8 tensor cores (indexer_score spends ~160 shuffles per
//                       (query, position) pair and is shuffle-bound on every GPU)
//   sparse_attn_tile75  split-K decode / verify attention, same signature as sparse_attn_tile, 16-row tiles:
//                       ~17.4 KB static smem instead of 35.6 KB, so 3 blocks fit Turing's 64 KB SM instead of 1
//   gemv_q8_imma75      dense Q8_0 GEMM for 1..8 tokens on m8n8k16 s8 tensor cores, with quant_act_q8_75 for its
//                       int8 activations (the fp32 FFMA path is ALU-bound on Turing from T = 6)
//
// The two tensor-core kernels exist under the same name on every other arch as __trap() stubs, so the module always
// exports them and cuModuleGetFunction always resolves; the host picks them only when Gpu::arch == 75.
// Only sm_75 instructions are used: HMMA m16n8k8 f16, IMMA m8n8k16 s8, ldmatrix. No cp.async, no bf16 mma, no m16n8k32.

// =============================================================================================================
// Prefill sparse indexer
// score[t][s] = sum_h relu(q[t][h] . k[s]) * w[t][h] for s < n_vis[t]; -INFINITY for n_vis[t] <= s < n.
// Same arguments and contract as indexer_score, plus T (the number of queries), which the grid no longer carries.
//   q [T][32][128] f32 (fake-fp4), k bf16 [n][128], w [T][32] f32 (scaled, bf16-rounded), score [T][n] f32.
// D[32 heads][8 positions] = Q[32][128] . K^T is 2 m16 tiles x 16 k8 steps = 32 HMMA per 8 positions. The K tile
// (64 positions x 128 dims, fp16, 16 KB, chunk index XOR (row & 7) so ldmatrix is conflict-free) is staged once per
// block and shared by its 4 warps; a warp owns one query for the whole kernel, so the query's 64 A-fragment registers
// are loaded once. The epilogue keeps relu(D) * w per head in registers and folds the 8 head groups with 3 shuffles.
// Grid (ceil(T / 4), S): block (x, y) scores 4 queries on position tiles [y * tps, (y + 1) * tps), tps = ceil(tiles / S),
// so the host sizes S for occupancy (3 blocks per SM). Block 128, static smem 16 KB.
// Numerics: q and k are fp4 / fp8-scaled values, exact in fp16 unless a block scale is below 2^-24 or above 65504 (the
// k conversion clamps at +-65504). The head sum is reordered against indexer_score, so near-ties in the top-k can flip.
// =============================================================================================================
#ifdef DSX_TURING
#define IDX75_QPB 4  // queries per block, one per warp

// this thread's share of one 64-position tile of k (8 x 16 B), raw bf16; rows >= n are zero
__device__ __forceinline__ void idx75_load(uint4 (&pre)[8], const __nv_bfloat16 *k, int tile, int n, int tid) {
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int i = tid + j * 128, pos = tile * 64 + (i >> 4);
    pre[j] = pos < n ? __ldg((const uint4 *)(k + (size_t)pos * 128 + (i & 15) * 8)) : make_uint4(0, 0, 0, 0);
  }
}

// bf16 -> fp16 into the swizzled tile: row r, 16-byte chunk c at Kt[r * 16 + (c ^ (r & 7))]
__device__ __forceinline__ void idx75_store(uint4 *Kt, const uint4 (&pre)[8], int tid) {
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int i = tid + j * 128, row = i >> 4;
    Kt[row * 16 + ((i & 15) ^ (row & 7))] = bf16x8_to_f16x8(pre[j]);
  }
}

// one query x one 64-position tile: 8 position groups of 8. sc = this query's score row, vis = its n_vis.
__device__ __forceinline__ void idx75_tile(const uint4 *Kt, const uint32_t (&qa)[2][16][2], const float (&wv)[4], float *sc, int n,
                                           int vis, int tile, int lane) {
  const int c = lane & 3, r8 = lane & 7, m8 = lane >> 3;
#pragma unroll 1
  for (int nt = 0; nt < 8; nt++) {
    float d0[4] = {0.f, 0.f, 0.f, 0.f}, d1[4] = {0.f, 0.f, 0.f, 0.f};  // heads 0..15 and 16..31 x 8 positions
    const uint4 *kr = Kt + (nt * 8 + r8) * 16;
#pragma unroll
    for (int kq = 0; kq < 4; kq++) {
      // ldmatrix x4, matrix m = dims (kq * 4 + m) * 8 .. +8 of positions nt * 8 .. +8: exactly the B fragment of k8 step kq * 4 + m
      uint32_t b[4];
      ldsm4(b, kr + ((kq * 4 + m8) ^ r8));
#pragma unroll
      for (int m = 0; m < 4; m++) {
        mma_f16_k8(d0, qa[0][kq * 4 + m][0], qa[0][kq * 4 + m][1], b[m]);
        mma_f16_k8(d1, qa[1][kq * 4 + m][0], qa[1][kq * 4 + m][1], b[m]);
      }
    }
    // thread (g, c) holds heads g, g + 8 (d0) and g + 16, g + 24 (d1) for positions 2c, 2c + 1; wv[j] is head g + 8 j
    float s0 = fmaxf(d0[0], 0.f) * wv[0] + fmaxf(d0[2], 0.f) * wv[1] + fmaxf(d1[0], 0.f) * wv[2] + fmaxf(d1[2], 0.f) * wv[3];
    float s1 = fmaxf(d0[1], 0.f) * wv[0] + fmaxf(d0[3], 0.f) * wv[1] + fmaxf(d1[1], 0.f) * wv[2] + fmaxf(d1[3], 0.f) * wv[3];
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {  // fold the 8 row groups (lane bits 2..4)
      s0 += __shfl_xor_sync(0xffffffff, s0, o);
      s1 += __shfl_xor_sync(0xffffffff, s1, o);
    }
    if (lane < 4) {
      const int p = tile * 64 + nt * 8 + 2 * c;
      if (p < n) sc[p] = p < vis ? s0 : -INFINITY;
      if (p + 1 < n) sc[p + 1] = p + 1 < vis ? s1 : -INFINITY;
    }
  }
}

extern "C" __global__ void __launch_bounds__(128, 3) indexer_score_tc75(const float *__restrict__ q, const __nv_bfloat16 *__restrict__ k,
                                                                        const float *__restrict__ w, float *score,
                                                                        const int *__restrict__ n_vis, int n, int IH, int ID, int T) {
  if (IH != 32 || ID != 128) __trap();  // the fragment layout below is 32 heads x 128 dims
  __shared__ __align__(16) uint4 Kt[64 * 16];
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, c = lane & 3;
  const int t = blockIdx.x * IDX75_QPB + (tid >> 5);
  const bool qv = t < T;

  // A fragments of this warp's query: [m16 tile][k8 step][row g, row g + 8]
  uint32_t qa[2][16][2];
  float wv[4] = {0.f, 0.f, 0.f, 0.f};
  int vis = 0;
  if (qv) {
    const float *qq = q + (size_t)t * 32 * 128;
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
      for (int kk = 0; kk < 16; kk++) {
        const float2 x0 = __ldg((const float2 *)(qq + (mt * 16 + g) * 128 + kk * 8 + 2 * c));
        const float2 x1 = __ldg((const float2 *)(qq + (mt * 16 + g + 8) * 128 + kk * 8 + 2 * c));
        qa[mt][kk][0] = pack_f16(x0.x, x0.y);
        qa[mt][kk][1] = pack_f16(x1.x, x1.y);
      }
#pragma unroll
    for (int j = 0; j < 4; j++) wv[j] = __ldg(w + (size_t)t * 32 + g + 8 * j);
    vis = n_vis[t];
  } else {
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
      for (int kk = 0; kk < 16; kk++) qa[mt][kk][0] = qa[mt][kk][1] = 0u;
  }
  // positions at or past every query's n_vis in this block need no K tile, only -INFINITY
  int bmax = 0;
#pragma unroll
  for (int j = 0; j < IDX75_QPB; j++) {
    const int tt = blockIdx.x * IDX75_QPB + j;
    if (tt < T) bmax = max(bmax, __ldg(n_vis + tt));
  }
  bmax = min(bmax, n);
  const int ntiles = (n + 63) >> 6, tps = (ntiles + (int)gridDim.y - 1) / (int)gridDim.y;
  const int tb = blockIdx.y * tps, te = min(ntiles, tb + tps), tv = min(te, (bmax + 63) >> 6);
  float *sc = qv ? score + (size_t)t * n : nullptr;

  uint4 pre[8];
  if (tb < tv) idx75_load(pre, k, tb, n, tid);
  for (int tile = tb; tile < tv; tile++) {
    idx75_store(Kt, pre, tid);
    __syncthreads();
    if (tile + 1 < tv) idx75_load(pre, k, tile + 1, n, tid);  // global latency hides behind this tile's HMMAs
    if (qv) idx75_tile(Kt, qa, wv, sc, n, vis, tile, lane);
    __syncthreads();
  }
  if (qv)
    for (int tile = max(tb, tv); tile < te; tile++)
      for (int p = tile * 64 + lane; p < min(n, tile * 64 + 64); p += 32) sc[p] = -INFINITY;
}
#else
// Not Turing: same name so the module exports it; the host only launches it when Gpu::arch == 75
extern "C" __global__ void __launch_bounds__(128) indexer_score_tc75(const float *__restrict__ q, const __nv_bfloat16 *__restrict__ k,
                                                                     const float *__restrict__ w, float *score,
                                                                     const int *__restrict__ n_vis, int n, int IH, int ID, int T) {
  (void)q; (void)k; (void)w; (void)score; (void)n_vis; (void)n; (void)IH; (void)ID; (void)T;
  __trap();
}
#endif

// =============================================================================================================
// Split-K decode / verify attention, 16-row tiles
// Same arguments, grid (T, H / 16, S), block 256 and part layout part[t][z][h][hd + 2] = {unnormalized acc, m, l} as
// sparse_attn_tile, so sparse_attn_merge consumes it unchanged. Static smem is 16 * 520 * 2 + 16 * 16 * 4 + 2 * 16 * 4
// = 17,792 B (sparse_attn_tile: 35,584 B), so with __launch_bounds__(256, 3) three blocks share one 64 KB Turing SM.
// Split z owns rows [z * per, (z + 1) * per), per = ceil((W + K) / S) rounded up to a multiple of 16, handled as
// per / 16 passes of 16 rows with an online softmax carried between them. Launch S = ceil((W + K) / 16): one pass per
// block, twice the blocks of sparse_attn_tile (the part buffer needs room for it). An S sized for 32-row splits
// still works (two passes, same partition as sparse_attn_tile), just with 3 resident blocks per SM.
// Not bit-identical to sparse_attn_tile (the softmax partition and the head-dim sum order differ), same math.
// Prefer Gpu::set_smem_carveout(kernel, 100) so the driver keeps 64 KB for smem. hd must be 512.
// Plain CUDA-core code, built for every arch.
// =============================================================================================================
#define AP75_R 16
#define AP75_H 16
#define AP75_LD 520

// reductions inside each 16-lane half warp
__device__ __forceinline__ float hmax16(float v) {
#pragma unroll
  for (int o = 8; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
  return v;
}
__device__ __forceinline__ float hsum16(float v) {
#pragma unroll
  for (int o = 8; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}

extern "C" __global__ void __launch_bounds__(256, 3) sparse_attn_tile75(const float *q, const __nv_bfloat16 *win, const int *win_idx, int W,
                                                                        const __nv_bfloat16 *comp, const int *comp_idx, int K, float *part,
                                                                        int H, int hd, float scale) {
  __shared__ __align__(16) __nv_bfloat16 R[AP75_R][AP75_LD];
  __shared__ __align__(16) float P[AP75_H][AP75_R];
  __shared__ float Sc[AP75_H];  // factor the accumulators take when a pass raises a head's running max
  __shared__ int ok[AP75_R];
  const int t = blockIdx.x, h0 = blockIdx.y * AP75_H, z = blockIdx.z, S = gridDim.z, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int nrows = W + K;
  int per = (nrows + S - 1) / S;
  per = max((per + AP75_R - 1) / AP75_R, 1) * AP75_R;
  const int npass = per / AP75_R, rr = lane & 15, hf = lane >> 4;
  // scores: warp w = heads 2w, 2w + 1; lane = (row rr, half hf of the 512 dims)
  const float *qa = q + ((size_t)t * H + h0 + 2 * w) * hd + hf * 256, *qb = qa + hd;
  float ma_run = -1e30f, mb_run = -1e30f, la_run = 0.f, lb_run = 0.f;
  // PV: thread = dims 2 * tid, 2 * tid + 1 for all 16 heads
  float acc[AP75_H][2];
#pragma unroll
  for (int h = 0; h < AP75_H; h++) acc[h][0] = acc[h][1] = 0.f;

  for (int pass = 0; pass < npass; pass++) {
    const int base = z * per + pass * AP75_R;
    if (base >= nrows) break;  // uniform: the rest of this split is empty
    for (int c = tid; c < AP75_R * 64; c += 256) {  // 16 rows x 64 chunks of 16 B
      const int r = c >> 6, p16 = c & 63, i = base + r;
      const int idx = i >= nrows ? -1 : (i < W ? win_idx[t * W + i] : comp_idx[t * K + (i - W)]);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (idx >= 0) v = *(const uint4 *)((i < W ? win : comp) + (size_t)idx * hd + p16 * 8);
      *(uint4 *)&R[r][p16 * 8] = v;
      if (p16 == 0) ok[r] = idx >= 0;
    }
    __syncthreads();
    {
      float sa = 0.f, sb = 0.f;
#pragma unroll 4
      for (int d = 0; d < 256; d += 8) {
        const uint4 rv = *(const uint4 *)&R[rr][hf * 256 + d];
        const __nv_bfloat162 *r2 = (const __nv_bfloat162 *)&rv;
        const float4 a0 = __ldg((const float4 *)(qa + d)), a1 = __ldg((const float4 *)(qa + d + 4));
        const float4 b0 = __ldg((const float4 *)(qb + d)), b1 = __ldg((const float4 *)(qb + d + 4));
        const float2 x0 = __bfloat1622float2(r2[0]), x1 = __bfloat1622float2(r2[1]), x2 = __bfloat1622float2(r2[2]), x3 = __bfloat1622float2(r2[3]);
        sa += a0.x * x0.x + a0.y * x0.y + a0.z * x1.x + a0.w * x1.y + a1.x * x2.x + a1.y * x2.y + a1.z * x3.x + a1.w * x3.y;
        sb += b0.x * x0.x + b0.y * x0.y + b0.z * x1.x + b0.w * x1.y + b1.x * x2.x + b1.y * x2.y + b1.z * x3.x + b1.w * x3.y;
      }
      sa += __shfl_xor_sync(0xffffffff, sa, 16);  // the two dim halves of a row
      sb += __shfl_xor_sync(0xffffffff, sb, 16);
      const bool v = ok[rr];
      sa = v ? sa * scale : -1e30f;
      sb = v ? sb * scale : -1e30f;
      const float na = fmaxf(ma_run, hmax16(sa)), nb = fmaxf(mb_run, hmax16(sb));
      const float fa = expf(ma_run - na), fb = expf(mb_run - nb);
      const float pa = v ? expf(sa - na) : 0.f, pb = v ? expf(sb - nb) : 0.f;
      la_run = la_run * fa + hsum16(pa);
      lb_run = lb_run * fb + hsum16(pb);
      ma_run = na;
      mb_run = nb;
      if (hf == 0) {
        P[2 * w][rr] = pa;
        P[2 * w + 1][rr] = pb;
      }
      if (lane == 0) {
        Sc[2 * w] = fa;
        Sc[2 * w + 1] = fb;
      }
    }
    __syncthreads();
    if (pass) {
#pragma unroll
      for (int h = 0; h < AP75_H; h++) {
        const float f = Sc[h];
        acc[h][0] *= f;
        acc[h][1] *= f;
      }
    }
#pragma unroll
    for (int r = 0; r < AP75_R; r += 4) {
      const float2 x0 = __bfloat1622float2(*(const __nv_bfloat162 *)&R[r][2 * tid]);
      const float2 x1 = __bfloat1622float2(*(const __nv_bfloat162 *)&R[r + 1][2 * tid]);
      const float2 x2 = __bfloat1622float2(*(const __nv_bfloat162 *)&R[r + 2][2 * tid]);
      const float2 x3 = __bfloat1622float2(*(const __nv_bfloat162 *)&R[r + 3][2 * tid]);
#pragma unroll
      for (int h = 0; h < AP75_H; h++) {
        const float4 p = *(const float4 *)&P[h][r];
        acc[h][0] += p.x * x0.x;
        acc[h][1] += p.x * x0.y;
        acc[h][0] += p.y * x1.x;
        acc[h][1] += p.y * x1.y;
        acc[h][0] += p.z * x2.x;
        acc[h][1] += p.z * x2.y;
        acc[h][0] += p.w * x3.x;
        acc[h][1] += p.w * x3.y;
      }
    }
    __syncthreads();  // R, P and Sc are rewritten by the next pass
  }
#pragma unroll
  for (int h = 0; h < AP75_H; h++) {
    float *ph = part + (((size_t)t * S + z) * H + h0 + h) * (hd + 2);
    *(float2 *)(ph + 2 * tid) = make_float2(acc[h][0], acc[h][1]);
  }
  if (lane == 0) {
    float *pa = part + (((size_t)t * S + z) * H + h0 + 2 * w) * (hd + 2), *pb = pa + (hd + 2);
    pa[hd] = ma_run;
    pa[hd + 1] = la_run;
    pb[hd] = mb_run;
    pb[hd + 1] = lb_run;
  }
}

// =============================================================================================================
// Dense Q8_0 GEMM for T <= 8 tokens on int8 tensor cores
// y[t][r] = sum_k W[r][k] x[t][k] for a repacked Q8_0 matrix (gemv_q8r layout: qs int8 [rows][k], then d f16 [rows][k/32])
// with x quantized by quant_act_q8_75 (int8 [T][k] in natural order, f32 scale per 256 per token). k % 256 == 0.
// m8n8k16 s8: A = 8 weight rows x 16 k, B = 16 k x 8 tokens, D = int32 [8 rows][8 tokens]. A 32-weight group is two
// MMAs (int32 dot), scaled by the group's f16 d; a 256 chunk's 8 groups are summed in fp32 and scaled by the token's
// x scale. Per lane the 16 k of one MMA are 4 bytes at group offset 8 * (lane & 3) + 4 * j: A and B use the same
// slot -> k map, so every lane loads one 8-byte vector per 32 weights and both MMAs of a group stay inside the group.
// Block 128 = 4 warps: 16 rows (two 8-row tiles share each B fragment); warp w takes 256-chunks w, w + 4, ...; the
// partial sums are added in a fixed order through smem. grid ceil(rows / 16).
// Not bit-identical to gemv_q8r: x is int8 (error ~ 2^-8 of each 256 chunk's max), weights and scales are exact.
// Gate it behind its own flag and compare KL / top-1 before making it default.
// =============================================================================================================
// x [T][ldx] f32 -> q int8 [T][k] (round to nearest, scale = max|x| / 127 per 256), d f32 [T][k / 256]. grid (k / 256, T), block 256.
extern "C" __global__ void quant_act_q8_75(const float *x, int k, int ldx, int8_t *q, float *d) {
  __shared__ float sh[8];
  const int tid = threadIdx.x, t = blockIdx.y, ch = blockIdx.x;
  const float v = x[(size_t)t * ldx + ch * 256 + tid];
  float a = warp_max(fabsf(v));
  if ((tid & 31) == 0) sh[tid >> 5] = a;
  __syncthreads();
  a = sh[0];
#pragma unroll
  for (int j = 1; j < 8; j++) a = fmaxf(a, sh[j]);
  const float dd = a / 127.f, id = dd > 0.f ? 1.f / dd : 0.f;
  q[(size_t)t * k + ch * 256 + tid] = (int8_t)__float2int_rn(v * id);
  if (tid == 0) d[(size_t)t * (k >> 8) + ch] = dd;
}

#ifdef DSX_TURING
#define Q8I_RT 2  // 8-row MMA tiles per warp
static_assert(Q8I_RT * 64 == 128, "the final reduction maps one thread to each (tile, row, token) output");

extern "C" __global__ void __launch_bounds__(128) gemv_q8_imma75(const int8_t *__restrict__ qs, const int8_t *__restrict__ xq,
                                                                 const float *__restrict__ xd, float *__restrict__ y, int rows, int k,
                                                                 int T, int ldy, const __half *__restrict__ d) {
  __shared__ float red[4][Q8I_RT * 64];
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;
  const int r0 = blockIdx.x * (Q8I_RT * 8), nch = k >> 8, nb = k >> 5;
  const int8_t *ap[Q8I_RT];
  const __half *dp[Q8I_RT];
#pragma unroll
  for (int rt = 0; rt < Q8I_RT; rt++) {
    const int row = min(r0 + rt * 8 + g, rows - 1);  // rows past the end read a valid row, their outputs are dropped
    ap[rt] = qs + (size_t)row * k + c * 8;
    dp[rt] = d + (size_t)row * nb;
  }
  const int8_t *bp = xq + (size_t)min(g, T - 1) * k + c * 8;  // B column = token g
  const float *xa = xd + (size_t)min(2 * c, T - 1) * nch, *xb = xd + (size_t)min(2 * c + 1, T - 1) * nch;  // D columns = tokens 2c, 2c + 1
  float tot[Q8I_RT][2];
#pragma unroll
  for (int rt = 0; rt < Q8I_RT; rt++) tot[rt][0] = tot[rt][1] = 0.f;

  for (int ch = w; ch < nch; ch += 4) {
    const int kb = ch * 256;
    uint2 a[Q8I_RT][8], b[8];
    uint4 dv[Q8I_RT];
#pragma unroll
    for (int gi = 0; gi < 8; gi++) {
      b[gi] = __ldg((const uint2 *)(bp + kb + gi * 32));
#pragma unroll
      for (int rt = 0; rt < Q8I_RT; rt++) a[rt][gi] = __ldg((const uint2 *)(ap[rt] + kb + gi * 32));
    }
#pragma unroll
    for (int rt = 0; rt < Q8I_RT; rt++) dv[rt] = __ldg((const uint4 *)(dp[rt] + ch * 8));  // the chunk's 8 group scales (f16)
    const float xs0 = xa[ch], xs1 = xb[ch];
#pragma unroll
    for (int rt = 0; rt < Q8I_RT; rt++) {
      const __half2 *dh = (const __half2 *)&dv[rt];
      float f0 = 0.f, f1 = 0.f;
#pragma unroll
      for (int gi = 0; gi < 8; gi++) {
        int c0 = 0, c1 = 0;
        imma8816(c0, c1, a[rt][gi].x, b[gi].x);
        imma8816(c0, c1, a[rt][gi].y, b[gi].y);
        const float2 sc2 = __half22float2(dh[gi >> 1]);
        const float sc = (gi & 1) ? sc2.y : sc2.x;
        f0 += (float)c0 * sc;
        f1 += (float)c1 * sc;
      }
      tot[rt][0] += f0 * xs0;
      tot[rt][1] += f1 * xs1;
    }
  }
#pragma unroll
  for (int rt = 0; rt < Q8I_RT; rt++) {
    red[w][rt * 64 + g * 8 + 2 * c] = tot[rt][0];
    red[w][rt * 64 + g * 8 + 2 * c + 1] = tot[rt][1];
  }
  __syncthreads();
  {
    // thread = (tile, row, token) = (tid >> 6, (tid >> 3) & 7, tid & 7)
    const int tok = tid & 7, row = r0 + (tid >> 6) * 8 + ((tid >> 3) & 7);
    if (tok < T && row < rows) y[(size_t)tok * ldy + row] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
  }
}
// Wave 17 `eng`: gemv_q8_imma75 with 128-bit weight and xq loads. The 256-weight chunk is 4 x 64 weights; each lane loads
// 16 bytes at 16 * c within the 64 (a uint4 of weights, a uint4 of xq). The 64 weights hold two 32-weight groups: the bytes
// in lanes c = 0, 1 (bytes 0..31) and in lanes c = 2, 3 (bytes 32..63). Each group is summed by 4 imma8816 with the other
// lane half of B zeroed (int32 exact), scaled by its own f16 d, and added in the same gj order (0 lo, 0 hi, 1 lo, ...) as
// gemv_q8_imma75's gi order: bit-identical to gemv_q8_imma75 (test gpu_wave17).
#define Q8I_U4_BODY(NAME, LDW)                                                                                             \
  extern "C" __global__ void __launch_bounds__(128) NAME(const int8_t *__restrict__ qs, const int8_t *__restrict__ xq, \
                                                                           const float *__restrict__ xd, float *__restrict__ y, int rows, int k, \
                                                                           int T, int ldy, const __half *__restrict__ d) { \
    __shared__ float red[4][Q8I_RT * 64];                                                                                  \
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, c = lane & 3;                              \
    const int r0 = blockIdx.x * (Q8I_RT * 8), nch = k >> 8, nb = k >> 5;                                                  \
    const int8_t *ap[Q8I_RT];                                                                                              \
    const __half *dp[Q8I_RT];                                                                                              \
    _Pragma("unroll") for (int rt = 0; rt < Q8I_RT; rt++) {                                                                \
      const int row = min(r0 + rt * 8 + g, rows - 1);                                                                      \
      ap[rt] = qs + (size_t)row * k + c * 16;                                                                              \
      dp[rt] = d + (size_t)row * nb;                                                                                       \
    }                                                                                                                      \
    const int8_t *bp = xq + (size_t)min(g, T - 1) * k + c * 16;                                                            \
    const float *xa = xd + (size_t)min(2 * c, T - 1) * nch, *xb = xd + (size_t)min(2 * c + 1, T - 1) * nch;                \
    const unsigned mlo = c < 2 ? 0xffffffffu : 0u, mhi = ~mlo;                                                            \
    float tot[Q8I_RT][2];                                                                                                  \
    _Pragma("unroll") for (int rt = 0; rt < Q8I_RT; rt++) tot[rt][0] = tot[rt][1] = 0.f;                                  \
    for (int ch = w; ch < nch; ch += 4) {                                                                                  \
      const int kb = ch * 256;                                                                                             \
      uint4 a[Q8I_RT][4], b[4];                                                                                            \
      _Pragma("unroll") for (int gj = 0; gj < 4; gj++) {                                                                   \
        b[gj] = __ldg((const uint4 *)(bp + kb + gj * 64));                                                                 \
        _Pragma("unroll") for (int rt = 0; rt < Q8I_RT; rt++) a[rt][gj] = LDW((const uint4 *)(ap[rt] + kb + gj * 64));    \
      }                                                                                                                    \
      uint4 dv[Q8I_RT];                                                                                                    \
      _Pragma("unroll") for (int rt = 0; rt < Q8I_RT; rt++) dv[rt] = __ldg((const uint4 *)(dp[rt] + ch * 8));              \
      const float xs0 = xa[ch], xs1 = xb[ch];                                                                              \
      _Pragma("unroll") for (int rt = 0; rt < Q8I_RT; rt++) {                                                              \
        const __half2 *dh = (const __half2 *)&dv[rt];                                                                      \
        float f0 = 0.f, f1 = 0.f;                                                                                          \
        _Pragma("unroll") for (int gj = 0; gj < 4; gj++) {                                                                 \
          const uint4 av = a[rt][gj], bv = b[gj];                                                                          \
          int c0 = 0, c1 = 0;                                                                                              \
          imma8816(c0, c1, av.x, bv.x & mlo);                                                                              \
          imma8816(c0, c1, av.y, bv.y & mlo);                                                                              \
          imma8816(c0, c1, av.z, bv.z & mlo);                                                                              \
          imma8816(c0, c1, av.w, bv.w & mlo);                                                                              \
          const float2 sc2 = __half22float2(dh[gj]);                                                                       \
          f0 += (float)c0 * sc2.x;                                                                                         \
          f1 += (float)c1 * sc2.x;                                                                                         \
          c0 = 0, c1 = 0;                                                                                                  \
          imma8816(c0, c1, av.x, bv.x & mhi);                                                                              \
          imma8816(c0, c1, av.y, bv.y & mhi);                                                                              \
          imma8816(c0, c1, av.z, bv.z & mhi);                                                                              \
          imma8816(c0, c1, av.w, bv.w & mhi);                                                                              \
          f0 += (float)c0 * sc2.y;                                                                                         \
          f1 += (float)c1 * sc2.y;                                                                                         \
        }                                                                                                                  \
        tot[rt][0] += f0 * xs0;                                                                                            \
        tot[rt][1] += f1 * xs1;                                                                                            \
      }                                                                                                                    \
    }                                                                                                                      \
    _Pragma("unroll") for (int rt = 0; rt < Q8I_RT; rt++) {                                                                \
      red[w][rt * 64 + g * 8 + 2 * c] = tot[rt][0];                                                                        \
      red[w][rt * 64 + g * 8 + 2 * c + 1] = tot[rt][1];                                                                    \
    }                                                                                                                      \
    __syncthreads();                                                                                                       \
    {                                                                                                                      \
      const int tok = tid & 7, row = r0 + (tid >> 6) * 8 + ((tid >> 3) & 7);                                              \
      if (tok < T && row < rows) y[(size_t)tok * ldy + row] = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];      \
    }                                                                                                                      \
  }
Q8I_U4_BODY(gemv_q8_imma75_u4, __ldg)
Q8I_U4_BODY(gemv_q8_imma75_u4cs, __ldcs)
#undef Q8I_U4_BODY
#else
extern "C" __global__ void __launch_bounds__(128) gemv_q8_imma75(const int8_t *__restrict__ qs, const int8_t *__restrict__ xq,
                                                                 const float *__restrict__ xd, float *__restrict__ y, int rows, int k,
                                                                 int T, int ldy, const __half *__restrict__ d) {
  (void)qs; (void)xq; (void)xd; (void)y; (void)rows; (void)k; (void)T; (void)ldy; (void)d;
  __trap();
}
extern "C" __global__ void __launch_bounds__(128) gemv_q8_imma75_u4(const int8_t *__restrict__ qs, const int8_t *__restrict__ xq,
                                                                    const float *__restrict__ xd, float *__restrict__ y, int rows, int k,
                                                                    int T, int ldy, const __half *__restrict__ d) {
  (void)qs; (void)xq; (void)xd; (void)y; (void)rows; (void)k; (void)T; (void)ldy; (void)d;
  __trap();
}
extern "C" __global__ void __launch_bounds__(128) gemv_q8_imma75_u4cs(const int8_t *__restrict__ qs, const int8_t *__restrict__ xq,
                                                                      const float *__restrict__ xd, float *__restrict__ y, int rows, int k,
                                                                      int T, int ldy, const __half *__restrict__ d) {
  (void)qs; (void)xq; (void)xd; (void)y; (void)rows; (void)k; (void)T; (void)ldy; (void)d;
  __trap();
}
#endif

// =============================================================================================================
// Fused IQ2_XXS prefill GEMM on f16 tensor cores: the expert weights are decoded in registers, never written back as f16
//   y[t][n] = sum_k x[t][k] W[n][k]   x f16 [M][ldx], W IQ2_XXS [N][k], y f32 [M][ldy]; k % 256 == 0, ldx % 8 == 0
// Prefill used to expand every expert matrix with dequant_f16_iq8 (writes ~24 MB of f16 per matrix, 76 us) and then run cuBLAS on it
// (reads those 24 MB again). This reads the 3 MB of raw weights once.
// W is read straight from the expert bytes, either layout: GGUF blocks (ty 16: 66 B per 256 weights = f16 d, then per 32-weight
// group a u32 of four 8-weight grid indices and a u32 of four 7-bit sign patterns + a 4-bit scale s) or repack_expert's layout
// (ty 2016: all blocks' 64 code bytes, then all d). The weight pointer must be 2-byte aligned (4 for ty 2016), x 16-byte aligned.
// The weights are decoded to the same f16 dequant_f16_iq8 makes, d * (s + 0.5) / 4 * q: here as one f16 product of f16(d * (2 s + 1) / 8)
// with the grid value, so within one f16 ulp of it (nrms vs an exact f32 reference 2.9e-4, cuBLAS on the dequantized f16 2.1e-4).
// Activations are the prefill's f16 rows as they are (no quantization). Accumulation is f32 in HMMA m16n8k8.
// An int8 (IMMA m8n8k16) version was built and measured first: one int8 plane is 7e-3 nrms on gaussian and 3e-2 on outlier-channel
// activations (above the 5e-3 target), two planes (hi + lo / 32) are exact enough but need two IMMA per 1024 MACs, which is the same
// tensor time as one f16 HMMA on this chip (88 TFLOPS f16 / f32 accumulate vs 181 TOPS int8 measured), and add an integer scale
// multiply, a conversion and an activation quantization pass per group. It ran slower than this kernel in every shape.
// m16n8k8: A = 16 weight rows x 8 k, B = 8 k x 8 tokens, D = f32 [16 rows][8 tokens]. Lane (g, c) holds A rows g and g + 8 and
// B column g for the k pair (2c, 2c + 1) of the HMMA step. The four k8 steps of a 32-weight group map to k = 8c + 2s + {0, 1}, so
// lane c decodes grid entry c of each of its two rows (8 weights = 4 half2 = the A fragments of the four steps) and loads 16 bytes of
// each token's group (the B fragments of the four steps): every group is 4 HMMA per (16 rows, 8 tokens) tile.
// Block: WR row groups x KSPLIT K-split warps. The block stages, per pass of SG groups, the raw (grid word, sign word) of its BN rows
// and its BM tokens' f16 activations in shared memory (global loads of the next pass are in flight during the HMMA phase); the K-split
// warps (group gi of a pass goes to warp gi % KSPLIT) share the same A/B tiles, so nothing is decoded twice and the SM holds 2+ warps per
// scheduler even for small M. Their f32 partial sums are added in a fixed order through shared memory: the result is deterministic.
// Tiles (BN rows x BM tokens, 128 threads): _t16 32 x 16 (M <= 16), _t32 64 x 32 (16 < M <= 64), _t64 64 x 64 (M > 64).
// grid (ceil(N / BN), ceil(M / BM)), block 128, static shared memory <= 25 KB. Tokens past M read as zero, rows past N are dropped.
// Measured on a 2080 Ti (gate / up 2304 x 5120, down 5120 x 2304) against dequant_f16_iq8 + cublasGemmEx (f16 in, f32 out):
// 3.0-3.4x at M = 16-32 (gate / up), 4.5-4.9x (down), 2.1x / 2.7-3.0x at M = 64, 1.3x / 1.7x at 128, 1.1x / 1.4x at 256.
//
// IQ1_S (iq1s_gemm_hmma75_*: template argument FMT = 1 of the same iqh_gemm, so the tiles, staging, K split, epilogue and launch
// contract are the IQ2_XXS kernels' above; NOT yet measured on a GPU). W is read as GGUF blocks (ty 19: 50 B per 256 weights = f16
// d, qs[32] low grid index bytes, qh u16[8]) or repack_expert's layout (ty 2019: all blocks' 48 body bytes qs[32] + qh u16[8], then all
// d). A 32-weight group is one (qs dword, qh word), staged in the (word, word) slots the IQ2_XXS kernel uses. Entry l (8 weights) of
// a group is iq1s_grid[qs byte l | (qh >> 3l & 7) << 8] (signed bytes g in {-1, 0, 1}) and a weight is d (2 s + 1) (g + delta), s =
// qh >> 12 & 7, delta = -1/8 if qh bit 15 is set else +1/8 (iq1s_value, formats.rs). The operand is one HFMA2, fma(g, D, S) with
// D = f16(d (2 s + 1)) and S = +-D / 8 (both from the group's scalars, S exact while D / 8 is a normal f16): a single rounding of the exact D (g + delta), so
// it is within one f16 ulp of the f16 that dequant_f16_iq8 stores (that rounds the exact d (2 s + 1) (g + delta) once), the same
// class as IQ2_XXS above. g is built from the 8 KB nibble grid (iq1s_grid4, g + 1 per nibble) in shared memory: per 8-weight entry
// one LDS, 3 integer ops to split the nibbles, and per pair one PRMT (the half2 1024 + g + 1) + one HSUB2 (by 1025: exact g). The
// byte-per-weight grid (16 KB) would leave 1-2 blocks per SM, and reading the nibble grid through L1 (as the decode kernel
// tile_iq1s does for its few lookups) puts one scattered 128-byte-line gather per lane entry on the shared L1 pipe, more time than
// the tensor cores spend on the group; the 8 KB copy is 16 words per thread once per block. Static smem 14.4 / 20.6 / 30.8 kB for
// _t16 / _t32 / _t64 (the codebook 8192 B + staged words + activations), 4 / 3 / 2 blocks per SM against the 64 KB of smem.
// =============================================================================================================
#define IQH_SG 4  // 32-weight groups staged per pass (a 256-weight block is 8 / IQH_SG passes)

// A fragments (the four k8 steps, each a half2 of two consecutive weights) of grid entry c of one (row, 32-weight group):
// w2 = (grid index word, sign + scale word) of the group, dbits = the block's f16 d
__device__ __forceinline__ uint4 iqh_entry(uint2 w2, unsigned short dbits, int c, const uint2 *Gs, const uint8_t *Ks) {
  const uint32_t gw = w2.x, sw = w2.y;
  const uint2 gr = Gs[__byte_perm(gw, 0, 0x4440 | c)];  // entry c's 8 grid values as bytes
  const uint32_t sb = Ks[(sw >> (7 * c)) & 127];          // its 8 sign bits (ksigns_iq2xs)
  // db = f16(d) * ((2 s + 1) / 8) as one f16 product; nk = -1024 db (exact), so that fma(db, 1024 + q, nk) = db q with one rounding
  const uint32_t nsc = (((sw >> 27) & 0x1e) | 1u) | 0x6400u;  // the half 1024 + 2 s + 1
  const __half sc = __hfma(*(const __half *)&nsc, __float2half(0.125f), __float2half(-128.f));
  const __half dbh = __hmul(__ushort_as_half(dbits), sc);
  const __half2 db2 = __half2half2(dbh), nk2 = __hmul2(db2, __float2half2_rn(-1024.f));
  uint32_t o[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t m = __byte_perm(j < 2 ? gr.x : gr.y, 0x64646464u, (j & 1) ? 0x5342 : 0x5140);  // halves 1024 + q, q of weights 2j, 2j + 1
    const __half2 v = __hfma2(db2, *(const __half2 *)&m, nk2);
    // sign bits 2j and 2j + 1 of sb to bits 15 and 31 (no other bit of either product lands there)
    o[j] = *(const uint32_t *)&v ^ ((sb * ((1u << (15 - 2 * j)) + (1u << (30 - 2 * j)))) & 0x80008000u);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// IQ1_S counterpart of iqh_entry: w2 = (qs dword, qh word) of the group = the four low grid index bytes and the group's u16 qh (bits
// 3l .. 3l + 2 the index's high bits of entry l, bits 12 .. 14 the scale s, bit 15 the sign of the shift), dbits = the block's f16 d.
// Weight = d (2 s + 1) (g + delta), g in {-1, 0, 1} from the grid, delta = -1/8 if qh bit 15 is set else +1/8 (dequant_f16_iq8).
// D = f16(d (2 s + 1)) is the one rounded value; S = +-D / 8 is exact while it is a normal f16, so fma(g, D, S) is the single rounding f16(D (g + delta)) of an
// exact product: within one f16 ulp of the f16 dequant_f16_iq8 stores (it rounds the exact d (2 s + 1) (g + delta) once).
// G4 = iq1s_grid4: byte j of an entry = (g_j + 1) | (g_{j+4} + 1) << 4, so one PRMT per pair builds the half2 (1024 + g + 1) and one
// HSUB2 by 1025 turns it into the exact half2 g (the same 0x6400 trick as iqh_entry; no sign fix-up is needed, g carries it).
__device__ __forceinline__ uint4 iq1h_entry(uint2 w2, unsigned short dbits, int c, const uint32_t *G4) {
  const uint32_t qs = w2.x, qh = w2.y;
  const uint32_t gn = G4[__byte_perm(qs, 0, 0x4440 | c) | (((qh >> (3 * c)) & 7u) << 8)];  // entry c's eight (g + 1) nibbles
  const uint32_t nsc = (((qh >> 11) & 0xeu) | 1u) | 0x6400u;                               // the half 1024 + 2 s + 1
  const __half dd = __hmul(__ushort_as_half(dbits), __hsub(*(const __half *)&nsc, __float2half(1024.f)));  // D
  const __half sh = __ushort_as_half((unsigned short)(__half_as_ushort(__hmul(dd, __float2half(0.125f))) ^ (qh & 0x8000u)));  // S
  const __half2 d2 = __half2half2(dd), s2 = __half2half2(sh), c1025 = __float2half2_rn(1025.f);
  const uint32_t lo = gn & 0x0f0f0f0fu, hi = (gn >> 4) & 0x0f0f0f0fu;  // nibbles of weights 0 .. 3 and 4 .. 7, one per byte
  uint32_t o[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t m = __byte_perm(j < 2 ? lo : hi, 0x64646464u, (j & 1) ? 0x5342 : 0x5140);  // halves 1024 + g + 1 of weights 2j, 2j + 1
    const __half2 v = __hfma2(__hsub2(*(const __half2 *)&m, c1025), d2, s2);
    o[j] = *(const uint32_t *)&v;
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// the entry decoder of format FMT (0 = IQ2_XXS, 1 = IQ1_S): w2 is the staged (word, word) of one (row, 32-weight group)
template <int FMT>
__device__ __forceinline__ uint4 iqh_dec(uint2 w2, unsigned short dbits, int c, const uint2 *Gs, const uint8_t *Ks, const uint32_t *G4) {
  if constexpr (FMT == 1) {
    (void)Gs; (void)Ks;
    return iq1h_entry(w2, dbits, c, G4);
  } else {
    (void)G4;
    return iqh_entry(w2, dbits, c, Gs, Ks);
  }
}

#ifdef DSX_TURING
template <int WR, int KSPLIT, int RT, int TT, int SG, int FMT = 0>
__device__ __forceinline__ void iqh_gemm(const uint8_t *__restrict__ w, int ty, const __half *__restrict__ x, int ldx, float *__restrict__ y, int M,
                                         int N, int k, int ldy) {
  constexpr int NW = WR * KSPLIT, NT = NW * 32, BN = WR * RT * 16, BM = TT * 8;
  constexpr int HN = 8 / SG, RSA = SG * 64 + 64;  // RSA: smem row stride in bytes, 64 mod 128 keeps the 16-byte lane loads conflict-free
  constexpr int NPAIR = BN * SG, NPP = (NPAIR + NT - 1) / NT, PRE = BM * SG * 4 / NT;
  constexpr int XSZ = BM * RSA > (KSPLIT - 1) * WR * RT * TT * 512 ? BM * RSA : (KSPLIT - 1) * WR * RT * TT * 512;
  static_assert((BM * SG * 4) % NT == 0 && 8 % SG == 0 && SG % KSPLIT == 0 && NT % SG == 0, "staging maps whole 16-byte segments to threads");
  // codebooks: IQ2_XXS 256 grid rows + 128 sign bytes, IQ1_S 2048 nibble rows (the other format's arrays stay one element)
  __shared__ __align__(16) uint2 Gs[FMT == 0 ? 256 : 1];
  __shared__ __align__(16) uint8_t Ks[FMT == 0 ? 128 : 1];
  __shared__ __align__(16) uint32_t G4[FMT == 1 ? 2048 : 1];
  __shared__ __align__(16) uint2 Wr[BN * SG];
  __shared__ __align__(16) unsigned short Wd[BN];
  __shared__ __align__(16) uint8_t Xs[XSZ];
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, c = lane & 3, wid = tid >> 5, wr = wid / KSPLIT, ks = wid % KSPLIT;
  const int n0 = blockIdx.x * BN, tok0 = blockIdx.y * BM, nkb = k >> 8;
  const bool rp = ty >= 2000;
  const size_t nbt = (size_t)N * nkb;
  if constexpr (FMT == 1) {
    for (int i = tid; i < 2048; i += NT) G4[i] = iq1s_grid4[i];
  } else {
    for (int i = tid; i < 256; i += NT) Gs[i] = ((const uint2 *)iq2xxs_grid)[i];
    for (int i = tid; i < 128; i += NT) Ks[i] = ksigns_iq2xs[i];
  }

  float acc[RT][TT][4];
#pragma unroll
  for (int rt = 0; rt < RT; rt++)
#pragma unroll
    for (int tt = 0; tt < TT; tt++) acc[rt][tt][0] = acc[rt][tt][1] = acc[rt][tt][2] = acc[rt][tt][3] = 0.f;

  uint32_t ww[NPP][3];
  int shv[NPP];
  unsigned short dd[NPP];
  uint4 pre[PRE];
  // global loads of pass (ch, h): this thread's (row, group) weight words, d at the first pass of a block, and activation segments
  auto load_pass = [&](int ch, int h) {
#pragma unroll
    for (int i = 0; i < NPP; i++) {
      const int pp = tid + i * NT, q = pp % SG, r = pp / SG;
      dd[i] = 0;
      if (NPAIR % NT == 0 || pp < NPAIR) {
        const size_t b = (size_t)min(n0 + r, N - 1) * nkb + ch;  // rows past N read the last row, their outputs are dropped
        const int gq = h * SG + q;
        if constexpr (FMT == 1) {
          // IQ1_S: the group's (qs dword, qh word). The body (qs[32], then qh u16[8]) starts 2 bytes into a 50-byte GGUF block (the
          // blocks are only 2-byte aligned, so 16-bit loads) and is 4-byte aligned in the repacked layout (d array after all bodies)
          const unsigned short *bp = (const unsigned short *)(rp ? w + b * 48 : w + b * 50 + 2);
          if (h == 0 && q == 0) dd[i] = rp ? ((const unsigned short *)(w + nbt * 48))[b] : *(const unsigned short *)(w + b * 50);
          ww[i][0] = rp ? ((const uint32_t *)bp)[gq] : (uint32_t)bp[2 * gq] | ((uint32_t)bp[2 * gq + 1] << 16);
          ww[i][1] = bp[16 + gq];  // qh[gq]
          ww[i][2] = 0u;
          shv[i] = 0;
        } else {
          const uint32_t *wp;
          int sh;
          if (rp) {
            wp = (const uint32_t *)(w + b * 64);
            sh = 0;
            if (h == 0 && q == 0) dd[i] = ((const unsigned short *)(w + nbt * 64))[b];
          } else {
            const uintptr_t a = (uintptr_t)w + b * 66;  // the code bytes start at a + 2: word aligned when a & 2
            const bool al = (a & 2) != 0;
            wp = (const uint32_t *)(a + (al ? 2 : 0));
            sh = al ? 0 : 16;  // funnel shift that undoes a 2-byte misalignment
            if (h == 0 && q == 0) dd[i] = *(const unsigned short *)a;
          }
          ww[i][0] = wp[2 * gq];
          ww[i][1] = wp[2 * gq + 1];
          ww[i][2] = gq < 7 ? wp[2 * gq + 2] : (sh ? (uint32_t)((const unsigned short *)wp)[32] : 0u);  // the block's last 16 bits
          shv[i] = sh;
        }
      } else {
        ww[i][0] = ww[i][1] = ww[i][2] = 0u, shv[i] = 0;
      }
    }
#pragma unroll
    for (int j = 0; j < PRE; j++) {
      const int s = tid + j * NT, t = s / (SG * 4), q = s % (SG * 4), tok = tok0 + t;
      pre[j] = tok < M ? __ldg((const uint4 *)(x + (size_t)tok * ldx + ch * 256 + h * SG * 32) + q) : make_uint4(0, 0, 0, 0);
    }
  };

  load_pass(0, 0);
  for (int ch = 0; ch < nkb; ch++) {
#pragma unroll
    for (int h = 0; h < HN; h++) {
      __syncthreads();  // every warp is done with the previous pass's staged data
#pragma unroll
      for (int i = 0; i < NPP; i++) {
        const int pp = tid + i * NT, q = pp % SG, r = pp / SG;
        if (NPAIR % NT == 0 || pp < NPAIR) {
          if constexpr (FMT == 1) Wr[pp] = make_uint2(ww[i][0], ww[i][1]);
          else Wr[pp] = make_uint2(__funnelshift_r(ww[i][0], ww[i][1], shv[i]), __funnelshift_r(ww[i][1], ww[i][2], shv[i]));
          if (h == 0 && q == 0) Wd[r] = dd[i];
        }
      }
#pragma unroll
      for (int j = 0; j < PRE; j++) {
        const int s = tid + j * NT;
        *(uint4 *)&Xs[(s / (SG * 4)) * RSA + (s % (SG * 4)) * 16] = pre[j];
      }
      if (h + 1 < HN || ch + 1 < nkb) load_pass(h + 1 < HN ? ch : ch + 1, h + 1 < HN ? h + 1 : 0);  // in flight during the HMMA phase
      __syncthreads();

      unsigned short dr[RT][2];
#pragma unroll
      for (int rt = 0; rt < RT; rt++) {
        dr[rt][0] = Wd[(wr * RT + rt) * 16 + g];
        dr[rt][1] = Wd[(wr * RT + rt) * 16 + g + 8];
      }
#pragma unroll
      for (int gj = 0; gj < SG / KSPLIT; gj++) {
        const int gi = gj * KSPLIT + ks;
        uint4 a[RT][2];
#pragma unroll
        for (int rt = 0; rt < RT; rt++) {
          const int ra = (wr * RT + rt) * 16 + g;
          a[rt][0] = iqh_dec<FMT>(Wr[ra * SG + gi], dr[rt][0], c, Gs, Ks, G4);
          a[rt][1] = iqh_dec<FMT>(Wr[(ra + 8) * SG + gi], dr[rt][1], c, Gs, Ks, G4);
        }
#pragma unroll
        for (int tt = 0; tt < TT; tt++) {
          const uint4 b = *(const uint4 *)&Xs[(tt * 8 + g) * RSA + gi * 64 + c * 16];
#pragma unroll
          for (int rt = 0; rt < RT; rt++) {
            mma_f16_k8(acc[rt][tt], a[rt][0].x, a[rt][1].x, b.x);
            mma_f16_k8(acc[rt][tt], a[rt][0].y, a[rt][1].y, b.y);
            mma_f16_k8(acc[rt][tt], a[rt][0].z, a[rt][1].z, b.z);
            mma_f16_k8(acc[rt][tt], a[rt][0].w, a[rt][1].w, b.w);
          }
        }
      }
    }
  }
  if (KSPLIT > 1) {  // add the K-split partial sums in a fixed order: warp ks = 0 takes partials 1 .. KSPLIT - 1
    __syncthreads();
    float *red = (float *)Xs;
    if (ks > 0) {
#pragma unroll
      for (int rt = 0; rt < RT; rt++)
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
          for (int e = 0; e < 4; e++) red[(((ks - 1) * WR + wr) * RT * TT * 4 + (rt * TT + tt) * 4 + e) * 32 + lane] = acc[rt][tt][e];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int p = 0; p < KSPLIT - 1; p++)
#pragma unroll
        for (int rt = 0; rt < RT; rt++)
#pragma unroll
          for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[rt][tt][e] += red[((p * WR + wr) * RT * TT * 4 + (rt * TT + tt) * 4 + e) * 32 + lane];
    }
  }
  if (ks == 0) {
#pragma unroll
    for (int rt = 0; rt < RT; rt++) {
      const int row = n0 + (wr * RT + rt) * 16 + g;
#pragma unroll
      for (int tt = 0; tt < TT; tt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int tok = tok0 + tt * 8 + 2 * c + e;
          if (tok < M) {
            if (row < N) y[(size_t)tok * ldy + row] = acc[rt][tt][e];
            if (row + 8 < N) y[(size_t)tok * ldy + row + 8] = acc[rt][tt][2 + e];
          }
        }
    }
  }
}
#endif

// one body for every arch: sm_75 runs iqh_gemm, the rest trap (the module always exports the kernels, the host picks them on arch 75)
template <int WR, int KSPLIT, int RT, int TT, int SG, int FMT = 0>
__device__ __forceinline__ void iqh_run(const uint8_t *w, int ty, const __half *x, int ldx, float *y, int M, int N, int k, int ldy) {
#ifdef DSX_TURING
  iqh_gemm<WR, KSPLIT, RT, TT, SG, FMT>(w, ty, x, ldx, y, M, N, k, ldy);
#else
  (void)w; (void)ty; (void)x; (void)ldx; (void)y; (void)M; (void)N; (void)k; (void)ldy;
  __trap();
#endif
}
// 32 rows x 16 tokens, 4 blocks per SM
extern "C" __global__ void __launch_bounds__(128, 4) iq2xxs_gemm_hmma75_t16(const uint8_t *__restrict__ w, int ty, const __half *__restrict__ x, int ldx,
                                                                           float *__restrict__ y, int M, int N, int k, int ldy) {
  iqh_run<2, 2, 1, 2, IQH_SG>(w, ty, x, ldx, y, M, N, k, ldy);
}
// 64 rows x 32 tokens
extern "C" __global__ void __launch_bounds__(128, 3) iq2xxs_gemm_hmma75_t32(const uint8_t *__restrict__ w, int ty, const __half *__restrict__ x, int ldx,
                                                                           float *__restrict__ y, int M, int N, int k, int ldy) {
  iqh_run<2, 2, 2, 4, IQH_SG>(w, ty, x, ldx, y, M, N, k, ldy);
}
// 64 rows x 64 tokens
extern "C" __global__ void __launch_bounds__(128, 2) iq2xxs_gemm_hmma75_t64(const uint8_t *__restrict__ w, int ty, const __half *__restrict__ x, int ldx,
                                                                           float *__restrict__ y, int M, int N, int k, int ldy) {
  iqh_run<2, 2, 2, 8, IQH_SG>(w, ty, x, ldx, y, M, N, k, ldy);
}

// the fused IQ1_S GEMM: the same tiles and launch contract, ty 19 (GGUF blocks) or 2019 (repack_expert layout). Static smem 14.4 kB
// (_t16, 4 blocks per SM), 20.6 kB (_t32, 3) and 30.8 kB (_t64, 2): each fits its blocks-per-SM bound in the 64 KB carve-out with the
// 1 KB reserved per block (the figure of newer architectures, so conservative on sm_75; the host asks for the carve-out, prefill.rs load_optional_kernels)
// 32 rows x 16 tokens
extern "C" __global__ void __launch_bounds__(128, 4) iq1s_gemm_hmma75_t16(const uint8_t *__restrict__ w, int ty, const __half *__restrict__ x, int ldx,
                                                                         float *__restrict__ y, int M, int N, int k, int ldy) {
  iqh_run<2, 2, 1, 2, IQH_SG, 1>(w, ty, x, ldx, y, M, N, k, ldy);
}
// 64 rows x 32 tokens
extern "C" __global__ void __launch_bounds__(128, 3) iq1s_gemm_hmma75_t32(const uint8_t *__restrict__ w, int ty, const __half *__restrict__ x, int ldx,
                                                                         float *__restrict__ y, int M, int N, int k, int ldy) {
  iqh_run<2, 2, 2, 4, IQH_SG, 1>(w, ty, x, ldx, y, M, N, k, ldy);
}
// 64 rows x 64 tokens
extern "C" __global__ void __launch_bounds__(128, 2) iq1s_gemm_hmma75_t64(const uint8_t *__restrict__ w, int ty, const __half *__restrict__ x, int ldx,
                                                                         float *__restrict__ y, int M, int N, int k, int ldy) {
  iqh_run<2, 2, 2, 8, IQH_SG, 1>(w, ty, x, ldx, y, M, N, k, ldy);
}

// =============================================================================================================
// Fused Q6 plane GEMM on f16 tensor cores: q6k_gemm_hmma75_{m16,m32}_{r64,r32,r16} + the activation pre-pass q6k_act_f16_75
//   y[t][r] = sum_k W[r][k] x[t][k] for t < T <= 32, W the q6.rs planes (lo nibbles, hi 2-bit codes, int8 sub-scales per 16, f16 d per 256).
// gemv_q6g4 / gemv_q6s8 re-read the whole matrix for every tile of MAXT = 8 tokens and are FFMA-bound at that (q6f + FMA per weight per
// token): at 8 / 16 / 32 streams they were 73 / 147 / 297 ms of a decode step. This reads every weight once for all 32 tokens.
// One kernel serves both old layouts: the planes are the same, the old q6g4 / q6s8 split was only a thread mapping (4 rows per lane x 32 lanes
// or 4 rows x 8 lanes) that suited k = 5120..8192 vs q_b's k = 1280; the tensor-core tiles below have no such constraint (k % 256 == 0).
//
// Weight value = d * sc * (code - 32), code = lo nibble | hi 2 bits << 4. A (16 rows x 8 k per HMMA) is built in registers as the exact f16
// (code - 32) * sc (|product| <= 4096: exact below 2048, within 2^-12 relative above, an odd product in 2048..4096 is the only rounding), the f16
// d stays out of the f16 operand: each warp sums one 256-weight chunk into a zeroed fp32 fragment `part`, then acc += d[row] * part (fp32),
// so a weight carries no d rounding. B (8 tokens x 8 k) is x as f16.
// Activations: q6k_act_f16_75 first converts x f32 [T][ldx] to f16 (one block per token). The row is scaled by the exact power of two that puts
// its largest |x| in [2^14, 2^15), so no activation can overflow f16 (65504) or collapse into the subnormals, and q6k_gemm multiplies the token's
// output by the exact inverse (stored after the f16 rows, xs[t]). Rows with an inf in them keep scale 1 (the inf and NaN propagate).
// The only rounding left is x to f16 (2^-11 relative per element, nrms ~3e-4 over a dot, like cuBLAS f16 in the prefill).
//
// m16n8k8: A = 16 weight rows x 8 k, B = 8 k x 8 tokens, D f32 [16 rows][8 tokens]. Lane (g, c) holds A rows g and g + 8, k pair (2c, 2c + 1) of each
// step, and B column g. A 32-weight group is four k8 steps: lane c decodes lo word c (8 weights, byte j = weights j | j + 4 << 4), the hi word
// c / 2 (its half: >> 4 * (c & 1)) and sub-scale byte c / 2 of the group, and step s is weights 8c + 2s, 8c + 2s + 1: A and B use the same slot -> k
// map, so lane c loads 16 B of each token's group as one LDS.128 (the B fragments of the four steps).
// Block 128 = WR x KSPLIT warps (WR * KSPLIT = 4): warp (wr, ks) owns rows [16 wr, 16 wr + 16) of the block's BN = 16 WR rows; a pass of SG = 4
// groups (128 weights, 2 per 256 chunk) is staged in shared memory by the whole block (one 32 B record per (row, group): lo, hi, sc, d; and the
// 8 * TT tokens' f16 activations), the KSPLIT warps of a row tile take the groups gi % KSPLIT of the pass and add their partial sums in a fixed
// order through shared memory, so the result is deterministic and does not depend on T (m16 vs m32 give the same bits for a row).
// Rows per block (r64 / r32 / r16 = WR 4 / 2 / 1, KSPLIT 1 / 2 / 4) is the host's choice by N (blocks >= ~2 per SM-slot; x is re-read once per block
// from L2, so bigger BN means less L2 traffic). All rows of one block must read the same x slice: rpg % BN == 0 (rpg = rows per x group, o_a's
// group of o_lora rows; plain GEMV: rpg = rows, xgs = 0).
// m16: T <= 16 (2 token tiles), m32: T <= 32 (4). Tokens past T read as zero and are not written; rows past `rows` read the last row and are dropped.
// m8 (q6k_gemm_hmma75_m8_{r32,r16}, T <= 8, the decode step at B = 4..8 and the verify passes): one token tile, so the HMMA count, the f16 activations staged and the
// accumulators are half of m16's (which spends its second tile on zero tokens at T <= 8), and a pass is SG = 8 groups = a whole 256-weight chunk instead of 4:
// twice the bytes in flight per block (every block waits one DRAM round trip per pass, and the small matrices run 32 .. 144 blocks, below what 68 SMs need to
// cover the memory latency), a 128 B run of lo per row and pass instead of 64 B (fewer DRAM row misses on the big ones), half the barriers, d folded once per
// pass. The warps still take the groups gi % KSPLIT of a pass in order, so each warp adds the same groups in the same order as in the SG = 4 kernels and the
// bits of a row are those of q6k_gemm_hmma75_m16_r32 / r16 (the emulator and the GPU test check it bit for bit).
// Static smem: 14.3 / 19.5 kB (m16 / m32, r64), 3 blocks per SM. Alignment: lo 16 B, hi 8 B, sc / d 2 B, x 16 B (ldx % 8 == 0, xgs % 8 == 0).
// Wave 11B (every row below has the bits of the m8 kernel it replaces, the emulator and the GPU test check it): _pair runs two plain GEMVs over one x in one launch (q_a + kv: kv's 32
// blocks left 36 of 68 SMs idle; sh_gate + sh_up), _swiglu reads the gate AND the up rows of a block against one x tile (the x tile staged once for both) and writes
// h = bf16(silu(min(g, lim)) * clamp(u, -lim, lim)) from the accumulators, and _k512 takes two 256-weight chunks per pass (twice the contiguous bytes per row and pass, half
// the barriers, k % 512 == 0), folding each chunk's d where its groups end. ptxas sm_75: _pair 76 regs / 8960 B (as m8_r16), _swiglu 123 / 13312 (4 blocks per SM), _k512 r16 121 / 17152
// (3), r32 149 / 25600 (2), all with 0 spills.
// Wave 12B (DSX_Q6K_K512): _pair_k512 is the pair with two chunks per pass (k % 512 == 0: q_a + kv, sh_gate + sh_up) and _k512t the k512 kernels for any k % 256 == 0: the template flag KT gives an odd chunk
// count a last pass of one chunk (its groups past the row end are neither read nor computed), so q_b / idx_q_b (k 1280) and sh_down (k 2304) can take 512-weight passes too. A row has the bits of the m8 kernel
// of its rows per block in every case; KT = false compiles to the SASS of before (every earlier kernel is instruction for instruction the same). ptxas sm_75: _pair_k512 119 regs / 17152 B (3 blocks per SM),
// _k512t r16 117 / 17152 (3), r32 144 / 25600 (2), all with 0 spills.
// =============================================================================================================
// q6h:begin
#define Q6H_SG 4  // 32-weight groups staged per pass (a 256-weight chunk is two passes)

// x [T][ldx] f32 -> y f16 [T][ldx], then the T inverse scales as f32 right after (y + T * ldx; 16 B aligned as ldx % 8 == 0). grid T, block 256, ldx % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) q6k_act_f16_75(const float *__restrict__ x, __half *__restrict__ y, int ldx) {
  __shared__ float sh[8];
  const int t = blockIdx.x, tid = threadIdx.x, n4 = ldx >> 2;
  const float4 *xp = (const float4 *)(x + (size_t)t * ldx);
  float m = 0.f;  // fmaxf ignores NaN: a NaN element stays NaN through the conversion
  for (int i = tid; i < n4; i += 256) {
    const float4 v = __ldg(xp + i);
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  m = warp_max(m);
  if ((tid & 31) == 0) sh[tid >> 5] = m;
  __syncthreads();
  m = sh[0];
#pragma unroll
  for (int j = 1; j < 8; j++) m = fmaxf(m, sh[j]);
  // scale 2^e puts max|x| in [2^14, 2^15); e is within +-126 so 2^e and 2^-e are normal floats; an inf anywhere (or an all-zero row) keeps e = 0
  const int e = (m > 0.f && m < INFINITY) ? max(-126, min(126, 14 - ilogbf(m))) : 0;
  const float s = ldexpf(1.f, e);
  const float4 *x4 = (const float4 *)(x + (size_t)t * ldx);
  uint4 *y4 = (uint4 *)(y + (size_t)t * ldx);
  for (int i = tid; i < (ldx >> 3); i += 256) {
    const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
    y4[i] = make_uint4(pack_f16(a.x * s, a.y * s), pack_f16(a.z * s, a.w * s), pack_f16(b.x * s, b.y * s), pack_f16(b.z * s, b.w * s));
  }
  if (tid == 0) ((float *)(y + (size_t)gridDim.x * ldx))[t] = ldexpf(1.f, -e);
}

#ifdef DSX_TURING
// The four half2 A fragments (k8 steps 0..3) of one lane's 8 weights of a 32-weight group: lw = lo word c, hword = hi word c / 2, sc = the int8
// sub-scale of the lane's 16 weights. code bytes q0 (weights 0..3) and q1 (weights 4..7) -> half 1024 + code (the 0x6400 trick, exact) -> code - 32
// (exact) -> times sc (one f16 multiply, exact below 2048).
__device__ __forceinline__ uint4 q6h_entry(uint32_t lw, uint32_t hword, int c, int sc) {
  const uint32_t hw = hword >> (4 * (c & 1));
  const uint32_t q0 = (lw & 0x0f0f0f0fu) | ((hw << 4) & 0x30303030u);
  const uint32_t q1 = ((lw >> 4) & 0x0f0f0f0fu) | ((hw << 2) & 0x30303030u);
  const __half2 s2 = __half2half2(__short2half_rn((short)sc)), c1056 = __float2half2_rn(1056.f);
  uint32_t o[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t m = __byte_perm(j < 2 ? q0 : q1, 0x64646464u, (j & 1) ? 0x5342 : 0x5140);  // halves 1024 + code of weights 2j, 2j + 1
    const __half2 v = __hmul2(__hsub2(*(const __half2 *)&m, c1056), s2);
    o[j] = *(const uint32_t *)&v;
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

// record of (row r, group q) in the staged pass: lo uint4 at +0, hi uint2 at +16, sc u16 at +24, d u16 at +26 (row stride WSA = SG * 32 + 16 = 144 / 272 B:
// 16 mod 128 keeps the lane loads conflict-free; the staging stores are conflict-free at SG = 4 and 2-way at SG = 8, where the 8 threads of one 128-bit phase
// write the 8 records of one row 32 B apart: a few cycles per pass, not on the critical path)
__device__ __forceinline__ uint4 q6h_dec(const uint8_t *rec, int c) {
  return q6h_entry(*(const uint32_t *)(rec + 4 * c), *(const uint32_t *)(rec + 16 + 4 * (c >> 1)), c, *(const int8_t *)(rec + 24 + (c >> 1)));
}

// `Q6Up`: the second weight set and the clamp of the fused gate + up + SwiGLU kernel (q6h_gemm NSET = 2; the first set is the gate, `y` the f32 h rows)
struct Q6Up {
  const uint8_t *lo, *hi;
  const int8_t *sc;
  const __half *d;
  float lim;
};

// swiglu (dsx.cu) of one gate / up pair with the weight 1: h = bf16(silu(min(g, lim)) * clamp(u, -lim, lim))
__device__ __forceinline__ float q6h_swiglu(float g, float u, float lim) {
  const float gv = fminf(g, lim), uv = fminf(fmaxf(u, -lim), lim);
  return bf16r(gv / (1.f + expf(-gv)) * uv);
}

// bx: the block's index within its matrix (blockIdx.x; the pair kernel offsets it for its second matrix). NSET = 2: every warp reads the rows n0 .. of BOTH weight
// sets (`lo` .. and `up`) against the one x tile and the epilogue writes swiglu(gate, up): each row's bits are those of NSET = 1 (same groups, same order).
// SG = 16: a pass is two 256-weight chunks: the d of each is folded where its groups end, so a row's bits are those of SG = 8. k % 512 == 0, or with KT (Wave 12B) any
// k % 256 == 0: the last pass of an odd chunk count holds the one chunk left over (its groups past the row end are not read and not computed), so a row's bits are still those of SG = 8.
// EPI = 1 (Wave 19B `obhc`): instead of storing y, the epilogue applies hc_post_elem to this GEMM's output rows with the
// residual `hc_h` [T][4][hcd] and mixes `hc_mix` [T][24] (the elementwise body of hc_post_grid on the value y would hold)
template <int WR, int KSPLIT, int TT, int SG = Q6H_SG, int NSET = 1, bool KT = false, int EPI = 0>
__device__ __forceinline__ void q6h_gemm(const uint8_t *__restrict__ lo, const __half *__restrict__ x, const float *__restrict__ xs, float *__restrict__ y, int rows,
                                         int k, int T, int ldx, int ldy, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc,
                                         const __half *__restrict__ d, int rpg, int xgs, int bx, const Q6Up &up = Q6Up(),
                                         float *__restrict__ hc_h = nullptr, const float *__restrict__ hc_mix = nullptr, int hcd = 0) {
  constexpr int NT = WR * KSPLIT * 32, BN = WR * 16, BM = TT * 8, NROW = NSET * BN;
  constexpr int RSA = SG * 64 + 64, WSA = SG * 32 + 16;  // x tile row stride (64 mod 128: conflict-free LDS.128) and record row stride, bytes
  constexpr int NPAIR = NROW * SG, NPP = (NPAIR + NT - 1) / NT, PRE = BM * SG * 4 / NT;
  constexpr int XRED = (KSPLIT - 1) * WR * TT * 512 * NSET, XSZ = BM * RSA > XRED ? BM * RSA : XRED;
  static_assert(NT == 128 && (BM * SG * 4) % NT == 0 && SG % KSPLIT == 0 && (SG == 4 || SG == 8 || SG == 16) && (NSET == 1 || NSET == 2) && (!KT || SG == 16),
                "staging maps whole 16-byte segments to threads; a chunk is 1 or 2 passes, a pass 1 or 2 chunks; the k tail is a 512-weight pass's");
  __shared__ __align__(16) uint8_t Ws[NROW * WSA];
  __shared__ __align__(16) uint8_t Xs[XSZ];
  const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, c = lane & 3, wid = tid >> 5, wr = wid / KSPLIT, ks = wid % KSPLIT;
  const int n0 = bx * BN, nch = k >> 8, npass = KT ? (nch + 1) >> 1 : nch * 8 / SG;
  x += (size_t)(min(n0, rows - 1) / rpg) * xgs;  // every row of the block reads the same x slice (host: rpg % BN == 0)

  float acc[NSET][TT][4], part[NSET][TT][4];
#pragma unroll
  for (int s = 0; s < NSET; s++)
#pragma unroll
    for (int tt = 0; tt < TT; tt++) acc[s][tt][0] = acc[s][tt][1] = acc[s][tt][2] = acc[s][tt][3] = part[s][tt][0] = part[s][tt][1] = part[s][tt][2] = part[s][tt][3] = 0.f;

  uint4 wl[NPP], pre[PRE];
  uint2 wh[NPP];
  uint32_t wsd[NPP];
  // global loads of pass p (weights p * 32 * SG .. + 32 * SG - 1): this thread's (row, group) records and activation segments. The lo plane streams
  // (ldcs: 16 * SG B per row and pass, whole sectors). hi (32 B) and sc (8 B) are slices of a sector that the next passes read again, so they
  // take the normal caching path: with the evict-first hint every pass fetched the whole sector from DRAM again, 1.3 to 1.5x the
  // matrix's bytes (ncu, q_b of 34.4 MB: 51.4 MB read at r32, 44.5 MB at r16, DRAM at 90% of peak on that waste); now 36.7 MB, and
  // the kernels are 5 to 35% faster (isolated test, 8 streams).
  auto load_pass = [&](int p) {
#pragma unroll
    for (int i = 0; i < NPP; i++) {
      const int pp = tid + i * NT, q = pp % SG, r = pp / SG;
      if ((NPAIR % NT == 0 || pp < NPAIR) && (!KT || p * SG + q < nch * 8)) {  // KT: the groups of a last pass past the row end hold zeros
        const bool upset = NSET == 2 && r >= BN;  // the rows BN .. 2 BN - 1 of a fused block are the up matrix's
        const uint8_t *plo = upset ? up.lo : lo, *phi = upset ? up.hi : hi;
        const int8_t *psc = upset ? up.sc : sc;
        const __half *pd = upset ? up.d : d;
        const size_t row = (size_t)min(n0 + (upset ? r - BN : r), rows - 1), gi = (size_t)p * SG + q;
        wl[i] = __ldcs((const uint4 *)(plo + row * (k >> 1) + gi * 16));
        wh[i] = __ldg((const uint2 *)(phi + row * (k >> 2) + gi * 8));
        // only the first record of a 256-weight chunk in a pass carries the d of the chunk (the fold reads it there): an SG = 8 pass does not fetch it eight times
        const bool need_d = SG == 4 || q == 0 || (SG == 16 && q == 8);
        wsd[i] = (uint32_t)__ldg((const unsigned short *)(psc + row * (k >> 4) + gi * 2)) | (need_d ? (uint32_t)__ldg((const unsigned short *)(pd + row * nch + (SG == 16 ? (p * SG + q) >> 3 : (p * SG) >> 3))) << 16 : 0u);
      } else {
        wl[i] = make_uint4(0, 0, 0, 0), wh[i] = make_uint2(0, 0), wsd[i] = 0u;
      }
    }
#pragma unroll
    for (int j = 0; j < PRE; j++) {
      const int s = tid + j * NT, t = s / (SG * 4), q = s % (SG * 4);
      pre[j] = t < T && (!KT || p * (SG * 32) + q * 8 < k) ? __ldg((const uint4 *)(x + (size_t)t * ldx + (size_t)p * (SG * 32)) + q) : make_uint4(0, 0, 0, 0);
    }
  };

  load_pass(0);
  for (int p = 0; p < npass; p++) {
    __syncthreads();  // every warp is done with the previous pass's staged data
#pragma unroll
    for (int i = 0; i < NPP; i++) {
      const int pp = tid + i * NT, q = pp % SG, r = pp / SG;
      if (NPAIR % NT == 0 || pp < NPAIR) {
        uint8_t *rec = Ws + r * WSA + q * 32;
        *(uint4 *)rec = wl[i];
        *(uint2 *)(rec + 16) = wh[i];
        *(uint32_t *)(rec + 24) = wsd[i];
      }
    }
#pragma unroll
    for (int j = 0; j < PRE; j++) {
      const int s = tid + j * NT;
      *(uint4 *)&Xs[(s / (SG * 4)) * RSA + (s % (SG * 4)) * 16] = pre[j];
    }
    if (p + 1 < npass) load_pass(p + 1);  // in flight during the HMMA phase
    __syncthreads();

    const int ra = wr * 16 + g;
    const bool tail = KT && (nch & 1) && p == npass - 1;  // the one chunk left over: the first chunk of the pass, folded at the middle
    // fold the f16 d (fp32) of the chunk whose first record in this pass is q0 into the row's accumulators
    auto fold = [&](int q0) {
#pragma unroll
      for (int s = 0; s < NSET; s++) {
        const float d0 = __half2float(__ushort_as_half(*(const unsigned short *)(Ws + (s * BN + ra) * WSA + q0 * 32 + 26)));
        const float d1 = __half2float(__ushort_as_half(*(const unsigned short *)(Ws + (s * BN + ra + 8) * WSA + q0 * 32 + 26)));
#pragma unroll
        for (int tt = 0; tt < TT; tt++) {
          acc[s][tt][0] += d0 * part[s][tt][0];
          acc[s][tt][1] += d0 * part[s][tt][1];
          acc[s][tt][2] += d1 * part[s][tt][2];
          acc[s][tt][3] += d1 * part[s][tt][3];
          part[s][tt][0] = part[s][tt][1] = part[s][tt][2] = part[s][tt][3] = 0.f;
        }
      }
    };
#pragma unroll
    for (int gj = 0; gj < SG / KSPLIT; gj++) {
      if (KT && tail && gj == SG / KSPLIT / 2) break;  // the second chunk of the pass is past the row end
      const int gi = gj * KSPLIT + ks;
      uint4 a0[NSET], a1[NSET];
#pragma unroll
      for (int s = 0; s < NSET; s++) {
        a0[s] = q6h_dec(Ws + (s * BN + ra) * WSA + gi * 32, c);
        a1[s] = q6h_dec(Ws + (s * BN + ra + 8) * WSA + gi * 32, c);
      }
#pragma unroll
      for (int tt = 0; tt < TT; tt++) {
        const uint4 b = *(const uint4 *)&Xs[(tt * 8 + g) * RSA + gi * 64 + c * 16];
#pragma unroll
        for (int s = 0; s < NSET; s++) {
          mma_f16_k8(part[s][tt], a0[s].x, a1[s].x, b.x);
          mma_f16_k8(part[s][tt], a0[s].y, a1[s].y, b.y);
          mma_f16_k8(part[s][tt], a0[s].z, a1[s].z, b.z);
          mma_f16_k8(part[s][tt], a0[s].w, a1[s].w, b.w);
        }
      }
      if (SG == 16 && gj == SG / KSPLIT / 2 - 1) fold(0);  // the first chunk of the pass is done
    }
    if (!tail && (SG != 4 || (p & 1))) fold(SG == 16 ? 8 : 0);  // the chunk's last pass (the pass's last chunk)
  }
  if (KSPLIT > 1) {  // add the K-split partial sums in a fixed order: warp ks = 0 takes partials 1 .. KSPLIT - 1
    __syncthreads();
    float *red = (float *)Xs;
    if (ks > 0) {
#pragma unroll
      for (int s = 0; s < NSET; s++)
#pragma unroll
        for (int tt = 0; tt < TT; tt++)
#pragma unroll
          for (int e = 0; e < 4; e++) red[(((((ks - 1) * WR + wr) * TT + tt) * NSET + s) * 4 + e) * 32 + lane] = acc[s][tt][e];
    }
    __syncthreads();
    if (ks == 0) {
#pragma unroll
      for (int pk = 0; pk < KSPLIT - 1; pk++)
#pragma unroll
        for (int s = 0; s < NSET; s++)
#pragma unroll
          for (int tt = 0; tt < TT; tt++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[s][tt][e] += red[(((((pk * WR) + wr) * TT + tt) * NSET + s) * 4 + e) * 32 + lane];
    }
  }
  if (ks == 0) {
    const int row = n0 + wr * 16 + g;
#pragma unroll
    for (int tt = 0; tt < TT; tt++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int tok = tt * 8 + 2 * c + e;
        if (tok < T) {
          const float si = xs[tok];  // the exact inverse of the token's activation scale
          if constexpr (EPI == 1) {
            // Wave 19B `obhc`: hc_post_elem for the row's two output elements, with xv the value y would have stored
            const float *m = hc_mix + (size_t)tok * 24;
            if (row < rows) {
              const float xv = acc[0][tt][e] * si;
              float *hp = hc_h + (size_t)tok * 4 * hcd + row;
              const float r0 = hp[0], r1 = hp[hcd], r2 = hp[2 * hcd], r3 = hp[3 * hcd];
#pragma unroll
              for (int kk = 0; kk < 4; kk++)
                hp[kk * hcd] = bf16r(m[4 + kk] * xv + m[8 + kk] * r0 + m[12 + kk] * r1 + m[16 + kk] * r2 + m[20 + kk] * r3);
            }
            if (row + 8 < rows) {
              const float xv = acc[0][tt][2 + e] * si;
              float *hp = hc_h + (size_t)tok * 4 * hcd + row + 8;
              const float r0 = hp[0], r1 = hp[hcd], r2 = hp[2 * hcd], r3 = hp[3 * hcd];
#pragma unroll
              for (int kk = 0; kk < 4; kk++)
                hp[kk * hcd] = bf16r(m[4 + kk] * xv + m[8 + kk] * r0 + m[12 + kk] * r1 + m[16 + kk] * r2 + m[20 + kk] * r3);
            }
          } else if (NSET == 1) {
            if (row < rows) y[(size_t)tok * ldy + row] = acc[0][tt][e] * si;
            if (row + 8 < rows) y[(size_t)tok * ldy + row + 8] = acc[0][tt][2 + e] * si;
          } else {  // the gate and up values the two separate GEMMs would have stored (fp32 * si), then swiglu
            if (row < rows) y[(size_t)tok * ldy + row] = q6h_swiglu(acc[0][tt][e] * si, acc[NSET - 1][tt][e] * si, up.lim);
            if (row + 8 < rows) y[(size_t)tok * ldy + row + 8] = q6h_swiglu(acc[0][tt][2 + e] * si, acc[NSET - 1][tt][2 + e] * si, up.lim);
          }
        }
      }
  }
}
#endif

#define Q6H_ARGS                                                                                                                               \
  const uint8_t *__restrict__ lo, const __half *__restrict__ x, const float *__restrict__ xs, float *__restrict__ y, int rows, int k, int T, \
      int ldx, int ldy, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc, const __half *__restrict__ d, int rpg, int xgs
// one body for every arch: sm_75 runs q6h_gemm, the rest trap (the module always exports the kernels, the host picks them on arch 75)
template <int WR, int KSPLIT, int TT, int SG = Q6H_SG, bool KT = false>
__device__ __forceinline__ void q6h_run(Q6H_ARGS) {
#ifdef DSX_TURING
  q6h_gemm<WR, KSPLIT, TT, SG, 1, KT>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs, (int)blockIdx.x);
#else
  (void)lo; (void)x; (void)xs; (void)y; (void)rows; (void)k; (void)T; (void)ldx; (void)ldy; (void)hi; (void)sc; (void)d; (void)rpg; (void)xgs;
  __trap();
#endif
}

// Two plain GEMVs over one x in ONE launch (q_a + kv, sh_gate + sh_up): grid ceil(rows0 / BN) + ceil(rows1 / BN), the first blocks run matrix 0 and the rest matrix 1 as the
// single-matrix kernel would (same groups, same order: every row has the bits of q6k_gemm_hmma75_m8_r16, ldy = rows). The small matrix of a pair no longer leaves SMs idle
// (kv: 32 blocks on 68 SMs) and one launch, one x conversion and one tail replace two.
#define Q6P_ARGS                                                                                                                                       \
  const uint8_t *__restrict__ lo0, const uint8_t *__restrict__ hi0, const int8_t *__restrict__ sc0, const __half *__restrict__ d0, float *__restrict__ y0, int rows0, \
      const uint8_t *__restrict__ lo1, const uint8_t *__restrict__ hi1, const int8_t *__restrict__ sc1, const __half *__restrict__ d1, float *__restrict__ y1, int rows1, \
      const __half *__restrict__ x, const float *__restrict__ xs, int k, int T, int ldx
template <int WR, int KSPLIT, int TT, int SG = Q6H_SG>
__device__ __forceinline__ void q6h_run_pair(Q6P_ARGS) {
#ifdef DSX_TURING
  const int nb0 = (rows0 + WR * 16 - 1) / (WR * 16), bx = blockIdx.x;
  const bool s1 = bx >= nb0;  // rpg = 2^30 (one x slice), xgs = 0
  q6h_gemm<WR, KSPLIT, TT, SG>(s1 ? lo1 : lo0, x, xs, s1 ? y1 : y0, s1 ? rows1 : rows0, k, T, ldx, s1 ? rows1 : rows0, s1 ? hi1 : hi0, s1 ? sc1 : sc0, s1 ? d1 : d0, 1 << 30, 0,
                               s1 ? bx - nb0 : bx);
#else
  (void)lo0; (void)hi0; (void)sc0; (void)d0; (void)y0; (void)rows0; (void)lo1; (void)hi1; (void)sc1; (void)d1; (void)y1; (void)rows1; (void)x; (void)xs; (void)k; (void)T; (void)ldx;
  __trap();
#endif
}

// gate + up + SwiGLU in ONE launch: grid ceil(rows / BN), a block's warps read BN rows of the gate AND of the up matrix against one x tile, and the epilogue stores
// h[t][rows] = swiglu(gate, up) (what `swiglu` makes of the two GEMMs' f32 outputs, with its weight 1): no gate / up rows in memory, no x conversion twice, no swiglu launch
#define Q6S_ARGS                                                                                                                                          \
  const uint8_t *__restrict__ lo, const uint8_t *__restrict__ hi, const int8_t *__restrict__ sc, const __half *__restrict__ d, const uint8_t *__restrict__ lo1, \
      const uint8_t *__restrict__ hi1, const int8_t *__restrict__ sc1, const __half *__restrict__ d1, const __half *__restrict__ x, const float *__restrict__ xs,  \
      float *__restrict__ h, int rows, int k, int T, int ldx, float lim
template <int WR, int KSPLIT, int TT, int SG = Q6H_SG>
__device__ __forceinline__ void q6h_run_swiglu(Q6S_ARGS) {
#ifdef DSX_TURING
  Q6Up up;
  up.lo = lo1, up.hi = hi1, up.sc = sc1, up.d = d1, up.lim = lim;
  q6h_gemm<WR, KSPLIT, TT, SG, 2>(lo, x, xs, h, rows, k, T, ldx, rows, hi, sc, d, 1 << 30, 0, (int)blockIdx.x, up);
#else
  (void)lo; (void)hi; (void)sc; (void)d; (void)lo1; (void)hi1; (void)sc1; (void)d1; (void)x; (void)xs; (void)h; (void)rows; (void)k; (void)T; (void)ldx; (void)lim;
  __trap();
#endif
}
// grid ceil(rows / BN), block 128. T <= 16 (m16) / T <= 32 (m32); BN = 64 (WR 4, KSPLIT 1), 32 (2, 2), 16 (1, 4)
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m16_r64(Q6H_ARGS) { q6h_run<4, 1, 2>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m16_r32(Q6H_ARGS) { q6h_run<2, 2, 2>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m16_r16(Q6H_ARGS) { q6h_run<1, 4, 2>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m32_r64(Q6H_ARGS) { q6h_run<4, 1, 4>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m32_r32(Q6H_ARGS) { q6h_run<2, 2, 4>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m32_r16(Q6H_ARGS) { q6h_run<1, 4, 4>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
// grid ceil(rows / BN), block 128, T <= 8, one 256-weight chunk per pass: BN = 32 (WR 2, KSPLIT 2), 16 (1, 4)
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m8_r32(Q6H_ARGS) { q6h_run<2, 2, 1, 8>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m8_r16(Q6H_ARGS) { q6h_run<1, 4, 1, 8>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
// Wave 19B `obhc`: q6k_gemm_hmma75_m8_r16 with the closing attention hc_post in its epilogue (h [T][4][hcd] and mixes [T][24]
// updated in place from the accumulators; y is left unwritten). Every bit of h is hc_post_grid's on the same GEMM output.
#define Q6H_HC_ARGS Q6H_ARGS, float *__restrict__ h, const float *__restrict__ mixes, int hcd
template <int WR, int KSPLIT, int TT, int SG = Q6H_SG, bool KT = false>
__device__ __forceinline__ void q6h_run_obhc(Q6H_HC_ARGS) {
#ifdef DSX_TURING
  q6h_gemm<WR, KSPLIT, TT, SG, 1, KT, 1>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs, (int)blockIdx.x, Q6Up(), h, mixes, hcd);
#else
  (void)lo; (void)x; (void)xs; (void)y; (void)rows; (void)k; (void)T; (void)ldx; (void)ldy; (void)hi; (void)sc; (void)d; (void)rpg; (void)xgs;
  (void)h; (void)mixes; (void)hcd;
  __trap();
#endif
}
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m8_r16_obhc(Q6H_HC_ARGS) {
  q6h_run_obhc<1, 4, 1, 8, false>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs, h, mixes, hcd);
}
// Wave 11B. grid ceil(rows0 / 16) + ceil(rows1 / 16), block 128, T <= 8: two plain GEMVs over one x, each row the bits of q6k_gemm_hmma75_m8_r16
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m8_r16_pair(Q6P_ARGS) { q6h_run_pair<1, 4, 1, 8>(lo0, hi0, sc0, d0, y0, rows0, lo1, hi1, sc1, d1, y1, rows1, x, xs, k, T, ldx); }
// grid ceil(rows / 16), block 128, T <= 8: gate + up + swiglu, the gate / up rows the bits of q6k_gemm_hmma75_m8_r16, h = what `swiglu` makes of them (weight 1)
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m8_r16_swiglu(Q6S_ARGS) { q6h_run_swiglu<1, 4, 1, 8>(lo, hi, sc, d, lo1, hi1, sc1, d1, x, xs, h, rows, k, T, ldx, lim); }
// grid ceil(rows / BN), block 128, T <= 8, k % 512 == 0: two 256-weight chunks per pass (twice the contiguous bytes per row and pass, half the barriers; 25.6 / 17.2 kB of
// smem: 2 / 3 blocks per SM), the head's candidates; each row has the bits of q6k_gemm_hmma75_m8_r32 / r16
extern "C" __global__ void __launch_bounds__(128, 2) q6k_gemm_hmma75_m8_r32_k512(Q6H_ARGS) { q6h_run<2, 2, 1, 16>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m8_r16_k512(Q6H_ARGS) { q6h_run<1, 4, 1, 16>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
// Wave 12B. grid ceil(rows0 / 16) + ceil(rows1 / 16), block 128, T <= 8, k % 512 == 0: the pair with two 256-weight chunks per pass (q_a + kv, sh_gate + sh_up), each row the bits of q6k_gemm_hmma75_m8_r16
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m8_r16_pair_k512(Q6P_ARGS) { q6h_run_pair<1, 4, 1, 16>(lo0, hi0, sc0, d0, y0, rows0, lo1, hi1, sc1, d1, y1, rows1, x, xs, k, T, ldx); }
// grid ceil(rows / BN), block 128, T <= 8, k % 256 == 0: the k512 kernels that also take an odd chunk count (k % 512 == 256: q_b, idx_q_b k 1280, sh_down k 2304) with a half pass at the end,
// each row the bits of q6k_gemm_hmma75_m8_r32 / r16
extern "C" __global__ void __launch_bounds__(128, 2) q6k_gemm_hmma75_m8_r32_k512t(Q6H_ARGS) { q6h_run<2, 2, 1, 16, true>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
extern "C" __global__ void __launch_bounds__(128, 3) q6k_gemm_hmma75_m8_r16_k512t(Q6H_ARGS) { q6h_run<1, 4, 1, 16, true>(lo, x, xs, y, rows, k, T, ldx, ldy, hi, sc, d, rpg, xgs); }
// q6h:end
