// Wave 18B: GPU0 small-grid and unbatched launches of the batched decode step, bit-identical to the kernels they replace
// (gpumodel/batch.rs, gpumodel.rs, gpumodel/batch.rs::indexer_topk_slot; DSX_WAVE18B words `grid`, `compb`, `topkb`).
// Included at the very end of dsx.cu after wave10a_kernels.cuh, so hc_post_elem, act_f16_row, bf16r, pack_f16, warp_sum,
// warp_max, block_sum and topk.cuh's topk_body are defined. Every kernel here writes the bytes the original kernel writes:
//
//   hc_post_grid            hc_post with grid (ceil(d / 256), B) in place of (B): one element a thread, same hc_post_elem
//   round_act_f16_b512/1024 round_act_f16 with float4 rounding and block 512 / 1024 (the row max is a max: order-free)
//   swiglu_act_f16_b512/1024 swiglu_act_f16 with float4 and block 512 / 1024 (elementwise, the same row max)
//   q6k_act_f16_75_b512/1024 q6k_act_f16_75 with block 512 / 1024 (the same loads, row max and f16 conversion)
//   rope_pos_grid           rope_pos with grid (rows, split) in place of (rows) (every (head, pair) independent)
//   gemv_q8r_sk1_batch      gemv_q8r_sk1 for up to COMP_BATCH_PACK streams sharing the weight matrix in one launch (per
//                           stream the same segment order, __fmul_rn / fmaf sequence, warp_sum and 4-warp sum)
//   topk_level_batch        topk_level for up to TK_BATCH_PACK single-level rows in one launch (topk_body per block, same
//                           thread mapping and shared-memory algorithm, per-row descriptors by value)

#pragma once

// ---------------------------------------------------------------- hc_post across SMs (`grid`)

// hc_post of every element of every row: grid (ceil(d / 256), B), block 256. The per-element body is hc_post_elem, the one
// expression hc_post_mb and the Wave 10A fused kernels share; an element's four residual streams and its x do not depend on
// any other element or row, so the grid split is bit-identical to hc_post's per-row loop.
extern "C" __global__ void __launch_bounds__(256) hc_post_grid(float *h, const float *x, const float *mixes, int d) {
  const int t = blockIdx.y;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= d) return;
  hc_post_elem(h + (size_t)t * 4 * d, i, d, mixes + (size_t)t * 24, x[(size_t)t * d + i]);
}

// ---------------------------------------------------------------- activation conversions with a bigger block (`grid`)

// round_bf16 in place and q6k_act_f16_75's f16 rows over one row of x, with float4 rounding in place (ldx % 8 == 0 and 16-byte
// aligned rows, which act_f16_row already requires) and `blockDim.x` = 512 or 1024. bf16r and the |v| max are elementwise; the
// row max is a max (fmaxf over the row, order-free, NaN ignored as before), so the scale 2^e and every converted f16 word are
// those of round_act_f16 (block 256).
__device__ __forceinline__ void round_act_f16_vec_body(float *x, __half *y, int ldx) {
  __shared__ float sh[32];
  const int t = blockIdx.x;
  float *xr = x + (size_t)t * ldx;
  float m = 0.f;
  float4 *x4 = (float4 *)xr;
  const int n4 = ldx >> 2;
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    float4 v = x4[i];
    v.x = bf16r(v.x);
    v.y = bf16r(v.y);
    v.z = bf16r(v.z);
    v.w = bf16r(v.w);
    x4[i] = v;
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  act_f16_row(xr, y + (size_t)t * ldx, (float *)(y + (size_t)gridDim.x * ldx) + t, m, sh, ldx);
}
extern "C" __global__ void __launch_bounds__(512) round_act_f16_b512(float *x, __half *y, int ldx) { round_act_f16_vec_body(x, y, ldx); }
extern "C" __global__ void __launch_bounds__(1024) round_act_f16_b1024(float *x, __half *y, int ldx) { round_act_f16_vec_body(x, y, ldx); }

// swiglu of one row (no per-token weight) into h, then q6k_act_f16_75's f16 row and scale, with float4 loads/stores and
// `blockDim.x` = 512 or 1024. inter % 8 == 0 and 16-byte aligned rows (g / u float4, h float4, y uint4). Per element the
// expression is swiglu_act_f16's; the row max is a max.
__device__ __forceinline__ void swiglu_act_f16_vec_body(const float *g, const float *u, int ldgu, float *h, __half *y, int inter, float lim) {
  __shared__ float sh[32];
  const int t = blockIdx.x;
  const float4 *g4 = (const float4 *)(g + (size_t)t * ldgu);
  const float4 *u4 = (const float4 *)(u + (size_t)t * ldgu);
  float4 *h4 = (float4 *)(h + (size_t)t * inter);
  const int n4 = inter >> 2;
  float m = 0.f;
#define W18B_SWIGLU(dst, gv, uv)                                                   \
  {                                                                                \
    const float _gv = fminf(gv, lim);                                              \
    const float _uv = fminf(fmaxf(uv, -lim), lim);                                 \
    dst = bf16r(_gv / (1.f + expf(-_gv)) * _uv * 1.f);                             \
    m = fmaxf(m, fabsf(dst));                                                      \
  }
  for (int i = threadIdx.x; i < n4; i += blockDim.x) {
    const float4 gv = g4[i], uv = u4[i];
    float4 v;
    W18B_SWIGLU(v.x, gv.x, uv.x)
    W18B_SWIGLU(v.y, gv.y, uv.y)
    W18B_SWIGLU(v.z, gv.z, uv.z)
    W18B_SWIGLU(v.w, gv.w, uv.w)
    h4[i] = v;
  }
#undef W18B_SWIGLU
  act_f16_row(h + (size_t)t * inter, y + (size_t)t * inter, (float *)(y + (size_t)gridDim.x * inter) + t, m, sh, inter);
}
extern "C" __global__ void __launch_bounds__(512) swiglu_act_f16_b512(const float *g, const float *u, int ldgu, float *h, __half *y, int inter, float lim) {
  swiglu_act_f16_vec_body(g, u, ldgu, h, y, inter, lim);
}
extern "C" __global__ void __launch_bounds__(1024) swiglu_act_f16_b1024(const float *g, const float *u, int ldgu, float *h, __half *y, int inter, float lim) {
  swiglu_act_f16_vec_body(g, u, ldgu, h, y, inter, lim);
}

// q6k_act_f16_75 (turing_custom.cuh) with blockDim.x = 512 or 1024 in place of its 256: the same float4 __ldg max pass, row
// max (warp_max, one shared slot a warp, up to 32 warps), power-of-two scale, f16 pack and inverse scale; only the thread
// stride and the shared reduction width change. grid T, block 512 / 1024, ldx % 8 == 0, 16-byte aligned rows.
__device__ __forceinline__ void q6k_act_f16_75_wide_body(const float *__restrict__ x, __half *__restrict__ y, int ldx) {
  __shared__ float sh[32];
  const int t = blockIdx.x, tid = threadIdx.x, n4 = ldx >> 2, nw = (int)blockDim.x >> 5;
  const float4 *xp = (const float4 *)(x + (size_t)t * ldx);
  float m = 0.f;
  for (int i = tid; i < n4; i += blockDim.x) {
    const float4 v = __ldg(xp + i);
    m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
  }
  m = warp_max(m);
  if ((tid & 31) == 0) sh[tid >> 5] = m;
  __syncthreads();
  m = sh[0];
  for (int j = 1; j < nw; j++) m = fmaxf(m, sh[j]);
  const int e = (m > 0.f && m < INFINITY) ? max(-126, min(126, 14 - ilogbf(m))) : 0;
  const float s = ldexpf(1.f, e);
  const float4 *x4 = (const float4 *)(x + (size_t)t * ldx);
  uint4 *y4 = (uint4 *)(y + (size_t)t * ldx);
  for (int i = tid; i < (ldx >> 3); i += blockDim.x) {
    const float4 a = __ldg(x4 + 2 * i), b = __ldg(x4 + 2 * i + 1);
    y4[i] = make_uint4(pack_f16(a.x * s, a.y * s), pack_f16(a.z * s, a.w * s), pack_f16(b.x * s, b.y * s), pack_f16(b.z * s, b.w * s));
  }
  if (tid == 0) ((float *)(y + (size_t)gridDim.x * ldx))[t] = ldexpf(1.f, -e);
}
extern "C" __global__ void __launch_bounds__(512) q6k_act_f16_75_b512(const float *__restrict__ x, __half *__restrict__ y, int ldx) {
  q6k_act_f16_75_wide_body(x, y, ldx);
}
extern "C" __global__ void __launch_bounds__(1024) q6k_act_f16_75_b1024(const float *__restrict__ x, __half *__restrict__ y, int ldx) {
  q6k_act_f16_75_wide_body(x, y, ldx);
}

// ---------------------------------------------------------------- rope_pos across SMs (`grid`)

// rope_pos (dsx.cu) with the head pairs split over gridDim.y: grid (rows, ceil(heads * rd / 2 / blockDim.x)), block 256.
// Each (h, pair) writes its own two elements; with gridDim.y == 1 the loop is rope_pos's. The same sincosf and multiply-add.
extern "C" __global__ void rope_pos_grid(float *x, const float *freqs, int heads, int hd, int rd, int ld, const int *pos, int inverse) {
  int t = blockIdx.x;
  float p = (float)pos[t];
  int half = rd / 2;
  for (int i = blockIdx.y * blockDim.x + threadIdx.x; i < heads * half; i += gridDim.y * blockDim.x) {
    int h = i / half, q = i % half;
    float s, c;
    sincosf(p * freqs[q], &s, &c);
    if (inverse) s = -s;
    float *v = x + (size_t)t * ld + h * hd + hd - rd + 2 * q;
    float a = v[0], b = v[1];
    v[0] = a * c - b * s;
    v[1] = a * s + b * c;
  }
}

// ---------------------------------------------------------------- comp_kv / comp_gate of every stream in one launch (`compb`)

#define COMP_BATCH_PACK 8  // streams one gemv_q8r_sk1_batch launch holds (COMP_BATCH in gpumodel/batch.rs)

// gemv_q8r_sk1 (dsx.cu, gemv_q8r_sk_body<1>) for ns <= COMP_BATCH_PACK streams sharing one Q8R weight matrix (`qs` [rows][k]
// int8, `d` [rows][k/32] f16), grid (rows, ns), block 128: block (r, s) is gemv_q8r_sk1's block r for stream s. The body
// is gemv_q8r_sk1's (TT = 1: segment order, __fmul_rn / fmaf chain, warp_sum + 4-warp sum), so stream s's output words are
// exactly those of a gemv_q8r_sk1 launch on its own; one launch holds every stream of the role (8 launches a layer become
// 1). The same grid.y also gives the scheduler the same block count as the per-stream launches (rows * ns blocks).
// The per-stream (x, y) pairs travel as eight scalar pointer arguments selected by nested ternaries on blockIdx.y (not a
// struct indexed by blockIdx.y, which ptxas put in a 128-byte local-memory frame and cost 4x the per-call time), so the
// kernel has gemv_q8r_sk1's register use and no local memory.
extern "C" __global__ void gemv_q8r_sk1_batch(int ns, const int8_t *__restrict__ qs, int rows, int k, const __half *__restrict__ d,
                                              const float *x0, float *y0, const float *x1, float *y1, const float *x2, float *y2,
                                              const float *x3, float *y3, const float *x4, float *y4, const float *x5, float *y5,
                                              const float *x6, float *y6, const float *x7, float *y7) {
  __shared__ float red[4];
  const int r = blockIdx.x, s = blockIdx.y, wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
  (void)rows; (void)ns;
  const int8_t *qr = qs + (size_t)r * k;
  const __half *dr = d + (size_t)r * (k / 32);
  const float *x = s == 0 ? x0 : s == 1 ? x1 : s == 2 ? x2 : s == 3 ? x3 : s == 4 ? x4 : s == 5 ? x5 : s == 6 ? x6 : x7;
  float *y = s == 0 ? y0 : s == 1 ? y1 : s == 2 ? y2 : s == 3 ? y3 : s == 4 ? y4 : s == 5 ? y5 : s == 6 ? y6 : y7;
  float acc = 0.f;
#ifdef DSX_TURING
  constexpr int U = 4;
  const int seg = blockDim.x * 4;
  for (int e0 = 0; e0 < k; e0 += U * seg) {
    uint32_t wv[U];
    float sc[U];
    float4 xv[U];
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int e = e0 + u * seg + threadIdx.x * 4;
      wv[u] = 0u;
      sc[u] = 0.f;
      xv[u] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (e < k) {
        wv[u] = __ldg((const unsigned int *)(qr + e));
        sc[u] = __half2float(dr[e >> 5]);
        xv[u] = __ldg((const float4 *)(x + e));
      }
    }
#pragma unroll
    for (int u = 0; u < U; u++) {
      const int w = (int)wv[u];
      const float q0 = (float)(int8_t)w, q1 = (float)(int8_t)(w >> 8), q2 = (float)(int8_t)(w >> 16), q3 = (float)(w >> 24);
      float p = __fmul_rn(q0, xv[u].x);
      p = fmaf(q1, xv[u].y, p);
      p = fmaf(q2, xv[u].z, p);
      p = fmaf(q3, xv[u].w, p);
      acc = fmaf(sc[u], p, acc);
    }
  }
#else
  for (int i = threadIdx.x * 16; i < k; i += blockDim.x * 16) {
    int4 raw = __ldg((const int4 *)(qr + i));
    const int8_t *q = (const int8_t *)&raw;
    float sc = __half2float(dr[i / 32]);
    const float4 *xp = (const float4 *)(x + i);
    float4 a = xp[0], b = xp[1], c = xp[2], f = xp[3];
    acc += sc * (q[0] * a.x + q[1] * a.y + q[2] * a.z + q[3] * a.w + q[4] * b.x + q[5] * b.y + q[6] * b.z + q[7] * b.w +
                 q[8] * c.x + q[9] * c.y + q[10] * c.z + q[11] * c.w + q[12] * f.x + q[13] * f.y + q[14] * f.z + q[15] * f.w);
  }
#endif
  float sum = warp_sum(acc);
  if (lane == 0) red[wid] = sum;
  __syncthreads();
  if (threadIdx.x == 0) y[r] = red[0] + red[1] + red[2] + red[3];
}

// ---------------------------------------------------------------- topk_level of every stream of a layer in one launch (`topkb`)

#define TK_BATCH_PACK 32  // streams one launch holds (MAX_BATCH)
// One row's topk_level arguments that vary across streams of a layer (mirrors `BatchRow` in topk.rs, 64 bytes). s / mask /
// pos / keep are this stream's own pointers (row 0 of the single-row launch); lds, ldm, ldin, n and ldk are its scalars.
struct TkDesc {
  const float *s;
  const uint8_t *mask;
  int *pos;
  uint8_t *keep;
  int lds, ldm, ldin, n, ldk, pad0, pad1, pad2;
};
struct TkPack {
  TkDesc d[TK_BATCH_PACK];
};
static_assert(sizeof(TkDesc) == 64 && sizeof(TkPack) == 2048, "TkPack is mirrored by BatchRow in topk.rs");

// topk_level for ns <= TK_BATCH_PACK single-level rows, one block a row (grid (1, ns), block TK_THREADS): block y runs
// topk_body on row y's descriptor with the same E selection, thread mapping and shared-memory radix select as topk_level
// (block 0 of a single-row launch), so every output word of every stream matches. in_mode 0 (scores) and 1 (candidate
// blocks) only; out_mode 1 (positions in pos, padded with -1 to kcap) and 2 (keep mask, zeroed first).
extern "C" __global__ void __launch_bounds__(TK_THREADS, 1)
    topk_level_batch(TkPack pk, int ns, int bs, int kcap, int in_mode, int out_mode) {
  __shared__ __align__(16) int hist[2048];
  __shared__ int sh[37];
  __shared__ uint32_t list[TK_LIST];
  const int row = blockIdx.y;
  if (row >= ns) return;
  const TkDesc d = pk.d[row];
  const int n = d.n;
  const int nb = (n + bs - 1) / bs;
  const int m = in_mode == 0 ? n : in_mode == 1 ? nb : d.ldin;
  const int k = min(kcap, in_mode == 0 ? n : nb);
  if (out_mode == 2)
    for (int b = threadIdx.x; b < nb; b += TK_THREADS) d.keep[b] = 0;
  const int mc = min(TK_CHUNK, m);
#define TK_BATCH_BODY(E) topk_body<E>(d.s, d.mask, (const uint2 *)nullptr, n, nb, m, k, bs, kcap, in_mode, out_mode, (uint2 *)nullptr, d.pos, d.keep, hist, list, sh)
  if (mc <= TK_THREADS) TK_BATCH_BODY(1);
  else if (mc <= 2 * TK_THREADS) TK_BATCH_BODY(2);
  else if (mc <= 4 * TK_THREADS) TK_BATCH_BODY(4);
  else if (mc <= 8 * TK_THREADS) TK_BATCH_BODY(8);
  else TK_BATCH_BODY(TK_PER);
#undef TK_BATCH_BODY
}
