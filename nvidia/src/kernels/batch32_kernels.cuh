// Batched decode kernels for up to 32 concurrent streams (gpumodel/batch.rs, GpuExperts::run_device_fast). Included by
// dsx.cu after expert_fast.cuh and turing_custom.cuh, whose tiles, helpers and AP75_* constants they reuse unchanged.
//
// 1. Attention: one launch per layer and chunk of streams in place of three launches per stream. Every stream of a batched
//    step owns its KV window ring, compressed cache and top-k indices, so the per-stream pointers come from a descriptor
//    array (BatchAttn) staged by the host. The kernels run the arithmetic of the single-stream kernels, stream for stream:
//    kv_norm_rope_store_body / sparse_attn_merge_rf_body (dsx.cu) are shared, sparse_attn_tile75_batch is a copy of
//    sparse_attn_tile75 (turing_custom.cuh) with the per-stream reads below. Keep the two in lockstep: the GPU test
//    batch_attention_matches_single_stream_launches compares them bit for bit.
// 2. Routed experts, T <= 32 tokens in one pass: moe_plan32 + moe_gu_fast32 + moe_down_fast32 are the plan builder of
//    quant_act and the moe_gu_fast / moe_down_fast of expert_fast.cuh widened from 8 token columns to 32 (4 groups of 8
//    columns). One block per (expert, 16-row tile) runs the groups of 8 tokens that picked the expert back to back, in
//    5 launches a layer instead of 4 per tile of 8 tokens. Its tile functions (tile_dot) and each token's accumulation
//    order are the ones of the 8-token kernels, so every token's row is bit-identical to the 8-token tiling. What it does
//    NOT promise: a single DRAM read of an expert picked by several groups. Each group streams the block's weight slab
//    again, from L2 only while it stays resident among the other resident blocks (a slab is 40-55 KB of gate/up weights,
//    the L2 of a 2080 Ti 5.5 MB), so measure dram__bytes_read against the tiles before crediting a bandwidth win. A real
//    single read applies each weight fragment to all groups inside the tile functions (one accumulator set per group).

#pragma once

// ---------------------------------------------------------------- attention, one launch for a chunk of streams

// What one stream of a batched decode step needs of its KV slot for one layer. Mirrors `AttnDesc` in gpumodel/batch.rs
// (40 bytes: three pointers, four ints).
struct BatchAttn {
  const __nv_bfloat16 *win;   // window ring [W][hd] bf16 of this layer
  const __nv_bfloat16 *comp;  // compressed cache of the layer that holds it (0 when K == 0)
  const int *comp_idx;        // the stream's top-k compressed row indices
  int K;                      // compressed rows attended (the stream's topk_k, 0 for an uncompressed layer)
  int S;                      // attention splits of this stream (GpuModel::attn_splits(W + K))
  int pos;                    // the stream's position of this token
  int pad;
};
static_assert(sizeof(BatchAttn) == 40, "BatchAttn is mirrored by AttnDesc in batch.rs");

// kv_norm_rope_store of every stream of a chunk: x = kv rows [nb][n], the window slot of stream s is d[s].win[pos % W].
// Grid (nb), block 1024 (n <= 1024).
extern "C" __global__ void kv_norm_rope_store_batch(float *x, const float *w, int n, float eps, const float *freqs, int rd,
                                                    const BatchAttn *d, int W) {
  const BatchAttn a = d[blockIdx.x];
  kv_norm_rope_store_body(x + (size_t)blockIdx.x * n, w, n, eps, freqs, rd, a.pos, (__nv_bfloat16 *)a.win + (size_t)(a.pos % W) * n);
}

// hc_pre (moff 0) + rmsnorm(y, w) of every row of a batched step in one launch: hc_pre_norm (dsx.cu) per row. Row t = blockIdx.y reads
// h [t][4][d] and its 4 pre weights at mixes + t * 24, writes y [t][d]; bit-identical to `hc_pre` then `rmsnorm` with 1024 threads
// (the same per-element expressions, the sum of squares in rmsnorm's thread order). Grid (ceil(d / 1024), rows), block 1024, d <= 8192:
// every block of a row computes the whole row and writes its own 1024 elements.
extern "C" __global__ void __launch_bounds__(1024) hc_pre_norm_rows(const float *h, const float *mixes, float *y, const float *w, int d,
                                                                   float eps, int round) {
  __shared__ float sh[32];
  const float *m = mixes + (size_t)blockIdx.y * 24, *ht = h + (size_t)blockIdx.y * 4 * d;
  y += (size_t)blockIdx.y * d;
  float yv[8];
  float s = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int i = threadIdx.x + j * 1024;
    if (i < d) {
      const float v = bf16r(m[0] * ht[i] + m[1] * ht[d + i] + m[2] * ht[2 * d + i] + m[3] * ht[3 * d + i]);
      yv[j] = v;
      s += v * v;
    }
  }
  s = block_sum(s, sh);
  const float r = rsqrtf(s / d + eps);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int i = threadIdx.x + j * 1024;
    if (i < d && j == (int)blockIdx.x) {
      const float v = w[i] * (yv[j] * r);
      y[i] = round ? bf16r(v) : v;
    }
  }
}

// sparse_attn_tile75 for every stream of a chunk: one query row per stream (T = 1 each), q [nb][H][hd], the window's
// valid-row table win_idx [nb][win_idx_ld] of stream s at win_idx + s * win_idx_ld (the staging's 256-int rows), the
// compressed rows and indices from d[s]. Stream s writes its split partials to part + s * part_ld, laid out as the
// single-stream kernel's T = 1 part [z][h][hd + 2] with S = d[s].S splits, which sparse_attn_merge_rf_batch reads.
// Grid (nb, H / 16, max S of the chunk), block 256: a stream with fewer splits than the grid's z extent returns at once.
//
// Wave 16B: the body is a template over the split-partial format PART and the pass-loop shape SPILLFREE:
// * PART 0: f32 partials, a row [z][h] of hd floats of acc then m, l (hd + 2 floats, part_ld in floats): the d8e921f kernel.
// * PART 1 / 2: the numerator normalized by the split's l (acc / l) as hd half / bfloat16 values, m and l still floats
//   (hd * 2 + 8 bytes a row, part_ld in bytes): the partial round trip through DRAM is halved. The merge multiplies the
//   normalized numerator by l_z * f_z, the same sum before the 16-bit rounding of acc / l.
// * SPILLFREE: the pass loop recomputes its bound from the row base instead of keeping the pass count live (ptxas spilled
//   two loop invariants, 8 B, at the 80 registers of 3 blocks / SM). Same arithmetic, same partials.
template <int PART, bool SPILLFREE>
__device__ __forceinline__ void sparse_attn_tile75_batch_body(const float *q, const int *win_idx, int win_idx_ld, int W, void *part_v, int part_ld,
                                                              const BatchAttn *dsc, int H, int hd, float scale) {
  __shared__ __align__(16) __nv_bfloat16 R[AP75_R][AP75_LD];
  __shared__ __align__(16) float P[AP75_H][AP75_R];
  __shared__ float Sc[AP75_H];  // factor the accumulators take when a pass raises a head's running max
  __shared__ int ok[AP75_R];
  const int t = blockIdx.x, h0 = blockIdx.y * AP75_H, z = blockIdx.z, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const BatchAttn a = dsc[t];
  const int S = a.S, K = a.K;
  if (z >= S) return;  // uniform over the block, before any barrier
  const __nv_bfloat16 *win = a.win, *comp = a.comp;
  const int *comp_idx = a.comp_idx, *wi = win_idx + (size_t)t * win_idx_ld;
  const int nrows = W + K;
  int per = (nrows + S - 1) / S;
  per = max((per + AP75_R - 1) / AP75_R, 1) * AP75_R;
  const int rr = lane & 15, hf = lane >> 4;
  const int npass = SPILLFREE ? 0 : per / AP75_R;
  const int s_end = SPILLFREE ? min(nrows, z * per + per) : 0;  // this split's rows end (at most per) and the row count
  int sbase = z * per;
  // scores: warp w = heads 2w, 2w + 1; lane = (row rr, half hf of the 512 dims)
  const float *qa = q + ((size_t)t * H + h0 + 2 * w) * hd + hf * 256, *qb = qa + hd;
  float ma_run = -1e30f, mb_run = -1e30f, la_run = 0.f, lb_run = 0.f;
  // PV: thread = dims 2 * tid, 2 * tid + 1 for all 16 heads
  float acc[AP75_H][2];
#pragma unroll
  for (int h = 0; h < AP75_H; h++) acc[h][0] = acc[h][1] = 0.f;

  for (int pass = 0; SPILLFREE ? sbase < s_end : pass < npass; pass++, sbase += AP75_R) {
    const int base = SPILLFREE ? sbase : z * per + pass * AP75_R;
    if (!SPILLFREE && base >= nrows) break;  // uniform: the rest of this split is empty
    for (int c = tid; c < AP75_R * 64; c += 256) {  // 16 rows x 64 chunks of 16 B
      const int r = c >> 6, p16 = c & 63, i = base + r;
      const int idx = i >= nrows ? -1 : (i < W ? wi[i] : comp_idx[i - W]);
      uint4 v = make_uint4(0, 0, 0, 0);
      if (idx >= 0) v = *(const uint4 *)((i < W ? win : comp) + (size_t)idx * hd + p16 * 8);
      *(uint4 *)&R[r][p16 * 8] = v;
      if (p16 == 0) ok[r] = idx >= 0;
    }
    __syncthreads();
    {
      float sa = 0.f, sb = 0.f;
#pragma unroll 1  // 4 kept 4 x 16 q registers live on top of acc[16][2]: 100 B of spill at the 80 registers of 3 blocks / SM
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
#pragma unroll 1  // each head's accumulators still see the rows in order r = 0..15, so the sums are the single-stream kernel's bits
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
  if constexpr (PART == 0) {
    float *pt = (float *)part_v + (size_t)t * part_ld;
#pragma unroll
    for (int h = 0; h < AP75_H; h++) {
      float *ph = pt + ((size_t)z * H + h0 + h) * (hd + 2);
      *(float2 *)(ph + 2 * tid) = make_float2(acc[h][0], acc[h][1]);
    }
    if (lane == 0) {
      float *pa = pt + ((size_t)z * H + h0 + 2 * w) * (hd + 2), *pb = pa + (hd + 2);
      pa[hd] = ma_run;
      pa[hd + 1] = la_run;
      pb[hd] = mb_run;
      pb[hd + 1] = lb_run;
    }
  } else {
    __shared__ float Lh[AP75_H];  // 1 / l of every head, for the acc / l normalization of the stored numerator
    if (lane == 0) {
      Lh[2 * w] = la_run;
      Lh[2 * w + 1] = lb_run;
    }
    __syncthreads();
    if (tid < AP75_H) Lh[tid] = Lh[tid] > 0.f ? 1.f / Lh[tid] : 0.f;  // a split with no valid row (l = 0) stores zeros
    __syncthreads();
    const int rbytes = hd * 2 + 8;
    unsigned char *pt = (unsigned char *)part_v + (size_t)t * part_ld;
#pragma unroll
    for (int h = 0; h < AP75_H; h++) {
      const float inv = Lh[h];
      unsigned char *ph = pt + ((size_t)z * H + h0 + h) * rbytes;
      if constexpr (PART == 1) {
        *(__half2 *)(ph + 4 * tid) = __floats2half2_rn(acc[h][0] * inv, acc[h][1] * inv);
      } else {
        *(__nv_bfloat162 *)(ph + 4 * tid) = __floats2bfloat162_rn(acc[h][0] * inv, acc[h][1] * inv);
      }
    }
    if (lane == 0) {
      unsigned char *pa = pt + ((size_t)z * H + h0 + 2 * w) * rbytes, *pb = pa + rbytes;
      *(float *)(pa + hd * 2) = ma_run;
      *(float *)(pa + hd * 2 + 4) = la_run;
      *(float *)(pb + hd * 2) = mb_run;
      *(float *)(pb + hd * 2 + 4) = lb_run;
    }
  }
}

// The tile launches of `sparse_attn_tile75_batch_body`: the d8e921f float-partial kernel, its spill-free variant, the two 16-bit
// partial kernels (half: PART 1, bfloat16: PART 2) and the spill-free half one. Each is a separate kernel so the batched step
// picks one per DSX_WAVE16B.
extern "C" __global__ void __launch_bounds__(256, 3)
sparse_attn_tile75_batch(const float *q, const int *win_idx, int win_idx_ld, int W, float *part, int part_ld, const BatchAttn *dsc,
                         int H, int hd, float scale) {
  sparse_attn_tile75_batch_body<0, false>(q, win_idx, win_idx_ld, W, part, part_ld, dsc, H, hd, scale);
}
extern "C" __global__ void __launch_bounds__(256, 3)
sparse_attn_tile75_batch_ns(const float *q, const int *win_idx, int win_idx_ld, int W, float *part, int part_ld, const BatchAttn *dsc,
                            int H, int hd, float scale) {
  sparse_attn_tile75_batch_body<0, true>(q, win_idx, win_idx_ld, W, part, part_ld, dsc, H, hd, scale);
}
extern "C" __global__ void __launch_bounds__(256, 3)
sparse_attn_tile75_batch16(const float *q, const int *win_idx, int win_idx_ld, int W, unsigned char *part, int part_ld, const BatchAttn *dsc,
                           int H, int hd, float scale) {
  sparse_attn_tile75_batch_body<1, false>(q, win_idx, win_idx_ld, W, part, part_ld, dsc, H, hd, scale);
}
extern "C" __global__ void __launch_bounds__(256, 3)
sparse_attn_tile75_batch16_ns(const float *q, const int *win_idx, int win_idx_ld, int W, unsigned char *part, int part_ld, const BatchAttn *dsc,
                              int H, int hd, float scale) {
  sparse_attn_tile75_batch_body<1, true>(q, win_idx, win_idx_ld, W, part, part_ld, dsc, H, hd, scale);
}
extern "C" __global__ void __launch_bounds__(256, 3)
sparse_attn_tile75_batch16b(const float *q, const int *win_idx, int win_idx_ld, int W, unsigned char *part, int part_ld, const BatchAttn *dsc,
                            int H, int hd, float scale) {
  sparse_attn_tile75_batch_body<2, false>(q, win_idx, win_idx_ld, W, part, part_ld, dsc, H, hd, scale);
}

// sparse_attn_merge_rf of every stream of a chunk: stream s merges its S = d[s].S splits at part + s * part_ld into the
// head rows o + s * H * hd, RoPE'd at d[s].pos. Grid (nb, H), block hd / 2.
extern "C" __global__ void sparse_attn_merge_rf_batch(const float *part, int part_ld, const float *sinks, float *o, int H, int hd,
                                                      const float *freqs, int rd, const BatchAttn *d) {
  const BatchAttn a = d[blockIdx.x];
  sparse_attn_merge_rf_body(part + (size_t)blockIdx.x * part_ld, a.S, sinks, o + (size_t)blockIdx.x * H * hd, H, hd, freqs, rd, a.pos);
}

// ---------------------------------------------------------------- Wave 12C: the merge with its split loads in flight, the descriptors as an argument

#define MERGE12C_S 64   // most splits a stream has (ATTN_SPLITS_MAIN in gpumodel.rs: the partial slot of a stream holds 64)
#define MERGE12C_CH 8   // split partials a thread has in flight

// sparse_attn_merge_rf_batch with the same arithmetic in the same order, so the same bits (tests/gpu_wave12c_merge.rs compares the bytes of both on
// the GPU, nvidia/tools/wave12c_host_emu.sh on the host). What changed is where the time goes: the original walks the S splits of a (stream, head)
// twice, once for the max and once for the sums, and every one of its 256 threads reloads m_z and l_z of every split from global memory (a strided
// load, 130 KB apart) and runs expf(m_z - M) for each, so a block waits on S / 4 rounds of dependent loads and does the same S expf in all of its
// 8 warps. Here the S pairs (m_z, l_z) are loaded once by S threads, the maximum is taken in the same z order, the S weights f_z = expf(m_z - M) are
// computed by S threads at once and shared through shared memory, and the dim loads (the float2 of split z) are issued before the first barrier,
// MERGE12C_CH splits ahead of the sums that use them. Every thread then runs L += l_z * f_z; a0 += v.x * f_z; a1 += v.y * f_z in z order, the
// original's expressions (so the same FMA contraction under any --fmad), and the original's epilogue. S <= MERGE12C_S, as every stream's
// GpuModel::attn_splits is. Grid (nb, H), block hd / 2 (= 256 for hd 512, as the epilogue's 16-thread fake-FP8 groups need).
extern "C" __global__ void __launch_bounds__(256, 4)
sparse_attn_merge_rf_batch12c(const float *part, int part_ld, const float *sinks, float *o, int H, int hd, const float *freqs, int rd,
                              const BatchAttn *d) {
  __shared__ float sm[MERGE12C_S], sl[MERGE12C_S], sf[MERGE12C_S];  // m_z, l_z, expf(m_z - M)
  const int tid = threadIdx.x, h = blockIdx.y;
  const BatchAttn a = d[blockIdx.x];
  const int S = a.S;
  const float *p0 = part + (size_t)blockIdx.x * part_ld + (size_t)h * (hd + 2);
  const size_t zs = (size_t)H * (hd + 2);
  // the first splits' dims and every split's (m, l): nothing here waits for anything
  float2 vb[MERGE12C_CH];
#pragma unroll
  for (int j = 0; j < MERGE12C_CH; j++) vb[j] = j < S ? *(const float2 *)(p0 + j * zs + 2 * tid) : make_float2(0.f, 0.f);
  if (tid < S) {
    const float *pz = p0 + tid * zs;
    sm[tid] = pz[hd];
    sl[tid] = pz[hd + 1];
  }
  __syncthreads();
  float M = -1e30f;
  for (int z = 0; z < S; z++) M = fmaxf(M, sm[z]);
  if (tid < S) sf[tid] = expf(sm[tid] - M);
  __syncthreads();
  float L = 0.f, a0 = 0.f, a1 = 0.f;
  for (int z0 = 0; z0 < S; z0 += MERGE12C_CH) {
    float2 vn[MERGE12C_CH];  // the next chunk's loads go out before this chunk's sums
#pragma unroll
    for (int j = 0; j < MERGE12C_CH; j++) vn[j] = z0 + MERGE12C_CH + j < S ? *(const float2 *)(p0 + (z0 + MERGE12C_CH + j) * zs + 2 * tid) : make_float2(0.f, 0.f);
#pragma unroll
    for (int j = 0; j < MERGE12C_CH; j++) {
      if (z0 + j < S) {
        const float f = sf[z0 + j];
        L += sl[z0 + j] * f;
        a0 += vb[j].x * f;
        a1 += vb[j].y * f;
      }
      vb[j] = vn[j];
    }
  }
  L += expf(sinks[h] - M);
  float x0 = bf16r(a0 / L), x1 = bf16r(a1 / L);
  // the rest is sparse_attn_merge_rf_body's: the inverse RoPE of the last rd dims at the stream's position, then fake FP8 per 32 values
  int p = tid - (hd - rd) / 2;
  if (p >= 0) {
    float ang = (float)a.pos * freqs[p];
    float sn, cs;
    sincosf(ang, &sn, &cs);
    sn = -sn;
    float u = x0, v = x1;
    x0 = __fmaf_rn(u, cs, -__fmul_rn(v, sn));
    x1 = __fmaf_rn(v, cs, __fmul_rn(u, sn));
  }
  float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
  for (int off = 1; off < 16; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
  amax = fmaxf(amax, 1e-4f);
  float sc = pow2_ceil(amax / 448.f);
  float *oh = o + ((size_t)blockIdx.x * H + h) * hd;
  oh[2 * tid] = e4m3_round(fminf(fmaxf(x0 / sc, -448.f), 448.f)) * sc;
  oh[2 * tid + 1] = e4m3_round(fminf(fmaxf(x1 / sc, -448.f), 448.f)) * sc;
}

// ---------------------------------------------------------------- Wave 16B: 16-bit split partials

// sparse_attn_merge_rf_batch12c for the 16-bit split partials of sparse_attn_tile75_batch_body<1 / 2>: a row is hd half (BF16 = false)
// or bfloat16 (BF16 = true) values of the numerator normalized by the split's l, then m, l as f32 (hd * 2 + 8 bytes, part_ld in
// bytes), in place of the hd + 2 floats. Same arithmetic in the same z order as the 12c merge otherwise: the S (m, l) pairs are
// loaded once by S threads, the weights f_z = expf(m_z - M) computed once, the S chunk dim loads issued ahead of their sums;
// each thread reads its dim pair as one half2 / bfloat162, converts it to float2 and runs L += w; a0 += v.x * w; a1 += v.y * w
// with w = l_z * f_z, i.e. the float path's numerator (acc / l_z) * l_z * f_z before the 16-bit rounding of acc / l. The epilogue
// is the 12c merge's end for end (inverse RoPE, fake FP8 per 32 values). S <= MERGE12C_S, grid (nb, H), block hd / 2.
template <bool BF16>
__device__ __forceinline__ void sparse_attn_merge_rf_batch12c16_body(const unsigned char *part, int part_ld, const float *sinks, float *o, int H,
                                                                    int hd, const float *freqs, int rd, const BatchAttn *d) {
  __shared__ float sm[MERGE12C_S], sl[MERGE12C_S], sf[MERGE12C_S];  // m_z, l_z, expf(m_z - M)
  const int tid = threadIdx.x, h = blockIdx.y;
  const BatchAttn a = d[blockIdx.x];
  const int S = a.S;
  const int rbytes = hd * 2 + 8;
  const unsigned char *p0 = part + (size_t)blockIdx.x * part_ld + (size_t)h * rbytes;
  const size_t zs = (size_t)H * rbytes;
  const int v_off = 4 * tid;  // this thread's dim pair (2 * tid, 2 * tid + 1) as one half2 / bfloat162
  // the first splits' dims and every split's (m, l): nothing here waits for anything
  float2 vb[MERGE12C_CH];
#pragma unroll
  for (int j = 0; j < MERGE12C_CH; j++) {
    if (j < S) {
      const unsigned char *p = p0 + (size_t)j * zs + v_off;
      if constexpr (BF16) vb[j] = __bfloat1622float2(*(const __nv_bfloat162 *)p);
      else vb[j] = __half22float2(*(const __half2 *)p);
    } else {
      vb[j] = make_float2(0.f, 0.f);
    }
  }
  if (tid < S) {
    const unsigned char *pz = p0 + (size_t)tid * zs + hd * 2;
    sm[tid] = *(const float *)pz;
    sl[tid] = *(const float *)(pz + 4);
  }
  __syncthreads();
  float M = -1e30f;
  for (int z = 0; z < S; z++) M = fmaxf(M, sm[z]);
  if (tid < S) sf[tid] = expf(sm[tid] - M);
  __syncthreads();
  float L = 0.f, a0 = 0.f, a1 = 0.f;
  for (int z0 = 0; z0 < S; z0 += MERGE12C_CH) {
    float2 vn[MERGE12C_CH];  // the next chunk's loads go out before this chunk's sums
#pragma unroll
    for (int j = 0; j < MERGE12C_CH; j++) {
      if (z0 + MERGE12C_CH + j < S) {
        const unsigned char *p = p0 + (size_t)(z0 + MERGE12C_CH + j) * zs + v_off;
        if constexpr (BF16) vn[j] = __bfloat1622float2(*(const __nv_bfloat162 *)p);
        else vn[j] = __half22float2(*(const __half2 *)p);
      } else {
        vn[j] = make_float2(0.f, 0.f);
      }
    }
#pragma unroll
    for (int j = 0; j < MERGE12C_CH; j++) {
      if (z0 + j < S) {
        const float f = sf[z0 + j];
        const float w = sl[z0 + j] * f;  // the stored numerator is acc / l_z: multiply back by l_z * f_z
        L += w;
        a0 += vb[j].x * w;
        a1 += vb[j].y * w;
      }
      vb[j] = vn[j];
    }
  }
  L += expf(sinks[h] - M);
  float x0 = bf16r(a0 / L), x1 = bf16r(a1 / L);
  // the rest is the 12c merge's: the inverse RoPE of the last rd dims at the stream's position, then fake FP8 per 32 values
  int p = tid - (hd - rd) / 2;
  if (p >= 0) {
    float ang = (float)a.pos * freqs[p];
    float sn, cs;
    sincosf(ang, &sn, &cs);
    sn = -sn;
    float u = x0, v = x1;
    x0 = __fmaf_rn(u, cs, -__fmul_rn(v, sn));
    x1 = __fmaf_rn(v, cs, __fmul_rn(u, sn));
  }
  float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
  for (int off = 1; off < 16; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, off));
  amax = fmaxf(amax, 1e-4f);
  float sc = pow2_ceil(amax / 448.f);
  float *oh = o + ((size_t)blockIdx.x * H + h) * hd;
  oh[2 * tid] = e4m3_round(fminf(fmaxf(x0 / sc, -448.f), 448.f)) * sc;
  oh[2 * tid + 1] = e4m3_round(fminf(fmaxf(x1 / sc, -448.f), 448.f)) * sc;
}

extern "C" __global__ void __launch_bounds__(256, 4)
sparse_attn_merge_rf_batch12c16(const unsigned char *part, int part_ld, const float *sinks, float *o, int H, int hd, const float *freqs, int rd,
                                const BatchAttn *d) {
  sparse_attn_merge_rf_batch12c16_body<false>(part, part_ld, sinks, o, H, hd, freqs, rd, d);
}
extern "C" __global__ void __launch_bounds__(256, 4)
sparse_attn_merge_rf_batch12c16b(const unsigned char *part, int part_ld, const float *sinks, float *o, int H, int hd, const float *freqs, int rd,
                                 const BatchAttn *d) {
  sparse_attn_merge_rf_batch12c16_body<true>(part, part_ld, sinks, o, H, hd, freqs, rd, d);
}

#define BATCH_ATTN_PACK 32  // MAX_BATCH (handoff.rs): the descriptors of up to 32 streams
// The descriptors of a launch's streams as a kernel argument (1280 bytes: the limit is 4 KB, 32 KB from CUDA 12.1 on Volta and later).
struct BatchAttnPack {
  BatchAttn a[BATCH_ATTN_PACK];
};
static_assert(sizeof(BatchAttnPack) == 1280, "BatchAttnPack is mirrored by [AttnDesc; PACK_ROWS] in batch.rs (Arg::Raw passes the host array's bytes)");

// kv_norm_rope_store_batch with the descriptors passed by value, and stored to d for the attention kernels after it in the stream. The host's
// copy of a layer's descriptors (one cuMemcpyHtoDAsync a layer, a copy-engine round trip on the decode stream, queued behind whatever the swap
// stream has in flight) is gone: the arguments travel with the launch, and block s stores its stream's 40 bytes. Grid (nb), block 1024.
extern "C" __global__ void kv_norm_rope_store_batch12c(float *x, const float *w, int n, float eps, const float *freqs, int rd, BatchAttnPack pk,
                                                      BatchAttn *d, int W) {
  const BatchAttn a = pk.a[blockIdx.x];
  if (threadIdx.x == 0) d[blockIdx.x] = a;
  kv_norm_rope_store_body(x + (size_t)blockIdx.x * n, w, n, eps, freqs, rd, a.pos, (__nv_bfloat16 *)a.win + (size_t)(a.pos % W) * n);
}

// ---------------------------------------------------------------- routed experts, up to 32 tokens in one pass

#define MOE32_T 32                  // tokens of one call: four groups of the 8 mma columns
#define MOE32_PLAN_W (2 + MOE32_T)  // plan entry: expert, 0, pick index per token (-1 = not picked)

// The plan of moe_gu_fast32 / moe_down_fast32, built as quant_act builds it for 8 tokens: the distinct resident experts
// among sel [T][K] in first-occurrence order, each with every token's pick index; plan[0] = count, entry u at
// plan + 1 + u * MOE32_PLAN_W. T <= 32, K <= 8 (T * K <= 256 slots, one per thread). Grid 1, block 256.
extern "C" __global__ void moe_plan32(const int *sel, const ExpSlot *tab, int layer, int E, int K, int T, int *plan) {
  __shared__ int first[256];
  const int tid = threadIdx.x, n = T * K;
  int e = -1, f = 0;
  if (tid < n) {
    e = sel[tid];
    // e < 0: slot dropped by verify_route_mask; e >= E: corrupt route. Neither is resident, but tab must not be indexed.
    if (e >= 0 && e < E) {
      f = tab[layer * E + e].gate != ~0ull;
      for (int j = 0; j < tid; j++) f &= sel[j] != e;
    }
  }
  first[tid] = f;
  __syncthreads();
  if (f) {
    int u = 0;
    for (int j = 0; j < tid; j++) u += first[j];
    int *ent = plan + 1 + u * MOE32_PLAN_W;
    ent[0] = e;
    ent[1] = 0;
    for (int t = 0; t < MOE32_T; t++) {
      int jt = -1;
      if (t < T)
        for (int j = 0; j < K; j++)
          if (sel[t * K + j] == e) jt = j;
      ent[2 + t] = jt;
    }
  }
  if (tid == 0) {
    int c = 0;
    for (int j = 0; j < n; j++) c += first[j];
    plan[0] = c;
  }
}

// Whether token group g8..g8 + 7 of a plan entry has a pick of its expert (uniform over the block).
__device__ __forceinline__ bool moe32_group_picked(const int *ej) {
  int any = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) any |= ej[i] >= 0;
  return any != 0;
}

// moe_gu_fast_k for T <= 32: h [T][K][inter] = bf16(silu(min(gate x_t, lim)) * clamp(up x_t, -lim, lim) * w). A block owns a
// plan entry (expert) and a 16-row tile and runs the groups of 8 tokens that picked the expert one after another through
// the same tile_dot (the later groups re-read the block's weight slab: from L1/L2 if it is still there, see the header),
// and each token's dot is the 8-token kernel's. grid (ceil(inter / (16 ROWT)), T * K), block 32 * KS.
template <bool DP>
__device__ __forceinline__ void moe_gu_fast32_k(const ExpSlot *tab, int layer, int E, const int *plan, const float *wts, int K, int T,
                                                const uint8_t *store, const int8_t *xq, const float *xd, const short *xs, float *h,
                                                int inter, int dim, float lim) {
  if ((int)blockIdx.y >= plan[0]) return;
  const int *ent = plan + 1 + blockIdx.y * MOE32_PLAN_W;
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  const ExpSlot s = tab[layer * E + ent[0]];
  const uint8_t *m[2] = {store + s.gate, store + s.up};
  bool fill = true;  // the IQ codebook tables are filled by the first tile_dot of the block and stay in shared memory
  for (int tt = 0; tt < ROWT; tt++) {
    const int r0 = (blockIdx.x * ROWT + tt) * 16;
    if (r0 >= inter) break;
    for (int g8 = 0; g8 < T; g8 += 8) {
      const int *ej = ent + 2 + g8;
      if (!moe32_group_picked(ej)) continue;
      const int j0 = ej[2 * q], j1 = ej[2 * q + 1];
      Lane L{q, ej[g] >= 0 ? g8 + g : -1, j0 >= 0 ? g8 + 2 * q : -1, j1 >= 0 ? g8 + 2 * q + 1 : -1, (int)threadIdx.x >> 5};
      float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
      tile_dot<2, DP>(s.gu, m, inter, dim, min(r0 + g, inter - 1), min(r0 + g + 8, inter - 1), XQ{xq, xd, xs}, L, acc, fill);
      fill = false;
      if (ks_sum<2>(acc))
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int r = r0 + g + (i >> 1) * 8, t = g8 + 2 * q + (i & 1), jt = (i & 1) ? j1 : j0;
          if (jt >= 0 && r < inter) {
            const float gv = fminf(acc[0][i], lim), uv = fminf(fmaxf(acc[1][i], -lim), lim);
            h[((size_t)t * K + jt) * inter + r] = bf16r(gv / (1.f + expf(-gv)) * uv * wts[t * K + jt]);
          }
        }
      __syncthreads();  // ks_sum's shared sums are rewritten by the next group
    }
  }
}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
extern "C" __global__ void __launch_bounds__(32 * KS) moe_gu_fast32(const ExpSlot *tab, int layer, int E, const int *plan, const float *wts,
                                                                    int K, int T, const uint8_t *store, const int8_t *xq, const float *xd,
                                                                    const short *xs, float *h, int inter, int dim, float lim) {
  moe_gu_fast32_k<false>(tab, layer, E, plan, wts, K, T, store, xq, xd, xs, h, inter, dim, lim);
}
#else
extern "C" __global__ void __launch_bounds__(32 * KS) moe_gu_fast32(const ExpSlot *tab, int layer, int E, const int *plan, const float *wts,
                                                                    int K, int T, const uint8_t *store, const int8_t *xq, const float *xd,
                                                                    const short *xs, float *h, int inter, int dim, float lim) {
  moe_gu_fast32_k<true>(tab, layer, E, plan, wts, K, T, store, xq, xd, xs, h, inter, dim, lim);  // SM70, SM75: dp4a / m8n8k16
}
#endif

// moe_down_fast_k for T <= 32: out [T][dim] = sum over each token's resident picks of down . h, hx = quant_act of
// h [T * K][inter]. As the gate/up kernel, a block owns an entry and a row tile and runs its token groups; it writes the
// partial sum of pick (t, j) to part[(t * K + j) * dim + r] (T * K <= 256 rows of dim: the 8-token kernel's [64][8][dim]
// buffer holds them), and the last block of a row tile to finish adds them per token in pick order j = 0 .. K - 1, the
// order a one-token call has, so a token's sum does not depend on the experts the other tokens picked.
// cnt [ceil(dim / 16)] zeroed once, reset by the last block. grid (ceil(dim / (16 ROWT)), T * K), block 32 * KS.
template <bool DP>
__device__ __forceinline__ void moe_down_fast32_k(const ExpSlot *tab, int layer, int E, const int *plan, int K, int T, const uint8_t *store,
                                                  const int8_t *hq, const float *hd, const short *hs, float *out, int inter, int dim,
                                                  float *part, int *cnt) {
  __shared__ int last;
  __shared__ unsigned char present[MOE32_T * 8];  // pick (t, j) is resident here: [t * 8 + j]
  const int n = plan[0], u = blockIdx.y;
  const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
  if (n > 0 && u >= n) return;
  bool fill = true;
  for (int tt = 0; tt < ROWT; tt++) {
    const int ti = blockIdx.x * ROWT + tt, rt = ti * 16;
    if (rt >= dim) break;
    if (n == 0) {  // nothing resident: zeros
      if (u == 0)
        for (int i = threadIdx.x; i < 16 * T; i += 32 * KS)
          if (rt + (i & 15) < dim) out[(size_t)(i >> 4) * dim + rt + (i & 15)] = 0.f;
      continue;
    }
    const int *ent = plan + 1 + u * MOE32_PLAN_W;
    const ExpSlot s = tab[layer * E + ent[0]];
    const uint8_t *m[1] = {store + s.down};
    for (int g8 = 0; g8 < T; g8 += 8) {
      const int *ej = ent + 2 + g8;
      if (!moe32_group_picked(ej)) continue;
      const int j0 = ej[2 * q], j1 = ej[2 * q + 1], jg = ej[g];
      Lane L{q, jg >= 0 ? (g8 + g) * K + jg : -1, j0 >= 0 ? (g8 + 2 * q) * K + j0 : -1, j1 >= 0 ? (g8 + 2 * q + 1) * K + j1 : -1, (int)threadIdx.x >> 5};
      float acc[1][4] = {{0.f, 0.f, 0.f, 0.f}};
      tile_dot<1, DP>(s.dn, m, dim, inter, min(rt + g, dim - 1), min(rt + g + 8, dim - 1), XQ{hq, hd, hs}, L, acc, fill);
      fill = false;
      if (ks_sum<1>(acc))
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int r = rt + g + (i >> 1) * 8, t = g8 + 2 * q + (i & 1), jt = (i & 1) ? j1 : j0;
          if (jt >= 0 && r < dim) part[((size_t)t * K + jt) * dim + r] = acc[0][i];
        }
      __syncthreads();  // ks_sum's shared sums are rewritten by the next group
    }
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt + ti, 1) == n - 1;
    __syncthreads();
    if (last) {
      __threadfence();
      for (int i = threadIdx.x; i < MOE32_T * 8; i += 32 * KS) present[i] = 0;
      __syncthreads();
      for (int i = threadIdx.x; i < n * T; i += 32 * KS) {
        const int e = i / T, t = i % T, j = plan[1 + e * MOE32_PLAN_W + 2 + t];
        if (j >= 0) present[t * 8 + j] = 1;
      }
      __syncthreads();
      for (int i = threadIdx.x; i < 16 * T; i += 32 * KS) {
        const int r = rt + (i & 15), t = i >> 4;
        if (r >= dim) continue;
        float v = 0.f;
        for (int j = 0; j < K; j++)
          if (present[t * 8 + j]) v += __ldcg(part + ((size_t)t * K + j) * dim + r);
        out[(size_t)t * dim + r] = v;
      }
      if (threadIdx.x == 0) cnt[ti] = 0;
    }
    if (ROWT > 1) __syncthreads();  // `last`, `present` and ks_sum's shared sums are rewritten by the next tile
  }
}
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
extern "C" __global__ void __launch_bounds__(32 * KS) moe_down_fast32(const ExpSlot *tab, int layer, int E, const int *plan, int K, int T,
                                                                      const uint8_t *store, const int8_t *hq, const float *hd,
                                                                      const short *hs, float *out, int inter, int dim, float *part, int *cnt) {
  moe_down_fast32_k<false>(tab, layer, E, plan, K, T, store, hq, hd, hs, out, inter, dim, part, cnt);
}
#else
extern "C" __global__ void __launch_bounds__(32 * KS) moe_down_fast32(const ExpSlot *tab, int layer, int E, const int *plan, int K, int T,
                                                                      const uint8_t *store, const int8_t *hq, const float *hd,
                                                                      const short *hs, float *out, int inter, int dim, float *part, int *cnt) {
  moe_down_fast32_k<true>(tab, layer, E, plan, K, T, store, hq, hd, hs, out, inter, dim, part, cnt);  // SM70, SM75: dp4a / m8n8k16
}
#endif
