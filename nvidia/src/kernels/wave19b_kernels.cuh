// Wave 19B: GPU0 batched-decode kernels (gpumodel.rs, gpumodel/batch.rs; DSX_WAVE19B words `hc`, `comb`). Included at the
// very end of dsx.cu after wave18b_kernels.cuh, so bf16r, hc_post_elem, hc_finish_warp, warp_sum and the XCH_* layout
// are defined.
//
//   hc_part_fin19b / hc_part_fin19b_r2   hc_part_fin14a with G dot groups and R rows a block
//   combine_post_rows_s                  combine_post_rows over slots staged into device memory (see gpumodel.rs)

#pragma once

// ---------------------------------------------------------------- hc_part_fin19b (word `hc`)

// hc_part_fin14a with G groups of DPG = 24 / G dots and R rows a block: grid (G, T / R, S), block 256, T % R == 0. Each
// block loads its R rows' h slice once per j step and applies it to its DPG weight rows, so a layer's weight rows are read
// T / R times in place of T (hc_part_fin14a read every row once per t) and a row's h slice G times. The sum-of-squares dot
// 24 runs in group 0 in the same j loop (the same per-thread partition and expression as hc_part_fin14a's group 3). A
// thread's j loop and float4 expression are hc_part_fin's, and the reduction is block_sum's tree (each dot's warp_sum over
// the 8 warps, read back in the same order: warp_sum of sh[0..7] and zeros), so every partial and mix word is hc_part_fin's
// bits (tests/gpu_wave19b.rs). The arrival counter cnt[t] counts G * S blocks a row; the last block of a row finishes it in
// warp r (rows 0..R-1 run in parallel across warps 0..R-1) with hc_part_fin14a's hc_reduce + hc_finish_warp.
template <int R, int G>
__device__ __forceinline__ void hc_part_fin19b_k(const float *fn, const float *h, float *part, int hcd, int S, float eps, const float *scale,
                                                 const float *base, float hc_eps, int iters, float *mixes, unsigned *cnt) {
  constexpr int DPG = 24 / G;
  constexpr int NOUT = (DPG + 1) * R;  // group 0 also holds the R sum-of-squares dots
  __shared__ float sh[8][NOUT];
  __shared__ int lastr[R];
  const int g = blockIdx.x, t0 = blockIdx.y * R, sp = blockIdx.z;
  const int i0 = g * DPG;
  const int chunk = hcd / S, j0 = sp * chunk;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  float acc[DPG][R];
#pragma unroll
  for (int q = 0; q < DPG; q++)
#pragma unroll
    for (int r = 0; r < R; r++) acc[q][r] = 0.f;
  float ss[R];
#pragma unroll
  for (int r = 0; r < R; r++) ss[r] = 0.f;
  for (int j = tid * 4; j < chunk; j += 1024) {
    float4 xv[R];
#pragma unroll
    for (int r = 0; r < R; r++) xv[r] = *(const float4 *)(h + (size_t)(t0 + r) * hcd + j0 + j);
#pragma unroll
    for (int q = 0; q < DPG; q++) {
      const float4 wv = *(const float4 *)(fn + (size_t)(i0 + q) * hcd + j0 + j);
#pragma unroll
      for (int r = 0; r < R; r++) acc[q][r] += wv.x * xv[r].x + wv.y * xv[r].y + wv.z * xv[r].z + wv.w * xv[r].w;
    }
    if (g == 0) {
#pragma unroll
      for (int r = 0; r < R; r++) ss[r] += xv[r].x * xv[r].x + xv[r].y * xv[r].y + xv[r].z * xv[r].z + xv[r].w * xv[r].w;
    }
  }
  // block_sum's first stage (warp_sum), one shared slot an output
#pragma unroll
  for (int q = 0; q < DPG; q++)
#pragma unroll
    for (int r = 0; r < R; r++) {
      const float v = warp_sum(acc[q][r]);
      if (lane == 0) sh[w][q * R + r] = v;
    }
  if (g == 0) {
#pragma unroll
    for (int r = 0; r < R; r++) {
      const float v = warp_sum(ss[r]);
      if (lane == 0) sh[w][DPG * R + r] = v;
    }
  }
  __syncthreads();
  // block_sum's second stage, all outputs at once: lane < 8 holds sh[lane] (the 8 warps' sums), zeros above, warp_sum
  // adds them in block_sum's xor-tree order
  const int nout = (g == 0 ? DPG + 1 : DPG) * R;
  for (int o = w; o < nout; o += 8) {
    const int q = o / R, r = o % R;
    float v = lane < 8 ? sh[lane][o] : 0.f;
    v = warp_sum(v);
    if (lane == 0) {
      const int i = q == DPG ? 24 : i0 + q;
      part[((size_t)(t0 + r) * 25 + i) * S + sp] = v;
    }
  }
  __threadfence();
  __syncthreads();
  if (tid < R) lastr[tid] = atomicAdd(cnt + (t0 + tid), 1u) == G * S - 1u;
  __syncthreads();
  if (w < R && lastr[w]) {
    __threadfence();
    const int t = t0 + w;
    // hc_part_fin14a's finish for row t (hc_reduce + hc_finish_warp)
    if (lane == 0) cnt[t] = 0;
    float ssv = 0.f;
    for (int s = 0; s < S; s++) ssv += __ldcg(part + ((size_t)t * 25 + 24) * S + s);
    const float r = rsqrtf(ssv / hcd + eps);
    float a2 = 0.f;
    if (lane < 24)
      for (int s = 0; s < S; s++) a2 += __ldcg(part + ((size_t)t * 25 + lane) * S + s);
    // __fmul_rn as in hc_part_fin14a: the product must round once, not contract into hc_finish_warp's FMA
    hc_finish_warp(mixes + (size_t)t * 24, lane < 24 ? __fmul_rn(a2, r) : 0.f, lane, scale, base, hc_eps, iters);
  }
}

// R = 4 rows a block, G = 6 groups of 4 dots: 6 * (T / 4) * S blocks (B = 8, S = 8: 96 blocks; B = 32: 384)
extern "C" __global__ void __launch_bounds__(256) hc_part_fin19b(const float *fn, const float *h, float *part, int hcd, int S, float eps,
                                                                 const float *scale, const float *base, float hc_eps, int iters, float *mixes,
                                                                 unsigned *cnt) {
  hc_part_fin19b_k<4, 6>(fn, h, part, hcd, S, eps, scale, base, hc_eps, iters, mixes, cnt);
}
// R = 2 rows a block, G = 4 groups of 6 dots: 4 * (T / 2) * S blocks (B = 4, S = 8: 64 blocks; B = 8: 128)
extern "C" __global__ void __launch_bounds__(256) hc_part_fin19b_r2(const float *fn, const float *h, float *part, int hcd, int S, float eps,
                                                                    const float *scale, const float *base, float hc_eps, int iters,
                                                                    float *mixes, unsigned *cnt) {
  hc_part_fin19b_k<2, 4>(fn, h, part, hcd, S, eps, scale, base, hc_eps, iters, mixes, cnt);
}

// ---------------------------------------------------------------- staged combine (word `comb`)

// combine_post_rows over the layer's exchange slots staged into device memory by the Wave 19B prefetch (gpumodel.rs: the
// copy engine copies each slot's [t][dim] rows into `stg` as its flag is raised, and the main stream waits for the copies
// before this launch). `stg` holds [slot][t][dim] f32: slot 0 y_cpu (cpu_mask bit 0), slot 1 cpu2_off (bit 1), slot 2
// cpu3_off (bit 2), slot 3 the deferred injection slot (inj_off >= 0), slots 4.. the aux slots (n_aux). The same
// expressions in the same order as combine_post_rows, so the same bits (tests/gpu_wave19b.rs); grid (ceil(dim / 256), T),
// block 256.
extern "C" __global__ void combine_post_rows_s(const float *stg, float *a, const float *out0, int dim, int cpu_mask, int n_aux, int inj_off,
                                               float *h, const float *post_prev, const float *mixes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const size_t r = blockIdx.y, g = r * dim + i, n = (size_t)gridDim.y * dim;
  float v = a[g] + out0[g];
  if (cpu_mask & 1) v += stg[g];
  if (cpu_mask & 2) v += stg[n + g];
  if (cpu_mask & 4) v += stg[2 * n + g];
  for (int j = 0; j < n_aux; j++) v += stg[(4 + j) * n + g];
  float *hr = h + r * 4 * dim;
  if (inj_off >= 0) {
    const float y = stg[3 * n + g];
    const float *pr = post_prev + r * 24;
#pragma unroll
    for (int k = 0; k < 4; k++) hr[k * dim + i] = bf16r(hr[k * dim + i] + pr[k] * y);
  }
  const float av = bf16r(v);
  a[g] = av;
  hc_post_elem(hr, i, dim, mixes + r * 24, av);
}
