// Wave 10A: fewer, fuller launches in a batched decode step (B = 2..32 streams; gpumodel/batch.rs, GpuModel::moe_fast_rows).
// Included at the very end of dsx.cu: these kernels reuse hc_finish_warp, hc_post_elem, block_sum, the XCH_* layout and pack_f16, several of
// which are defined after the batch32_kernels.cuh include.
//
// Every kernel here is the sequence of launches it replaces, element for element: the same expressions in the same order, the same
// reduction trees (a thread's strided partial sums, then warp_sum / block_sum), so a fused launch writes the bytes the unfused ones wrote
// (nvidia/tools/wave10a_host_emu.sh checks each against the original kernels' source text, and tests/gpu_wave10a_fusion.rs on the GPU).
// DSX_WAVE10_FUSE=0 (read by the host, gpumodel/batch.rs) keeps the unfused launches as the A/B baseline.
//
//   hc_part_fin           hc_part + hc_reduce + hc_finish_w          (3 launches -> 1, twice a layer)
//   hc_pre_norm_act_rows  hc_pre_norm_rows + q6k_act_f16_75          (2 -> 1, twice a layer)
//   rms_act_f16           rmsnorm (in place, rounded) + q6k_act_f16_75   (2 -> 1, q_a_norm)
//   round_act_f16         round_bf16 + q6k_act_f16_75                (2 -> 1, o_a's output into o_b)
//   swiglu_act_f16        swiglu + q6k_act_f16_75                    (2 -> 1, the shared expert's down input)
//   combine_post_rows     combine_experts + hc_add_post_rows + hc_post   (2 or 3 -> 1)
// and a q6k_act_f16_75 launch less per layer where two fused Q6 GEMMs read one activation (sh_gate / sh_up: host side, `ActRows`).

#pragma once

// ---------------------------------------------------------------- the f32 -> f16 activation conversion, for rows a kernel just wrote

// The second half of q6k_act_f16_75 (turing_custom.cuh) for one row: `m` is this thread's max |x| over its share of the row (fmaxf ignores NaN, so any
// split of the row gives the same maximum), `xr` the row's f32 values (written by this block: a __syncthreads orders them before the reads below),
// `yr` its f16 copy [ldx] and `inv` where its inverse scale goes. ldx % 8 == 0. Any blockDim.x that is a multiple of 32.
__device__ __forceinline__ void act_f16_row(const float *xr, __half *yr, float *inv, float m, float *sh, int ldx) {
  m = warp_max(m);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = m;
  __syncthreads();
  const int nw = (int)blockDim.x >> 5;
  m = sh[0];
  for (int j = 1; j < nw; j++) m = fmaxf(m, sh[j]);
  // scale 2^e puts max|x| in [2^14, 2^15); e is within +-126 so 2^e and 2^-e are normal floats; an inf anywhere (or an all-zero row) keeps e = 0
  const int e = (m > 0.f && m < INFINITY) ? max(-126, min(126, 14 - ilogbf(m))) : 0;
  const float s = ldexpf(1.f, e);
  const float4 *x4 = (const float4 *)xr;
  uint4 *y4 = (uint4 *)yr;
  for (int i = threadIdx.x; i < (ldx >> 3); i += blockDim.x) {
    const float4 a = x4[2 * i], b = x4[2 * i + 1];
    y4[i] = make_uint4(pack_f16(a.x * s, a.y * s), pack_f16(a.z * s, a.w * s), pack_f16(b.x * s, b.y * s), pack_f16(b.z * s, b.w * s));
  }
  if (threadIdx.x == 0) *inv = ldexpf(1.f, -e);
}

// round_bf16 of every row of x [T][ldx] in place, then q6k_act_f16_75's f16 rows y [T][ldx] and inverse scales (f32, right after the rows, as that
// kernel lays them out). grid T, block 256 (any multiple of 32), ldx % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) round_act_f16(float *x, __half *y, int ldx) {
  __shared__ float sh[32];
  const int t = blockIdx.x;
  float *xr = x + (size_t)t * ldx;
  float m = 0.f;
  for (int i = threadIdx.x; i < ldx; i += blockDim.x) {
    const float v = bf16r(xr[i]);
    xr[i] = v;
    m = fmaxf(m, fabsf(v));
  }
  act_f16_row(xr, y + (size_t)t * ldx, (float *)(y + (size_t)gridDim.x * ldx) + t, m, sh, ldx);
}

// swiglu (no per-token weight) of g / u [T][ldgu] into h [T][inter] (f32, kept: a fallback GEMM reads it), then the f16 rows y [T][inter] and scales
// of q6k_act_f16_75 over h. grid T, block 256, inter % 8 == 0.
extern "C" __global__ void __launch_bounds__(256) swiglu_act_f16(const float *g, const float *u, int ldgu, float *h, __half *y, int inter, float lim) {
  __shared__ float sh[32];
  const int t = blockIdx.x;
  float *hr = h + (size_t)t * inter;
  float m = 0.f;
  for (int i = threadIdx.x; i < inter; i += blockDim.x) {
    const float gv = fminf(g[(size_t)t * ldgu + i], lim);
    const float uv = fminf(fmaxf(u[(size_t)t * ldgu + i], -lim), lim);
    const float v = bf16r(gv / (1.f + expf(-gv)) * uv * 1.f);  // swiglu's `* wt` with wt = 1
    hr[i] = v;
    m = fmaxf(m, fabsf(v));
  }
  act_f16_row(hr, y + (size_t)t * inter, (float *)(y + (size_t)gridDim.x * inter) + t, m, sh, inter);
}

// rmsnorm of every row of x [T][n] into out (in place allowed, as rmsnorm), then the f16 rows y [T][n] and scales over `out`. Same block size as the
// rmsnorm launch (1024: its sum of squares is block_sum's tree over that many threads). grid T, block 1024, n % 8 == 0.
extern "C" __global__ void __launch_bounds__(1024) rms_act_f16(const float *x, const float *w, float *out, __half *y, int n, float eps, int round) {
  __shared__ float sh[32];
  const int t = blockIdx.x;
  const float *xr = x + (size_t)t * n;
  float *o = out + (size_t)t * n;
  float s = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) s += xr[i] * xr[i];
  s = block_sum(s, sh);
  const float r = rsqrtf(s / n + eps);
  float m = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const float v0 = w[i] * (xr[i] * r);
    const float v = round ? bf16r(v0) : v0;
    o[i] = v;
    m = fmaxf(m, fabsf(v));
  }
  act_f16_row(o, y + (size_t)t * n, (float *)(y + (size_t)gridDim.x * n) + t, m, sh, n);
}

// hc_pre_norm_rows (batch32_kernels.cuh) and q6k_act_f16_75 over its output y [T][d]: x16 gets the f16 rows [T][d] and then the T inverse scales.
// Every block of a row already holds the whole normalised row in registers (yv), so each takes the row's max |y| itself and converts its own 1024
// elements. Grid (ceil(d / 1024), rows), block 1024, d % 8 == 0, d <= 8192.
extern "C" __global__ void __launch_bounds__(1024) hc_pre_norm_act_rows(const float *h, const float *mixes, float *y, const float *w, int d, float eps,
                                                                        int round, __half *x16) {
  __shared__ float sh[32];
  __shared__ float chunk[1024];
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
  float mx = 0.f;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int i = threadIdx.x + j * 1024;
    if (i < d) {
      const float v0 = w[i] * (yv[j] * r);
      const float v = round ? bf16r(v0) : v0;
      mx = fmaxf(mx, fabsf(v));
      if (j == (int)blockIdx.x) {
        y[i] = v;
        chunk[threadIdx.x] = v;
      }
    }
  }
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = mx;
  __syncthreads();  // also orders chunk
  mx = sh[0];
  for (int j = 1; j < 32; j++) mx = fmaxf(mx, sh[j]);
  const int e = (mx > 0.f && mx < INFINITY) ? max(-126, min(126, 14 - ilogbf(mx))) : 0;
  const float sc = ldexpf(1.f, e);
  const int base = blockIdx.x * 1024;
  if (threadIdx.x < 128 && base + 8 * (int)threadIdx.x < d) {
    const float *c = chunk + 8 * threadIdx.x;
    ((uint4 *)(x16 + (size_t)blockIdx.y * d))[(base >> 3) + threadIdx.x] =
        make_uint4(pack_f16(c[0] * sc, c[1] * sc), pack_f16(c[2] * sc, c[3] * sc), pack_f16(c[4] * sc, c[5] * sc), pack_f16(c[6] * sc, c[7] * sc));
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) ((float *)(x16 + (size_t)gridDim.y * d))[blockIdx.y] = ldexpf(1.f, -e);
}

// ---------------------------------------------------------------- hyper-connection mixes in one launch

// hc_part (grid (25, T, S), block 256: the dots of mix i < 24 and the sum of squares i = 24, split s of S) + hc_reduce + hc_finish_w for every row.
// A row's last block to finish its partial (the arrival counter cnt[t], zero between launches: the last block puts it back) sums the S partials of
// the 25 dots as hc_reduce does and runs hc_finish_warp in warp 0, so the mixes of the row land in `mixes` [T][24] as hc_finish_w leaves them.
// cnt: T u32, zero-initialised once.
extern "C" __global__ void hc_part_fin(const float *fn, const float *h, float *part, int hcd, int S, float eps, const float *scale, const float *base,
                                       float hc_eps, int iters, float *mixes, unsigned *cnt) {
  __shared__ float sh[32];
  __shared__ int last;
  const int i = blockIdx.x, t = blockIdx.y, sp = blockIdx.z;
  const int chunk = hcd / S, j0 = sp * chunk;
  const float *x = h + (size_t)t * hcd + j0;
  float acc = 0.f;
  if (i < 24) {
    const float *row = fn + (size_t)i * hcd + j0;
    for (int j = threadIdx.x * 4; j < chunk; j += blockDim.x * 4) {
      float4 xv = *(const float4 *)(x + j), wv = *(const float4 *)(row + j);
      acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
    }
  } else {
    for (int j = threadIdx.x * 4; j < chunk; j += blockDim.x * 4) {
      float4 xv = *(const float4 *)(x + j);
      acc += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
  }
  acc = block_sum(acc, sh);
  if (threadIdx.x == 0) part[((size_t)t * 25 + i) * S + sp] = acc;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + t, 1u) == gridDim.x * gridDim.z - 1;
  __syncthreads();
  if (!last || threadIdx.x >= 32) return;
  __threadfence();
  const int lane = threadIdx.x;
  if (lane == 0) cnt[t] = 0;
  float ss = 0.f;
  for (int s = 0; s < S; s++) ss += __ldcg(part + ((size_t)t * 25 + 24) * S + s);
  const float r = rsqrtf(ss / hcd + eps);
  float a2 = 0.f;
  if (lane < 24)
    for (int s = 0; s < S; s++) a2 += __ldcg(part + ((size_t)t * 25 + lane) * S + s);
  // __fmul_rn: hc_reduce stores a2 * r as a float and hc_finish_w loads it back; a plain multiply here could be contracted into hc_finish_warp's
  // `m * scale + base` as one FMA, which rounds once where the stored product rounded twice
  hc_finish_warp(mixes + (size_t)t * 24, lane < 24 ? __fmul_rn(a2, r) : 0.f, lane, scale, base, hc_eps, iters);
}

// Wave 14A: hc_part_fin with HCPF_GROUP = 8 dots a block, grid (ceil(25 / HCPF_GROUP) = 4, T, S), block 256. Group g owns dots
// i = 8 g .. min(8 g + 8, 25) - 1 (the last group owns the sum-of-squares dot 24 alone). A thread reads its slice of h once and applies it
// to its group's dot rows, so a row's h slice is read 4 times in place of 25. Each dot's partial is accumulated in hc_part_fin's order (the
// same j loop and the same float4 expression) and reduced by the same block_sum tree, so `part` and `mixes` are hc_part_fin's bits and the
// last block's finish is hc_part_fin's. `cnt` counts this launch's blocks (gridDim.x * gridDim.z).
#define HCPF_GROUP 8
extern "C" __global__ void hc_part_fin14a(const float *fn, const float *h, float *part, int hcd, int S, float eps, const float *scale, const float *base,
                                          float hc_eps, int iters, float *mixes, unsigned *cnt) {
  __shared__ float sh[32];
  __shared__ int last;
  const int i0 = blockIdx.x * HCPF_GROUP, t = blockIdx.y, sp = blockIdx.z;
  const int chunk = hcd / S, j0 = sp * chunk;
  const float *x = h + (size_t)t * hcd + j0;
  const int ni = min(HCPF_GROUP, 25 - i0);
  float acc[HCPF_GROUP];
#pragma unroll
  for (int q = 0; q < HCPF_GROUP; q++) acc[q] = 0.f;
  for (int j = threadIdx.x * 4; j < chunk; j += blockDim.x * 4) {
    const float4 xv = *(const float4 *)(x + j);
#pragma unroll
    for (int q = 0; q < HCPF_GROUP; q++) {
      if (q < ni) {
        const int i = i0 + q;
        if (i < 24) {
          const float4 wv = *(const float4 *)(fn + (size_t)i * hcd + j0 + j);
          acc[q] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        } else {
          acc[q] += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
      }
    }
  }
#pragma unroll
  for (int q = 0; q < HCPF_GROUP; q++) {
    if (q < ni) {
      const float a = block_sum(acc[q], sh);
      if (threadIdx.x == 0) part[((size_t)t * 25 + i0 + q) * S + sp] = a;
    }
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(cnt + t, 1u) == gridDim.x * gridDim.z - 1;
  __syncthreads();
  if (!last || threadIdx.x >= 32) return;
  __threadfence();
  const int lane = threadIdx.x;
  if (lane == 0) cnt[t] = 0;
  float ss = 0.f;
  for (int s = 0; s < S; s++) ss += __ldcg(part + ((size_t)t * 25 + 24) * S + s);
  const float r = rsqrtf(ss / hcd + eps);
  float a2 = 0.f;
  if (lane < 24)
    for (int s = 0; s < S; s++) a2 += __ldcg(part + ((size_t)t * 25 + lane) * S + s);
  // __fmul_rn as in hc_part_fin: the product must round once, not contract into hc_finish_warp's FMA
  hc_finish_warp(mixes + (size_t)t * 24, lane < 24 ? __fmul_rn(a2, r) : 0.f, lane, scale, base, hc_eps, iters);
}

// ---------------------------------------------------------------- the end of a layer's MoE half

// combine_experts + (inj_off >= 0) hc_add_post_rows + hc_post for T rows of a batched step: row r = blockIdx.y. a [T][dim] is the shared expert's
// output and ends as the layer's combined output (bf16-rounded); h [T][4][dim] takes the previous layer's deferred CPU experts (y at xch + inj_off, with
// post_prev [r][24] the previous layer's post weights, its mixes + 4) and then the closing hc_post with mixes [T][24]. Per element the three kernels'
// expressions, in their launch order. grid (ceil(dim / 256), T), block 256.
extern "C" __global__ void combine_post_rows(float *a, const float *out0, const uint8_t *xch, int dim, int cpu_mask, int n_aux, int cpu2_off, int cpu3_off,
                                             float *h, int inj_off, const float *post_prev, const float *mixes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const size_t r = blockIdx.y, g = r * dim + i;
  float v = a[g] + out0[g];
  if (cpu_mask & 1) v += ((const volatile float *)(xch + XCH_Y_CPU(dim)))[g];
  if (cpu_mask & 2) v += ((const volatile float *)(xch + cpu2_off))[g];
  if (cpu_mask & 4) v += ((const volatile float *)(xch + cpu3_off))[g];
  for (int j = 0; j < n_aux; j++) v += ((const volatile float *)(xch + XCH_Y_AUX(j, dim)))[g];
  float *hr = h + r * 4 * dim;
  if (inj_off >= 0) {
    const float y = ((const float *)(xch + inj_off))[g];
    const float *pr = post_prev + r * 24;
#pragma unroll
    for (int k = 0; k < 4; k++) hr[k * dim + i] = bf16r(hr[k * dim + i] + pr[k] * y);
  }
  const float av = bf16r(v);
  a[g] = av;
  hc_post_elem(hr, i, dim, mixes + r * 24, av);
}

// Wave 16A `comb`: combine_post_rows with four consecutive elements a thread (float4): coalesced 16-byte loads of every
// array, the CPU/aux exchange slots in mapped host memory (XCH_Y_CPU, cpu2_off, cpu3_off, XCH_Y_AUX, inj_off) included
// through `ld.volatile.global.v4.f32` (the scalar kernel's LDG.E.STRONG.SYS visibility, four words a load). Same
// per-element expressions in the same order as combine_post_rows, so the same bits. dim % 4 == 0 and every array
// 16-byte aligned: the host checks and runs combine_post_rows otherwise. Grid (ceil(dim / 4 / blockDim.x), T), block 256.
__device__ __forceinline__ float4 ldv4_f32(const uint8_t *p) {
  float4 v;
  asm volatile("ld.volatile.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
  return v;
}
extern "C" __global__ void combine_post_rows16a(float *a, const float *out0, const uint8_t *xch, int dim, int cpu_mask, int n_aux, int cpu2_off, int cpu3_off,
                                                float *h, int inj_off, const float *post_prev, const float *mixes) {
  const int i4 = blockIdx.x * blockDim.x + threadIdx.x, n4 = dim >> 2;
  if (i4 >= n4) return;
  const int i = i4 << 2;
  const size_t r = blockIdx.y, g = r * dim + i;
  const float4 va = *(const float4 *)(a + g), vo = *(const float4 *)(out0 + g);
  float vx = va.x + vo.x, vy = va.y + vo.y, vz = va.z + vo.z, vw = va.w + vo.w;
  if (cpu_mask & 1) {
    const float4 y = ldv4_f32(xch + XCH_Y_CPU(dim) + g * 4);
    vx += y.x; vy += y.y; vz += y.z; vw += y.w;
  }
  if (cpu_mask & 2) {
    const float4 y = ldv4_f32(xch + (size_t)cpu2_off + g * 4);
    vx += y.x; vy += y.y; vz += y.z; vw += y.w;
  }
  if (cpu_mask & 4) {
    const float4 y = ldv4_f32(xch + (size_t)cpu3_off + g * 4);
    vx += y.x; vy += y.y; vz += y.z; vw += y.w;
  }
  for (int j = 0; j < n_aux; j++) {
    const float4 y = ldv4_f32(xch + XCH_Y_AUX(j, dim) + g * 4);
    vx += y.x; vy += y.y; vz += y.z; vw += y.w;
  }
  float *hr = h + r * 4 * dim;
  float4 r0 = *(const float4 *)(hr + i), r1 = *(const float4 *)(hr + dim + i), r2 = *(const float4 *)(hr + 2 * dim + i), r3 = *(const float4 *)(hr + 3 * dim + i);
  if (inj_off >= 0) {
    const float4 y = *(const float4 *)(xch + (size_t)inj_off + g * 4);
    const float *pr = post_prev + r * 24;
    r0.x = bf16r(r0.x + pr[0] * y.x); r0.y = bf16r(r0.y + pr[0] * y.y); r0.z = bf16r(r0.z + pr[0] * y.z); r0.w = bf16r(r0.w + pr[0] * y.w);
    r1.x = bf16r(r1.x + pr[1] * y.x); r1.y = bf16r(r1.y + pr[1] * y.y); r1.z = bf16r(r1.z + pr[1] * y.z); r1.w = bf16r(r1.w + pr[1] * y.w);
    r2.x = bf16r(r2.x + pr[2] * y.x); r2.y = bf16r(r2.y + pr[2] * y.y); r2.z = bf16r(r2.z + pr[2] * y.z); r2.w = bf16r(r2.w + pr[2] * y.w);
    r3.x = bf16r(r3.x + pr[3] * y.x); r3.y = bf16r(r3.y + pr[3] * y.y); r3.z = bf16r(r3.z + pr[3] * y.z); r3.w = bf16r(r3.w + pr[3] * y.w);
  }
  const float ax = bf16r(vx), ay = bf16r(vy), az = bf16r(vz), aw = bf16r(vw);
  *(float4 *)(a + g) = make_float4(ax, ay, az, aw);
  // the closing hc_post: hc_post_elem's expression for each of the four elements
  const float *m = mixes + r * 24;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    const float m4 = m[4 + k], m8 = m[8 + k], m12 = m[12 + k], m16 = m[16 + k], m20 = m[20 + k];
    float4 o;
    o.x = bf16r(m4 * ax + m8 * r0.x + m12 * r1.x + m16 * r2.x + m20 * r3.x);
    o.y = bf16r(m4 * ay + m8 * r0.y + m12 * r1.y + m16 * r2.y + m20 * r3.y);
    o.z = bf16r(m4 * az + m8 * r0.z + m12 * r1.z + m16 * r2.z + m20 * r3.z);
    o.w = bf16r(m4 * aw + m8 * r0.w + m12 * r1.w + m16 * r2.w + m20 * r3.w);
    *(float4 *)(hr + k * dim + i) = o;
  }
}
