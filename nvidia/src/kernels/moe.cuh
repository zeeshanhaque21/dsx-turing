// Device-driven routed experts: the router's picks (sel/wts in device memory) select which resident experts run,
// through a residency table, so a layer's GPU experts are two launches with no host round trip.
#pragma once

// one resident expert: byte offsets into the store + block types (ggml ids, or 2000 + id when repacked for
// expert_fast.cuh); gate == 0xffff... = not resident here
struct ExpSlot {
  unsigned long long gate, up, down;
  int gu, dn;
};

// partial dot of one row (k weights, ggml type t) with x, lanes stride over blocks; caller warp-reduces
__device__ __forceinline__ float row_dot_lane(int t, const uint8_t *row, const float *x, int k, int lane) {
  float acc = 0.f;
  if (t == 42) {  // Q2_0
    int nb = k / 64;
    for (int b = lane; b < nb; b += 32) {
      const uint8_t *blk = row + b * 18;
      float d = ld_h(blk), s = 0.f;
      const float4 *xp = (const float4 *)(x + b * 64);
#pragma unroll
      for (int m = 0; m < 16; m++) {
        uint8_t q = blk[2 + m];
        float4 v = xp[m];
        s += (float)((q & 3) - 1) * v.x + (float)(((q >> 2) & 3) - 1) * v.y + (float)(((q >> 4) & 3) - 1) * v.z +
             (float)(((q >> 6) & 3) - 1) * v.w;
      }
      acc += d * s;
    }
  } else if (t == 143) {  // PTQ1_0
    const uint32_t p3[5] = {1, 3, 9, 27, 81};
    int nb = k / 128;
    for (int b = lane; b < nb; b += 32) {
      const uint8_t *blk = row + b * 28;
      const float *xb = x + b * 128;
      float d = ld_h(blk + 26), s = 0.f;
#pragma unroll
      for (int m = 0; m < 16; m++)
#pragma unroll
        for (int n = 0; n < 5; n++) s += trit(blk[m], p3[n]) * xb[m + 16 * n];
#pragma unroll
      for (int m = 0; m < 8; m++)
#pragma unroll
        for (int n = 0; n < 5; n++) s += trit(blk[16 + m], p3[n]) * xb[80 + m + 8 * n];
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int n = 0; n < 4; n++) s += trit(blk[24 + h], p3[n]) * xb[120 + h + 2 * n];
      acc += d * s;
    }
  } else if (t == 11) {  // Q3_K, lanes over 16-weight sub-blocks
    int nb = k / 256;
    for (int sb = lane; sb < nb * 16; sb += 32) {
      int b = sb >> 4, s16 = sb & 15;
      const uint8_t *blk = row + b * 110;
      const uint8_t *hm = blk, *qs = blk + 32, *raw = blk + 96;
      float d = ld_h(blk + 108);
      int i4 = s16 & 3, grp = s16 >> 2;
      int a = raw[i4], c = raw[4 + i4], tmp = raw[8 + i4], sc;
      if (grp == 0) sc = (a & 15) | ((tmp & 3) << 4);
      else if (grp == 1) sc = (c & 15) | (((tmp >> 2) & 3) << 4);
      else if (grp == 2) sc = (a >> 4) | (((tmp >> 4) & 3) << 4);
      else sc = (c >> 4) | (((tmp >> 6) & 3) << 4);
      const float *xb = x + b * 256 + 16 * s16;
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 16; i++) {
        int e = 16 * s16 + i, h = e >> 7, j = (e >> 5) & 3, l = e & 31;
        int low = (qs[32 * h + l] >> (2 * j)) & 3, hb = (hm[l] >> (4 * h + j)) & 1;
        s += (float)(low - (hb ? 0 : 4)) * xb[i];
      }
      acc += d * (float)(sc - 32) * s;
    }
  } else if (t == 8) {  // Q8_0
    int nb = k / 32;
    for (int b = lane; b < nb; b += 32) {
      const uint8_t *blk = row + b * 34;
      float d = ld_h(blk), s = 0.f;
#pragma unroll
      for (int j = 0; j < 32; j++) s += (float)(int8_t)blk[2 + j] * x[b * 32 + j];
      acc += d * s;
    }
  }
  return acc;
}

__device__ __forceinline__ int row_bytes(int t, int k) {
  return t == 42 ? k / 64 * 18 : t == 143 ? k / 128 * 28 : t == 11 ? k / 256 * 110 : k / 32 * 34;
}

// h[j][r] = bf16(silu(min(gate_j[r].x, lim)) * clamp(up_j[r].x, -lim, lim) * w_j) for the picks j resident here.
// tab: [layers][E] slots; sel/wts: [K] for this token. grid (ceil(inter/4), K), block 128 (warp per row).
extern "C" __global__ void moe_gu(const ExpSlot *tab, int layer, int E, const int *sel, const float *wts, int K,
                                  const uint8_t *store, const float *x, float *h, int inter, int dim, float lim) {
  int j = blockIdx.y, r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= inter) return;
  ExpSlot s = tab[layer * E + sel[j]];
  if (s.gate == ~0ull) return;
  int rb = row_bytes(s.gu, dim);
  float g = warp_sum(row_dot_lane(s.gu, store + s.gate + (size_t)r * rb, x, dim, lane));
  float u = warp_sum(row_dot_lane(s.gu, store + s.up + (size_t)r * rb, x, dim, lane));
  if (lane == 0) {
    g = fminf(g, lim);
    u = fminf(fmaxf(u, -lim), lim);
    h[(size_t)j * inter + r] = bf16r(g / (1.f + expf(-g)) * u * wts[j]);
  }
}

// out[r] = sum over resident picks j of down_j[r] . h[j]; grid ceil(dim/4), block 128
extern "C" __global__ void moe_down(const ExpSlot *tab, int layer, int E, const int *sel, int K, const uint8_t *store,
                                    const float *h, float *out, int inter, int dim) {
  int r = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (r >= dim) return;
  float acc = 0.f;
  for (int j = 0; j < K; j++) {
    ExpSlot s = tab[layer * E + sel[j]];
    if (s.gate == ~0ull) continue;
    int rb = row_bytes(s.dn, inter);
    acc += row_dot_lane(s.dn, store + s.down + (size_t)r * rb, h + (size_t)j * inter, inter, lane);
  }
  acc = warp_sum(acc);
  if (lane == 0) out[r] = acc;
}

// ---------------------------------------------------------------- verify-pass routing mask (t > 1 only)
// Runs between router_topk and the route consumers on the [t][k] picks (idx = expert ids, wts = their weights, rank order).
//  1. rows >= *len_ptr are cut (len_ptr = verify rows kept, >= 1; null = keep all): after pruning they copy row L - 1, so
//     they add no expert visit and the pass keeps its shape;
//  2. singleton tail pruning (do_prune): a slot of a kept row m >= first_row is dropped when its expert is picked by no other
//     kept row, its rank r >= min_rk (>= 1: rank 0 is never dropped), its weight is below thr * the row's rank-0 weight, and
//     the expert is not GPU-resident (res[e] == 0; res null = every expert is CPU). Experts picked by 2 or more rows stay;
//  3. a row that lost slots is renormalized over its kept slots to route_scale exactly (w' = w * route_scale / sum(kept w));
//     a row that lost none is not written, so it stays bit-identical to the unmasked path. Dropped slots become idx -1, wts 0:
//     every consumer must skip idx < 0 and still count t * k slots;
//  4. union_out[0..=t] (null = skip): union_out[i] = number of distinct CPU-resident experts picked by rows [0, i) after 1-3.
// One block of 128 threads, t <= 8, k <= 8, E <= 512 (the bound router_publish uses).
extern "C" __global__ void verify_route_mask(int *idx, float *wts, int t, int k, int E, float route_scale, const int *len_ptr,
                                             const unsigned char *res, float thr, int min_rk, int first_row, int do_prune,
                                             int *union_out) {
  __shared__ int cnt[512];
  __shared__ unsigned char drop[64];
  __shared__ unsigned int seen[16];
  if (t < 1 || t > 8 || k < 1 || k > 8 || E > 512) __trap();  // uniform: a wiring bug, not a runtime condition
  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += blockDim.x) cnt[e] = 0;
  if (tid < 16) seen[tid] = 0;
  __syncthreads();
  const int L = len_ptr ? min(max(*len_ptr, 1), t) : t;
  const int mrk = max(min_rk, 1);

  // 1. how many kept rows pick each expert
  for (int s = tid; s < L * k; s += blockDim.x) {
    const int e = idx[s];
    if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();

  // 2. singleton CPU tail slots well below the row's best are dropped; shared experts (cnt >= 2) never
  for (int s = tid; s < L * k; s += blockDim.x) {
    const int m = s / k, r = s % k, e = idx[s];
    drop[s] = do_prune && e >= 0 && e < E && m >= first_row && r >= mrk && cnt[e] == 1 && !(res && res[e]) && wts[s] < thr * wts[m * k];
  }
  __syncthreads();

  // 3. renormalize only the rows that lost a slot
  if (tid < L) {
    float sum = 0.f;
    bool any = false;
    for (int r = 0; r < k; r++) {
      const int s = tid * k + r;
      if (drop[s]) any = true;
      else sum += wts[s];
    }
    if (any) {
      const float f = route_scale / fmaxf(sum, 1e-20f);
      for (int r = 0; r < k; r++) {
        const int s = tid * k + r;
        if (drop[s]) {
          idx[s] = -1;
          wts[s] = 0.f;
        } else {
          wts[s] *= f;
        }
      }
    }
  }
  __syncthreads();

  // 4. cut rows copy the FINAL state of row L - 1
  for (int s = tid; s < (t - L) * k; s += blockDim.x) {
    idx[L * k + s] = idx[(L - 1) * k + s % k];
    wts[L * k + s] = wts[(L - 1) * k + s % k];
  }
  __syncthreads();

  // 5. per-prefix CPU-unique expert counts for the verify cost model (t * k <= 64 slots, one thread)
  if (union_out && tid == 0) {
    int u = 0;
    union_out[0] = 0;
    for (int m = 0; m < t; m++) {
      for (int r = 0; r < k; r++) {
        const int e = idx[m * k + r];
        if (e >= 0 && e < E && !(res && res[e]) && !((seen[e >> 5] >> (e & 31)) & 1u)) {
          seen[e >> 5] |= 1u << (e & 31);
          u++;
        }
      }
      union_out[m + 1] = u;
    }
  }
}

// ---------------------------------------------------------------- device-resident verify length (governor's cut)
// One thread: the draft length that maximizes expected accepted tokens per ms, with SpecControl::cut's rule.
//   conf [B] confidence logits of the B drafted positions; p_tab [B][DSP_CONF_BINS] P(position i accepted | prefix accepted)
//   per confidence bin (bin = floor(conf) + BINS / 2, clamped, as spec::accept_p); vcost [B + 2] verify ms by rows (vcost[r] =
//   a pass of r rows; entries 0 and 1 unused here); step_ms = ms of a plain 1-row step, the baseline rate 1 / step_ms.
// len_out = verify ROWS to keep = 1 + drafts kept (>= 1), the unit verify_route_mask's len_ptr takes. Launch grid 1, block 1.
#ifndef DSP_CONF_BINS
#define DSP_CONF_BINS 12  // equals spec::CONF_BINS
#endif
extern "C" __global__ void dsp_cut_len(const float *conf, const float *p_tab, const float *vcost, float step_ms, int B, int *len_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  float reach = 1.f, ex = 1.f, best_r = 1.f / fmaxf(step_ms, 1e-6f);
  int best = 0;
  for (int i = 0; i < B; i++) {
    const int bin = min(max((int)floorf(conf[i]) + DSP_CONF_BINS / 2, 0), DSP_CONF_BINS - 1);
    reach *= p_tab[i * DSP_CONF_BINS + bin];
    ex += reach;
    const float r = ex / fmaxf(vcost[i + 2], 1e-6f);
    if (r > best_r) {
      best_r = r;
      best = i + 1;
    }
  }
  *len_out = best + 1;
}
