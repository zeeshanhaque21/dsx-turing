// Next-token selection of a batched decode step on the device (gpumodel/batch.rs `decode_batch_step_read`). Included by dsx.cu.
//
// sample_f32_batch: one block of 1024 threads a stream. The stream's row of the head's logits (n floats, rows ld floats apart) is reduced to ONE
// token, so the step downloads 8 bytes a stream in place of the 129K-float vocabulary (517 KB; 4.1 MB at 8 streams, copied and scanned on the host
// every token: 2.4 ms of a B = 8 step, measured by gpu_batch_sample's readback_latency).
//
//  * greedy (draw.active == 0): the argmax, exactly the CPU's `sample::argmax` and `argmax_f32`: the lowest index among equal logits, a NaN never
//    wins, an all-NaN or all -inf row gives 0. Bit for bit the CPU's token.
//  * sampled (draw.active == 1): one categorical draw from the CPU sampler's untruncated distribution (`Sampler::dist` with top_p >= 1): the tokens
//    whose logit is within 30 temperature-scaled units of the maximum, weighed exp((l - max) / T), drawn by inverting the cumulative weight in token
//    order at `uniform * total` (`Sampler::sample`'s walk). The weights are f32 here, the CPU's f64 (the f32 `l - max` and `/ T` already limit them to
//    ~1e-6 there too) and the sums f64, so a draw lands on the CPU's token except within ~1e-6 of a boundary between two tokens' mass: the same
//    distribution, not the same bits. A non-finite maximum or temperature gives the argmax, as the CPU's `dist` returning None does.
//
// out[2 * row] = the token, out[2 * row + 1] = 1 when any logit of the row is not finite (the host's non-finite warning). draws may be 0: every row
// is greedy then. Grid (rows), block 1024. A slice of the row per thread in the sampled pass is contiguous, so the inclusive scan of the masses is
// the walk's order; the arithmetic order inside a slice is the walk's too.

#pragma once

#define SAMPLE_THREADS 1024

// One stream's draw. Mirrors `SampleDraw` in gpumodel/batch.rs (16 bytes).
struct SampleDraw {
  float temperature;  // > 0 and finite when active
  int active;         // 0 = argmax, 1 = draw
  double uniform;     // in [0, 1): the stream's `Sampler::uniform_draw()`
};
static_assert(sizeof(SampleDraw) == 16, "SampleDraw is mirrored by SampleDraw in batch.rs");

extern "C" __global__ void __launch_bounds__(SAMPLE_THREADS) sample_f32_batch(const float *logits, int n, int ld, const SampleDraw *draws, unsigned *out) {
  __shared__ float sv[32];
  __shared__ int si[32];
  __shared__ double base[32];
  __shared__ double s_total;
  __shared__ float s_mx;
  __shared__ int s_arg, s_win, s_last;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, row = blockIdx.x;
  const float *lg = logits + (size_t)row * ld;

  // 1. argmax of the row and the non-finite flag (the loop of argmax_f32)
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  int bad = 0;
  for (int i = tid; i < n; i += SAMPLE_THREADS) {
    float v = lg[i];
    bad |= !isfinite(v);
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
  }
  bad = __syncthreads_or(bad);
  for (int o = 16; o > 0; o >>= 1) {
    float ov = __shfl_xor_sync(0xffffffffu, bv, o);
    int oi = __shfl_xor_sync(0xffffffffu, bi, o);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
  __syncthreads();
  if (wid == 0) {
    bv = sv[lane];  // 32 warps, one per lane
    bi = si[lane];
    for (int o = 16; o > 0; o >>= 1) {
      float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    // the CPU's argmax starts at (0, -inf) and only a greater logit replaces it: a row whose largest non-NaN logit is -inf (or that has none) is token 0
    if (lane == 0) { s_mx = bv; s_arg = (bi == 0x7fffffff || bv == -INFINITY) ? 0 : bi; s_win = SAMPLE_THREADS; s_last = -1; }
  }
  __syncthreads();

  const SampleDraw d = draws ? draws[row] : SampleDraw{0.f, 0, 0.0};
  const float mx = s_mx, inv_t = 1.0f / d.temperature;
  // block-uniform: every thread leaves together. A tiny temperature (1 / T overflows) is the argmax too, as the draw would be.
  if (!d.active || !(d.temperature > 0.f) || !isfinite(d.temperature) || !isfinite(inv_t) || !isfinite(mx)) {
    if (tid == 0) { out[2 * row] = (unsigned)s_arg; out[2 * row + 1] = bad ? 1u : 0u; }
    return;
  }

  // 2. the candidates' mass: thread t owns tokens [t * seg, (t + 1) * seg). __fsub_rn / __fmul_rn keep the CPU's rounding (no fused multiply-add).
  const float th = __fsub_rn(mx, __fmul_rn(30.f, d.temperature));
  const int seg = (n + SAMPLE_THREADS - 1) / SAMPLE_THREADS;
  const int lo = min(n, tid * seg), hi = min(n, lo + seg);
  double mass = 0.0;
  for (int i = lo; i < hi; i++) {
    float l = lg[i];
    if (l >= th) mass += (double)expf(__fmul_rn(__fsub_rn(l, mx), inv_t));
  }
  // inclusive scan of the masses in thread order: shuffles inside a warp, thread 0 across the 32 warps (base[w] = the mass before warp w)
  double p = mass;
  for (int o = 1; o < 32; o <<= 1) {
    double q = __shfl_up_sync(0xffffffffu, p, o);
    if (lane >= o) p += q;
  }
  if (lane == 31) base[wid] = p;
  __syncthreads();
  if (tid == 0) {
    double acc = 0.0;
    for (int w = 0; w < 32; w++) { double t = base[w]; base[w] = acc; acc += t; }
    s_total = acc;
  }
  __syncthreads();

  // 3. the first thread whose cumulative mass passes r holds the draw (r at or past the total, by rounding: the last thread with a candidate)
  const double incl = base[wid] + p, r = d.uniform * s_total;
  if (mass > 0.0) {
    atomicMax(&s_last, tid);
    if (r < incl) atomicMin(&s_win, tid);
  }
  __syncthreads();
  const bool hit = s_win < SAMPLE_THREADS;
  if (tid == (hit ? s_win : s_last)) {
    double rr = hit ? r - (incl - mass) : INFINITY;
    int pick = s_arg;  // the argmax weighs exp(0) = 1: some thread always has a candidate, so this is never returned
    for (int i = lo; i < hi; i++) {
      float l = lg[i];
      if (l >= th) {
        pick = i;
        rr -= (double)expf(__fmul_rn(__fsub_rn(l, mx), inv_t));
        if (rr < 0.0) break;
      }
    }
    out[2 * row] = (unsigned)pick;
    out[2 * row + 1] = bad ? 1u : 0u;
  }
}
