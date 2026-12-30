// Muse-Glimmer-1.5-30B FITQ2 text-tower helpers for sm_75 (RTX 2080 Ti).
//
// The weight decode / INT8 GEMV and block-128 Hadamard rotations come from
// fitq2.fatbin (fitq2.cu). This file carries the Muse-specific elementwise,
// embedding, RoPE, KV-cache and attention kernels.
#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>

__device__ __forceinline__ float muse_warp_sum(float v) {
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// Embedding lookup (int8row) + scaleless RMSNorm (eps 1e-5) per token row.
extern "C" __global__ void __launch_bounds__(256)
muse_embed_norm(const uint8_t* __restrict__ q, const __half* __restrict__ scales,
                const int* __restrict__ tokens, float* __restrict__ out,
                int rows, int vocab, int dim, float eps) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  float* y = out + (size_t)r * dim;
  const int tok = tokens[r];
  if (tok < 0 || tok >= vocab) {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) y[i] = 0.0f;
    return;
  }
  const uint8_t* row = q + (size_t)tok * dim;
  const float scale = __half2float(scales[tok]);
  float s = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = ((int)row[i] - 128) * scale;
    s = fmaf(v, v, s);
  }
  s = muse_warp_sum(s);
  __shared__ float sm[8];
  const int lane = (int)threadIdx.x & 31;
  const int warp = (int)threadIdx.x >> 5;
  if (lane == 0) sm[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float t = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
    t = muse_warp_sum(t);
    if (lane == 0) sm[0] = t;
  }
  __syncthreads();
  const float inv = rsqrtf(sm[0] / (float)dim + eps);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    y[i] = ((int)row[i] - 128) * scale * inv;
  }
}

// y = (x / rms(x)) * w * scale_out (+eps). w may be null (scaleless). In-place safe.
extern "C" __global__ void __launch_bounds__(256)
muse_rmsnorm_rows(const float* __restrict__ x, const float* __restrict__ w,
                  float* __restrict__ out, int rows, int dim, float eps, float scale_out) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + (size_t)r * dim;
  float* yr = out + (size_t)r * dim;
  float s = 0.0f;
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xr[i];
    s = fmaf(v, v, s);
  }
  s = muse_warp_sum(s);
  __shared__ float sm[8];
  const int lane = (int)threadIdx.x & 31;
  const int warp = (int)threadIdx.x >> 5;
  if (lane == 0) sm[warp] = s;
  __syncthreads();
  if (warp == 0) {
    float t = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
    t = muse_warp_sum(t);
    if (lane == 0) sm[0] = t;
  }
  __syncthreads();
  const float f = scale_out * rsqrtf(sm[0] / (float)dim + eps);
  if (w != nullptr) {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * f * __ldg(w + i);
  } else {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * f;
  }
}

// NeoX half-split RoPE with precomputed f64->f32 cos/sin tables [rows][head_dim/2].
// Grid: (rows * heads), block 64.
extern "C" __global__ void __launch_bounds__(64)
muse_rope_qk(float* __restrict__ x, const float* __restrict__ cos_tab,
             const float* __restrict__ sin_tab, int rows, int heads, int head_dim) {
  const int idx = blockIdx.x;
  const int r = idx / heads;
  const int h = idx - r * heads;
  if (r >= rows) return;
  const int half = head_dim >> 1;
  const int i = threadIdx.x;
  if (i >= half) return;
  float* base = x + ((size_t)r * heads + h) * head_dim;
  const float c = cos_tab[r * half + i];
  const float s = sin_tab[r * half + i];
  const float x0 = base[i];
  const float x1 = base[i + half];
  base[i] = x0 * c - x1 * s;
  base[i + half] = x1 * c + x0 * s;
}

// Store K/V rows [rows][n_kv*head_dim] (f32) as f16 into [n_kv][slots][head_dim].
// ring=1: slot = pos & (slots-1); ring=0: slot = pos.
extern "C" __global__ void __launch_bounds__(256)
muse_kv_store_rows(const float* __restrict__ k, const float* __restrict__ v,
                   __half* __restrict__ kc, __half* __restrict__ vc,
                   int pos0, int rows, int n_kv, int head_dim, int slots, int ring) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  const int total = n_kv * head_dim;
  const int pos = pos0 + r;
  const int slot = ring ? (pos & (slots - 1)) : pos;
  for (int idx = (int)threadIdx.x; idx < total; idx += (int)blockDim.x) {
    const int kv = idx / head_dim;
    const int d = idx - kv * head_dim;
    const size_t off = ((size_t)kv * slots + slot) * head_dim + d;
    kc[off] = __float2half_rn(k[(size_t)r * total + idx]);
    vc[off] = __float2half_rn(v[(size_t)r * total + idx]);
  }
}

// GQA attention for Muse: 32 q heads, 2 kv heads, head_dim=128.
// Grid: (n_kv * ceil(group/8), rows), block 256 (8 warps, one q head per warp).
// KIND 0 = full causal attention (NoPE), KIND 1 = sliding-window causal (window=2048).
template <int KIND>
__device__ __forceinline__ void
muse_attn_body(const float* __restrict__ q, const __half* __restrict__ kc,
               const __half* __restrict__ vc, float* __restrict__ out,
               int rows, int pos0, int slots, int n_kv, int group,
               int head_dim, float scale) {
  const int r = blockIdx.y;
  if (r >= rows) return;
  const int warps = (int)(blockDim.x >> 5);
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  if (head_dim != 128) return;
  const int blocks_per_kv = (group + warps - 1) / warps;
  const int kv_head = blockIdx.x / blocks_per_kv;
  const int sub = blockIdx.x - kv_head * blocks_per_kv;
  if (kv_head >= n_kv) return;
  const int q_head = kv_head * group + sub * warps + warp;
  if (q_head >= (kv_head + 1) * group) return;
  const int pos = pos0 + r;
  const float* qp = q + ((size_t)r * (n_kv * group) + q_head) * head_dim;
  const int d0 = lane * 4;
  const float q0 = qp[d0 + 0];
  const float q1 = qp[d0 + 1];
  const float q2 = qp[d0 + 2];
  const float q3 = qp[d0 + 3];
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float m = -1e30f, l = 0.0f;
  int j_start = 0;
  if (KIND == 1) {
    j_start = pos - 2047;
    if (j_start < 0) j_start = 0;
  }
  for (int j = j_start; j <= pos; ++j) {
    const int slot = (KIND == 1) ? (j & (slots - 1)) : j;
    const size_t base = ((size_t)kv_head * slots + slot) * head_dim + d0;
    const __half2* kp2 = reinterpret_cast<const __half2*>(kc + base);
    const float2 kf0 = __half22float2(kp2[0]);
    const float2 kf1 = __half22float2(kp2[1]);
    float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
    dot = muse_warp_sum(dot);
    const float logit = dot * scale;
    const float new_m = fmaxf(m, logit);
    const float corr = expf(m - new_m);
    const float p = expf(logit - new_m);
    const __half2* vp2 = reinterpret_cast<const __half2*>(vc + base);
    const float2 vf0 = __half22float2(vp2[0]);
    const float2 vf1 = __half22float2(vp2[1]);
    l = l * corr + p;
    a0 = a0 * corr + p * vf0.x;
    a1 = a1 * corr + p * vf0.y;
    a2 = a2 * corr + p * vf1.x;
    a3 = a3 * corr + p * vf1.y;
    m = new_m;
  }
  const float inv = 1.0f / l;
  float* op = out + ((size_t)r * (n_kv * group) + q_head) * head_dim;
  op[d0 + 0] = a0 * inv;
  op[d0 + 1] = a1 * inv;
  op[d0 + 2] = a2 * inv;
  op[d0 + 3] = a3 * inv;
}

extern "C" __global__ void __launch_bounds__(256)
muse_attn_full_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                      const __half* __restrict__ vc, float* __restrict__ out,
                      int rows, int pos0, int slots, int n_kv, int group,
                      int head_dim, float scale) {
  muse_attn_body<0>(q, kc, vc, out, rows, pos0, slots, n_kv, group, head_dim, scale);
}

extern "C" __global__ void __launch_bounds__(256)
muse_attn_slide_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                       const __half* __restrict__ vc, float* __restrict__ out,
                       int rows, int pos0, int slots, int n_kv, int group,
                       int head_dim, float scale) {
  muse_attn_body<1>(q, kc, vc, out, rows, pos0, slots, n_kv, group, head_dim, scale);
}

extern "C" __global__ void __launch_bounds__(256)
muse_attn_gate(const float* __restrict__ attn, const float* __restrict__ gate,
               float* __restrict__ out, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) out[i] = attn[i] / (1.0f + expf(-gate[i]));
}

extern "C" __global__ void __launch_bounds__(256)
muse_swiglu(const float* __restrict__ gate, const float* __restrict__ up,
            float* __restrict__ out, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
  }
}

extern "C" __global__ void __launch_bounds__(256)
muse_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) dst[i] += src[i];
}

extern "C" __global__ void __launch_bounds__(256)
muse_zero_f32(float* __restrict__ x, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) x[i] = 0.0f;
}

extern "C" __global__ void __launch_bounds__(32)
muse_zero_f64(double* __restrict__ x, int n) {
  const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) x[i] = 0.0;
}

// plain8 LM head: logits[row] = s_row[row] * sum_b scales[b] * dot_i8(q_row[b]-128, a8[b]).
// Grid: ceil(N/4), block 128 (4 warps, each warp computes one output row).
extern "C" __global__ void __launch_bounds__(128)
muse_lmhead_plain8(const uint8_t* __restrict__ q, const float* __restrict__ s_row,
                   const uint32_t* __restrict__ a32, const float* __restrict__ scales,
                   float* __restrict__ logits, int N, int K) {
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int row = (int)blockIdx.x * (int)(blockDim.x >> 5) + warp;
  if (row >= N) return;
  const uint8_t* qrow = q + (size_t)row * (size_t)K;
  float acc = 0.0f;
  const int nkb = K >> 7;
  for (int kb = 0; kb < nkb; ++kb) {
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(qrow + (size_t)kb * 128 + (size_t)lane * 4);
    uint32_t wv = *wp;
    wv ^= 0x80808080u;
    const uint32_t av = __ldg(a32 + (size_t)kb * 32 + lane);
    const int dp = __dp4a((int)wv, (int)av, 0);
    acc += (float)dp * __ldg(scales + kb);
  }
  acc = muse_warp_sum(acc);
  if (lane == 0) logits[row] = acc * __ldg(s_row + row);
}

// ---------------------------------------------------------------------------
// DFlash-2 drafter helpers (plain8 projections, conv, attention, capture)
// ---------------------------------------------------------------------------

// Raw int8row embedding lookup (no RMSNorm): used by the shared target
// embedding for DFlash draft block tokens.
extern "C" __global__ void __launch_bounds__(256)
muse_embed_raw(const uint8_t* __restrict__ q, const __half* __restrict__ scales,
               const int* __restrict__ tokens, float* __restrict__ out,
               int rows, int vocab, int dim) {
  const int r = blockIdx.x;
  if (r >= rows) return;
  float* y = out + (size_t)r * dim;
  const int tok = tokens[r];
  if (tok < 0 || tok >= vocab) {
    for (int i = threadIdx.x; i < dim; i += blockDim.x) y[i] = 0.0f;
    return;
  }
  const uint8_t* row = q + (size_t)tok * dim;
  const float scale = __half2float(scales[tok]);
  for (int i = threadIdx.x; i < dim; i += blockDim.x) {
    y[i] = ((int)row[i] - 128) * scale;
  }
}

// Copy layer hidden states [rows][dim] into the capture buffer laid out as
// [cap_row][n_slots][dim] at token offset cap_off and layer slot `slot`.
extern "C" __global__ void __launch_bounds__(256)
muse_capture_layer(float* __restrict__ cap, const float* __restrict__ x,
                   int rows, int dim, int slot, int n_slots, int cap_off) {
  const int n = rows * dim;
  for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < n;
       idx += (int)(blockDim.x * gridDim.x)) {
    const int r = idx / dim;
    const int c = idx - r * dim;
    cap[((size_t)(cap_off + r) * n_slots + slot) * dim + c] = x[idx];
  }
}

// plain8 projection: out[m][row] = s_row[row] * sum_kb scales[m][kb] *
// dot_i8(u8[row] ^ 0x80, a32[m][kb]).  Activations must be block-128 A8
// quantized as produced by quantize_kernel (rows padded to MT).
// Grid: ceil(N / 8), block 256 (8 warps, one output row per warp, shared A).
#define MUSE_DEF_PLAIN8_GEMM(NAME, MT)                                              \
extern "C" __global__ void __launch_bounds__(256)                                   \
NAME(const uint8_t* __restrict__ q, const float* __restrict__ s_row,                \
     const uint32_t* __restrict__ a32, const float* __restrict__ scales,            \
     float* __restrict__ out, int N, int K, int out_stride) {                       \
  const int lane = (int)(threadIdx.x & 31);                                         \
  const int warp = (int)(threadIdx.x >> 5);                                         \
  const int row = (int)blockIdx.x * 8 + warp;                                       \
  const int num_kb = K >> 7;                                                        \
  __shared__ uint32_t sh_a[MT][32];                                                 \
  __shared__ float sh_s[MT];                                                        \
  float acc[MT];                                                                    \
  _Pragma("unroll")                                                                 \
  for (int m = 0; m < MT; m++) acc[m] = 0.0f;                                       \
  const uint8_t* qrow = q + (size_t)row * (size_t)K;                                \
  for (int kb = 0; kb < num_kb; ++kb) {                                             \
    for (int idx = (int)threadIdx.x; idx < MT * 32; idx += (int)blockDim.x) {       \
      const int m = idx >> 5;                                                       \
      const int l = idx & 31;                                                       \
      sh_a[m][l] = __ldg(a32 + (size_t)m * (size_t)(K >> 2) + (size_t)kb * 32 + l); \
    }                                                                               \
    if ((int)threadIdx.x < MT)                                                      \
      sh_s[threadIdx.x] = __ldg(scales + (size_t)threadIdx.x * (size_t)num_kb + kb);\
    __syncthreads();                                                                \
    if (row < N) {                                                                  \
      uint32_t wv = *reinterpret_cast<const uint32_t*>(                              \
          qrow + (size_t)kb * 128 + (size_t)lane * 4);                              \
      wv ^= 0x80808080u;                                                            \
      _Pragma("unroll")                                                             \
      for (int m = 0; m < MT; m++) {                                                \
        const int dp = __dp4a((int)wv, (int)sh_a[m][lane], 0);                      \
        acc[m] = fmaf((float)dp, sh_s[m], acc[m]);                                  \
      }                                                                             \
    }                                                                               \
    __syncthreads();                                                                \
  }                                                                                 \
  if (row < N) {                                                                    \
    const float sr = __ldg(s_row + row);                                            \
    _Pragma("unroll")                                                               \
    for (int m = 0; m < MT; m++) {                                                  \
      float v = acc[m];                                                             \
      _Pragma("unroll")                                                             \
      for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);    \
      if (lane == 0) out[(size_t)m * (size_t)out_stride + row] = v * sr;           \
    }                                                                               \
  }                                                                                 \
}

MUSE_DEF_PLAIN8_GEMM(muse_plain8_gemm1, 1)
MUSE_DEF_PLAIN8_GEMM(muse_plain8_gemm8, 8)
MUSE_DEF_PLAIN8_GEMM(muse_plain8_gemm16, 16)

// DFlash-2 grouped dynamic depthwise 2-tap convolution across one 16-token
// block. x: [rows][dim], dyn: [rows][2 sides][2 taps][dim/group],
// base: [2 sides][2 taps][dim], out: [rows][dim]. rows == block_size.
extern "C" __global__ void __launch_bounds__(256)
muse_draft_conv(const float* __restrict__ x, const float* __restrict__ dyn,
                const float* __restrict__ base, float* __restrict__ out,
                int rows, int dim, int group, int side) {
  const int total = rows * dim;
  const int num_groups = dim / group;
  for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); idx < total;
       idx += (int)(blockDim.x * gridDim.x)) {
    const int p = idx / dim;
    const int c = idx - p * dim;
    const int g = c / group;
    const float* dp = dyn + (size_t)p * (4 * num_groups) + (size_t)side * 2 * num_groups + g;
    const float f0 = base[(size_t)(side * 2 + 0) * dim + c] + dp[0];
    const float f1 = base[(size_t)(side * 2 + 1) * dim + c] + dp[num_groups];
    float v = f0 * x[idx];
    if (p > 0) v += f1 * x[idx - dim];
    out[idx] = v;
  }
}

// Bidirectional sliding-window GQA attention for one DFlash block.
// Queries q: [rows][n_q][head_dim] at absolute positions pos0..pos0+rows-1.
// Context K/V: f16 [n_kv][slots][head_dim] ring (slot = pos & (slots-1)),
// positions 0..n_ctx-1. Block K/V: f16 [n_kv][rows][head_dim] at offsets
// 0..rows-1 (absolute pos pos0+idx). Every query attends all block keys
// (|i-j| <= window) and context keys with pos <= query_pos and
// query_pos - pos <= window.
__device__ __forceinline__ void muse_draft_attn_key(
    const __half* __restrict__ kp, const __half* __restrict__ vp, int lane,
    float q0, float q1, float q2, float q3, float* m, float* l,
    float* a0, float* a1, float* a2, float* a3) {
  const __half2* hk = reinterpret_cast<const __half2*>(kp + lane * 4);
  const float2 kf0 = __half22float2(hk[0]);
  const float2 kf1 = __half22float2(hk[1]);
  float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
  dot = muse_warp_sum(dot);
  const float new_m = fmaxf(*m, dot);
  const float corr = expf(*m - new_m);
  const float p = expf(dot - new_m);
  const __half2* hv = reinterpret_cast<const __half2*>(vp + lane * 4);
  const float2 vf0 = __half22float2(hv[0]);
  const float2 vf1 = __half22float2(hv[1]);
  *l = (*l) * corr + p;
  *a0 = (*a0) * corr + p * vf0.x;
  *a1 = (*a1) * corr + p * vf0.y;
  *a2 = (*a2) * corr + p * vf1.x;
  *a3 = (*a3) * corr + p * vf1.y;
  *m = new_m;
}

extern "C" __global__ void __launch_bounds__(256)
muse_draft_attn(const float* __restrict__ q, const __half* __restrict__ kc,
                const __half* __restrict__ vc, const __half* __restrict__ kb,
                const __half* __restrict__ vb, float* __restrict__ out,
                int rows, int pos0, int n_ctx, int slots, int n_q, int n_kv,
                int group, int head_dim, int window, float scale) {
  const int row = (int)blockIdx.x;
  const int warp = (int)(threadIdx.x >> 5);
  const int lane = (int)(threadIdx.x & 31);
  const int q_head = (int)blockIdx.y * 8 + warp;
  if (row >= rows || q_head >= n_q || head_dim != 128) return;
  const int kv_head = q_head / group;
  const int pos = pos0 + row;
  const float* qp = q + ((size_t)row * n_q + q_head) * head_dim;
  const int d0 = lane * 4;
  const float q0 = qp[d0 + 0];
  const float q1 = qp[d0 + 1];
  const float q2 = qp[d0 + 2];
  const float q3 = qp[d0 + 3];
  float m = -1e30f, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int j_start = pos - window;
  if (j_start < 0) j_start = 0;
  for (int j = j_start; j < n_ctx; ++j) {
    const int slot = j & (slots - 1);
    const size_t base = ((size_t)kv_head * slots + slot) * head_dim + d0;
    muse_draft_attn_key(kc + base, vc + base, lane, q0 * scale, q1 * scale,
                        q2 * scale, q3 * scale, &m, &l, &a0, &a1, &a2, &a3);
  }
  for (int jb = 0; jb < rows; ++jb) {
    const size_t base = ((size_t)kv_head * rows + jb) * head_dim + d0;
    muse_draft_attn_key(kb + base, vb + base, lane, q0 * scale, q1 * scale,
                        q2 * scale, q3 * scale, &m, &l, &a0, &a1, &a2, &a3);
  }
  const float inv = 1.0f / l;
  float* op = out + ((size_t)row * n_q + q_head) * head_dim;
  op[d0 + 0] = a0 * inv;
  op[d0 + 1] = a1 * inv;
  op[d0 + 2] = a2 * inv;
  op[d0 + 3] = a3 * inv;
}
