#pragma once
// Turing (SM75) native tensor-core and shared-memory helpers.
// Included first from dsx.cu so expert_fast.cuh, t16.cuh, and attention kernels share it.
// SM80+ continues to use its native cp.async, bf16 mma, and s8 m16n8k32/m16n8k16 paths.
// SM70 (Volta, CUDA 12.9 builds) keeps the dp4a/serial fallbacks under #else.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750 && __CUDA_ARCH__ < 800
#define DSX_TURING 1
#endif

__device__ __forceinline__ uint32_t smem_u32(const void *p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

// ldmatrix is available starting at sm_75 (Turing+).
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], const void *p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}
#endif

#ifdef DSX_TURING
// Turing native INT8 MMA: m8n8k16 s8 -> s32 (4 of these are bit-identical to one sm_80 m16n8k32).
__device__ __forceinline__ void imma8816(int &c0, int &c1, unsigned a, unsigned b) {
  asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
               : "+r"(c0), "+r"(c1)
               : "r"(a), "r"(b));
}

// Turing native FP16 MMA with FP32 accumulation: m16n8k8 f16 -> f32.
// Two of these equal one sm_80 m16n8k16 tile with identical A/B/C fragment layouts.
__device__ __forceinline__ void mma_f16_k8(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  mma_f16_k8(c, a[0], a[1], b0);  // k 0..7
  mma_f16_k8(c, a[2], a[3], b1);  // k 8..15
}
#endif

__device__ __forceinline__ uint32_t pack_f16(float a, float b) {
  __half2 v = __floats2half2_rn(a, b);
  return *(uint32_t *)&v;
}

// Convert 8 packed bf16 values to 8 packed fp16 values, clamping to finite fp16 range [-65504, 65504].
// Exact for |x| in [2^-14, 65504] since bf16's 8-bit significand fits inside fp16's 11-bit significand.
__device__ __forceinline__ uint4 bf16x8_to_f16x8(uint4 v) {
  uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float lo = __uint_as_float(w[i] << 16);
    float hi = __uint_as_float(w[i] & 0xffff0000u);
    lo = fminf(fmaxf(lo, -65504.f), 65504.f);
    hi = fminf(fmaxf(hi, -65504.f), 65504.f);
    __half2 h = __floats2half2_rn(lo, hi);
    w[i] = *(uint32_t *)&h;
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}
