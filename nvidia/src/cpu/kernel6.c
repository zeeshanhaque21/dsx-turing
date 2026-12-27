#include "kernel6.h"
#include <immintrin.h>
#include <string.h>
#include <fenv.h>
#include <math.h>
static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };
void repack_tiles(const uint32_t *src, uint8_t *dst, int ntiles, int W){
  for(int t=0;t<ntiles;t++){ const uint32_t *w=src+(size_t)t*W; uint8_t *o=dst+(size_t)t*W*4;
    for(int k=0;k<W;k++){ uint32_t v=w[k]; o[4*k]=(uint8_t)(v>>24); o[4*k+1]=(uint8_t)(v>>16); o[4*k+2]=(uint8_t)(v>>8); o[4*k+3]=(uint8_t)v; } }
}
/* ============ Branchless 32-bit window extraction (L=32 for all 5 codes) ============
 * st = 32 MSB-first bits ending at bit (t+1)*kS_c (mod B).  Combined window:
 * lo = tile+NB-16, hi = tile; entry v = (base + off) & 31, off = b0-(NB-16);
 * v<16 -> lo[v], else hi[v-16].  Mask built by vector arithmetic. */
__attribute__((target("avx2"), always_inline))
static inline __m128i wrap_shuf_base(const __m128i *lo, const __m128i *hi, int off, __m128i base){
  __m128i v = _mm_and_si128(_mm_add_epi8(base, _mm_set1_epi8((int8_t)off)), _mm_set1_epi8(31));
  __m128i islo = _mm_xor_si128(_mm_cmpgt_epi8(v, _mm_set1_epi8(15)), _mm_set1_epi8(-1));
  __m128i mlo = _mm_blendv_epi8(_mm_set1_epi8(-1), v, islo);
  __m128i mhi = _mm_blendv_epi8(_mm_set1_epi8(-1), _mm_sub_epi8(v, _mm_set1_epi8(16)),
                                _mm_xor_si128(islo, _mm_set1_epi8(-1)));
  return _mm_or_si128(_mm_shuffle_epi8(*lo, mlo), _mm_shuffle_epi8(*hi, mhi));
}
__attribute__((target("avx2"), always_inline))
static inline __m128i gather_lsb(const __m128i *lo, const __m128i *hi, int off, __m128i base){
  /* Only lane byte 0 (LSB) is selected; all other bytes suppressed. */
  __m128i v = _mm_and_si128(_mm_add_epi8(base, _mm_set1_epi8((int8_t)off)), _mm_set1_epi8(31));
  __m128i islo = _mm_xor_si128(_mm_cmpgt_epi8(v, _mm_set1_epi8(15)), _mm_set1_epi8(-1));
  __m128i keep = _mm_setr_epi8(-1,0,0,0, -1,0,0,0, -1,0,0,0, -1,0,0,0);
  __m128i sel_lo = _mm_and_si128(islo, keep);
  __m128i sel_hi = _mm_and_si128(_mm_xor_si128(islo, _mm_set1_epi8(-1)), keep);
  __m128i mlo = _mm_blendv_epi8(_mm_set1_epi8(-1), v, sel_lo);
  __m128i mhi = _mm_blendv_epi8(_mm_set1_epi8(-1), _mm_sub_epi8(v, _mm_set1_epi8(16)), sel_hi);
  return _mm_or_si128(_mm_shuffle_epi8(*lo, mlo), _mm_shuffle_epi8(*hi, mhi));
}
/* kS_c=8: window = 4 bytes ending at byte t. b0 = first byte of step 8u. */
__attribute__((target("avx2"), always_inline))
static inline __m256i extract32_k8(const uint8_t *tile, int NB, int b0){
  __m128i lo = _mm_loadu_si128((const __m128i*)(tile + NB - 16));
  __m128i hi = _mm_loadu_si128((const __m128i*)tile);
  const int off = b0 - (NB - 16);
  __m128i base = _mm_setr_epi8(3,2,1,0, 4,3,2,1, 5,4,3,2, 6,5,4,3);
  __m128i g0 = wrap_shuf_base(&lo, &hi, off, base);
  __m128i g1 = wrap_shuf_base(&lo, &hi, off + 4, base);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
}
/* kS_c=12: window = 32 bits ending at bit 12(t+1); start bit p0 = start+12t,
 * start=(12-32) mod B, so s=p0&7 alternates 4 (even j), 0 (odd j) and
 * b0(j) advances by 2 bytes per step. Gather 4 bytes + 5th byte into LSB,
 * then st = (lane>>4) | (b5<<28) for even steps, lane for odd steps. */
__attribute__((target("avx2"), always_inline))
static inline __m256i extract32_k12(const uint8_t *tile, int NB, int b0){
  __m128i lo = _mm_loadu_si128((const __m128i*)(tile + NB - 16));
  __m128i hi = _mm_loadu_si128((const __m128i*)tile);
  const int off = b0 - (NB - 16);
  __m128i g0 = wrap_shuf_base(&lo, &hi, off,
      _mm_setr_epi8(3,2,1,0, 5,4,3,2, 6,5,4,3, 8,7,6,5));
  __m128i g1 = wrap_shuf_base(&lo, &hi, off,
      _mm_setr_epi8(9,8,7,6, 11,10,9,8, 12,11,10,9, 14,13,12,11));
  __m256i lane = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
  __m128i b0v = gather_lsb(&lo, &hi, off,
      _mm_setr_epi8(4,0,0,0, 6,0,0,0, 7,0,0,0, 9,0,0,0));
  __m128i b1v = gather_lsb(&lo, &hi, off,
      _mm_setr_epi8(10,0,0,0, 12,0,0,0, 13,0,0,0, 15,0,0,0));
  __m256i b5 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0v), b1v, 1);
  __m256i even = _mm256_or_si256(_mm256_slli_epi32(lane, 4), _mm256_srli_epi32(b5, 4));
  return _mm256_blend_epi32(even, lane, 0xAA);
}
__attribute__((target("avx2"), always_inline))
static inline __m256i extract32_k8_mid(const uint8_t *tile, int b0){
  __m128i lo = _mm_loadu_si128((const __m128i*)(tile + b0 - 3));
  __m128i hi = _mm_loadu_si128((const __m128i*)(tile + b0 + 5));
  __m128i base = _mm_setr_epi8(6,5,4,3, 7,6,5,4, 8,7,6,5, 9,8,7,6);
  __m128i g0 = wrap_shuf_base(&lo, &hi, 0, base);
  __m128i g1 = wrap_shuf_base(&lo, &hi, 4, base);
  return _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
}
__attribute__((target("avx2"), always_inline))
static inline __m256i extract32_k12_mid(const uint8_t *tile, int b0){
  __m128i lo = _mm_loadu_si128((const __m128i*)(tile + b0 - 3));
  __m128i hi = _mm_loadu_si128((const __m128i*)(tile + b0 + 13));
  __m128i g0 = wrap_shuf_base(&lo, &hi, 0, _mm_setr_epi8(6,5,4,3, 8,7,6,5, 9,8,7,6, 11,10,9,8));
  __m128i g1 = wrap_shuf_base(&lo, &hi, 0, _mm_setr_epi8(12,11,10,9, 14,13,12,11, 15,14,13,12, 17,16,15,14));
  __m128i b0v = gather_lsb(&lo, &hi, 0, _mm_setr_epi8(7,0,0,0, 9,0,0,0, 10,0,0,0, 12,0,0,0));
  __m128i b1v = gather_lsb(&lo, &hi, 0, _mm_setr_epi8(13,0,0,0, 15,0,0,0, 16,0,0,0, 18,0,0,0));
  __m256i lane = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
  __m256i b5 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0v), b1v, 1);
  __m256i even = _mm256_or_si256(_mm256_slli_epi32(lane, 4), _mm256_srli_epi32(b5, 4));
  return _mm256_blend_epi32(even, lane, 0xAA);
}
/* ============ Per-code unit decoders (rows[r] = 16 q bytes for output row r) ============ */
#define PACK_ROW(T,Q0,Q1,Q2,Q3,OUT) do { \
  __m128i SEL_ = _mm_setr_epi8(0,1,2,3,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1); \
  OUT = _mm_or_si128( \
      _mm_or_si128(_mm_shuffle_epi8(_mm_shuffle_epi32((Q0), 85*(T)), SEL_), \
                   _mm_slli_si128(_mm_shuffle_epi8(_mm_shuffle_epi32((Q1), 85*(T)), SEL_), 4)), \
      _mm_or_si128(_mm_slli_si128(_mm_shuffle_epi8(_mm_shuffle_epi32((Q2), 85*(T)), SEL_), 8), \
                   _mm_slli_si128(_mm_shuffle_epi8(_mm_shuffle_epi32((Q3), 85*(T)), SEL_), 12))); \
} while(0)
__attribute__((target("avx2"), always_inline))
static inline void dec_fq1(const uint8_t *tile, int u, __m256i k0v, __m128i rows[4]){
  __m256i st = extract32_k8(tile, 32, (8*u + 29) % 32);
  __m256i A = _mm256_mullo_epi32(st, k0v);
  __m256i cw0 = _mm256_and_si256(A, _mm256_set1_epi32(0x0F0F0F0F));
  __m256i cw1 = _mm256_and_si256(_mm256_srli_epi32(A, 4), _mm256_set1_epi32(0x0F0F0F0F));
  __m256i lo32 = _mm256_unpacklo_epi32(cw0, cw1), hi32 = _mm256_unpackhi_epi32(cw0, cw1);
  rows[0]=_mm256_castsi256_si128(lo32); rows[2]=_mm256_extracti128_si256(lo32,1);
  rows[1]=_mm256_castsi256_si128(hi32); rows[3]=_mm256_extracti128_si256(hi32,1);
}
__attribute__((target("avx2"), always_inline))
static inline void dec_fq1p5(const uint8_t *tile, int u, __m256i k0v, __m256i k1v, __m128i rows[4]){
  int b0fq15 = ((364 + 96*u) >> 3) % 48; __m256i st = (b0fq15 + 4 >= 48) ? extract32_k12(tile, 48, b0fq15) : extract32_k12_mid(tile, b0fq15);
  __m256i A = _mm256_mullo_epi32(st, k0v);
  __m256i Bw = _mm256_mullo_epi32(st, k1v);
  __m256i mask=_mm256_set1_epi32(0x0F0F0F0F), f15=_mm256_set1_epi32(15);
  __m256i cw0 = _mm256_sub_epi32(A,  _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(A,4),mask), f15));
  __m256i cw1 = _mm256_sub_epi32(Bw, _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(Bw,4),mask), f15));
  __m256i lo32 = _mm256_unpacklo_epi32(cw0, cw1), hi32 = _mm256_unpackhi_epi32(cw0, cw1);
  rows[0]=_mm256_castsi256_si128(lo32); rows[2]=_mm256_extracti128_si256(lo32,1);
  rows[1]=_mm256_castsi256_si128(hi32); rows[3]=_mm256_extracti128_si256(hi32,1);
}
__attribute__((target("avx2"), always_inline))
static inline void dec_fq2(const uint8_t *tile, int u, __m256i k0v, __m256i k1v, __m128i rows[2]){
  int b0fq2 = (8*u + 61) % 64; __m256i st = (b0fq2 + 7 >= 64) ? extract32_k8(tile, 64, b0fq2) : extract32_k8_mid(tile, b0fq2);
  __m256i A = _mm256_mullo_epi32(st, k0v);
  __m256i Bw = _mm256_mullo_epi32(st, k1v);
  __m256i mask=_mm256_set1_epi32(0x0F0F0F0F), f15=_mm256_set1_epi32(15);
  __m256i cw = _mm256_add_epi32(
      _mm256_sub_epi32(A, _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(A,4),mask), f15)),
      _mm256_and_si256(Bw, mask));
  rows[0]=_mm256_castsi256_si128(cw); rows[1]=_mm256_extracti128_si256(cw,1);
}

#include "extractors.inc"
/* ---- New MM260 decoders ---- */
__attribute__((target("avx2"), always_inline))
static inline void dec_fq1p25(const uint8_t *tile, int u, __m256i k0v, __m256i k1v, __m128i rows[4]){
  int b0 = (10*u + 37) % 40;
  __m256i st = extract_fq1p25(tile, b0);
  __m256i A = _mm256_mullo_epi32(st, k0v), Bw = _mm256_mullo_epi32(st, k1v);
  __m256i mask=_mm256_set1_epi32(0x0F0F0F0F), f15=_mm256_set1_epi32(15);
  __m256i cw0 = _mm256_sub_epi32(A,  _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(A,4),mask), f15));
  __m256i cw1 = _mm256_sub_epi32(Bw, _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(Bw,4),mask), f15));
  __m256i lo32 = _mm256_unpacklo_epi32(cw0, cw1), hi32 = _mm256_unpackhi_epi32(cw0, cw1);
  rows[0]=_mm256_castsi256_si128(lo32); rows[2]=_mm256_extracti128_si256(lo32,1);
  rows[1]=_mm256_castsi256_si128(hi32); rows[3]=_mm256_extracti128_si256(hi32,1);
}
__attribute__((target("avx2"), always_inline))
static inline void dec_fq1p75(const uint8_t *tile, int u, __m256i k0v, __m256i k1v, __m128i rows[2]){
  (void)k1v; /* V=4: nq=1, only A */
  int b0 = (7*u + 52) % 56;
  __m256i st = extract_fq1p75(tile, b0);
  __m256i A = _mm256_mullo_epi32(st, k0v);
  __m256i mask=_mm256_set1_epi32(0x0F0F0F0F), f15=_mm256_set1_epi32(15);
  __m256i cw = _mm256_sub_epi32(A, _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(A,4),mask), f15));
  rows[0]=_mm256_castsi256_si128(cw); rows[1]=_mm256_extracti128_si256(cw,1);
}
__attribute__((target("avx2"), always_inline))
static inline void dec_fq3(const uint8_t *tile, int u, __m256i k0v, __m256i k1v, __m128i rows[2]){
  (void)k1v; /* V=4: nq=1, only A */
  int b0 = (8*u + 61) % 64;
  __m256i st = extract_fq3(tile, b0);
  __m256i A = _mm256_mullo_epi32(st, k0v);
  __m256i mask=_mm256_set1_epi32(0x0F0F0F0F), f15=_mm256_set1_epi32(15);
  __m256i cw = _mm256_sub_epi32(A, _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(A,4),mask), f15));
  /* fine: W_c=16 words -> byte 64+4u; step 8u+r fine epi32 = (pw>>r)&0x01010101 */
  __m128i fw = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)(tile + 64 + 4*u)), _mm_setr_epi8(3,2,1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
  __m128i m01 = _mm_set1_epi32(0x01010101);
  __m128i fv0 = _mm_setr_epi32(
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw,0), m01)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw,1), m01)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw,2), m01)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw,3), m01)));
  __m128i fv1 = _mm_setr_epi32(
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw,4), m01)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw,5), m01)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw,6), m01)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw,7), m01)));
  __m128i d8 = _mm_set1_epi32(8);
  rows[0] = _mm_add_epi32(_mm256_castsi256_si128(cw), _mm_mullo_epi32(fv0, d8));
  rows[1] = _mm_add_epi32(_mm256_extracti128_si256(cw,1), _mm_mullo_epi32(fv1, d8));
}
__attribute__((target("avx2"), always_inline))
static inline void dec_fq3p5(const uint8_t *tile, int u, __m256i k0v, __m256i k1v, __m128i rows[2]){
  (void)k1v; /* V=4: nq=1, only A */
  int b0 = (6*u + 45) % 48;
  __m256i st = extract_fq3p5(tile, b0);
  __m256i A = _mm256_mullo_epi32(st, k0v);
  __m256i mask=_mm256_set1_epi32(0x0F0F0F0F), f15=_mm256_set1_epi32(15);
  __m256i cw = _mm256_sub_epi32(A, _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(A,4),mask), f15));
  /* fine: W_c=12 words -> pw[2u] at byte 48+8u, pw[2u+1] at 52+8u;
   * step 4g+s fine epi32 = (pw>>2s)&0x03030303 */
  __m128i fw0 = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)(tile + 48 + 8*u)), _mm_setr_epi8(3,2,1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
  __m128i fw1 = _mm_shuffle_epi8(_mm_loadl_epi64((const __m128i*)(tile + 52 + 8*u)), _mm_setr_epi8(3,2,1,0,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1));
  __m128i m03 = _mm_set1_epi32(0x03030303);
  __m128i fv0 = _mm_setr_epi32(
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw0,0), m03)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw0,2), m03)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw0,4), m03)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw0,6), m03)));
  __m128i fv1 = _mm_setr_epi32(
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw1,0), m03)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw1,2), m03)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw1,4), m03)),
      _mm_cvtsi128_si32(_mm_and_si128(_mm_srli_epi32(fw1,6), m03)));
  __m128i d4 = _mm_set1_epi32(4);
  rows[0] = _mm_add_epi32(_mm256_castsi256_si128(cw), _mm_mullo_epi32(fv0, d4));
  rows[1] = _mm_add_epi32(_mm256_extracti128_si256(cw,1), _mm_mullo_epi32(fv1, d4));
}
__attribute__((target("avx2"), always_inline))
static inline void dec_fq2p5(const uint8_t *tile, int u, __m256i k0v, __m256i k1v, __m128i rows[2]){
  int b0 = (10*u + 77) % 80;
  __m256i st = extract_fq2p5(tile, b0);
  __m256i A = _mm256_mullo_epi32(st, k0v), Bw = _mm256_mullo_epi32(st, k1v);
  __m256i mask=_mm256_set1_epi32(0x0F0F0F0F), f15=_mm256_set1_epi32(15);
  __m256i cw = _mm256_add_epi32(
      _mm256_sub_epi32(A, _mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32(A,4),mask), f15)),
      _mm256_and_si256(Bw, mask));
  rows[0]=_mm256_castsi256_si128(cw); rows[1]=_mm256_extracti128_si256(cw,1);
}
__attribute__((target("avx2"), always_inline))
static inline void dec_fq0p5(const uint8_t *tile, int u, __m256i k0_256, __m128i rows[8]){
  __m256i st = extract32_k8(tile, 16, (8*u + 13) % 16);
  __m128i k0v = _mm256_castsi256_si128(k0_256);
  __m128i m3030 = _mm_set1_epi32(0x03030303);
  for(int sub=0; sub<2; sub++){
    __m128i st4 = (sub==0) ? _mm256_castsi256_si128(st) : _mm256_extracti128_si256(st,1);
    __m128i A = _mm_mullo_epi32(st4, k0v);
    __m128i q0=_mm_and_si128(_mm_srli_epi32(A,0), m3030);
    __m128i q1=_mm_and_si128(_mm_srli_epi32(A,2), m3030);
    __m128i q2=_mm_and_si128(_mm_srli_epi32(A,4), m3030);
    __m128i q3=_mm_and_si128(_mm_srli_epi32(A,6), m3030);
    PACK_ROW(0,q0,q1,q2,q3, rows[4*sub+0]); PACK_ROW(1,q0,q1,q2,q3, rows[4*sub+1]);
    PACK_ROW(2,q0,q1,q2,q3, rows[4*sub+2]); PACK_ROW(3,q0,q1,q2,q3, rows[4*sub+3]);
  }
}
__attribute__((target("avx2"), always_inline))
static inline void dec_fq0p75(const uint8_t *tile, int u, __m256i k0_256, __m128i rows[8]){
  int b0fq075 = ((172 + 96*u) >> 3) % 24; __m256i st = (b0fq075 + 4 >= 24) ? extract32_k12(tile, 24, b0fq075) : extract32_k12_mid(tile, b0fq075);
  __m128i k0v = _mm256_castsi256_si128(k0_256);
  __m128i m3030 = _mm_set1_epi32(0x03030303), m5555 = _mm_set1_epi32((int)0x55555555u);
  for(int sub=0; sub<2; sub++){
    __m128i st4 = (sub==0) ? _mm256_castsi256_si128(st) : _mm256_extracti128_si256(st,1);
    __m128i A = _mm_mullo_epi32(st4, k0v);
    __m128i S = _mm_sub_epi32(A, _mm_and_si128(_mm_srli_epi32(A,1), m5555));
    __m128i q0=_mm_and_si128(_mm_srli_epi32(S,0), m3030);
    __m128i q1=_mm_and_si128(_mm_srli_epi32(S,2), m3030);
    __m128i q2=_mm_and_si128(_mm_srli_epi32(S,4), m3030);
    __m128i q3=_mm_and_si128(_mm_srli_epi32(S,6), m3030);
    PACK_ROW(0,q0,q1,q2,q3, rows[4*sub+0]); PACK_ROW(1,q0,q1,q2,q3, rows[4*sub+1]);
    PACK_ROW(2,q0,q1,q2,q3, rows[4*sub+2]); PACK_ROW(3,q0,q1,q2,q3, rows[4*sub+3]);
  }
}
__attribute__((target("avx2"), always_inline))
static inline __m256i dot_pair(__m128i r0, __m128i r1, __m256i av, __m256i ones){
  __m256i qp = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
  return _mm256_madd_epi16(_mm256_maddubs_epi16(qp, av), ones);
}
__attribute__((target("avx2"), always_inline))
static inline int32_t hsum4(__m128i v){ v=_mm_hadd_epi32(v,v); v=_mm_hadd_epi32(v,v); return _mm_cvtsi128_si32(v); }
__attribute__((target("avx2"), always_inline))
static inline __m256i K0V256(void){ return _mm256_setr_epi32((int)K0[0],(int)K0[1],(int)K0[2],(int)K0[3],(int)K0[0],(int)K0[1],(int)K0[2],(int)K0[3]); }
__attribute__((target("avx2"), always_inline))
static inline __m256i K1V256(void){ return _mm256_setr_epi32((int)K1[0],(int)K1[1],(int)K1[2],(int)K1[3],(int)K1[0],(int)K1[1],(int)K1[2],(int)K1[3]); }
__attribute__((target("avx2"), always_inline))
static inline void epi1(const K6Matrix *m, const float *ascale, const int32_t *asum, float *y,
                        int nt, int b, int mm, __m256i *acc, int rp_begin){
  const fq2_code *c = m->code; const int r0 = nt*16;
  const float unit = u32_to_f32(c->unit_u32);
  const float fs = ascale[(size_t)mm*(m->K/128)+b]; const int32_t sa = asum[(size_t)mm*(m->K/128)+b];
  for(int rp=0; rp<8; rp++){
    int32_t s0 = hsum4(_mm256_castsi256_si128(acc[rp_begin+rp])), s1 = hsum4(_mm256_extracti128_si256(acc[rp_begin+rp],1));
    y[(size_t)mm*m->N + r0+2*rp]   += m->s_row[r0+2*rp]   * unit * fs * ((float)s0 - c->centre*(float)sa);
    y[(size_t)mm*m->N + r0+2*rp+1] += m->s_row[r0+2*rp+1] * unit * fs * ((float)s1 - c->centre*(float)sa);
  }
}
/* ============ Block processing: 8 K-tiles (128 K), one 16-row unit ============ */
/* Phase 5 M=1 block: GROUP units share GROUP*(NROW/2)=4 independent
 * int32 accumulators. part[g] is written once per 128-block (after all
 * 8 k-tiles), so the maddwd->vpaddd merge is deferred to the end of
 * the block and the vpaddd chain is only 8 deep per group, with 4
 * independent chains in parallel. Noinline: acc/part stay in YMM regs
 * (Phase 4 inlined all block fns into one giant function and spilled
 * every accumulator to the stack). */
#ifdef K6_PREFETCH_NTA
#define K6_PF(addr) _mm_prefetch((const char*)(addr), _MM_HINT_NTA)
#else
#ifndef K6_PFDIST
#define K6_PFDIST 1
#endif
#define K6_PF(addr) _mm_prefetch((const char*)(addr), _MM_HINT_T0)
#endif
#define PB_M1(NAME, DECALL, NROW, UNITS, GROUP) \
__attribute__((target("avx2"), noinline)) static void NAME(const K6Matrix *m, int nt, int b, const int8_t *a, const float *ascale, const int32_t *asum, float *y){ \
  const fq2_code *c = m->code; const int NB = c->W*4, ntn = m->N/16; \
  __m256i k0v = K0V256(), k1v = K1V256(); (void)k1v; const __m256i ones = _mm256_set1_epi16(1); \
  __m256i part[8]; \
  for(int g=0; g<UNITS/GROUP; g++){ \
    __m256i acc[GROUP*(NROW/2)]; for(int i=0;i<GROUP*(NROW/2);i++) acc[i] = _mm256_setzero_si256(); \
    for(int kt = b*8; kt < b*8+8; kt++){ \
      const uint8_t *tile = m->tiles + ((size_t)kt*ntn+nt)*NB; \
      if(kt+K6_PFDIST < b*8+8) K6_PF(tile+K6_PFDIST*NB); \
      __m256i av = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(a + (size_t)kt*16))); \
      _Pragma("GCC unroll 2") \
      for(int u_in_group=0; u_in_group<GROUP; u_in_group++){ int u = g*GROUP+u_in_group; __m128i rows[NROW]; DECALL; \
        for(int pr=0; pr<NROW/2; pr++) acc[u_in_group*(NROW/2)+pr] = _mm256_add_epi32(acc[u_in_group*(NROW/2)+pr], dot_pair(rows[2*pr], rows[2*pr+1], av, ones)); } \
    } \
    for(int i=0;i<GROUP*(NROW/2);i++) part[g*GROUP*(NROW/2)+i] = acc[i]; \
  } \
  epi1(m, ascale, asum, y, nt, b, 0, part, 0); \
}
#define PB_M(NAME, DECALL, NROW, UNITS, GROUP) \
__attribute__((target("avx2"), noinline)) static void NAME(const K6Matrix *m, int nt, int b, int M, const int8_t *a, const float *ascale, const int32_t *asum, float *y){ \
  const fq2_code *c = m->code; const int NB = c->W*4, ntn = m->N/16; \
  __m256i k0v = K0V256(), k1v = K1V256(); (void)k1v; const __m256i ones = _mm256_set1_epi16(1); \
  __m256i part[8][8]; \
  for(int g=0; g<UNITS/GROUP; g++){ \
    __m256i acc[8][GROUP*(NROW/2)]; for(int mm=0;mm<M;mm++) for(int i=0;i<GROUP*(NROW/2);i++) acc[mm][i] = _mm256_setzero_si256(); \
    for(int kt = b*8; kt < b*8+8; kt++){ \
      const uint8_t *tile = m->tiles + ((size_t)kt*ntn+nt)*NB; \
      if(kt+K6_PFDIST < b*8+8) K6_PF(tile+K6_PFDIST*NB); \
      __m256i av[8]; \
      for(int mm=0; mm<M; mm++) av[mm] = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(a + (size_t)mm*m->K + (size_t)kt*16))); \
      for(int u_in_group=0; u_in_group<GROUP; u_in_group++){ int u = g*GROUP+u_in_group; __m128i rows[NROW]; DECALL; \
        for(int pr=0; pr<NROW/2; pr++){ \
          __m256i qp = _mm256_inserti128_si256(_mm256_castsi128_si256(rows[2*pr]), rows[2*pr+1], 1); \
          for(int mm=0; mm<M; mm++) acc[mm][u_in_group*(NROW/2)+pr] = _mm256_add_epi32(acc[mm][u_in_group*(NROW/2)+pr], _mm256_madd_epi16(_mm256_maddubs_epi16(qp, av[mm]), ones)); } \
      } \
    } \
    for(int mm=0;mm<M;mm++) for(int i=0;i<GROUP*(NROW/2);i++) part[mm][g*GROUP*(NROW/2)+i] = acc[mm][i]; \
  } \
  for(int mm=0; mm<M; mm++) epi1(m, ascale, asum, y, nt, b, mm, part[mm], 0); \
}
PB_M1(pb_fq1_1, dec_fq1(tile, u, k0v, rows), 4, 4, 1)
PB_M1(pb_fq1p5_1, dec_fq1p5(tile, u, k0v, k1v, rows), 4, 4, 2)
PB_M1(pb_fq2_1, dec_fq2(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M1(pb_fq1p25_1, dec_fq1p25(tile, u, k0v, k1v, rows), 4, 4, 1)
PB_M1(pb_fq1p75_1, dec_fq1p75(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M1(pb_fq2p5_1, dec_fq2p5(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M1(pb_fq3_1, dec_fq3(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M1(pb_fq3p5_1, dec_fq3p5(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M1(pb_fq0p5_1, dec_fq0p5(tile, u, k0v, rows), 8, 2, 1)
PB_M1(pb_fq0p75_1, dec_fq0p75(tile, u, k0v, rows), 8, 2, 1)
PB_M(pb_fq1_m, dec_fq1(tile, u, k0v, rows), 4, 4, 1)
PB_M(pb_fq1p5_m, dec_fq1p5(tile, u, k0v, k1v, rows), 4, 4, 2)
PB_M(pb_fq2_m, dec_fq2(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M(pb_fq1p25_m, dec_fq1p25(tile, u, k0v, k1v, rows), 4, 4, 1)
PB_M(pb_fq1p75_m, dec_fq1p75(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M(pb_fq2p5_m, dec_fq2p5(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M(pb_fq3_m, dec_fq3(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M(pb_fq3p5_m, dec_fq3p5(tile, u, k0v, k1v, rows), 2, 8, 1)
PB_M(pb_fq0p5_m, dec_fq0p5(tile, u, k0v, rows), 8, 2, 1)
PB_M(pb_fq0p75_m, dec_fq0p75(tile, u, k0v, rows), 8, 2, 1)
__attribute__((target("avx2"))) void matvec_k6_range(const K6Matrix *m, const int8_t *a, const float *ascale, const int32_t *asum, float *y, int M, int nt_begin, int nt_end){
  const char *nm = m->code->name; int kind;
  if(!strcmp(nm,"fq1")) kind=0; else if(!strcmp(nm,"fq1p5")) kind=1; else if(!strcmp(nm,"fq2")) kind=2;
  else if(!strcmp(nm,"fq0p5")) kind=3; else if(!strcmp(nm,"fq0p75")) kind=4;
  else if(!strcmp(nm,"fq1p25")) kind=5; else if(!strcmp(nm,"fq1p75")) kind=6; else if(!strcmp(nm,"fq2p5")) kind=7;
  else if(!strcmp(nm,"fq3")) kind=8; else kind=9;
  for(int nt = nt_begin; nt < nt_end; nt++)
    for(int b = 0; b < m->K/128; b++){
      if(M == 1){
        if(kind==0) pb_fq1_1(m,nt,b,a,ascale,asum,y);
        else if(kind==1) pb_fq1p5_1(m,nt,b,a,ascale,asum,y);
        else if(kind==2) pb_fq2_1(m,nt,b,a,ascale,asum,y);
        else if(kind==3) pb_fq0p5_1(m,nt,b,a,ascale,asum,y);
        else if(kind==4) pb_fq0p75_1(m,nt,b,a,ascale,asum,y);
        else if(kind==5) pb_fq1p25_1(m,nt,b,a,ascale,asum,y);
        else if(kind==6) pb_fq1p75_1(m,nt,b,a,ascale,asum,y);
        else if(kind==7) pb_fq2p5_1(m,nt,b,a,ascale,asum,y);
        else if(kind==8) pb_fq3_1(m,nt,b,a,ascale,asum,y);
        else pb_fq3p5_1(m,nt,b,a,ascale,asum,y);
      } else {
        if(kind==0) pb_fq1_m(m,nt,b,M,a,ascale,asum,y);
        else if(kind==1) pb_fq1p5_m(m,nt,b,M,a,ascale,asum,y);
        else if(kind==2) pb_fq2_m(m,nt,b,M,a,ascale,asum,y);
        else if(kind==3) pb_fq0p5_m(m,nt,b,M,a,ascale,asum,y);
        else if(kind==4) pb_fq0p75_m(m,nt,b,M,a,ascale,asum,y);
        else if(kind==5) pb_fq1p25_m(m,nt,b,M,a,ascale,asum,y);
        else if(kind==6) pb_fq1p75_m(m,nt,b,M,a,ascale,asum,y);
        else if(kind==7) pb_fq2p5_m(m,nt,b,M,a,ascale,asum,y);
        else if(kind==8) pb_fq3_m(m,nt,b,M,a,ascale,asum,y);
        else pb_fq3p5_m(m,nt,b,M,a,ascale,asum,y);
      }
    }
}
/* Decode-only API (test harness): uses the same per-code decoders, stores rows
 * directly in the (p>>4)*16+(p&15) layout. */
__attribute__((target("avx2"))) void decode_tile_repacked(const fq2_code *c, const uint8_t *tile, uint8_t q16[256]){
  const char *nm = c->name; __m256i k0v = K0V256(), k1v = K1V256();
  if(!strcmp(nm,"fq1")){
    for(int u=0;u<4;u++){ __m128i rows[4]; dec_fq1(tile,u,k0v,rows);
      for(int r=0;r<4;r++) _mm_storeu_si128((__m128i*)(q16 + (4*u+r)*16), rows[r]); }
  } else if(!strcmp(nm,"fq1p5")){
    for(int u=0;u<4;u++){ __m128i rows[4]; dec_fq1p5(tile,u,k0v,k1v,rows);
      for(int r=0;r<4;r++) _mm_storeu_si128((__m128i*)(q16 + (4*u+r)*16), rows[r]); }
  } else if(!strcmp(nm,"fq2")){
    for(int u=0;u<8;u++){ __m128i rows[2]; dec_fq2(tile,u,k0v,k1v,rows);
      for(int r=0;r<2;r++) _mm_storeu_si128((__m128i*)(q16 + (2*u+r)*16), rows[r]); }
  } else if(!strcmp(nm,"fq0p5")){
    for(int u=0;u<2;u++){ __m128i rows[8]; dec_fq0p5(tile,u,k0v,rows);
      for(int r=0;r<8;r++) _mm_storeu_si128((__m128i*)(q16 + (8*u+r)*16), rows[r]); }
  } else if(!strcmp(nm,"fq1p25")){
    for(int u=0;u<4;u++){ __m128i rows[4]; dec_fq1p25(tile,u,k0v,k1v,rows);
      for(int r=0;r<4;r++) _mm_storeu_si128((__m128i*)(q16 + (4*u+r)*16), rows[r]); }
  } else if(!strcmp(nm,"fq1p75")){
    for(int u=0;u<8;u++){ __m128i rows[2]; dec_fq1p75(tile,u,k0v,k1v,rows);
      for(int r=0;r<2;r++) _mm_storeu_si128((__m128i*)(q16 + (2*u+r)*16), rows[r]); }
  } else if(!strcmp(nm,"fq2p5")){
    for(int u=0;u<8;u++){ __m128i rows[2]; dec_fq2p5(tile,u,k0v,k1v,rows);
      for(int r=0;r<2;r++) _mm_storeu_si128((__m128i*)(q16 + (2*u+r)*16), rows[r]); }
  } else if(!strcmp(nm,"fq3")){
    for(int u=0;u<8;u++){ __m128i rows[2]; dec_fq3(tile,u,k0v,k1v,rows);
      for(int r=0;r<2;r++) _mm_storeu_si128((__m128i*)(q16 + (2*u+r)*16), rows[r]); }
  } else if(!strcmp(nm,"fq3p5")){
    for(int u=0;u<8;u++){ __m128i rows[2]; dec_fq3p5(tile,u,k0v,k1v,rows);
      for(int r=0;r<2;r++) _mm_storeu_si128((__m128i*)(q16 + (2*u+r)*16), rows[r]); }
  } else {
    for(int u=0;u<2;u++){ __m128i rows[8]; dec_fq0p75(tile,u,k0v,rows);
      for(int r=0;r<8;r++) _mm_storeu_si128((__m128i*)(q16 + (8*u+r)*16), rows[r]); }
  }
}
void quantize_a7_block128_sums(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out){
  fesetround(FE_TONEAREST);
  for(int b0=0;b0<n;b0+=128){ float amax=0.0f;
    for(int i=0;i<128;i++){ float v=fabsf(x[b0+i]); if(v>amax) amax=v; }
    if(amax<1e-8f) amax=1e-8f;
    float s_inv=63.0f/amax; scale_out[b0/128]=amax/63.0f; int32_t s=0;
    for(int i=0;i<128;i++){ float r=nearbyintf(x[b0+i]*s_inv);
      if(r<-63.0f) r=-63.0f;
      if(r>63.0f) r=63.0f;
      int8_t ai=(int8_t)((int)r); a_out[b0+i]=ai; s+=ai; }
    if(sum_a_out) sum_a_out[b0/128]=s; }
}
