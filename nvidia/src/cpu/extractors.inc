/* auto-generated: fq1p25 V=8 L=32 kS_c=10 W=10 n_steps=32 B=320 CB=40 delta=[0, 1, 2, 4, 5, 6, 7, 9] boff=[2, 4, 6, 0, 2, 4, 6, 0] */
__attribute__((target("avx2"), always_inline))
static inline __m256i extract_fq1p25(const uint8_t *tile, int b0)
{
  __m128i lo, hi; int off;
  if (b0 <= 24) { lo = _mm_loadu_si128((const __m128i*)(tile + b0)); hi = lo; off = 0; }
  else { lo = _mm_loadu_si128((const __m128i*)(tile + 24)); hi = _mm_loadu_si128((const __m128i*)tile); off = b0 - 24; }
  __m128i g0 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 7, 6, 5, 4));
  __m128i g1 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(8, 7, 6, 5, 9, 8, 7, 6, 10, 9, 8, 7, 12, 11, 10, 9));
  __m256i lane = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
  __m128i b0v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 8, 0, 0, 0));
  __m128i b1v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(9, 0, 0, 0, 10, 0, 0, 0, 11, 0, 0, 0, 13, 0, 0, 0));
  __m256i b5 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0v), b1v, 1);
  __m256i st_0 = lane;
  __m256i st_1 = _mm256_or_si256(_mm256_slli_epi32(lane, 2), _mm256_srli_epi32(b5, 6));
  __m256i st_2 = _mm256_or_si256(_mm256_slli_epi32(lane, 4), _mm256_srli_epi32(b5, 4));
  __m256i st_3 = _mm256_or_si256(_mm256_slli_epi32(lane, 6), _mm256_srli_epi32(b5, 2));
  __m256i st = st_0;
  st = _mm256_blendv_epi8(st, st_1, _mm256_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_2, _mm256_setr_epi8(0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_3, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0));
  return st;
}
/* auto-generated: fq1p75 V=4 L=32 kS_c=7 W=14 n_steps=64 B=448 CB=56 delta=[0, 1, 2, 3, 4, 5, 6, 7] boff=[7, 6, 5, 4, 3, 2, 1, 0] */
__attribute__((target("avx2"), always_inline))
static inline __m256i extract_fq1p75(const uint8_t *tile, int b0)
{
  __m128i lo, hi; int off;
  if (b0 <= 40) { lo = _mm_loadu_si128((const __m128i*)(tile + b0)); hi = lo; off = 0; }
  else { lo = _mm_loadu_si128((const __m128i*)(tile + 40)); hi = _mm_loadu_si128((const __m128i*)tile); off = b0 - 40; }
  __m128i g0 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 6, 5, 4, 3));
  __m128i g1 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(7, 6, 5, 4, 8, 7, 6, 5, 9, 8, 7, 6, 10, 9, 8, 7));
  __m256i lane = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
  __m128i b0v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7, 0, 0, 0));
  __m128i b1v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 0, 11, 0, 0, 0));
  __m256i b5 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0v), b1v, 1);
  __m256i st_0 = lane;
  __m256i st_1 = _mm256_or_si256(_mm256_slli_epi32(lane, 1), _mm256_srli_epi32(b5, 7));
  __m256i st_2 = _mm256_or_si256(_mm256_slli_epi32(lane, 2), _mm256_srli_epi32(b5, 6));
  __m256i st_3 = _mm256_or_si256(_mm256_slli_epi32(lane, 3), _mm256_srli_epi32(b5, 5));
  __m256i st_4 = _mm256_or_si256(_mm256_slli_epi32(lane, 4), _mm256_srli_epi32(b5, 4));
  __m256i st_5 = _mm256_or_si256(_mm256_slli_epi32(lane, 5), _mm256_srli_epi32(b5, 3));
  __m256i st_6 = _mm256_or_si256(_mm256_slli_epi32(lane, 6), _mm256_srli_epi32(b5, 2));
  __m256i st_7 = _mm256_or_si256(_mm256_slli_epi32(lane, 7), _mm256_srli_epi32(b5, 1));
  __m256i st = st_0;
  st = _mm256_blendv_epi8(st, st_1, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_2, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_3, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_4, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_5, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_6, _mm256_setr_epi8(0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_7, _mm256_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  return st;
}
/* auto-generated: fq2p5 V=4 L=32 kS_c=10 W=20 n_steps=64 B=640 CB=80 delta=[0, 1, 2, 4, 5, 6, 7, 9] boff=[2, 4, 6, 0, 2, 4, 6, 0] */
__attribute__((target("avx2"), always_inline))
static inline __m256i extract_fq2p5(const uint8_t *tile, int b0)
{
  __m128i lo, hi; int off;
  if (b0 <= 64) { lo = _mm_loadu_si128((const __m128i*)(tile + b0)); hi = lo; off = 0; }
  else { lo = _mm_loadu_si128((const __m128i*)(tile + 64)); hi = _mm_loadu_si128((const __m128i*)tile); off = b0 - 64; }
  __m128i g0 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 7, 6, 5, 4));
  __m128i g1 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(8, 7, 6, 5, 9, 8, 7, 6, 10, 9, 8, 7, 12, 11, 10, 9));
  __m256i lane = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
  __m128i b0v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 8, 0, 0, 0));
  __m128i b1v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(9, 0, 0, 0, 10, 0, 0, 0, 11, 0, 0, 0, 13, 0, 0, 0));
  __m256i b5 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0v), b1v, 1);
  __m256i st_0 = lane;
  __m256i st_1 = _mm256_or_si256(_mm256_slli_epi32(lane, 2), _mm256_srli_epi32(b5, 6));
  __m256i st_2 = _mm256_or_si256(_mm256_slli_epi32(lane, 4), _mm256_srli_epi32(b5, 4));
  __m256i st_3 = _mm256_or_si256(_mm256_slli_epi32(lane, 6), _mm256_srli_epi32(b5, 2));
  __m256i st = st_0;
  st = _mm256_blendv_epi8(st, st_1, _mm256_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_2, _mm256_setr_epi8(0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_3, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0));
  return st;
}
/* auto-generated: fq3 V=4 L=32 kS_c=8 W=24 n_steps=64 B=512 CB=64 delta=[0, 1, 2, 3, 4, 5, 6, 7] boff=[0, 0, 0, 0, 0, 0, 0, 0] */
__attribute__((target("avx2"), always_inline))
static inline __m256i extract_fq3(const uint8_t *tile, int b0)
{
  __m128i lo, hi; int off;
  if (b0 <= 48) { lo = _mm_loadu_si128((const __m128i*)(tile + b0)); hi = lo; off = 0; }
  else { lo = _mm_loadu_si128((const __m128i*)(tile + 48)); hi = _mm_loadu_si128((const __m128i*)tile); off = b0 - 48; }
  __m128i g0 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 6, 5, 4, 3));
  __m128i g1 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(7, 6, 5, 4, 8, 7, 6, 5, 9, 8, 7, 6, 10, 9, 8, 7));
  __m256i lane = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
  __m128i b0v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7, 0, 0, 0));
  __m128i b1v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 0, 11, 0, 0, 0));
  __m256i b5 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0v), b1v, 1);
  __m256i st = lane;
  return st;
}
/* auto-generated: fq3p5 V=4 L=24 kS_c=6 W=28 n_steps=64 B=384 CB=48 delta=[0, 1, 2, 3, 3, 4, 5, 6] boff=[6, 4, 2, 0, 6, 4, 2, 0] */
__attribute__((target("avx2"), always_inline))
static inline __m256i extract_fq3p5(const uint8_t *tile, int b0)
{
  __m128i lo, hi; int off;
  if (b0 <= 32) { lo = _mm_loadu_si128((const __m128i*)(tile + b0)); hi = lo; off = 0; }
  else { lo = _mm_loadu_si128((const __m128i*)(tile + 32)); hi = _mm_loadu_si128((const __m128i*)tile); off = b0 - 32; }
  __m128i g0 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(3, 2, 1, 0, 4, 3, 2, 1, 5, 4, 3, 2, 6, 5, 4, 3));
  __m128i g1 = wrap_shuf_base(&lo, &hi, off, _mm_setr_epi8(6, 5, 4, 3, 7, 6, 5, 4, 8, 7, 6, 5, 9, 8, 7, 6));
  __m256i lane = _mm256_inserti128_si256(_mm256_castsi128_si256(g0), g1, 1);
  __m128i b0v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(4, 0, 0, 0, 5, 0, 0, 0, 6, 0, 0, 0, 7, 0, 0, 0));
  __m128i b1v = gather_lsb(&lo, &hi, off, _mm_setr_epi8(7, 0, 0, 0, 8, 0, 0, 0, 9, 0, 0, 0, 10, 0, 0, 0));
  __m256i b5 = _mm256_inserti128_si256(_mm256_castsi128_si256(b0v), b1v, 1);
  __m256i st_0 = _mm256_srli_epi32(lane, 8);
  __m256i st_1 = _mm256_srli_epi32(lane, 6);
  __m256i st_2 = _mm256_srli_epi32(lane, 4);
  __m256i st_3 = _mm256_srli_epi32(lane, 2);
  __m256i st = st_0;
  st = _mm256_blendv_epi8(st, st_1, _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_2, _mm256_setr_epi8(0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_blendv_epi8(st, st_3, _mm256_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
  st = _mm256_and_si256(st, _mm256_set1_epi32(0x00FFFFFF));
  return st;
}
