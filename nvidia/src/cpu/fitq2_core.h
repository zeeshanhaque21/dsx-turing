#ifndef FITQ2_CORE_H
#define FITQ2_CORE_H
#include <stdint.h>
#include <stddef.h>
/* FITQ 2.0 (v2.0.1) standalone C99 reference core.
 * Code table, scalar ring decoder (all 15 codes, f_bits 0..4),
 * f_bits==0 tile decoder used by the AVX2 matvec, block-128 A8 quantizer.
 * Normative sources: fitq-v2/FORMAT.md S2-S4, check_spec_20.py C99_DECODER,
 * reader2/fitq_codec.py. "fq1p0" in the task == "fq1" (1.00 bpw) in v2.0.1. */
typedef struct {
  const char *name;
  int mode_id; /* 1=Q2, 2=Q3, 3=Q4, 16=U4_V8, 17=V16_TERN, 19=V16_LIN */
  int V, L, kS_c, f_bits, sc, delta, W;
  float centre;
  uint32_t unit_u32;
} fq2_code;
extern const fq2_code FQ2_CODES[];
extern const int N_FQ2_CODES;
const fq2_code *fq2_by_name(const char *name);
float u32_to_f32(uint32_t b);
uint32_t f32_to_u32(float f);
void decode_ring_v2(const fq2_code *c, const uint32_t *w, int ring_vals, uint8_t *out_q);
int check_pad_bits_v2(const fq2_code *c, const uint32_t *w, int ring_vals);
void ring_word_counts(const fq2_code *c, int n_steps, int *w_c, int *w_f);
void decode_tile_f0(const fq2_code *c, const uint32_t *w, uint8_t q16[256]);
void quantize_a8_block128(const float *x, int n, int8_t *a_out, float *scale_out);
void quantize_a8_block128_sums(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out);
#endif
