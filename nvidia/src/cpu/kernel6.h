#ifndef KERNEL6_H
#define KERNEL6_H
#include "fitq2_core.h"
/* Phase 5: ILP-broken AVX2 kernels. Same single-tile repack layout as Phase 3.
 * Block functions are noinline so acc[] stays in YMM registers (Phase 4
 * inlined all 10 block fns into one 2912-byte-frame matvec_k6_range,
 * spilling every accumulator to the stack). Units are processed in
 * groups of GROUP (GROUP*(NROW/2)=4 live accumulators); group partials
 * are stored once per 128-block into part[8] and reduced in epi1, so
 * the vpmaddubsw->vpmaddwd->vpaddd chain is broken across independent
 * accumulators and the vpaddd merge happens once per block, not per
 * (kt,unit,pair). */
typedef struct { const uint8_t *tiles; const float *s_row; int N, K; const fq2_code *code; } K6Matrix;
void repack_tiles(const uint32_t *src, uint8_t *dst, int ntiles, int W);
void decode_tile_repacked(const fq2_code *c, const uint8_t *tile, uint8_t q16[256]);
void matvec_k6_range(const K6Matrix *m, const int8_t *a, const float *ascale, const int32_t *asum, float *y, int M, int nt_begin, int nt_end);
void quantize_a7_block128_sums(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out);
#endif
void matvec_scalar(const K6Matrix *m, const int8_t *a, const float *ascale, const int32_t *asum, float *y, int M, int nt_begin, int nt_end);
