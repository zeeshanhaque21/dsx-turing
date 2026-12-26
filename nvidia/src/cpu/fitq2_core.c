#include "fitq2_core.h"
#include <fenv.h>
#include <math.h>
#include <string.h>

static const uint32_t K0[4] = { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u };
static const uint32_t K1[4] = { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u };

const fq2_code FQ2_CODES[] = {
  { "fq0p5",  19, 16, 32,  8, 0, 1, 0,  4,   1.5f, 0x3F40BFF2u },
  { "fq0p75", 17, 16, 32, 12, 0, 1, 0,  6,   1.0f, 0x3FA43882u },
  { "fq1",    16,  8, 32,  8, 0, 1, 0,  8,   7.5f, 0x3E56958Au },
  { "fq1p25",  1,  8, 32, 10, 0, 1, 0, 10,  15.0f, 0x3E18AD25u },
  { "fq1p5",   1,  8, 32, 12, 0, 1, 0, 12,  15.0f, 0x3E19EED5u },
  { "fq1p75",  1,  4, 32,  7, 0, 1, 0, 14,  15.0f, 0x3E24ED9Bu },
  { "fq2",     2,  4, 32,  8, 0, 1, 0, 16,  22.5f, 0x3E004030u },
  { "fq2p5",   2,  4, 32, 10, 0, 1, 0, 20,  22.5f, 0x3E05617Au },
  { "fq3",     1,  4, 32,  8, 1, 1, 8, 24,  19.0f, 0x3E18A01Cu },
  { "fq3p5",   1,  4, 24,  6, 2, 1, 4, 28,  21.0f, 0x3E14F4B8u },
  { "fq4",     2,  4, 32,  8, 2, 1, 4, 32,  28.5f, 0x3DF62ACFu },
  { "fq4p5",   2,  4, 32, 10, 2, 1, 4, 36,  28.5f, 0x3DFCE181u },
  { "fq5",     2,  4, 32,  8, 3, 4, 7, 40, 114.5f, 0x3D073D59u },
  { "fq5p5",   2,  4, 24,  6, 4, 3, 4, 44,  97.5f, 0x3D1DDC2Bu },
  { "fq6",     3,  4, 32,  8, 4, 3, 4, 48, 120.0f, 0x3D116618u },
};
const int N_FQ2_CODES = (int)(sizeof(FQ2_CODES) / sizeof(FQ2_CODES[0]));

const fq2_code *fq2_by_name(const char *name) {
  for (int i = 0; i < N_FQ2_CODES; i++)
    if (strcmp(FQ2_CODES[i].name, name) == 0) return &FQ2_CODES[i];
  return NULL;
}
float u32_to_f32(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
uint32_t f32_to_u32(float f) { uint32_t b; memcpy(&b, &f, 4); return b; }

void ring_word_counts(const fq2_code *c, int n_steps, int *w_c, int *w_f) {
  *w_c = (n_steps * c->kS_c + 31) / 32;
  if (c->f_bits == 0) *w_f = 0;
  else if (c->f_bits == 1) *w_f = (n_steps + 7) / 8;
  else if (c->f_bits == 2) *w_f = n_steps / 4;
  else if (c->f_bits == 3) *w_f = (3 * n_steps + 7) / 8;
  else *w_f = n_steps / 2;
}

int check_pad_bits_v2(const fq2_code *c, const uint32_t *w, int ring_vals) {
  if (ring_vals <= 0 || ring_vals > 256 || (ring_vals % 32) != 0) return -1;
  if (c->V == 16 && (ring_vals % 64) != 0) return -1;
  int n_steps = ring_vals / c->V;
  if (n_steps * c->kS_c < c->L) return -1;
  if ((n_steps % 4) != 0) return -1;
  int wc = 0, wf = 0; ring_word_counts(c, n_steps, &wc, &wf);
  int cpad = 32 * wc - n_steps * c->kS_c;
  if (cpad > 0 && (w[wc - 1] & ((1u << cpad) - 1u)) != 0u) return -2;
  if (c->f_bits == 1 && (n_steps % 8) == 4) {
    if ((w[wc + wf - 1] & 0xF0F0F0F0u) != 0u) return -3;
  } else if (c->f_bits == 3 && (n_steps % 8) == 4) {
    if (((w[wc + wf - 2] | w[wc + wf - 1]) & 0xC0C0C0C0u) != 0u) return -3;
  }
  return 0;
}

static int get_bit_msb(const uint32_t *w, int bit_pos) {
  return (int)((w[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1u);
}

/* Normative scalar ring decoder, verbatim algorithm from check_spec_20.py C99_DECODER. */
void decode_ring_v2(const fq2_code *c, const uint32_t *w, int ring_vals, uint8_t *out_q) {
  int n_steps = ring_vals / c->V;
  int wc = 0, wf = 0; ring_word_counts(c, n_steps, &wc, &wf);
  int B = n_steps * c->kS_c;
  uint32_t fw[64]; memset(fw, 0, sizeof(fw));
  if (c->f_bits > 0) {
    const uint32_t *pw = w + wc;
    if (c->f_bits == 1) {
      int ng = n_steps / 8, rem = n_steps % 8;
      for (int g = 0; g < ng; g++) { uint32_t u = pw[g]; for (int s = 0; s < 8; s++) fw[8 * g + s] = (u >> s) & 0x01010101u; }
      if (rem == 4) { uint32_t u = pw[ng]; for (int s = 0; s < 4; s++) fw[8 * ng + s] = (u >> s) & 0x01010101u; }
    } else if (c->f_bits == 2) {
      for (int g = 0; g < n_steps / 4; g++) { uint32_t u = pw[g]; for (int s = 0; s < 4; s++) fw[4 * g + s] = (u >> (2 * s)) & 0x03030303u; }
    } else if (c->f_bits == 3) {
      int ng = n_steps / 8, rem = n_steps % 8;
      for (int g = 0; g < ng; g++) {
        uint32_t u0 = pw[3 * g + 0], u1 = pw[3 * g + 1], u2 = pw[3 * g + 2];
        fw[8 * g + 0] = u0 & 0x07070707u; fw[8 * g + 1] = (u0 >> 3) & 0x07070707u;
        fw[8 * g + 2] = u1 & 0x07070707u; fw[8 * g + 3] = (u1 >> 3) & 0x07070707u;
        fw[8 * g + 4] = u2 & 0x07070707u; fw[8 * g + 5] = (u2 >> 3) & 0x07070707u;
        fw[8 * g + 6] = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
        fw[8 * g + 7] = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
      }
      if (rem == 4) {
        uint32_t u0 = pw[3 * ng + 0], u1 = pw[3 * ng + 1];
        fw[8 * ng + 0] = u0 & 0x07070707u; fw[8 * ng + 1] = (u0 >> 3) & 0x07070707u;
        fw[8 * ng + 2] = u1 & 0x07070707u; fw[8 * ng + 3] = (u1 >> 3) & 0x07070707u;
      }
    } else if (c->f_bits == 4) {
      for (int g = 0; g < n_steps / 2; g++) { uint32_t u = pw[g]; fw[2 * g + 0] = u & 0x0F0F0F0Fu; fw[2 * g + 1] = (u >> 4) & 0x0F0F0F0Fu; }
    }
  }
  for (int t = 0; t < n_steps; t++) {
    int end_bit = (t + 1) * c->kS_c;
    uint32_t st = 0;
    for (int i = 0; i < c->L; i++) {
      int pos = (end_bit - c->L + i) % B; if (pos < 0) pos += B;
      st = (st << 1) | (uint32_t)get_bit_msb(w, pos);
    }
    int ph = t & 3;
    uint32_t A = st * K0[ph], Bw = st * K1[ph];
    int nq = c->V / 4;
    for (int q = 0; q < nq; q++) {
      uint32_t cw = 0;
      if (c->mode_id == 1) { uint32_t X = (q == 0) ? A : Bw; cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu); }
      else if (c->mode_id == 2) { cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu); }
      else if (c->mode_id == 3) { cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu)); }
      else if (c->mode_id == 16) { cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu); }
      else if (c->mode_id == 17) { uint32_t S = A - ((A >> 1) & 0x55555555u); cw = (S >> (2 * q)) & 0x03030303u; }
      else if (c->mode_id == 19) { cw = (A >> (2 * q)) & 0x03030303u; }
      for (int e = 0; e < 4; e++) {
        int v = 4 * q + e;
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        uint32_t fv = (c->f_bits > 0 && v < 4) ? ((fw[t] >> (8 * v)) & 0xFFu) : 0u;
        out_q[t * c->V + v] = (uint8_t)((uint32_t)c->sc * cv + (uint32_t)c->delta * fv);
      }
    }
  }
}

/* Fast f_bits==0 tile decoder. Window = L-bit MSB-first chunk of the doubled
 * bitstream, extracted via one 64-bit load (exactly the reader2 _extract_windows
 * B==32*nw path, valid for all f0 codes: B = n_steps*kS_c == 32*W). */
void decode_tile_f0(const fq2_code *c, const uint32_t *w, uint8_t q16[256]) {
  int n_steps = 256 / c->V;
  int B = n_steps * c->kS_c;
  uint32_t w2[64];
  for (int i = 0; i < c->W; i++) { w2[i] = w[i]; w2[i + c->W] = w[i]; }
  int s0 = (c->kS_c - c->L) % B; if (s0 < 0) s0 += B;
  for (int t = 0; t < n_steps; t++) {
    int j = s0 >> 5, off = s0 & 31;
    uint64_t comb = ((uint64_t)w2[j] << 32) | (uint64_t)w2[j + 1];
    uint64_t mask = (c->L >= 64) ? ~0ull : ((1ull << c->L) - 1ull);
    uint32_t st = (uint32_t)((comb >> (64 - off - c->L)) & mask);
    s0 += c->kS_c; if (s0 >= B) s0 -= B;
    int ph = t & 3;
    uint32_t A = st * K0[ph], Bw = st * K1[ph];
    int nq = c->V / 4;
    for (int q = 0; q < nq; q++) {
      uint32_t cw = 0;
      if (c->mode_id == 1) { uint32_t X = (q == 0) ? A : Bw; cw = X - 15u * ((X >> 4) & 0x0F0F0F0Fu); }
      else if (c->mode_id == 2) { cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw & 0x0F0F0F0Fu); }
      else if (c->mode_id == 3) { cw = (A - 15u * ((A >> 4) & 0x0F0F0F0Fu)) + (Bw - 15u * ((Bw >> 4) & 0x0F0F0F0Fu)); }
      else if (c->mode_id == 16) { cw = (q == 0) ? (A & 0x0F0F0F0Fu) : ((A >> 4) & 0x0F0F0F0Fu); }
      else if (c->mode_id == 17) { uint32_t S = A - ((A >> 1) & 0x55555555u); cw = (S >> (2 * q)) & 0x03030303u; }
      else if (c->mode_id == 19) { cw = (A >> (2 * q)) & 0x03030303u; }
      for (int e = 0; e < 4; e++) {
        int v = 4 * q + e;
        uint32_t cv = (cw >> (8 * e)) & 0xFFu;
        /* Tile index: linear position p = t*V+v maps to (a,b) with
         * a = p>>4 (row within tile), b = p&15 (K within tile) because
         * decode_rings emits steps along K and tiles_to_matrix reshapes
         * [16,16] row-major from the flat q vector. */
        int p = t * c->V + v;
        q16[(p >> 4) * 16 + (p & 15)] = (uint8_t)cv;
      }
    }
  }
}

void quantize_a8_block128_sums(const float *x, int n, int8_t *a_out, float *scale_out, int32_t *sum_a_out) {
  fesetround(FE_TONEAREST);
  for (int b0 = 0; b0 < n; b0 += 128) {
    float amax = 0.0f;
    for (int i = 0; i < 128; i++) { float v = fabsf(x[b0 + i]); if (v > amax) amax = v; }
    if (amax < 1e-8f) amax = 1e-8f;
    float s_inv = 127.0f / amax;
    scale_out[b0 / 128] = amax / 127.0f;
    int32_t s = 0;
    for (int i = 0; i < 128; i++) {
      float r = nearbyintf(x[b0 + i] * s_inv);
      if (r < -127.0f) r = -127.0f;
      if (r > 127.0f) r = 127.0f;
      int8_t ai = (int8_t)((int)r);
      a_out[b0 + i] = ai; s += ai;
    }
    if (sum_a_out) sum_a_out[b0 / 128] = s;
  }
}
void quantize_a8_block128(const float *x, int n, int8_t *a_out, float *scale_out) {
  quantize_a8_block128_sums(x, n, a_out, scale_out, NULL);
}
