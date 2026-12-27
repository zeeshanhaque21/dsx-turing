//! FITQ 2.0.1 loader support: all 15 `fq` codes (`fq0p5` .. `fq6`).
//!
//! Normative sources: the upstream `reader2` reference reader (`fitq_read.py` /
//! `fitq_codec.py`, container version 2, `input_major` tile order, FP32 `s_row`),
//! the `FORMAT_AUDIT` code ladder, and the scalar ring decoder in the upstream
//! `fitq2_core.c` (itself a port of the `check_spec_20.py` C99 decoder).
//!
//! This module is deliberately scalar and allocation-light: it is the reference
//! the CUDA (`nvidia/src/kernels/fitq2.cuh`) and AVX2 (`nvidia/src/cpu/fitq2_k5.c`)
//! kernels are checked against, and the manifest layer the future expert loader
//! will resolve `packed` records through. It reuses [`crate::safetensors`] for
//! every shard read; no safetensors parsing is duplicated here.
//!
//! Hard constraint (mirroring the upstream audit): Engram tensors are always
//! SSD-backed and are excluded from every VRAM / RAM expert budget. See
//! [`is_engram_tensor`], [`split_engram_and_experts`] and
//! [`assert_engram_excluded`].

use anyhow::{Context, Result, bail};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;

use crate::safetensors::SafeTensors;

// ---------------------------------------------------------------------------
// Code descriptor table (the five codes this prototype supports)
// ---------------------------------------------------------------------------

/// One FITQ 2.0 code from the normative ladder.
///
/// `kS` is the total bits per step (`kS_c + V * f_bits`); the nine
/// `f_bits > 0` codes split the tile into a coarse ring of `W_c` words
/// followed by `W_f` planar fine words (`W == W_c + W_f` for a 256-value
/// tile). `centre` is the factored-centre constant (`c256 / 256`), `unit`
/// is the stored FP32 unit (kept as its raw bits so the value is exact),
/// `w` is the number of `u32` words per 16x16 tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CodeDesc {
    pub name: &'static str,
    /// Decoder family id (1=Q2, 2=Q3, 16=U4_V8, 17=V16_TERN, 19=V16_LIN).
    pub mode_id: u8,
    /// Values per step (ring step width).
    pub v: usize,
    /// Coarse window width in bits (all five codes: 32).
    pub l: usize,
    /// Coarse bits per step.
    pub k_s_c: usize,
    /// Fine bits per step (0 for every code in this prototype).
    pub f_bits: usize,
    /// Coarse multiplier scale.
    pub sc: u32,
    /// Fine multiplier.
    pub delta: u32,
    /// `u32` words per 16x16 tile.
    pub w: usize,
    /// Factored centre, `c256 / 256`.
    pub centre: f32,
    /// Raw FP32 bits of the stored unit.
    pub unit_bits: u32,
}

impl CodeDesc {
    pub fn unit(self) -> f32 {
        f32::from_bits(self.unit_bits)
    }
    /// Total bits per step.
    pub fn k_s(self) -> usize {
        self.k_s_c + self.v * self.f_bits
    }
    /// Payload bytes per 16x16 tile (`W * 4`).
    pub fn bytes_per_tile(self) -> usize {
        self.w * 4
    }
    /// Steps in a full 256-value ring.
    pub fn n_steps_full(self) -> usize {
        256 / self.v
    }
    /// `(coarse_words, fine_words)` for a ring of `ring_vals` values.
    pub fn ring_word_counts(self, ring_vals: usize) -> (usize, usize) {
        let n_steps = ring_vals / self.v;
        let wc = (n_steps * self.k_s_c + 31) / 32;
        let wf = match self.f_bits {
            0 => 0,
            1 => (n_steps + 7) / 8,
            2 => n_steps / 4,
            3 => (3 * n_steps + 7) / 8,
            _ => n_steps / 2,
        };
        (wc, wf)
    }
    /// Tiles in an `[N, K]` matrix.
    pub fn n_tiles(self, n: usize, k: usize) -> usize {
        (n / 16) * (k / 16)
    }
    /// Payload bytes for an `[N, K]` `packed` matrix (streams only).
    pub fn payload_bytes(self, n: usize, k: usize) -> usize {
        self.n_tiles(n, k) * self.bytes_per_tile()
    }
    /// Payload + FP32 `s_row` (`4 * N` bytes) for one `[N, K]` matrix.
    pub fn matrix_bytes(self, n: usize, k: usize) -> usize {
        self.payload_bytes(n, k) + 4 * n
    }
    /// Bytes for one routed expert: `gate_up_proj [E, 2*I, D]` + `down_proj
    /// [E, D, I]`, i.e. 138,240 tiles for D=5120 / I=2304, plus both `s_row`s
    /// (`4 * (2*I + D)` bytes). Matches the audit's per-expert table.
    pub fn bytes_per_expert(self, hidden: usize, intermediate: usize) -> usize {
        self.matrix_bytes(2 * intermediate, hidden) + self.matrix_bytes(hidden, intermediate)
    }
}

/// The 15 codes of the FORMAT.md §2 ladder, in ladder order. `fq4p5` is
/// decoded (descriptor + scalar/GPU/CPU paths) although the 2.60bpw
/// checkpoint does not use it; `fq5`/`fq5p5`/`fq6` are the only codes
/// whose `q` exceeds 127 (signed-`s8` lowering applies to them).
pub const CODES: &[CodeDesc] = &[
    CodeDesc { name: "fq0p5",  mode_id: 19, v: 16, l: 32, k_s_c: 8,  f_bits: 0, sc: 1, delta: 0, w: 4,  centre: 1.5,   unit_bits: 0x3F40_BFF2 },
    CodeDesc { name: "fq0p75", mode_id: 17, v: 16, l: 32, k_s_c: 12, f_bits: 0, sc: 1, delta: 0, w: 6,  centre: 1.0,   unit_bits: 0x3FA4_3882 },
    CodeDesc { name: "fq1",    mode_id: 16, v: 8,  l: 32, k_s_c: 8,  f_bits: 0, sc: 1, delta: 0, w: 8,  centre: 7.5,   unit_bits: 0x3E56_958A },
    CodeDesc { name: "fq1p25", mode_id: 1,  v: 8,  l: 32, k_s_c: 10, f_bits: 0, sc: 1, delta: 0, w: 10, centre: 15.0,  unit_bits: 0x3E18_AD25 },
    CodeDesc { name: "fq1p5",  mode_id: 1,  v: 8,  l: 32, k_s_c: 12, f_bits: 0, sc: 1, delta: 0, w: 12, centre: 15.0,  unit_bits: 0x3E19_EED5 },
    CodeDesc { name: "fq1p75", mode_id: 1,  v: 4,  l: 32, k_s_c: 7,  f_bits: 0, sc: 1, delta: 0, w: 14, centre: 15.0,  unit_bits: 0x3E24_ED9B },
    CodeDesc { name: "fq2",    mode_id: 2,  v: 4,  l: 32, k_s_c: 8,  f_bits: 0, sc: 1, delta: 0, w: 16, centre: 22.5,  unit_bits: 0x3E00_4030 },
    CodeDesc { name: "fq2p5",  mode_id: 2,  v: 4,  l: 32, k_s_c: 10, f_bits: 0, sc: 1, delta: 0, w: 20, centre: 22.5,  unit_bits: 0x3E05_617A },
    CodeDesc { name: "fq3",    mode_id: 1,  v: 4,  l: 32, k_s_c: 8,  f_bits: 1, sc: 1, delta: 8, w: 24, centre: 19.0,  unit_bits: 0x3E18_A01C },
    CodeDesc { name: "fq3p5",  mode_id: 1,  v: 4,  l: 24, k_s_c: 6,  f_bits: 2, sc: 1, delta: 4, w: 28, centre: 21.0,  unit_bits: 0x3E14_F4B8 },
    CodeDesc { name: "fq4",    mode_id: 2,  v: 4,  l: 32, k_s_c: 8,  f_bits: 2, sc: 1, delta: 4, w: 32, centre: 28.5,  unit_bits: 0x3DF6_2ACF },
    CodeDesc { name: "fq4p5",  mode_id: 2,  v: 4,  l: 32, k_s_c: 10, f_bits: 2, sc: 1, delta: 4, w: 36, centre: 28.5,  unit_bits: 0x3DFC_E181 },
    CodeDesc { name: "fq5",    mode_id: 2,  v: 4,  l: 32, k_s_c: 8,  f_bits: 3, sc: 4, delta: 7, w: 40, centre: 114.5, unit_bits: 0x3D07_3D59 },
    CodeDesc { name: "fq5p5",  mode_id: 2,  v: 4,  l: 24, k_s_c: 6,  f_bits: 4, sc: 3, delta: 4, w: 44, centre: 97.5,  unit_bits: 0x3D1D_DC2B },
    CodeDesc { name: "fq6",    mode_id: 3,  v: 4,  l: 32, k_s_c: 8,  f_bits: 4, sc: 3, delta: 4, w: 48, centre: 120.0, unit_bits: 0x3D11_6618 },
];

/// Largest `q` a code can emit (FORMAT.md §2 `q` range, upper end). Codes
/// with `max_q > 127` need the signed-`s8` `q ^ 0x80` lowering.
pub fn max_q(code: CodeDesc) -> u8 {
    match code.name {
        "fq0p5" => 3, "fq0p75" => 2, "fq1" => 15, "fq1p25" | "fq1p5" | "fq1p75" => 30,
        "fq2" | "fq2p5" => 45, "fq3" => 38, "fq3p5" => 42, "fq4" | "fq4p5" => 57,
        "fq5" => 229, "fq5p5" => 195, "fq6" => 240, _ => unreachable!(),
    }
}

/// Whether `q` for this code can exceed 127 (FORMAT.md §2.2: only `fq5`,
/// `fq5p5`, `fq6` — and `plain8`).
pub fn needs_s8_xor(code: CodeDesc) -> bool {
    max_q(code) > 127
}

/// Look up a code by manifest name. FITQ 1.0 codes (`t2`..`t6`) are refused.
pub fn code_by_name(name: &str) -> Option<CodeDesc> {
    CODES.iter().copied().find(|c| c.name == name)
}

/// Look up a code by its stored FP32 unit bits (manifests carry the unit as a
/// JSON real, not as hex).
pub fn code_by_unit_bits(bits: u32) -> Option<CodeDesc> {
    CODES.iter().copied().find(|c| c.unit_bits == bits)
}

// ---------------------------------------------------------------------------
// Normative scalar ring decoder
// ---------------------------------------------------------------------------

const K0: [u32; 4] = [0xA4B0_A0D3, 0x56A3_8BFB, 0x67BC_822D, 0xED74_4423];
const K1: [u32; 4] = [0xCA26_0199, 0xE0A3_BAE7, 0x3054_1CA5, 0x6764_AA37];

/// MSB-first bit at `bit_pos` of the word stream.
#[inline]
fn get_bit_msb(words: &[u32], bit_pos: usize) -> u32 {
    (words[bit_pos >> 5] >> (31 - (bit_pos & 31))) & 1
}

/// Decode one ring into raw quantised values `q` (length `ring_vals`).
///
/// Port of the upstream scalar decoder: for each step `t` the `L`-bit window
/// ending at bit `(t + 1) * kS_c` of the doubled coarse bitstream is hashed
/// with `K0`/`K1`, then expanded into `V / 4` packed quads of 4 values each
/// according to the code's family, and combined with the planar fine value
/// `sc * c[v] + delta * f[v]` when `f_bits > 0`.
pub fn decode_ring_v2(code: CodeDesc, words: &[u32], ring_vals: usize, out_q: &mut [u8]) {
    debug_assert_eq!(out_q.len(), ring_vals);
    let n_steps = ring_vals / code.v;
    let (wc, wf) = code.ring_word_counts(ring_vals);
    let b = n_steps * code.k_s_c;
    // Fine-word expansion, replicated verbatim from the reference. `fw[t]`
    // packs one byte per value index (byte `v` = fine value of step `t`, slot `v`).
    let mut fw = vec![0u32; n_steps];
    if code.f_bits > 0 {
        let pw = &words[wc..];
        match code.f_bits {
            1 => {
                let ng = n_steps / 8;
                let rem = n_steps % 8;
                for g in 0..ng {
                    let u = pw[g];
                    for s in 0..8 {
                        fw[8 * g + s] = (u >> s) & 0x0101_0101;
                    }
                }
                if rem == 4 {
                    let u = pw[ng];
                    for s in 0..4 {
                        fw[8 * ng + s] = (u >> s) & 0x0101_0101;
                    }
                }
            }
            2 => {
                for g in 0..n_steps / 4 {
                    let u = pw[g];
                    for s in 0..4 {
                        fw[4 * g + s] = (u >> (2 * s)) & 0x0303_0303;
                    }
                }
            }
            3 => {
                let ng = n_steps / 8;
                let rem = n_steps % 8;
                for g in 0..ng {
                    let (u0, u1, u2) = (pw[3 * g], pw[3 * g + 1], pw[3 * g + 2]);
                    fw[8 * g] = u0 & 0x0707_0707;
                    fw[8 * g + 1] = (u0 >> 3) & 0x0707_0707;
                    fw[8 * g + 2] = u1 & 0x0707_0707;
                    fw[8 * g + 3] = (u1 >> 3) & 0x0707_0707;
                    fw[8 * g + 4] = u2 & 0x0707_0707;
                    fw[8 * g + 5] = (u2 >> 3) & 0x0707_0707;
                    fw[8 * g + 6] = ((u0 >> 6) & 0x0303_0303) | ((u1 >> 4) & 0x0404_0404);
                    fw[8 * g + 7] = ((u1 >> 7) & 0x0101_0101) | ((u2 >> 5) & 0x0606_0606);
                }
                if rem == 4 {
                    let (u0, u1) = (pw[3 * ng], pw[3 * ng + 1]);
                    fw[8 * ng] = u0 & 0x0707_0707;
                    fw[8 * ng + 1] = (u0 >> 3) & 0x0707_0707;
                    fw[8 * ng + 2] = u1 & 0x0707_0707;
                    fw[8 * ng + 3] = (u1 >> 3) & 0x0707_0707;
                }
            }
            _ => {
                // f_bits == 4
                for g in 0..n_steps / 2 {
                    let u = pw[g];
                    fw[2 * g] = u & 0x0F0F_0F0F;
                    fw[2 * g + 1] = (u >> 4) & 0x0F0F_0F0F;
                }
            }
        }
    }
    let _ = wf;

    for t in 0..n_steps {
        let end_bit = (t + 1) * code.k_s_c;
        let mut st: u32 = 0;
        for i in 0..code.l {
    let pos = (end_bit + b - code.l + i) % b;
            // Reference form: `(end_bit - L + i) % B`, adjusted into [0, B).
            st = (st << 1) | get_bit_msb(words, pos);
        }
        let ph = t & 3;
        let a = st.wrapping_mul(K0[ph]);
        let bw = st.wrapping_mul(K1[ph]);
        let nq = code.v / 4;
        for q in 0..nq {
            let cw: u32 = match code.mode_id {
                1 => {
                    let x = if q == 0 { a } else { bw };
                    x.wrapping_sub(15u32.wrapping_mul((x >> 4) & 0x0F0F_0F0F))
                }
                2 => {
                    let a_red = a.wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F));
                    a_red.wrapping_add(bw & 0x0F0F_0F0F)
                }
                3 => {
                    let a_red = a.wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F));
                    let b_red = bw.wrapping_sub(15u32.wrapping_mul((bw >> 4) & 0x0F0F_0F0F));
                    a_red.wrapping_add(b_red)
                }
                16 => {
                    if q == 0 {
                        a & 0x0F0F_0F0F
                    } else {
                        (a >> 4) & 0x0F0F_0F0F
                    }
                }
                17 => {
                    let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
                    (s >> (2 * q)) & 0x0303_0303
                }
                19 => (a >> (2 * q)) & 0x0303_0303,
                _ => unreachable!("mode_id {} has no decoder", code.mode_id),
            };
            for e in 0..4 {
                let v = 4 * q + e;
                let cv = (cw >> (8 * e)) & 0xFF;
                let fv = if code.f_bits > 0 && v < 4 {
                    (fw[t] >> (8 * v)) & 0xFF
                } else {
                    0
                };
                out_q[t * code.v + v] = (code.sc.wrapping_mul(cv).wrapping_add(code.delta.wrapping_mul(fv))) as u8;
            }
        }
    }
}

/// Expand one hashed step `(A, B)` into the `V / 4` packed quads of a
/// code's family. Shared by the fast tile decoder and the `packedrow`
/// decoder (which otherwise duplicates the match in `decode_ring_v2`).
#[inline]
fn expand_step(code: CodeDesc, a: u32, bw: u32, q: usize) -> u32 {
    match code.mode_id {
        1 => {
            let x = if q == 0 { a } else { bw };
            x.wrapping_sub(15u32.wrapping_mul((x >> 4) & 0x0F0F_0F0F))
        }
        2 => {
            let a_red = a.wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F));
            a_red.wrapping_add(bw & 0x0F0F_0F0F)
        }
        3 => {
            let a_red = a.wrapping_sub(15u32.wrapping_mul((a >> 4) & 0x0F0F_0F0F));
            let b_red = bw.wrapping_sub(15u32.wrapping_mul((bw >> 4) & 0x0F0F_0F0F));
            a_red.wrapping_add(b_red)
        }
        16 => {
            if q == 0 { a & 0x0F0F_0F0F } else { (a >> 4) & 0x0F0F_0F0F }
        }
        17 => {
            let s = a.wrapping_sub((a >> 1) & 0x5555_5555);
            (s >> (2 * q)) & 0x0303_0303
        }
        19 => (a >> (2 * q)) & 0x0303_0303,
        _ => unreachable!("mode_id {} has no decoder", code.mode_id),
    }
}

/// Planar fine value of step `t` (all `V` lanes in one `u32`, byte `v` =
/// lane `v`), from the fine words starting at `pw`. Mirrors the expansion
/// in [`decode_ring_v2`]; `n_steps % 8 == 4` tails read only the 4-step
/// tail word(s), exactly as the reference does.
fn fine_word(code: CodeDesc, pw: &[u32], n_steps: usize, t: usize) -> u32 {
    match code.f_bits {
        0 => 0,
        1 => (pw[t >> 3] >> (t & 7)) & 0x0101_0101,
        2 => (pw[t >> 2] >> (2 * (t & 3))) & 0x0303_0303,
        3 => {
            let (g, s) = (t >> 3, t & 7);
            match s {
                0 => pw[3 * g] & 0x0707_0707,
                1 => (pw[3 * g] >> 3) & 0x0707_0707,
                2 => pw[3 * g + 1] & 0x0707_0707,
                3 => (pw[3 * g + 1] >> 3) & 0x0707_0707,
                4 => pw[3 * g + 2] & 0x0707_0707,
                5 => (pw[3 * g + 2] >> 3) & 0x0707_0707,
                6 => ((pw[3 * g] >> 6) & 0x0303_0303) | ((pw[3 * g + 1] >> 4) & 0x0404_0404),
                _ => ((pw[3 * g + 1] >> 7) & 0x0101_0101) | ((pw[3 * g + 2] >> 5) & 0x0606_0606),
            }
        }
        _ => (pw[t >> 1] >> (4 * (t & 1))) & 0x0F0F_0F0F,
    }
}

/// Decode a full 256-value tile (coarse ring + planar fine words when
/// `f_bits > 0`).
///
/// Extracts each `L`-bit window with one 64-bit load over the doubled
/// **coarse** word stream — valid whenever `B = n_steps * kS_c` is a
/// multiple of 32, which holds for every code at 256 values
/// (`W_c = B / 32`); `fq1p75`/`fq4p5` have `B = 448`, not `32 * W`, so the
/// coarse words are isolated first (`wc` words, not `W`). Then expands
/// quads exactly as [`decode_ring_v2`] and combines the fine values.
/// Output: position `p = t * V + v` lands at tile row `p >> 4`, column
/// `p & 15` (row-major 16x16 tile order).
pub fn decode_tile_f32(code: CodeDesc, words: &[u32], out_q: &mut [u8; 256]) {
    let n_steps = 256 / code.v;
    let (wc, _) = code.ring_word_counts(256);
    debug_assert_eq!(wc + code.ring_word_counts(256).1, code.w);
    let b = n_steps * code.k_s_c;
    debug_assert_eq!(b % 32, 0, "256-value coarse bitstream must be word-aligned");
    let mut w2 = [0u32; 128];
    for i in 0..wc {
        w2[i] = words[i];
        w2[i + wc] = words[i];
    }
    let pw = if code.f_bits > 0 { &words[wc..] } else { &[][..] };
    let mut s0 = (code.k_s_c + b - code.l) % b;
    for t in 0..n_steps {
        let j = s0 >> 5;
        let off = s0 & 31;
        let comb = ((w2[j] as u64) << 32) | w2[j + 1] as u64;
        let mask: u64 = if code.l >= 64 { u64::MAX } else { (1u64 << code.l) - 1 };
        let st = ((comb >> (64 - off - code.l)) & mask) as u32;
        s0 += code.k_s_c;
        if s0 >= b {
            s0 -= b;
        }
        let ph = t & 3;
        let a = st.wrapping_mul(K0[ph]);
        let bw = st.wrapping_mul(K1[ph]);
        let fw = if code.f_bits > 0 { fine_word(code, pw, n_steps, t) } else { 0 };
        let nq = code.v / 4;
        for q in 0..nq {
            let cw = expand_step(code, a, bw, q);
            for e in 0..4 {
                let v = 4 * q + e;
                let p = t * code.v + v;
                let cv = (cw >> (8 * e)) & 0xFF;
                let fv = if code.f_bits > 0 && v < 4 { (fw >> (8 * v)) & 0xFF } else { 0 };
                out_q[(p >> 4) * 16 + (p & 15)] =
                    (code.sc.wrapping_mul(cv).wrapping_add(code.delta.wrapping_mul(fv))) as u8;
            }
        }
    }
}

/// `decode_tile_f32` returning a fresh array (convenience for tests/callers).
pub fn decode_tile_q(code: CodeDesc, words: &[u32]) -> [u8; 256] {
    let mut out = [0u8; 256];
    decode_tile_f32(code, words, &mut out);
    out
}

/// Words per `packedrow` row of width `d` (FORMAT.md §3): full 256-value
/// pieces of `W` words, then one tail ring of `d mod 256` values.
pub fn packedrow_row_words(code: CodeDesc, d: usize) -> usize {
    let (nfull, r) = (d / 256, d % 256);
    if r == 0 {
        nfull * code.w
    } else {
        let (wc, wf) = code.ring_word_counts(r);
        nfull * code.w + wc + wf
    }
}

/// Decode one `packedrow` row of `d` values (no rotation; dequantize as
/// `packed` with `s_row := fp32(scale)`), returning ring-order `q`:
/// full 256-value pieces in order, then the tail ring. This is the
/// SSD-backed Engram path: callers must `pread`/mmap the row from the
/// shard file and never budget it into VRAM or RAM.
pub fn decode_packed_row_q(code: CodeDesc, words: &[u32], d: usize) -> Vec<u8> {
    debug_assert_eq!(words.len(), packedrow_row_words(code, d), "row word count");
    let (nfull, r) = (d / 256, d % 256);
    let mut out = Vec::with_capacity(d);
    for piece in 0..nfull {
        let mut q = [0u8; 256];
        decode_tile_f32(code, &words[piece * code.w..(piece + 1) * code.w], &mut q);
        // `decode_tile_f32` writes position `p = t * V + v` at
        // `(p >> 4) * 16 + (p & 15) == p`, i.e. ring order already.
        out.extend_from_slice(&q);
    }
    if r > 0 {
        let mut tail = vec![0u8; r];
        decode_ring_v2(code, &words[nfull * code.w..], r, &mut tail);
        out.extend_from_slice(&tail);
    }
    out
}

/// Decode one `packedrow` row into `f32` weights:
/// `((q - centre) * unit) * fp32(scale)`.
pub fn decode_packed_row_f32(code: CodeDesc, words: &[u32], d: usize, scale: f32) -> Vec<f32> {
    decode_packed_row_q(code, words, d)
        .iter()
        .map(|&q| ((q as f32 - code.centre) * code.unit()) * scale)
        .collect()
}

/// Validate the pad bits of a ring: coarse pad bits and fine pad bits must be
/// zero. Mirrors the reference `check_pad_bits_v2` (returns the same codes:
/// `0` ok, `-1` bad shape, `-2` coarse pad, `-3` fine pad).
pub fn check_pad_bits(code: CodeDesc, words: &[u32], ring_vals: usize) -> i32 {
    if ring_vals == 0 || ring_vals > 256 || ring_vals % 32 != 0 {
        return -1;
    }
    if code.v == 16 && ring_vals % 64 != 0 {
        return -1;
    }
    let n_steps = ring_vals / code.v;
    if n_steps * code.k_s_c < code.l {
        return -1;
    }
    if n_steps % 4 != 0 {
        return -1;
    }
    let (wc, wf) = code.ring_word_counts(ring_vals);
    let cpad = 32 * wc - n_steps * code.k_s_c;
    if cpad > 0 && (words[wc - 1] & ((1u32 << cpad) - 1)) != 0 {
        return -2;
    }
    if code.f_bits == 1 && n_steps % 8 == 4 {
        if (words[wc + wf - 1] & 0xF0F0_F0F0) != 0 {
            return -3;
        }
    } else if code.f_bits == 3 && n_steps % 8 == 4 {
        if (words[wc + wf - 2] | words[wc + wf - 1]) & 0xC0C0_C0C0 != 0 {
            return -3;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// Block-128 A8 / A7 quantizers (activations; factored-centre epilogue input)
// ---------------------------------------------------------------------------

/// Quantize a block of 128 activations to int8 in `[-127, 127]`, ties-to-even
/// (round-half-to-even, matching the reference `nearbyintf` / `np.round`).
/// `scale_out[b] = amax / 127`, `sum_a_out` (when given) accumulates the int8
/// values for the factored-centre epilogue.
pub fn quantize_a8_block128(
    x: &[f32],
    a_out: &mut [i8],
    scale_out: &mut [f32],
    mut sum_a_out: Option<&mut [i32]>,
) {
    debug_assert_eq!(a_out.len(), x.len());
    for (bi, block) in x.chunks(128).enumerate() {
        let mut amax = 0.0f32;
        for &v in block {
            amax = amax.max(v.abs());
        }
        if amax < 1e-8 {
            amax = 1e-8;
        }
        let s_inv = 127.0f32 / amax;
        scale_out[bi] = amax / 127.0f32;
        let mut s: i32 = 0;
        for (i, &v) in block.iter().enumerate() {
            let r = (v * s_inv).round_ties_even().clamp(-127.0, 127.0) as i8;
            a_out[bi * 128 + i] = r;
            s += r as i32;
        }
        if let Some(sums) = sum_a_out.as_deref_mut() {
            sums[bi] = s;
        }
    }
}

/// A7 variant (`[-63, 63]`, scale `amax / 63`) used by the AVX2 `kernel5` path.
/// The kernels apply it identically; kept here so the reference and the CPU
/// kernel share one definition.
pub fn quantize_a7_block128(
    x: &[f32],
    a_out: &mut [i8],
    scale_out: &mut [f32],
    mut sum_a_out: Option<&mut [i32]>,
) {
    debug_assert_eq!(a_out.len(), x.len());
    for (bi, block) in x.chunks(128).enumerate() {
        let mut amax = 0.0f32;
        for &v in block {
            amax = amax.max(v.abs());
        }
        if amax < 1e-8 {
            amax = 1e-8;
        }
        let s_inv = 63.0f32 / amax;
        scale_out[bi] = amax / 63.0f32;
        let mut s: i32 = 0;
        for (i, &v) in block.iter().enumerate() {
            let r = (v * s_inv).round_ties_even().clamp(-63.0, 63.0) as i8;
            a_out[bi * 128 + i] = r;
            s += r as i32;
        }
        if let Some(sums) = sum_a_out.as_deref_mut() {
            sums[bi] = s;
        }
    }
}

/// Factored-centre epilogue for one 128-block: `s_row * unit * scale *
/// (dot - centre * sum_a)`. The integer `dot` is the caller-computed
/// `sum(q * a)` over the block; this is the shared float tail of the scalar,
/// CUDA and AVX2 paths.
pub fn epilogue_f32(code: CodeDesc, s_row: f32, scale: f32, dot: i32, sum_a: i32) -> f32 {
    s_row * code.unit() * scale * (dot as f32 - code.centre * sum_a as f32)
}

// ---------------------------------------------------------------------------
// fitq_manifest.json (container version 2)
// ---------------------------------------------------------------------------

pub const MANIFEST_NAME: &str = "fitq_manifest.json";
pub const MANIFEST_FORMAT: &str = "FITQ";
pub const TILE_ORDER_V2: &str = "input_major";
pub const SHARD_ALIGN_V2: usize = 16384;
pub const DATA_OFFSET_ALIGN_V2: usize = 256;

#[derive(Debug, Clone)]
pub struct ShardInfo {
    pub file: String,
    pub bytes: usize,
    pub data_offset: usize,
    pub sha256: String,
    pub group: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TensorRecord {
    pub kind: String,
    pub layer: i64,
    pub role: String,
    pub shape: Vec<usize>,
    pub parts: BTreeMap<String, String>,
    pub shard: usize,
    /// `packed` / `packedrow` only.
    pub code: Option<String>,
    /// Stored unit as an exactly-representable FP32 real (manifests write the
    /// full `f64` repr of the `f32` value).
    pub unit: Option<f32>,
    pub rot_in: Option<usize>,
    pub rot_out: Option<usize>,
    pub sign_in: Option<Option<String>>,
    pub tile_order: Option<String>,
    pub effort: Option<String>,
    pub dtype: Option<String>,
    pub n: Option<usize>,
    pub block: Option<usize>,
}

impl TensorRecord {
    /// The descriptor for a `packed`/`packedrow` record, if its code is one
    /// of the 15 supported codes.
    pub fn descriptor(&self) -> Option<CodeDesc> {
        self.code.as_deref().and_then(code_by_name)
    }
    /// Expected `(part_suffix, dtype, shape)` for a record, following the
    /// reference `_v2_st_part_spec`. The full safetensors name is
    /// `"{logical_name}{suffix}"`; the manifest composes it.
    pub fn part_spec(&self, part: &str) -> Option<(&'static str, &str, Vec<usize>)> {
        match (self.kind.as_str(), part) {
            ("packed", "streams") => {
                let c = self.descriptor()?;
                let (n, k) = (self.shape[0], self.shape[1]);
                Some((".streams", "U32", vec![k / 16, n / 16, c.w]))
            }
            ("packed", "s_row") => Some((".s_row", "F32", vec![self.shape[0]])),
            ("packed", "out_signs") => Some((".out_signs", "U32", vec![(self.shape[0] + 31) / 32])),
            ("plain8", "u8") => Some((".q", "U8", self.shape.clone())),
            ("plain8", "s_row") => Some((".s_row", "F32", vec![self.shape[0]])),
            ("int8row", "u8") => Some((".q", "U8", self.shape.clone())),
            ("int8row", "scale") => Some((".scales", "F16", vec![self.shape[0]])),
            ("packedrow", "streams") => {
                let c = self.descriptor()?;
                Some((".streams", "U32", vec![self.shape[0], packedrow_row_words(c, self.shape[1])]))
            }
            ("packedrow", "scale") => Some((".scales", "F16", vec![self.shape[0]])),
            // `exact` part name is the logical tensor name itself (FORMAT.md
            // §1.3: `data` -> `<w>`); the dtype is the record's own.
            ("exact", "data") => Some(("", self.dtype.as_deref().unwrap_or(""), self.shape.clone())),
            ("signs", "bits") => Some((".signs", "U32", vec![(self.n? + 31) / 32])),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct FitqManifest {
    pub version: u32,
    pub tile_order: String,
    pub snapshot: String,
    pub shards: Vec<ShardInfo>,
    pub tensors: BTreeMap<String, TensorRecord>,
    pub meta_partial: Option<Value>,
    pub raw_meta: Value,
}

impl FitqManifest {
    /// Parse and validate a `fitq_manifest.json` document. Validation mirrors
    /// the reference reader's structural checks (exact top-level keys,
    /// `version == 2`, `tile_order`, shard geometry, record kinds/codes,
    /// FP32-exact units, `packed` shape/part expectations). Hash/signature
    /// verification is intentionally left to the caller (it needs the raw
    /// bytes and the shard files); see [`verify_meta_signature`].
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let doc: Value = serde_json::from_slice(bytes).context("fitq_manifest.json: invalid JSON")?;
        let obj = doc.as_object().context("fitq_manifest.json: not a JSON object")?;
        let want: &[&str] = &["format", "meta", "tensors", "tile_order", "version"];
        anyhow::ensure!(
            obj.len() == want.len() && want.iter().all(|k| obj.contains_key(*k)),
            "fitq_manifest.json: top-level keys must be exactly {want:?}, got {:?}",
            obj.keys().collect::<Vec<_>>()
        );
        anyhow::ensure!(
            obj["format"].as_str() == Some(MANIFEST_FORMAT),
            "fitq_manifest.json: format must be {MANIFEST_FORMAT:?}"
        );
        let version = obj["version"].as_i64().context("fitq_manifest.json: version must be an integer")?;
        anyhow::ensure!(version == 2, "fitq_manifest.json: version {version} != 2");
        anyhow::ensure!(
            obj["tile_order"].as_str() == Some(TILE_ORDER_V2),
            "fitq_manifest.json: tile_order must be {TILE_ORDER_V2:?}"
        );
        let meta = obj["meta"].as_object().context("fitq_manifest.json: meta must be an object")?;
        let snapshot = meta.get("snapshot").and_then(Value::as_str).unwrap_or("2.0").to_string();
        anyhow::ensure!(
            snapshot == "2.0" || snapshot == "2.0-dev",
            "fitq_manifest.json: unsupported meta.snapshot {snapshot:?}"
        );
        let names = meta.get("names").and_then(Value::as_object).context("fitq_manifest.json: meta.names missing")?;
        anyhow::ensure!(
            names.len() == 4 && ["embedding", "experts", "head", "layers"].iter().all(|k| {
                names.get(*k).and_then(Value::as_str).is_some_and(|s| !s.is_empty())
            }),
            "fitq_manifest.json: meta.names must be non-empty strings for embedding/experts/head/layers"
        );
        let partial = meta.get("partial").context("fitq_manifest.json: meta.partial is required")?.clone();
        let shards = parse_shards(meta.get("shards").context("fitq_manifest.json: meta.shards missing")?)?;
        let tensors_obj = obj["tensors"].as_object().context("fitq_manifest.json: tensors must be an object")?;
        anyhow::ensure!(!tensors_obj.is_empty(), "fitq_manifest.json: tensors is empty");

        let mut tensors = BTreeMap::new();
        for (name, rec_v) in tensors_obj {
            let rec = parse_record(name, rec_v, shards.len())?;
            tensors.insert(name.clone(), rec);
        }
        Ok(FitqManifest {
            version: 2,
            tile_order: TILE_ORDER_V2.to_string(),
            snapshot,
            shards,
            tensors,
            meta_partial: Some(partial),
            raw_meta: Value::Object(meta.clone()),
        })
    }

    /// Load `fitq_manifest.json` from a checkpoint directory.
    pub fn load(dir: &Path) -> Result<Self> {
        Self::parse(&std::fs::read(dir.join(MANIFEST_NAME)).with_context(|| format!("read {}", dir.join(MANIFEST_NAME).display()))?)
    }

    /// Expected `(safetensors_name, dtype, shape)` for one part of a tensor.
    pub fn part_spec(&self, name: &str, part: &str) -> Result<(String, String, Vec<usize>)> {
        let rec = self.tensors.get(name).with_context(|| format!("manifest: no tensor {name}"))?;
        let (suffix, dtype, shape) = rec
            .part_spec(part)
            .with_context(|| format!("manifest: no part {part} for kind {} tensor {name}", rec.kind))?;
        Ok((format!("{name}{suffix}"), dtype.to_string(), shape))
    }

    /// Resolve one part of a tensor through an already-opened
    /// [`SafeTensors`] shard set. The safetensors name is the manifest's
    /// `parts` entry; the expected dtype/shape are checked when derivable.
    pub fn resolve_part<'a>(&self, st: &'a SafeTensors, name: &str, part: &str) -> Result<&'a crate::safetensors::StTensor> {
        let rec = self.tensors.get(name).with_context(|| format!("manifest: no tensor {name}"))?;
        let st_name = rec.parts.get(part).with_context(|| format!("manifest: {name} has no part {part}"))?;
        let t = st.get(st_name).with_context(|| format!("manifest: part {part} of {name} resolves to missing safetensors tensor {st_name}"))?;
        if let Ok((expected_name, expected_dtype, expected_shape)) = self.part_spec(name, part) {
            anyhow::ensure!(expected_name == *st_name, "manifest: part {part} of {name} is {st_name}, expected {expected_name}");
            anyhow::ensure!(t.dtype == expected_dtype, "manifest: part {part} of {name} dtype {} != {expected_dtype}", t.dtype);
            anyhow::ensure!(t.shape == expected_shape, "manifest: part {part} of {name} shape {:?} != {expected_shape:?}", t.shape);
        }
        Ok(t)
    }

    /// All `packed` records (the expert / dense linear weights), in name order.
    pub fn packed_records(&self) -> Vec<(&str, &TensorRecord)> {
        self.tensors
            .iter()
            .filter(|(_, r)| r.kind == "packed")
            .map(|(n, r)| (n.as_str(), r))
            .collect()
    }

    /// Distinct supported codes used by `packed` records, in ladder order.
    pub fn used_codes(&self) -> Vec<CodeDesc> {
        let mut seen: Vec<CodeDesc> = Vec::new();
        for (_, rec) in self.packed_records() {
            if let Some(c) = rec.descriptor() {
                if !seen.contains(&c) {
                    seen.push(c);
                }
            }
        }
        seen.sort_by_key(|c| CODES.iter().position(|x| x.name == c.name).unwrap_or(usize::MAX));
        seen
    }

    /// `packedrow` (SSD-only Engram) records, in name order.
    pub fn packedrow_records(&self) -> Vec<(&str, &TensorRecord)> {
        self.tensors
            .iter()
            .filter(|(_, r)| r.kind == "packedrow")
            .map(|(n, r)| (n.as_str(), r))
            .collect()
    }

    /// Total SSD bytes for all `packedrow` records (streams + FP16 scales).
    /// This is an SSD accounting number only — never VRAM or RAM.
    pub fn packedrow_ssd_total_bytes(&self) -> usize {
        self.packedrow_records().iter().map(|(_, r)| packedrow_ssd_bytes(r)).sum()
    }

    /// Total streams + `s_row` (+ `out_signs` when present) bytes for all
    /// non-Engram `packed` records — the GPU/RAM-resident weight budget.
    /// Engram `packedrow` records are excluded by construction.
    pub fn packed_gpu_bytes(&self) -> usize {
        self.packed_records()
            .iter()
            .filter(|(n, r)| !is_engram_tensor(n, &r.role))
            .map(|(_, r)| {
                let desc = r.descriptor().expect("packed record without supported code");
                let mut b = desc.matrix_bytes(r.shape[0], r.shape[1]);
                if r.rot_out.is_some_and(|x| x > 1) {
                    b += 4 * ((r.shape[0] + 31) / 32);
                }
                b
            })
            .sum()
    }
}

fn parse_shards(v: &Value) -> Result<Vec<ShardInfo>> {
    let arr = v.as_array().context("meta.shards must be an array")?;
    anyhow::ensure!(!arr.is_empty(), "meta.shards must be non-empty");
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for (i, sm) in arr.iter().enumerate() {
        let o = sm.as_object().with_context(|| format!("meta.shards[{i}] must be an object"))?;
        for k in o.keys() {
            anyhow::ensure!(
                ["file", "bytes", "data_offset", "sha256", "group"].contains(&k.as_str()),
                "meta.shards[{i}]: unknown key {k}"
            );
        }
        let file = sm["file"].as_str().with_context(|| format!("meta.shards[{i}].file must be a string"))?.to_string();
        anyhow::ensure!(
            file.ends_with(".safetensors") && !file.contains('/') && file != "." && file != "..",
            "meta.shards[{i}].file {file:?} must be a plain .safetensors filename"
        );
        anyhow::ensure!(!seen.contains(&file), "meta.shards[{i}].file {file} is duplicated");
        seen.push(file.clone());
        let bytes = sm["bytes"].as_u64().with_context(|| format!("meta.shards[{i}].bytes must be an integer"))? as usize;
        anyhow::ensure!(bytes > 0 && bytes % SHARD_ALIGN_V2 == 0, "meta.shards[{i}].bytes {bytes} must be a multiple of {SHARD_ALIGN_V2}");
        let data_offset = sm["data_offset"].as_u64().with_context(|| format!("meta.shards[{i}].data_offset must be an integer"))? as usize;
        anyhow::ensure!(
            data_offset % DATA_OFFSET_ALIGN_V2 == 0 && data_offset > 0 && data_offset < bytes,
            "meta.shards[{i}].data_offset {data_offset} must be {DATA_OFFSET_ALIGN_V2}-aligned and in (0, bytes)"
        );
        let sha256 = sm["sha256"].as_str().with_context(|| format!("meta.shards[{i}].sha256 must be a string"))?.to_string();
        anyhow::ensure!(
            sha256.len() == 64 && sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "meta.shards[{i}].sha256 must be 64 lowercase hex digits"
        );
        let group = sm.get("group").and_then(Value::as_str).map(str::to_string);
        out.push(ShardInfo { file, bytes, data_offset, sha256, group });
    }
    Ok(out)
}

const KIND_KEYS: &[(&str, &[&str])] = &[
    ("packed", &["code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"]),
    ("plain8", &["rot_in", "rot_out", "sign_in"]),
    ("int8row", &[]),
    ("packedrow", &["code", "effort", "unit"]),
    ("exact", &["dtype"]),
    ("signs", &["n", "block"]),
];

fn parse_record(name: &str, v: &Value, n_shards: usize) -> Result<TensorRecord> {
    let f = format!("tensors[{name}]");
    let rec = v.as_object().with_context(|| format!("{f}: not an object"))?;
    for k in ["kind", "layer", "role", "shape", "parts"] {
        anyhow::ensure!(rec.contains_key(k), "{f}: common key {k} missing");
    }
    let kind = rec["kind"].as_str().with_context(|| format!("{f}.kind must be a string"))?.to_string();
    let Some((_, kind_keys)) = KIND_KEYS.iter().find(|(k, _)| *k == kind) else {
        bail!("{f}.kind: unknown kind {kind:?}");
    };
    let layer = rec["layer"].as_i64().with_context(|| format!("{f}.layer must be an integer"))?;
    let role = rec["role"].as_str().with_context(|| format!("{f}.role must be a string"))?.to_string();
    let shape: Vec<usize> = rec["shape"]
        .as_array()
        .with_context(|| format!("{f}.shape must be an array"))?
        .iter()
        .map(|d| d.as_u64().with_context(|| format!("{f}.shape entries must be integers >= 0")).map(|d| d as usize))
        .collect::<Result<_>>()?;
    let parts_obj = rec["parts"].as_object().with_context(|| format!("{f}.parts must be an object"))?;
    anyhow::ensure!(!parts_obj.is_empty(), "{f}.parts must be non-empty");
    let mut parts = BTreeMap::new();
    for (pn, pv) in parts_obj {
        let s = pv.as_str().with_context(|| format!("{f}.parts[{pn}] must be a non-empty safetensors name"))?;
        anyhow::ensure!(!s.is_empty(), "{f}.parts[{pn}] must be non-empty");
        parts.insert(pn.clone(), s.to_string());
    }
    let shard = rec["shard"].as_u64().with_context(|| format!("{f}.shard must be an integer"))? as usize;
    anyhow::ensure!(shard < n_shards, "{f}.shard {shard} out of range for {n_shards} shards");

    // Extra keys must be exactly the kind's set (unknown keys are refused,
    // matching the reference reader).
    let mut want: Vec<&str> = vec!["kind", "layer", "role", "shape", "parts", "shard"];
    want.extend_from_slice(kind_keys);
    let extra: Vec<&String> = rec.keys().filter(|k| !want.contains(&k.as_str())).collect();
    anyhow::ensure!(extra.is_empty(), "{f}: unexpected key(s) {extra:?}");
    let missing: Vec<&&str> = want.iter().filter(|k| !rec.contains_key(**k)).collect();
    anyhow::ensure!(missing.is_empty(), "{f}: missing key(s) {missing:?}");

    let mut out = TensorRecord {
        kind: kind.clone(),
        layer,
        role,
        shape,
        parts,
        shard,
        code: None,
        unit: None,
        rot_in: None,
        rot_out: None,
        sign_in: None,
        tile_order: None,
        effort: None,
        dtype: None,
        n: None,
        block: None,
    };
    if kind == "packed" {
        anyhow::ensure!(
            rec["tile_order"].as_str() == Some(TILE_ORDER_V2),
            "{f}.tile_order must be {TILE_ORDER_V2:?}"
        );
        out.tile_order = Some(TILE_ORDER_V2.to_string());
    }
    if let Some(code) = rec.get("code") {
        let code = code.as_str().with_context(|| format!("{f}.code must be a string"))?;
        if code.starts_with('t') && ["t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"].contains(&code) {
            bail!("{f}.code: FITQ 1.0 code {code:?} is illegal in container version 2");
        }
        anyhow::ensure!(code_by_name(code).is_some(), "{f}.code: unsupported code {code:?} (expected one of the 15 fq codes)");
        out.code = Some(code.to_string());
    }
    if let Some(unit) = rec.get("unit") {
        let u = unit.as_f64().with_context(|| format!("{f}.unit must be a real number"))?;
        anyhow::ensure!(u.is_finite() && u > 0.0, "{f}.unit {u} must be finite and positive");
        // Real manifests write the FP32 value as its f64 expansion
        // (e.g. 0.12019883841276167 for bits 0x3DF6_2ACF), which is not
        // exactly representable as f64 round-trip; the code-unit check
        // below (unit bits == descriptor unit_bits) is the exact test.
        out.unit = Some(u as f32);
    }
    if let Some(effort) = rec.get("effort") {
        out.effort = Some(effort.as_str().with_context(|| format!("{f}.effort must be a string"))?.to_string());
    }
    for (key, field) in [("rot_in", &mut out.rot_in), ("rot_out", &mut out.rot_out)] {
        if let Some(v) = rec.get(key) {
            let n = v.as_u64().with_context(|| format!("{f}.{key} must be an integer"))? as usize;
            anyhow::ensure!(n.is_power_of_two(), "{f}.{key} {n} is not a power of two");
            *field = Some(n);
        }
    }
    if let Some(v) = rec.get("sign_in") {
        out.sign_in = Some(match v {
            Value::Null => None,
            Value::String(s) => Some(s.clone()),
            _ => bail!("{f}.sign_in must be a string or null"),
        });
    }
    if let Some(v) = rec.get("dtype") {
        out.dtype = Some(v.as_str().with_context(|| format!("{f}.dtype must be a string"))?.to_string());
    }
    if let Some(v) = rec.get("n") {
        out.n = Some(v.as_u64().with_context(|| format!("{f}.n must be an integer"))? as usize);
    }
    if let Some(v) = rec.get("block") {
        out.block = Some(v.as_u64().with_context(|| format!("{f}.block must be an integer"))? as usize);
    }

    // Shape / rotation / unit-vs-code invariants for matrix kinds.
    if kind == "packed" || kind == "plain8" {
        anyhow::ensure!(
            out.shape.len() == 2 && out.shape.iter().all(|d| *d >= 16 && d % 16 == 0),
            "{f}.shape {:?} is not [N, K] with N, K positive multiples of 16",
            out.shape
        );
        for (side, dim) in [("rot_in", out.shape[1]), ("rot_out", out.shape[0])] {
            let Some(b) = (if side == "rot_in" { out.rot_in } else { out.rot_out }) else { continue };
            anyhow::ensure!(b.is_power_of_two() && dim % b == 0, "{f}.{side} {b} is not a power of two dividing {dim}");
        }
        if kind == "packed" {
            // Expected parts for a packed matrix.
            let want_parts: Vec<&str> = if out.rot_out.is_some_and(|r| r > 1) {
                vec!["streams", "s_row", "out_signs"]
            } else {
                vec!["streams", "s_row"]
            };
            for p in &want_parts {
                anyhow::ensure!(out.parts.contains_key(*p), "{f}.parts: missing {p}");
            }
        }
    }
    if kind == "packed" || kind == "packedrow" {
        if let (Some(unit), Some(code)) = (out.unit, out.code.as_deref()) {
            if let Some(desc) = code_by_name(code) {
                anyhow::ensure!(
                    unit.to_bits() == desc.unit_bits,
                    "{f}.unit {unit} does not match code {code} unit bits {:#010x}",
                    desc.unit_bits
                );
            }
        }
    }
    if kind == "packedrow" {
        anyhow::ensure!(
            out.shape.len() == 2 && out.shape[0] >= 1 && out.shape[1] % 32 == 0,
            "{f}.shape {:?} is not [R, d] with d a multiple of 32",
            out.shape
        );
        if let Some(desc) = out.descriptor() {
            if desc.v == 16 {
                anyhow::ensure!(out.shape[1] % 64 == 0, "{f}.shape d={} is not a multiple of 64 for V=16 code", out.shape[1]);
            }
            // Tail-ring validity (FORMAT.md §3): `(r/V) * kS_c >= L` and
            // `(r/V) % 4 == 0`; full 256-value pieces are always valid.
            let r = out.shape[1] % 256;
            if r > 0 {
                let n_steps = r / desc.v;
                anyhow::ensure!(
                    r % desc.v == 0 && n_steps * desc.k_s_c >= desc.l && n_steps % 4 == 0,
                    "{f}.shape tail r={r} is not a valid ring for {} (n_steps={n_steps}, kS_c={}, L={})",
                    desc.name, desc.k_s_c, desc.l
                );
            }
        }
    }
    if kind == "exact" {
        const DTYPES: &[&str] = &[
            "BOOL", "U8", "I8", "U16", "I16", "U32", "I32", "U64", "I64", "F16", "BF16", "F32", "F64",
            "F8_E4M3", "F8_E5M2",
        ];
        anyhow::ensure!(
            out.dtype.as_deref().is_some_and(|d| DTYPES.contains(&d)),
            "{f}.dtype {:?} is not a v2 exact dtype",
            out.dtype
        );
        anyhow::ensure!(
            !out.shape.is_empty() && out.shape.iter().product::<usize>() >= 1,
            "{f}.shape {:?} has no elements",
            out.shape
        );
    }
    if kind == "signs" {
        let (n, b) = (out.n, out.block);
        anyhow::ensure!(n.is_some_and(|n| n >= 1) && b.is_some_and(|b| b.is_power_of_two()), "{f}: signs need n >= 1 and a power-of-two block");
        anyhow::ensure!(out.shape.len() == 1 && out.shape[0] == n.unwrap_or(0), "{f}: signs shape must be [n]");
        anyhow::ensure!(out.shape[0] % b.unwrap_or(1) == 0, "{f}: block must divide n");
    }
    Ok(out)
}

/// Verify `meta.signature` over the raw manifest bytes: the signature is the
/// SHA-256 of the manifest text with the 64 signature hex digits replaced by
/// zeros (the reference reader's rule). The digest is computed with a tiny
/// dependency-free SHA-256 implementation to keep `dsx-core` free of a new
/// crypto dependency for this prototype.
pub fn verify_meta_signature(bytes: &[u8]) -> Result<bool> {
    let text = String::from_utf8_lossy(bytes).into_owned();
    let doc: Value = serde_json::from_str(&text).context("fitq_manifest.json: invalid JSON")?;
    let sig = doc["meta"]["signature"].as_str().context("meta.signature missing")?;
    anyhow::ensure!(sig.len() == 64 && sig.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "meta.signature must be 64 lowercase hex digits");
    // Locate the signature value in the raw text (last occurrence of the hex
    // string in quotes); replace exactly those 64 characters with zeros.
    let needle = format!("\"{sig}\"");
    let Some(pos) = text.rfind(&needle) else {
        bail!("meta.signature value not found in raw manifest text");
    };
    let mut mutated = text.into_bytes();
    let start = pos + 1;
    for b in &mut mutated[start..start + 64] {
        *b = b'0';
    }
    Ok(sha256_hex(&mutated) == sig)
}

fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

// ---------------------------------------------------------------------------
// Engram residency guard
// ---------------------------------------------------------------------------

/// True for Engram / per-layer embedding tables. They are always SSD-backed
/// (host-side n-gram lookup, layers 1 and 14 in the reference model) and must
/// never be counted against VRAM or RAM expert budgets. The 2.60bpw
/// checkpoint stores them as `packedrow` (`role == "table"`, shards 53–54)
/// under `layers.<l>.engram.embed.weight` — the name test catches those;
/// `role == "table"` alone does not (other tables could be RAM-resident).
pub fn is_engram_tensor(name: &str, role: &str) -> bool {
    let n = name.to_ascii_lowercase();
    let r = role.to_ascii_lowercase();
    n.contains("engram") || r.contains("engram") || r == "ple" || n.contains(".ple.")
}

/// True for `packedrow` records: Engram tables decoded on demand from SSD
/// (`pread`/mmap), never resident in VRAM or RAM.
pub fn is_packedrow_ssd_tensor(rec: &TensorRecord) -> bool {
    rec.kind == "packedrow"
}

/// SSD byte cost of a `packedrow` record (streams + FP16 scales), for
/// reporting only — never a VRAM/RAM budget.
pub fn packedrow_ssd_bytes(rec: &TensorRecord) -> usize {
    let desc = rec.descriptor().expect("packedrow without supported code");
    rec.shape[0] * (packedrow_row_words(desc, rec.shape[1]) * 4 + 2)
}

/// Split manifest tensors into `(experts, engram)` name lists. Experts are
/// `packed` records that are not Engram; Engram tensors are identified by
/// name/role regardless of kind. Other tensors (attention, norms, embeddings)
/// are in neither list.
pub fn split_engram_and_experts(manifest: &FitqManifest) -> (Vec<String>, Vec<String>) {
    let mut experts = Vec::new();
    let mut engram = Vec::new();
    for (name, rec) in &manifest.tensors {
        if is_engram_tensor(name, &rec.role) {
            engram.push(name.clone());
        } else if rec.kind == "packed" {
            experts.push(name.clone());
        }
    }
    (experts, engram)
}

/// Assert that none of `expert_names` is an Engram tensor. Call before using
/// a name list for a VRAM/RAM expert budget calculation.
pub fn assert_engram_excluded(manifest: &FitqManifest, expert_names: &[String]) -> Result<()> {
    for name in expert_names {
        let rec = manifest.tensors.get(name).with_context(|| format!("expert list names unknown tensor {name}"))?;
        anyhow::ensure!(
            !is_engram_tensor(name, &rec.role),
            "Engram tensor {name} (role {}) must stay SSD-backed and out of VRAM/RAM expert budgets",
            rec.role
        );
    }
    Ok(())
}

/// Payload + `s_row` bytes for the `packed` experts in `expert_names`
/// (Engram tensors are rejected via [`assert_engram_excluded`]).
pub fn expert_budget_bytes(manifest: &FitqManifest, expert_names: &[String]) -> Result<usize> {
    assert_engram_excluded(manifest, expert_names)?;
    let mut total = 0usize;
    for name in expert_names {
        let rec = &manifest.tensors[name];
        let desc = rec.descriptor().with_context(|| format!("expert {name} has no supported FITQ code"))?;
        total += desc.matrix_bytes(rec.shape[0], rec.shape[1]);
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fitq2_vectors::GOLDEN;

    fn desc(name: &str) -> CodeDesc {
        code_by_name(name).unwrap()
    }

    #[test]
    fn descriptor_table_matches_audit() {
        // (name, mode, V, L, kS_c, f_bits, sc, delta, W, centre, unit bits, bytes_per_tile)
        let expected = [
            ("fq0p5", 19, 16, 32, 8, 0, 1, 0, 4, 1.5f32, 0x3F40_BFF2u32, 16),
            ("fq0p75", 17, 16, 32, 12, 0, 1, 0, 6, 1.0, 0x3FA4_3882, 24),
            ("fq1", 16, 8, 32, 8, 0, 1, 0, 8, 7.5, 0x3E56_958A, 32),
            ("fq1p25", 1, 8, 32, 10, 0, 1, 0, 10, 15.0, 0x3E18_AD25, 40),
            ("fq1p5", 1, 8, 32, 12, 0, 1, 0, 12, 15.0, 0x3E19_EED5, 48),
            ("fq1p75", 1, 4, 32, 7, 0, 1, 0, 14, 15.0, 0x3E24_ED9B, 56),
            ("fq2", 2, 4, 32, 8, 0, 1, 0, 16, 22.5, 0x3E00_4030, 64),
            ("fq2p5", 2, 4, 32, 10, 0, 1, 0, 20, 22.5, 0x3E05_617A, 80),
            ("fq3", 1, 4, 32, 8, 1, 1, 8, 24, 19.0, 0x3E18_A01C, 96),
            ("fq3p5", 1, 4, 24, 6, 2, 1, 4, 28, 21.0, 0x3E14_F4B8, 112),
            ("fq4", 2, 4, 32, 8, 2, 1, 4, 32, 28.5, 0x3DF6_2ACF, 128),
            ("fq4p5", 2, 4, 32, 10, 2, 1, 4, 36, 28.5, 0x3DFC_E181, 144),
            ("fq5", 2, 4, 32, 8, 3, 4, 7, 40, 114.5, 0x3D07_3D59, 160),
            ("fq5p5", 2, 4, 24, 6, 4, 3, 4, 44, 97.5, 0x3D1D_DC2B, 176),
            ("fq6", 3, 4, 32, 8, 4, 3, 4, 48, 120.0, 0x3D11_6618, 192),
        ];
        assert_eq!(CODES.len(), expected.len());
        for (got, exp) in CODES.iter().zip(expected) {
            assert_eq!(
                (got.name, got.mode_id, got.v, got.l, got.k_s_c, got.f_bits, got.sc, got.delta, got.w, got.centre, got.unit_bits, got.bytes_per_tile()),
                exp,
                "descriptor mismatch for {}",
                got.name
            );
            assert_eq!(got.k_s(), got.k_s_c + got.v * got.f_bits);
            assert_eq!(got.n_steps_full() * got.v, 256);
            // A full tile is exactly `ring_word_counts(256)` words.
            let (wc, wf) = got.ring_word_counts(256);
            assert_eq!(wc + wf, got.w, "{}: wc+wf != W", got.name);
            // q range from FORMAT.md §2.
            assert!(max_q(*got) <= 240);
        }
        // The 2.60bpw checkpoint's 13 non-Engram codes + fq4p5 are all present.
        for name in ["fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq5", "fq5p5", "fq6", "fq4p5"] {
            assert!(code_by_name(name).is_some(), "{name} missing");
        }
        assert_eq!(code_by_name("t2"), None, "FITQ 1.0 codes are refused");
        assert_eq!(code_by_name("fq9"), None);
        assert_eq!(code_by_unit_bits(0x3E56_958A).map(|c| c.name), Some("fq1"));
        assert_eq!(code_by_unit_bits(0x3D11_6618).map(|c| c.name), Some("fq6"));
        // Only fq5/fq5p5/fq6 exceed 127 (signed-s8 xor lowering).
        assert_eq!(CODES.iter().filter(|c| needs_s8_xor(**c)).map(|c| c.name).collect::<Vec<_>>(), vec!["fq5", "fq5p5", "fq6"]);
    }

    #[test]
    fn bytes_per_expert_matches_audit() {
        // DeepSeek-V4.1 expert: D=5120, I=2304 -> 138,240 tiles + 38,912 B s_row.
        assert_eq!(desc("fq0p5").bytes_per_expert(5120, 2304), 2_250_752);
        assert_eq!(desc("fq0p75").bytes_per_expert(5120, 2304), 3_356_672);
        assert_eq!(desc("fq1").bytes_per_expert(5120, 2304), 4_462_592);
        assert_eq!(desc("fq1p5").bytes_per_expert(5120, 2304), 6_674_432);
        assert_eq!(desc("fq2").bytes_per_expert(5120, 2304), 8_886_272);
        // Dominant 2.60bpw codes (same geometry).
        assert_eq!(desc("fq3").bytes_per_expert(5120, 2304), 13_309_952);
        assert_eq!(desc("fq2p5").bytes_per_expert(5120, 2304), 11_098_112);
        assert_eq!(desc("fq3p5").bytes_per_expert(5120, 2304), 15_521_792);
    }

    #[test]
    fn golden_decode_ring_all_15_codes() {
        // Every code has at least one 256-value tile vector.
        for code in CODES {
            assert!(GOLDEN.iter().any(|g| g.code == code.name && g.ring_vals == 256), "no 256 vector for {}", code.name);
        }
        for g in GOLDEN {
            let c = desc(g.code);
            let mut q = vec![0u8; g.ring_vals];
            decode_ring_v2(c, g.words, g.ring_vals, &mut q);
            assert_eq!(q.as_slice(), g.q, "{} ring_vals={}", g.code, g.ring_vals);
            assert_eq!(check_pad_bits(c, g.words, g.ring_vals), 0, "{} pad bits", g.code);
            assert!(g.q.iter().all(|&v| v <= max_q(c)), "{} q exceeds max_q", g.code);
        }
    }

    #[test]
    fn golden_decode_tile_all_15_codes() {
        // `decode_tile_f32` (fast path, incl. f_bits > 0 and L=24) agrees
        // with the scalar ring decoder on every full tile.
        for g in GOLDEN.iter().filter(|g| g.ring_vals == 256) {
            let c = desc(g.code);
            let q = decode_tile_q(c, g.words);
            assert_eq!(q.as_slice(), g.q, "{} decode_tile_q", g.code);
            let mut ring = vec![0u8; 256];
            decode_ring_v2(c, g.words, 256, &mut ring);
            assert_eq!(q.as_slice(), ring.as_slice(), "{} tile vs ring", g.code);
        }
    }

    #[test]
    fn packedrow_golden_fq6() {
        use crate::fitq2_vectors::PACKEDROW_GOLDEN;
        let c = desc(PACKEDROW_GOLDEN.code);
        assert_eq!(packedrow_row_words(c, PACKEDROW_GOLDEN.ring_vals), PACKEDROW_GOLDEN.words.len());
        assert_eq!(packedrow_row_words(c, 256), c.w);
        // Real Engram rows are d=256: one full piece, no tail.
        assert_eq!(packedrow_row_words(c, 256), 48);
        assert_eq!(decode_packed_row_q(c, PACKEDROW_GOLDEN.words, PACKEDROW_GOLDEN.ring_vals).as_slice(), PACKEDROW_GOLDEN.q);
        // f32 dequant: ((q - centre) * unit) * scale.
        let scale = 0.01f32;
        let w = decode_packed_row_f32(c, PACKEDROW_GOLDEN.words, PACKEDROW_GOLDEN.ring_vals, scale);
        assert_eq!(w.len(), PACKEDROW_GOLDEN.ring_vals);
        assert_eq!(w[0].to_bits(), (((PACKEDROW_GOLDEN.q[0] as f32 - c.centre) * c.unit()) * scale).to_bits());
        assert!(w.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn golden_decode_ring_all_vectors() {
        // Superseded by `golden_decode_ring_all_15_codes` (same loop, plus
        // per-code coverage and max_q assertions); kept as the original
        // five-code smoke test.
        for g in GOLDEN.iter().filter(|g| ["fq0p5", "fq0p75", "fq1", "fq1p5", "fq2"].contains(&g.code)) {
            let c = desc(g.code);
            let mut q = vec![0u8; g.ring_vals];
            decode_ring_v2(c, g.words, g.ring_vals, &mut q);
            assert_eq!(q.as_slice(), g.q, "{} ring_vals={}", g.code, g.ring_vals);
            assert_eq!(check_pad_bits(c, g.words, g.ring_vals), 0, "{} pad bits", g.code);
        }
    }

    #[test]
    fn decode_tile_f32_rejects_pad_bits() {
        // fq0p5 256: n_steps=16, kS_c=8 -> cpad = 32*4 - 128 = 0; use fq0p5/64:
        // n_steps=4, wc=1, cpad = 32 - 32 = 0. Pick fq1/160 instead:
        // n_steps=20, wc=5, cpad = 160-160 = 0. All golden rings are pad-clean;
        // flip a low pad bit where cpad > 0: fq0p75/192: n_steps=12, wc=5,
        // cpad = 160 - 144 = 16 -> low 16 bits of last coarse word are pad.
        let g = GOLDEN.iter().find(|g| g.code == "fq0p75" && g.ring_vals == 192).unwrap();
        let mut words = g.words.to_vec();
        let last = words.len() - 1; words[last] |= 1;
        assert_eq!(check_pad_bits(desc("fq0p75"), &words, 192), -2);
        assert_eq!(check_pad_bits(desc("fq0p75"), g.words, 192), 0);
    }

    #[test]
    fn a8_quantizer_ties_to_even_and_zero_floor() {
        // Block 1: ties at .5 (nearbyint semantics), block 2: all zero -> floor.
        let mut x = vec![0.0f32; 256];
        x[0] = 127.0;
        x[1] = 0.5;
        x[2] = 1.5;
        x[3] = 2.5;
        x[4] = -0.5;
        x[5] = -1.5;
        x[6] = -2.5;
        x[7] = -127.0;
        let mut a = vec![0i8; 256];
        let mut s = [0.0f32; 2];
        let mut sums = [0i32; 2];
        quantize_a8_block128(&x, &mut a, &mut s, Some(&mut sums));
        // amax = 127 -> s_inv = 1, so ties round to even directly.
        assert_eq!(&a[..8], &[127, 0, 2, 2, 0, -2, -2, -127]);
        assert_eq!(s[0].to_bits(), f32::from_bits(0x3F80_0000).to_bits(), "127/127 = 1.0");
        assert_eq!(s[1], 1e-8 / 127.0);
        assert_eq!(sums[1], 0);
    }

    fn unit_json(name: &str) -> serde_json::Number {
        // Write the exact f64 repr of the FP32 unit, as real manifests do.
        let bits = desc(name).unit_bits;
        serde_json::Number::from_f64(f32::from_bits(bits) as f64).unwrap()
    }

    fn sample_manifest() -> String {
        let fq1 = unit_json("fq1");
        let fq0p5 = unit_json("fq0p5");
        format!(
            r#"{{
  "format": "FITQ",
  "meta": {{
    "snapshot": "2.0",
    "partial": null,
    "names": {{"embedding": "model.embed_tokens", "experts": "model.layers", "head": "lm_head", "layers": "model.layers"}},
    "shards": [{{"file": "model-00000-of-00001.safetensors", "bytes": 16384, "data_offset": 256, "sha256": "{sha}"}}]
  }},
  "tensors": {{
    "model.layers.0.mlp.experts.0.gate_up_proj": {{"kind": "packed", "layer": 0, "role": "expert", "shape": [32, 32], "parts": {{"streams": "model.layers.0.mlp.experts.0.gate_up_proj.streams", "s_row": "model.layers.0.mlp.experts.0.gate_up_proj.s_row"}}, "shard": 0, "code": "fq1", "effort": "1x", "unit": {fq1}, "rot_in": 1, "rot_out": 1, "sign_in": null, "tile_order": "input_major"}},
    "model.layers.0.mlp.experts.1.down_proj": {{"kind": "packed", "layer": 0, "role": "expert", "shape": [16, 16], "parts": {{"streams": "model.layers.0.mlp.experts.1.down_proj.streams", "s_row": "model.layers.0.mlp.experts.1.down_proj.s_row"}}, "shard": 0, "code": "fq0p5", "effort": "1x", "unit": {fq0p5}, "rot_in": 1, "rot_out": 1, "sign_in": null, "tile_order": "input_major"}},
    "model.layers.1.engram.table": {{"kind": "int8row", "layer": 1, "role": "engram", "shape": [4, 16], "parts": {{"u8": "model.layers.1.engram.table.q", "scale": "model.layers.1.engram.table.scales"}}, "shard": 0}}
  }},
  "tile_order": "input_major",
  "version": 2
}}"#,
            sha = "0".repeat(64)
        )
    }

    #[test]
    fn manifest_parses_and_resolves_packed_parts() {
        let m = FitqManifest::parse(sample_manifest().as_bytes()).unwrap();
        assert_eq!(m.version, 2);
        assert_eq!(m.shards.len(), 1);
        assert_eq!(m.used_codes().iter().map(|c| c.name).collect::<Vec<_>>(), vec!["fq0p5", "fq1"]);
        let (name, dtype, shape) = m.part_spec("model.layers.0.mlp.experts.0.gate_up_proj", "streams").unwrap();
        assert_eq!(name, "model.layers.0.mlp.experts.0.gate_up_proj.streams");
        assert_eq!(dtype, "U32");
        assert_eq!(shape, vec![2, 2, 8]);
        let (experts, engram) = split_engram_and_experts(&m);
        assert!(engram.contains(&"model.layers.1.engram.table".to_string()));
        assert_eq!(experts.len(), 2);
        assert_engram_excluded(&m, &experts).unwrap();
        // fq1 [32,32]: 4 tiles * 32 B + 128 B s_row = 256; fq0p5 [16,16]: 16 + 64 = 80.
        assert_eq!(expert_budget_bytes(&m, &experts).unwrap(), 256 + 80);
        // Refusing Engram in the expert list is the hard constraint.
        assert!(expert_budget_bytes(&m, &[engram[0].clone()]).is_err());
        assert!(assert_engram_excluded(&m, &[engram[0].clone()]).is_err());
    }

    #[test]
    fn manifest_rejects_bad_version_tile_order_and_codes() {
        let bad_version = sample_manifest().replace("\"version\": 2", "\"version\": 1");
        assert!(FitqManifest::parse(bad_version.as_bytes()).is_err());
        let bad_order = sample_manifest().replace("\"tile_order\": \"input_major\"", "\"tile_order\": \"row_major\"");
        assert!(FitqManifest::parse(bad_order.as_bytes()).is_err());
        let legacy = sample_manifest().replace("\"code\": \"fq1\"", "\"code\": \"t2\"");
        assert!(FitqManifest::parse(legacy.as_bytes()).is_err());
        // fq3 is now a supported code: swapping the code *and* its unit
        // must parse; swapping only the code must fail the unit check.
        let unsupported = sample_manifest().replace("\"code\": \"fq1\"", "\"code\": \"fq9\"");
        assert!(FitqManifest::parse(unsupported.as_bytes()).is_err());
        let fq3_only_code = sample_manifest().replace("\"code\": \"fq1\"", "\"code\": \"fq3\"");
        assert!(FitqManifest::parse(fq3_only_code.as_bytes()).is_err());
        let wrong_unit = sample_manifest().replace(&unit_json("fq1").to_string(), &unit_json("fq0p5").to_string());
        assert!(FitqManifest::parse(wrong_unit.as_bytes()).is_err());
        let missing_key = sample_manifest().replace("\"tile_order\": \"input_major\",", "");
        assert!(FitqManifest::parse(missing_key.as_bytes()).is_err());
    }

    #[test]
    fn manifest_parses_packedrow_engram_as_ssd_only() {
        // Shape of the real 2.60bpw Engram records: `packedrow` fq6,
        // `role = "table"`, `d = 256` (one full piece), shard 52/53.
        let man = format!(
            r#"{{
  "format": "FITQ",
  "meta": {{
    "snapshot": "2.0-dev",
    "partial": null,
    "names": {{"embedding": "embed.weight", "experts": "ffn.experts", "head": "head.weight", "layers": "layers."}},
    "shards": [
      {{"file": "model-00001-of-00054.safetensors", "bytes": 16384, "data_offset": 256, "sha256": "{sha}"}},
      {{"file": "model-00053-of-00054.safetensors", "bytes": 16384, "data_offset": 256, "sha256": "{sha}"}}
    ]
  }},
  "tensors": {{
    "layers.1.engram.embed.weight": {{"kind": "packedrow", "layer": 1, "role": "table", "shape": [384006168, 256], "parts": {{"scale": "layers.1.engram.embed.weight.scales", "streams": "layers.1.engram.embed.weight.streams"}}, "shard": 1, "code": "fq6", "effort": "1x", "unit": {fq6}}},
    "layers.0.mlp.experts.0.gate_up_proj": {{"kind": "packed", "layer": 0, "role": "experts", "shape": [32, 32], "parts": {{"streams": "layers.0.mlp.experts.0.gate_up_proj.streams", "s_row": "layers.0.mlp.experts.0.gate_up_proj.s_row"}}, "shard": 0, "code": "fq3", "effort": "1x", "unit": {fq3}, "rot_in": 1, "rot_out": 1, "sign_in": null, "tile_order": "input_major"}}
  }},
  "tile_order": "input_major",
  "version": 2
}}"#,
            sha = "0".repeat(64),
            fq6 = unit_json("fq6"),
            fq3 = unit_json("fq3"),
        );
        let m = FitqManifest::parse(man.as_bytes()).unwrap();
        assert_eq!(m.shards.len(), 2);
        let (name, dtype, shape) = m.part_spec("layers.1.engram.embed.weight", "streams").unwrap();
        assert_eq!((name.as_str(), dtype.as_str(), shape), ("layers.1.engram.embed.weight.streams", "U32", vec![384006168usize, 48]));
        let (experts, engram) = split_engram_and_experts(&m);
        assert_eq!(engram, vec!["layers.1.engram.embed.weight".to_string()]);
        assert_eq!(experts, vec!["layers.0.mlp.experts.0.gate_up_proj".to_string()]);
        assert!(assert_engram_excluded(&m, &experts).is_ok());
        // SSD accounting only: 384006168 rows * (48*4 + 2) bytes; the
        // packed GPU budget excludes the Engram record entirely.
        assert_eq!(m.packedrow_ssd_total_bytes(), 384006168 * 194);
        assert_eq!(m.packed_gpu_bytes(), 4 * 96 + 128); // fq3: 4 tiles * 96 B + 128 B s_row
        assert_eq!(m.packedrow_records().len(), 1);
        // An `exact` record: part name is the logical name, dtype is its own.
        let (name, dtype, shape) = m
            .tensors
            .get("layers.0.mlp.experts.0.gate_up_proj")
            .unwrap()
            .part_spec("streams")
            .map(|(s, d, sh)| (format!("layers.0.mlp.experts.0.gate_up_proj{s}"), d, sh))
            .unwrap();
        assert_eq!((name.as_str(), dtype, shape), ("layers.0.mlp.experts.0.gate_up_proj.streams", "U32", vec![2, 2, 24]));
    }

    #[test]
    fn real_morrowmake_260bpw_manifest_if_present() {
        let Some(path) = std::env::var_os("FITQ2_MANIFEST") else { return };
        let bytes = std::fs::read(&path).unwrap();
        let m = FitqManifest::parse(&bytes).unwrap();
        assert_eq!(m.shards.len(), 54);
        assert_eq!(m.tensors.len(), 48_920);
        assert_eq!(m.packed_records().len(), 31_066);
        assert_eq!(m.packedrow_records().len(), 2);
        assert!(m.packedrow_records().iter().all(|(n, r)| n.contains("engram") && r.code.as_deref() == Some("fq6") && r.shard >= 52));
        assert_eq!(m.packedrow_ssd_total_bytes(), 148_996_432_900);
        assert_eq!(m.packed_gpu_bytes(), 178_041_621_552);
        let codes = m.used_codes().iter().map(|c| c.name).collect::<Vec<_>>();
        assert_eq!(codes, vec!["fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq5", "fq5p5", "fq6"]);
        // Every packed record resolves a part spec; Engram split is exact.
        for (name, rec) in m.packed_records() {
            assert!(rec.part_spec("streams").is_some(), "{name}");
        }
        let (experts, engram) = split_engram_and_experts(&m);
        // 10 Engram-named records (2 packedrow tables + k/q/wkv/signs);
        // only the 2 packedrow tables are SSD-only. All 10 are excluded
        // from the expert (GPU) set by name.
        assert_eq!(engram.len(), 10);
        assert!(engram.iter().all(|n| n.contains("engram")));
        assert_eq!(m.packedrow_records().len(), 2);
        assert!(assert_engram_excluded(&m, &experts).is_ok());
        // Shards 53/54 are the tables (Engram) shards.
        assert_eq!(m.shards[52].file, "model-00053-of-00054.safetensors");
        assert_eq!(m.shards[53].file, "model-00054-of-00054.safetensors");
    }

    #[test]
    fn sha256_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }
}
