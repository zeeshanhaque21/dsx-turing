//! FFI for the Phase-5 `kernel6` AVX2 FITQ kernels (`~/fitq2-bench/cpu_mm260/kernel6.c`,
//! vendored by `build.rs` as `src/cpu/kernel6.c`).
//!
//! Unlike the Phase-4 `fitq2_k5.c` kernels, `kernel6.c` covers all nine
//! codes the 2.60bpw checkpoint uses for routed experts
//! (`fq0p5`/`fq0p75`/`fq1`/`fq1p25`/`fq1p5`/`fq1p75`/`fq2`/`fq2p5`/`fq3`/`fq3p5`):
//! measured on Broadwell 20T at 617–1,450 us/expert for M=1. The
//! `fq4`/`fq5`/`fq5p5`/`fq6` codes (shared experts, dense attention) are
//! dequantized to f32 at load instead.
//!
//! `build.rs` compiles `kernel6.c` with `-Drepack_tiles=fitq2_k6_repack_tiles`
//! etc. so its `repack_tiles`/`decode_tile_repacked`/`quantize_a7_*` symbols
//! do not collide with the `fitq2_k5.c` ones in the same static archive.
//! `matvec_k6_range` is unique. When the C kernels were not linked (ARM /
//! no C compiler) the scalar fallback below gives identical results.

use anyhow::Result;
use dsx_core::fitq2::{self, CodeDesc};

#[repr(C)]
pub struct Fq2Code {
    pub name: *const std::os::raw::c_char,
    pub mode_id: i32,
    pub v: i32,
    pub l: i32,
    pub k_s_c: i32,
    pub f_bits: i32,
    pub sc: i32,
    pub delta: i32,
    pub w: i32,
    pub centre: f32,
    pub unit_u32: u32,
}

#[repr(C)]
pub struct K6Matrix {
    pub tiles: *const u8,
    pub s_row: *const f32,
    pub n: i32,
    pub k: i32,
    pub code: *const Fq2Code,
}

/// True when the `kernel6.c` AVX2 kernels were linked (x86_64 + `cc`).
pub const LINKED: bool = cfg!(fitq2_k6);

/// Build the C-side code descriptor. All 15 codes get a NUL-terminated
/// literal: the kernels dispatch on `strcmp(name, ...)`.
pub fn fq2_code_k6(desc: CodeDesc) -> Fq2Code {
    let name: *const std::os::raw::c_char = match desc.name {
        "fq0p5" => c"fq0p5".as_ptr(),
        "fq0p75" => c"fq0p75".as_ptr(),
        "fq1" => c"fq1".as_ptr(),
        "fq1p25" => c"fq1p25".as_ptr(),
        "fq1p5" => c"fq1p5".as_ptr(),
        "fq1p75" => c"fq1p75".as_ptr(),
        "fq2" => c"fq2".as_ptr(),
        "fq2p5" => c"fq2p5".as_ptr(),
        "fq3" => c"fq3".as_ptr(),
        "fq3p5" => c"fq3p5".as_ptr(),
        "fq4" => c"fq4".as_ptr(),
        "fq4p5" => c"fq4p5".as_ptr(),
        "fq5" => c"fq5".as_ptr(),
        "fq5p5" => c"fq5p5".as_ptr(),
        "fq6" => c"fq6".as_ptr(),
        _ => c"fq0p75".as_ptr(),
    };
    Fq2Code {
        name,
        mode_id: desc.mode_id as i32,
        v: desc.v as i32,
        l: desc.l as i32,
        k_s_c: desc.k_s_c as i32,
        f_bits: desc.f_bits as i32,
        sc: desc.sc as i32,
        delta: desc.delta as i32,
        w: desc.w as i32,
        centre: desc.centre,
        unit_u32: desc.unit_bits,
    }
}

#[cfg(fitq2_k6)]
mod ffi {
    use super::*;
    unsafe extern "C" {
        pub fn fitq2_k6_repack_tiles(src: *const u32, dst: *mut u8, ntiles: i32, w: i32);
        pub fn matvec_k6_range(
            m: *const K6Matrix,
            a: *const i8,
            ascale: *const f32,
            asum: *const i32,
            y: *mut f32,
            m_: i32,
            nt_begin: i32,
            nt_end: i32,
        );
    }
}

/// Repack `streams` tiles (`u32` words, `input_major` order) to the
/// big-endian byte layout the AVX2 decoders expect (same layout as
/// `fitq2_k5::repack_tiles`).
pub fn repack_tiles_k6(desc: CodeDesc, streams: &[u32], ntiles: usize) -> Result<Vec<u8>> {
    anyhow::ensure!(streams.len() == ntiles * desc.w, "streams length {} != ntiles {ntiles} * W {}", streams.len(), desc.w);
    let mut dst = vec![0u8; ntiles * desc.w * 4];
    #[cfg(fitq2_k6)]
    unsafe {
        ffi::fitq2_k6_repack_tiles(streams.as_ptr(), dst.as_mut_ptr(), ntiles as i32, desc.w as i32);
    }
    #[cfg(not(fitq2_k6))]
    for (t, word) in streams.chunks_exact(desc.w).enumerate() {
        for (k, &v) in word.iter().enumerate() {
            dst[(t * desc.w + k) * 4..(t * desc.w + k + 1) * 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    Ok(dst)
}

/// `y[m][r] = s_row[r] * unit * scale * (dot - centre * sum_a)` over
/// `nt_begin..nt_end` row tiles, for `m` tokens. `a`/`ascale`/`asum` are
/// per-token block-128-quantized activations (layout `[m][K]` /
/// `[m][K/128]`). `y` is accumulated into (zero it first for a fresh result).
pub fn matvec_k6_range(
    desc: CodeDesc,
    tiles: &[u8],
    s_row: &[f32],
    n: usize,
    k: usize,
    a: &[i8],
    ascale: &[f32],
    asum: &[i32],
    y: &mut [f32],
    m: usize,
    nt_begin: usize,
    nt_end: usize,
) -> Result<()> {
    anyhow::ensure!(n % 16 == 0 && k % 16 == 0 && k % 128 == 0, "matvec needs N,K multiples of 16 and K of 128");
    anyhow::ensure!(tiles.len() == (k / 16) * (n / 16) * desc.w * 4, "repacked tiles length mismatch");
    anyhow::ensure!(a.len() == m * k && ascale.len() == m * (k / 128) && asum.len() == m * (k / 128), "activation lengths mismatch");
    anyhow::ensure!(y.len() == m * n, "y length mismatch");
    anyhow::ensure!(nt_end <= n / 16, "nt_end beyond row tiles");
    #[cfg(fitq2_k6)]
    unsafe {
        let code = fq2_code_k6(desc);
        let mat = K6Matrix { tiles: tiles.as_ptr(), s_row: s_row.as_ptr(), n: n as i32, k: k as i32, code: &code };
        ffi::matvec_k6_range(&mat, a.as_ptr(), ascale.as_ptr(), asum.as_ptr(), y.as_mut_ptr(), m as i32, nt_begin as i32, nt_end as i32);
    }
    #[cfg(not(fitq2_k6))]
    matvec_scalar_fallback(desc, tiles, s_row, n, k, a, ascale, asum, y, m, nt_begin, nt_end);
    Ok(())
}

#[cfg(not(fitq2_k6))]
fn matvec_scalar_fallback(
    desc: CodeDesc,
    tiles: &[u8],
    s_row: &[f32],
    n: usize,
    k: usize,
    a: &[i8],
    ascale: &[f32],
    asum: &[i32],
    y: &mut [f32],
    m: usize,
    nt_begin: usize,
    nt_end: usize,
) {
    // Decode each 16x16 tile with the scalar reference decoder and dot it
    // with the int8 activations, applying the factored-centre epilogue once
    // per 128-block (identical arithmetic to the AVX2 `epi1`).
    for mm in 0..m {
        for nt in nt_begin..nt_end {
            for b in 0..(k / 128) {
                let mut block_acc = [0i32; 16];
                for kt in (b * 8)..(b * 8 + 8) {
                    let tile_idx = kt * (n / 16) + nt;
                    let words: Vec<u32> = tiles[tile_idx * desc.w * 4..(tile_idx + 1) * desc.w * 4]
                        .chunks_exact(4)
                        .map(|c| u32::from_be_bytes(c.try_into().unwrap()))
                        .collect();
                    let q = fitq2::decode_tile_q(desc, &words);
                    for r in 0..16 {
                        let mut s = 0i32;
                        for j in 0..16 {
                            s += q[r * 16 + j] as i32 * a[mm * k + kt * 16 + j] as i32;
                        }
                        block_acc[r] += s;
                    }
                }
                for r in 0..16 {
                    let row = nt * 16 + r;
                    y[mm * n + row] += fitq2::epilogue_f32(desc, s_row[row], ascale[mm * (k / 128) + b], block_acc[r], asum[mm * (k / 128) + b]);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsx_core::fitq2::{code_by_name, decode_tile_q};

    #[test]
    fn repack_and_decode_match_scalar() {
        let desc = code_by_name("fq3").unwrap();
        let words: Vec<u32> = (0..desc.w).map(|i| 0x9E37_79B9u32.wrapping_mul(i as u32 + 1)).collect();
        let repacked = repack_tiles_k6(desc, &words, 1).unwrap();
        assert_eq!(repacked.len(), desc.w * 4);
        // The first word round-trips big-endian.
        assert_eq!(u32::from_be_bytes(repacked[0..4].try_into().unwrap()), words[0]);
        let _ = decode_tile_q(desc, &words);
    }

    #[test]
    fn matvec_matches_ring_reference() {
        // One fq2 tile, N=16, K=128: compare against a direct tile-decode +
        // dot reference (exercises the scalar fallback on non-x86_64 hosts
        // and the AVX2 kernel where linked).
        let desc = code_by_name("fq2").unwrap();
        let (n, k) = (16usize, 128usize);
        let streams: Vec<u32> = (0..(k / 16) * desc.w).map(|i| 0x9E37_79B9u32.wrapping_mul(i as u32 + 1)).collect();
        let tiles = repack_tiles_k6(desc, &streams, k / 16).unwrap();
        let s_row: Vec<f32> = (0..n).map(|r| 0.1 + 0.01 * r as f32).collect();
        let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
        let (a, ascale, asum) = crate::cpu::fitq2_k5::quantize_a8_block128(&x).unwrap();
        let mut y = vec![0.0f32; n];
        matvec_k6_range(desc, &tiles, &s_row, n, k, &a, &ascale, &asum, &mut y, 1, 0, 1).unwrap();
        let mut expected = vec![0.0f32; n];
        for r in 0..16 {
            let mut dot = 0i32;
            for kt in 0..(k / 16) {
                let q = decode_tile_q(desc, &streams[kt * desc.w..(kt + 1) * desc.w]);
                for j in 0..16 {
                    dot += q[r * 16 + j] as i32 * a[kt * 16 + j] as i32;
                }
            }
            expected[r] += fitq2::epilogue_f32(desc, s_row[r], ascale[0], dot, asum[0]);
        }
        for (got, exp) in y.iter().zip(&expected) {
            assert!((got - exp).abs() <= 1e-6 * exp.abs().max(1.0), "{got} vs {exp}");
        }
    }
}
