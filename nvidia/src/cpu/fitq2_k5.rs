//! Rust FFI for the AVX2 FITQ 2.0.1 CPU kernels (`fitq2_k5.c`, ported from the
//! winning `kernel5.c` Phase-5 layout) and the scalar reference core
//! (`fitq2_core.c`).
//!
//! Compiled and linked only when `build.rs` can do so: `x86_64` host with a C
//! compiler (`cc`), and only then are the `extern "C"` symbols present. On ARM
//! (including the Mac dev host) this module compiles to the scalar fallback
//! stubs below, which use `dsx_core::fitq2` and give identical results at
//! scalar speed — enough for `cargo check` / `cargo test` on the Mac.
//!
//! The dispatch rule mirrors the kernels: repack `streams` tiles to
//! big-endian bytes once (`repack_tiles`), then `matvec_k5_range` over
//! `nt_begin..nt_end` row tiles with block-128 A8 activations.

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
pub struct K5Matrix {
    pub tiles: *const u8,
    pub s_row: *const f32,
    pub n: i32,
    pub k: i32,
    pub code: *const Fq2Code,
}

/// True when the C kernels were linked (x86_64 + `cc` at build time).
pub const LINKED: bool = cfg!(fitq2_cpu);

/// Build the C-side code descriptor for a Rust [`CodeDesc`].
pub fn fq2_code_c(desc: CodeDesc) -> Fq2Code {
    // `desc.name` is a Rust `&str` (not NUL-terminated); the C kernels
    // dispatch on `strcmp(name, ...)`, so use NUL-terminated `c"..."`
    // literals here. Without this, `matvec_k5_range`/`decode_tile_repacked`
    // fell through to the last (fq0p75) branch.
    let name: *const std::os::raw::c_char = match desc.name {
        "fq0p5" => c"fq0p5".as_ptr(),
        "fq0p75" => c"fq0p75".as_ptr(),
        "fq1" => c"fq1".as_ptr(),
        "fq1p5" => c"fq1p5".as_ptr(),
        "fq2" => c"fq2".as_ptr(),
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

#[cfg(fitq2_cpu)]
mod ffi {
    use super::*;
    unsafe extern "C" {
        pub fn repack_tiles(src: *const u32, dst: *mut u8, ntiles: i32, w: i32);
        pub fn decode_tile_repacked(c: *const Fq2Code, tile: *const u8, q16: *mut u8);
        pub fn matvec_k5_range(
            m: *const K5Matrix,
            a: *const i8,
            ascale: *const f32,
            asum: *const i32,
            y: *mut f32,
            m_: i32,
            nt_begin: i32,
            nt_end: i32,
        );
        pub fn quantize_a8_block128_sums(x: *const f32, n: i32, a_out: *mut i8, scale_out: *mut f32, sum_a_out: *mut i32);
        pub fn quantize_a7_block128_sums(x: *const f32, n: i32, a_out: *mut i8, scale_out: *mut f32, sum_a_out: *mut i32);
        pub fn decode_ring_v2(c: *const Fq2Code, w: *const u32, ring_vals: i32, out_q: *mut u8);
    }
}

/// Repack `streams` tiles (`u32` words, `input_major` order) to the
/// big-endian byte layout the AVX2 decoders expect.
pub fn repack_tiles(desc: CodeDesc, streams: &[u32], ntiles: usize) -> Result<Vec<u8>> {
    anyhow::ensure!(streams.len() == ntiles * desc.w, "streams length {} != ntiles {ntiles} * W {}", streams.len(), desc.w);
    let mut dst = vec![0u8; ntiles * desc.w * 4];
    #[cfg(fitq2_cpu)]
    unsafe {
        ffi::repack_tiles(streams.as_ptr(), dst.as_mut_ptr(), ntiles as i32, desc.w as i32);
    }
    #[cfg(not(fitq2_cpu))]
    for (t, word) in streams.chunks_exact(desc.w).enumerate() {
        for (k, &v) in word.iter().enumerate() {
            dst[(t * desc.w + k) * 4..(t * desc.w + k + 1) * 4].copy_from_slice(&v.to_be_bytes());
        }
    }
    Ok(dst)
}

/// Decode one repacked tile to the `(p >> 4) * 16 + (p & 15)` q layout.
pub fn decode_tile_repacked(desc: CodeDesc, tile: &[u8]) -> Result<[u8; 256]> {
    anyhow::ensure!(tile.len() == desc.w * 4, "repacked tile length {} != W*4 {}", tile.len(), desc.w * 4);
    #[cfg(fitq2_cpu)]
    {
        let mut q16 = [0u8; 256];
        unsafe {
            let code = fq2_code_c(desc);
            ffi::decode_tile_repacked(&code, tile.as_ptr(), q16.as_mut_ptr());
        }
        return Ok(q16);
    }
    #[cfg(not(fitq2_cpu))]
    {
        let words: Vec<u32> = tile.chunks_exact(4).map(|b| u32::from_be_bytes(b.try_into().unwrap())).collect();
        Ok(fitq2::decode_tile_q(desc, &words))
    }
}

/// Quantize block-128 activations (A8: `[-127, 127]`).
pub fn quantize_a8_block128(x: &[f32]) -> Result<(Vec<i8>, Vec<f32>, Vec<i32>)> {
    anyhow::ensure!(x.len() % 128 == 0, "A8 quantize needs K multiple of 128");
    let mut a = vec![0i8; x.len()];
    let mut scale = vec![0.0f32; x.len() / 128];
    let mut sums = vec![0i32; x.len() / 128];
    #[cfg(fitq2_cpu)]
    unsafe {
        ffi::quantize_a8_block128_sums(x.as_ptr(), x.len() as i32, a.as_mut_ptr(), scale.as_mut_ptr(), sums.as_mut_ptr());
    }
    #[cfg(not(fitq2_cpu))]
    fitq2::quantize_a8_block128(x, &mut a, &mut scale, Some(&mut sums));
    Ok((a, scale, sums))
}

/// Quantize block-128 activations (A7: `[-63, 63]`, the `kernel5` variant).
pub fn quantize_a7_block128(x: &[f32]) -> Result<(Vec<i8>, Vec<f32>, Vec<i32>)> {
    anyhow::ensure!(x.len() % 128 == 0, "A7 quantize needs K multiple of 128");
    let mut a = vec![0i8; x.len()];
    let mut scale = vec![0.0f32; x.len() / 128];
    let mut sums = vec![0i32; x.len() / 128];
    #[cfg(fitq2_cpu)]
    unsafe {
        ffi::quantize_a7_block128_sums(x.as_ptr(), x.len() as i32, a.as_mut_ptr(), scale.as_mut_ptr(), sums.as_mut_ptr());
    }
    #[cfg(not(fitq2_cpu))]
    fitq2::quantize_a7_block128(x, &mut a, &mut scale, Some(&mut sums));
    Ok((a, scale, sums))
}

/// `y[m][r] = s_row[r] * unit * scale * (dot - centre * sum_a)` over
/// `nt_begin..nt_end` row tiles. `a`/`ascale`/`asum` are per-token,
/// block-128-quantized activations (layout `[m][K]` / `[m][K/128]`).
pub fn matvec_k5_range(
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
    #[cfg(fitq2_cpu)]
    unsafe {
        let code = fq2_code_c(desc);
        let mat = K5Matrix { tiles: tiles.as_ptr(), s_row: s_row.as_ptr(), n: n as i32, k: k as i32, code: &code };
        ffi::matvec_k5_range(&mat, a.as_ptr(), ascale.as_ptr(), asum.as_ptr(), y.as_mut_ptr(), m as i32, nt_begin as i32, nt_end as i32);
    }
    #[cfg(not(fitq2_cpu))]
    matvec_scalar_fallback(desc, tiles, s_row, n, k, a, ascale, asum, y, m, nt_begin, nt_end);
    Ok(())
}

#[cfg(not(fitq2_cpu))]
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
    let ntiles_per_row_tile = k / 16;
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
                    y[mm * n + row] += fitq2::epilogue_f32(
                        desc,
                        s_row[row],
                        ascale[mm * (k / 128) + b],
                        block_acc[r],
                        asum[mm * (k / 128) + b],
                    );
                }
            }
        }
    }
    let _ = ntiles_per_row_tile;
    let _ = std::ptr::null::<std::ffi::c_void>();
}

/// Scalar ring decode through the C core when linked (parity check for
/// `dsx_core::fitq2::decode_ring_v2`).
pub fn decode_ring_v2_c(desc: CodeDesc, words: &[u32], ring_vals: usize) -> Result<Vec<u8>> {
    let mut q = vec![0u8; ring_vals];
    #[cfg(fitq2_cpu)]
    unsafe {
        let code = fq2_code_c(desc);
        ffi::decode_ring_v2(&code, words.as_ptr(), ring_vals as i32, q.as_mut_ptr());
    }
    #[cfg(not(fitq2_cpu))]
    {
        fitq2::decode_ring_v2(desc, words, ring_vals, &mut q);
    }
    Ok(q)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsx_core::fitq2::{CODES, code_by_name};

    #[test]
    fn repack_roundtrip_and_decode_tile() {
        let desc = code_by_name("fq1").unwrap();
        let words: Vec<u32> = (0..desc.w).map(|i| 0x0102_0304u32.wrapping_add(i as u32)).collect();
        let repacked = repack_tiles(desc, &words, 1).unwrap();
        assert_eq!(repacked[0..4], 0x0102_0304u32.to_be_bytes());
        let _ = decode_tile_repacked(desc, &repacked).unwrap();
        // Scalar fallback must match the C core when both are present.
        let q_c = decode_ring_v2_c(desc, &words, 256).unwrap();
        let mut q_rs = vec![0u8; 256];
        dsx_core::fitq2::decode_ring_v2(desc, &words, 256, &mut q_rs);
        assert_eq!(q_c, q_rs);
    }

    #[test]
    fn matvec_scalar_fallback_matches_ring_reference() {
        // One fq1 tile, N=16, K=128: compare matvec output against a direct
        // ring-decode + dot reference.
        let desc = code_by_name("fq1").unwrap();
        let n = 16usize;
        let k = 128usize;
        let streams: Vec<u32> = (0..(k / 16) * desc.w).map(|i| 0x9E37_79B9u32.wrapping_mul(i as u32 + 1)).collect();
        let tiles = repack_tiles(desc, &streams, k / 16).unwrap();
        let s_row: Vec<f32> = (0..n).map(|r| 0.1 + 0.01 * r as f32).collect();
        let x: Vec<f32> = (0..k).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
        let (a, ascale, asum) = quantize_a8_block128(&x).unwrap();
        let mut y = vec![0.0f32; n];
        matvec_k5_range(desc, &tiles, &s_row, n, k, &a, &ascale, &asum, &mut y, 1, 0, 1).unwrap();
        // Reference: decode each ktile ring, dot, factored-centre epilogue.
        let mut expected = vec![0.0f32; n];
        let mut q = vec![0u8; 256];
        // Accumulate the integer dot over all 8 k-tiles of the 128-block
        // first, then apply the factored-centre epilogue ONCE (epi1 does
        // this per block, not per k-tile).
        for r in 0..16 {
            let mut dot = 0i32;
            for kt in 0..(k / 16) {
                // Tile-major (row, col) layout, as matvec_k5_range expects:
                // decode_ring_v2 writes ring order out_q[t*V+v], so use
                // decode_tile_q (the (p>>4, p&15) remap), not the raw ring.
                q.copy_from_slice(&fitq2::decode_tile_q(desc, &streams[kt * desc.w..(kt + 1) * desc.w]));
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
