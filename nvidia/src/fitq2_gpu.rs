//! Rust FFI / launch stub for the FITQ 2.0.1 CUDA kernels in
//! `src/kernels/fitq2.cu` (compiled by `build.rs` into `fitq2.fatbin`,
//! `sm_75` by default). This module is a *stub*: it names the kernel
//! symbols, their argument order, and the launch geometry, but it does not
//! launch anything. Wiring it into the engine needs device buffers for
//! `streams`/`s_row`/`a32`/`bp`/`scales`/`sum_a`/`centre_term`/`out`, which
//! land with the expert loader — that is the next step after the first GPU
//! parity check (see the README in `src/kernels/fitq2.cu`).
//!
//! The kernel set (ported from the winning Phase-4 reference):
//! * `quantize_kernel` — block-128 A8 activations, optional packed-B.
//! * `fitq2_m8_xnv_kernel<CODE, WARPS, 4>` — M=8, 4 row-tiles per warp,
//!   no `__shfl`, `mma.sync m8n8k16`. **M=4 batches pad to M=8** by the
//!   caller (append a zero token; its row is discarded).
//! * `fitq2_m1_x2_kernel<CODE, WARPS>` — M=1, 2 row-tiles per warp, `__dp4a`.
//! * `fitq2_m4_kernel<CODE, WARPS>` — M=4, `__dp4a`.
//! * `decode_kernel` — tile decode, for parity checks against
//!   `dsx_core::fitq2::decode_tile_q`.
//!
//! Kernel argument order is exactly the `.cu` signature:
//! `(streams, s_row, a32_or_bp, scales, centre_term, unit, centre, N, K,
//!  streams_expert_stride, srow_expert_stride, out_expert_stride, out)`.

use dsx_core::fitq2::CodeDesc;

pub const FITQ2_FATBIN: &str = "fitq2.fatbin";

/// Kernel names as they appear in the fatbin (templates are instantiated
/// per code; the driver-API lookup must use the mangled name, which the
/// launcher resolves from `code_idx` + `warps` + `xtiles`).
pub const KERNEL_QUANTIZE: &str = "quantize_kernel";
pub const KERNEL_DECODE: &str = "decode_kernel";
pub const KERNEL_M8_XNV: &str = "fitq2_m8_xnv_kernel";
pub const KERNEL_M1_X2: &str = "fitq2_m1_x2_kernel";
pub const KERNEL_M4: &str = "fitq2_m4_kernel";

/// Code indices in the `.cu` (`CODE` template parameter): the 15-code
/// FORMAT.md §2 ladder. All 13 codes used by the 2.60bpw checkpoint are
/// instantiated (fq4p5 included for completeness).
pub fn code_index(desc: CodeDesc) -> Option<i32> {
    match desc.name {
        "fq0p5" => Some(0),
        "fq0p75" => Some(1),
        "fq1" => Some(2),
        "fq1p25" => Some(3),
        "fq1p5" => Some(4),
        "fq1p75" => Some(5),
        "fq2" => Some(6),
        "fq2p5" => Some(7),
        "fq3" => Some(8),
        "fq3p5" => Some(9),
        "fq4" => Some(10),
        "fq4p5" => Some(11),
        "fq5" => Some(12),
        "fq5p5" => Some(13),
        "fq6" => Some(14),
        _ => None,
    }
}

/// Warp count the reference benches used for the winning configurations
/// (M=8 x4 and M=1 x2 / M=4). The launcher may override it; the grid/block
/// helpers below take it explicitly.
pub fn default_warps(_desc: CodeDesc) -> u32 {
    4
}

/// Launch geometry for `fitq2_m8_xnv_kernel<CODE, WARPS, 4>`:
/// grid `(N/16 / 4, experts)`, block `32 * WARPS`.
pub fn m8_xnv_grid_block(n: usize, experts: usize, warps: u32) -> ((u32, u32, u32), u32) {
    assert!(n % 64 == 0, "M=8 x4 needs N multiple of 64");
    ((n as u32 / 64, experts as u32, 1), 32 * warps)
}

/// Launch geometry for `fitq2_m1_x2_kernel<CODE, WARPS>`:
/// grid `(N/16 / 2, experts)`, block `32 * WARPS`.
pub fn m1_x2_grid_block(n: usize, experts: usize, warps: u32) -> ((u32, u32, u32), u32) {
    assert!(n % 32 == 0, "M=1 x2 needs N multiple of 32");
    ((n as u32 / 32, experts as u32, 1), 32 * warps)
}

/// Launch geometry for `fitq2_m4_kernel<CODE, WARPS>`:
/// grid `(N/16, experts)`, block `32 * WARPS`.
pub fn m4_grid_block(n: usize, experts: usize, warps: u32) -> ((u32, u32, u32), u32) {
    assert!(n % 16 == 0, "M=4 needs N multiple of 16");
    ((n as u32 / 16, experts as u32, 1), 32 * warps)
}

/// Launch geometry for `quantize_kernel`: grid `M * (K/128)`, block 128.
pub fn quantize_grid_block(m: usize, k: usize) -> ((u32, u32, u32), u32) {
    assert!(k % 128 == 0, "quantize needs K multiple of 128");
    ((m as u32 * (k as u32 / 128), 1, 1), 128)
}

/// Strides (in elements) for one expert: `streams` words per expert,
/// `s_row` floats per expert, output floats per expert.
pub fn expert_strides(desc: CodeDesc, n: usize, k: usize) -> (usize, usize, usize) {
    (
        (n / 16) * (k / 16) * desc.w,
        n,
        n,
    )
}

/// Pad a 4-token activation batch to the M=8 shape the x4 kernel wants:
/// append a zero token (its output row is discarded). No-op for M == 8.
pub fn pad_m4_to_m8(x: &mut Vec<f32>, k: usize) {
    assert_eq!(x.len(), 4 * k, "pad_m4_to_m8 expects exactly 4 tokens");
    x.resize(8 * k, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;
    use dsx_core::fitq2::code_by_name;

    #[test]
    fn geometry_matches_reference_launches() {
        let desc = code_by_name("fq1").unwrap();
        assert_eq!(code_index(desc), Some(2));
        assert_eq!(m8_xnv_grid_block(4608, 2, 4), ((72, 2, 1), 128));
        assert_eq!(m1_x2_grid_block(4608, 2, 4), ((144, 2, 1), 128));
        assert_eq!(m4_grid_block(4608, 2, 4), ((288, 2, 1), 128));
        assert_eq!(quantize_grid_block(8, 5120), ((320, 1, 1), 128));
        assert_eq!(expert_strides(desc, 4608, 5120), (4608 / 16 * 5120 / 16 * 8, 4608, 4608));
    }

    #[test]
    fn pad_m4_to_m8_appends_zero_token() {
        let mut x: Vec<f32> = (0..4 * 16).map(|i| i as f32).collect();
        pad_m4_to_m8(&mut x, 16);
        assert_eq!(x.len(), 8 * 16);
        assert!(x[4 * 16..].iter().all(|&v| v == 0.0));
        assert_eq!(x[3], 3.0);
    }
}
