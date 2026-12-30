//! Dual-GPU (2× RTX 2080 Ti, `sm_75`) end-to-end engine for
//! `Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw`.
//!
//! Architecture:
//! * **GPU 0** owns layers `0..20` dense weights (FP16 Tensor Cores via `cuBLAS gemm_f16`),
//!   `engram_wkv` (layers 1 & 14 in FP16), norms/biases/sinks/hc params (f32), and
//!   round-robined routed experts from layers `0..20` filling VRAM up to a safety reserve.
//! * **GPU 1** owns layers `20..40` dense weights (FP16 Tensor Cores), `lm_head` (FP16),
//!   norms/biases/sinks/hc params (f32), and round-robined routed experts from layers `20..40`
//!   filling VRAM up to a safety reserve.
//! * **Host RAM** holds `embed` (f32) and all remaining routed experts in `kernel6` AVX2
//!   repacked form (unsplit `gate_up [2*inter, dim]` + `down [dim, inter]`).
//! * **SSD (`pread`)** holds the `packedrow fq6` Engram tables (layers 1 & 14, ~138.8 GiB)
//!   — NEVER loaded into RAM or VRAM.
//! * Routed experts obey `FORMAT.md §7.2` strictly:
//!   `y = diag(s_out) H_128( W_tilde H_128(diag(s_in) x) )`
//!   with per-tensor `unit` and `down` padded `K = 2304 -> 2560` on GPU (`K % 512 == 0`).
//! * GPU-resident routed experts overlap with CPU-resident overflow experts via
//!   `std::thread::scope` + `rayon`.

use anyhow::{Context, Result, bail};
use cudarc::driver::sys as cu;
use dsx_core::fitq2::{self, CodeDesc, FitqManifest};
use dsx_core::model::{Config, hc_mixes_pub, hc_post_pub, hc_pre_pub};
use dsx_core::numerics::{Rope, round_bf16, round_bf16_slice, rmsnorm_inplace, softplus};
use dsx_core::safetensors::SafeTensors;
use half::f16;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::cpu::{fitq2_k5, fitq2_k6};
use crate::fitq2_engine::{
    EngramTable, build_engram_layout, cfg_f32, cfg_usize, cfg_vec, decode_exact, dequant_dense,
    dequant_int8row, load_signs, part_bytes, sign_vec_pub,
};
use crate::fitq2_gpu;
use crate::gpu::{Arg, Buf, CudaGraph, Event, Gpu, HostBuf, Kernel, check};

const FITQ2_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fitq2.fatbin"));
const SPLIT_LAYER: usize = 20;
pub const MAX_CHUNK: usize = 256;
pub const WIN_CAP: usize = 512; // >= window (128) + MAX_CHUNK (256)
const DOWN_PAD_K: usize = 2560; // ceil(2304 / 512) * 512

// ---------------------------------------------------------------------------
// FITQ2 fatbin wrapper
// ---------------------------------------------------------------------------

pub(crate) struct Fitq2Mod {
    #[allow(dead_code)]
    module: cu::CUmodule,
    quantize: Kernel,
    m1: [Kernel; 15],
    m1_fast_fq1: Kernel,
    m1_fast_fq1p5: Kernel,
    m1_fast_fq1_be: Kernel,
    m1_fast_fq1p5_be: Kernel,
    m8_xnv_fq1_be: Kernel,
    m8_xnv_fq1p5_be: Kernel,
    deq_i8_fq1: Kernel,
    deq_i8_fq1p5: Kernel,
    quant_rows_i8_f32: Kernel,
    i32_epilogue_f32: Kernel,
    m1_batch_fq1: Kernel,
    m1_batch_fq1p5: Kernel,
    m1_xtok_batch_fq1: Kernel,
    m1_xtok_batch_fq1p5: Kernel,
    unrot_reduce_m1_xtok_batch: Kernel,
    bswap32_inplace: Kernel,
    m8_batch_fq1: Kernel,
    m8_batch_fq1p5: Kernel,
    had128_sign_batch_m8: Kernel,
    swiglu_m8_batch: Kernel,
    scatter_add_m8_batch: Kernel,
    had128_unrot_batch: Kernel,
    swiglu_had128_quant_m1_batch: Kernel,
    unrot_reduce_m1_batch: Kernel,
    m8: [Kernel; 15],
    f32_to_f16: Kernel,
    round_bf16: Kernel,
    pub(crate) add_rows: Kernel,
    rmsnorm_rows: Kernel,
    rope_batch: Kernel,
    fake_fp8_rows: Kernel,
    fake_fp4_rows: Kernel,
    had128_sign_pad: Kernel,
    gather_rows: Kernel,
    swiglu_gate_up: Kernel,
    swiglu_had128_quant_m1: Kernel,
    swiglu_sep: Kernel,
    scatter_add_rows: Kernel,
    attn_batch_f32: Kernel,
    indexer_score_f32: Kernel,
    engram_gate_f32: Kernel,
    comp_pool_f32: Kernel,
    zero_f32: Kernel,
    zero_f64: Kernel,
    extract_group_f16: Kernel,
    insert_group_f32: Kernel,
    deq_f16: [Kernel; 15],
    hmma_fq1: [Kernel; 3],
    hmma_fq1p5: [Kernel; 3],
    hc_mixes: Kernel,
    hc_mixes_p1: Kernel,
    hc_mixes_p2: Kernel,
    hc_pre: Kernel,
    hc_post: Kernel,
    f32_to_bf16: Kernel,
    bf16_to_f32: Kernel,
    gather_rows_bf16: Kernel,
    hc_post_bf16: Kernel,
    expand_pre4_to_24: Kernel,
    extract_pre4_from_mix24: Kernel,
    rope_batch_stride: Kernel,
    fill_causal_topk: Kernel,
    indexer_reduce_f32: Kernel,
    attn_batch_tc_f16: Kernel,
    gemv_f16: Kernel,
    quant_x_i8: Kernel,
    gemv_i8_dp4a: Kernel,
    gemv_i8_dp4a_1r: Kernel,
    gemv_i8_dp4a_1r_xstr: Kernel,
    gemv_i8_dp4a_1r_4w: Kernel,
    gemv_i8_dp4a_2out_4w: Kernel,
    gemv_i8_dp4a_4out_4w: Kernel,
    gemv_i8_dp4a_wo_a_batch: Kernel,
    gemv_i8_dp4a_wo_a_batch_4: Kernel,
    rope_batch_pos0: Kernel,
    hc_mixes_p1_sh6: Kernel,
    hc_mixes_p1_sh24: Kernel,
    gemv_i8: Kernel,
    deq_i8_f16: Kernel,
    attn_m1_f32: Kernel,
    attn_m1_batch_f32: Kernel,
    attn_m1_batch_mh2_f32: Kernel,
    attn_m1_batch_mh4_f32: Kernel,
    attn_m1_batch_mh4_h2: Kernel,
    attn_m1_batch_mh2_h2: Kernel,
    pub(crate) argmax_rows_f32: Kernel,
    pub(crate) attn_verify_mh2_h2: Kernel,
    pub(crate) gather_ctx_f16_to_bf16: Kernel,
    pub(crate) dfly2_corr_attn_f32: Kernel,
}

unsafe impl Send for Fitq2Mod {}

impl Fitq2Mod {
    fn load(gpu: &Gpu) -> Result<Self> {
        if FITQ2_FATBIN.is_empty() {
            bail!("fitq2.fatbin is empty — build with real nvcc and --features cuda");
        }
        gpu.bind();
        let aligned = unsafe {
            let mut v = vec![0u64; FITQ2_FATBIN.len().div_ceil(8)];
            std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, FITQ2_FATBIN.len())
                .copy_from_slice(FITQ2_FATBIN);
            v
        };
        let mut module = std::ptr::null_mut();
        unsafe {
            check(
                cu::cuModuleLoadData(&mut module, aligned.as_ptr() as *const c_void),
                "cuModuleLoadData(fitq2.fatbin)",
            )?;
        }
        let get = |name: &str| -> Result<Kernel> {
            let c = CString::new(name)?;
            let mut f = std::ptr::null_mut();
            unsafe {
                check(cu::cuModuleGetFunction(&mut f, module, c.as_ptr()), name)?;
            }
            // Use the same wrapper layout (single CUfunction pointer) via transmute
            Ok(unsafe { std::mem::transmute::<cu::CUfunction, Kernel>(f) })
        };
        let dummy = get("_Z15quantize_kernelPKfPjS1_PfPiPdii")?;
        let mut m1 = [dummy; 15];
        let mut m8 = [dummy; 15];
        let mut deq_f16 = [dummy; 15];
        for c in 0..15 {
            m1[c] = get(&format!(
                "_Z18fitq2_m1_x2_kernelILi{c}ELi4EEvPKjPKfS1_S3_PKdffiimmmPf"
            ))?;
            m8[c] = get(&format!(
                "_Z19fitq2_m8_xnv_kernelILi{c}ELi4ELi4EEvPKjPKfS1_S3_PKdffiimmmPf"
            ))?;
            deq_f16[c] = get(&format!(
                "_Z27fitq2_dequant_to_f16_kernelILi{c}EEvPKjPKfP6__halfffiii"
            ))?;
        }
        Ok(Fitq2Mod {
            module,
            quantize: dummy,
            m1,
            m1_fast_fq1: get("fitq2_m1_fast_fq1")?,
            m1_fast_fq1p5: get("fitq2_m1_fast_fq1p5")?,
            m1_fast_fq1_be: get("fitq2_m1_fast_fq1_be")?,
            m1_fast_fq1p5_be: get("fitq2_m1_fast_fq1p5_be")?,
            m8_xnv_fq1_be: get("fitq2_m8_xnv_fq1_be")?,
            m8_xnv_fq1p5_be: get("fitq2_m8_xnv_fq1p5_be")?,
            deq_i8_fq1: get("fitq2_dequant_to_i8_fq1")?,
            deq_i8_fq1p5: get("fitq2_dequant_to_i8_fq1p5")?,
            quant_rows_i8_f32: get("fitq2_quant_rows_i8_f32")?,
            i32_epilogue_f32: get("fitq2_i32_epilogue_f32")?,
            m1_batch_fq1: get("fitq2_m1_batch_fq1")?,
            m1_batch_fq1p5: get("fitq2_m1_batch_fq1p5")?,
            m1_xtok_batch_fq1: get("fitq2_m1_xtok_batch_fq1")?,
            m1_xtok_batch_fq1p5: get("fitq2_m1_xtok_batch_fq1p5")?,
            unrot_reduce_m1_xtok_batch: get("fitq2_unrot_reduce_m1_xtok_batch")?,
            bswap32_inplace: get("fitq2_bswap32_inplace")?,
            m8_batch_fq1: get("fitq2_m8_batch_fq1")?,
            m8_batch_fq1p5: get("fitq2_m8_batch_fq1p5")?,
            had128_sign_batch_m8: get("fitq2_had128_sign_batch_m8")?,
            swiglu_m8_batch: get("fitq2_swiglu_m8_batch")?,
            scatter_add_m8_batch: get("fitq2_scatter_add_m8_batch")?,
            had128_unrot_batch: get("fitq2_had128_unrot_batch")?,
            swiglu_had128_quant_m1_batch: get("fitq2_swiglu_had128_quant_m1_batch")?,
            unrot_reduce_m1_batch: get("fitq2_unrot_reduce_m1_batch")?,
            m8,
            f32_to_f16: get("fitq2_f32_to_f16")?,
            round_bf16: get("fitq2_round_bf16")?,
            add_rows: get("fitq2_add_rows")?,
            rmsnorm_rows: get("fitq2_rmsnorm_rows")?,
            rope_batch: get("fitq2_rope_batch")?,
            fake_fp8_rows: get("fitq2_fake_fp8_rows")?,
            fake_fp4_rows: get("fitq2_fake_fp4_rows")?,
            had128_sign_pad: get("fitq2_had128_sign_pad")?,
            gather_rows: get("fitq2_gather_rows")?,
            swiglu_gate_up: get("fitq2_swiglu_gate_up")?,
            swiglu_had128_quant_m1: get("fitq2_swiglu_had128_quant_m1")?,
            swiglu_sep: get("fitq2_swiglu_sep")?,
            scatter_add_rows: get("fitq2_scatter_add_rows")?,
            attn_batch_f32: get("fitq2_attn_batch_f32")?,
            indexer_score_f32: get("fitq2_indexer_score_f32")?,
            engram_gate_f32: get("fitq2_engram_gate_f32")?,
            comp_pool_f32: get("fitq2_comp_pool_f32")?,
            zero_f32: get("fitq2_zero_f32")?,
            zero_f64: get("fitq2_zero_f64")?,
            extract_group_f16: get("fitq2_extract_group_f16")?,
            insert_group_f32: get("fitq2_insert_group_f32")?,
            deq_f16,
            hmma_fq1: [
                get("fitq2_hmma75_fq1_t16")?,
                get("fitq2_hmma75_fq1_t32")?,
                get("fitq2_hmma75_fq1_t64")?,
            ],
            hmma_fq1p5: [
                get("fitq2_hmma75_fq1p5_t16")?,
                get("fitq2_hmma75_fq1p5_t32")?,
                get("fitq2_hmma75_fq1p5_t64")?,
            ],
            hc_mixes: get("fitq2_hc_mixes")?,
            hc_mixes_p1: get("fitq2_hc_mixes_p1")?,
            hc_mixes_p2: get("fitq2_hc_mixes_p2")?,
            hc_pre: get("fitq2_hc_pre")?,
            hc_post: get("fitq2_hc_post")?,
            f32_to_bf16: get("fitq2_f32_to_bf16")?,
            bf16_to_f32: get("fitq2_bf16_to_f32")?,
            gather_rows_bf16: get("fitq2_gather_rows_bf16")?,
            hc_post_bf16: get("fitq2_hc_post_bf16")?,
            expand_pre4_to_24: get("fitq2_expand_pre4_to_24")?,
            extract_pre4_from_mix24: get("fitq2_extract_pre4_from_mix24")?,
            rope_batch_stride: get("fitq2_rope_batch_stride")?,
            fill_causal_topk: get("fitq2_fill_causal_topk")?,
            indexer_reduce_f32: get("fitq2_indexer_reduce_f32")?,
            attn_batch_tc_f16: get("fitq2_attn_batch_tc_f16")?,
            gemv_f16: get("fitq2_gemv_f16")?,
            quant_x_i8: get("fitq2_quant_x_i8")?,
            gemv_i8_dp4a: get("fitq2_gemv_i8_dp4a")?,
            gemv_i8_dp4a_1r: get("fitq2_gemv_i8_dp4a_1r")?,
            gemv_i8_dp4a_1r_xstr: get("fitq2_gemv_i8_dp4a_1r_xstr")?,
            gemv_i8_dp4a_1r_4w: get("fitq2_gemv_i8_dp4a_1r_4w")?,
            gemv_i8_dp4a_2out_4w: get("fitq2_gemv_i8_dp4a_2out_4w")?,
            gemv_i8_dp4a_4out_4w: get("fitq2_gemv_i8_dp4a_4out_4w")?,
            gemv_i8_dp4a_wo_a_batch: get("fitq2_gemv_i8_dp4a_wo_a_batch")?,
            gemv_i8_dp4a_wo_a_batch_4: get("fitq2_gemv_i8_dp4a_wo_a_batch_4")?,
            rope_batch_pos0: get("fitq2_rope_batch_pos0")?,
            hc_mixes_p1_sh6: get("fitq2_hc_mixes_p1_sh6")?,
            hc_mixes_p1_sh24: get("fitq2_hc_mixes_p1_sh24")?,
            gemv_i8: get("fitq2_gemv_i8")?,
            deq_i8_f16: get("fitq2_dequant_i8_to_f16")?,
            attn_m1_f32: get("fitq2_attn_m1_f32")?,
            attn_m1_batch_f32: get("fitq2_attn_m1_batch_f32")?,
            attn_m1_batch_mh2_f32: get("fitq2_attn_m1_batch_mh2_f32")?,
            attn_m1_batch_mh4_f32: get("fitq2_attn_m1_batch_mh4_f32")?,
            attn_m1_batch_mh4_h2: get("fitq2_attn_m1_batch_mh4_h2")?,
            attn_m1_batch_mh2_h2: get("fitq2_attn_m1_batch_mh2_h2")?,
            argmax_rows_f32: get("fitq2_argmax_rows_f32")?,
            attn_verify_mh2_h2: get("fitq2_attn_verify_mh2_h2")?,
            gather_ctx_f16_to_bf16: get("fitq2_gather_ctx_f16_to_bf16")?,
            dfly2_corr_attn_f32: get("fitq2_dfly2_corr_attn_f32")?,
        })
    }
}

// ---------------------------------------------------------------------------
// Weight structures
// ---------------------------------------------------------------------------

struct GpuMatF16 {
    /// Per-group-128 quantized INT8 weights `[out * inp]` (lossless Q8-grade dense + ~7 GiB VRAM freed!).
    buf: Buf,
    /// Per-group FP16 scales `[out * n_groups]`.
    scale: Buf,
    out: usize,
    inp: usize,
    gs: usize,
    n_groups: usize,
}

impl GpuMatF16 {
    fn from_f32(gpu: &Gpu, _fm: &Fitq2Mod, data: &[f32], out: usize, inp: usize) -> Result<Self> {
        debug_assert_eq!(data.len(), out * inp);
        let gs = if inp % 128 == 0 { 128 } else { inp };
        let n_groups = inp / gs;
        let mut q = vec![0i8; out * inp];
        let mut scales = vec![0u16; out * n_groups];
        q.par_chunks_mut(inp)
            .zip(scales.par_chunks_mut(n_groups))
            .zip(data.par_chunks(inp))
            .for_each(|((qd, sd), src)| {
                for g in 0..n_groups {
                    let g0 = g * gs;
                    let mut amax = 0.0f32;
                    for j in g0..g0 + gs {
                        let av = src[j].abs();
                        if av > amax { amax = av; }
                    }
                    let s = if amax > 0.0 { amax / 127.0 } else { 1.0 };
                    let s_h = f16::from_f32(s);
                    let inv = if amax > 0.0 { 1.0 / s_h.to_f32().max(1e-12) } else { 0.0 };
                    sd[g] = s_h.to_bits();
                    for j in g0..g0 + gs {
                        qd[j] = (src[j] * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            });
        let raw_u8: &[u8] = unsafe { std::slice::from_raw_parts(q.as_ptr() as *const u8, q.len()) };
        let buf = gpu.upload(raw_u8)?;
        let scale = gpu.upload(&scales)?;
        Ok(GpuMatF16 { buf, scale, out, inp, gs, n_groups })
    }
}

struct GpuExpert {
    // Sub-allocated inside a single contiguous GPU arena buffer (0 cuMemAlloc slab waste!)
    gu_streams: u64,
    gu_srow: u64,
    gu_out_signs: Option<u64>,
    gu_desc: CodeDesc,
    gu_code_idx: usize,
    gu_unit: f32,
    dn_streams: u64, // padded K = DOWN_PAD_K = 2560
    dn_srow: u64,
    dn_in_signs: u64,
    dn_out_signs: Option<u64>,
    dn_desc: CodeDesc,
    dn_code_idx: usize,
    dn_unit: f32,
}

#[derive(Clone, Copy)]
struct PackedCpu {
    off: usize,
    len: usize,
    offs: [usize; 7],
    lens: [usize; 7],
}

struct CpuExpert {
    gu_desc: CodeDesc,
    gu_tiles: Vec<u8>, // unsplit [2*inter, dim] repacked kernel6 layout (empty when `packed` is Some)
    gu_srow: Vec<f32>,
    gu_out_signs: Option<Vec<f32>>,
    gu_unit: f32,
    dn_desc: CodeDesc,
    dn_tiles: Vec<u8>,
    dn_srow: Vec<f32>,
    dn_in_signs: Vec<f32>,
    dn_out_signs: Option<Vec<f32>>,
    dn_unit: f32,
    packed: Option<PackedCpu>,
}

impl CpuExpert {
    #[inline]
    fn gu_bytes(&self) -> usize {
        self.packed.map_or(self.gu_tiles.len(), |p| p.lens[0])
    }
    #[inline]
    fn dn_bytes(&self) -> usize {
        self.packed.map_or(self.dn_tiles.len(), |p| p.lens[1])
    }
}

enum ExpertSlot {
    Gpu(GpuExpert),
    Cpu(CpuExpert),
}

struct GpuLayerW {
    ratio: usize,
    is_kv_src: bool,
    is_idx_src: bool,
    is_cand_src: bool,
    is_engram: bool,
    attn_norm_f32: Buf,
    wq_a: GpuMatF16,
    q_norm_f32: Buf,
    wq_b: GpuMatF16,
    wkv: GpuMatF16,
    kv_norm_f32: Buf,
    wo_a_groups: Vec<GpuMatF16>, // o_groups matrices, each [o_lora, n_heads*head_dim/o_groups]
    wo_b: GpuMatF16,
    attn_sink_f32: Buf,
    gate_w: GpuMatF16,
    gate_bias: Vec<f32>,
    ffn_norm_f32: Buf,
    sh_w1: GpuMatF16,
    sh_w3: GpuMatF16,
    sh_w2: GpuMatF16,
    hc_attn_fn_gpu: Buf,
    hc_attn_scale_gpu: Buf,
    hc_attn_base_gpu: Buf,
    hc_ffn_fn_gpu: Buf,
    hc_ffn_scale_gpu: Buf,
    hc_ffn_base_gpu: Buf,
    hc_attn_fn: Vec<f32>,
    hc_attn_scale: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_ffn_fn: Vec<f32>,
    hc_ffn_scale: Vec<f32>,
    hc_ffn_base: Vec<f32>,
    comp_wkv: Option<GpuMatF16>,
    comp_wgate: Option<GpuMatF16>,
    comp_norm_f32: Option<Buf>,
    idx_wq_b: Option<GpuMatF16>,
    idx_wk: Option<GpuMatF16>,
    idx_weights_proj: Option<GpuMatF16>,
    idx_k_norm_f32: Option<Buf>,
    engram_wkv: Option<GpuMatF16>,
    engram_qk_f32: Option<Buf>,
    gu_sign_in_cpu: Vec<f32>,
    gu_sign_in_gpu: Buf,
    experts: Vec<ExpertSlot>,
    pinned_cpu_buf: Option<HostBuf>,
}

// Per-GPU reusable scratch buffers (allocated once before expert packing)
pub(crate) struct GpuScratch {
    x_f32: Buf,      // MAX_CHUNK * dim
    x_f16: Buf,      // MAX_CHUNK * (24 * dim)  (big enough for engram_wkv / wo_a / etc.)
    qr: Buf,         // MAX_CHUNK * q_lora
    q: Buf,          // MAX_CHUNK * n_heads * head_dim
    kv: Buf,         // MAX_CHUNK * head_dim
    o: Buf,          // MAX_CHUNK * n_heads * head_dim
    r: Buf,          // MAX_CHUNK * o_groups * o_lora
    attn_out: Buf,   // MAX_CHUNK * dim
    sh_g: Buf,       // MAX_CHUNK * inter
    sh_u: Buf,       // MAX_CHUNK * inter
    sh_mid: Buf,     // MAX_CHUNK * inter
    sh_out: Buf,     // MAX_CHUNK * dim
    gate_logits: Buf,// MAX_CHUNK * n_experts
    moe_y: Buf,      // MAX_CHUNK * dim
    // Expert batch buffers (M up to 8)
    exp_in: Buf,     // 8 * dim (gather)
    exp_rot: Buf,    // 8 * dim (rotated, also >= 8 * DOWN_PAD_K)
    exp_a32: Buf,    // 8 * dim / 4 (u32)
    exp_bp: Buf,     // 8 * (dim/16) * 32 (u32)
    exp_scales: Buf, // 8 * (dim/128) (f32)
    exp_suma: Buf,   // 8 * (dim/128) (i32)
    exp_ct: Buf,     // 8 (f64)
    exp_gu_out: Buf, // 8 * (2 * inter) (f32)
    exp_mid: Buf,    // 8 * inter (f32)
    exp_dn_out: Buf, // 8 * dim (f32)
    pub(crate) exp_idx: Buf,    // 8 (i32)
    exp_wts: Buf,    // 8 (f32)
    exp_idx_all: Buf, // 512 (i32) batched B>1 decode
    exp_wts_all: Buf, // 512 (f32) batched B>1 decode
    // B=1 deduplicated gate_up prep (computed once per layer instead of 6x!)
    exp_gu_a32: Buf,    // dim / 4 (u32)
    exp_gu_scales: Buf, // dim / 128 (f32)
    exp_gu_ct: Buf,     // 1 (f64)
    exp_zero_idx: Buf,  // [0i32] constant
    // __dp4a activation quantization scratch (rows <= 8)
    x_i8: Buf,          // 8 * max_f16_in (i8)
    x_i8_scale: Buf,    // 8 * (max_f16_in / 128) (f32)
    // Compressor / indexer / engram scratch
    comp_kv: Buf,    // MAX_CHUNK * head_dim
    comp_sc: Buf,    // MAX_CHUNK * head_dim
    comp_lat: Buf,   // MAX_CHUNK * head_dim
    idx_q: Buf,      // MAX_CHUNK * idx_heads * idx_dim
    idx_k: Buf,      // MAX_CHUNK * idx_dim
    idx_wts: Buf,    // MAX_CHUNK * idx_heads
    idx_scores: Buf, // MAX_CHUNK * max_comp_len (16384)
    topk_i32: Buf,   // MAX_CHUNK * idx_topk
    eng_in: Buf,     // MAX_CHUNK * 24 * engram_dim
    eng_kv: Buf,     // MAX_CHUNK * 2 * hc * dim
    h_buf: Buf,      // MAX_CHUNK * hc * dim
    hc_mix_a: Buf,   // MAX_CHUNK * 24 (f32)
    hc_mix_f: Buf,   // MAX_CHUNK * 24 (f32)
    hc_pre_in: Buf,  // MAX_CHUNK * 24 (f32)
    logits: Buf,     // MAX_CHUNK * vocab (GPU 1 only, allocated as tiny dummy on GPU 0)
    rope_freqs: Buf,
    comp_rope_freqs: Buf,
    // Streaming / Tensor-Core expert dequant scratch (reused across all experts!)
    exp_stream_raw: Buf, // 20 MiB raw packed expert staging (2x 10 MiB ping-pong slots for async DMA!)
    dma_done: [Event; 2],
    comp_done: [Event; 2],
    exp_w_f16: Buf,      // 2*inter * dim * 2 = 47.2 MiB FP16 weight scratch
    exp_srow_tmp: Buf,   // 2*inter * 4 (also >= dim * 4)
    exp_sin_tmp: Buf,    // dim * 4
    exp_sout_tmp: Buf,   // dim * 4
    exp_tc_x: Buf,       // MAX_EXP_TOK * dim * 4
    exp_tc_rot: Buf,     // MAX_EXP_TOK * dim * 4
    exp_tc_x16: Buf,     // MAX_EXP_TOK * dim * 2
    exp_tc_gu: Buf,      // MAX_EXP_TOK * 2*inter * 4
    exp_tc_mid: Buf,     // MAX_EXP_TOK * inter * 4
    exp_tc_dn: Buf,      // MAX_EXP_TOK * dim * 4
    exp_tc_wts: Buf,     // MAX_EXP_TOK * 4
    dense_w_f16: Buf,    // Shared INT8->FP16 scratch for prefill dense GEMMs (320 MiB GPU0, 88 MiB GPU1)
    snap_win: Buf,       // GPU-side verify win_kv snapshot buffer [20 * 8 * head_dim] f16 (160 KiB!)
    out_norm_f32: Option<Buf>,
    lm_head: Option<GpuMatF16>,
}

const MAX_EXP_TOK: usize = 512;

impl GpuScratch {
    fn new(gpu: &Gpu, cfg: &Config, rope: &Rope, comp_rope: &Rope, is_gpu1: bool, out_norm: Option<&[f32]>, lm_head: Option<GpuMatF16>) -> Result<Self> {
        let mc = MAX_CHUNK;
        let max_comp = 16512usize; // 16384 + decode headroom (128 tokens)
        let max_f16_in = (24 * cfg.engram_dim).max(cfg.dim).max(cfg.vocab.min(1)).max(cfg.n_heads * cfg.head_dim);
        let out_norm_f32 = match out_norm {
            Some(v) => Some(gpu.upload(v)?),
            None => None,
        };
        Ok(GpuScratch {
            x_f32: gpu.alloc(mc * cfg.dim * 4)?,
            x_f16: gpu.alloc(mc * max_f16_in * 2)?,
            qr: gpu.alloc(mc * cfg.q_lora * 4)?,
            q: gpu.alloc(mc * cfg.n_heads * cfg.head_dim * 4)?,
            kv: gpu.alloc(mc * cfg.head_dim * 4)?,
            o: gpu.alloc(mc * cfg.n_heads * cfg.head_dim * 4)?,
            r: gpu.alloc(mc * cfg.o_groups * cfg.o_lora * 4)?,
            attn_out: gpu.alloc(mc * cfg.dim * 4)?,
            sh_g: gpu.alloc(mc * cfg.inter * 4)?,
            sh_u: gpu.alloc(mc * cfg.inter * 4)?,
            sh_mid: gpu.alloc(mc * cfg.inter * 4)?,
            sh_out: gpu.alloc(mc * cfg.dim * 4)?,
            gate_logits: gpu.alloc(mc * cfg.n_experts * 4)?,
            moe_y: gpu.alloc(mc * cfg.dim * 4)?,
            exp_in: gpu.alloc(8 * cfg.dim * 4)?,
            exp_rot: gpu.alloc(8 * cfg.dim.max(DOWN_PAD_K) * 4)?,
            exp_a32: gpu.alloc(8 * (cfg.dim / 4) * 4)?,
            exp_bp: gpu.alloc(8 * (cfg.dim / 16) * 32 * 4)?,
            exp_scales: gpu.alloc(8 * (cfg.dim / 128) * 4)?,
            exp_suma: gpu.alloc(8 * (cfg.dim / 128) * 4)?,
            exp_ct: gpu.alloc(8 * 8)?,
            exp_gu_out: gpu.alloc(8 * 2 * cfg.inter * 4)?,
            exp_mid: gpu.alloc(8 * cfg.inter * 4)?,
            exp_dn_out: gpu.alloc(8 * cfg.dim * 4)?,
            exp_idx: gpu.alloc(8 * 4)?,
            exp_wts: gpu.alloc(8 * 4)?,
            exp_idx_all: gpu.alloc(512 * 4)?,
            exp_wts_all: gpu.alloc(512 * 4)?,
            exp_gu_a32: gpu.alloc((cfg.dim / 4) * 4)?,
            exp_gu_scales: gpu.alloc((cfg.dim / 128) * 4)?,
            exp_gu_ct: gpu.alloc(8)?,
            exp_zero_idx: gpu.upload(&[0i32; 1])?,
            x_i8: gpu.alloc(8 * max_f16_in)?,
            x_i8_scale: gpu.alloc(8 * (max_f16_in / 128 + 1) * 4)?,
            comp_kv: gpu.alloc(mc * cfg.head_dim * 4)?,
            comp_sc: gpu.alloc(mc * cfg.head_dim * 4)?,
            comp_lat: gpu.alloc(mc * cfg.head_dim * 4)?,
            idx_q: gpu.alloc(mc * cfg.idx_heads * cfg.idx_dim * 4)?,
            idx_k: gpu.alloc(mc * cfg.idx_dim * 4)?,
            idx_wts: gpu.alloc(mc * cfg.idx_heads * 4)?,
            idx_scores: gpu.alloc(mc * max_comp * 4)?,
            topk_i32: gpu.alloc(mc * cfg.idx_topk * 4)?,
            eng_in: gpu.alloc(mc * (cfg.engram_ngram - 1) * cfg.engram_heads * cfg.engram_dim * 4)?,
            eng_kv: gpu.alloc(mc * (cfg.hc + 1) * cfg.dim * 4)?,
            h_buf: gpu.alloc(mc * cfg.hc * cfg.dim * 4)?,
            hc_mix_a: gpu.alloc(mc * 24 * 4)?,
            hc_mix_f: gpu.alloc(mc * 24 * 4)?,
            hc_pre_in: gpu.alloc(mc * 24 * 4)?,
            logits: gpu.alloc(if is_gpu1 { 8 * cfg.vocab * 4 } else { 16 })?,
            rope_freqs: gpu.upload(&rope.freqs)?,
            comp_rope_freqs: gpu.upload(&comp_rope.freqs)?,
            exp_stream_raw: gpu.alloc(32 * 1024 * 1024)?,
            dma_done: [gpu.event()?, gpu.event()?],
            comp_done: [gpu.event()?, gpu.event()?],
            exp_w_f16: gpu.alloc((2 * cfg.inter).max(cfg.dim) * cfg.dim * 2)?,
            exp_srow_tmp: gpu.alloc((2 * cfg.inter).max(cfg.dim) * 4)?,
            exp_sin_tmp: gpu.alloc(cfg.dim * 4)?,
            exp_sout_tmp: gpu.alloc(cfg.dim * 4)?,
            exp_tc_x: gpu.alloc(MAX_EXP_TOK * cfg.dim * 4)?,
            exp_tc_rot: gpu.alloc(MAX_EXP_TOK * cfg.dim * 4)?,
            exp_tc_x16: gpu.alloc(MAX_EXP_TOK * cfg.dim * 2)?,
            exp_tc_gu: gpu.alloc(MAX_EXP_TOK * 2 * cfg.inter * 4)?,
            exp_tc_mid: gpu.alloc(MAX_EXP_TOK * cfg.inter * 4)?,
            exp_tc_dn: gpu.alloc(MAX_EXP_TOK * cfg.dim * 4)?,
            exp_tc_wts: gpu.alloc(MAX_EXP_TOK * 4)?,
            dense_w_f16: gpu.alloc(if is_gpu1 { 260 * 1024 * 1024 } else { 320 * 1024 * 1024 })?,
            snap_win: gpu.alloc(8 * 20 * 8 * cfg.head_dim * 2)?,
            out_norm_f32,
            lm_head,
        })
    }
}

pub(crate) struct GpuContext {
    pub(crate) gpu: Gpu,
    pub(crate) fm: Fitq2Mod,
    pub(crate) sc: GpuScratch,
}

unsafe impl Send for GpuContext {}

#[derive(Default, Clone, Copy)]
pub struct Fitq2CudaStats {
    pub steps: u64,
    pub prefill_tokens: u64,
    pub gpu_expert_hits: u64,
    pub cpu_expert_hits: u64,
    pub engram_rows: u64,
    pub dense_us: u128,
    pub attn_us: u128,
    pub expert_gpu_us: u128,
    pub expert_cpu_us: u128,
    pub engram_us: u128,
    pub hc_us: u128,
}

pub struct Fitq2CudaModel {
    pub cfg: Config,
    pub embed: Vec<f32>,
    pub out_norm: Vec<f32>,
    pub(crate) g0: GpuContext,
    pub(crate) g1: GpuContext,
    pub(crate) layers: Vec<GpuLayerW>,
    pub engram_tables: HashMap<usize, EngramTable>,
    pub token_map: Vec<u32>,
    pub engram_primes: Vec<Vec<Vec<u64>>>,
    pub engram_multipliers: Vec<Vec<u64>>,
    pub engram_pad: u32,
    pub stats: Arc<Mutex<Fitq2CudaStats>>,
    pub expert_counts: Arc<Mutex<Vec<Vec<u64>>>>,
    pub gpu0_experts: usize,
    pub gpu1_experts: usize,
    pub cpu_experts: usize,
    _expert_arena0: Buf,
    _expert_arena1: Buf,
    span_b_graphs: Mutex<HashMap<(usize, usize), CudaGraph>>,
    span_c_graphs: Mutex<HashMap<(usize, usize), CudaGraph>>,
    pinned_stage0: Mutex<Option<HostBuf>>,
    pinned_stage1: Mutex<Option<HostBuf>>,
}

/// Opt-in tap capture for speculative drafters (DSpark / DFly2-B6). Never allocated on plain decode.
#[derive(Default)]
pub struct TapCapture {
    /// Target layers to capture the BF16-rounded mean of the `hc=4` residual streams entering attention.
    pub hc_mean_layers: Vec<usize>,
    /// Target `is_idx_src` layers to capture causal `topk_i32` rows `[m, topk_host_k]`.
    pub topk_layers: Vec<usize>,
    /// Whether to capture post-`hc_pre` + post-`out_norm` final hidden states `[m, dim]`.
    pub want_last_hidden: bool,
    /// Captured `[m, dim]` f32 BF16-rounded mean residual per requested layer.
    pub hc_means: HashMap<usize, Vec<f32>>,
    /// Captured `(topk_host_k, flat_i32[m * topk_host_k])` per requested index layer.
    pub topk: HashMap<usize, (usize, Vec<i32>)>,
    /// Captured `[m, dim]` f32 final hidden states (after `out_norm`, before `lm_head`).
    pub last_hidden: Vec<f32>,
    /// Captured raw `[m, hc, dim]` f32 residual entering attention (if `want_raw_hc` is true).
    pub want_raw_hc: bool,
    pub hc_raw: HashMap<usize, Vec<f32>>,
}

impl TapCapture {
    pub fn for_layers(hc_mean_layers: Vec<usize>, topk_layers: Vec<usize>, want_last_hidden: bool) -> Self {
        Self {
            hc_mean_layers,
            topk_layers,
            want_last_hidden,
            ..Default::default()
        }
    }

    pub fn clear(&mut self) {
        self.hc_means.clear();
        self.topk.clear();
        self.last_hidden.clear();
        self.hc_raw.clear();
    }
}

/// Rewind snapshot taken right before a `same_stream_seq` speculative verify pass of `t` tokens at `p0`.
pub struct VerifySnap {
    pub p0: usize,
    pub t: usize,
    engram_len: usize,
    comp_len: Vec<usize>,
    idx_k_len: Vec<usize>,
    comp_carry_saved: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    comp_carry_hist: Vec<Vec<(usize, Vec<f32>, Vec<f32>)>>, // (r, kv_r, sc_r) for even (p0 + r)
}

// ---------------------------------------------------------------------------
// Per-stream KV cache state (kept on the layer's owning GPU!)
// ---------------------------------------------------------------------------

pub(crate) struct LayerKvGpu {
    pub(crate) win_kv: Buf,            // [WIN_CAP, head_dim] f16
    pub(crate) comp_kv: Option<Buf>,   // [max_comp, head_dim] f16 (only kv_sources)
    pub(crate) comp_kv_prev: Option<Vec<f32>>, // for ratio=2 odd/even buffering
    pub(crate) comp_sc_prev: Option<Vec<f32>>,
    pub(crate) idx_k: Option<Buf>,     // [max_comp, idx_dim] f32 (only kv_sources)
    pub(crate) comp_len: usize,
    pub(crate) idx_k_len: usize,
}

pub struct CudaState {
    pub pos: usize,
    pub h: Vec<f32>, // [hc * dim]
    pub(crate) layers: Vec<LayerKvGpu>,
    pub engram_hist: Vec<i64>,
    pub candidates: Vec<bool>,
    pub comp_src: usize,
    pub idxk_src: usize,
    max_seq: usize,
}

impl CudaState {
    pub fn new(m: &Fitq2CudaModel, max_seq: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(m.cfg.n_layers);
        for l in 0..m.cfg.n_layers {
            let g = if l < SPLIT_LAYER { &m.g0.gpu } else { &m.g1.gpu };
            let lw = &m.layers[l];
            let max_comp = if lw.ratio > 0 { max_seq.div_ceil(lw.ratio) + 4 } else { 0 };
            let win_kv = g.alloc_zeroed(WIN_CAP * m.cfg.head_dim * 2)?;
            let comp_kv = if lw.is_kv_src { Some(g.alloc_zeroed(max_comp * m.cfg.head_dim * 2)?) } else { None };
            let idx_k = if lw.is_kv_src { Some(g.alloc_zeroed(max_comp * m.cfg.idx_dim * 4)?) } else { None };
            layers.push(LayerKvGpu {
                win_kv,
                comp_kv,
                comp_kv_prev: if lw.is_kv_src && lw.ratio == 2 { Some(vec![0.0; m.cfg.head_dim]) } else { None },
                comp_sc_prev: if lw.is_kv_src && lw.ratio == 2 { Some(vec![0.0; m.cfg.head_dim]) } else { None },
                idx_k,
                comp_len: 0,
                idx_k_len: 0,
            });
        }
        Ok(CudaState {
            pos: 0,
            h: vec![0.0; m.cfg.hc * m.cfg.dim],
            layers,
            engram_hist: Vec::with_capacity(max_seq + 64),
            candidates: Vec::new(),
            comp_src: 0,
            idxk_src: 0,
            max_seq,
        })
    }
}

// ---------------------------------------------------------------------------
// Helpers for loading
// ---------------------------------------------------------------------------

fn sign_vec_from_parts(st: &SafeTensors, man: &FitqManifest, name: &str, part: &str, n: usize) -> Result<Vec<f32>> {
    let bytes = part_bytes(st, man, name, part)?;
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    Ok(sign_vec_pub(&words, n))
}

fn load_expert_raw_u32(st: &SafeTensors, man: &FitqManifest, name: &str, pad_k: usize) -> Result<(CodeDesc, f32, Vec<u32>, Vec<f32>, Option<Vec<f32>>, usize, usize)> {
    let rec = man.tensors.get(name).with_context(|| format!("expert {name} missing"))?;
    let desc = rec.descriptor().with_context(|| format!("{name}: unsupported code"))?;
    let unit = rec.unit.unwrap_or_else(|| f32::from_bits(desc.unit_bits));
    let (n, k) = (rec.shape[0], rec.shape[1]);
    let streams_b = part_bytes(st, man, name, "streams")?;
    let mut words: Vec<u32> = streams_b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let s_row_b = part_bytes(st, man, name, "s_row")?;
    let s_row: Vec<f32> = s_row_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let out_signs = if rec.rot_out.unwrap_or(1) > 1 {
        Some(sign_vec_from_parts(st, man, name, "out_signs", n)?)
    } else {
        None
    };
    if pad_k > k {
        let extra_kt = (pad_k - k) / 16;
        let n_nt = n / 16;
        words.resize(words.len() + extra_kt * n_nt * desc.w, 0);
    }
    Ok((desc, unit, words, s_row, out_signs, n, k))
}

fn load_expert_cpu_repacked(st: &SafeTensors, man: &FitqManifest, name: &str) -> Result<(CodeDesc, f32, Vec<u8>, Vec<f32>, Option<Vec<f32>>)> {
    let rec = man.tensors.get(name).with_context(|| format!("expert {name} missing"))?;
    let desc = rec.descriptor().with_context(|| format!("{name}: unsupported code"))?;
    let unit = rec.unit.unwrap_or_else(|| f32::from_bits(desc.unit_bits));
    let (n, k) = (rec.shape[0], rec.shape[1]);
    let streams_b = part_bytes(st, man, name, "streams")?;
    let words: Vec<u32> = streams_b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
    let ntiles = (k / 16) * (n / 16);
    let tiles = fitq2_k6::repack_tiles_k6(desc, &words, ntiles)?;
    let s_row_b = part_bytes(st, man, name, "s_row")?;
    let s_row: Vec<f32> = s_row_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let out_signs = if rec.rot_out.unwrap_or(1) > 1 {
        Some(sign_vec_from_parts(st, man, name, "out_signs", n)?)
    } else {
        None
    };
    Ok((desc, unit, tiles, s_row, out_signs))
}

fn launch_f32_to_f16(gpu: &Gpu, fm: &Fitq2Mod, src: u64, dst: u64, n: usize) -> Result<()> {
    gpu.launch(
        fm.f32_to_f16,
        ((n as u32).div_ceil(256), 1, 1),
        256,
        0,
        &[Arg::P(src), Arg::P(dst), Arg::I(n as i32)],
    )
}

fn deq_i8_to_ptr(gpu: &Gpu, fm: &Fitq2Mod, w: &GpuMatF16, dst_ptr: u64) -> Result<()> {
    let deq_grid_x = if (w.inp & 15) == 0 && (w.gs & 15) == 0 {
        ((w.inp >> 4) as u32).div_ceil(256)
    } else {
        (w.inp as u32).div_ceil(256)
    };
    gpu.launch(
        fm.deq_i8_f16,
        (deq_grid_x, w.out as u32, 1),
        256,
        0,
        &[
            Arg::P(w.buf.ptr),
            Arg::P(w.scale.ptr),
            Arg::P(dst_ptr),
            Arg::I(w.out as i32),
            Arg::I(w.inp as i32),
            Arg::I(w.gs as i32),
            Arg::I(w.n_groups as i32),
        ],
    )
}

fn gemm_f32_predeq(gpu: &Gpu, fm: &Fitq2Mod, sc: &GpuScratch, x_f32: u64, w: &GpuMatF16, w_f16_ptr: u64, y_f32: u64, rows: usize) -> Result<()> {
    launch_f32_to_f16(gpu, fm, x_f32, sc.x_f16.ptr, rows * w.inp)?;
    gpu.gemm_f16(sc.x_f16.ptr, w_f16_ptr, y_f32, rows, w.inp, w.out, w.out)
}

fn gemm_f32_via_f16_opt_quant(gpu: &Gpu, fm: &Fitq2Mod, sc: &GpuScratch, x_f32: u64, w: &GpuMatF16, y_f32: u64, rows: usize, w_scratch_off: usize, skip_quant_x: bool) -> Result<()> {
    let w_f16_bytes = w.out * w.inp * 2;
    if rows <= 8 || w_scratch_off + w_f16_bytes > sc.dense_w_f16.bytes {
        // Chunk rows into groups of <=8 so __dp4a / batched GEMV reads each weight tile ONCE!
        let mut r0 = 0usize;
        while r0 < rows {
            let chunk = (rows - r0).min(8);
            let xr = x_f32 + (r0 * w.inp * 4) as u64;
            let yr = y_f32 + (r0 * w.out * 4) as u64;
            if w.gs == 128 && (w.inp & 127) == 0 {
                if !(skip_quant_x && r0 == 0 && rows <= 8) {
                    gpu.launch(
                        fm.quant_x_i8,
                        (w.n_groups as u32, chunk as u32, 1),
                        32,
                        0,
                        &[
                            Arg::P(xr), Arg::P(sc.x_i8.ptr), Arg::P(sc.x_i8_scale.ptr),
                            Arg::I(w.inp as i32), Arg::I(w.n_groups as i32), Arg::I(w.inp as i32),
                        ],
                    )?;
                }
                static MAX_1R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let max_1r = *MAX_1R.get_or_init(|| {
                    std::env::var("FITQ2_1R_MAX_OUT").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(131072)
                });
                static DP4A_MODE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let dp4a_mode = *DP4A_MODE.get_or_init(|| {
                    std::env::var("FITQ2_DP4A_MODE").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(4)
                });
                if w.out <= max_1r {
                    // opt31: block=32 dp4a_1r for B=1, 4out_4w for B=4/8 (incl lm_head: 1267 vs 1771 us!), 2out_4w for B=2!
                    let (kern, rows_per_warp) = if dp4a_mode == 0 || chunk == 1 || w.out < 1024 {
                        (fm.gemv_i8_dp4a_1r, 0usize)
                    } else if dp4a_mode == 1 {
                        (fm.gemv_i8_dp4a_1r_4w, 1usize)
                    } else if dp4a_mode == 4 && chunk >= 4 && w.out >= 4096 {
                        (fm.gemv_i8_dp4a_4out_4w, 4usize)
                    } else {
                        (fm.gemv_i8_dp4a_2out_4w, 2usize)
                    };
                    if rows_per_warp == 0 {
                        gpu.launch(
                            kern,
                            (w.out as u32, 1, 1),
                            32,
                            0,
                            &[
                                Arg::P(w.buf.ptr), Arg::P(w.scale.ptr),
                                Arg::P(sc.x_i8.ptr), Arg::P(sc.x_i8_scale.ptr),
                                Arg::P(yr),
                                Arg::I(w.out as i32), Arg::I(w.inp as i32),
                                Arg::I(chunk as i32), Arg::I(w.n_groups as i32), Arg::I(w.out as i32),
                            ],
                        )?;
                    } else {
                        let grid_x = (w.out as u32).div_ceil((4 * rows_per_warp) as u32);
                        gpu.launch(
                            kern,
                            (grid_x, 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(w.buf.ptr), Arg::P(w.scale.ptr),
                                Arg::P(sc.x_i8.ptr), Arg::P(sc.x_i8_scale.ptr),
                                Arg::P(yr),
                                Arg::I(w.out as i32), Arg::I(w.inp as i32),
                                Arg::I(chunk as i32), Arg::I(w.n_groups as i32), Arg::I(w.out as i32),
                            ],
                        )?;
                    }
                } else {
                    gpu.launch(
                        fm.gemv_i8_dp4a,
                        ((w.out as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(w.buf.ptr), Arg::P(w.scale.ptr),
                            Arg::P(sc.x_i8.ptr), Arg::P(sc.x_i8_scale.ptr),
                            Arg::P(yr),
                            Arg::I(w.out as i32), Arg::I(w.inp as i32),
                            Arg::I(chunk as i32), Arg::I(w.n_groups as i32), Arg::I(w.out as i32),
                        ],
                    )?;
                }
            } else {
                gpu.launch(
                    fm.gemv_i8,
                    ((w.out as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(w.buf.ptr), Arg::P(w.scale.ptr),
                        Arg::P(xr), Arg::P(yr),
                        Arg::I(w.out as i32), Arg::I(w.inp as i32),
                        Arg::I(chunk as i32), Arg::I(w.gs as i32), Arg::I(w.n_groups as i32),
                    ],
                )?;
            }
            r0 += chunk;
        }
        return Ok(());
    }
    let nx = rows * w.inp;
    launch_f32_to_f16(gpu, fm, x_f32, sc.x_f16.ptr, nx)?;
    let w_ptr = sc.dense_w_f16.ptr + w_scratch_off as u64;
    deq_i8_to_ptr(gpu, fm, w, w_ptr)?;
    gpu.gemm_f16(sc.x_f16.ptr, w_ptr, y_f32, rows, w.inp, w.out, w.out)
}

fn gemm_f32_via_f16_at(gpu: &Gpu, fm: &Fitq2Mod, sc: &GpuScratch, x_f32: u64, w: &GpuMatF16, y_f32: u64, rows: usize, w_scratch_off: usize) -> Result<()> {
    gemm_f32_via_f16_opt_quant(gpu, fm, sc, x_f32, w, y_f32, rows, w_scratch_off, false)
}

fn gemm_f32_via_f16(gpu: &Gpu, fm: &Fitq2Mod, sc: &GpuScratch, x_f32: u64, w: &GpuMatF16, y_f32: u64, rows: usize) -> Result<()> {
    gemm_f32_via_f16_at(gpu, fm, sc, x_f32, w, y_f32, rows, 0)
}

// ---------------------------------------------------------------------------
// Load model onto 2× RTX 2080 Ti + host RAM + SSD Engram
// ---------------------------------------------------------------------------

struct PrefillSplitIn {
    h_bf16: Vec<u16>,
    h_f32: Vec<f32>,
    pre_mix: Vec<f32>,
    use_gpu_res: bool,
}

impl Fitq2CudaModel {
    pub fn load(dir: &Path, tokenizer_path: &Path, threads: usize, vram_reserve_mb: usize) -> Result<Self> {
        Self::load_with_tier(dir, tokenizer_path, threads, vram_reserve_mb, None)
    }

    pub fn load_with_tier(dir: &Path, tokenizer_path: &Path, threads: usize, vram_reserve_mb: usize, tier_file: Option<&Path>) -> Result<Self> {
        Self::load_with_options(dir, tokenizer_path, threads, vram_reserve_mb, 0, tier_file)
    }

    pub fn load_with_options(
        dir: &Path,
        tokenizer_path: &Path,
        threads: usize,
        vram_reserve_mb: usize,
        extra_reserve_gpu1_bytes: usize,
        tier_file: Option<&Path>,
    ) -> Result<Self> {
        let t_all = Instant::now();
        let _ = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build_global();
        let cfg_json: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("config.json")?)?;
        let tc = &cfg_json["text_config"];
        let rs = &tc["rope_scaling"];
        let cfg = Config {
            vocab: cfg_usize(tc, "vocab_size"),
            dim: cfg_usize(tc, "hidden_size"),
            inter: cfg_usize(tc, "moe_intermediate_size"),
            n_layers: cfg_usize(tc, "num_hidden_layers"),
            n_heads: cfg_usize(tc, "num_attention_heads"),
            head_dim: cfg_usize(tc, "head_dim"),
            rope_dim: cfg_usize(tc, "qk_rope_head_dim"),
            q_lora: cfg_usize(tc, "q_lora_rank"),
            o_lora: cfg_usize(tc, "o_lora_rank"),
            o_groups: cfg_usize(tc, "o_groups"),
            n_experts: cfg_usize(tc, "n_routed_experts"),
            top_k: cfg_usize(tc, "num_experts_per_tok"),
            window: cfg_usize(tc, "sliding_window"),
            idx_heads: cfg_usize(tc, "index_n_heads"),
            idx_dim: cfg_usize(tc, "index_head_dim"),
            idx_topk: cfg_usize(tc, "index_topk"),
            cand_layer: cfg_usize(tc, "candidate_source_layer_id"),
            cand_blocks: cfg_usize(tc, "candidate_topk_blocks"),
            cand_block: cfg_usize(tc, "candidate_block_size"),
            hc: cfg_usize(tc, "hc_mult"),
            sinkhorn_iters: cfg_usize(tc, "hc_sinkhorn_iters"),
            hc_eps: cfg_f32(tc, "hc_eps"),
            eps: cfg_f32(tc, "rms_norm_eps"),
            swiglu_limit: cfg_f32(tc, "swiglu_limit"),
            route_scale: cfg_f32(tc, "routed_scaling_factor"),
            rope_theta: cfg_f32(tc, "rope_theta"),
            compress_rope_theta: cfg_f32(tc, "compress_rope_theta"),
            rope_factor: rs["factor"].as_f64().unwrap() as f32,
            beta_fast: rs["beta_fast"].as_f64().unwrap() as f32,
            beta_slow: rs["beta_slow"].as_f64().unwrap() as f32,
            original_seq_len: rs["original_max_position_embeddings"].as_u64().unwrap() as usize,
            compress_ratios: cfg_vec(tc, "compress_ratios"),
            kv_sources: cfg_vec(tc, "kv_source_layer_ids"),
            index_sources: cfg_vec(tc, "index_source_layer_ids"),
            engram_layers: cfg_vec(tc, "engram_layer_ids"),
            engram_rows: cfg_vec(tc, "engram_num_embeddings").iter().map(|&v| v as u64).collect(),
            engram_heads: cfg_usize(tc, "engram_n_heads"),
            engram_dim: cfg_usize(tc, "engram_head_dim"),
            engram_ngram: cfg_usize(tc, "engram_max_ngram_size"),
            engram_pad: cfg_usize(tc, "engram_pad_token_id") as i64,
            engram_token_map: vec![],
            engram_primes: vec![],
            engram_multipliers: vec![],
            dspark_targets: tc["dspark_target_layer_ids"]
                .as_array()
                .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
                .unwrap_or_default(),
            expert_rot: vec![],
        };
        let n_gpu = Gpu::count()?;
        anyhow::ensure!(n_gpu >= 2, "fitq2_cuda requires 2 GPUs, found {n_gpu}");
        let gpu0 = Gpu::new(0)?;
        let gpu1 = Gpu::new(1)?;
        let fm0 = Fitq2Mod::load(&gpu0)?;
        let fm1 = Fitq2Mod::load(&gpu1)?;
        eprintln!("fitq2-cuda: GPU0={} (sm_{}), GPU1={} (sm_{})", gpu0.name, gpu0.arch, gpu1.name, gpu1.arch);

        let rope = Rope::new(cfg.rope_dim, 0, cfg.rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow);
        let comp_rope = Rope::new(cfg.rope_dim, cfg.original_seq_len, cfg.compress_rope_theta, cfg.rope_factor, cfg.beta_fast, cfg.beta_slow);

        let man = FitqManifest::load(dir)?;
        // Validate Engram layout & open SSD-backed tables FIRST (fails in <1s if tokenizer mismatches!)
        let (token_map, primes, multipliers, pad_id) = build_engram_layout(tc, tokenizer_path)?;
        let mut engram_tables = HashMap::new();
        for &l in &cfg.engram_layers {
            let name = format!("layers.{l}.engram.embed.weight");
            engram_tables.insert(l, EngramTable::open(dir, &man, &name)?);
        }
        let st = SafeTensors::open(dir, &[])?;

        eprintln!("fitq2-cuda: loading embed, head (GPU1 FP16), out_norm...");
        let embed = dequant_int8row(&st, &man, "embed.weight")?;
        let head_f32 = dequant_dense(&st, &man, "head.weight")?;
        let out_norm = decode_exact(&st, &man, "norm.weight")?;
        let lm_head = GpuMatF16::from_f32(&gpu1, &fm1, &head_f32, cfg.vocab, cfg.dim)?;
        drop(head_f32);

        let sc0 = GpuScratch::new(&gpu0, &cfg, &rope, &comp_rope, false, None, None)?;
        let sc1 = GpuScratch::new(&gpu1, &cfg, &rope, &comp_rope, true, Some(&out_norm), Some(lm_head))?;
        let g0 = GpuContext { gpu: gpu0, fm: fm0, sc: sc0 };
        let g1 = GpuContext { gpu: gpu1, fm: fm1, sc: sc1 };

        // Warm up cuBLAS workspaces on both GPUs before measuring free VRAM for experts
        for gc in [&g0, &g1] {
            let _ = gc.gpu.gemm_f16(gc.sc.x_f16.ptr, gc.sc.x_f16.ptr, gc.sc.x_f32.ptr, 8, 64, 64, 64);
            gc.gpu.sync()?;
        }

        // Pass 1: upload ALL dense weights to GPU 0 (layers 0..20) and GPU 1 (layers 20..40)
        let mut layers: Vec<GpuLayerW> = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let t_l = Instant::now();
            let gc = if l < SPLIT_LAYER { &g0 } else { &g1 };
            let (gpu, fm) = (&gc.gpu, &gc.fm);
            let p = format!("layers.{l}");
            let any = |name: &str| -> Result<Option<Vec<f32>>> {
                if !man.tensors.contains_key(name) {
                    return Ok(None);
                }
                let rec = man.tensors.get(name).unwrap();
                if rec.kind == "exact" {
                    decode_exact(&st, &man, name).map(Some)
                } else {
                    dequant_dense(&st, &man, name).map(Some)
                }
            };
            let up_mat = |name: &str, out: usize, inp: usize| -> Result<GpuMatF16> {
                let v = dequant_dense(&st, &man, name)?;
                GpuMatF16::from_f32(gpu, fm, &v, out, inp)
            };
            let up_opt_mat = |name: &str, out: usize, inp: usize| -> Result<Option<GpuMatF16>> {
                match any(name)? {
                    Some(v) => Ok(Some(GpuMatF16::from_f32(gpu, fm, &v, out, inp)?)),
                    None => Ok(None),
                }
            };
            let up_opt_f32 = |name: &str| -> Result<Option<Buf>> {
                match any(name)? {
                    Some(v) => Ok(Some(gpu.upload(&v)?)),
                    None => Ok(None),
                }
            };

            let wq_a = up_mat(&format!("{p}.attn.wq_a.weight"), cfg.q_lora, cfg.dim)?;
            let wq_b = up_mat(&format!("{p}.attn.wq_b.weight"), cfg.n_heads * cfg.head_dim, cfg.q_lora)?;
            let wkv = up_mat(&format!("{p}.attn.wkv.weight"), cfg.head_dim, cfg.dim)?;
            let wo_a_all = dequant_dense(&st, &man, &format!("{p}.attn.wo_a.weight"))?;
            let gsz = cfg.n_heads * cfg.head_dim / cfg.o_groups;
            let mut wo_a_groups = Vec::with_capacity(cfg.o_groups);
            for gi in 0..cfg.o_groups {
                let slice = &wo_a_all[gi * cfg.o_lora * gsz..(gi + 1) * cfg.o_lora * gsz];
                wo_a_groups.push(GpuMatF16::from_f32(gpu, fm, slice, cfg.o_lora, gsz)?);
            }
            drop(wo_a_all);
            let wo_b = up_mat(&format!("{p}.attn.wo_b.weight"), cfg.dim, cfg.o_groups * cfg.o_lora)?;
            let gate_w_f32 = decode_exact(&st, &man, &format!("{p}.ffn.gate.weight"))?;
            let gate_w = GpuMatF16::from_f32(gpu, fm, &gate_w_f32, cfg.n_experts, cfg.dim)?;
            let sh_w1 = up_mat(&format!("{p}.ffn.shared_experts.w1.weight"), cfg.inter, cfg.dim)?;
            let sh_w3 = up_mat(&format!("{p}.ffn.shared_experts.w3.weight"), cfg.inter, cfg.dim)?;
            let sh_w2 = up_mat(&format!("{p}.ffn.shared_experts.w2.weight"), cfg.dim, cfg.inter)?;

            let comp_wkv = up_opt_mat(&format!("{p}.attn.compressor.wkv.weight"), cfg.head_dim, cfg.dim)?;
            let comp_wgate = up_opt_mat(&format!("{p}.attn.compressor.wgate.weight"), cfg.head_dim, cfg.dim)?;
            let comp_norm_f32 = up_opt_f32(&format!("{p}.attn.compressor.norm.weight"))?;
            let idx_wq_b = up_opt_mat(&format!("{p}.attn.indexer.wq_b.weight"), cfg.idx_heads * cfg.idx_dim, cfg.q_lora)?;
            let idx_wk = up_opt_mat(&format!("{p}.attn.indexer.wk.weight"), cfg.idx_dim, cfg.head_dim)?;
            let idx_weights_proj = up_opt_mat(&format!("{p}.attn.indexer.weights_proj.weight"), cfg.idx_heads, cfg.dim)?;
            let idx_k_norm_f32 = up_opt_f32(&format!("{p}.attn.indexer.k_norm.weight"))?;

            let is_engram = cfg.engram_layers.contains(&l);
            let (engram_wkv, engram_qk_f32) = if is_engram {
                let in_d = (cfg.engram_ngram - 1) * cfg.engram_heads * cfg.engram_dim;
                let wkv_e = up_mat(&format!("{p}.engram.wkv.weight"), (cfg.hc + 1) * cfg.dim, in_d)?;
                let q = decode_exact(&st, &man, &format!("{p}.engram.q_weight"))?;
                let k = decode_exact(&st, &man, &format!("{p}.engram.k_weight"))?;
                let qk: Vec<f32> = q.iter().zip(&k).map(|(a, b)| a * b).collect();
                (Some(wkv_e), Some(gpu.upload(&qk)?))
            } else {
                (None, None)
            };

            let first_gu = format!("{p}.ffn.experts.0.gate_up");
            let first_rec = man.tensors.get(&first_gu).with_context(|| format!("{first_gu} missing"))?;
            let sign_name = first_rec.sign_in.as_ref().and_then(|s| s.as_deref()).with_context(|| format!("{first_gu}: sign_in missing"))?;
            let gu_sign_in_cpu = load_signs(&st, &man, sign_name)?;
            let gu_sign_in_gpu = gpu.upload(&gu_sign_in_cpu)?;

            layers.push(GpuLayerW {
                ratio: cfg.compress_ratios[l],
                is_kv_src: cfg.kv_sources.contains(&l),
                is_idx_src: cfg.index_sources.contains(&l),
                is_cand_src: l == cfg.cand_layer,
                is_engram,
                attn_norm_f32: gpu.upload(&decode_exact(&st, &man, &format!("{p}.attn_norm.weight"))?)?,
                wq_a,
                q_norm_f32: gpu.upload(&decode_exact(&st, &man, &format!("{p}.attn.q_norm.weight"))?)?,
                wq_b,
                wkv,
                kv_norm_f32: gpu.upload(&decode_exact(&st, &man, &format!("{p}.attn.kv_norm.weight"))?)?,
                wo_a_groups,
                wo_b,
                attn_sink_f32: gpu.upload(&decode_exact(&st, &man, &format!("{p}.attn.attn_sink"))?)?,
                gate_w,
                gate_bias: decode_exact(&st, &man, &format!("{p}.ffn.gate.bias"))?,
                ffn_norm_f32: gpu.upload(&decode_exact(&st, &man, &format!("{p}.ffn_norm.weight"))?)?,
                sh_w1,
                sh_w3,
                sh_w2,
                hc_attn_fn_gpu: gpu.upload(&decode_exact(&st, &man, &format!("{p}.hc_attn_fn"))?)?,
                hc_attn_scale_gpu: gpu.upload(&decode_exact(&st, &man, &format!("{p}.hc_attn_scale"))?)?,
                hc_attn_base_gpu: gpu.upload(&decode_exact(&st, &man, &format!("{p}.hc_attn_base"))?)?,
                hc_ffn_fn_gpu: gpu.upload(&decode_exact(&st, &man, &format!("{p}.hc_ffn_fn"))?)?,
                hc_ffn_scale_gpu: gpu.upload(&decode_exact(&st, &man, &format!("{p}.hc_ffn_scale"))?)?,
                hc_ffn_base_gpu: gpu.upload(&decode_exact(&st, &man, &format!("{p}.hc_ffn_base"))?)?,
                hc_attn_fn: decode_exact(&st, &man, &format!("{p}.hc_attn_fn"))?,
                hc_attn_scale: decode_exact(&st, &man, &format!("{p}.hc_attn_scale"))?,
                hc_attn_base: decode_exact(&st, &man, &format!("{p}.hc_attn_base"))?,
                hc_ffn_fn: decode_exact(&st, &man, &format!("{p}.hc_ffn_fn"))?,
                hc_ffn_scale: decode_exact(&st, &man, &format!("{p}.hc_ffn_scale"))?,
                hc_ffn_base: decode_exact(&st, &man, &format!("{p}.hc_ffn_base"))?,
                comp_wkv,
                comp_wgate,
                comp_norm_f32,
                idx_wq_b,
                idx_wk,
                idx_weights_proj,
                idx_k_norm_f32,
                engram_wkv,
                engram_qk_f32,
                gu_sign_in_cpu,
                gu_sign_in_gpu,
                experts: Vec::with_capacity(cfg.n_experts),
                pinned_cpu_buf: None,
            });
            if l % 5 == 0 || l == cfg.n_layers - 1 {
                eprintln!("fitq2-cuda: dense layer {l}/{} uploaded in {:.2} s", cfg.n_layers, t_l.elapsed().as_secs_f32());
            }
        }

        // Compute how many bytes of experts fit on GPU 0 and GPU 1 after dense + scratch + reserve
        let reserve = vram_reserve_mb * 1024 * 1024;
        let (free0, tot0) = g0.gpu.mem_info()?;
        let (free1, tot1) = g1.gpu.mem_info()?;
        let mut budget0 = free0.saturating_sub(reserve);
        let mut budget1 = free1.saturating_sub(reserve.saturating_add(extra_reserve_gpu1_bytes));
        eprintln!(
            "fitq2-cuda: after dense+scratch — GPU0 free {:.2}/{:.2} GiB (expert budget {:.2} GiB), GPU1 free {:.2}/{:.2} GiB (expert budget {:.2} GiB)",
            free0 as f64 / (1u64 << 30) as f64, tot0 as f64 / (1u64 << 30) as f64, budget0 as f64 / (1u64 << 30) as f64,
            free1 as f64 / (1u64 << 30) as f64, tot1 as f64 / (1u64 << 30) as f64, budget1 as f64 / (1u64 << 30) as f64,
        );

        // Decide GPU vs CPU expert assignment:
        // If --tier-file is supplied (e.g. tier.mayaxs-warmed.json), sort each GPU's (layer, expert)
        // pairs by learned heat score (usage.score) descending so the hottest experts stay in VRAM!
        // Otherwise fall back to uniform round-robin by expert index.
        let mut is_gpu: Vec<Vec<bool>> = vec![vec![false; cfg.n_experts]; cfg.n_layers];
        let align256 = |x: usize| (x + 255) & !255;
        let expert_gpu_bytes = |l: usize, e: usize| -> usize {
            let gu = man.tensors.get(&format!("layers.{l}.ffn.experts.{e}.gate_up")).unwrap();
            let dn = man.tensors.get(&format!("layers.{l}.ffn.experts.{e}.down")).unwrap();
            let gu_d = gu.descriptor().unwrap();
            let dn_d = dn.descriptor().unwrap();
            let gu_st = align256((2 * cfg.inter / 16) * (cfg.dim / 16) * gu_d.w * 4);
            let gu_sr = align256(2 * cfg.inter * 4);
            let gu_os = if gu.rot_out.unwrap_or(1) > 1 { align256(2 * cfg.inter * 4) } else { 0 };
            let dn_st = align256((cfg.dim / 16) * (DOWN_PAD_K / 16) * dn_d.w * 4);
            let dn_sr = align256(cfg.dim * 4);
            let dn_is = align256(cfg.inter * 4);
            let dn_os = if dn.rot_out.unwrap_or(1) > 1 { align256(cfg.dim * 4) } else { 0 };
            gu_st + gu_sr + gu_os + dn_st + dn_sr + dn_is + dn_os
        };
        let heat_scores: Option<Vec<Vec<f64>>> = tier_file.and_then(|tf| {
            let raw = match std::fs::read(tf) {
                Ok(b) => b,
                Err(e) => { eprintln!("fitq2-cuda: WARNING failed to read tier file {}: {e}", tf.display()); return None; }
            };
            let j: Value = match serde_json::from_slice(&raw) {
                Ok(v) => v,
                Err(e) => { eprintln!("fitq2-cuda: WARNING failed to parse tier file {}: {e}", tf.display()); return None; }
            };
            let Some(arr) = j["usage"]["score"].as_array() else {
                eprintln!("fitq2-cuda: WARNING tier file {} missing usage.score array", tf.display());
                return None;
            };
            let mut out = vec![vec![0.0f64; cfg.n_experts]; cfg.n_layers];
            for (li, row) in arr.iter().enumerate().take(cfg.n_layers) {
                if let Some(ra) = row.as_array() {
                    for (ei, v) in ra.iter().enumerate().take(cfg.n_experts) {
                        out[li][ei] = v.as_f64().unwrap_or(0.0);
                    }
                }
            }
            eprintln!("fitq2-cuda: loaded hot-expert heat scores from {}", tf.display());
            Some(out)
        });
        let mut gpu0_experts = 0usize;
        let mut gpu1_experts = 0usize;
        let mut cpu_experts = 0usize;
        if let Some(scores) = &heat_scores {
            let mut g0_cands: Vec<(f64, usize, usize)> = Vec::new();
            let mut g1_cands: Vec<(f64, usize, usize)> = Vec::new();
            for l in 0..SPLIT_LAYER {
                for e in 0..cfg.n_experts { g0_cands.push((scores[l][e], l, e)); }
            }
            for l in SPLIT_LAYER..cfg.n_layers {
                for e in 0..cfg.n_experts { g1_cands.push((scores[l][e], l, e)); }
            }
            g0_cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            g1_cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            for (_, l, e) in g0_cands {
                let b = expert_gpu_bytes(l, e);
                if budget0 >= b { is_gpu[l][e] = true; budget0 -= b; gpu0_experts += 1; }
            }
            for (_, l, e) in g1_cands {
                let b = expert_gpu_bytes(l, e);
                if budget1 >= b { is_gpu[l][e] = true; budget1 -= b; gpu1_experts += 1; }
            }
        } else {
            for e in 0..cfg.n_experts {
                for l in 0..SPLIT_LAYER {
                    let b = expert_gpu_bytes(l, e);
                    if budget0 >= b { is_gpu[l][e] = true; budget0 -= b; gpu0_experts += 1; }
                }
                for l in SPLIT_LAYER..cfg.n_layers {
                    let b = expert_gpu_bytes(l, e);
                    if budget1 >= b { is_gpu[l][e] = true; budget1 -= b; gpu1_experts += 1; }
                }
            }
        }
        eprintln!(
            "fitq2-cuda: planned placement: GPU0={gpu0_experts} experts, GPU1={gpu1_experts} experts, CPU={} experts",
            cfg.n_layers * cfg.n_experts - gpu0_experts - gpu1_experts
        );

        // Compute max layer referencing each safetensors file so we only evict FINISHED shards (never active ones!)
        let mut shard_max_layer = vec![0usize; st.files.len()];
        for (name, t) in &st.tensors {
            if let Some(rest) = name.strip_prefix("layers.") {
                if let Some((ls, _)) = rest.split_once('.') {
                    if let Ok(li) = ls.parse::<usize>() {
                        if li > shard_max_layer[t.file] {
                            shard_max_layer[t.file] = li;
                        }
                    }
                }
            } else {
                shard_max_layer[t.file] = cfg.n_layers; // keep non-layer shards out of early drop
            }
        }
        // Pass 2: allocate ONE contiguous arena Buf per GPU (eliminates ~8 GiB cuMemAlloc slab waste!)
        let alloc_arena = |gpu: &Gpu, mut want: usize| -> Result<Buf> {
            while want > 64 * 1024 * 1024 {
                if let Ok(b) = gpu.alloc(want) {
                    return Ok(b);
                }
                want = want.saturating_sub(64 * 1024 * 1024);
            }
            gpu.alloc(want)
        };
        let mut need0 = 0usize;
        let mut need1 = 0usize;
        for l in 0..cfg.n_layers {
            for e in 0..cfg.n_experts {
                if is_gpu[l][e] {
                    let b = expert_gpu_bytes(l, e);
                    if l < SPLIT_LAYER { need0 += b; } else { need1 += b; }
                }
            }
        }
        let expert_arena0 = alloc_arena(&g0.gpu, need0.max(1024 * 1024))?;
        let expert_arena1 = alloc_arena(&g1.gpu, need1.max(1024 * 1024))?;
        let mut off0 = 0usize;
        let mut off1 = 0usize;
        eprintln!(
            "fitq2-cuda: allocated single expert arenas: GPU0={:.2} GiB, GPU1={:.2} GiB (2 cuMemAlloc calls total!)",
            expert_arena0.bytes as f64 / (1u64 << 30) as f64,
            expert_arena1.bytes as f64 / (1u64 << 30) as f64,
        );
        let mut actual_g0 = 0usize;
        let mut actual_g1 = 0usize;
        for l in 0..cfg.n_layers {
            let t_l = Instant::now();
            let (gpu, arena_ptr, arena_cap, arena_off) = if l < SPLIT_LAYER {
                (&g0.gpu, expert_arena0.ptr, expert_arena0.bytes, &mut off0)
            } else {
                (&g1.gpu, expert_arena1.ptr, expert_arena1.bytes, &mut off1)
            };
            let flags = &is_gpu[l];
            // Load raw CPU payloads in parallel
            enum RawSlot {
                ForGpu {
                    gu_desc: CodeDesc, gu_unit: f32, gu_words: Vec<u32>, gu_srow: Vec<f32>, gu_out_signs: Option<Vec<f32>>,
                    dn_desc: CodeDesc, dn_unit: f32, dn_words: Vec<u32>, dn_srow: Vec<f32>, dn_in_signs: Vec<f32>, dn_out_signs: Option<Vec<f32>>,
                },
                ForCpu(CpuExpert),
            }
            let mut slots = Vec::with_capacity(cfg.n_experts);
            // Process experts in sub-batches of 32 to avoid 10+ GiB temp heap spikes that trigger swap!
            for e_base in (0..cfg.n_experts).step_by(32) {
                let e_end = (e_base + 32).min(cfg.n_experts);
                let raws: Vec<Result<RawSlot>> = (e_base..e_end)
                    .into_par_iter()
                    .map(|e| {
                        let gu_n = format!("layers.{l}.ffn.experts.{e}.gate_up");
                        let dn_n = format!("layers.{l}.ffn.experts.{e}.down");
                        let dn_rec = man.tensors.get(&dn_n).with_context(|| format!("{dn_n} missing"))?;
                        let dn_sign_name = dn_rec.sign_in.as_ref().and_then(|s| s.as_deref()).with_context(|| format!("{dn_n}: sign_in missing"))?;
                        let dn_in_signs = load_signs(&st, &man, dn_sign_name)?;
                        if flags[e] {
                            let (gu_desc, gu_unit, gu_words, gu_srow, gu_out_signs, _, _) =
                                load_expert_raw_u32(&st, &man, &gu_n, cfg.dim)?;
                            let (dn_desc, dn_unit, dn_words, dn_srow, dn_out_signs, _, _) =
                                load_expert_raw_u32(&st, &man, &dn_n, DOWN_PAD_K)?;
                            Ok(RawSlot::ForGpu {
                                gu_desc, gu_unit, gu_words, gu_srow, gu_out_signs,
                                dn_desc, dn_unit, dn_words, dn_srow, dn_in_signs, dn_out_signs,
                            })
                        } else {
                            let (gu_desc, gu_unit, gu_tiles, gu_srow, gu_out_signs) =
                                load_expert_cpu_repacked(&st, &man, &gu_n)?;
                            let (dn_desc, dn_unit, dn_tiles, dn_srow, dn_out_signs) =
                                load_expert_cpu_repacked(&st, &man, &dn_n)?;
                            Ok(RawSlot::ForCpu(CpuExpert {
                                gu_desc, gu_tiles, gu_srow, gu_out_signs, gu_unit,
                                dn_desc, dn_tiles, dn_srow, dn_in_signs, dn_out_signs, dn_unit,
                                packed: None,
                            }))
                        }
                    })
                    .collect();

                for r in raws {
                    match r? {
                        RawSlot::ForGpu {
                            gu_desc, gu_unit, gu_words, gu_srow, gu_out_signs,
                            dn_desc, dn_unit, dn_words, dn_srow, dn_in_signs, dn_out_signs,
                        } => {
                            let est = align256(gu_words.len() * 4)
                                + align256(gu_srow.len() * 4)
                                + gu_out_signs.as_ref().map_or(0, |v| align256(v.len() * 4))
                                + align256(dn_words.len() * 4)
                                + align256(dn_srow.len() * 4)
                                + align256(dn_in_signs.len() * 4)
                                + dn_out_signs.as_ref().map_or(0, |v| align256(v.len() * 4));
                            if *arena_off + est > arena_cap {
                                // Demote cleanly to CPU AVX2 without OOM!
                                let gu_n = (2 * cfg.inter / 16) * (cfg.dim / 16);
                                let dn_n_orig = (cfg.dim / 16) * (cfg.inter / 16);
                                let gu_tiles = fitq2_k6::repack_tiles_k6(gu_desc, &gu_words, gu_n)?;
                                let dn_tiles = fitq2_k6::repack_tiles_k6(dn_desc, &dn_words[..dn_n_orig * dn_desc.w], dn_n_orig)?;
                                cpu_experts += 1;
                                slots.push(ExpertSlot::Cpu(CpuExpert {
                                    gu_desc, gu_tiles, gu_srow, gu_out_signs, gu_unit,
                                    dn_desc, dn_tiles, dn_srow, dn_in_signs, dn_out_signs, dn_unit,
                                    packed: None,
                                }));
                                continue;
                            }
                            let mut sub_upload = |bytes_len: usize, f: &dyn Fn(u64) -> Result<()>| -> Result<u64> {
                                let p = arena_ptr + *arena_off as u64;
                                f(p)?;
                                *arena_off += align256(bytes_len);
                                Ok(p)
                            };
                            let gu_streams = sub_upload(gu_words.len() * 4, &|p| gpu.htod_sync(p, &gu_words))?;
                            let gu_srow_p = sub_upload(gu_srow.len() * 4, &|p| gpu.htod_sync(p, &gu_srow))?;
                            let gu_out_p = match gu_out_signs {
                                Some(v) => Some(sub_upload(v.len() * 4, &|p| gpu.htod_sync(p, &v))?),
                                None => None,
                            };
                            let dn_streams = sub_upload(dn_words.len() * 4, &|p| gpu.htod_sync(p, &dn_words))?;
                            let dn_srow_p = sub_upload(dn_srow.len() * 4, &|p| gpu.htod_sync(p, &dn_srow))?;
                            let dn_in_p = sub_upload(dn_in_signs.len() * 4, &|p| gpu.htod_sync(p, &dn_in_signs))?;
                            let dn_out_p = match dn_out_signs {
                                Some(v) => Some(sub_upload(v.len() * 4, &|p| gpu.htod_sync(p, &v))?),
                                None => None,
                            };
                            let gu_code_idx = fitq2_gpu::code_index(gu_desc).context("unsupported gu code")? as usize;
                            let dn_code_idx = fitq2_gpu::code_index(dn_desc).context("unsupported dn code")? as usize;
                            let ge = GpuExpert {
                                gu_streams,
                                gu_srow: gu_srow_p,
                                gu_out_signs: gu_out_p,
                                gu_desc,
                                gu_code_idx,
                                gu_unit,
                                dn_streams,
                                dn_srow: dn_srow_p,
                                dn_in_signs: dn_in_p,
                                dn_out_signs: dn_out_p,
                                dn_desc,
                                dn_code_idx,
                                dn_unit,
                            };
                            if l < SPLIT_LAYER { actual_g0 += 1; } else { actual_g1 += 1; }
                            slots.push(ExpertSlot::Gpu(ge));
                        }
                        RawSlot::ForCpu(ce) => {
                            cpu_experts += 1;
                            slots.push(ExpertSlot::Cpu(ce));
                        }
                    }
                }
            }
            // Pre-pack all CPU experts for this layer into ONE 2 MiB-hugepage pinned HostBuf so
            // decode & prefill issue zero-copy cuMemcpyHtoDAsync directly (kills 0.55 ms/miss pack_cpu!).
            const PIN_SLOT_MAX: usize = 16 * 1024 * 1024;
            let pin_cpu = std::env::var("FITQ2_PIN_CPU").ok().as_deref() != Some("0");
            if pin_cpu {
                let f32b = |s: &[f32]| -> &[u8] {
                    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
                };
                let mut total_pin = 0usize;
                for sl in &slots {
                    if let ExpertSlot::Cpu(ce) = sl {
                        let sz = align256(ce.gu_tiles.len())
                            + align256(ce.dn_tiles.len())
                            + align256(ce.gu_srow.len() * 4)
                            + ce.gu_out_signs.as_ref().map_or(0, |s| align256(s.len() * 4))
                            + align256(ce.dn_srow.len() * 4)
                            + align256(ce.dn_in_signs.len() * 4)
                            + ce.dn_out_signs.as_ref().map_or(0, |s| align256(s.len() * 4));
                        if sz <= PIN_SLOT_MAX {
                            total_pin += align256(sz);
                        }
                    }
                }
                if total_pin > 0 {
                    if let Ok(mut hb) = HostBuf::new(total_pin) {
                        let dst = hb.as_mut_slice::<u8>();
                        let mut cur = 0usize;
                        for sl in &mut slots {
                            if let ExpertSlot::Cpu(ce) = sl {
                                let parts: [&[u8]; 7] = [
                                    &ce.gu_tiles,
                                    &ce.dn_tiles,
                                    f32b(&ce.gu_srow),
                                    ce.gu_out_signs.as_deref().map_or(&[], f32b),
                                    f32b(&ce.dn_srow),
                                    f32b(&ce.dn_in_signs),
                                    ce.dn_out_signs.as_deref().map_or(&[], f32b),
                                ];
                                let sz: usize = parts.iter().map(|p| align256(p.len())).sum();
                                if sz > PIN_SLOT_MAX || cur + sz > dst.len() {
                                    continue;
                                }
                                let base = cur;
                                let mut rel = 0usize;
                                let mut offs = [0usize; 7];
                                let mut lens = [0usize; 7];
                                for (i, p) in parts.iter().enumerate() {
                                    lens[i] = p.len();
                                    if !p.is_empty() {
                                        offs[i] = rel;
                                        dst[base + rel..base + rel + p.len()].copy_from_slice(p);
                                        rel += align256(p.len());
                                    }
                                }
                                ce.packed = Some(PackedCpu { off: base, len: rel, offs, lens });
                                ce.gu_tiles = Vec::new();
                                ce.dn_tiles = Vec::new();
                                cur += rel;
                            }
                        }
                        layers[l].pinned_cpu_buf = Some(hb);
                    }
                }
            }
            if l == 0 || l == 20 || l == cfg.n_layers - 1 {
                let pb = layers[l].pinned_cpu_buf.as_ref().map_or(0, |h| h.bytes);
                eprintln!("fitq2-cuda: layer {l} pinned_cpu_buf = {:.2} MiB", pb as f64 / (1024.0 * 1024.0));
            }
            layers[l].experts = slots;
            if l % 5 == 0 || l == cfg.n_layers - 1 {
                eprintln!("fitq2-cuda: experts layer {l}/{} loaded in {:.2} s", cfg.n_layers, t_l.elapsed().as_secs_f32());
            }
            // Drop page cache ONLY for shards whose highest layer just finished loading
            for (fi, &ml) in shard_max_layer.iter().enumerate() {
                if ml == l {
                    if let Ok(f) = std::fs::File::open(&st.files[fi]) {
                        use std::os::unix::io::AsRawFd;
                        unsafe {
                            libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
                        }
                    }
                }
            }
        }
        gpu0_experts = actual_g0;
        gpu1_experts = actual_g1;
        drop(st);

        let (af0, at0) = g0.gpu.mem_info()?;
        let (af1, at1) = g1.gpu.mem_info()?;
        eprintln!(
            "fitq2-cuda: LOAD COMPLETE in {:.1} s | GPU0 used {:.2}/{:.2} GiB ({gpu0_experts} exp) | GPU1 used {:.2}/{:.2} GiB ({gpu1_experts} exp) | CPU={cpu_experts} exp | Engram=SSD pread",
            t_all.elapsed().as_secs_f32(),
            (at0 - af0) as f64 / (1u64 << 30) as f64, at0 as f64 / (1u64 << 30) as f64,
            (at1 - af1) as f64 / (1u64 << 30) as f64, at1 as f64 / (1u64 << 30) as f64,
        );

        let ec_init = vec![vec![0u64; cfg.n_experts]; cfg.n_layers];
        Ok(Fitq2CudaModel {
            cfg,
            embed,
            out_norm,
            g0,
            g1,
            layers,
            engram_tables,
            token_map,
            engram_primes: primes,
            engram_multipliers: multipliers,
            engram_pad: pad_id,
            stats: Arc::new(Mutex::new(Fitq2CudaStats::default())),
            expert_counts: Arc::new(Mutex::new(ec_init)),
            gpu0_experts,
            gpu1_experts,
            cpu_experts,
            _expert_arena0: expert_arena0,
            _expert_arena1: expert_arena1,
            span_b_graphs: Mutex::new(HashMap::new()),
            span_c_graphs: Mutex::new(HashMap::new()),
            pinned_stage0: Mutex::new(None),
            pinned_stage1: Mutex::new(None),
        })
    }

    pub fn save_tier_json(&self, path: &Path) -> Result<()> {
        let counts = self.expert_counts.lock().unwrap();
        let score: Vec<Vec<f64>> = counts
            .iter()
            .map(|row| row.iter().map(|&c| c as f64).collect())
            .collect();
        let doc = serde_json::json!({
            "usage": { "score": score }
        });
        std::fs::write(path, serde_json::to_vec(&doc)?)?;
        Ok(())
    }

    /// Initialize online GPU<->CPU expert swap heat scores from current placement + current count snapshot.
    pub fn init_swap_state(&self) -> (Vec<Vec<f64>>, Vec<Vec<u64>>) {
        let prev = self.expert_counts.lock().unwrap().clone();
        let heat = self
            .layers
            .iter()
            .map(|lw| {
                lw.experts
                    .iter()
                    .map(|sl| if matches!(sl, ExpertSlot::Gpu(_)) { 0.5 } else { 0.0 })
                    .collect()
            })
            .collect();
        (heat, prev)
    }

    /// In-place symmetric swap between a packed hugepage-pinned CPU expert (`e_in`) and a GPU arena expert (`e_out`)
    /// of identical descriptor/sign layout. Zero cuMemAlloc, zero VRAM/RAM growth; `dn` trailing pad stays zero.
    pub fn swap_cpu_to_gpu(&mut self, l: usize, e_in: usize, e_out: usize) -> Result<bool> {
        let lw = &mut self.layers[l];
        let Some(pbuf) = lw.pinned_cpu_buf.as_mut() else { return Ok(false); };
        let (pk, ce_gu_desc, ce_gu_unit, ce_dn_desc, ce_dn_unit, ce_gu_os, ce_dn_os) = match &lw.experts[e_in] {
            ExpertSlot::Cpu(ce) => match ce.packed {
                Some(pk) => (pk, ce.gu_desc, ce.gu_unit, ce.dn_desc, ce.dn_unit, ce.gu_out_signs.is_some(), ce.dn_out_signs.is_some()),
                None => return Ok(false),
            },
            _ => return Ok(false),
        };
        let (ge_gu_ptr, ge_gu_sr, ge_gu_os_p, ge_dn_ptr, ge_dn_sr, ge_dn_in_p, ge_dn_os_p,
             ge_gu_desc, ge_gu_unit, ge_dn_desc, ge_dn_unit, ge_gu_os, ge_dn_os) = match &lw.experts[e_out] {
            ExpertSlot::Gpu(ge) => (
                ge.gu_streams, ge.gu_srow, ge.gu_out_signs,
                ge.dn_streams, ge.dn_srow, ge.dn_in_signs, ge.dn_out_signs,
                ge.gu_desc, ge.gu_unit, ge.dn_desc, ge.dn_unit,
                ge.gu_out_signs.is_some(), ge.dn_out_signs.is_some(),
            ),
            _ => return Ok(false),
        };
        // Exact layout match guarantees both slots hold byte-for-byte identical sub-buffer sizes.
        if ce_gu_desc.w != ge_gu_desc.w
            || ce_dn_desc.w != ge_dn_desc.w
            || ce_gu_os != ge_gu_os
            || ce_dn_os != ge_dn_os
        {
            return Ok(false);
        }
        let Some(ce_gu_cidx) = fitq2_gpu::code_index(ce_gu_desc).map(|x| x as usize) else { return Ok(false); };
        let Some(ce_dn_cidx) = fitq2_gpu::code_index(ce_dn_desc).map(|x| x as usize) else { return Ok(false); };
        let (gpu, fm, sc, pstage_mu) = if l < SPLIT_LAYER {
            (&self.g0.gpu, &self.g0.fm, &self.g0.sc, &self.pinned_stage0)
        } else {
            (&self.g1.gpu, &self.g1.fm, &self.g1.sc, &self.pinned_stage1)
        };
        if pk.len > sc.exp_stream_raw.bytes { return Ok(false); }
        gpu.bind();
        gpu.sync()?;
        let mut pguard = pstage_mu.lock().unwrap();
        if pguard.is_none() {
            *pguard = HostBuf::new(32 * 1024 * 1024).ok();
        }
        let Some(pstage) = pguard.as_mut() else { return Ok(false); };
        if pk.len > pstage.bytes { return Ok(false); }
        let ev_all = pstage.as_mut_slice::<u8>();
        let ev_buf = &mut ev_all[..pk.len];
        let pslice = pbuf.as_mut_slice::<u8>();

        // 1. Kick off async pinned H2D of `e_in` (BE bytes) on side DMA stream -> `sc.exp_stream_raw`!
        //    Overlaps full-duplex with GPU bswap + pinned D2H of victim `e_out` into `ev_buf`.
        gpu.htod_side(sc.exp_stream_raw.ptr, &pslice[pk.off..pk.off + pk.len])?;

        // 2. Byte-swap victim `e_out` LE -> BE ON GPU (`0.01 ms`), then pinned D2H straight into `ev_buf`.
        let gu_words_n = pk.lens[0] / 4;
        let dn_words_n = pk.lens[1] / 4;
        gpu.launch(fm.bswap32_inplace, ((gu_words_n as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(ge_gu_ptr), Arg::I(gu_words_n as i32),
        ])?;
        gpu.launch(fm.bswap32_inplace, ((dn_words_n as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(ge_dn_ptr), Arg::I(dn_words_n as i32),
        ])?;
        gpu.dtoh(&mut ev_buf[pk.offs[0]..pk.offs[0] + pk.lens[0]], ge_gu_ptr)?;
        gpu.dtoh(&mut ev_buf[pk.offs[1]..pk.offs[1] + pk.lens[1]], ge_dn_ptr)?;
        gpu.dtoh(&mut ev_buf[pk.offs[2]..pk.offs[2] + pk.lens[2]], ge_gu_sr)?;
        if let Some(p) = ge_gu_os_p {
            gpu.dtoh(&mut ev_buf[pk.offs[3]..pk.offs[3] + pk.lens[3]], p)?;
        }
        gpu.dtoh(&mut ev_buf[pk.offs[4]..pk.offs[4] + pk.lens[4]], ge_dn_sr)?;
        gpu.dtoh(&mut ev_buf[pk.offs[5]..pk.offs[5] + pk.lens[5]], ge_dn_in_p)?;
        if let Some(p) = ge_dn_os_p {
            gpu.dtoh(&mut ev_buf[pk.offs[6]..pk.offs[6] + pk.lens[6]], p)?;
        }
        gpu.sync()?;
        gpu.side_sync()?;
        gpu.sync()?;

        // 3. Move `e_in` from `sc.exp_stream_raw` -> victim's exact GPU arena slot via dtod + on-GPU bswap32!
        //    (Trailing `DOWN_PAD_K` zeros of `ge_dn_ptr` stay untouched.)
        let sr = sc.exp_stream_raw.ptr;
        gpu.dtod(ge_gu_ptr, sr + pk.offs[0] as u64, pk.lens[0])?;
        gpu.dtod(ge_dn_ptr, sr + pk.offs[1] as u64, pk.lens[1])?;
        gpu.dtod(ge_gu_sr, sr + pk.offs[2] as u64, pk.lens[2])?;
        if let Some(p) = ge_gu_os_p {
            gpu.dtod(p, sr + pk.offs[3] as u64, pk.lens[3])?;
        }
        gpu.dtod(ge_dn_sr, sr + pk.offs[4] as u64, pk.lens[4])?;
        gpu.dtod(ge_dn_in_p, sr + pk.offs[5] as u64, pk.lens[5])?;
        if let Some(p) = ge_dn_os_p {
            gpu.dtod(p, sr + pk.offs[6] as u64, pk.lens[6])?;
        }
        gpu.launch(fm.bswap32_inplace, ((gu_words_n as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(ge_gu_ptr), Arg::I(gu_words_n as i32),
        ])?;
        gpu.launch(fm.bswap32_inplace, ((dn_words_n as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(ge_dn_ptr), Arg::I(dn_words_n as i32),
        ])?;

        // 4. In parallel with GPU dtod+bswap32, write evicted `e_out` (already BE!) into `e_in`'s pinned slot.
        pslice[pk.off..pk.off + pk.len].copy_from_slice(ev_buf);
        let bytes_to_f32 = |b: &[u8]| -> Vec<f32> {
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        let ev_gu_sr_v = bytes_to_f32(&ev_buf[pk.offs[2]..pk.offs[2] + pk.lens[2]]);
        let ev_gu_os_v = if ge_gu_os { Some(bytes_to_f32(&ev_buf[pk.offs[3]..pk.offs[3] + pk.lens[3]])) } else { None };
        let ev_dn_sr_v = bytes_to_f32(&ev_buf[pk.offs[4]..pk.offs[4] + pk.lens[4]]);
        let ev_dn_in_v = bytes_to_f32(&ev_buf[pk.offs[5]..pk.offs[5] + pk.lens[5]]);
        let ev_dn_os_v = if ge_dn_os { Some(bytes_to_f32(&ev_buf[pk.offs[6]..pk.offs[6] + pk.lens[6]])) } else { None };
        drop(pguard);
        gpu.sync()?;

        // 5. Swap metadata slots cleanly.
        lw.experts[e_in] = ExpertSlot::Gpu(GpuExpert {
            gu_streams: ge_gu_ptr,
            gu_srow: ge_gu_sr,
            gu_out_signs: ge_gu_os_p,
            gu_desc: ce_gu_desc,
            gu_code_idx: ce_gu_cidx,
            gu_unit: ce_gu_unit,
            dn_streams: ge_dn_ptr,
            dn_srow: ge_dn_sr,
            dn_in_signs: ge_dn_in_p,
            dn_out_signs: ge_dn_os_p,
            dn_desc: ce_dn_desc,
            dn_code_idx: ce_dn_cidx,
            dn_unit: ce_dn_unit,
        });
        lw.experts[e_out] = ExpertSlot::Cpu(CpuExpert {
            gu_desc: ge_gu_desc,
            gu_tiles: Vec::new(),
            gu_srow: ev_gu_sr_v,
            gu_out_signs: ev_gu_os_v,
            gu_unit: ge_gu_unit,
            dn_desc: ge_dn_desc,
            dn_tiles: Vec::new(),
            dn_srow: ev_dn_sr_v,
            dn_in_signs: ev_dn_in_v,
            dn_out_signs: ev_dn_os_v,
            dn_unit: ge_dn_unit,
            packed: Some(pk),
        });
        Ok(true)
    }

    /// Update decaying heat from `expert_counts` deltas and promote up to `max_per_layer` hot CPU misses per layer.
    pub fn maintain_swaps(
        &mut self,
        heat: &mut [Vec<f64>],
        prev_counts: &mut [Vec<u64>],
        max_per_layer: usize,
        min_miss_heat: f64,
        decay: f64,
    ) -> Result<usize> {
        let cur = self.expert_counts.lock().unwrap().clone();
        let mut total = 0usize;
        for l in 0..self.cfg.n_layers {
            let ne = self.cfg.n_experts;
            for e in 0..ne {
                let delta = cur[l][e].saturating_sub(prev_counts[l][e]) as f64;
                prev_counts[l][e] = cur[l][e];
                heat[l][e] = decay * heat[l][e] + delta;
            }
            if max_per_layer == 0 { continue; }
            type LayoutKey = (usize, usize, bool, bool);
            let mut want: Vec<(usize, LayoutKey)> = (0..ne)
                .filter_map(|e| match &self.layers[l].experts[e] {
                    ExpertSlot::Cpu(ce) if ce.packed.is_some() && heat[l][e] >= min_miss_heat => {
                        Some((e, (ce.gu_desc.w, ce.dn_desc.w, ce.gu_out_signs.is_some(), ce.dn_out_signs.is_some())))
                    }
                    _ => None,
                })
                .collect();
            if want.is_empty() { continue; }
            let mut victims_by_key: std::collections::HashMap<LayoutKey, std::collections::VecDeque<usize>> =
                std::collections::HashMap::new();
            for e in 0..ne {
                if let ExpertSlot::Gpu(ref ge) = self.layers[l].experts[e] {
                    let key = (ge.gu_desc.w, ge.dn_desc.w, ge.gu_out_signs.is_some(), ge.dn_out_signs.is_some());
                    victims_by_key.entry(key).or_default().push_back(e);
                }
            }
            for q in victims_by_key.values_mut() {
                q.make_contiguous().sort_by(|&a, &b| heat[l][a].total_cmp(&heat[l][b]));
            }
            want.sort_by(|&(a, _), &(b, _)| heat[l][b].total_cmp(&heat[l][a]));
            let mut done = 0usize;
            for (e_in, key) in want {
                if done >= max_per_layer { break; }
                let Some(vq) = victims_by_key.get_mut(&key) else { continue; };
                let Some(&e_out) = vq.front() else { continue; };
                if heat[l][e_in] <= heat[l][e_out] + 0.5 { continue; }
                if self.swap_cpu_to_gpu(l, e_in, e_out)? {
                    vq.pop_front();
                    done += 1;
                    total += 1;
                }
            }
        }
        Ok(total)
    }

    pub fn vram_summary(&self) -> Result<String> {
        let (f0, t0) = self.g0.gpu.mem_info()?;
        let (f1, t1) = self.g1.gpu.mem_info()?;
        Ok(format!(
            "GPU0 {:.0}/{:.0} MiB used | GPU1 {:.0}/{:.0} MiB used | exp G0={} G1={} CPU={}",
            (t0 - f0) as f64 / (1024.0 * 1024.0), t0 as f64 / (1024.0 * 1024.0),
            (t1 - f1) as f64 / (1024.0 * 1024.0), t1 as f64 / (1024.0 * 1024.0),
            self.gpu0_experts, self.gpu1_experts, self.cpu_experts
        ))
    }

    // -----------------------------------------------------------------------
    // GPU-resident routed expert forward (bucket of 1..=8 tokens)
    // -----------------------------------------------------------------------

    // opt29: Prefill fast path for small GPU-resident expert buckets (nt <= 8, f32 or bf16 x_src)
    // using pre-uploaded GPU idx/wts pointers -> routes straight to m1_x2 / m8_xnv (2.4-3.1x faster than hmma75!).
    #[allow(clippy::too_many_arguments)]
    fn run_gpu_expert_chunk_xy(
        &self,
        gc: &GpuContext,
        lw: &GpuLayerW,
        exp: &GpuExpert,
        x_src_ptr: u64,
        x_is_bf16: bool,
        idx_ptr: u64,
        wts_ptr: u64,
        nv: usize,
        moe_y_ptr: u64,
    ) -> Result<()> {
        let (gpu, fm, sc) = (&gc.gpu, &gc.fm, &gc.sc);
        debug_assert!(nv >= 1 && nv <= 8);
        let use_m1 = nv == 1;
        let m_pad = if use_m1 { 1usize } else { 8usize };
        let dim = self.cfg.dim;
        let inter = self.cfg.inter;
        let gu_n = 2 * inter;
        gpu.launch(
            if x_is_bf16 { fm.gather_rows_bf16 } else { fm.gather_rows },
            ((dim as u32).div_ceil(256), m_pad as u32, 1),
            256,
            0,
            &[
                Arg::P(x_src_ptr), Arg::P(idx_ptr), Arg::P(sc.exp_in.ptr),
                Arg::I(nv as i32), Arg::I(m_pad as i32), Arg::I(dim as i32),
            ],
        )?;
        gpu.launch(
            fm.had128_sign_pad,
            ((m_pad * (dim / 128)) as u32, 1, 1),
            32,
            0,
            &[
                Arg::P(sc.exp_in.ptr), Arg::P(lw.gu_sign_in_gpu.ptr), Arg::P(sc.exp_rot.ptr),
                Arg::I(m_pad as i32), Arg::I(dim as i32), Arg::I(dim as i32), Arg::I(1),
            ],
        )?;
        gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(m_pad as i32)])?;
        let bp_ptr = if use_m1 { 0u64 } else { sc.exp_bp.ptr };
        gpu.launch(
            fm.quantize,
            ((m_pad * (dim / 128)) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(sc.exp_rot.ptr), Arg::P(sc.exp_a32.ptr), Arg::P(bp_ptr),
                Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_ct.ptr),
                Arg::I(dim as i32), Arg::I(m_pad as i32),
            ],
        )?;
        let (gu_s_stride, gu_sr_stride, gu_o_stride) = fitq2_gpu::expert_strides(exp.gu_desc, gu_n, dim);
        if use_m1 {
            let (grid, block) = fitq2_gpu::m1_x2_grid_block(gu_n, 1, 4);
            gpu.launch(fm.m1[exp.gu_code_idx], grid, block, 0, &[
                Arg::P(exp.gu_streams), Arg::P(exp.gu_srow),
                Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                Arg::F(exp.gu_unit), Arg::F(exp.gu_desc.centre),
                Arg::I(gu_n as i32), Arg::I(dim as i32),
                Arg::Raw(&gu_s_stride as *const usize as usize), Arg::Raw(&gu_sr_stride as *const usize as usize), Arg::Raw(&gu_o_stride as *const usize as usize),
                Arg::P(sc.exp_gu_out.ptr),
            ])?;
        } else {
            let (grid, block) = fitq2_gpu::m8_xnv_grid_block(gu_n, 1, 4);
            gpu.launch(fm.m8[exp.gu_code_idx], grid, block, 0, &[
                Arg::P(exp.gu_streams), Arg::P(exp.gu_srow),
                Arg::P(sc.exp_bp.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                Arg::F(exp.gu_unit), Arg::F(exp.gu_desc.centre),
                Arg::I(gu_n as i32), Arg::I(dim as i32),
                Arg::Raw(&gu_s_stride as *const usize as usize), Arg::Raw(&gu_sr_stride as *const usize as usize), Arg::Raw(&gu_o_stride as *const usize as usize),
                Arg::P(sc.exp_gu_out.ptr),
            ])?;
        }
        if let Some(out_s) = exp.gu_out_signs {
            gpu.launch(fm.had128_sign_pad, ((m_pad * (gu_n / 128)) as u32, 1, 1), 32, 0, &[
                Arg::P(sc.exp_gu_out.ptr), Arg::P(out_s), Arg::P(sc.exp_gu_out.ptr),
                Arg::I(m_pad as i32), Arg::I(gu_n as i32), Arg::I(gu_n as i32), Arg::I(0),
            ])?;
        }
        gpu.launch(fm.swiglu_gate_up, (((m_pad * inter) as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(sc.exp_gu_out.ptr), Arg::P(wts_ptr), Arg::P(sc.exp_mid.ptr),
            Arg::I(m_pad as i32), Arg::I(inter as i32), Arg::F(self.cfg.swiglu_limit),
        ])?;
        gpu.launch(fm.had128_sign_pad, ((m_pad * (DOWN_PAD_K / 128)) as u32, 1, 1), 32, 0, &[
            Arg::P(sc.exp_mid.ptr), Arg::P(exp.dn_in_signs), Arg::P(sc.exp_rot.ptr),
            Arg::I(m_pad as i32), Arg::I(inter as i32), Arg::I(DOWN_PAD_K as i32), Arg::I(1),
        ])?;
        gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(m_pad as i32)])?;
        gpu.launch(fm.quantize, ((m_pad * (DOWN_PAD_K / 128)) as u32, 1, 1), 128, 0, &[
            Arg::P(sc.exp_rot.ptr), Arg::P(sc.exp_a32.ptr), Arg::P(bp_ptr),
            Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_ct.ptr),
            Arg::I(DOWN_PAD_K as i32), Arg::I(m_pad as i32),
        ])?;
        let (dn_s_stride, dn_sr_stride, dn_o_stride) = fitq2_gpu::expert_strides(exp.dn_desc, dim, DOWN_PAD_K);
        if use_m1 {
            let (grid, block) = fitq2_gpu::m1_x2_grid_block(dim, 1, 4);
            gpu.launch(fm.m1[exp.dn_code_idx], grid, block, 0, &[
                Arg::P(exp.dn_streams), Arg::P(exp.dn_srow),
                Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                Arg::F(exp.dn_unit), Arg::F(exp.dn_desc.centre),
                Arg::I(dim as i32), Arg::I(DOWN_PAD_K as i32),
                Arg::Raw(&dn_s_stride as *const usize as usize), Arg::Raw(&dn_sr_stride as *const usize as usize), Arg::Raw(&dn_o_stride as *const usize as usize),
                Arg::P(sc.exp_dn_out.ptr),
            ])?;
        } else {
            let (grid, block) = fitq2_gpu::m8_xnv_grid_block(dim, 1, 4);
            gpu.launch(fm.m8[exp.dn_code_idx], grid, block, 0, &[
                Arg::P(exp.dn_streams), Arg::P(exp.dn_srow),
                Arg::P(sc.exp_bp.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                Arg::F(exp.dn_unit), Arg::F(exp.dn_desc.centre),
                Arg::I(dim as i32), Arg::I(DOWN_PAD_K as i32),
                Arg::Raw(&dn_s_stride as *const usize as usize), Arg::Raw(&dn_sr_stride as *const usize as usize), Arg::Raw(&dn_o_stride as *const usize as usize),
                Arg::P(sc.exp_dn_out.ptr),
            ])?;
        }
        if let Some(out_s) = exp.dn_out_signs {
            gpu.launch(fm.had128_sign_pad, ((m_pad * (dim / 128)) as u32, 1, 1), 32, 0, &[
                Arg::P(sc.exp_dn_out.ptr), Arg::P(out_s), Arg::P(sc.exp_dn_out.ptr),
                Arg::I(m_pad as i32), Arg::I(dim as i32), Arg::I(dim as i32), Arg::I(0),
            ])?;
        }
        gpu.launch(fm.scatter_add_rows, ((dim as u32).div_ceil(256), nv as u32, 1), 256, 0, &[
            Arg::P(sc.exp_dn_out.ptr), Arg::P(idx_ptr), Arg::P(moe_y_ptr),
            Arg::I(nv as i32), Arg::I(dim as i32),
        ])?;
        Ok(())
    }

    fn run_gpu_expert_chunk(
        &self,
        gc: &GpuContext,
        lw: &GpuLayerW,
        exp: &GpuExpert,
        x_src_ptr: u64,
        tok_idxs: &[i32],
        tok_wts: &[f32],
        moe_y_ptr: u64,
        prepped_m1: Option<(u64, u64)>,
        pre_idx_wts: Option<(u64, u64)>,
    ) -> Result<()> {
        let (gpu, fm, sc) = (&gc.gpu, &gc.fm, &gc.sc);
        let nv = tok_idxs.len();
        debug_assert!(nv >= 1 && nv <= 8);
        let use_m1 = nv == 1;
        let m_pad = if use_m1 { 1usize } else { 8usize };
        let dim = self.cfg.dim;
        let inter = self.cfg.inter;

        let (idx_ptr, wts_ptr, gu_a32_ptr, gu_scales_ptr, gu_ct_ptr) = if let Some((ip, wp)) = prepped_m1 {
            debug_assert!(use_m1);
            // B=1 fast path: reuse layer-wide had128+quantize + pre-uploaded idx/wt (kills 4 launches + 2 htod_syncs/expert!)
            (ip, wp, sc.exp_gu_a32.ptr, sc.exp_gu_scales.ptr, sc.exp_gu_ct.ptr)
        } else {
            let (ip, wp) = if let Some(pair) = pre_idx_wts {
                pair
            } else {
                let mut idx_pad = [0i32; 8];
                let mut wts_pad = [0.0f32; 8];
                for i in 0..nv {
                    idx_pad[i] = tok_idxs[i];
                    wts_pad[i] = tok_wts[i];
                }
                gpu.htod_sync(sc.exp_idx.ptr, &idx_pad[..m_pad])?;
                gpu.htod_sync(sc.exp_wts.ptr, &wts_pad[..m_pad])?;
                (sc.exp_idx.ptr, sc.exp_wts.ptr)
            };

            // 1. Gather x[tok_idx, :] -> exp_in[m_pad, dim]
            gpu.launch(
                fm.gather_rows,
                ((dim as u32).div_ceil(256), m_pad as u32, 1),
                256,
                0,
                &[
                    Arg::P(x_src_ptr),
                    Arg::P(ip),
                    Arg::P(sc.exp_in.ptr),
                    Arg::I(nv as i32),
                    Arg::I(m_pad as i32),
                    Arg::I(dim as i32),
                ],
            )?;

            // 2. Input rotation: H_128(s_in * x)
            gpu.launch(
                fm.had128_sign_pad,
                ((m_pad * (dim / 128)) as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(sc.exp_in.ptr),
                    Arg::P(lw.gu_sign_in_gpu.ptr),
                    Arg::P(sc.exp_rot.ptr),
                    Arg::I(m_pad as i32),
                    Arg::I(dim as i32),
                    Arg::I(dim as i32),
                    Arg::I(1), // sign_first = 1 -> H(s_in * x)
                ],
            )?;

            // 3. Quantize block-128 A8 (+ bp if m8)
            gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(m_pad as i32)])?;
            let bp_ptr = if use_m1 { 0u64 } else { sc.exp_bp.ptr };
            gpu.launch(
                fm.quantize,
                ((m_pad * (dim / 128)) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(sc.exp_rot.ptr),
                    Arg::P(sc.exp_a32.ptr),
                    Arg::P(bp_ptr),
                    Arg::P(sc.exp_scales.ptr),
                    Arg::P(sc.exp_suma.ptr),
                    Arg::P(sc.exp_ct.ptr),
                    Arg::I(dim as i32),
                    Arg::I(m_pad as i32),
                ],
            )?;
            (ip, wp, sc.exp_a32.ptr, sc.exp_scales.ptr, sc.exp_ct.ptr)
        };

        // 4. gate_up [2*inter, dim]
        let gu_n = 2 * inter;
        let (gu_s_stride, gu_sr_stride, gu_o_stride) = fitq2_gpu::expert_strides(exp.gu_desc, gu_n, dim);
        if use_m1 {
            let (grid, block) = fitq2_gpu::m1_x2_grid_block(gu_n, 1, 4);
            gpu.launch(
                fm.m1[exp.gu_code_idx],
                grid,
                block,
                0,
                &[
                    Arg::P(exp.gu_streams),
                    Arg::P(exp.gu_srow),
                    Arg::P(gu_a32_ptr),
                    Arg::P(gu_scales_ptr),
                    Arg::P(gu_ct_ptr),
                    Arg::F(exp.gu_unit),
                    Arg::F(exp.gu_desc.centre),
                    Arg::I(gu_n as i32),
                    Arg::I(dim as i32),
                    Arg::Raw(&(gu_s_stride) as *const usize as usize),
                    Arg::Raw(&(gu_sr_stride) as *const usize as usize),
                    Arg::Raw(&(gu_o_stride) as *const usize as usize),
                    Arg::P(sc.exp_gu_out.ptr),
                ],
            )?;
        } else {
            let (grid, block) = fitq2_gpu::m8_xnv_grid_block(gu_n, 1, 4);
            gpu.launch(
                fm.m8[exp.gu_code_idx],
                grid,
                block,
                0,
                &[
                    Arg::P(exp.gu_streams),
                    Arg::P(exp.gu_srow),
                    Arg::P(sc.exp_bp.ptr),
                    Arg::P(sc.exp_scales.ptr),
                    Arg::P(sc.exp_ct.ptr),
                    Arg::F(exp.gu_unit),
                    Arg::F(exp.gu_desc.centre),
                    Arg::I(gu_n as i32),
                    Arg::I(dim as i32),
                    Arg::Raw(&(gu_s_stride) as *const usize as usize),
                    Arg::Raw(&(gu_sr_stride) as *const usize as usize),
                    Arg::Raw(&(gu_o_stride) as *const usize as usize),
                    Arg::P(sc.exp_gu_out.ptr),
                ],
            )?;
        }

        // 5. Optional output unrotation for gate_up: y = s_out * H_128(y_tilde)
        let gu_ready_ptr = if let Some(out_s) = exp.gu_out_signs {
            gpu.launch(
                fm.had128_sign_pad,
                ((m_pad * (gu_n / 128)) as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(sc.exp_gu_out.ptr),
                    Arg::P(out_s),
                    Arg::P(sc.exp_gu_out.ptr), // safe in-place: each 128-block uses shared mem!
                    Arg::I(m_pad as i32),
                    Arg::I(gu_n as i32),
                    Arg::I(gu_n as i32),
                    Arg::I(0), // sign_first = 0 -> s_out * H(y)
                ],
            )?;
            sc.exp_gu_out.ptr
        } else {
            sc.exp_gu_out.ptr
        };

        // 6-8. Fused M=1 SwiGLU + had128 + A8 quant + ct (1 launch instead of 4, 0 global round-trips!)
        let bp_ptr = if use_m1 { 0u64 } else { sc.exp_bp.ptr };
        if use_m1 {
            gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(1)])?;
            gpu.launch(
                fm.swiglu_had128_quant_m1,
                ((DOWN_PAD_K / 128) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(gu_ready_ptr),
                    Arg::P(wts_ptr),
                    Arg::P(exp.dn_in_signs),
                    Arg::P(sc.exp_a32.ptr),
                    Arg::P(sc.exp_scales.ptr),
                    Arg::P(sc.exp_suma.ptr),
                    Arg::P(sc.exp_ct.ptr),
                    Arg::I(inter as i32),
                    Arg::I(DOWN_PAD_K as i32),
                    Arg::F(self.cfg.swiglu_limit),
                ],
            )?;
        } else {
            let tot_mid = m_pad * inter;
            gpu.launch(
                fm.swiglu_gate_up,
                ((tot_mid as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(gu_ready_ptr),
                    Arg::P(wts_ptr),
                    Arg::P(sc.exp_mid.ptr),
                    Arg::I(m_pad as i32),
                    Arg::I(inter as i32),
                    Arg::F(self.cfg.swiglu_limit),
                ],
            )?;
            gpu.launch(
                fm.had128_sign_pad,
                ((m_pad * (DOWN_PAD_K / 128)) as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(sc.exp_mid.ptr),
                    Arg::P(exp.dn_in_signs),
                    Arg::P(sc.exp_rot.ptr),
                    Arg::I(m_pad as i32),
                    Arg::I(inter as i32),
                    Arg::I(DOWN_PAD_K as i32),
                    Arg::I(1), // sign_first = 1 -> H(s_in * x)
                ],
            )?;
            gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(m_pad as i32)])?;
            gpu.launch(
                fm.quantize,
                ((m_pad * (DOWN_PAD_K / 128)) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(sc.exp_rot.ptr),
                    Arg::P(sc.exp_a32.ptr),
                    Arg::P(bp_ptr),
                    Arg::P(sc.exp_scales.ptr),
                    Arg::P(sc.exp_suma.ptr),
                    Arg::P(sc.exp_ct.ptr),
                    Arg::I(DOWN_PAD_K as i32),
                    Arg::I(m_pad as i32),
                ],
            )?;
        }

        // 9. down [dim, DOWN_PAD_K]
        let (dn_s_stride, dn_sr_stride, dn_o_stride) = fitq2_gpu::expert_strides(exp.dn_desc, dim, DOWN_PAD_K);
        if use_m1 {
            let (grid, block) = fitq2_gpu::m1_x2_grid_block(dim, 1, 4);
            gpu.launch(
                fm.m1[exp.dn_code_idx],
                grid,
                block,
                0,
                &[
                    Arg::P(exp.dn_streams),
                    Arg::P(exp.dn_srow),
                    Arg::P(sc.exp_a32.ptr),
                    Arg::P(sc.exp_scales.ptr),
                    Arg::P(sc.exp_ct.ptr),
                    Arg::F(exp.dn_unit),
                    Arg::F(exp.dn_desc.centre),
                    Arg::I(dim as i32),
                    Arg::I(DOWN_PAD_K as i32),
                    Arg::Raw(&(dn_s_stride) as *const usize as usize),
                    Arg::Raw(&(dn_sr_stride) as *const usize as usize),
                    Arg::Raw(&(dn_o_stride) as *const usize as usize),
                    Arg::P(sc.exp_dn_out.ptr),
                ],
            )?;
        } else {
            let (grid, block) = fitq2_gpu::m8_xnv_grid_block(dim, 1, 4);
            gpu.launch(
                fm.m8[exp.dn_code_idx],
                grid,
                block,
                0,
                &[
                    Arg::P(exp.dn_streams),
                    Arg::P(exp.dn_srow),
                    Arg::P(sc.exp_bp.ptr),
                    Arg::P(sc.exp_scales.ptr),
                    Arg::P(sc.exp_ct.ptr),
                    Arg::F(exp.dn_unit),
                    Arg::F(exp.dn_desc.centre),
                    Arg::I(dim as i32),
                    Arg::I(DOWN_PAD_K as i32),
                    Arg::Raw(&(dn_s_stride) as *const usize as usize),
                    Arg::Raw(&(dn_sr_stride) as *const usize as usize),
                    Arg::Raw(&(dn_o_stride) as *const usize as usize),
                    Arg::P(sc.exp_dn_out.ptr),
                ],
            )?;
        }

        // 10. Optional output unrotation for down
        if let Some(out_s) = exp.dn_out_signs {
            gpu.launch(
                fm.had128_sign_pad,
                ((m_pad * (dim / 128)) as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(sc.exp_dn_out.ptr),
                    Arg::P(out_s),
                    Arg::P(sc.exp_dn_out.ptr),
                    Arg::I(m_pad as i32),
                    Arg::I(dim as i32),
                    Arg::I(dim as i32),
                    Arg::I(0),
                ],
            )?;
        }

        // 11. Scatter-add valid rows into moe_y
        gpu.launch(
            fm.scatter_add_rows,
            ((dim as u32).div_ceil(256), nv as u32, 1),
            256,
            0,
            &[
                Arg::P(sc.exp_dn_out.ptr),
                Arg::P(idx_ptr),
                Arg::P(moe_y_ptr),
                Arg::I(nv as i32),
                Arg::I(dim as i32),
            ],
        )?;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // CPU-resident overflow expert forward (AVX2 kernel6, exact rot_in/rot_out)
    // -----------------------------------------------------------------------

    #[inline]
    fn had128_sign_cpu(x: &mut [f32], signs: &[f32], sign_first: bool) {
        let inv = 1.0f32 / 128.0f32.sqrt();
        for (blk, sblk) in x.chunks_exact_mut(128).zip(signs.chunks_exact(128)) {
            if sign_first {
                for i in 0..128 {
                    blk[i] *= sblk[i];
                }
            }
            let mut h = 1usize;
            while h < 128 {
                for i in (0..128).step_by(2 * h) {
                    for j in i..i + h {
                        let a = blk[j];
                        let c = blk[j + h];
                        blk[j] = a + c;
                        blk[j + h] = a - c;
                    }
                }
                h <<= 1;
            }
            if sign_first {
                for i in 0..128 {
                    blk[i] *= inv;
                }
            } else {
                for i in 0..128 {
                    blk[i] *= inv * sblk[i];
                }
            }
        }
    }

    // Helper for running one expert's `items` (any count >= 1!) through GPU Tensor Cores
    // (`fitq2_dequant_to_f16_kernel` -> `cuBLAS gemm_f16`). Works for BOTH GPU-resident experts
    // (`be_swap = 0`) AND CPU-RAM overflow experts streamed via PCIe (`be_swap = 1`)!
    #[allow(clippy::too_many_arguments)]
    fn run_expert_tc_on_gpu(
        &self,
        gc: &GpuContext,
        gu_sign_in_gpu: u64,
        gu_streams_ptr: u64,
        gu_srow_ptr: u64,
        gu_out_signs_ptr: u64,
        gu_code_idx: usize,
        gu_unit: f32,
        gu_centre: f32,
        dn_streams_ptr: u64,
        dn_srow_ptr: u64,
        dn_in_signs_ptr: u64,
        dn_out_signs_ptr: u64,
        dn_code_idx: usize,
        dn_unit: f32,
        dn_centre: f32,
        be_swap: i32,
        on_gpu_xy: Option<(u64, u64, u64, u64, usize, bool)>, // (x_dev, y_dev, idx_ptr_dev, wts_ptr_dev, n_tok, x_is_bf16) -> zero per-expert htod_sync!
        x_rows_h: &[f32], // [n_tok * dim]
        wts_h: &[f32],    // [n_tok]
        out_rows_h: &mut [f32], // [n_tok * dim]
    ) -> Result<()> {
        let (gpu, fm, sc) = (&gc.gpu, &gc.fm, &gc.sc);
        let dim = self.cfg.dim;
        let inter = self.cfg.inter;
        let gu_n = 2 * inter;
        let n_tok = on_gpu_xy.map_or(wts_h.len(), |t| t.4);
        debug_assert!(n_tok >= 1 && n_tok <= MAX_EXP_TOK);

        // Helper: opt15 INT8 Tensor Core IMMA (2x FP16 peak + 2x less scratch HBM!) for large fq1/fq1p5 batches (n_tok >= 64),
        // fused HMMA for small batches (n_tok < 64), deq_f16+cuBLAS fallback for all other codes!
        static TC_I8_MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let tc_i8_min = *TC_I8_MIN.get_or_init(|| {
            std::env::var("FITQ2_I8_MIN_TOK").ok().and_then(|v| v.parse().ok()).unwrap_or(24)
        });
        let run_tc_mat = |streams_ptr: u64, srow_ptr: u64, x_f32_ptr: u64, out_f32_ptr: u64,
                          cidx: usize, unit: f32, centre: f32, n: usize, k: usize| -> Result<()> {
            if n_tok >= tc_i8_min && (cidx == 2 || cidx == 4) && n % 64 == 0 && k % 32 == 0 {
                let n_pad = (n_tok + 3) & !3;
                let xs_off = (n_pad * k + 255) & !255;
                let xq_ptr = sc.exp_tc_x16.ptr;
                let xs_ptr = sc.exp_tc_x16.ptr + xs_off as u64;
                let c2 = (centre * 2.0f32).round() as i32;
                gpu.launch(
                    if cidx == 2 { fm.deq_i8_fq1 } else { fm.deq_i8_fq1p5 },
                    ((n / 16) as u32, ((k / 16) as u32).div_ceil(8), 1),
                    256,
                    0,
                    &[Arg::P(streams_ptr), Arg::P(sc.exp_w_f16.ptr), Arg::I(c2), Arg::I(n as i32), Arg::I(k as i32), Arg::I(be_swap)],
                )?;
                gpu.launch(
                    fm.quant_rows_i8_f32,
                    (n_pad as u32, 1, 1),
                    256,
                    0,
                    &[Arg::P(x_f32_ptr), Arg::P(xq_ptr), Arg::P(xs_ptr), Arg::I(n_tok as i32), Arg::I(n_pad as i32), Arg::I(k as i32)],
                )?;
                gpu.gemm_i8(xq_ptr, sc.exp_w_f16.ptr, out_f32_ptr, n_pad, k, n, n)?;
                gpu.launch(
                    fm.i32_epilogue_f32,
                    ((n as u32).div_ceil(256), n_tok as u32, 1),
                    256,
                    0,
                    &[Arg::P(out_f32_ptr), Arg::P(xs_ptr), Arg::P(srow_ptr), Arg::F(unit * 0.5f32), Arg::I(n_tok as i32), Arg::I(n as i32)],
                )
            } else if n_tok < 32 && (cidx == 2 || cidx == 4) && n % 64 == 0 && k % 32 == 0 {
                launch_f32_to_f16(gpu, fm, x_f32_ptr, sc.exp_tc_x16.ptr, n_tok * k)?;
                let (kern, bm) = if n_tok <= 16 { (if cidx == 2 { fm.hmma_fq1[0] } else { fm.hmma_fq1p5[0] }, 16usize) }
                                 else if n_tok <= 32 { (if cidx == 2 { fm.hmma_fq1[1] } else { fm.hmma_fq1p5[1] }, 32usize) }
                                 else { (if cidx == 2 { fm.hmma_fq1[2] } else { fm.hmma_fq1p5[2] }, 64usize) };
                gpu.launch(
                    kern,
                    ((n / 64) as u32, n_tok.div_ceil(bm) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(streams_ptr), Arg::P(srow_ptr), Arg::P(sc.exp_tc_x16.ptr), Arg::P(out_f32_ptr),
                        Arg::F(unit), Arg::F(centre), Arg::I(n_tok as i32), Arg::I(n as i32), Arg::I(k as i32), Arg::I(be_swap),
                    ],
                )
            } else {
                launch_f32_to_f16(gpu, fm, x_f32_ptr, sc.exp_tc_x16.ptr, n_tok * k)?;
                gpu.launch(
                    fm.deq_f16[cidx],
                    (((n / 16) as u32).div_ceil(8), (k / 16) as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(streams_ptr), Arg::P(srow_ptr), Arg::P(sc.exp_w_f16.ptr),
                        Arg::F(unit), Arg::F(centre), Arg::I(n as i32), Arg::I(k as i32), Arg::I(be_swap),
                    ],
                )?;
                gpu.gemm_f16(sc.exp_tc_x16.ptr, sc.exp_w_f16.ptr, out_f32_ptr, n_tok, k, n, n)
            }
        };

        // 1. Gather on GPU (ZERO per-expert htod_sync!) or upload x_rows_h, rotate input, run gate_up
        let wts_ptr = if let Some((x_dev, _y_dev, idx_ptr, wp, _, x_is_bf16)) = on_gpu_xy {
            gpu.launch(
                if x_is_bf16 { fm.gather_rows_bf16 } else { fm.gather_rows },
                ((dim as u32).div_ceil(256), n_tok as u32, 1),
                256,
                0,
                &[Arg::P(x_dev), Arg::P(idx_ptr), Arg::P(sc.exp_tc_x.ptr), Arg::I(n_tok as i32), Arg::I(n_tok as i32), Arg::I(dim as i32)],
            )?;
            wp
        } else {
            gpu.htod_sync(sc.exp_tc_x.ptr, x_rows_h)?;
            gpu.htod_sync(sc.exp_tc_wts.ptr, wts_h)?;
            sc.exp_tc_wts.ptr
        };
        gpu.launch(
            fm.had128_sign_pad,
            ((n_tok * (dim / 128)) as u32, 1, 1),
            32,
            0,
            &[
                Arg::P(sc.exp_tc_x.ptr),
                Arg::P(gu_sign_in_gpu),
                Arg::P(sc.exp_tc_rot.ptr),
                Arg::I(n_tok as i32),
                Arg::I(dim as i32),
                Arg::I(dim as i32),
                Arg::I(1),
            ],
        )?;
        run_tc_mat(gu_streams_ptr, gu_srow_ptr, sc.exp_tc_rot.ptr, sc.exp_tc_gu.ptr, gu_code_idx, gu_unit, gu_centre, gu_n, dim)?;
        if gu_out_signs_ptr != 0 {
            gpu.launch(
                fm.had128_sign_pad,
                ((n_tok * (gu_n / 128)) as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(sc.exp_tc_gu.ptr),
                    Arg::P(gu_out_signs_ptr),
                    Arg::P(sc.exp_tc_gu.ptr),
                    Arg::I(n_tok as i32),
                    Arg::I(gu_n as i32),
                    Arg::I(gu_n as i32),
                    Arg::I(0),
                ],
            )?;
        }
        gpu.launch(
            fm.swiglu_gate_up,
            (((n_tok * inter) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(sc.exp_tc_gu.ptr),
                Arg::P(wts_ptr),
                Arg::P(sc.exp_tc_mid.ptr),
                Arg::I(n_tok as i32),
                Arg::I(inter as i32),
                Arg::F(self.cfg.swiglu_limit),
            ],
        )?;
        // 2. Rotate mid for down, run down (fused HMMA for fq1/fq1p5!)
        gpu.launch(
            fm.had128_sign_pad,
            ((n_tok * (inter / 128)) as u32, 1, 1),
            32,
            0,
            &[
                Arg::P(sc.exp_tc_mid.ptr),
                Arg::P(dn_in_signs_ptr),
                Arg::P(sc.exp_tc_rot.ptr),
                Arg::I(n_tok as i32),
                Arg::I(inter as i32),
                Arg::I(inter as i32),
                Arg::I(1),
            ],
        )?;
        run_tc_mat(dn_streams_ptr, dn_srow_ptr, sc.exp_tc_rot.ptr, sc.exp_tc_dn.ptr, dn_code_idx, dn_unit, dn_centre, dim, inter)?;
        if dn_out_signs_ptr != 0 {
            gpu.launch(
                fm.had128_sign_pad,
                ((n_tok * (dim / 128)) as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(sc.exp_tc_dn.ptr),
                    Arg::P(dn_out_signs_ptr),
                    Arg::P(sc.exp_tc_dn.ptr),
                    Arg::I(n_tok as i32),
                    Arg::I(dim as i32),
                    Arg::I(dim as i32),
                    Arg::I(0),
                ],
            )?;
        }
        if let Some((_x_dev, y_dev, idx_ptr, _, _, _)) = on_gpu_xy {
            gpu.launch(
                fm.scatter_add_rows,
                ((dim as u32).div_ceil(256), n_tok as u32, 1),
                256,
                0,
                &[Arg::P(sc.exp_tc_dn.ptr), Arg::P(idx_ptr), Arg::P(y_dev), Arg::I(n_tok as i32), Arg::I(dim as i32)],
            )?;
        } else {
            gpu.dtoh(&mut out_rows_h[..n_tok * dim], sc.exp_tc_dn.ptr)?;
            gpu.sync()?;
        }
        Ok(())
    }

    // Stream a CPU-resident expert's raw BE bytes + srow + signs to GPU and run Tensor-Core GEMM!
    // When `pre_staged` is Some((slot_base_ptr, offs)), reads EVERYTHING directly from the async-DMA'd
    // device slot with ZERO htod_sync calls!
    #[allow(clippy::too_many_arguments)]
    fn run_cpu_expert_stream_tc(
        &self,
        gc: &GpuContext,
        gu_sign_in_gpu: u64,
        ce: &CpuExpert,
        pinned_cpu_buf: Option<&HostBuf>,
        on_gpu_xy: Option<(u64, u64, u64, u64, usize, bool)>,
        pre_staged: Option<(u64, [usize; 7])>,
        x_rows_h: &[f32],
        wts_h: &[f32],
        out_rows_h: &mut [f32],
    ) -> Result<()> {
        let (gpu, sc) = (&gc.gpu, &gc.sc);
        let gu_cidx = fitq2_gpu::code_index(ce.gu_desc).context("unsupported gu code")? as usize;
        let dn_cidx = fitq2_gpu::code_index(ce.dn_desc).context("unsupported dn code")? as usize;
        let gu_bytes = ce.gu_bytes();
        let dn_bytes = ce.dn_bytes();
        let dim = self.cfg.dim;
        let inter = self.cfg.inter;
        let gu_n = 2 * inter;
        let n_tok = on_gpu_xy.map_or(wts_h.len(), |t| t.4);
        let (fm, _) = (&gc.fm, &gc.gpu);
        let (gu_ptr, dn_ptr, gu_sr_ptr, gu_os_ptr, dn_sr_ptr, dn_in_ptr, dn_os_ptr) = if let Some((base, o)) = pre_staged {
            (
                base + o[0] as u64,
                base + o[1] as u64,
                base + o[2] as u64,
                if ce.gu_out_signs.is_some() { base + o[3] as u64 } else { 0u64 },
                base + o[4] as u64,
                base + o[5] as u64,
                if ce.dn_out_signs.is_some() { base + o[6] as u64 } else { 0u64 },
            )
        } else {
            let gu_p = sc.exp_stream_raw.ptr;
            let dn_off = gu_bytes.div_ceil(256) * 256;
            let dn_p = gu_p + dn_off as u64;
            anyhow::ensure!(dn_off + dn_bytes <= sc.exp_stream_raw.bytes, "expert exceeds staging buf");
            let (gu_slice, dn_slice) = if let (Some(pk), Some(pbuf)) = (ce.packed, pinned_cpu_buf) {
                let ps = pbuf.as_slice::<u8>();
                (
                    &ps[pk.off + pk.offs[0]..pk.off + pk.offs[0] + pk.lens[0]],
                    &ps[pk.off + pk.offs[1]..pk.off + pk.offs[1] + pk.lens[1]],
                )
            } else {
                (ce.gu_tiles.as_slice(), ce.dn_tiles.as_slice())
            };
            anyhow::ensure!(!gu_slice.is_empty() && !dn_slice.is_empty(), "empty cpu expert tiles in run_cpu_expert_stream_tc");
            gpu.htod_sync(gu_p, gu_slice)?;
            gpu.htod_sync(dn_p, dn_slice)?;
            gpu.htod_sync(sc.exp_srow_tmp.ptr, &ce.gu_srow)?;
            let gos = if let Some(os) = &ce.gu_out_signs {
                gpu.htod_sync(sc.exp_sout_tmp.ptr, os)?;
                sc.exp_sout_tmp.ptr
            } else { 0u64 };
            (gu_p, dn_p, sc.exp_srow_tmp.ptr, gos, 0u64, 0u64, 0u64)
        };

        static STREAM_DP4A: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_stream_dp4a = *STREAM_DP4A.get_or_init(|| {
            std::env::var("FITQ2_STREAM_DP4A").ok().as_deref() != Some("0")
        });
        static I8_MIN_TOK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let i8_min_tok = *I8_MIN_TOK.get_or_init(|| {
            std::env::var("FITQ2_I8_MIN_TOK").ok().and_then(|v| v.parse().ok()).unwrap_or(24)
        });
        let run_stream_mat = |streams_ptr: u64, srow_ptr: u64, x_f32_ptr: u64, out_f32_ptr: u64,
                              cidx: usize, unit: f32, centre: f32, n: usize, k: usize| -> Result<()> {
            if use_stream_dp4a && n_tok == 1 && (cidx == 2 || cidx == 4) && n % 16 == 0 && k % 128 == 0 {
                gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(1)])?;
                gpu.launch(
                    fm.quantize,
                    ((k / 128) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(x_f32_ptr), Arg::P(sc.exp_a32.ptr), Arg::P(0),
                        Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_ct.ptr),
                        Arg::I(k as i32), Arg::I(1),
                    ],
                )?;
                let zero_s: usize = 0;
                gpu.launch(
                    if cidx == 2 { fm.m1_fast_fq1_be } else { fm.m1_fast_fq1p5_be },
                    ((n / 16) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(streams_ptr), Arg::P(srow_ptr),
                        Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                        Arg::F(unit), Arg::F(centre), Arg::I(n as i32), Arg::I(k as i32),
                        Arg::Raw(&zero_s as *const usize as usize),
                        Arg::Raw(&zero_s as *const usize as usize),
                        Arg::Raw(&zero_s as *const usize as usize),
                        Arg::P(out_f32_ptr),
                    ],
                )
            } else if use_stream_dp4a && n_tok >= 2 && n_tok <= 8 && (cidx == 2 || cidx == 4) && n % 32 == 0 && k % 128 == 0 {
                // Pad rows n_tok..8 to zero in sc.exp_tc_rot? Quantize handles m_pad=8 using zeroed tail if needed:
                // Only quantize n_tok rows; wait — quantize expects contiguous [8, k]. Zero rows n_tok..8 first!
                let rem = (8 - n_tok) * k;
                if rem > 0 {
                    gpu.launch(fm.zero_f32, ((rem as u32).div_ceil(256), 1, 1), 256, 0, &[
                        Arg::P(x_f32_ptr + (n_tok * k * 4) as u64), Arg::I(rem as i32),
                    ])?;
                }
                gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(8)])?;
                gpu.launch(
                    fm.quantize,
                    ((8 * (k / 128)) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(x_f32_ptr), Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_bp.ptr),
                        Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_ct.ptr),
                        Arg::I(k as i32), Arg::I(8),
                    ],
                )?;
                gpu.launch(
                    if cidx == 2 { fm.m8_xnv_fq1_be } else { fm.m8_xnv_fq1p5_be },
                    ((n / 32) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(streams_ptr), Arg::P(srow_ptr),
                        Arg::P(sc.exp_bp.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                        Arg::F(unit), Arg::F(centre), Arg::I(n as i32), Arg::I(k as i32),
                        Arg::P(out_f32_ptr),
                    ],
                )
            } else if n_tok >= i8_min_tok && (cidx == 2 || cidx == 4) && n % 64 == 0 && k % 32 == 0 {
                let n_pad = (n_tok + 3) & !3;
                let xs_off = (n_pad * k + 255) & !255;
                let xq_ptr = sc.exp_tc_x16.ptr;
                let xs_ptr = sc.exp_tc_x16.ptr + xs_off as u64;
                let c2 = (centre * 2.0f32).round() as i32;
                gpu.launch(
                    if cidx == 2 { fm.deq_i8_fq1 } else { fm.deq_i8_fq1p5 },
                    ((n / 16) as u32, ((k / 16) as u32).div_ceil(8), 1),
                    256,
                    0,
                    &[Arg::P(streams_ptr), Arg::P(sc.exp_w_f16.ptr), Arg::I(c2), Arg::I(n as i32), Arg::I(k as i32), Arg::I(1)],
                )?;
                gpu.launch(
                    fm.quant_rows_i8_f32,
                    (n_pad as u32, 1, 1),
                    256,
                    0,
                    &[Arg::P(x_f32_ptr), Arg::P(xq_ptr), Arg::P(xs_ptr), Arg::I(n_tok as i32), Arg::I(n_pad as i32), Arg::I(k as i32)],
                )?;
                gpu.gemm_i8(xq_ptr, sc.exp_w_f16.ptr, out_f32_ptr, n_pad, k, n, n)?;
                gpu.launch(
                    fm.i32_epilogue_f32,
                    ((n as u32).div_ceil(256), n_tok as u32, 1),
                    256,
                    0,
                    &[Arg::P(out_f32_ptr), Arg::P(xs_ptr), Arg::P(srow_ptr), Arg::F(unit * 0.5f32), Arg::I(n_tok as i32), Arg::I(n as i32)],
                )
            } else if n_tok < 32 && (cidx == 2 || cidx == 4) && n % 64 == 0 && k % 32 == 0 {
                launch_f32_to_f16(gpu, fm, x_f32_ptr, sc.exp_tc_x16.ptr, n_tok * k)?;
                let (kern, bm) = if n_tok <= 16 { (if cidx == 2 { fm.hmma_fq1[0] } else { fm.hmma_fq1p5[0] }, 16usize) }
                                 else if n_tok <= 32 { (if cidx == 2 { fm.hmma_fq1[1] } else { fm.hmma_fq1p5[1] }, 32usize) }
                                 else { (if cidx == 2 { fm.hmma_fq1[2] } else { fm.hmma_fq1p5[2] }, 64usize) };
                gpu.launch(
                    kern,
                    ((n / 64) as u32, n_tok.div_ceil(bm) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(streams_ptr), Arg::P(srow_ptr), Arg::P(sc.exp_tc_x16.ptr), Arg::P(out_f32_ptr),
                        Arg::F(unit), Arg::F(centre), Arg::I(n_tok as i32), Arg::I(n as i32), Arg::I(k as i32), Arg::I(1),
                    ],
                )
            } else {
                launch_f32_to_f16(gpu, fm, x_f32_ptr, sc.exp_tc_x16.ptr, n_tok * k)?;
                gpu.launch(fm.deq_f16[cidx], (((n / 16) as u32).div_ceil(8), (k / 16) as u32, 1), 256, 0, &[
                    Arg::P(streams_ptr), Arg::P(srow_ptr), Arg::P(sc.exp_w_f16.ptr),
                    Arg::F(unit), Arg::F(centre), Arg::I(n as i32), Arg::I(k as i32), Arg::I(1),
                ])?;
                gpu.gemm_f16(sc.exp_tc_x16.ptr, sc.exp_w_f16.ptr, out_f32_ptr, n_tok, k, n, n)
            }
        };

        let wts_ptr = if let Some((x_dev, _y_dev, idx_ptr, wp, _, x_is_bf16)) = on_gpu_xy {
            gpu.launch(
                if x_is_bf16 { fm.gather_rows_bf16 } else { fm.gather_rows },
                ((dim as u32).div_ceil(256), n_tok as u32, 1),
                256,
                0,
                &[Arg::P(x_dev), Arg::P(idx_ptr), Arg::P(sc.exp_tc_x.ptr), Arg::I(n_tok as i32), Arg::I(n_tok as i32), Arg::I(dim as i32)],
            )?;
            wp
        } else {
            gpu.htod_sync(sc.exp_tc_x.ptr, x_rows_h)?;
            gpu.htod_sync(sc.exp_tc_wts.ptr, wts_h)?;
            sc.exp_tc_wts.ptr
        };
        gpu.launch(fm.had128_sign_pad, ((n_tok * (dim / 128)) as u32, 1, 1), 32, 0, &[
            Arg::P(sc.exp_tc_x.ptr), Arg::P(gu_sign_in_gpu), Arg::P(sc.exp_tc_rot.ptr),
            Arg::I(n_tok as i32), Arg::I(dim as i32), Arg::I(dim as i32), Arg::I(1),
        ])?;
        run_stream_mat(gu_ptr, gu_sr_ptr, sc.exp_tc_rot.ptr, sc.exp_tc_gu.ptr, gu_cidx, ce.gu_unit, ce.gu_desc.centre, gu_n, dim)?;
        if gu_os_ptr != 0 {
            gpu.launch(fm.had128_sign_pad, ((n_tok * (gu_n / 128)) as u32, 1, 1), 32, 0, &[
                Arg::P(sc.exp_tc_gu.ptr), Arg::P(gu_os_ptr), Arg::P(sc.exp_tc_gu.ptr),
                Arg::I(n_tok as i32), Arg::I(gu_n as i32), Arg::I(gu_n as i32), Arg::I(0),
            ])?;
        }
        gpu.launch(fm.swiglu_gate_up, (((n_tok * inter) as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(sc.exp_tc_gu.ptr), Arg::P(wts_ptr), Arg::P(sc.exp_tc_mid.ptr),
            Arg::I(n_tok as i32), Arg::I(inter as i32), Arg::F(self.cfg.swiglu_limit),
        ])?;
        let (dsr_p, dis_p, dos_p) = if pre_staged.is_some() {
            (dn_sr_ptr, dn_in_ptr, dn_os_ptr)
        } else {
            gpu.htod_sync(sc.exp_srow_tmp.ptr, &ce.dn_srow)?;
            gpu.htod_sync(sc.exp_sin_tmp.ptr, &ce.dn_in_signs)?;
            let dos = if let Some(os) = &ce.dn_out_signs {
                gpu.htod_sync(sc.exp_sout_tmp.ptr, os)?;
                sc.exp_sout_tmp.ptr
            } else { 0u64 };
            (sc.exp_srow_tmp.ptr, sc.exp_sin_tmp.ptr, dos)
        };
        gpu.launch(fm.had128_sign_pad, ((n_tok * (inter / 128)) as u32, 1, 1), 32, 0, &[
            Arg::P(sc.exp_tc_mid.ptr), Arg::P(dis_p), Arg::P(sc.exp_tc_rot.ptr),
            Arg::I(n_tok as i32), Arg::I(inter as i32), Arg::I(inter as i32), Arg::I(1),
        ])?;
        run_stream_mat(dn_ptr, dsr_p, sc.exp_tc_rot.ptr, sc.exp_tc_dn.ptr, dn_cidx, ce.dn_unit, ce.dn_desc.centre, dim, inter)?;
        if dos_p != 0 {
            gpu.launch(fm.had128_sign_pad, ((n_tok * (dim / 128)) as u32, 1, 1), 32, 0, &[
                Arg::P(sc.exp_tc_dn.ptr), Arg::P(dos_p), Arg::P(sc.exp_tc_dn.ptr),
                Arg::I(n_tok as i32), Arg::I(dim as i32), Arg::I(dim as i32), Arg::I(0),
            ])?;
        }
        if let Some((_x_dev, y_dev, idx_ptr, _, _, _)) = on_gpu_xy {
            gpu.launch(
                fm.scatter_add_rows,
                ((dim as u32).div_ceil(256), n_tok as u32, 1),
                256,
                0,
                &[Arg::P(sc.exp_tc_dn.ptr), Arg::P(idx_ptr), Arg::P(y_dev), Arg::I(n_tok as i32), Arg::I(dim as i32)],
            )?;
        } else {
            gpu.dtoh(&mut out_rows_h[..n_tok * dim], sc.exp_tc_dn.ptr)?;
            gpu.sync()?;
        }
        Ok(())
    }

    fn run_cpu_expert_bucket(
        dim: usize,
        inter: usize,
        lim: f32,
        exp: &CpuExpert,
        pbuf: Option<&HostBuf>,
        pre_a_gu: &[i8],
        pre_sc_gu: &[f32],
        pre_sm_gu: &[i32],
        items: &[(usize, f32)],
    ) -> Result<Vec<(usize, Vec<f32>)>> {
        // Safety wrapper: disjoint nt_begin..nt_end row-tile writes into y_buf
        #[derive(Clone, Copy)]
        struct DisjointPtr(*mut f32);
        unsafe impl Send for DisjointPtr {}
        unsafe impl Sync for DisjointPtr {}

        let gu_n = 2 * inter;
        let mut results = Vec::with_capacity(items.len());
        let mut gu_desc = exp.gu_desc;
        gu_desc.unit_bits = exp.gu_unit.to_bits();
        let mut dn_desc = exp.dn_desc;
        dn_desc.unit_bits = exp.dn_unit.to_bits();
        let nt_gu_total = gu_n / 16;
        let nt_dn_total = dim / 16;
        const NT_CHUNK: usize = 8; // 36 tasks for gate_up (288/8), 40 tasks for down (320/8) -> 100% 36T saturation!

        // Batch items in slices of up to 8 (kernel6 PB_M hard limit = 8!)
        let ng_gu = dim / 128;
        for batch in items.chunks(8) {
            let mb = batch.len();
            let mut a_gu = Vec::with_capacity(mb * dim);
            let mut sc_gu = Vec::with_capacity(mb * ng_gu);
            let mut sm_gu = Vec::with_capacity(mb * ng_gu);
            for &(tok_idx, _) in batch {
                a_gu.extend_from_slice(&pre_a_gu[tok_idx * dim..(tok_idx + 1) * dim]);
                sc_gu.extend_from_slice(&pre_sc_gu[tok_idx * ng_gu..(tok_idx + 1) * ng_gu]);
                sm_gu.extend_from_slice(&pre_sm_gu[tok_idx * ng_gu..(tok_idx + 1) * ng_gu]);
            }
            let mut gu_out = vec![0.0f32; mb * gu_n];
            let gu_addr = gu_out.as_mut_ptr() as usize;
            let n_gu_chunks = nt_gu_total.div_ceil(NT_CHUNK);
            (0..n_gu_chunks).into_par_iter().try_for_each(|ci| -> Result<()> {
                let nt0 = ci * NT_CHUNK;
                let nt1 = (nt0 + NT_CHUNK).min(nt_gu_total);
                let y = unsafe { std::slice::from_raw_parts_mut(gu_addr as *mut f32, mb * gu_n) };
                let gu_tiles_s: &[u8] = if let Some(pk) = exp.packed {
                    let p = pbuf.unwrap().as_slice::<u8>();
                    &p[pk.off + pk.offs[0]..pk.off + pk.offs[0] + pk.lens[0]]
                } else {
                    &exp.gu_tiles
                };
                fitq2_k6::matvec_k6_range(gu_desc, gu_tiles_s, &exp.gu_srow, gu_n, dim, &a_gu, &sc_gu, &sm_gu, y, mb, nt0, nt1)
            })?;

            let mut a_dn = Vec::with_capacity(mb * inter);
            let mut sc_dn = Vec::with_capacity(mb * (inter / 128));
            let mut sm_dn = Vec::with_capacity(mb * (inter / 128));
            for (bi, &(_, wt)) in batch.iter().enumerate() {
                let row = &mut gu_out[bi * gu_n..(bi + 1) * gu_n];
                if let Some(os) = &exp.gu_out_signs {
                    Self::had128_sign_cpu(row, os, false);
                }
                let mut mid = vec![0.0f32; inter];
                for j in 0..inter {
                    let g = row[j].min(lim);
                    let u = row[inter + j].clamp(-lim, lim);
                    mid[j] = dsx_core::numerics::round_bf16(dsx_core::numerics::silu(g) * u * wt);
                }
                Self::had128_sign_cpu(&mut mid, &exp.dn_in_signs, true);
                let (a, ascale, asum) = fitq2_k5::quantize_a8_block128(&mid)?;
                a_dn.extend_from_slice(&a);
                sc_dn.extend_from_slice(&ascale);
                sm_dn.extend_from_slice(&asum);
            }
            let mut dn_out = vec![0.0f32; mb * dim];
            let dn_addr = dn_out.as_mut_ptr() as usize;
            let n_dn_chunks = nt_dn_total.div_ceil(NT_CHUNK);
            (0..n_dn_chunks).into_par_iter().try_for_each(|ci| -> Result<()> {
                let nt0 = ci * NT_CHUNK;
                let nt1 = (nt0 + NT_CHUNK).min(nt_dn_total);
                let y = unsafe { std::slice::from_raw_parts_mut(dn_addr as *mut f32, mb * dim) };
                let dn_tiles_s: &[u8] = if let Some(pk) = exp.packed {
                    let p = pbuf.unwrap().as_slice::<u8>();
                    &p[pk.off + pk.offs[1]..pk.off + pk.offs[1] + pk.lens[1]]
                } else {
                    &exp.dn_tiles
                };
                fitq2_k6::matvec_k6_range(dn_desc, dn_tiles_s, &exp.dn_srow, dim, inter, &a_dn, &sc_dn, &sm_dn, y, mb, nt0, nt1)
            })?;

            for (bi, &(tok_idx, _)) in batch.iter().enumerate() {
                let mut eo = dn_out[bi * dim..(bi + 1) * dim].to_vec();
                if let Some(os) = &exp.dn_out_signs {
                    Self::had128_sign_cpu(&mut eo, os, false);
                }
                results.push((tok_idx, eo));
            }
        }
        Ok(results)
    }

    // -----------------------------------------------------------------------
    // Batched layer forward for M tokens from one or more streams at same pos0
    // -----------------------------------------------------------------------

    fn run_layer_batch(
        &self,
        l: usize,
        states: &mut [&mut CudaState],
        h_batch: &mut [f32],      // [M * hc * dim]
        pre_mix_batch: &mut [f32],// [M * hc]
        pos0: usize,
        same_stream_seq: bool,    // true = prefill chunk of 1 stream (states.len()==1); false = decode batch (states.len()==M)
    ) -> Result<()> {
        self.run_layer_batch_tap(l, states, h_batch, pre_mix_batch, pos0, same_stream_seq, None, None, None)
    }

    fn fetch_engram_rows_parts(
        c: &Config,
        engram_multipliers: &[Vec<u64>],
        engram_primes: &[Vec<Vec<u64>>],
        engram_tables: &HashMap<usize, EngramTable>,
        l: usize,
        hist: &[i64],
        m: usize,
    ) -> Result<(usize, Vec<f32>)> {
        let li = c.engram_layers.iter().position(|&x| x == l).unwrap();
        let n = c.engram_ngram;
        let mult = &engram_multipliers[li];
        let per_layer = (n - 1) * c.engram_heads;
        let primes_flat: Vec<u64> = engram_primes[li].iter().flatten().copied().collect();
        let mut offsets = vec![0u64; per_layer];
        for i in 1..per_layer {
            offsets[i] = offsets[i - 1] + primes_flat[i - 1];
        }
        let mut all_ids = Vec::with_capacity(m * per_layer);
        for tok_i in 0..m {
            let t_idx = hist.len() - m + tok_i;
            let mut toks = [0i64; 8];
            let mut blocked = false;
            for s in 0..n {
                let src = if t_idx >= s { hist[t_idx - s] } else { -1 };
                blocked = blocked || t_idx < s || src == -1;
                toks[s] = if blocked { c.engram_pad } else { src };
            }
            let mut rolling: i128 = (toks[0] as i128).wrapping_mul(mult[0] as i128);
            for i in 1..n {
                rolling ^= (toks[i] as i128).wrapping_mul(mult[i] as i128);
                for hd in 0..c.engram_heads {
                    let col = (i - 1) * c.engram_heads + hd;
                    all_ids.push(rolling.rem_euclid(primes_flat[col] as i128) as u64 + offsets[col]);
                }
            }
        }
        let table = &engram_tables[&l];
        let hd = c.engram_dim;
        let mut uniq = all_ids.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let fetched: Vec<(u64, Vec<f32>)> = uniq
            .par_iter()
            .map(|&rid| Ok((rid, table.row(rid)?)))
            .collect::<Result<Vec<_>>>()?;
        let lut: HashMap<u64, Vec<f32>> = fetched.into_iter().collect();
        let mut eng_host = vec![0.0f32; all_ids.len() * hd];
        for (i, &rid) in all_ids.iter().enumerate() {
            eng_host[i * hd..(i + 1) * hd].copy_from_slice(&lut[&rid]);
        }
        Ok((uniq.len(), eng_host))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_batch_tap(
        &self,
        l: usize,
        states: &mut [&mut CudaState],
        h_batch: &mut [f32],      // [M * hc * dim]
        pre_mix_batch: &mut [f32],// [M * hc]
        pos0: usize,
        same_stream_seq: bool,    // true = prefill chunk of 1 stream (states.len()==1); false = decode batch (states.len()==M)
        taps: Option<&mut TapCapture>,
        carry_hist_out: Option<&mut Vec<(usize, Vec<f32>, Vec<f32>)>>,
        prefetched_eng: Option<(usize, &[f32])>,
    ) -> Result<()> {
        self.run_layer_batch_tap_ex(l, states, h_batch, pre_mix_batch, pos0, same_stream_seq, taps, carry_hist_out, prefetched_eng, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_batch_tap_ex(
        &self,
        l: usize,
        states: &mut [&mut CudaState],
        h_batch: &mut [f32],      // [M * hc * dim]
        pre_mix_batch: &mut [f32],// [M * hc]
        pos0: usize,
        same_stream_seq: bool,
        mut taps: Option<&mut TapCapture>,
        mut carry_hist_out: Option<&mut Vec<(usize, Vec<f32>, Vec<f32>)>>,
        prefetched_eng: Option<(usize, &[f32])>,
        mut multi_snaps: Option<&mut [VerifySnap]>,
    ) -> Result<()> {
        let is_multi_verify = multi_snaps.is_some();
        let b_streams = states.len();
        let m = pre_mix_batch.len() / self.cfg.hc;
        let k_tok = if is_multi_verify { m / b_streams } else if same_stream_seq { m } else { 1 };
        debug_assert!(m >= 1 && m <= MAX_CHUNK);
        let c = &self.cfg;
        let d = c.dim;
        let hc = c.hc;
        let gc = if l < SPLIT_LAYER { &self.g0 } else { &self.g1 };
        let (gpu, fm, sc) = (&gc.gpu, &gc.fm, &gc.sc);
        let lw = &self.layers[l];
        let mut st_local = Fitq2CudaStats::default();
        let vprof = same_stream_seq && m <= 8 && std::env::var_os("FITQ2_VERIFY_PROF").is_some();
        let tv_l0 = if vprof { Some(Instant::now()) } else { None };
        let mut tv_route_us = 0u128;
        let mut tv_pack0_us = 0u128;
        let mut tv_misses = 0usize;
        let mut tv_gpu_exps = 0usize;

        let skip_h_upload = l != 0 && l != SPLIT_LAYER;
        let skip_h_download = (l + 1) != SPLIT_LAYER && (l + 1) != c.n_layers;

        // --- 1. Engram (SSD pread + GPU0 GEMM + GPU0 gate) ---
        if lw.is_engram {
            let t0 = Instant::now();
            let owned_eng: Option<(usize, Vec<f32>)>;
            let (eng_rows_n, eng_host): (usize, &[f32]) = if let Some((un, sl)) = prefetched_eng {
                owned_eng = None;
                (un, sl)
            } else {
                let li = c.engram_layers.iter().position(|&x| x == l).unwrap();
                let n = c.engram_ngram;
                let mult = &self.engram_multipliers[li];
                let per_layer = (n - 1) * c.engram_heads;
                let primes_flat: Vec<u64> = self.engram_primes[li].iter().flatten().copied().collect();
                let mut offsets = vec![0u64; per_layer];
                for i in 1..per_layer {
                    offsets[i] = offsets[i - 1] + primes_flat[i - 1];
                }
                let mut all_ids = Vec::with_capacity(m * per_layer);
                for tok_i in 0..m {
                    let (hist, t_idx) = if is_multi_verify {
                        let si = tok_i / k_tok;
                        let r = tok_i % k_tok;
                        let h = &states[si].engram_hist;
                        (h, h.len() - k_tok + r)
                    } else if same_stream_seq {
                        let h = &states[0].engram_hist;
                        (h, h.len() - m + tok_i)
                    } else {
                        let h = &states[tok_i].engram_hist;
                        (h, h.len() - 1)
                    };
                    let mut toks = [0i64; 8];
                    let mut blocked = false;
                    for s in 0..n {
                        let src = if t_idx >= s { hist[t_idx - s] } else { -1 };
                        blocked = blocked || t_idx < s || src == -1;
                        toks[s] = if blocked { c.engram_pad } else { src };
                    }
                    let mut rolling: i128 = (toks[0] as i128).wrapping_mul(mult[0] as i128);
                    for i in 1..n {
                        rolling ^= (toks[i] as i128).wrapping_mul(mult[i] as i128);
                        for hd in 0..c.engram_heads {
                            let col = (i - 1) * c.engram_heads + hd;
                            all_ids.push(rolling.rem_euclid(primes_flat[col] as i128) as u64 + offsets[col]);
                        }
                    }
                }
                let table = &self.engram_tables[&l];
                let hd = c.engram_dim;
                let mut buf = vec![0.0f32; all_ids.len() * hd];
                buf.par_chunks_mut(hd)
                    .enumerate()
                    .try_for_each(|(i, dst)| -> Result<()> {
                        let r = table.row(all_ids[i])?;
                        dst.copy_from_slice(&r);
                        Ok(())
                    })?;
                owned_eng = Some((all_ids.len(), buf));
                let r = owned_eng.as_ref().unwrap();
                (r.0, r.1.as_slice())
            };
            st_local.engram_rows += eng_rows_n as u64;
            gpu.htod_sync(sc.eng_in.ptr, eng_host)?;
            gemm_f32_via_f16(gpu, fm, sc, sc.eng_in.ptr, lw.engram_wkv.as_ref().unwrap(), sc.eng_kv.ptr, m)?;
            if !skip_h_upload {
                gpu.htod_sync(sc.h_buf.ptr, h_batch)?;
            }
            gpu.launch(
                fm.engram_gate_f32,
                ((m * hc) as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(sc.h_buf.ptr),
                    Arg::P(sc.eng_kv.ptr),
                    Arg::P(lw.engram_qk_f32.as_ref().unwrap().ptr),
                    Arg::I(m as i32),
                    Arg::I(hc as i32),
                    Arg::I(d as i32),
                    Arg::F(c.eps),
                ],
            )?;
            st_local.engram_us += t0.elapsed().as_micros();
        }

        // --- 2. ON-GPU HC mixes + pre for attention (ZERO host CPU math!) ---
        let t_hc = Instant::now();
        if !skip_h_upload && !lw.is_engram {
            gpu.htod_sync(sc.h_buf.ptr, h_batch)?;
        }
        // Opt-in tap capture of residual entering attention (after Engram, before hc_post).
        if let Some(ref mut tc) = taps {
            let need_mean = tc.hc_mean_layers.contains(&l);
            let need_raw = tc.want_raw_hc && tc.hc_mean_layers.contains(&l);
            if need_mean || need_raw {
                let mut h_tmp = vec![0.0f32; m * hc * d];
                gpu.dtoh(&mut h_tmp, sc.h_buf.ptr)?;
                gpu.sync()?;
                if need_mean {
                    let inv = 1.0f32 / hc as f32;
                    let mut mean = vec![0.0f32; m * d];
                    for r in 0..m {
                        let dst = &mut mean[r * d..(r + 1) * d];
                        for s in 0..hc {
                            let src = &h_tmp[(r * hc + s) * d..(r * hc + s + 1) * d];
                            for j in 0..d {
                                dst[j] += src[j] * inv;
                            }
                        }
                        round_bf16_slice(dst);
                    }
                    tc.hc_means.insert(l, mean);
                }
                if need_raw {
                    tc.hc_raw.insert(l, h_tmp);
                }
            }
        }
        if skip_h_upload {
            // Previous layer on this exact GPU left pre_mix at offset 0..hc of each 24-float row in sc.hc_mix_f!
            gpu.dtod(sc.hc_pre_in.ptr, sc.hc_mix_f.ptr, m * 24 * 4)?;
        } else {
            let mut pre_mix_24 = vec![0.0f32; m * 24];
            for i in 0..m {
                pre_mix_24[i * 24..i * 24 + hc].copy_from_slice(&pre_mix_batch[i * hc..(i + 1) * hc]);
            }
            gpu.htod_sync(sc.hc_pre_in.ptr, &pre_mix_24)?;
        }
        gpu.launch(
            if m > 32 { fm.hc_mixes_p1_sh24 } else { fm.hc_mixes_p1_sh6 },
            (if m > 32 { 1 } else { 4 }, m as u32, 1), 256, 0,
            &[Arg::P(lw.hc_attn_fn_gpu.ptr), Arg::P(sc.h_buf.ptr), Arg::P(sc.hc_mix_a.ptr), Arg::I((hc * d) as i32), Arg::F(c.eps)],
        )?;
        gpu.launch(
            fm.hc_mixes_p2, (m as u32, 1, 1), 32, 0,
            &[Arg::P(lw.hc_attn_scale_gpu.ptr), Arg::P(lw.hc_attn_base_gpu.ptr), Arg::P(sc.hc_mix_a.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32)],
        )?;
        gpu.launch(
            fm.hc_pre, ((d as u32).div_ceil(256), m as u32, 1), 256, 0,
            &[Arg::P(sc.h_buf.ptr), Arg::P(sc.hc_pre_in.ptr), Arg::I(0), Arg::P(sc.x_f32.ptr), Arg::I(d as i32)],
        )?;
        // Also log exact synced sub-phase time when FITQ2_PROF=1 (step 0 only or every decode)
        let prof_on = !same_stream_seq && std::env::var("FITQ2_PROF").ok().as_deref() == Some("1");
        if prof_on { gpu.sync()?; }
        st_local.hc_us += t_hc.elapsed().as_micros();

        // --- 3. Attention projections on GPU (FP16 Tensor Cores, x_f32 already on GPU!) ---
        let t_d = Instant::now();
        let (hd, rd, nh) = (c.head_dim, c.rope_dim, c.n_heads);
        gpu.launch(
            fm.rmsnorm_rows,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(sc.x_f32.ptr),
                Arg::P(lw.attn_norm_f32.ptr),
                Arg::P(sc.x_f32.ptr),
                Arg::I(m as i32),
                Arg::I(d as i32),
                Arg::F(c.eps),
                Arg::I(1),
            ],
        )?;
        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.wq_a, sc.qr.ptr, m)?;
        gpu.launch(
            fm.rmsnorm_rows,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(sc.qr.ptr),
                Arg::P(lw.q_norm_f32.ptr),
                Arg::P(sc.qr.ptr),
                Arg::I(m as i32),
                Arg::I(c.q_lora as i32),
                Arg::F(c.eps),
                Arg::I(1),
            ],
        )?;
        gemm_f32_via_f16(gpu, fm, sc, sc.qr.ptr, &lw.wq_b, sc.q.ptr, m)?;
        let freqs_ptr = if lw.ratio > 0 { sc.comp_rope_freqs.ptr } else { sc.rope_freqs.ptr };
        let rope_pos0 = pos0;
        let q_pairs = m * nh * (rd / 2);
        if is_multi_verify {
            let sq_pairs = k_tok * nh * (rd / 2);
            for si in 0..b_streams {
                gpu.launch(
                    fm.rope_batch,
                    ((sq_pairs as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.q.ptr + (si * k_tok * nh * hd * 4) as u64),
                        Arg::P(freqs_ptr),
                        Arg::I(k_tok as i32),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(rd as i32),
                        Arg::I(states[si].pos as i32),
                        Arg::I(0),
                    ],
                )?;
            }
        } else {
        gpu.launch(
            if same_stream_seq { fm.rope_batch } else { fm.rope_batch_pos0 },
            ((q_pairs as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(sc.q.ptr),
                Arg::P(freqs_ptr),
                Arg::I(m as i32),
                Arg::I(nh as i32),
                Arg::I(hd as i32),
                Arg::I(rd as i32),
                Arg::I(rope_pos0 as i32),
                Arg::I(0),
            ],
        )?;
        }
        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.wkv, sc.kv.ptr, m)?;
        gpu.launch(
            fm.rmsnorm_rows,
            (m as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(sc.kv.ptr),
                Arg::P(lw.kv_norm_f32.ptr),
                Arg::P(sc.kv.ptr),
                Arg::I(m as i32),
                Arg::I(hd as i32),
                Arg::F(c.eps),
                Arg::I(0),
            ],
        )?;
        if is_multi_verify {
            for si in 0..b_streams {
                gpu.launch(
                    fm.rope_batch,
                    (((k_tok * (rd / 2)) as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.kv.ptr + (si * k_tok * hd * 4) as u64), Arg::P(freqs_ptr),
                        Arg::I(k_tok as i32), Arg::I(1), Arg::I(hd as i32), Arg::I(rd as i32),
                        Arg::I(states[si].pos as i32), Arg::I(0),
                    ],
                )?;
            }
        } else {
        gpu.launch(
            if same_stream_seq { fm.rope_batch } else { fm.rope_batch_pos0 },
            (((m * (rd / 2)) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(sc.kv.ptr), Arg::P(freqs_ptr), Arg::I(m as i32), Arg::I(1), Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(pos0 as i32), Arg::I(0),
            ],
        )?;
        }
        gpu.launch(
            fm.fake_fp8_rows,
            (((m * hd / 32) as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[Arg::P(sc.kv.ptr), Arg::I((m * hd) as i32)],
        )?;
        if !same_stream_seq && std::env::var("FITQ2_PROF").ok().as_deref() == Some("1") { gpu.sync()?; }
        st_local.dense_us += t_d.elapsed().as_micros();

        // --- 4. Window KV store + compressor + indexer + sparse attention ---
        let t_a = Instant::now();
        if is_multi_verify {
            for si in 0..b_streams {
                let p0s = states[si].pos;
                let ls = &mut states[si].layers[l];
                for r in 0..k_tok {
                    let row = si * k_tok + r;
                    let slot = (p0s + r) % WIN_CAP;
                    launch_f32_to_f16(gpu, fm, sc.kv.ptr + (row * hd * 4) as u64, ls.win_kv.ptr + (slot * hd * 2) as u64, hd)?;
                }
            }
        } else if same_stream_seq {
            let ls = &mut states[0].layers[l];
            for r in 0..m {
                let slot = (pos0 + r) % WIN_CAP;
                launch_f32_to_f16(gpu, fm, sc.kv.ptr + (r * hd * 4) as u64, ls.win_kv.ptr + (slot * hd * 2) as u64, hd)?;
            }
        } else {
            for si in 0..m {
                let slot = pos0 % WIN_CAP;
                launch_f32_to_f16(gpu, fm, sc.kv.ptr + (si * hd * 4) as u64, states[si].layers[l].win_kv.ptr + (slot * hd * 2) as u64, hd)?;
            }
        }

        // Compressor (kv_source layers)
        let mut comp_lat_count = 0usize;
        if lw.is_kv_src && is_multi_verify {
            let ratio = lw.ratio;
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, lw.comp_wkv.as_ref().unwrap(), sc.comp_kv.ptr, m)?;
            let mut per_stream_lats: Vec<(usize, usize)> = vec![(0, 0); b_streams];
            if ratio == 1 {
                gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
                    Arg::P(sc.comp_kv.ptr), Arg::P(lw.comp_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.comp_lat.ptr),
                    Arg::I(m as i32), Arg::I(hd as i32), Arg::F(c.eps), Arg::I(0),
                ])?;
                for si in 0..b_streams {
                    per_stream_lats[si] = (si * k_tok, k_tok);
                }
                comp_lat_count = m;
            } else {
                gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, lw.comp_wgate.as_ref().unwrap(), sc.comp_sc.ptr, m)?;
                let mut ckv = vec![0.0f32; m * hd];
                let mut csc = vec![0.0f32; m * hd];
                gpu.dtoh(&mut ckv, sc.comp_kv.ptr)?;
                gpu.dtoh(&mut csc, sc.comp_sc.ptr)?;
                gpu.sync()?;
                let mut lats = Vec::with_capacity((m / 2 + b_streams) * hd);
                for si in 0..b_streams {
                    let p0s = states[si].pos;
                    let ls = &mut states[si].layers[l];
                    let off_s = lats.len() / hd;
                    for r in 0..k_tok {
                        let row = si * k_tok + r;
                        let t = p0s + r;
                        let kv_r = &ckv[row * hd..(row + 1) * hd];
                        let sc_r = &csc[row * hd..(row + 1) * hd];
                        if t % 2 == 0 {
                            ls.comp_kv_prev.as_mut().unwrap().copy_from_slice(kv_r);
                            ls.comp_sc_prev.as_mut().unwrap().copy_from_slice(sc_r);
                            if let Some(ref mut snaps) = multi_snaps {
                                snaps[si].comp_carry_hist[l].push((r, kv_r.to_vec(), sc_r.to_vec()));
                            }
                        } else {
                            let kv0 = ls.comp_kv_prev.as_ref().unwrap();
                            let sc0 = ls.comp_sc_prev.as_ref().unwrap();
                            let mut v = vec![0.0f32; hd];
                            for j in 0..hd {
                                let mx = sc0[j].max(sc_r[j]);
                                let e0 = (sc0[j] - mx).exp();
                                let e1 = (sc_r[j] - mx).exp();
                                v[j] = (kv0[j] * e0 + kv_r[j] * e1) / (e0 + e1);
                            }
                            round_bf16_slice(&mut v);
                            lats.extend_from_slice(&v);
                        }
                    }
                    per_stream_lats[si] = (off_s, lats.len() / hd - off_s);
                }
                comp_lat_count = lats.len() / hd;
                if comp_lat_count > 0 {
                    gpu.htod_sync(sc.comp_lat.ptr, &lats)?;
                    gpu.launch(fm.rmsnorm_rows, (comp_lat_count as u32, 1, 1), 256, 0, &[
                        Arg::P(sc.comp_lat.ptr), Arg::P(lw.comp_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.comp_lat.ptr),
                        Arg::I(comp_lat_count as i32), Arg::I(hd as i32), Arg::F(c.eps), Arg::I(0),
                    ])?;
                }
            }
            for si in 0..b_streams {
                states[si].comp_src = l;
                if lw.is_idx_src {
                    states[si].idxk_src = l;
                }
            }
            if comp_lat_count > 0 {
                if lw.is_idx_src {
                    gemm_f32_via_f16(gpu, fm, sc, sc.comp_lat.ptr, lw.idx_wk.as_ref().unwrap(), sc.idx_k.ptr, comp_lat_count)?;
                    gpu.launch(fm.rmsnorm_rows, (comp_lat_count as u32, 1, 1), 256, 0, &[
                        Arg::P(sc.idx_k.ptr), Arg::P(lw.idx_k_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.idx_k.ptr),
                        Arg::I(comp_lat_count as i32), Arg::I(c.idx_dim as i32), Arg::F(c.eps), Arg::I(0),
                    ])?;
                    for si in 0..b_streams {
                        let (off_s, cnt_s) = per_stream_lats[si];
                        let p0s = states[si].pos;
                        let old_ik = states[si].layers[l].idx_k_len;
                        for k_i in 0..cnt_s {
                            let base_pos = if ratio == 1 { p0s + k_i } else { (old_ik + k_i) * 2 };
                            gpu.launch(fm.rope_batch, (((rd / 2) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                Arg::P(sc.idx_k.ptr + ((off_s + k_i) * c.idx_dim * 4) as u64), Arg::P(sc.comp_rope_freqs.ptr),
                                Arg::I(1), Arg::I(1), Arg::I(c.idx_dim as i32), Arg::I(rd as i32), Arg::I(base_pos as i32), Arg::I(0),
                            ])?;
                        }
                    }
                    gpu.launch(fm.fake_fp4_rows, ((comp_lat_count * c.idx_dim / 32) as u32, 1, 1), 32, 0, &[
                        Arg::P(sc.idx_k.ptr), Arg::I((comp_lat_count * c.idx_dim) as i32), Arg::I(32), Arg::I(0),
                    ])?;
                    for si in 0..b_streams {
                        let (off_s, cnt_s) = per_stream_lats[si];
                        if cnt_s > 0 {
                            let dst_off = states[si].layers[l].idx_k_len;
                            gpu.dtod(
                                states[si].layers[l].idx_k.as_ref().unwrap().ptr + (dst_off * c.idx_dim * 4) as u64,
                                sc.idx_k.ptr + (off_s * c.idx_dim * 4) as u64,
                                cnt_s * c.idx_dim * 4,
                            )?;
                            states[si].layers[l].idx_k_len += cnt_s;
                        }
                    }
                }
                for si in 0..b_streams {
                    let (off_s, cnt_s) = per_stream_lats[si];
                    let p0s = states[si].pos;
                    let old_cl = states[si].layers[l].comp_len;
                    for k_i in 0..cnt_s {
                        let base_pos = if ratio == 1 { p0s + k_i } else { (old_cl + k_i) * 2 };
                        gpu.launch(fm.rope_batch, (((rd / 2) as u32).div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(sc.comp_lat.ptr + ((off_s + k_i) * hd * 4) as u64), Arg::P(sc.comp_rope_freqs.ptr),
                            Arg::I(1), Arg::I(1), Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(base_pos as i32), Arg::I(0),
                        ])?;
                    }
                }
                gpu.launch(fm.fake_fp4_rows, ((comp_lat_count * hd / 16) as u32, 1, 1), 16, 0, &[
                    Arg::P(sc.comp_lat.ptr), Arg::I((comp_lat_count * hd) as i32), Arg::I(16), Arg::I(1),
                ])?;
                for si in 0..b_streams {
                    let (off_s, cnt_s) = per_stream_lats[si];
                    if cnt_s > 0 {
                        let dst_off = states[si].layers[l].comp_len;
                        launch_f32_to_f16(
                            gpu, fm,
                            sc.comp_lat.ptr + (off_s * hd * 4) as u64,
                            states[si].layers[l].comp_kv.as_ref().unwrap().ptr + (dst_off * hd * 2) as u64,
                            cnt_s * hd,
                        )?;
                        states[si].layers[l].comp_len += cnt_s;
                    }
                }
            }
        } else if lw.is_kv_src {
            let ratio = lw.ratio;
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, lw.comp_wkv.as_ref().unwrap(), sc.comp_kv.ptr, m)?;
            if ratio == 1 {
                gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
                    Arg::P(sc.comp_kv.ptr), Arg::P(lw.comp_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.comp_lat.ptr),
                    Arg::I(m as i32), Arg::I(hd as i32), Arg::F(c.eps), Arg::I(0),
                ])?;
                comp_lat_count = m;
            } else {
                // ratio == 2
                gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, lw.comp_wgate.as_ref().unwrap(), sc.comp_sc.ptr, m)?;
                if same_stream_seq {
                    let mut ckv = vec![0.0f32; m * hd];
                    let mut csc = vec![0.0f32; m * hd];
                    gpu.dtoh(&mut ckv, sc.comp_kv.ptr)?;
                    gpu.dtoh(&mut csc, sc.comp_sc.ptr)?;
                    gpu.sync()?;
                    let mut lats = Vec::with_capacity((m / 2 + 1) * hd);
                    let ls = &mut states[0].layers[l];
                    for r in 0..m {
                        let t = pos0 + r;
                        let kv_r = &ckv[r * hd..(r + 1) * hd];
                        let sc_r = &csc[r * hd..(r + 1) * hd];
                        if t % 2 == 0 {
                            ls.comp_kv_prev.as_mut().unwrap().copy_from_slice(kv_r);
                            ls.comp_sc_prev.as_mut().unwrap().copy_from_slice(sc_r);
                            if let Some(ref mut ch) = carry_hist_out {
                                ch.push((r, kv_r.to_vec(), sc_r.to_vec()));
                            }
                        } else {
                            let kv0 = ls.comp_kv_prev.as_ref().unwrap();
                            let sc0 = ls.comp_sc_prev.as_ref().unwrap();
                            let mut v = vec![0.0f32; hd];
                            for j in 0..hd {
                                let mx = sc0[j].max(sc_r[j]);
                                let e0 = (sc0[j] - mx).exp();
                                let e1 = (sc_r[j] - mx).exp();
                                v[j] = (kv0[j] * e0 + kv_r[j] * e1) / (e0 + e1);
                            }
                            round_bf16_slice(&mut v);
                            lats.extend_from_slice(&v);
                        }
                    }
                    comp_lat_count = lats.len() / hd;
                    if comp_lat_count > 0 {
                        gpu.htod_sync(sc.comp_lat.ptr, &lats)?;
                        gpu.launch(fm.rmsnorm_rows, (comp_lat_count as u32, 1, 1), 256, 0, &[
                            Arg::P(sc.comp_lat.ptr), Arg::P(lw.comp_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.comp_lat.ptr),
                            Arg::I(comp_lat_count as i32), Arg::I(hd as i32), Arg::F(c.eps), Arg::I(0),
                        ])?;
                    }
                } else {
                    // Decode batch: one token per stream
                    let mut ckv = vec![0.0f32; m * hd];
                    let mut csc = vec![0.0f32; m * hd];
                    gpu.dtoh(&mut ckv, sc.comp_kv.ptr)?;
                    gpu.dtoh(&mut csc, sc.comp_sc.ptr)?;
                    gpu.sync()?;
                    if pos0 % 2 == 0 {
                        for si in 0..m {
                            states[si].layers[l].comp_kv_prev.as_mut().unwrap().copy_from_slice(&ckv[si * hd..(si + 1) * hd]);
                            states[si].layers[l].comp_sc_prev.as_mut().unwrap().copy_from_slice(&csc[si * hd..(si + 1) * hd]);
                        }
                    } else {
                        let mut lats = vec![0.0f32; m * hd];
                        for si in 0..m {
                            let kv0 = states[si].layers[l].comp_kv_prev.as_ref().unwrap();
                            let sc0 = states[si].layers[l].comp_sc_prev.as_ref().unwrap();
                            let kv_r = &ckv[si * hd..(si + 1) * hd];
                            let sc_r = &csc[si * hd..(si + 1) * hd];
                            let dst = &mut lats[si * hd..(si + 1) * hd];
                            for j in 0..hd {
                                let mx = sc0[j].max(sc_r[j]);
                                let e0 = (sc0[j] - mx).exp();
                                let e1 = (sc_r[j] - mx).exp();
                                dst[j] = (kv0[j] * e0 + kv_r[j] * e1) / (e0 + e1);
                            }
                            round_bf16_slice(dst);
                        }
                        comp_lat_count = m;
                        gpu.htod_sync(sc.comp_lat.ptr, &lats)?;
                        gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
                            Arg::P(sc.comp_lat.ptr), Arg::P(lw.comp_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.comp_lat.ptr),
                            Arg::I(m as i32), Arg::I(hd as i32), Arg::F(c.eps), Arg::I(0),
                        ])?;
                    }
                }
            }
            if same_stream_seq {
                states[0].comp_src = l;
                if lw.is_idx_src {
                    states[0].idxk_src = l;
                }
                if comp_lat_count > 0 {
                    // Save pre-RoPE latent copy into comp_cache AFTER fake_fp4+RoPE (matches reference:
                    // indexer uses pre-RoPE norm'd latent, comp_cache stores RoPE + fake_fp4!)
                    if lw.is_idx_src {
                        // Compute indexer k from pre-RoPE comp_lat
                        gemm_f32_via_f16(gpu, fm, sc, sc.comp_lat.ptr, lw.idx_wk.as_ref().unwrap(), sc.idx_k.ptr, comp_lat_count)?;
                        gpu.launch(fm.rmsnorm_rows, (comp_lat_count as u32, 1, 1), 256, 0, &[
                            Arg::P(sc.idx_k.ptr), Arg::P(lw.idx_k_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.idx_k.ptr),
                            Arg::I(comp_lat_count as i32), Arg::I(c.idx_dim as i32), Arg::F(c.eps), Arg::I(0),
                        ])?;
                        for k_i in 0..comp_lat_count {
                            let base_pos = if ratio == 1 { pos0 + k_i } else { (states[0].layers[l].idx_k_len + k_i) * 2 };
                            gpu.launch(fm.rope_batch, (((rd / 2) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                Arg::P(sc.idx_k.ptr + (k_i * c.idx_dim * 4) as u64), Arg::P(sc.comp_rope_freqs.ptr),
                                Arg::I(1), Arg::I(1), Arg::I(c.idx_dim as i32), Arg::I(rd as i32), Arg::I(base_pos as i32), Arg::I(0),
                            ])?;
                        }
                        gpu.launch(fm.fake_fp4_rows, ((comp_lat_count * c.idx_dim / 32) as u32, 1, 1), 32, 0, &[
                            Arg::P(sc.idx_k.ptr), Arg::I((comp_lat_count * c.idx_dim) as i32), Arg::I(32), Arg::I(0),
                        ])?;
                        let off = states[0].layers[l].idx_k_len;
                        gpu.dtod(states[0].layers[l].idx_k.as_ref().unwrap().ptr + (off * c.idx_dim * 4) as u64, sc.idx_k.ptr, comp_lat_count * c.idx_dim * 4)?;
                        states[0].layers[l].idx_k_len += comp_lat_count;
                        states[0].idxk_src = l;
                    }
                    for k_i in 0..comp_lat_count {
                        let base_pos = if ratio == 1 { pos0 + k_i } else { (states[0].layers[l].comp_len + k_i) * 2 };
                        gpu.launch(fm.rope_batch, (((rd / 2) as u32).div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(sc.comp_lat.ptr + (k_i * hd * 4) as u64), Arg::P(sc.comp_rope_freqs.ptr),
                            Arg::I(1), Arg::I(1), Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(base_pos as i32), Arg::I(0),
                        ])?;
                    }
                    gpu.launch(fm.fake_fp4_rows, ((comp_lat_count * hd / 16) as u32, 1, 1), 16, 0, &[
                        Arg::P(sc.comp_lat.ptr), Arg::I((comp_lat_count * hd) as i32), Arg::I(16), Arg::I(1),
                    ])?;
                    let off = states[0].layers[l].comp_len;
                    launch_f32_to_f16(gpu, fm, sc.comp_lat.ptr, states[0].layers[l].comp_kv.as_ref().unwrap().ptr + (off * hd * 2) as u64, comp_lat_count * hd)?;
                    states[0].layers[l].comp_len += comp_lat_count;
                }
            } else {
                for si in 0..m {
                    states[si].comp_src = l;
                    if lw.is_idx_src {
                        states[si].idxk_src = l;
                    }
                }
                if comp_lat_count == m {
                    if lw.is_idx_src {
                        gemm_f32_via_f16(gpu, fm, sc, sc.comp_lat.ptr, lw.idx_wk.as_ref().unwrap(), sc.idx_k.ptr, m)?;
                        gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
                            Arg::P(sc.idx_k.ptr), Arg::P(lw.idx_k_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.idx_k.ptr),
                            Arg::I(m as i32), Arg::I(c.idx_dim as i32), Arg::F(c.eps), Arg::I(0),
                        ])?;
                        let base_pos = pos0 + 1 - ratio;
                        for si in 0..m {
                            gpu.launch(fm.rope_batch, (((rd / 2) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                Arg::P(sc.idx_k.ptr + (si * c.idx_dim * 4) as u64), Arg::P(sc.comp_rope_freqs.ptr),
                                Arg::I(1), Arg::I(1), Arg::I(c.idx_dim as i32), Arg::I(rd as i32), Arg::I(base_pos as i32), Arg::I(0),
                            ])?;
                        }
                        gpu.launch(fm.fake_fp4_rows, ((m * c.idx_dim / 32) as u32, 1, 1), 32, 0, &[
                            Arg::P(sc.idx_k.ptr), Arg::I((m * c.idx_dim) as i32), Arg::I(32), Arg::I(0),
                        ])?;
                        for si in 0..m {
                            let off = states[si].layers[l].idx_k_len;
                            gpu.dtod(states[si].layers[l].idx_k.as_ref().unwrap().ptr + (off * c.idx_dim * 4) as u64, sc.idx_k.ptr + (si * c.idx_dim * 4) as u64, c.idx_dim * 4)?;
                            states[si].layers[l].idx_k_len += 1;
                            states[si].idxk_src = l;
                        }
                    }
                    let base_pos = pos0 + 1 - ratio;
                    for si in 0..m {
                        gpu.launch(fm.rope_batch, (((rd / 2) as u32).div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(sc.comp_lat.ptr + (si * hd * 4) as u64), Arg::P(sc.comp_rope_freqs.ptr),
                            Arg::I(1), Arg::I(1), Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(base_pos as i32), Arg::I(0),
                        ])?;
                    }
                    gpu.launch(fm.fake_fp4_rows, ((m * hd / 16) as u32, 1, 1), 16, 0, &[
                        Arg::P(sc.comp_lat.ptr), Arg::I((m * hd) as i32), Arg::I(16), Arg::I(1),
                    ])?;
                    for si in 0..m {
                        let off = states[si].layers[l].comp_len;
                        launch_f32_to_f16(gpu, fm, sc.comp_lat.ptr + (si * hd * 4) as u64, states[si].layers[l].comp_kv.as_ref().unwrap().ptr + (off * hd * 2) as u64, hd)?;
                        states[si].layers[l].comp_len += 1;
                    }
                }
            }
        }

        // Indexer top-k selection (on index_source layers when comp_len > 0)
        // For speed + exactness: when comp_len <= idx_topk, every entry is kept trivially!
        let mut active_comp_len = 0usize;
        let mut topk_host_k = 0usize;
        if lw.ratio > 0 && is_multi_verify {
            let max_cl = (0..b_streams).map(|si| states[si].layers[states[si].comp_src].comp_len).max().unwrap_or(0);
            active_comp_len = max_cl;
            if max_cl > 0 {
                topk_host_k = max_cl.min(c.idx_topk);
                if lw.is_idx_src {
                    if max_cl <= c.idx_topk {
                        let mut tk = vec![-1i32; m * topk_host_k];
                        for si in 0..b_streams {
                            let cl_s = states[si].layers[states[si].comp_src].comp_len;
                            let p0s = states[si].pos;
                            for r in 0..k_tok {
                                let row = si * k_tok + r;
                                let end_r = ((p0s + r + 1) / lw.ratio).min(cl_s);
                                for ki in 0..end_r {
                                    tk[row * topk_host_k + ki] = ki as i32;
                                }
                            }
                        }
                        gpu.htod_sync(sc.topk_i32.ptr, &tk)?;
                    } else {
                        gemm_f32_via_f16(gpu, fm, sc, sc.qr.ptr, lw.idx_wq_b.as_ref().unwrap(), sc.idx_q.ptr, m)?;
                        for si in 0..b_streams {
                            gpu.launch(fm.rope_batch, (((k_tok * c.idx_heads * (rd / 2)) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                Arg::P(sc.idx_q.ptr + (si * k_tok * c.idx_heads * c.idx_dim * 4) as u64), Arg::P(sc.comp_rope_freqs.ptr),
                                Arg::I(k_tok as i32), Arg::I(c.idx_heads as i32), Arg::I(c.idx_dim as i32), Arg::I(rd as i32), Arg::I(states[si].pos as i32), Arg::I(0),
                            ])?;
                        }
                        gpu.launch(fm.fake_fp4_rows, ((m * c.idx_heads * c.idx_dim / 32) as u32, 1, 1), 32, 0, &[
                            Arg::P(sc.idx_q.ptr), Arg::I((m * c.idx_heads * c.idx_dim) as i32), Arg::I(32), Arg::I(0),
                        ])?;
                        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, lw.idx_weights_proj.as_ref().unwrap(), sc.idx_wts.ptr, m)?;
                        let wscale = (c.idx_dim as f32).powf(-0.5) * (c.idx_heads as f32).powf(-0.5);
                        let mut tk = vec![-1i32; m * topk_host_k];
                        let is_cand_l = lw.is_cand_src;
                        let bs = c.cand_block;
                        let cblocks = c.cand_blocks;
                        for si in 0..b_streams {
                            let cl_s = states[si].layers[states[si].comp_src].comp_len;
                            if cl_s == 0 { continue; }
                            let p0s = states[si].pos;
                            let src_idx_l = states[si].idxk_src;
                            let kc_ptr = states[si].layers[src_idx_l].idx_k.as_ref().unwrap().ptr;
                            gpu.launch(
                                fm.indexer_score_f32,
                                ((cl_s as u32).div_ceil(4), k_tok as u32, 1),
                                128,
                                0,
                                &[
                                    Arg::P(sc.idx_q.ptr + (si * k_tok * c.idx_heads * c.idx_dim * 4) as u64),
                                    Arg::P(kc_ptr),
                                    Arg::P(sc.idx_wts.ptr + (si * k_tok * c.idx_heads * 4) as u64),
                                    Arg::P(sc.idx_scores.ptr),
                                    Arg::I(k_tok as i32), Arg::I(cl_s as i32), Arg::I(c.idx_heads as i32), Arg::I(c.idx_dim as i32), Arg::F(wscale),
                                ],
                            )?;
                            let mut scores_h = vec![0.0f32; k_tok * cl_s];
                            gpu.dtoh(&mut scores_h, sc.idx_scores.ptr)?;
                            gpu.sync()?;
                            for r in 0..k_tok {
                                let row = si * k_tok + r;
                                let end_r = ((p0s + r + 1) / lw.ratio).min(cl_s);
                                if end_r == 0 { continue; }
                                let sr = &scores_h[r * cl_s..r * cl_s + end_r];
                                let mut order: Vec<usize> = (0..end_r).collect();
                                if is_cand_l && end_r > cblocks * bs {
                                    let nb = end_r.div_ceil(bs);
                                    let mut bsc: Vec<(f32, usize)> = (0..nb)
                                        .map(|b| (sr[b * bs..((b + 1) * bs).min(end_r)].iter().cloned().fold(f32::NEG_INFINITY, f32::max), b))
                                        .collect();
                                    let last_b = (end_r - 1) / bs;
                                    bsc[last_b].0 = f32::INFINITY;
                                    bsc.select_nth_unstable_by(cblocks, |a, b| b.0.partial_cmp(&a.0).unwrap());
                                    let mut keep = vec![false; end_r];
                                    for &(_, b) in &bsc[..cblocks] {
                                        for i in b * bs..((b + 1) * bs).min(end_r) {
                                            keep[i] = true;
                                        }
                                    }
                                    order.retain(|&i| keep[i]);
                                }
                                let take_k = topk_host_k.min(order.len());
                                if order.len() > take_k {
                                    order.select_nth_unstable_by(take_k, |&a, &b| sr[b].partial_cmp(&sr[a]).unwrap());
                                    order.truncate(take_k);
                                }
                                order.sort_unstable();
                                for (ki, &idx) in order.iter().enumerate() {
                                    tk[row * topk_host_k + ki] = idx as i32;
                                }
                            }
                        }
                        gpu.htod_sync(sc.topk_i32.ptr, &tk)?;
                    }
                }
            }
        } else if lw.ratio > 0 {
            let cs = states[0].comp_src;
            active_comp_len = states[0].layers[cs].comp_len;
            if active_comp_len > 0 {
                if lw.is_idx_src {
                    topk_host_k = active_comp_len.min(c.idx_topk);
                    if active_comp_len <= c.idx_topk {
                        let mut tk = vec![-1i32; m * topk_host_k];
                        for r in 0..m {
                            let end_r = if same_stream_seq { ((pos0 + r + 1) / lw.ratio).min(active_comp_len) } else { active_comp_len };
                            for ki in 0..end_r {
                                tk[r * topk_host_k + ki] = ki as i32;
                            }
                        }
                        gpu.htod_sync(sc.topk_i32.ptr, &tk)?;
                    } else {
                        // Compute indexer q, weights on GPU, score on GPU
                        gemm_f32_via_f16(gpu, fm, sc, sc.qr.ptr, lw.idx_wq_b.as_ref().unwrap(), sc.idx_q.ptr, m)?;
                        if same_stream_seq {
                            gpu.launch(fm.rope_batch, (((m * c.idx_heads * (rd / 2)) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                Arg::P(sc.idx_q.ptr), Arg::P(sc.comp_rope_freqs.ptr),
                                Arg::I(m as i32), Arg::I(c.idx_heads as i32), Arg::I(c.idx_dim as i32), Arg::I(rd as i32), Arg::I(pos0 as i32), Arg::I(0),
                            ])?;
                        } else {
                            for si in 0..m {
                                gpu.launch(fm.rope_batch, (((c.idx_heads * (rd / 2)) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                    Arg::P(sc.idx_q.ptr + (si * c.idx_heads * c.idx_dim * 4) as u64), Arg::P(sc.comp_rope_freqs.ptr),
                                    Arg::I(1), Arg::I(c.idx_heads as i32), Arg::I(c.idx_dim as i32), Arg::I(rd as i32), Arg::I(pos0 as i32), Arg::I(0),
                                ])?;
                            }
                        }
                        gpu.launch(fm.fake_fp4_rows, ((m * c.idx_heads * c.idx_dim / 32) as u32, 1, 1), 32, 0, &[
                            Arg::P(sc.idx_q.ptr), Arg::I((m * c.idx_heads * c.idx_dim) as i32), Arg::I(32), Arg::I(0),
                        ])?;
                        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, lw.idx_weights_proj.as_ref().unwrap(), sc.idx_wts.ptr, m)?;
                        let wscale = (c.idx_dim as f32).powf(-0.5) * (c.idx_heads as f32).powf(-0.5);
                        let src_idx_l = states[0].idxk_src;
                        // Ensure idx_k lives on the same GPU (note L20 is kv_src on GPU1; L2,8,14 on GPU0)
                        let kc_ptr = states[0].layers[src_idx_l].idx_k.as_ref().unwrap().ptr;
                        gpu.launch(
                            fm.indexer_score_f32,
                            ((active_comp_len as u32).div_ceil(4), m as u32, 1),
                            128,
                            0,
                            &[
                                Arg::P(sc.idx_q.ptr), Arg::P(kc_ptr), Arg::P(sc.idx_wts.ptr), Arg::P(sc.idx_scores.ptr),
                                Arg::I(m as i32), Arg::I(active_comp_len as i32), Arg::I(c.idx_heads as i32), Arg::I(c.idx_dim as i32), Arg::F(wscale),
                            ],
                        )?;
                        let mut scores_h = vec![0.0f32; m * active_comp_len];
                        gpu.dtoh(&mut scores_h, sc.idx_scores.ptr)?;
                        gpu.sync()?;
                        let mut tk = vec![-1i32; m * topk_host_k];
                        let is_cand_l = lw.is_cand_src;
                        let bs = c.cand_block;
                        let cblocks = c.cand_blocks;
                        for r in 0..m {
                            let end_r = if same_stream_seq { ((pos0 + r + 1) / lw.ratio).min(active_comp_len) } else { active_comp_len };
                            if end_r == 0 {
                                continue;
                            }
                            let sr = &scores_h[r * active_comp_len..r * active_comp_len + end_r];
                            let mut order: Vec<usize> = (0..end_r).collect();
                            if is_cand_l && end_r > cblocks * bs {
                                let nb = end_r.div_ceil(bs);
                                let mut bsc: Vec<(f32, usize)> = (0..nb)
                                    .map(|b| (sr[b * bs..((b + 1) * bs).min(end_r)].iter().cloned().fold(f32::NEG_INFINITY, f32::max), b))
                                    .collect();
                                let last_b = (end_r - 1) / bs;
                                bsc[last_b].0 = f32::INFINITY;
                                bsc.select_nth_unstable_by(cblocks, |a, b| b.0.partial_cmp(&a.0).unwrap());
                                let mut keep = vec![false; end_r];
                                for &(_, b) in &bsc[..cblocks] {
                                    for i in b * bs..((b + 1) * bs).min(end_r) {
                                        keep[i] = true;
                                    }
                                }
                                order.retain(|&i| keep[i]);
                            }
                            let take_k = topk_host_k.min(order.len());
                            if order.len() > take_k {
                                order.select_nth_unstable_by(take_k, |&a, &b| sr[b].partial_cmp(&sr[a]).unwrap());
                                order.truncate(take_k);
                            }
                            order.sort_unstable();
                            for (ki, &idx) in order.iter().enumerate() {
                                tk[r * topk_host_k + ki] = idx as i32;
                            }
                        }
                        gpu.htod_sync(sc.topk_i32.ptr, &tk)?;
                    }
                } else {
                    topk_host_k = active_comp_len.min(c.idx_topk);
                }
            }
        }

        // Opt-in tap capture of causal indexer top-k before the next is_idx_src layer overwrites sc.topk_i32.
        if let Some(ref mut tc) = taps {
            if lw.is_idx_src && topk_host_k > 0 && tc.topk_layers.contains(&l) {
                let mut tk_cap = vec![-1i32; m * topk_host_k];
                gpu.dtoh(&mut tk_cap, sc.topk_i32.ptr)?;
                gpu.sync()?;
                tc.topk.insert(l, (topk_host_k, tk_cap));
            }
        }

        // Launch shared-KV 2-heads-per-warp sparse attention kernel on GPU
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let nh_pairs = (nh + 1) / 2;
        if is_multi_verify {
            for si in 0..b_streams {
                let cs = states[si].comp_src;
                let cl_s = if topk_host_k > 0 { states[si].layers[cs].comp_len } else { 0 };
                let comp_ptr = if topk_host_k > 0 && cl_s > 0 { states[si].layers[cs].comp_kv.as_ref().unwrap().ptr } else { 0u64 };
                let tk_ptr = if topk_host_k > 0 { sc.topk_i32.ptr + (si * k_tok * topk_host_k * 4) as u64 } else { 0u64 };
                let q_ptr = sc.q.ptr + (si * k_tok * nh * hd * 4) as u64;
                let o_ptr = sc.o.ptr + (si * k_tok * nh * hd * 4) as u64;
                let p0s = states[si].pos;
                if k_tok <= 8 && nh % 2 == 0 && hd == 512 {
                    gpu.launch(
                        fm.attn_verify_mh2_h2,
                        ((nh / 2) as u32, k_tok as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(q_ptr),
                            Arg::P(states[si].layers[l].win_kv.ptr),
                            Arg::I(WIN_CAP as i32),
                            Arg::P(comp_ptr),
                            Arg::I(cl_s as i32),
                            Arg::P(tk_ptr),
                            Arg::I(topk_host_k as i32),
                            Arg::P(lw.attn_sink_f32.ptr),
                            Arg::P(o_ptr),
                            Arg::I(nh as i32),
                            Arg::I(hd as i32),
                            Arg::I(p0s as i32),
                            Arg::I(c.window as i32),
                            Arg::F(attn_scale),
                        ],
                    )?;
                } else {
                    gpu.launch(
                        fm.attn_batch_f32,
                        (((k_tok * nh_pairs) as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(q_ptr),
                            Arg::P(states[si].layers[l].win_kv.ptr),
                            Arg::I(WIN_CAP as i32),
                            Arg::P(comp_ptr),
                            Arg::I(cl_s as i32),
                            Arg::P(tk_ptr),
                            Arg::I(topk_host_k as i32),
                            Arg::P(lw.attn_sink_f32.ptr),
                            Arg::P(o_ptr),
                            Arg::I(k_tok as i32),
                            Arg::I(nh as i32),
                            Arg::I(hd as i32),
                            Arg::I(p0s as i32),
                            Arg::I(c.window as i32),
                            Arg::F(attn_scale),
                        ],
                    )?;
                }
            }
        } else if same_stream_seq {
            let cs = states[0].comp_src;
            let comp_ptr = if topk_host_k > 0 { states[0].layers[cs].comp_kv.as_ref().unwrap().ptr } else { 0u64 };
            let tk_ptr = if topk_host_k > 0 { sc.topk_i32.ptr } else { 0u64 };
            if m <= 8 && nh % 2 == 0 && hd == 512 {
                // Fast causal verify attention: 2-heads/block __hfma2 FP16 QK-dot + FP32 softmax/PV!
                gpu.launch(
                    fm.attn_verify_mh2_h2,
                    ((nh / 2) as u32, m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.q.ptr),
                        Arg::P(states[0].layers[l].win_kv.ptr),
                        Arg::I(WIN_CAP as i32),
                        Arg::P(comp_ptr),
                        Arg::I(active_comp_len as i32),
                        Arg::P(tk_ptr),
                        Arg::I(topk_host_k as i32),
                        Arg::P(lw.attn_sink_f32.ptr),
                        Arg::P(sc.o.ptr),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(pos0 as i32),
                        Arg::I(c.window as i32),
                        Arg::F(attn_scale),
                    ],
                )?;
            } else {
                gpu.launch(
                    fm.attn_batch_f32,
                    (((m * nh_pairs) as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.q.ptr),
                        Arg::P(states[0].layers[l].win_kv.ptr),
                        Arg::I(WIN_CAP as i32),
                        Arg::P(comp_ptr),
                        Arg::I(active_comp_len as i32),
                        Arg::P(tk_ptr),
                        Arg::I(topk_host_k as i32),
                        Arg::P(lw.attn_sink_f32.ptr),
                        Arg::P(sc.o.ptr),
                        Arg::I(m as i32),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(pos0 as i32),
                        Arg::I(c.window as i32),
                        Arg::F(attn_scale),
                    ],
                )?;
            }
        } else if m >= 2 && m <= 8 {
            // opt26: Batched B-stream decode attention in 1 launch (grid=(nh, B) -> 512 blocks on 68 SMs!)
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct AttnBatchArgs {
                win_kv: [u64; 8],
                comp_kv: [u64; 8],
            }
            let mut aa = AttnBatchArgs { win_kv: [0; 8], comp_kv: [0; 8] };
            for si in 0..m {
                aa.win_kv[si] = states[si].layers[l].win_kv.ptr;
                if topk_host_k > 0 {
                    let cs = states[si].comp_src;
                    aa.comp_kv[si] = states[si].layers[cs].comp_kv.as_ref().unwrap().ptr;
                }
            }
            let tk_ptr = if topk_host_k > 0 { sc.topk_i32.ptr } else { 0u64 };
            static ATTN_MH: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let attn_mh = *ATTN_MH.get_or_init(|| {
                std::env::var("FITQ2_ATTN_MH").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0)
            });
            let eff_mh = if attn_mh == 0 { if m <= 4 { 22 } else { 42 } } else { attn_mh };
            if eff_mh == 22 && nh % 2 == 0 && hd == 512 {
                // opt34: 2-heads/block __hfma2 FP16 QK-dot + FP32 softmax/PV (256 blocks = 3.76/SM, zero s_q SMEM!)
                gpu.launch(
                    fm.attn_m1_batch_mh2_h2,
                    ((nh / 2) as u32, m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.q.ptr),
                        Arg::Raw(&aa as *const AttnBatchArgs as usize),
                        Arg::I(WIN_CAP as i32),
                        Arg::I(active_comp_len as i32),
                        Arg::P(tk_ptr),
                        Arg::I(topk_host_k as i32),
                        Arg::P(lw.attn_sink_f32.ptr),
                        Arg::P(sc.o.ptr),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(pos0 as i32),
                        Arg::I(c.window as i32),
                        Arg::F(attn_scale),
                    ],
                )?;
            } else if eff_mh == 42 && nh % 4 == 0 && hd == 512 {
                // opt33: 4-heads/block __hfma2 FP16 QK-dot + FP32 softmax/PV (2.68x faster on sm_75!)
                gpu.launch(
                    fm.attn_m1_batch_mh4_h2,
                    ((nh / 4) as u32, m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.q.ptr),
                        Arg::Raw(&aa as *const AttnBatchArgs as usize),
                        Arg::I(WIN_CAP as i32),
                        Arg::I(active_comp_len as i32),
                        Arg::P(tk_ptr),
                        Arg::I(topk_host_k as i32),
                        Arg::P(lw.attn_sink_f32.ptr),
                        Arg::P(sc.o.ptr),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(pos0 as i32),
                        Arg::I(c.window as i32),
                        Arg::F(attn_scale),
                    ],
                )?;
            } else if eff_mh == 2 && nh % 2 == 0 && hd <= 512 {
                gpu.launch(
                    fm.attn_m1_batch_mh2_f32,
                    ((nh / 2) as u32, m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.q.ptr),
                        Arg::Raw(&aa as *const AttnBatchArgs as usize),
                        Arg::I(WIN_CAP as i32),
                        Arg::I(active_comp_len as i32),
                        Arg::P(tk_ptr),
                        Arg::I(topk_host_k as i32),
                        Arg::P(lw.attn_sink_f32.ptr),
                        Arg::P(sc.o.ptr),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(pos0 as i32),
                        Arg::I(c.window as i32),
                        Arg::F(attn_scale),
                    ],
                )?;
            } else if eff_mh == 4 && nh % 4 == 0 && hd <= 512 {
                gpu.launch(
                    fm.attn_m1_batch_mh4_f32,
                    ((nh / 4) as u32, m as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.q.ptr),
                        Arg::Raw(&aa as *const AttnBatchArgs as usize),
                        Arg::I(WIN_CAP as i32),
                        Arg::I(active_comp_len as i32),
                        Arg::P(tk_ptr),
                        Arg::I(topk_host_k as i32),
                        Arg::P(lw.attn_sink_f32.ptr),
                        Arg::P(sc.o.ptr),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(pos0 as i32),
                        Arg::I(c.window as i32),
                        Arg::F(attn_scale),
                    ],
                )?;
            } else {
                gpu.launch(
                    fm.attn_m1_batch_f32,
                    (nh as u32, m as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.q.ptr),
                        Arg::Raw(&aa as *const AttnBatchArgs as usize),
                        Arg::I(WIN_CAP as i32),
                        Arg::I(active_comp_len as i32),
                        Arg::P(tk_ptr),
                        Arg::I(topk_host_k as i32),
                        Arg::P(lw.attn_sink_f32.ptr),
                        Arg::P(sc.o.ptr),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(pos0 as i32),
                        Arg::I(c.window as i32),
                        Arg::F(attn_scale),
                    ],
                )?;
            }
        } else {
            for si in 0..m {
                let cs = states[si].comp_src;
                let comp_ptr = if topk_host_k > 0 { states[si].layers[cs].comp_kv.as_ref().unwrap().ptr } else { 0u64 };
                let tk_ptr = if topk_host_k > 0 { sc.topk_i32.ptr + (si * topk_host_k * 4) as u64 } else { 0u64 };
                gpu.launch(
                    fm.attn_m1_f32,
                    (nh as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.q.ptr + (si * nh * hd * 4) as u64),
                        Arg::P(states[si].layers[l].win_kv.ptr),
                        Arg::I(WIN_CAP as i32),
                        Arg::P(comp_ptr),
                        Arg::I(active_comp_len as i32),
                        Arg::P(tk_ptr),
                        Arg::I(topk_host_k as i32),
                        Arg::P(lw.attn_sink_f32.ptr),
                        Arg::P(sc.o.ptr + (si * nh * hd * 4) as u64),
                        Arg::I(nh as i32),
                        Arg::I(hd as i32),
                        Arg::I(pos0 as i32),
                        Arg::I(c.window as i32),
                        Arg::F(attn_scale),
                    ],
                )?;
            }
        }
        // Inverse RoPE on o (opt30: single rope_batch_pos0 launch for B=2..8 decode!)
        if is_multi_verify {
            let sq_pairs = k_tok * nh * (rd / 2);
            for si in 0..b_streams {
                gpu.launch(
                    fm.rope_batch,
                    ((sq_pairs as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.o.ptr + (si * k_tok * nh * hd * 4) as u64), Arg::P(freqs_ptr),
                        Arg::I(k_tok as i32), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(rd as i32),
                        Arg::I(states[si].pos as i32), Arg::I(1),
                    ],
                )?;
            }
        } else {
        gpu.launch(
            if same_stream_seq { fm.rope_batch } else { fm.rope_batch_pos0 },
            ((q_pairs as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(sc.o.ptr), Arg::P(freqs_ptr), Arg::I(m as i32), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(pos0 as i32), Arg::I(1),
            ],
        )?;
        }
        if !same_stream_seq && std::env::var("FITQ2_PROF").ok().as_deref() == Some("1") { gpu.sync()?; }
        st_local.attn_us += t_a.elapsed().as_micros();

        // --- 5-7a. Static-shape Span B (wo_a -> wo_b -> hc_post -> hc_mixes -> hc_pre -> ffn_norm -> gate_w) ---
        // Captured as a single reusable CUDA Graph per (layer, m) for decode (m <= 8), replacing ~26 launches with 1!
        let t_d2 = Instant::now();
        let prof_b = std::env::var("FITQ2_PROF").ok().as_deref() == Some("1");
        let wob_inp = lw.wo_b.inp;
        let can_graph_b = m <= 8 && !prof_b && wob_inp == c.o_groups * c.o_lora && ((nh * hd / c.o_groups) & 127) == 0;
        let run_span_b = || -> Result<()> {
            gpu.launch(fm.fake_fp8_rows, (((m * nh * hd / 32) as u32).div_ceil(4), 1, 1), 128, 0, &[
                Arg::P(sc.o.ptr), Arg::I((m * nh * hd) as i32),
            ])?;
            let gsz = nh * hd / c.o_groups;
            if m <= 8 && (gsz & 127) == 0 {
                let n_g = gsz / 128;
                let full_o = nh * hd;
                let full_r = c.o_groups * c.o_lora;
                // opt28+29: 1 quant_x_i8 over full_o + 1 batched wo_a launch over all <=8 groups (-560 launches/step!)
                let full_ng = full_o / 128;
                gpu.launch(
                    fm.quant_x_i8,
                    (full_ng as u32, m as u32, 1),
                    32,
                    0,
                    &[Arg::P(sc.o.ptr), Arg::P(sc.x_i8.ptr), Arg::P(sc.x_i8_scale.ptr), Arg::I(full_o as i32), Arg::I(full_ng as i32), Arg::I(full_o as i32)],
                )?;
                if c.o_groups <= 8 {
                    #[repr(C)]
                    #[derive(Clone, Copy)]
                    struct WoAGroupArgs {
                        w: [u64; 8],
                        ws: [u64; 8],
                    }
                    let mut wa_args = WoAGroupArgs { w: [0; 8], ws: [0; 8] };
                    for gi in 0..c.o_groups {
                        let wa = &lw.wo_a_groups[gi];
                        wa_args.w[gi] = wa.buf.ptr;
                        wa_args.ws[gi] = wa.scale.ptr;
                    }
                    let (wo_k, wo_blk) = if m == 8 { (fm.gemv_i8_dp4a_wo_a_batch, 64u32) } else { (fm.gemv_i8_dp4a_wo_a_batch_4, 128u32) };
                    gpu.launch(
                        wo_k,
                        ((c.o_lora as u32).div_ceil(16), c.o_groups as u32, 1),
                        wo_blk,
                        0,
                        &[
                            Arg::Raw(&wa_args as *const WoAGroupArgs as usize),
                            Arg::P(sc.x_i8.ptr),
                            Arg::P(sc.x_i8_scale.ptr),
                            Arg::P(sc.r.ptr),
                            Arg::I(c.o_lora as i32),
                            Arg::I(gsz as i32),
                            Arg::I(m as i32),
                            Arg::I(n_g as i32),
                            Arg::I(full_r as i32),
                            Arg::I(full_o as i32),
                            Arg::I(full_ng as i32),
                        ],
                    )?;
                } else {
                    for gi in 0..c.o_groups {
                        let wa = &lw.wo_a_groups[gi];
                        let xq = sc.x_i8.ptr + (gi * gsz) as u64;
                        let xs = sc.x_i8_scale.ptr + (gi * n_g * 4) as u64;
                        let yr = sc.r.ptr + (gi * c.o_lora * 4) as u64;
                        gpu.launch(
                            fm.gemv_i8_dp4a_1r_xstr,
                            (c.o_lora as u32, 1, 1),
                            32,
                            0,
                            &[
                                Arg::P(wa.buf.ptr), Arg::P(wa.scale.ptr),
                                Arg::P(xq), Arg::P(xs),
                                Arg::P(yr),
                                Arg::I(c.o_lora as i32), Arg::I(gsz as i32), Arg::I(m as i32), Arg::I(n_g as i32), Arg::I(full_r as i32),
                                Arg::I(full_o as i32), Arg::I(full_ng as i32),
                            ],
                        )?;
                    }
                }
            } else {
                let full_o = nh * hd;
                let full_r = c.o_groups * c.o_lora;
                let ext_tot = (m * gsz) as u32;
                let ins_tot = (m * c.o_lora) as u32;
                for gi in 0..c.o_groups {
                    let wa = &lw.wo_a_groups[gi];
                    gpu.launch(
                        fm.extract_group_f16,
                        (ext_tot.div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sc.o.ptr), Arg::P(sc.x_f16.ptr), Arg::I(m as i32),
                            Arg::I(full_o as i32), Arg::I((gi * gsz) as i32), Arg::I(gsz as i32),
                        ],
                    )?;
                    let deq_gx = if (wa.inp & 15) == 0 && (wa.gs & 15) == 0 {
                        ((wa.inp >> 4) as u32).div_ceil(256)
                    } else {
                        (wa.inp as u32).div_ceil(256)
                    };
                    gpu.launch(fm.deq_i8_f16, (deq_gx, wa.out as u32, 1), 256, 0, &[
                        Arg::P(wa.buf.ptr), Arg::P(wa.scale.ptr), Arg::P(sc.dense_w_f16.ptr),
                        Arg::I(wa.out as i32), Arg::I(wa.inp as i32),
                        Arg::I(wa.gs as i32), Arg::I(wa.n_groups as i32),
                    ])?;
                    gpu.gemm_f16(sc.x_f16.ptr, sc.dense_w_f16.ptr, sc.sh_g.ptr, m, gsz, c.o_lora, c.o_lora)?;
                    gpu.launch(
                        fm.insert_group_f32,
                        (ins_tot.div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sc.sh_g.ptr), Arg::P(sc.r.ptr), Arg::I(m as i32),
                            Arg::I(full_r as i32), Arg::I((gi * c.o_lora) as i32), Arg::I(c.o_lora as i32),
                        ],
                    )?;
                }
            }
            let r_tot = m * c.o_groups * c.o_lora;
            gpu.launch(fm.round_bf16, ((r_tot as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(sc.r.ptr), Arg::I(r_tot as i32),
            ])?;
            if wob_inp == c.o_groups * c.o_lora {
                gemm_f32_via_f16(gpu, fm, sc, sc.r.ptr, &lw.wo_b, sc.attn_out.ptr, m)?;
            } else {
                let mut r_h = vec![0.0f32; r_tot];
                gpu.dtoh(&mut r_h, sc.r.ptr)?;
                gpu.sync()?;
                let mut r_trim = vec![0.0f32; m * wob_inp];
                for row in 0..m {
                    r_trim[row * wob_inp..(row + 1) * wob_inp].copy_from_slice(&r_h[row * c.o_groups * c.o_lora..row * c.o_groups * c.o_lora + wob_inp]);
                }
                gpu.htod_sync(sc.x_f32.ptr, &r_trim)?;
                gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.wo_b, sc.attn_out.ptr, m)?;
            }
            gpu.launch(
                fm.hc_post, ((d as u32).div_ceil(256), m as u32, 1), 256, 0,
                &[Arg::P(sc.h_buf.ptr), Arg::P(sc.attn_out.ptr), Arg::P(sc.hc_mix_a.ptr), Arg::I(d as i32)],
            )?;
            gpu.launch(
                if m > 32 { fm.hc_mixes_p1_sh24 } else { fm.hc_mixes_p1_sh6 },
                (if m > 32 { 1 } else { 4 }, m as u32, 1), 256, 0,
                &[Arg::P(lw.hc_ffn_fn_gpu.ptr), Arg::P(sc.h_buf.ptr), Arg::P(sc.hc_mix_f.ptr), Arg::I((hc * d) as i32), Arg::F(c.eps)],
            )?;
            gpu.launch(
                fm.hc_mixes_p2, (m as u32, 1, 1), 32, 0,
                &[Arg::P(lw.hc_ffn_scale_gpu.ptr), Arg::P(lw.hc_ffn_base_gpu.ptr), Arg::P(sc.hc_mix_f.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32)],
            )?;
            gpu.launch(
                fm.hc_pre, ((d as u32).div_ceil(256), m as u32, 1), 256, 0,
                &[Arg::P(sc.h_buf.ptr), Arg::P(sc.hc_mix_a.ptr), Arg::I(0), Arg::P(sc.x_f32.ptr), Arg::I(d as i32)],
            )?;
            gpu.launch(
                fm.rmsnorm_rows,
                (m as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(sc.x_f32.ptr), Arg::P(lw.ffn_norm_f32.ptr), Arg::P(sc.x_f32.ptr),
                    Arg::I(m as i32), Arg::I(d as i32), Arg::F(c.eps), Arg::I(1),
                ],
            )?;
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.gate_w, sc.gate_logits.ptr, m)?;
            Ok(())
        };
        if can_graph_b {
            let mut graphs = self.span_b_graphs.lock().unwrap();
            let g = if let Some(existing) = graphs.get(&(l, m)) {
                existing
            } else {
                let captured = gpu.capture_graph(run_span_b)?;
                graphs.entry((l, m)).or_insert(captured)
            };
            gpu.launch_graph(g)?;
        } else {
            run_span_b()?;
        }
        if prof_b { gpu.sync()?; }
        // Lazy x_norm_h download: only needed when a CPU expert misses (~8 layers/tok instead of all 40!)
        let mut g_logits_h = vec![0.0f32; m * c.n_experts];
        gpu.dtoh(&mut g_logits_h, sc.gate_logits.ptr)?;
        gpu.sync()?;
        // opt28: Launch Span C (shared expert, depends ONLY on x_f32!) IMMEDIATELY so CPU top-6 routing
        // & bucket building overlap 100% with sh_w1/sh_w3/sh_w2 on GPU!
        let run_span_c = || -> Result<()> {
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.sh_w1, sc.sh_g.ptr, m)?;
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.sh_w3, sc.sh_u.ptr, m)?;
            gpu.launch(
                fm.swiglu_sep,
                (((m * c.inter) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(sc.sh_g.ptr), Arg::P(sc.sh_u.ptr), Arg::P(sc.sh_mid.ptr), Arg::I((m * c.inter) as i32), Arg::F(c.swiglu_limit)],
            )?;
            gemm_f32_via_f16(gpu, fm, sc, sc.sh_mid.ptr, &lw.sh_w2, sc.sh_out.ptr, m)?;
            gpu.launch(fm.zero_f32, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(sc.moe_y.ptr), Arg::I((m * d) as i32)])?;
            Ok(())
        };
        if m <= 8 && !prof_b {
            let mut graphs = self.span_c_graphs.lock().unwrap();
            let g = if let Some(existing) = graphs.get(&(l, m)) {
                existing
            } else {
                let captured = gpu.capture_graph(run_span_c)?;
                graphs.entry((l, m)).or_insert(captured)
            };
            gpu.launch_graph(g)?;
        } else {
            run_span_c()?;
        }
        st_local.dense_us += t_d2.elapsed().as_micros();

        // --- 8. Top-6 routing (stack scan, zero Vec sort, zero HashMap!) overlapping Span C on GPU ---
        let tv_rt0 = if vprof { Some(Instant::now()) } else { None };
        let mut gpu_buckets: Vec<(usize, Vec<i32>, Vec<f32>)> = Vec::new();
        let mut cpu_buckets: Vec<(usize, Vec<(usize, f32)>)> = Vec::new();
        let mut seen: Vec<(usize, Vec<(usize, f32)>)> = Vec::with_capacity(m * c.top_k);
        let bias = &lw.gate_bias;
        for tok_i in 0..m {
            let lr = &g_logits_h[tok_i * c.n_experts..(tok_i + 1) * c.n_experts];
            let mut scores = [0.0f32; 384];
            if c.top_k == 6 {
                let mut best = [(f32::NEG_INFINITY, 0usize); 6];
                for e in 0..c.n_experts {
                    let sc_v = softplus(lr[e]).sqrt();
                    scores[e] = sc_v;
                    let key = sc_v + bias[e];
                    if key > best[5].0 {
                        best[5] = (key, e);
                        let mut j = 5;
                        while j > 0 && best[j].0 > best[j - 1].0 {
                            best.swap(j, j - 1);
                            j -= 1;
                        }
                    }
                }
                let wsum: f32 = best.iter().map(|&(_, e)| scores[e]).sum::<f32>().max(1e-12);
                for &(_, e) in &best {
                    let wt = scores[e] / wsum * c.route_scale;
                    if let Some((_, v)) = seen.iter_mut().find(|(id, _)| *id == e) {
                        v.push((tok_i, wt));
                    } else {
                        seen.push((e, vec![(tok_i, wt)]));
                    }
                }
            } else {
                let mut order: Vec<usize> = (0..c.n_experts).collect();
                for e in 0..c.n_experts { scores[e] = softplus(lr[e]).sqrt(); }
                order.sort_by(|&a, &b| (scores[b] + bias[b]).partial_cmp(&(scores[a] + bias[a])).unwrap_or(std::cmp::Ordering::Equal));
                let sel = &order[..c.top_k];
                let wsum: f32 = sel.iter().map(|&e| scores[e]).sum::<f32>().max(1e-12);
                for &e in sel {
                    let wt = scores[e] / wsum * c.route_scale;
                    if let Some((_, v)) = seen.iter_mut().find(|(id, _)| *id == e) {
                        v.push((tok_i, wt));
                    } else {
                        seen.push((e, vec![(tok_i, wt)]));
                    }
                }
            }
        }
        {
            let mut ec = self.expert_counts.lock().unwrap();
            for (e, items) in &seen {
                ec[l][*e] += items.len() as u64;
            }
        }
        for (e, items) in seen {
            match &lw.experts[e] {
                ExpertSlot::Gpu(_) => {
                    st_local.gpu_expert_hits += items.len() as u64;
                    let idxs: Vec<i32> = items.iter().map(|&(t, _)| t as i32).collect();
                    let wts: Vec<f32> = items.iter().map(|&(_, w)| w).collect();
                    gpu_buckets.push((e, idxs, wts));
                }
                ExpertSlot::Cpu(_) => {
                    st_local.cpu_expert_hits += items.len() as u64;
                    cpu_buckets.push((e, items));
                }
            }
        }
        if let Some(t0) = tv_rt0 {
            tv_route_us = t0.elapsed().as_micros();
        }
        if vprof {
            tv_gpu_exps = gpu_buckets.len();
            tv_misses = cpu_buckets.len();
        }

        // --- 9. OVERLAPPED GPU + CPU routed expert execution (zero thread spawn & zero D2H if 0 CPU misses!) ---
        let run_gpu_experts = |gpu_buckets: &[(usize, Vec<i32>, Vec<f32>)]| -> Result<u128> {
            let tg = Instant::now();
            if m == 1 && !gpu_buckets.is_empty() {
                // Prep had128 + quantize ONCE for all <=6 GPU experts + batch upload all weights in 1 htod_sync!
                let w_all: Vec<f32> = gpu_buckets.iter().map(|(_, _, wts)| wts[0]).collect();
                gpu.htod_sync(sc.exp_wts.ptr, &w_all)?;
                gpu.launch(
                    fm.had128_sign_pad,
                    ((d / 128) as u32, 1, 1),
                    32,
                    0,
                    &[
                        Arg::P(sc.x_f32.ptr),
                        Arg::P(lw.gu_sign_in_gpu.ptr),
                        Arg::P(sc.exp_rot.ptr),
                        Arg::I(1), Arg::I(d as i32), Arg::I(d as i32), Arg::I(1),
                    ],
                )?;
                gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_gu_ct.ptr), Arg::I(1)])?;
                gpu.launch(
                    fm.quantize,
                    ((d / 128) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.exp_rot.ptr),
                        Arg::P(sc.exp_gu_a32.ptr),
                        Arg::P(0),
                        Arg::P(sc.exp_gu_scales.ptr),
                        Arg::P(sc.exp_suma.ptr),
                        Arg::P(sc.exp_gu_ct.ptr),
                        Arg::I(d as i32), Arg::I(1),
                    ],
                )?;
                // opt16: If all <=6 GPU experts share the same code (fq1=2 or fq1p5=4), run ALL experts in 5 batched launches!
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct M1BatchArgs {
                    streams: [u64; 6],
                    srow: [u64; 6],
                    signs: [u64; 6],
                    unit: [f32; 6],
                    centre: [f32; 6],
                }
                let ne = gpu_buckets.len();
                let first_c = match &lw.experts[gpu_buckets[0].0] { ExpertSlot::Gpu(g) => (g.gu_code_idx, g.dn_code_idx), _ => (99, 99) };
                let can_batch = ne >= 2 && ne <= 6
                    && (first_c.0 == 2 || first_c.0 == 4)
                    && (first_c.1 == 2 || first_c.1 == 4)
                    && gpu_buckets.iter().all(|(e, _, _)| match &lw.experts[*e] {
                        ExpertSlot::Gpu(g) => g.gu_code_idx == first_c.0 && g.dn_code_idx == first_c.1,
                        _ => false,
                    });
                if can_batch {
                    let gu_n = 2 * c.inter;
                    let mut gu_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                    let mut dn_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                    let mut dn_out_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                    let mut any_gu_out = false;
                    for (bi, (e, _, _)) in gpu_buckets.iter().enumerate() {
                        if let ExpertSlot::Gpu(ge) = &lw.experts[*e] {
                            gu_args.streams[bi] = ge.gu_streams;
                            gu_args.srow[bi] = ge.gu_srow;
                            gu_args.signs[bi] = ge.gu_out_signs.unwrap_or(0);
                            if ge.gu_out_signs.is_some() { any_gu_out = true; }
                            gu_args.unit[bi] = ge.gu_unit;
                            gu_args.centre[bi] = ge.gu_desc.centre;
                            dn_args.streams[bi] = ge.dn_streams;
                            dn_args.srow[bi] = ge.dn_srow;
                            dn_args.signs[bi] = ge.dn_in_signs;
                            dn_args.unit[bi] = ge.dn_unit;
                            dn_args.centre[bi] = ge.dn_desc.centre;
                            dn_out_args.signs[bi] = ge.dn_out_signs.unwrap_or(0);
                        }
                    }
                    let gu_k = if first_c.0 == 2 { fm.m1_batch_fq1 } else { fm.m1_batch_fq1p5 };
                    let dn_k = if first_c.1 == 2 { fm.m1_batch_fq1 } else { fm.m1_batch_fq1p5 };
                    let (z, os_gu, os_dn) = (0usize, gu_n, d);
                    let (as_dn, ss_dn, cs_dn) = (DOWN_PAD_K / 4, DOWN_PAD_K / 128, 1usize);
                    // 1. ALL gate_up in 1 launch (grid = (gu_n/32, ne))
                    gpu.launch(gu_k, ((gu_n / 32) as u32, ne as u32, 1), 128, 0, &[
                        Arg::Raw(&gu_args as *const M1BatchArgs as usize),
                        Arg::P(sc.exp_gu_a32.ptr), Arg::P(sc.exp_gu_scales.ptr), Arg::P(sc.exp_gu_ct.ptr),
                        Arg::I(gu_n as i32), Arg::I(d as i32),
                        Arg::Raw(&z as *const usize as usize), Arg::Raw(&z as *const usize as usize), Arg::Raw(&z as *const usize as usize),
                        Arg::Raw(&os_gu as *const usize as usize), Arg::P(sc.exp_gu_out.ptr),
                    ])?;
                    // 2. Optional gu out_signs unrotate in 1 launch
                    if any_gu_out {
                        gpu.launch(fm.had128_unrot_batch, ((gu_n / 128) as u32, ne as u32, 1), 128, 0, &[
                            Arg::P(sc.exp_gu_out.ptr), Arg::Raw(&gu_args as *const M1BatchArgs as usize),
                            Arg::I(gu_n as i32), Arg::Raw(&os_gu as *const usize as usize),
                        ])?;
                    }
                    // 3. Zero ct[0..ne] + ALL swiglu_had128_quant_m1 in 1 launch (120 blocks vs 20!)
                    gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(ne as i32)])?;
                    gpu.launch(fm.swiglu_had128_quant_m1_batch, ((DOWN_PAD_K / 128) as u32, ne as u32, 1), 128, 0, &[
                        Arg::P(sc.exp_gu_out.ptr), Arg::P(sc.exp_wts.ptr),
                        Arg::Raw(&dn_args as *const M1BatchArgs as usize),
                        Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_ct.ptr),
                        Arg::I(c.inter as i32), Arg::I(DOWN_PAD_K as i32), Arg::F(c.swiglu_limit),
                    ])?;
                    // 4. ALL down in 1 launch (960 blocks on 68 SMs — kills 65% tail wave!)
                    gpu.launch(dn_k, ((d / 32) as u32, ne as u32, 1), 128, 0, &[
                        Arg::Raw(&dn_args as *const M1BatchArgs as usize),
                        Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                        Arg::I(d as i32), Arg::I(DOWN_PAD_K as i32),
                        Arg::Raw(&as_dn as *const usize as usize), Arg::Raw(&ss_dn as *const usize as usize), Arg::Raw(&cs_dn as *const usize as usize),
                        Arg::Raw(&os_dn as *const usize as usize), Arg::P(sc.exp_dn_out.ptr),
                    ])?;
                    // 5. ALL dn out_signs unrotate + reduce into moe_y in 1 launch!
                    gpu.launch(fm.unrot_reduce_m1_batch, ((d / 128) as u32, 1, 1), 128, 0, &[
                        Arg::P(sc.exp_dn_out.ptr), Arg::Raw(&dn_out_args as *const M1BatchArgs as usize),
                        Arg::P(sc.moe_y.ptr), Arg::I(d as i32), Arg::I(ne as i32),
                    ])?;
                } else {
                    for (bi, (e, idxs, wts)) in gpu_buckets.iter().enumerate() {
                        if let ExpertSlot::Gpu(ge) = &lw.experts[*e] {
                            let wp = sc.exp_wts.ptr + (bi * 4) as u64;
                            self.run_gpu_expert_chunk(gc, lw, ge, sc.x_f32.ptr, idxs, wts, sc.moe_y.ptr, Some((sc.exp_zero_idx.ptr, wp)), None)?;
                        }
                    }
                }
            } else {
                // opt17: Group ALL nv==1 experts by token and run them through the 5-launch batched m1 kernels!
                // And batch ALL remaining nv>=2 chunks' (idx, wts) into 2 tiny uploads (ZERO per-expert htod_sync!).
                #[repr(C)]
                #[derive(Clone, Copy)]
                struct M1BatchArgs {
                    streams: [u64; 6],
                    srow: [u64; 6],
                    signs: [u64; 6],
                    unit: [f32; 6],
                    centre: [f32; 6],
                }
                let mut m1_by_tok: Vec<Vec<(usize, f32)>> = vec![Vec::new(); m];
                let mut m8_jobs: Vec<(usize, &[i32], &[f32])> = Vec::new();
                for (e, idxs, wts) in gpu_buckets {
                    if idxs.len() == 1 {
                        if let ExpertSlot::Gpu(g) = &lw.experts[*e] {
                            let ti = idxs[0] as usize;
                            if ti < m && (g.gu_code_idx == 2 || g.gu_code_idx == 4) && (g.dn_code_idx == 2 || g.dn_code_idx == 4) {
                                m1_by_tok[ti].push((*e, wts[0]));
                                continue;
                            }
                        }
                    }
                    for (ci, wi) in idxs.chunks(8).zip(wts.chunks(8)) {
                        m8_jobs.push((*e, ci, wi));
                    }
                }
                static M1_XTOK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let use_m1_xtok = *M1_XTOK.get_or_init(|| {
                    std::env::var("FITQ2_M1_XTOK").ok().as_deref() != Some("0")
                });
                let mut m1_xtok_used = false;
                if use_m1_xtok && m <= 8 {
                    let mut xtok_jobs: Vec<(usize, usize, f32, usize, usize)> = Vec::new();
                    for ti in 0..m {
                        for &(e, w) in &m1_by_tok[ti] {
                            if let ExpertSlot::Gpu(g) = &lw.experts[e] {
                                xtok_jobs.push((ti, e, w, g.gu_code_idx, g.dn_code_idx));
                            }
                        }
                    }
                    if xtok_jobs.len() >= 2 {
                        m1_xtok_used = true;
                        #[repr(C)]
                        #[derive(Clone, Copy)]
                        struct M1XTokArgs {
                            streams: [u64; 6],
                            srow: [u64; 6],
                            signs: [u64; 6],
                            unit: [f32; 6],
                            centre: [f32; 6],
                            tok: [i32; 6],
                        }
                        xtok_jobs.sort_unstable_by_key(|j| (j.3, j.4, j.0));
                        // Pre-quantize ALL m tokens' x_f32 into dense_w_f16 (tiny ~200 KiB, idle here!)
                        let a256 = |x: usize| (x + 255) & !255;
                        let mut xoff = 0usize;
                        let mut carve_x = |bytes: usize| -> u64 {
                            let p = sc.dense_w_f16.ptr + xoff as u64;
                            xoff += a256(bytes);
                            p
                        };
                        let rot_m = carve_x(m * d * 4);
                        let a32_m = carve_x(m * (d / 4) * 4);
                        let sc_m = carve_x(m * (d / 128) * 4);
                        let sm_m = carve_x(m * (d / 128) * 4);
                        let ct_m = carve_x(m * 8);
                        debug_assert!(xoff <= sc.dense_w_f16.bytes);
                        gpu.launch(fm.had128_sign_pad, ((m * (d / 128)) as u32, 1, 1), 32, 0, &[
                            Arg::P(sc.x_f32.ptr), Arg::P(lw.gu_sign_in_gpu.ptr), Arg::P(rot_m),
                            Arg::I(m as i32), Arg::I(d as i32), Arg::I(d as i32), Arg::I(1),
                        ])?;
                        gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(ct_m), Arg::I(m as i32)])?;
                        gpu.launch(fm.quantize, ((m * (d / 128)) as u32, 1, 1), 128, 0, &[
                            Arg::P(rot_m), Arg::P(a32_m), Arg::P(0),
                            Arg::P(sc_m), Arg::P(sm_m), Arg::P(ct_m),
                            Arg::I(d as i32), Arg::I(m as i32),
                        ])?;
                        let w_all_xtok: Vec<f32> = xtok_jobs.iter().map(|j| j.2).collect();
                        gpu.htod_sync(sc.exp_wts_all.ptr, &w_all_xtok)?;
                        let gu_n = 2 * c.inter;
                        let (as_gu, ss_gu, cs_gu) = (d / 4, d / 128, 1usize);
                        let (as_dn, ss_dn, cs_dn) = (DOWN_PAD_K / 4, DOWN_PAD_K / 128, 1usize);
                        let (os_gu, os_dn) = (gu_n, d);
                        let mut i0 = 0usize;
                        while i0 < xtok_jobs.len() {
                            let c0 = xtok_jobs[i0].3;
                            let c1 = xtok_jobs[i0].4;
                            let mut i1 = i0 + 1;
                            while i1 < xtok_jobs.len() && xtok_jobs[i1].3 == c0 && xtok_jobs[i1].4 == c1 && (i1 - i0) < 6 {
                                i1 += 1;
                            }
                            let blk = &xtok_jobs[i0..i1];
                            let ne = blk.len();
                            if ne == 1 {
                                let (ti, e, w, _, _) = blk[0];
                                if let ExpertSlot::Gpu(ge) = &lw.experts[e] {
                                    let tok_x_ptr = sc.x_f32.ptr + (ti * d * 4) as u64;
                                    let tok_y_ptr = sc.moe_y.ptr + (ti * d * 4) as u64;
                                    let wp = sc.exp_wts_all.ptr + (i0 * 4) as u64;
                                    self.run_gpu_expert_chunk(gc, lw, ge, tok_x_ptr, &[0], &[w], tok_y_ptr, Some((sc.exp_zero_idx.ptr, wp)), None)?;
                                }
                                i0 = i1;
                                continue;
                            }
                            let mut gu_args = M1XTokArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6], tok: [0; 6] };
                            let mut dn_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                            let mut dn_out_args = M1XTokArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6], tok: [0; 6] };
                            let mut any_gu_out = false;
                            for (bi, &(ti, e, _, _, _)) in blk.iter().enumerate() {
                                if let ExpertSlot::Gpu(ge) = &lw.experts[e] {
                                    gu_args.streams[bi] = ge.gu_streams; gu_args.srow[bi] = ge.gu_srow;
                                    gu_args.signs[bi] = ge.gu_out_signs.unwrap_or(0);
                                    if ge.gu_out_signs.is_some() { any_gu_out = true; }
                                    gu_args.unit[bi] = ge.gu_unit; gu_args.centre[bi] = ge.gu_desc.centre;
                                    gu_args.tok[bi] = ti as i32;
                                    dn_args.streams[bi] = ge.dn_streams; dn_args.srow[bi] = ge.dn_srow;
                                    dn_args.signs[bi] = ge.dn_in_signs;
                                    dn_args.unit[bi] = ge.dn_unit; dn_args.centre[bi] = ge.dn_desc.centre;
                                    dn_out_args.signs[bi] = ge.dn_out_signs.unwrap_or(0);
                                    dn_out_args.tok[bi] = ti as i32;
                                }
                            }
                            let gu_k = if c0 == 2 { fm.m1_xtok_batch_fq1 } else { fm.m1_xtok_batch_fq1p5 };
                            let dn_k = if c1 == 2 { fm.m1_batch_fq1 } else { fm.m1_batch_fq1p5 };
                            let wp_blk = sc.exp_wts_all.ptr + (i0 * 4) as u64;
                            gpu.launch(gu_k, ((gu_n / 32) as u32, ne as u32, 1), 128, 0, &[
                                Arg::Raw(&gu_args as *const M1XTokArgs as usize),
                                Arg::P(a32_m), Arg::P(sc_m), Arg::P(ct_m),
                                Arg::I(gu_n as i32), Arg::I(d as i32),
                                Arg::Raw(&as_gu as *const usize as usize), Arg::Raw(&ss_gu as *const usize as usize), Arg::Raw(&cs_gu as *const usize as usize),
                                Arg::Raw(&os_gu as *const usize as usize), Arg::P(sc.exp_gu_out.ptr),
                            ])?;
                            if any_gu_out {
                                gpu.launch(fm.had128_unrot_batch, ((gu_n / 128) as u32, ne as u32, 1), 128, 0, &[
                                    Arg::P(sc.exp_gu_out.ptr), Arg::Raw(&gu_args as *const M1XTokArgs as usize),
                                    Arg::I(gu_n as i32), Arg::Raw(&os_gu as *const usize as usize),
                                ])?;
                            }
                            gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(ne as i32)])?;
                            gpu.launch(fm.swiglu_had128_quant_m1_batch, ((DOWN_PAD_K / 128) as u32, ne as u32, 1), 128, 0, &[
                                Arg::P(sc.exp_gu_out.ptr), Arg::P(wp_blk),
                                Arg::Raw(&dn_args as *const M1BatchArgs as usize),
                                Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_ct.ptr),
                                Arg::I(c.inter as i32), Arg::I(DOWN_PAD_K as i32), Arg::F(c.swiglu_limit),
                            ])?;
                            gpu.launch(dn_k, ((d / 32) as u32, ne as u32, 1), 128, 0, &[
                                Arg::Raw(&dn_args as *const M1BatchArgs as usize),
                                Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                                Arg::I(d as i32), Arg::I(DOWN_PAD_K as i32),
                                Arg::Raw(&as_dn as *const usize as usize), Arg::Raw(&ss_dn as *const usize as usize), Arg::Raw(&cs_dn as *const usize as usize),
                                Arg::Raw(&os_dn as *const usize as usize), Arg::P(sc.exp_dn_out.ptr),
                            ])?;
                            gpu.launch(fm.unrot_reduce_m1_xtok_batch, ((d / 128) as u32, 1, 1), 128, 0, &[
                                Arg::P(sc.exp_dn_out.ptr), Arg::Raw(&dn_out_args as *const M1XTokArgs as usize),
                                Arg::P(sc.moe_y.ptr), Arg::I(d as i32), Arg::I(ne as i32),
                            ])?;
                            i0 = i1;
                        }
                    }
                }
                for ti in 0..m {
                    if m1_xtok_used || m1_by_tok[ti].is_empty() { continue; }
                    let tok_x_ptr = sc.x_f32.ptr + (ti * d * 4) as u64;
                    let tok_y_ptr = sc.moe_y.ptr + (ti * d * 4) as u64;
                    gpu.launch(fm.had128_sign_pad, ((d / 128) as u32, 1, 1), 32, 0, &[
                        Arg::P(tok_x_ptr), Arg::P(lw.gu_sign_in_gpu.ptr), Arg::P(sc.exp_rot.ptr),
                        Arg::I(1), Arg::I(d as i32), Arg::I(d as i32), Arg::I(1),
                    ])?;
                    gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_gu_ct.ptr), Arg::I(1)])?;
                    gpu.launch(fm.quantize, ((d / 128) as u32, 1, 1), 128, 0, &[
                        Arg::P(sc.exp_rot.ptr), Arg::P(sc.exp_gu_a32.ptr), Arg::P(0),
                        Arg::P(sc.exp_gu_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_gu_ct.ptr),
                        Arg::I(d as i32), Arg::I(1),
                    ])?;
                    let tok_list = &m1_by_tok[ti];
                    let w_tok: Vec<f32> = tok_list.iter().map(|&(_, w)| w).collect();
                    gpu.htod_sync(sc.exp_wts.ptr, &w_tok)?;
                    let first_c = match &lw.experts[tok_list[0].0] { ExpertSlot::Gpu(g) => (g.gu_code_idx, g.dn_code_idx), _ => (99, 99) };
                    let all_same = tok_list.len() >= 2 && tok_list.len() <= 6
                        && tok_list.iter().all(|(e, _)| match &lw.experts[*e] {
                            ExpertSlot::Gpu(g) => g.gu_code_idx == first_c.0 && g.dn_code_idx == first_c.1,
                            _ => false,
                        });
                    if all_same {
                        let ne = tok_list.len();
                        let gu_n = 2 * c.inter;
                        let mut gu_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                        let mut dn_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                        let mut dn_out_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                        let mut any_gu_out = false;
                        for (bi, &(e, _)) in tok_list.iter().enumerate() {
                            if let ExpertSlot::Gpu(ge) = &lw.experts[e] {
                                gu_args.streams[bi] = ge.gu_streams; gu_args.srow[bi] = ge.gu_srow;
                                gu_args.signs[bi] = ge.gu_out_signs.unwrap_or(0);
                                if ge.gu_out_signs.is_some() { any_gu_out = true; }
                                gu_args.unit[bi] = ge.gu_unit; gu_args.centre[bi] = ge.gu_desc.centre;
                                dn_args.streams[bi] = ge.dn_streams; dn_args.srow[bi] = ge.dn_srow;
                                dn_args.signs[bi] = ge.dn_in_signs;
                                dn_args.unit[bi] = ge.dn_unit; dn_args.centre[bi] = ge.dn_desc.centre;
                                dn_out_args.signs[bi] = ge.dn_out_signs.unwrap_or(0);
                            }
                        }
                        let gu_k = if first_c.0 == 2 { fm.m1_batch_fq1 } else { fm.m1_batch_fq1p5 };
                        let dn_k = if first_c.1 == 2 { fm.m1_batch_fq1 } else { fm.m1_batch_fq1p5 };
                        let (z, os_gu, os_dn) = (0usize, gu_n, d);
                        let (as_dn, ss_dn, cs_dn) = (DOWN_PAD_K / 4, DOWN_PAD_K / 128, 1usize);
                        gpu.launch(gu_k, ((gu_n / 32) as u32, ne as u32, 1), 128, 0, &[
                            Arg::Raw(&gu_args as *const M1BatchArgs as usize),
                            Arg::P(sc.exp_gu_a32.ptr), Arg::P(sc.exp_gu_scales.ptr), Arg::P(sc.exp_gu_ct.ptr),
                            Arg::I(gu_n as i32), Arg::I(d as i32),
                            Arg::Raw(&z as *const usize as usize), Arg::Raw(&z as *const usize as usize), Arg::Raw(&z as *const usize as usize),
                            Arg::Raw(&os_gu as *const usize as usize), Arg::P(sc.exp_gu_out.ptr),
                        ])?;
                        if any_gu_out {
                            gpu.launch(fm.had128_unrot_batch, ((gu_n / 128) as u32, ne as u32, 1), 128, 0, &[
                                Arg::P(sc.exp_gu_out.ptr), Arg::Raw(&gu_args as *const M1BatchArgs as usize),
                                Arg::I(gu_n as i32), Arg::Raw(&os_gu as *const usize as usize),
                            ])?;
                        }
                        gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(ne as i32)])?;
                        gpu.launch(fm.swiglu_had128_quant_m1_batch, ((DOWN_PAD_K / 128) as u32, ne as u32, 1), 128, 0, &[
                            Arg::P(sc.exp_gu_out.ptr), Arg::P(sc.exp_wts.ptr),
                            Arg::Raw(&dn_args as *const M1BatchArgs as usize),
                            Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_ct.ptr),
                            Arg::I(c.inter as i32), Arg::I(DOWN_PAD_K as i32), Arg::F(c.swiglu_limit),
                        ])?;
                        gpu.launch(dn_k, ((d / 32) as u32, ne as u32, 1), 128, 0, &[
                            Arg::Raw(&dn_args as *const M1BatchArgs as usize),
                            Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                            Arg::I(d as i32), Arg::I(DOWN_PAD_K as i32),
                            Arg::Raw(&as_dn as *const usize as usize), Arg::Raw(&ss_dn as *const usize as usize), Arg::Raw(&cs_dn as *const usize as usize),
                            Arg::Raw(&os_dn as *const usize as usize), Arg::P(sc.exp_dn_out.ptr),
                        ])?;
                        gpu.launch(fm.unrot_reduce_m1_batch, ((d / 128) as u32, 1, 1), 128, 0, &[
                            Arg::P(sc.exp_dn_out.ptr), Arg::Raw(&dn_out_args as *const M1BatchArgs as usize),
                            Arg::P(tok_y_ptr), Arg::I(d as i32), Arg::I(ne as i32),
                        ])?;
                    } else {
                        for (bi, &(e, w)) in tok_list.iter().enumerate() {
                            if let ExpertSlot::Gpu(ge) = &lw.experts[e] {
                                let wp = sc.exp_wts.ptr + (bi * 4) as u64;
                                self.run_gpu_expert_chunk(gc, lw, ge, tok_x_ptr, &[0], &[w], tok_y_ptr, Some((sc.exp_zero_idx.ptr, wp)), None)?;
                            }
                        }
                    }
                }
                if !m8_jobs.is_empty() {
                    // opt25: Group m8_jobs by (ci, gu_code, dn_code) so ANY >=2 experts sharing tokens use
                    // batched m8_batch (864/960 blocks!) even when other experts in the layer diverge!
                    let mut grouped: Vec<((&[i32], usize, usize), Vec<(usize, &[i32], &[f32])>)> = Vec::new();
                    let mut leftovers: Vec<(usize, &[i32], &[f32])> = Vec::new();
                    for job in &m8_jobs {
                        let (e, ci, _) = *job;
                        let (gc_i, dc_i) = match &lw.experts[e] { ExpertSlot::Gpu(g) => (g.gu_code_idx, g.dn_code_idx), _ => (99, 99) };
                        if ci.len() >= 2 && ci.len() <= 8 && (gc_i == 2 || gc_i == 4) && (dc_i == 2 || dc_i == 4) {
                            if let Some((_, v)) = grouped.iter_mut().find(|(k, _)| *k == (ci, gc_i, dc_i)) {
                                v.push(*job);
                            } else {
                                grouped.push(((ci, gc_i, dc_i), vec![*job]));
                            }
                        } else {
                            leftovers.push(*job);
                        }
                    }
                    let mut bat_groups: Vec<((&[i32], usize, usize), Vec<(usize, &[i32], &[f32])>)> = Vec::new();
                    for (k, v) in grouped {
                        if v.len() >= 2 { bat_groups.push((k, v)); } else { leftovers.extend(v); }
                    }
                    let a256 = |x: usize| (x + 255) & !255;
                    let gu_n = 2 * c.inter;
                    let mut boff = 0usize;
                    let mut carve = |bytes: usize| -> u64 {
                        let p = sc.dense_w_f16.ptr + boff as u64;
                        boff += a256(bytes);
                        p
                    };
                    let gu_out_b = carve(6 * 8 * gu_n * 4);
                    let mid_b    = carve(6 * 8 * c.inter * 4);
                    let rot_b    = carve(6 * 8 * DOWN_PAD_K * 4);
                    let a32_b    = carve(6 * 8 * (DOWN_PAD_K / 4) * 4);
                    let bp_b     = carve(6 * 8 * (DOWN_PAD_K / 16) * 32 * 4);
                    let sc_b     = carve(6 * 8 * (DOWN_PAD_K / 128) * 4);
                    let sm_b     = carve(6 * 8 * (DOWN_PAD_K / 128) * 4);
                    let ct_b     = carve(6 * 8 * 8);
                    let dn_out_b = carve(6 * 8 * d * 4);
                    debug_assert!(boff <= sc.dense_w_f16.bytes);
                    for ((first_ci, c0, c1), grp) in bat_groups {
                        let uniform_nv = first_ci.len();
                        // Prep shared gu input [m_pad=8, d] ONCE for ALL experts in this group!
                        let mut idx_pad = [0i32; 8];
                        for k in 0..uniform_nv { idx_pad[k] = first_ci[k]; }
                        gpu.htod_sync(sc.exp_idx.ptr, &idx_pad)?;
                        gpu.launch(fm.gather_rows, ((d as u32).div_ceil(256), 8, 1), 256, 0, &[
                            Arg::P(sc.x_f32.ptr), Arg::P(sc.exp_idx.ptr), Arg::P(sc.exp_in.ptr),
                            Arg::I(uniform_nv as i32), Arg::I(8), Arg::I(d as i32),
                        ])?;
                        gpu.launch(fm.had128_sign_pad, ((8 * (d / 128)) as u32, 1, 1), 32, 0, &[
                            Arg::P(sc.exp_in.ptr), Arg::P(lw.gu_sign_in_gpu.ptr), Arg::P(sc.exp_rot.ptr),
                            Arg::I(8), Arg::I(d as i32), Arg::I(d as i32), Arg::I(1),
                        ])?;
                        gpu.launch(fm.zero_f64, (1, 1, 1), 32, 0, &[Arg::P(sc.exp_ct.ptr), Arg::I(8)])?;
                        gpu.launch(fm.quantize, ((8 * (d / 128)) as u32, 1, 1), 128, 0, &[
                            Arg::P(sc.exp_rot.ptr), Arg::P(sc.exp_a32.ptr), Arg::P(sc.exp_bp.ptr),
                            Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_suma.ptr), Arg::P(sc.exp_ct.ptr),
                            Arg::I(d as i32), Arg::I(8),
                        ])?;
                        let gu_k = if c0 == 2 { fm.m8_batch_fq1 } else { fm.m8_batch_fq1p5 };
                        let dn_k = if c1 == 2 { fm.m8_batch_fq1 } else { fm.m8_batch_fq1p5 };
                        let (z, os_gu, os_dn) = (0usize, 8 * gu_n, 8 * d);
                        let (bs_dn, ss_dn, cs_dn) = (8 * (DOWN_PAD_K / 16) * 32, 8 * (DOWN_PAD_K / 128), 8usize);
                        for blk in grp.chunks(6) {
                            let ne = blk.len();
                            let mut gu_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                            let mut dn_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                            let mut dn_out_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                            let mut wts_blk = [0.0f32; 48];
                            let mut any_gu_out = false;
                            let mut any_dn_out = false;
                            for (bi, &(e, _, wi)) in blk.iter().enumerate() {
                                if let ExpertSlot::Gpu(ge) = &lw.experts[e] {
                                    gu_args.streams[bi] = ge.gu_streams; gu_args.srow[bi] = ge.gu_srow;
                                    gu_args.signs[bi] = ge.gu_out_signs.unwrap_or(0);
                                    if ge.gu_out_signs.is_some() { any_gu_out = true; }
                                    gu_args.unit[bi] = ge.gu_unit; gu_args.centre[bi] = ge.gu_desc.centre;
                                    dn_args.streams[bi] = ge.dn_streams; dn_args.srow[bi] = ge.dn_srow;
                                    dn_args.signs[bi] = ge.dn_in_signs;
                                    dn_args.unit[bi] = ge.dn_unit; dn_args.centre[bi] = ge.dn_desc.centre;
                                    dn_out_args.signs[bi] = ge.dn_out_signs.unwrap_or(0);
                                    if ge.dn_out_signs.is_some() { any_dn_out = true; }
                                }
                                for k in 0..wi.len() { wts_blk[bi * 8 + k] = wi[k]; }
                            }
                            gpu.htod_sync(sc.exp_wts_all.ptr, &wts_blk[..ne * 8])?;
                            gpu.launch(gu_k, ((gu_n / 32) as u32, ne as u32, 1), 128, 0, &[
                                Arg::Raw(&gu_args as *const M1BatchArgs as usize),
                                Arg::P(sc.exp_bp.ptr), Arg::P(sc.exp_scales.ptr), Arg::P(sc.exp_ct.ptr),
                                Arg::I(gu_n as i32), Arg::I(d as i32),
                                Arg::Raw(&z as *const usize as usize), Arg::Raw(&z as *const usize as usize), Arg::Raw(&z as *const usize as usize),
                                Arg::Raw(&os_gu as *const usize as usize), Arg::P(gu_out_b),
                            ])?;
                            if any_gu_out {
                                gpu.launch(fm.had128_sign_batch_m8, ((gu_n / 128) as u32, 8, ne as u32), 32, 0, &[
                                    Arg::P(gu_out_b), Arg::Raw(&gu_args as *const M1BatchArgs as usize), Arg::P(gu_out_b),
                                    Arg::I(gu_n as i32), Arg::I(gu_n as i32), Arg::I(0),
                                ])?;
                            }
                            gpu.launch(fm.swiglu_m8_batch, (((ne * 8 * c.inter) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                Arg::P(gu_out_b), Arg::P(sc.exp_wts_all.ptr), Arg::P(mid_b),
                                Arg::I(ne as i32), Arg::I(c.inter as i32), Arg::F(c.swiglu_limit),
                            ])?;
                            gpu.launch(fm.had128_sign_batch_m8, ((DOWN_PAD_K / 128) as u32, 8, ne as u32), 32, 0, &[
                                Arg::P(mid_b), Arg::Raw(&dn_args as *const M1BatchArgs as usize), Arg::P(rot_b),
                                Arg::I(c.inter as i32), Arg::I(DOWN_PAD_K as i32), Arg::I(1),
                            ])?;
                            gpu.launch(fm.zero_f64, (((ne * 8) as u32).div_ceil(64), 1, 1), 64, 0, &[Arg::P(ct_b), Arg::I((ne * 8) as i32)])?;
                            for bi in 0..ne {
                                gpu.launch(fm.quantize, ((8 * (DOWN_PAD_K / 128)) as u32, 1, 1), 128, 0, &[
                                    Arg::P(rot_b + (bi * 8 * DOWN_PAD_K * 4) as u64),
                                    Arg::P(a32_b + (bi * 8 * (DOWN_PAD_K / 4) * 4) as u64),
                                    Arg::P(bp_b + (bi * bs_dn * 4) as u64),
                                    Arg::P(sc_b + (bi * ss_dn * 4) as u64),
                                    Arg::P(sm_b + (bi * ss_dn * 4) as u64),
                                    Arg::P(ct_b + (bi * cs_dn * 8) as u64),
                                    Arg::I(DOWN_PAD_K as i32), Arg::I(8),
                                ])?;
                            }
                            gpu.launch(dn_k, ((d / 32) as u32, ne as u32, 1), 128, 0, &[
                                Arg::Raw(&dn_args as *const M1BatchArgs as usize),
                                Arg::P(bp_b), Arg::P(sc_b), Arg::P(ct_b),
                                Arg::I(d as i32), Arg::I(DOWN_PAD_K as i32),
                                Arg::Raw(&bs_dn as *const usize as usize), Arg::Raw(&ss_dn as *const usize as usize), Arg::Raw(&cs_dn as *const usize as usize),
                                Arg::Raw(&os_dn as *const usize as usize), Arg::P(dn_out_b),
                            ])?;
                            if any_dn_out {
                                gpu.launch(fm.had128_sign_batch_m8, ((d / 128) as u32, 8, ne as u32), 32, 0, &[
                                    Arg::P(dn_out_b), Arg::Raw(&dn_out_args as *const M1BatchArgs as usize), Arg::P(dn_out_b),
                                    Arg::I(d as i32), Arg::I(d as i32), Arg::I(0),
                                ])?;
                            }
                            gpu.launch(fm.scatter_add_m8_batch, ((d as u32).div_ceil(256), uniform_nv as u32, 1), 256, 0, &[
                                Arg::P(dn_out_b), Arg::P(sc.exp_idx.ptr), Arg::P(sc.moe_y.ptr),
                                Arg::I(ne as i32), Arg::I(uniform_nv as i32), Arg::I(d as i32),
                            ])?;
                        }
                    }
                    if !leftovers.is_empty() {
                        // opt34: Batch leftovers with ci.len() >= 2 sharing (gu_code, dn_code) via per-expert
                        // bp_stride != 0 in m8_batch! Eliminates ~1,530 unbatched m8_xnv calls (~1.93 ms/step!).
                        let mut lo_by_code: Vec<((usize, usize), Vec<(usize, &[i32], &[f32])>)> = Vec::new();
                        let mut singletons: Vec<(usize, &[i32], &[f32])> = Vec::new();
                        for job in leftovers {
                            let (e, ci, _) = job;
                            let (gc_i, dc_i) = match &lw.experts[e] { ExpertSlot::Gpu(g) => (g.gu_code_idx, g.dn_code_idx), _ => (99, 99) };
                            if ci.len() >= 2 && ci.len() <= 8 && (gc_i == 2 || gc_i == 4) && (dc_i == 2 || dc_i == 4) {
                                if let Some((_, v)) = lo_by_code.iter_mut().find(|(k, _)| *k == (gc_i, dc_i)) {
                                    v.push(job);
                                } else {
                                    lo_by_code.push(((gc_i, dc_i), vec![job]));
                                }
                            } else {
                                singletons.push(job);
                            }
                        }
                        let (bs_gu, ss_gu, cs_gu) = (8 * (d / 16) * 32, 8 * (d / 128), 8usize);
                        let (bs_dn, ss_dn, cs_dn) = (8 * (DOWN_PAD_K / 16) * 32, 8 * (DOWN_PAD_K / 128), 8usize);
                        let (os_gu, os_dn) = (8 * gu_n, 8 * d);
                        let gu_need = a256(6 * 8 * d * 4) + a256(6 * 8 * d * 4) + a256(6 * 8 * (d / 4) * 4)
                            + a256(6 * bs_gu * 4) + a256(6 * ss_gu * 4) + a256(6 * ss_gu * 4) + a256(6 * cs_gu * 8);
                        let can_lo_batch = boff + gu_need <= sc.dense_w_f16.bytes;
                        let mut lo_off = boff;
                        let mut carve_lo = |bytes: usize| -> u64 {
                            let p = sc.dense_w_f16.ptr + lo_off as u64;
                            lo_off += a256(bytes);
                            p
                        };
                        let (in_gb, rot_gb, a32_gb, bp_gb, sc_gb, sm_gb, ct_gb) = if can_lo_batch {
                            (
                                carve_lo(6 * 8 * d * 4),
                                carve_lo(6 * 8 * d * 4),
                                carve_lo(6 * 8 * (d / 4) * 4),
                                carve_lo(6 * bs_gu * 4),
                                carve_lo(6 * ss_gu * 4),
                                carve_lo(6 * ss_gu * 4),
                                carve_lo(6 * cs_gu * 8),
                            )
                        } else { (0, 0, 0, 0, 0, 0, 0) };
                        for ((c0, c1), grp) in lo_by_code {
                            if !can_lo_batch || grp.len() < 2 {
                                singletons.extend(grp);
                                continue;
                            }
                            let gu_k = if c0 == 2 { fm.m8_batch_fq1 } else { fm.m8_batch_fq1p5 };
                            let dn_k = if c1 == 2 { fm.m8_batch_fq1 } else { fm.m8_batch_fq1p5 };
                            for blk in grp.chunks(6) {
                                if blk.len() < 2 {
                                    singletons.extend_from_slice(blk);
                                    continue;
                                }
                                let ne = blk.len();
                                let mut gu_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                                let mut dn_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                                let mut dn_out_args = M1BatchArgs { streams: [0; 6], srow: [0; 6], signs: [0; 6], unit: [0.0; 6], centre: [0.0; 6] };
                                let mut idx_blk = [0i32; 48];
                                let mut wts_blk = [0.0f32; 48];
                                let mut any_gu_out = false;
                                let mut any_dn_out = false;
                                for (bi, &(e, ci, wi)) in blk.iter().enumerate() {
                                    if let ExpertSlot::Gpu(ge) = &lw.experts[e] {
                                        gu_args.streams[bi] = ge.gu_streams; gu_args.srow[bi] = ge.gu_srow;
                                        gu_args.signs[bi] = ge.gu_out_signs.unwrap_or(0);
                                        if ge.gu_out_signs.is_some() { any_gu_out = true; }
                                        gu_args.unit[bi] = ge.gu_unit; gu_args.centre[bi] = ge.gu_desc.centre;
                                        dn_args.streams[bi] = ge.dn_streams; dn_args.srow[bi] = ge.dn_srow;
                                        dn_args.signs[bi] = ge.dn_in_signs;
                                        dn_args.unit[bi] = ge.dn_unit; dn_args.centre[bi] = ge.dn_desc.centre;
                                        dn_out_args.signs[bi] = ge.dn_out_signs.unwrap_or(0);
                                        if ge.dn_out_signs.is_some() { any_dn_out = true; }
                                    }
                                    for k in 0..ci.len() { idx_blk[bi * 8 + k] = ci[k]; }
                                    for k in 0..wi.len() { wts_blk[bi * 8 + k] = wi[k]; }
                                }
                                gpu.htod_sync(sc.exp_idx_all.ptr, &idx_blk[..ne * 8])?;
                                gpu.htod_sync(sc.exp_wts_all.ptr, &wts_blk[..ne * 8])?;
                                gpu.launch(fm.zero_f64, (((ne * 8) as u32).div_ceil(64), 1, 1), 64, 0, &[Arg::P(ct_gb), Arg::I((ne * 8) as i32)])?;
                                for (bi, &(_, ci, _)) in blk.iter().enumerate() {
                                    let ip = sc.exp_idx_all.ptr + (bi * 8 * 4) as u64;
                                    gpu.launch(fm.gather_rows, ((d as u32).div_ceil(256), 8, 1), 256, 0, &[
                                        Arg::P(sc.x_f32.ptr), Arg::P(ip), Arg::P(in_gb + (bi * 8 * d * 4) as u64),
                                        Arg::I(ci.len() as i32), Arg::I(8), Arg::I(d as i32),
                                    ])?;
                                }
                                gpu.launch(fm.had128_sign_pad, ((ne * 8 * (d / 128)) as u32, 1, 1), 32, 0, &[
                                    Arg::P(in_gb), Arg::P(lw.gu_sign_in_gpu.ptr), Arg::P(rot_gb),
                                    Arg::I((ne * 8) as i32), Arg::I(d as i32), Arg::I(d as i32), Arg::I(1),
                                ])?;
                                for bi in 0..ne {
                                    gpu.launch(fm.quantize, ((8 * (d / 128)) as u32, 1, 1), 128, 0, &[
                                        Arg::P(rot_gb + (bi * 8 * d * 4) as u64),
                                        Arg::P(a32_gb + (bi * 8 * (d / 4) * 4) as u64),
                                        Arg::P(bp_gb + (bi * bs_gu * 4) as u64),
                                        Arg::P(sc_gb + (bi * ss_gu * 4) as u64),
                                        Arg::P(sm_gb + (bi * ss_gu * 4) as u64),
                                        Arg::P(ct_gb + (bi * cs_gu * 8) as u64),
                                        Arg::I(d as i32), Arg::I(8),
                                    ])?;
                                }
                                gpu.launch(gu_k, ((gu_n / 32) as u32, ne as u32, 1), 128, 0, &[
                                    Arg::Raw(&gu_args as *const M1BatchArgs as usize),
                                    Arg::P(bp_gb), Arg::P(sc_gb), Arg::P(ct_gb),
                                    Arg::I(gu_n as i32), Arg::I(d as i32),
                                    Arg::Raw(&bs_gu as *const usize as usize), Arg::Raw(&ss_gu as *const usize as usize), Arg::Raw(&cs_gu as *const usize as usize),
                                    Arg::Raw(&os_gu as *const usize as usize), Arg::P(gu_out_b),
                                ])?;
                                if any_gu_out {
                                    gpu.launch(fm.had128_sign_batch_m8, ((gu_n / 128) as u32, 8, ne as u32), 32, 0, &[
                                        Arg::P(gu_out_b), Arg::Raw(&gu_args as *const M1BatchArgs as usize), Arg::P(gu_out_b),
                                        Arg::I(gu_n as i32), Arg::I(gu_n as i32), Arg::I(0),
                                    ])?;
                                }
                                gpu.launch(fm.swiglu_m8_batch, (((ne * 8 * c.inter) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                    Arg::P(gu_out_b), Arg::P(sc.exp_wts_all.ptr), Arg::P(mid_b),
                                    Arg::I(ne as i32), Arg::I(c.inter as i32), Arg::F(c.swiglu_limit),
                                ])?;
                                gpu.launch(fm.had128_sign_batch_m8, ((DOWN_PAD_K / 128) as u32, 8, ne as u32), 32, 0, &[
                                    Arg::P(mid_b), Arg::Raw(&dn_args as *const M1BatchArgs as usize), Arg::P(rot_b),
                                    Arg::I(c.inter as i32), Arg::I(DOWN_PAD_K as i32), Arg::I(1),
                                ])?;
                                gpu.launch(fm.zero_f64, (((ne * 8) as u32).div_ceil(64), 1, 1), 64, 0, &[Arg::P(ct_b), Arg::I((ne * 8) as i32)])?;
                                for bi in 0..ne {
                                    gpu.launch(fm.quantize, ((8 * (DOWN_PAD_K / 128)) as u32, 1, 1), 128, 0, &[
                                        Arg::P(rot_b + (bi * 8 * DOWN_PAD_K * 4) as u64),
                                        Arg::P(a32_b + (bi * 8 * (DOWN_PAD_K / 4) * 4) as u64),
                                        Arg::P(bp_b + (bi * bs_dn * 4) as u64),
                                        Arg::P(sc_b + (bi * ss_dn * 4) as u64),
                                        Arg::P(sm_b + (bi * ss_dn * 4) as u64),
                                        Arg::P(ct_b + (bi * cs_dn * 8) as u64),
                                        Arg::I(DOWN_PAD_K as i32), Arg::I(8),
                                    ])?;
                                }
                                gpu.launch(dn_k, ((d / 32) as u32, ne as u32, 1), 128, 0, &[
                                    Arg::Raw(&dn_args as *const M1BatchArgs as usize),
                                    Arg::P(bp_b), Arg::P(sc_b), Arg::P(ct_b),
                                    Arg::I(d as i32), Arg::I(DOWN_PAD_K as i32),
                                    Arg::Raw(&bs_dn as *const usize as usize), Arg::Raw(&ss_dn as *const usize as usize), Arg::Raw(&cs_dn as *const usize as usize),
                                    Arg::Raw(&os_dn as *const usize as usize), Arg::P(dn_out_b),
                                ])?;
                                if any_dn_out {
                                    gpu.launch(fm.had128_sign_batch_m8, ((d / 128) as u32, 8, ne as u32), 32, 0, &[
                                        Arg::P(dn_out_b), Arg::Raw(&dn_out_args as *const M1BatchArgs as usize), Arg::P(dn_out_b),
                                        Arg::I(d as i32), Arg::I(d as i32), Arg::I(0),
                                    ])?;
                                }
                                for (bi, &(_, ci, _)) in blk.iter().enumerate() {
                                    let ip = sc.exp_idx_all.ptr + (bi * 8 * 4) as u64;
                                    gpu.launch(fm.scatter_add_rows, ((d as u32).div_ceil(256), ci.len() as u32, 1), 256, 0, &[
                                        Arg::P(dn_out_b + (bi * os_dn * 4) as u64),
                                        Arg::P(ip), Arg::P(sc.moe_y.ptr),
                                        Arg::I(ci.len() as i32), Arg::I(d as i32),
                                    ])?;
                                }
                            }
                        }
                        if !singletons.is_empty() {
                            let mut flat_idx: Vec<i32> = Vec::with_capacity(singletons.len() * 8);
                            let mut flat_wts: Vec<f32> = Vec::with_capacity(singletons.len() * 8);
                            let mut offs: Vec<usize> = Vec::with_capacity(singletons.len());
                            for &(_, ci, wi) in &singletons {
                                let m_pad = if ci.len() == 1 { 1 } else { 8 };
                                offs.push(flat_idx.len());
                                for k in 0..m_pad {
                                    flat_idx.push(if k < ci.len() { ci[k] } else { 0 });
                                    flat_wts.push(if k < wi.len() { wi[k] } else { 0.0 });
                                }
                            }
                            let use_batched = flat_idx.len() <= 512;
                            if use_batched {
                                gpu.htod_sync(sc.exp_idx_all.ptr, &flat_idx)?;
                                gpu.htod_sync(sc.exp_wts_all.ptr, &flat_wts)?;
                            }
                            for (ji, &(e, ci, wi)) in singletons.iter().enumerate() {
                                if let ExpertSlot::Gpu(ge) = &lw.experts[e] {
                                    let pre = if use_batched {
                                        Some((sc.exp_idx_all.ptr + (offs[ji] * 4) as u64, sc.exp_wts_all.ptr + (offs[ji] * 4) as u64))
                                    } else {
                                        None
                                    };
                                    self.run_gpu_expert_chunk(gc, lw, ge, sc.x_f32.ptr, ci, wi, sc.moe_y.ptr, None, pre)?;
                                }
                            }
                        }
                    }
                }
            }
            gpu.launch(fm.add_rows, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(sc.moe_y.ptr), Arg::P(sc.sh_out.ptr), Arg::I((m * d) as i32),
            ])?;
            gpu.sync()?;
            Ok(tg.elapsed().as_micros())
        };

        let mut gpu_us = 0u128;
        let mut cpu_us = 0u128;
        static DEC_STREAM_CPU: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dec_stream_cpu = *DEC_STREAM_CPU.get_or_init(|| {
            std::env::var("FITQ2_DECODE_STREAM_CPU").ok().as_deref() != Some("0")
        });
        if cpu_buckets.is_empty() {
            gpu_us = run_gpu_experts(&gpu_buckets)?;
            gpu.launch(fm.round_bf16, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(sc.moe_y.ptr), Arg::I((m * d) as i32),
            ])?;
        } else if dec_stream_cpu && cpu_buckets.iter().map(|(_, v)| v.len()).sum::<usize>() + 8 <= 512 {
            // Zero-copy double-buffered async pinned PCIe DMA directly from each expert's pre-packed
            // hugepage HostBuf (kills 0.55 ms/miss pack_cpu AND eliminates dma_done CPU waits!).
            const SLOT_BYTES: usize = 16 * 1024 * 1024;
            let mut flat_idx = Vec::with_capacity(cpu_buckets.len() * 8 + 8);
            let mut flat_wts = Vec::with_capacity(cpu_buckets.len() * 8 + 8);
            let mut offs = Vec::with_capacity(cpu_buckets.len());
            for (_, items) in &cpu_buckets {
                offs.push((flat_idx.len(), items.len()));
                for &(ti, wt) in items {
                    flat_idx.push(ti as i32);
                    flat_wts.push(wt);
                }
            }
            flat_idx.resize(flat_idx.len() + 8, 0);
            flat_wts.resize(flat_wts.len() + 8, 0.0);
            let all_prepacked = lw.pinned_cpu_buf.is_some()
                && cpu_buckets.iter().all(|&(e, _)| matches!(&lw.experts[e], ExpertSlot::Cpu(ce) if ce.packed.is_some()));
            if all_prepacked && flat_idx.len() <= 512 {
                // Hybrid Xeon 40T AVX2 + GPU PCIe parallel miss splitting (FITQ2_HYBRID_CPU_SHARE=0..50, default 25 for fq1p5+)
                static HYBRID_SHARE_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                let hybrid_env = *HYBRID_SHARE_ENV.get_or_init(|| {
                    std::env::var("FITQ2_HYBRID_CPU_SHARE").ok().and_then(|v| v.parse::<usize>().ok())
                });
                let first_is_heavy = matches!(&lw.experts[cpu_buckets[0].0], ExpertSlot::Cpu(ce) if ce.gu_bytes() > 4_000_000);
                let hybrid_pct = hybrid_env.unwrap_or(0).min(50); let _ = first_is_heavy;
                let n_avx_want = if hybrid_pct > 0 && cpu_buckets.len() >= 3 && m <= 32 {
                    ((cpu_buckets.len() * hybrid_pct + 50) / 100).clamp(1, cpu_buckets.len() - 1)
                } else { 0 };
                let (stream_idxs, avx_idxs): (Vec<usize>, Vec<usize>) = if n_avx_want > 0 {
                    // Prefer smallest-token-count buckets for Xeon AVX2 (1-tok costs 1x on CPU),
                    // keeping multi-token buckets on GPU PCIe (1 DMA serves all tokens!).
                    let mut order: Vec<usize> = (0..cpu_buckets.len()).collect();
                    order.sort_by_key(|&ci| (cpu_buckets[ci].1.len(), ci));
                    let mut avx_set = vec![false; cpu_buckets.len()];
                    let mut avx = Vec::with_capacity(n_avx_want);
                    for &ci in order.iter().take(n_avx_want) {
                        if cpu_buckets[ci].1.len() <= 8 {
                            avx_set[ci] = true;
                            avx.push(ci);
                        }
                    }
                    let stream: Vec<usize> = (0..cpu_buckets.len()).filter(|&ci| !avx_set[ci]).collect();
                    if stream.is_empty() || avx.is_empty() { ((0..cpu_buckets.len()).collect(), Vec::new()) } else { (stream, avx) }
                } else {
                    ((0..cpu_buckets.len()).collect(), Vec::new())
                };

                let mut x_norm_avx = if !avx_idxs.is_empty() {
                    let mut buf = vec![0.0f32; m * d];
                    gpu.dtoh(&mut buf, sc.x_f32.ptr)?;
                    gpu.sync()?;
                    buf
                } else { Vec::new() };
                let avx_jobs: Vec<(&CpuExpert, &[(usize, f32)])> = avx_idxs.iter().filter_map(|&ci| {
                    let (e, ref items) = cpu_buckets[ci];
                    match &lw.experts[e] {
                        ExpertSlot::Cpu(ce) => Some((ce, items.as_slice())),
                        _ => None,
                    }
                }).collect();
                let mut avx_acc_out: Option<Vec<f32>> = None;

                let pslice = lw.pinned_cpu_buf.as_ref().unwrap().as_slice::<u8>();
                let dev_slots = [sc.exp_stream_raw.ptr, sc.exp_stream_raw.ptr + SLOT_BYTES as u64];
                let mut slot_busy = [false, false];
                let mut slot_staged: [Option<(u64, [usize; 7])>; 2] = [None, None];
                let mut slot_exp: [Option<usize>; 2] = [None, None];
                let enqueue_pin = |ci: usize, s: usize, sb: &mut [bool; 2], ss: &mut [Option<(u64, [usize; 7])>; 2], se: &mut [Option<usize>; 2]| -> Result<bool> {
                    let e = cpu_buckets[ci].0;
                    let ExpertSlot::Cpu(ce) = &lw.experts[e] else { return Ok(false); };
                    let Some(pk) = ce.packed else { return Ok(false); };
                    if sb[s] { gpu.wait(sc.comp_done[s], true)?; }
                    gpu.htod_side(dev_slots[s], &pslice[pk.off..pk.off + pk.len])?;
                    gpu.record(sc.dma_done[s], true)?;
                    sb[s] = true;
                    ss[s] = Some((dev_slots[s], pk.offs));
                    se[s] = Some(e);
                    Ok(true)
                };

                let gu_sign_cpu = lw.gu_sign_in_cpu.as_slice();
                let inter = c.inter;
                let lim = c.swiglu_limit;
                let lw_pbuf = lw.pinned_cpu_buf.as_ref();
                std::thread::scope(|s_hyb| -> Result<()> {
                    let avx_handle = if !avx_jobs.is_empty() {
                        let x_ref = x_norm_avx.as_slice();
                        let jobs_ref = &avx_jobs;
                        Some(s_hyb.spawn(move || -> Result<Vec<f32>> {
                            let ng_gu = d / 128;
                            let ng_dn = inter / 128;
                            let gu_n = 2 * inter;
                            let mut pre_a_gu = vec![0i8; m * d];
                            let mut pre_sc_gu = vec![0.0f32; m * ng_gu];
                            let mut pre_sm_gu = vec![0i32; m * ng_gu];
                            // Only quantize token rows actually referenced by avx_jobs!
                            let mut tok_used = vec![false; m];
                            for &(_, items) in jobs_ref {
                                for &(ti, _) in items { tok_used[ti] = true; }
                            }
                            for tok_i in 0..m {
                                if !tok_used[tok_i] { continue; }
                                let mut x_rot = x_ref[tok_i * d..(tok_i + 1) * d].to_vec();
                                Self::had128_sign_cpu(&mut x_rot, gu_sign_cpu, true);
                                let (a, ascale, asum) = fitq2_k5::quantize_a8_block128(&x_rot)?;
                                pre_a_gu[tok_i * d..(tok_i + 1) * d].copy_from_slice(&a);
                                pre_sc_gu[tok_i * ng_gu..(tok_i + 1) * ng_gu].copy_from_slice(&ascale);
                                pre_sm_gu[tok_i * ng_gu..(tok_i + 1) * ng_gu].copy_from_slice(&asum);
                            }
                            struct HybBuf {
                                a_gu: Vec<i8>, sc_gu: Vec<f32>, sm_gu: Vec<i32>, gu_out: Vec<f32>,
                                a_dn: Vec<i8>, sc_dn: Vec<f32>, sm_dn: Vec<i32>, dn_out: Vec<f32>,
                                mb: usize,
                            }
                            let mut bufs: Vec<HybBuf> = Vec::with_capacity(jobs_ref.len());
                            for &(_, items) in jobs_ref {
                                let mb = items.len();
                                let mut a_gu = Vec::with_capacity(mb * d);
                                let mut sc_gu = Vec::with_capacity(mb * ng_gu);
                                let mut sm_gu = Vec::with_capacity(mb * ng_gu);
                                for &(tok_idx, _) in items {
                                    a_gu.extend_from_slice(&pre_a_gu[tok_idx * d..(tok_idx + 1) * d]);
                                    sc_gu.extend_from_slice(&pre_sc_gu[tok_idx * ng_gu..(tok_idx + 1) * ng_gu]);
                                    sm_gu.extend_from_slice(&pre_sm_gu[tok_idx * ng_gu..(tok_idx + 1) * ng_gu]);
                                }
                                bufs.push(HybBuf {
                                    a_gu, sc_gu, sm_gu, gu_out: vec![0.0f32; mb * gu_n],
                                    a_dn: vec![0i8; mb * inter], sc_dn: vec![0.0f32; mb * ng_dn],
                                    sm_dn: vec![0i32; mb * ng_dn], dn_out: vec![0.0f32; mb * d], mb,
                                });
                            }
                            const NT_CH: usize = 4;
                            let nt_gu = gu_n / 16;
                            let nt_dn = d / 16;
                            let n_gu_c = nt_gu.div_ceil(NT_CH);
                            let n_dn_c = nt_dn.div_ceil(NT_CH);
                            let mut gu_tasks = Vec::with_capacity(jobs_ref.len() * n_gu_c);
                            for ji in 0..jobs_ref.len() { for ci in 0..n_gu_c { gu_tasks.push((ji, ci)); } }
                            let gu_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.gu_out.as_mut_ptr() as usize).collect();
                            gu_tasks.par_iter().try_for_each(|&(ji, ci)| -> Result<()> {
                                let (exp, _) = jobs_ref[ji];
                                let jb = &bufs[ji];
                                let mut gd = exp.gu_desc;
                                gd.unit_bits = exp.gu_unit.to_bits();
                                let nt0 = ci * NT_CH;
                                let nt1 = (nt0 + NT_CH).min(nt_gu);
                                let y = unsafe { std::slice::from_raw_parts_mut(gu_ptrs[ji] as *mut f32, jb.mb * gu_n) };
                                let pk = exp.packed.unwrap();
                                let p = lw_pbuf.unwrap().as_slice::<u8>();
                                let ts = &p[pk.off + pk.offs[0]..pk.off + pk.offs[0] + pk.lens[0]];
                                fitq2_k6::matvec_k6_range(gd, ts, &exp.gu_srow, gu_n, d, &jb.a_gu, &jb.sc_gu, &jb.sm_gu, y, jb.mb, nt0, nt1)
                            })?;
                            let mut mid_tasks = Vec::new();
                            for (ji, &(_, items)) in jobs_ref.iter().enumerate() {
                                for (bi, &(_, wt)) in items.iter().enumerate() { mid_tasks.push((ji, bi, wt)); }
                            }
                            let a_dn_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.a_dn.as_mut_ptr() as usize).collect();
                            let sc_dn_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.sc_dn.as_mut_ptr() as usize).collect();
                            let sm_dn_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.sm_dn.as_mut_ptr() as usize).collect();
                            mid_tasks.par_iter().try_for_each(|&(ji, bi, wt)| -> Result<()> {
                                let (exp, _) = jobs_ref[ji];
                                let row = unsafe { std::slice::from_raw_parts_mut((gu_ptrs[ji] as *mut f32).add(bi * gu_n), gu_n) };
                                if let Some(os) = &exp.gu_out_signs { Self::had128_sign_cpu(row, os, false); }
                                let mut mid_arr = [0.0f32; 4096];
                                let mid = &mut mid_arr[..inter];
                                for j in 0..inter {
                                    let g = row[j].min(lim);
                                    let u = row[inter + j].clamp(-lim, lim);
                                    mid[j] = dsx_core::numerics::round_bf16(dsx_core::numerics::silu(g) * u * wt);
                                }
                                Self::had128_sign_cpu(mid, &exp.dn_in_signs, true);
                                let (a, ascale, asum) = fitq2_k5::quantize_a8_block128(mid)?;
                                unsafe {
                                    std::ptr::copy_nonoverlapping(a.as_ptr(), (a_dn_ptrs[ji] as *mut i8).add(bi * inter), inter);
                                    std::ptr::copy_nonoverlapping(ascale.as_ptr(), (sc_dn_ptrs[ji] as *mut f32).add(bi * ng_dn), ng_dn);
                                    std::ptr::copy_nonoverlapping(asum.as_ptr(), (sm_dn_ptrs[ji] as *mut i32).add(bi * ng_dn), ng_dn);
                                }
                                Ok(())
                            })?;
                            let mut dn_tasks = Vec::with_capacity(jobs_ref.len() * n_dn_c);
                            for ji in 0..jobs_ref.len() { for ci in 0..n_dn_c { dn_tasks.push((ji, ci)); } }
                            let dn_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.dn_out.as_mut_ptr() as usize).collect();
                            dn_tasks.par_iter().try_for_each(|&(ji, ci)| -> Result<()> {
                                let (exp, _) = jobs_ref[ji];
                                let jb = &bufs[ji];
                                let mut dd = exp.dn_desc;
                                dd.unit_bits = exp.dn_unit.to_bits();
                                let nt0 = ci * NT_CH;
                                let nt1 = (nt0 + NT_CH).min(nt_dn);
                                let y = unsafe { std::slice::from_raw_parts_mut(dn_ptrs[ji] as *mut f32, jb.mb * d) };
                                let pk = exp.packed.unwrap();
                                let p = lw_pbuf.unwrap().as_slice::<u8>();
                                let ts = &p[pk.off + pk.offs[1]..pk.off + pk.offs[1] + pk.lens[1]];
                                fitq2_k6::matvec_k6_range(dd, ts, &exp.dn_srow, d, inter, &jb.a_dn, &jb.sc_dn, &jb.sm_dn, y, jb.mb, nt0, nt1)
                            })?;
                            let mut acc = vec![0.0f32; m * d];
                            for (ji, &(exp, items)) in jobs_ref.iter().enumerate() {
                                let dn_out = &mut bufs[ji].dn_out;
                                for (bi, &(tok_idx, _)) in items.iter().enumerate() {
                                    let eo = &mut dn_out[bi * d..(bi + 1) * d];
                                    if let Some(os) = &exp.dn_out_signs { Self::had128_sign_cpu(eo, os, false); }
                                    let dst = &mut acc[tok_idx * d..(tok_idx + 1) * d];
                                    for j in 0..d { dst[j] += eo[j]; }
                                }
                            }
                            Ok(acc)
                        }))
                    } else { None };

                    let tv_pk0 = if vprof { Some(Instant::now()) } else { None };
                    let mut cur_slot = 0usize;
                    let mut staged_ok = enqueue_pin(stream_idxs[0], 0, &mut slot_busy, &mut slot_staged, &mut slot_exp)?;
                    if let Some(t0) = tv_pk0 { tv_pack0_us = t0.elapsed().as_micros(); }
                    gpu_us = run_gpu_experts(&gpu_buckets)?;
                    let tc = Instant::now();
                    gpu.htod_sync(sc.exp_idx_all.ptr, &flat_idx)?;
                    gpu.htod_sync(sc.exp_wts_all.ptr, &flat_wts)?;
                    for si_pos in 0..stream_idxs.len() {
                        let ci = stream_idxs[si_pos];
                        let e = cpu_buckets[ci].0;
                        let ExpertSlot::Cpu(ce) = &lw.experts[e] else { continue; };
                        let (off, nt) = offs[ci];
                        let ip = sc.exp_idx_all.ptr + (off * 4) as u64;
                        let wp = sc.exp_wts_all.ptr + (off * 4) as u64;
                        let this_staged = if staged_ok && slot_exp[cur_slot] == Some(e) {
                            gpu.wait(sc.dma_done[cur_slot], false)?;
                            slot_staged[cur_slot]
                        } else {
                            gpu.side_sync()?;
                            None
                        };
                        let mut next_slot = cur_slot;
                        let mut next_ok = false;
                        if si_pos + 1 < stream_idxs.len() {
                            next_slot = 1 - cur_slot;
                            next_ok = enqueue_pin(stream_idxs[si_pos + 1], next_slot, &mut slot_busy, &mut slot_staged, &mut slot_exp)?;
                        }
                        self.run_cpu_expert_stream_tc(gc, lw.gu_sign_in_gpu.ptr, ce, lw.pinned_cpu_buf.as_ref(), Some((sc.x_f32.ptr, sc.moe_y.ptr, ip, wp, nt, false)), this_staged, &[], &[], &mut [])?;
                        if this_staged.is_some() {
                            gpu.record(sc.comp_done[cur_slot], false)?;
                        }
                        cur_slot = next_slot;
                        staged_ok = next_ok;
                    }
                    gpu.side_sync()?;
                    gpu.sync()?;
                    if let Some(h) = avx_handle {
                        avx_acc_out = Some(h.join().expect("hybrid avx2 thread panicked")?);
                    }
                    cpu_us = tc.elapsed().as_micros();
                    Ok(())
                })?;
                if let Some(acc) = avx_acc_out {
                    gpu.htod_sync(sc.sh_out.ptr, &acc)?;
                    gpu.launch(fm.add_rows, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[
                        Arg::P(sc.moe_y.ptr), Arg::P(sc.sh_out.ptr), Arg::I((m * d) as i32),
                    ])?;
                }
                gpu.launch(fm.round_bf16, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[
                    Arg::P(sc.moe_y.ptr), Arg::I((m * d) as i32),
                ])?;
                let _ = &mut x_norm_avx;
            } else {
            // Fallback staged copy path for unpinned experts (FITQ2_PIN_CPU=0 or >10 MiB slot)
            let mut pguard = if l < SPLIT_LAYER { self.pinned_stage0.lock().unwrap() } else { self.pinned_stage1.lock().unwrap() };
            if pguard.is_none() {
                *pguard = HostBuf::new(2 * SLOT_BYTES).ok();
            }
            if let Some(pstage) = pguard.as_mut() {
                if flat_idx.len() <= 512 {
                    let pack_cpu = |dst: &mut [u8], ce: &CpuExpert| -> Option<(usize, [usize; 7])> {
                        let a256 = |x: usize| (x + 255) & !255;
                        let mut off = 0usize;
                        let mut oo = [0usize; 7];
                        let put = |dst: &mut [u8], off: &mut usize, src: &[u8]| -> Option<usize> {
                            let st = *off;
                            let en = st + src.len();
                            if en > SLOT_BYTES { return None; }
                            dst[st..en].copy_from_slice(src);
                            *off = a256(en);
                            Some(st)
                        };
                        let fb = |s: &[f32]| -> &[u8] { unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) } };
                        oo[0] = put(dst, &mut off, &ce.gu_tiles)?;
                        oo[1] = put(dst, &mut off, &ce.dn_tiles)?;
                        oo[2] = put(dst, &mut off, fb(&ce.gu_srow))?;
                        oo[3] = if let Some(s) = &ce.gu_out_signs { put(dst, &mut off, fb(s))? } else { 0 };
                        oo[4] = put(dst, &mut off, fb(&ce.dn_srow))?;
                        oo[5] = put(dst, &mut off, fb(&ce.dn_in_signs))?;
                        oo[6] = if let Some(s) = &ce.dn_out_signs { put(dst, &mut off, fb(s))? } else { 0 };
                        Some((off, oo))
                    };
                    let dev_slots = [sc.exp_stream_raw.ptr, sc.exp_stream_raw.ptr + SLOT_BYTES as u64];
                    let pbuf = pstage.as_mut_slice::<u8>();
                    let (mut hs0, mut hs1) = pbuf.split_at_mut(SLOT_BYTES);
                    let mut hslots = [&mut *hs0, &mut *hs1];
                    let mut slot_busy = [false, false];
                    let mut slot_staged: [Option<(u64, [usize; 7])>; 2] = [None, None];
                    let mut slot_exp: [Option<usize>; 2] = [None, None];
                    let enqueue_cpu = |ci: usize, s: usize, hslots: &mut [&mut [u8]; 2], sb: &mut [bool; 2], ss: &mut [Option<(u64, [usize; 7])>; 2], se: &mut [Option<usize>; 2]| -> Result<bool> {
                        let e = cpu_buckets[ci].0;
                        let ExpertSlot::Cpu(ce) = &lw.experts[e] else { return Ok(false); };
                        if let (Some(pk), Some(pbuf)) = (ce.packed, lw.pinned_cpu_buf.as_ref()) {
                            if sb[s] { gpu.wait(sc.comp_done[s], true)?; }
                            gpu.htod_side(dev_slots[s], &pbuf.as_slice::<u8>()[pk.off..pk.off + pk.len])?;
                            gpu.record(sc.dma_done[s], true)?;
                            sb[s] = true;
                            ss[s] = Some((dev_slots[s], pk.offs));
                            se[s] = Some(e);
                            return Ok(true);
                        }
                        if sb[s] { gpu.event_sync(sc.dma_done[s])?; }
                        let Some((nbytes, oo)) = pack_cpu(hslots[s], ce) else { return Ok(false); };
                        if sb[s] { gpu.wait(sc.comp_done[s], true)?; }
                        gpu.htod_side(dev_slots[s], &hslots[s][..nbytes])?;
                        gpu.record(sc.dma_done[s], true)?;
                        sb[s] = true;
                        ss[s] = Some((dev_slots[s], oo));
                        se[s] = Some(e);
                        Ok(true)
                    };
                    // 1. Kick off cpu_buckets[0] async pinned DMA BEFORE run_gpu_experts (100% hidden!)
                    let tv_pk0 = if vprof { Some(Instant::now()) } else { None };
                    let mut cur_slot = 0usize;
                    let mut staged_ok = enqueue_cpu(0, 0, &mut hslots, &mut slot_busy, &mut slot_staged, &mut slot_exp)?;
                    if let Some(t0) = tv_pk0 { tv_pack0_us = t0.elapsed().as_micros(); }
                    // 2. Run ALL GPU-resident experts (overlaps 100% with cpu_buckets[0] PCIe DMA!)
                    gpu_us = run_gpu_experts(&gpu_buckets)?;
                    let tc = Instant::now();
                    gpu.htod_sync(sc.exp_idx_all.ptr, &flat_idx)?;
                    gpu.htod_sync(sc.exp_wts_all.ptr, &flat_wts)?;
                    // 3. Ping-pong CPU experts on GPU: compute cur_slot while DMAing ci+1 into 1-cur_slot!
                    for ci in 0..cpu_buckets.len() {
                        let e = cpu_buckets[ci].0;
                        let ExpertSlot::Cpu(ce) = &lw.experts[e] else { continue; };
                        let (off, nt) = offs[ci];
                        let ip = sc.exp_idx_all.ptr + (off * 4) as u64;
                        let wp = sc.exp_wts_all.ptr + (off * 4) as u64;
                        let this_staged = if staged_ok && slot_exp[cur_slot] == Some(e) {
                            gpu.wait(sc.dma_done[cur_slot], false)?;
                            slot_staged[cur_slot]
                        } else {
                            gpu.side_sync()?;
                            None
                        };
                        let mut next_slot = cur_slot;
                        let mut next_ok = false;
                        if ci + 1 < cpu_buckets.len() {
                            next_slot = 1 - cur_slot;
                            next_ok = enqueue_cpu(ci + 1, next_slot, &mut hslots, &mut slot_busy, &mut slot_staged, &mut slot_exp)?;
                        }
                        self.run_cpu_expert_stream_tc(gc, lw.gu_sign_in_gpu.ptr, ce, lw.pinned_cpu_buf.as_ref(), Some((sc.x_f32.ptr, sc.moe_y.ptr, ip, wp, nt, false)), this_staged, &[], &[], &mut [])?;
                        if this_staged.is_some() {
                            gpu.record(sc.comp_done[cur_slot], false)?;
                        }
                        cur_slot = next_slot;
                        staged_ok = next_ok;
                    }
                    gpu.side_sync()?;
                    gpu.sync()?;
                    gpu.launch(fm.round_bf16, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[
                        Arg::P(sc.moe_y.ptr), Arg::I((m * d) as i32),
                    ])?;
                    cpu_us = tc.elapsed().as_micros();
                }
            } else {
                drop(pguard);
                gpu_us = run_gpu_experts(&gpu_buckets)?;
                let tc = Instant::now();
                if flat_idx.len() <= 512 {
                    gpu.htod_sync(sc.exp_idx_all.ptr, &flat_idx)?;
                    gpu.htod_sync(sc.exp_wts_all.ptr, &flat_wts)?;
                    for (ji, (e, _)) in cpu_buckets.iter().enumerate() {
                        if let ExpertSlot::Cpu(ce) = &lw.experts[*e] {
                            let (off, nt) = offs[ji];
                            let ip = sc.exp_idx_all.ptr + (off * 4) as u64;
                            let wp = sc.exp_wts_all.ptr + (off * 4) as u64;
                            self.run_cpu_expert_stream_tc(gc, lw.gu_sign_in_gpu.ptr, ce, lw.pinned_cpu_buf.as_ref(), Some((sc.x_f32.ptr, sc.moe_y.ptr, ip, wp, nt, false)), None, &[], &[], &mut [])?;
                        }
                    }
                    gpu.sync()?;
                }
                gpu.launch(fm.round_bf16, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[
                    Arg::P(sc.moe_y.ptr), Arg::I((m * d) as i32),
                ])?;
                cpu_us = tc.elapsed().as_micros();
            }
            }
        } else {
            let mut x_norm_h = vec![0.0f32; m * d];
            gpu.dtoh(&mut x_norm_h, sc.x_f32.ptr)?;
            gpu.sync()?;
            let mut cpu_out_buf = vec![0.0f32; m * d];
            let cpu_jobs: Vec<(&CpuExpert, &[(usize, f32)])> = cpu_buckets
                .iter()
                .map(|(e, items)| {
                    if let ExpertSlot::Cpu(ce) = &lw.experts[*e] {
                        (ce, items.as_slice())
                    } else {
                        unreachable!()
                    }
                })
                .collect();
            let gu_sign_cpu = lw.gu_sign_in_cpu.as_slice();
            let lw_pbuf = lw.pinned_cpu_buf.as_ref();
            let inter = c.inter;
            let lim = c.swiglu_limit;
            let x_norm_slice = x_norm_h.as_slice();
            std::thread::scope(|s| -> Result<()> {
                let cpu_handle = s.spawn(move || -> Result<(Vec<f32>, u128)> {
                    let tc = Instant::now();
                    // opt22: Flat non-nested rayon execution across ALL CPU experts in this layer!
                    // Eliminates nested par_iter(), per-item mid allocs, and per-expert eo.to_vec() copies.
                    let ng_gu = d / 128;
                    let gu_n = 2 * inter;
                    let ng_dn = inter / 128;
                    let mut pre_a_gu = vec![0i8; m * d];
                    let mut pre_sc_gu = vec![0.0f32; m * ng_gu];
                    let mut pre_sm_gu = vec![0i32; m * ng_gu];
                    pre_a_gu
                        .par_chunks_mut(d)
                        .zip(pre_sc_gu.par_chunks_mut(ng_gu))
                        .zip(pre_sm_gu.par_chunks_mut(ng_gu))
                        .enumerate()
                        .try_for_each(|(tok_i, ((dst_a, dst_s), dst_m))| -> Result<()> {
                            let mut x_rot = x_norm_slice[tok_i * d..(tok_i + 1) * d].to_vec();
                            Self::had128_sign_cpu(&mut x_rot, gu_sign_cpu, true);
                            let (a, ascale, asum) = fitq2_k5::quantize_a8_block128(&x_rot)?;
                            dst_a.copy_from_slice(&a);
                            dst_s.copy_from_slice(&ascale);
                            dst_m.copy_from_slice(&asum);
                            Ok(())
                        })?;

                    struct CpuJobBuf {
                        a_gu: Vec<i8>,
                        sc_gu: Vec<f32>,
                        sm_gu: Vec<i32>,
                        gu_out: Vec<f32>,
                        a_dn: Vec<i8>,
                        sc_dn: Vec<f32>,
                        sm_dn: Vec<i32>,
                        dn_out: Vec<f32>,
                        mb: usize,
                    }
                    let mut bufs: Vec<CpuJobBuf> = Vec::with_capacity(cpu_jobs.len());
                    let all_small = cpu_jobs.iter().all(|&(_, items)| items.len() <= 8);
                    if all_small && !cpu_jobs.is_empty() {
                        for &(_, items) in &cpu_jobs {
                            let mb = items.len();
                            let mut a_gu = Vec::with_capacity(mb * d);
                            let mut sc_gu = Vec::with_capacity(mb * ng_gu);
                            let mut sm_gu = Vec::with_capacity(mb * ng_gu);
                            for &(tok_idx, _) in items {
                                a_gu.extend_from_slice(&pre_a_gu[tok_idx * d..(tok_idx + 1) * d]);
                                sc_gu.extend_from_slice(&pre_sc_gu[tok_idx * ng_gu..(tok_idx + 1) * ng_gu]);
                                sm_gu.extend_from_slice(&pre_sm_gu[tok_idx * ng_gu..(tok_idx + 1) * ng_gu]);
                            }
                            bufs.push(CpuJobBuf {
                                a_gu, sc_gu, sm_gu,
                                gu_out: vec![0.0f32; mb * gu_n],
                                a_dn: vec![0i8; mb * inter],
                                sc_dn: vec![0.0f32; mb * ng_dn],
                                sm_dn: vec![0i32; mb * ng_dn],
                                dn_out: vec![0.0f32; mb * d],
                                mb,
                            });
                        }
                        const NT_CHUNK_FLAT: usize = 4;
                        let nt_gu_total = gu_n / 16;
                        let nt_dn_total = d / 16;
                        let n_gu_chunks = nt_gu_total.div_ceil(NT_CHUNK_FLAT);
                        let n_dn_chunks = nt_dn_total.div_ceil(NT_CHUNK_FLAT);

                        // 1. Flat parallel gate_up across ALL experts & tiles
                        let mut gu_tasks: Vec<(usize, usize)> = Vec::with_capacity(cpu_jobs.len() * n_gu_chunks);
                        for ji in 0..cpu_jobs.len() {
                            for ci in 0..n_gu_chunks { gu_tasks.push((ji, ci)); }
                        }
                        let gu_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.gu_out.as_mut_ptr() as usize).collect();
                        gu_tasks.par_iter().try_for_each(|&(ji, ci)| -> Result<()> {
                            let (exp, _) = cpu_jobs[ji];
                            let jb = &bufs[ji];
                            let mut gu_desc = exp.gu_desc;
                            gu_desc.unit_bits = exp.gu_unit.to_bits();
                            let nt0 = ci * NT_CHUNK_FLAT;
                            let nt1 = (nt0 + NT_CHUNK_FLAT).min(nt_gu_total);
                            let y = unsafe { std::slice::from_raw_parts_mut(gu_ptrs[ji] as *mut f32, jb.mb * gu_n) };
                            let gu_tiles_s: &[u8] = if let Some(pk) = exp.packed {
                                let p = lw_pbuf.unwrap().as_slice::<u8>();
                                &p[pk.off + pk.offs[0]..pk.off + pk.offs[0] + pk.lens[0]]
                            } else {
                                &exp.gu_tiles
                            };
                            fitq2_k6::matvec_k6_range(gu_desc, gu_tiles_s, &exp.gu_srow, gu_n, d, &jb.a_gu, &jb.sc_gu, &jb.sm_gu, y, jb.mb, nt0, nt1)
                        })?;

                        // 2. Flat parallel (gu_out unrot + SwiGLU + dn_in rot + A8 quant) across ALL (expert, tok)
                        let mut mid_tasks: Vec<(usize, usize, f32)> = Vec::new();
                        for (ji, &(_, items)) in cpu_jobs.iter().enumerate() {
                            for (bi, &(_, wt)) in items.iter().enumerate() { mid_tasks.push((ji, bi, wt)); }
                        }
                        let a_dn_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.a_dn.as_mut_ptr() as usize).collect();
                        let sc_dn_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.sc_dn.as_mut_ptr() as usize).collect();
                        let sm_dn_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.sm_dn.as_mut_ptr() as usize).collect();
                        mid_tasks.par_iter().try_for_each(|&(ji, bi, wt)| -> Result<()> {
                            let (exp, _) = cpu_jobs[ji];
                            let row = unsafe { std::slice::from_raw_parts_mut((gu_ptrs[ji] as *mut f32).add(bi * gu_n), gu_n) };
                            if let Some(os) = &exp.gu_out_signs {
                                Self::had128_sign_cpu(row, os, false);
                            }
                            let mut mid_arr = [0.0f32; 4096];
                            let mid = if inter <= 4096 { &mut mid_arr[..inter] } else { return Err(anyhow::anyhow!("inter > 4096")); };
                            for j in 0..inter {
                                let g = row[j].min(lim);
                                let u = row[inter + j].clamp(-lim, lim);
                                mid[j] = dsx_core::numerics::round_bf16(dsx_core::numerics::silu(g) * u * wt);
                            }
                            Self::had128_sign_cpu(mid, &exp.dn_in_signs, true);
                            let (a, ascale, asum) = fitq2_k5::quantize_a8_block128(mid)?;
                            unsafe {
                                std::ptr::copy_nonoverlapping(a.as_ptr(), (a_dn_ptrs[ji] as *mut i8).add(bi * inter), inter);
                                std::ptr::copy_nonoverlapping(ascale.as_ptr(), (sc_dn_ptrs[ji] as *mut f32).add(bi * ng_dn), ng_dn);
                                std::ptr::copy_nonoverlapping(asum.as_ptr(), (sm_dn_ptrs[ji] as *mut i32).add(bi * ng_dn), ng_dn);
                            }
                            Ok(())
                        })?;

                        // 3. Flat parallel down across ALL experts & tiles
                        let mut dn_tasks: Vec<(usize, usize)> = Vec::with_capacity(cpu_jobs.len() * n_dn_chunks);
                        for ji in 0..cpu_jobs.len() {
                            for ci in 0..n_dn_chunks { dn_tasks.push((ji, ci)); }
                        }
                        let dn_ptrs: Vec<usize> = bufs.iter_mut().map(|b| b.dn_out.as_mut_ptr() as usize).collect();
                        dn_tasks.par_iter().try_for_each(|&(ji, ci)| -> Result<()> {
                            let (exp, _) = cpu_jobs[ji];
                            let jb = &bufs[ji];
                            let mut dn_desc = exp.dn_desc;
                            dn_desc.unit_bits = exp.dn_unit.to_bits();
                            let nt0 = ci * NT_CHUNK_FLAT;
                            let nt1 = (nt0 + NT_CHUNK_FLAT).min(nt_dn_total);
                            let y = unsafe { std::slice::from_raw_parts_mut(dn_ptrs[ji] as *mut f32, jb.mb * d) };
                            let dn_tiles_s: &[u8] = if let Some(pk) = exp.packed {
                                let p = lw_pbuf.unwrap().as_slice::<u8>();
                                &p[pk.off + pk.offs[1]..pk.off + pk.offs[1] + pk.lens[1]]
                            } else {
                                &exp.dn_tiles
                            };
                            fitq2_k6::matvec_k6_range(dn_desc, dn_tiles_s, &exp.dn_srow, d, inter, &jb.a_dn, &jb.sc_dn, &jb.sm_dn, y, jb.mb, nt0, nt1)
                        })?;

                        // 4. Unrot & accumulate directly into acc (zero eo.to_vec()!)
                        let mut acc = vec![0.0f32; m * d];
                        for (ji, &(exp, items)) in cpu_jobs.iter().enumerate() {
                            let dn_out = &mut bufs[ji].dn_out;
                            for (bi, &(tok_idx, _)) in items.iter().enumerate() {
                                let eo = &mut dn_out[bi * d..(bi + 1) * d];
                                if let Some(os) = &exp.dn_out_signs {
                                    Self::had128_sign_cpu(eo, os, false);
                                }
                                let dst = &mut acc[tok_idx * d..(tok_idx + 1) * d];
                                for j in 0..d { dst[j] += eo[j]; }
                            }
                        }
                        return Ok((acc, tc.elapsed().as_micros()));
                    }

                    let pa_ref = pre_a_gu.as_slice();
                    let ps_ref = pre_sc_gu.as_slice();
                    let pm_ref = pre_sm_gu.as_slice();
                    let mut acc = vec![0.0f32; m * d];
                    let partials: Vec<Result<Vec<(usize, Vec<f32>)>>> = cpu_jobs
                        .par_iter()
                        .map(|&(ce, items)| {
                            Self::run_cpu_expert_bucket(d, inter, lim, ce, lw_pbuf, pa_ref, ps_ref, pm_ref, items)
                        })
                        .collect();
                    for p in partials {
                        for (tok_idx, eo) in p? {
                            let dst = &mut acc[tok_idx * d..(tok_idx + 1) * d];
                            for j in 0..d {
                                dst[j] += eo[j];
                            }
                        }
                    }
                    Ok((acc, tc.elapsed().as_micros()))
                });

                gpu_us = run_gpu_experts(&gpu_buckets)?;
                let (c_acc, c_us) = cpu_handle.join().expect("cpu expert thread panicked")?;
                cpu_out_buf = c_acc;
                cpu_us = c_us;
                Ok(())
            })?;
            // Upload CPU partial into sc.sh_out (already added!) and combine + BF16 round ON GPU (zero moe_y D2H!)
            gpu.htod_sync(sc.sh_out.ptr, &cpu_out_buf)?;
            gpu.launch(fm.add_rows, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(sc.moe_y.ptr), Arg::P(sc.sh_out.ptr), Arg::I((m * d) as i32),
            ])?;
            gpu.launch(fm.round_bf16, (((m * d) as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(sc.moe_y.ptr), Arg::I((m * d) as i32),
            ])?;
        }
        st_local.expert_gpu_us += gpu_us;
        st_local.expert_cpu_us += cpu_us;

        let t_hc3 = Instant::now();
        gpu.launch(
            fm.hc_post, ((d as u32).div_ceil(256), m as u32, 1), 256, 0,
            &[Arg::P(sc.h_buf.ptr), Arg::P(sc.moe_y.ptr), Arg::P(sc.hc_mix_f.ptr), Arg::I(d as i32)],
        )?;
        if !skip_h_download {
            let mut f_mix_24 = vec![0.0f32; m * 24];
            gpu.dtoh(h_batch, sc.h_buf.ptr)?;
            gpu.dtoh(&mut f_mix_24, sc.hc_mix_f.ptr)?;
            gpu.sync()?;
            for i in 0..m {
                pre_mix_batch[i * hc..(i + 1) * hc].copy_from_slice(&f_mix_24[i * 24..i * 24 + hc]);
            }
        }
        st_local.hc_us += t_hc3.elapsed().as_micros();

        // Commit stats delta
        let mut gs = self.stats.lock().unwrap();
        gs.gpu_expert_hits += st_local.gpu_expert_hits;
        gs.cpu_expert_hits += st_local.cpu_expert_hits;
        gs.engram_rows += st_local.engram_rows;
        gs.dense_us += st_local.dense_us;
        gs.attn_us += st_local.attn_us;
        gs.expert_gpu_us += st_local.expert_gpu_us;
        gs.expert_cpu_us += st_local.expert_cpu_us;
        gs.engram_us += st_local.engram_us;
        gs.hc_us += st_local.hc_us;
        drop(gs);
        if let Some(t0) = tv_l0 {
            let ltot = t0.elapsed().as_micros();
            let lsum = st_local.dense_us + st_local.attn_us + st_local.expert_gpu_us + st_local.expert_cpu_us + st_local.engram_us + st_local.hc_us;
            if std::env::var("FITQ2_VERIFY_PROF").ok().as_deref() == Some("2") || ltot > 4500 {
                eprintln!(
                    "  vlayer l={l:2} tot={:.2} sum={:.2} unacc={:.2} rt={:.2} pk0={:.2} gexp={tv_gpu_exps} miss={tv_misses} | d={:.2} a={:.2} eg={:.2} ec={:.2} eng={:.2} hc={:.2}",
                    ltot as f64 / 1000.0, lsum as f64 / 1000.0, (ltot as i128 - lsum as i128) as f64 / 1000.0,
                    tv_route_us as f64 / 1000.0, tv_pack0_us as f64 / 1000.0,
                    st_local.dense_us as f64 / 1000.0, st_local.attn_us as f64 / 1000.0,
                    st_local.expert_gpu_us as f64 / 1000.0, st_local.expert_cpu_us as f64 / 1000.0,
                    st_local.engram_us as f64 / 1000.0, st_local.hc_us as f64 / 1000.0,
                );
            }
        }
        Ok(())
    }

    /// Run a full forward pass for a chunk of `tokens` from 1 stream (prefill) or 1 token each from `B` streams (decode).
    /// Returns logits `[M, vocab]` only if `need_logits` is true (always on GPU 1 `lm_head`!).
    pub fn forward_batch(
        &self,
        states: &mut [&mut CudaState],
        tokens: &[u32],
        same_stream_seq: bool,
        need_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let m = tokens.len();
        debug_assert!(m >= 1 && m <= MAX_CHUNK);
        let c = &self.cfg;
        let d = c.dim;
        let hc = c.hc;
        let pos0 = states[0].pos;

        // Append engram history + build initial h_batch
        let mut h_batch = vec![0.0f32; m * hc * d];
        let mut pre_mix_batch = vec![0.0f32; m * hc];
        for i in 0..m {
            let tok = tokens[i];
            if same_stream_seq {
                states[0].engram_hist.push(self.token_map[tok as usize] as i64);
            } else {
                states[i].engram_hist.push(self.token_map[tok as usize] as i64);
            }
            let mut e = self.embed[tok as usize * d..(tok as usize + 1) * d].to_vec();
            round_bf16_slice(&mut e);
            for k in 0..hc {
                h_batch[(i * hc + k) * d..(i * hc + k + 1) * d].copy_from_slice(&e);
            }
            pre_mix_batch[i * hc] = 1.0;
        }

        // Layers 0..SPLIT_LAYER on GPU 0, SPLIT_LAYER..40 on GPU 1
        for l in 0..c.n_layers {
            self.run_layer_batch(l, states, &mut h_batch, &mut pre_mix_batch, pos0, same_stream_seq)?;
        }

        // Advance pos
        if same_stream_seq {
            states[0].pos += m;
        } else {
            for s in states.iter_mut() {
                s.pos += 1;
            }
        }

        {
            let mut gs = self.stats.lock().unwrap();
            if same_stream_seq {
                gs.prefill_tokens += m as u64;
            } else {
                gs.steps += 1;
            }
        }

        if !need_logits {
            return Ok(None);
        }

        // Final norm + lm_head on GPU 1 (FP16 Tensor Cores!)
        let (gpu, fm, sc) = (&self.g1.gpu, &self.g1.fm, &self.g1.sc);
        // Only compute logits for the last token if prefill (same_stream_seq), else all m streams
        let (rows, start_i) = if same_stream_seq { (1usize, m - 1) } else { (m, 0) };
        let mut x_out = vec![0.0f32; rows * d];
        for ri in 0..rows {
            let i = start_i + ri;
            let mut x = hc_pre_pub(c, &h_batch[i * hc * d..(i + 1) * hc * d], &pre_mix_batch[i * hc..(i + 1) * hc]);
            rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
            x_out[ri * d..(ri + 1) * d].copy_from_slice(&x);
        }
        gpu.htod_sync(sc.x_f32.ptr, &x_out)?;
        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, sc.lm_head.as_ref().unwrap(), sc.logits.ptr, rows)?;
        let mut logits = vec![0.0f32; rows * c.vocab];
        gpu.dtoh(&mut logits, sc.logits.ptr)?;
        gpu.sync()?;
        Ok(Some(logits))
    }

    /// opt31: Decode-only greedy forward — runs GPU argmax (32 B D2H instead of 4.13 MB logits D2H + CPU scan!).
    pub fn forward_batch_greedy(&self, states: &mut [&mut CudaState], tokens: &[u32]) -> Result<Vec<u32>> {
        let m = tokens.len();
        debug_assert!(m >= 1 && m <= 8);
        let c = &self.cfg;
        let d = c.dim;
        let hc = c.hc;
        let pos0 = states[0].pos;
        let mut h_batch = vec![0.0f32; m * hc * d];
        let mut pre_mix_batch = vec![0.0f32; m * hc];
        for i in 0..m {
            let tok = tokens[i];
            states[i].engram_hist.push(self.token_map[tok as usize] as i64);
            let mut e = self.embed[tok as usize * d..(tok as usize + 1) * d].to_vec();
            round_bf16_slice(&mut e);
            for k in 0..hc {
                h_batch[(i * hc + k) * d..(i * hc + k + 1) * d].copy_from_slice(&e);
            }
            pre_mix_batch[i * hc] = 1.0;
        }
        for l in 0..c.n_layers {
            self.run_layer_batch(l, states, &mut h_batch, &mut pre_mix_batch, pos0, false)?;
        }
        for s in states.iter_mut() {
            s.pos += 1;
        }
        {
            self.stats.lock().unwrap().steps += 1;
        }
        let (gpu, fm, sc) = (&self.g1.gpu, &self.g1.fm, &self.g1.sc);
        let mut x_out = vec![0.0f32; m * d];
        for i in 0..m {
            let mut x = hc_pre_pub(c, &h_batch[i * hc * d..(i + 1) * hc * d], &pre_mix_batch[i * hc..(i + 1) * hc]);
            rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
            x_out[i * d..(i + 1) * d].copy_from_slice(&x);
        }
        gpu.htod_sync(sc.x_f32.ptr, &x_out)?;
        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, sc.lm_head.as_ref().unwrap(), sc.logits.ptr, m)?;
        gpu.launch(
            fm.argmax_rows_f32,
            (m as u32, 1, 1),
            256,
            0,
            &[Arg::P(sc.logits.ptr), Arg::P(sc.exp_idx.ptr), Arg::I(c.vocab as i32)],
        )?;
        let mut ids = vec![0u32; m];
        gpu.dtoh(&mut ids, sc.exp_idx.ptr)?;
        gpu.sync()?;
        Ok(ids)
    }

    /// Zero-PCIe GPU-side `dtod` snapshot of `CudaState` window slots overwritten by `t <= 8` tokens at `st.pos`.
    pub fn snap_verify(&self, st: &CudaState, t: usize) -> Result<VerifySnap> {
        self.snap_verify_slot(st, 0, t)
    }

    pub fn snap_verify_slot(&self, st: &CudaState, slot_idx: usize, t: usize) -> Result<VerifySnap> {
        anyhow::ensure!(slot_idx < 8 && t <= 8, "snap_verify_slot out of range: slot={slot_idx} t={t}");
        let c = &self.cfg;
        let hd = c.head_dim;
        let row_b = hd * 2;
        let p0 = st.pos;
        let mut comp_len = Vec::with_capacity(c.n_layers);
        let mut idx_k_len = Vec::with_capacity(c.n_layers);
        let mut comp_carry_saved = Vec::with_capacity(c.n_layers);
        for l in 0..c.n_layers {
            let gc = if l < SPLIT_LAYER { &self.g0 } else { &self.g1 };
            let local_l = if l < SPLIT_LAYER { l } else { l - SPLIT_LAYER };
            let ls = &st.layers[l];
            let dst_base = gc.sc.snap_win.ptr + ((slot_idx * 20 + local_l) * 8 * row_b) as u64;
            for r in 0..t {
                let slot = (p0 + r) % WIN_CAP;
                gc.gpu.dtod(dst_base + (r * row_b) as u64, ls.win_kv.ptr + (slot * row_b) as u64, row_b)?;
            }
            comp_len.push(ls.comp_len);
            idx_k_len.push(ls.idx_k_len);
            comp_carry_saved.push(match (&ls.comp_kv_prev, &ls.comp_sc_prev) {
                (Some(k), Some(s)) => Some((k.clone(), s.clone())),
                _ => None,
            });
        }
        Ok(VerifySnap {
            p0,
            t,
            engram_len: st.engram_hist.len(),
            comp_len,
            idx_k_len,
            comp_carry_saved,
            comp_carry_hist: vec![Vec::new(); c.n_layers],
        })
    }

    /// Rewind `st` to keep only the first `k` tokens (`1 <= k <= snap.t`) using zero-PCIe GPU-side `dtod` copies.
    pub fn keep_verify(&self, st: &mut CudaState, snap: &VerifySnap, k: usize) -> Result<()> {
        self.keep_verify_slot(st, 0, snap, k)
    }

    pub fn keep_verify_slot(&self, st: &mut CudaState, slot_idx: usize, snap: &VerifySnap, k: usize) -> Result<()> {
        anyhow::ensure!(slot_idx < 8 && k <= snap.t, "keep_verify_slot slot={slot_idx} k={k} > snap.t={}", snap.t);
        let c = &self.cfg;
        let hd = c.head_dim;
        let row_b = hd * 2;
        let p0 = snap.p0;
        for l in 0..c.n_layers {
            let lw = &self.layers[l];
            let gc = if l < SPLIT_LAYER { &self.g0 } else { &self.g1 };
            let local_l = if l < SPLIT_LAYER { l } else { l - SPLIT_LAYER };
            let ls = &mut st.layers[l];
            if k < snap.t {
                let src_base = gc.sc.snap_win.ptr + ((slot_idx * 20 + local_l) * 8 * row_b) as u64;
                for r in k..snap.t {
                    let slot = (p0 + r) % WIN_CAP;
                    gc.gpu.dtod(ls.win_kv.ptr + (slot * row_b) as u64, src_base + (r * row_b) as u64, row_b)?;
                }
            }
            if lw.is_kv_src && lw.ratio > 0 {
                let emitted = (p0..p0 + k).filter(|p| (p + 1) % lw.ratio == 0).count();
                ls.comp_len = snap.comp_len[l] + emitted;
                if lw.is_idx_src {
                    ls.idx_k_len = snap.idx_k_len[l] + emitted;
                }
                if lw.ratio == 2 {
                    if k == 0 {
                        if let Some((ref kv, ref sc)) = snap.comp_carry_saved[l] {
                            ls.comp_kv_prev.as_mut().unwrap().copy_from_slice(kv);
                            ls.comp_sc_prev.as_mut().unwrap().copy_from_slice(sc);
                        }
                    } else if (p0 + k - 1) % 2 == 0 {
                        if let Some((_, kv, sc)) = snap.comp_carry_hist[l].iter().find(|(r, _, _)| *r == k - 1) {
                            ls.comp_kv_prev.as_mut().unwrap().copy_from_slice(kv);
                            ls.comp_sc_prev.as_mut().unwrap().copy_from_slice(sc);
                        }
                    }
                }
            }
        }
        st.engram_hist.truncate(snap.engram_len + k);
        st.pos = p0 + k;
        Ok(())
    }

    /// Causal single-stream multi-token speculative verify pass (`m = 1..=8`): returns greedy argmax
    /// for EVERY row `0..m`, optional `TapCapture`, and a `VerifySnap` for `keep_verify(st, &snap, k)`.
    pub fn forward_verify_greedy(
        &self,
        st: &mut CudaState,
        tokens: &[u32],
        mut taps: Option<&mut TapCapture>,
    ) -> Result<(Vec<u32>, VerifySnap)> {
        let m = tokens.len();
        anyhow::ensure!(m >= 1 && m <= 8, "forward_verify_greedy expects 1..=8 tokens, got {m}");
        let tv_all = Instant::now();
        let mut snap = self.snap_verify(st, m)?;
        let tv_snap_ms = tv_all.elapsed().as_secs_f64() * 1000.0;
        let c = &self.cfg;
        let d = c.dim;
        let hc = c.hc;
        let pos0 = st.pos;
        if let Some(ref mut tc) = taps {
            tc.clear();
        }
        let mut h_batch = vec![0.0f32; m * hc * d];
        let mut pre_mix_batch = vec![0.0f32; m * hc];
        for i in 0..m {
            let tok = tokens[i];
            st.engram_hist.push(self.token_map[tok as usize] as i64);
            let mut e = self.embed[tok as usize * d..(tok as usize + 1) * d].to_vec();
            round_bf16_slice(&mut e);
            for k in 0..hc {
                h_batch[(i * hc + k) * d..(i * hc + k + 1) * d].copy_from_slice(&e);
            }
            pre_mix_batch[i * hc] = 1.0;
        }
        let tv_l = Instant::now();
        let async_eng = std::env::var("FITQ2_ASYNC_ENGRAM").ok().as_deref() != Some("0") && !c.engram_layers.is_empty();
        if async_eng {
            let mut eng_layers_sorted: Vec<usize> = c.engram_layers.iter().copied().filter(|&el| el < c.n_layers && self.layers[el].is_engram).collect();
            eng_layers_sorted.sort_unstable();
            let hist_snap = st.engram_hist.clone();
            let eng_cfg = &self.cfg;
            let eng_mult = &self.engram_multipliers;
            let eng_primes = &self.engram_primes;
            let eng_tables = &self.engram_tables;
            let (tx, rx) = std::sync::mpsc::channel::<Result<(usize, usize, Vec<f32>)>>();
            std::thread::scope(|s| -> Result<()> {
                let pf_handle = s.spawn(move || {
                    for el in eng_layers_sorted {
                        let res = Self::fetch_engram_rows_parts(eng_cfg, eng_mult, eng_primes, eng_tables, el, &hist_snap, m)
                            .map(|(un, buf)| (el, un, buf));
                        if tx.send(res).is_err() {
                            break;
                        }
                    }
                });
                let mut loop_res: Result<()> = Ok(());
                for l in 0..c.n_layers {
                    let pf = if self.layers[l].is_engram {
                        match rx.recv() {
                            Ok(Ok((el, un, buf))) if el == l => Some((un, buf)),
                            Ok(Ok(_)) => None,
                            Ok(Err(e)) => {
                                loop_res = Err(e);
                                break;
                            }
                            Err(_) => None,
                        }
                    } else {
                        None
                    };
                    let ch = if self.layers[l].is_kv_src && self.layers[l].ratio == 2 {
                        Some(&mut snap.comp_carry_hist[l])
                    } else {
                        None
                    };
                    let tp = taps.as_deref_mut();
                    let pf_ref = pf.as_ref().map(|(un, buf)| (*un, buf.as_slice()));
                    if let Err(e) = self.run_layer_batch_tap(l, &mut [st], &mut h_batch, &mut pre_mix_batch, pos0, true, tp, ch, pf_ref) {
                        loop_res = Err(e);
                        break;
                    }
                }
                drop(rx);
                let _ = pf_handle.join();
                loop_res
            })?;
        } else {
            for l in 0..c.n_layers {
                let ch = if self.layers[l].is_kv_src && self.layers[l].ratio == 2 {
                    Some(&mut snap.comp_carry_hist[l])
                } else {
                    None
                };
                let tp = taps.as_deref_mut();
                self.run_layer_batch_tap(l, &mut [st], &mut h_batch, &mut pre_mix_batch, pos0, true, tp, ch, None)?;
            }
        }
        let tv_layers_ms = tv_l.elapsed().as_secs_f64() * 1000.0;
        st.pos += m;
        {
            self.stats.lock().unwrap().steps += 1;
        }
        let tv_h = Instant::now();
        let (gpu, fm, sc) = (&self.g1.gpu, &self.g1.fm, &self.g1.sc);
        let mut x_out = vec![0.0f32; m * d];
        for i in 0..m {
            let mut x = hc_pre_pub(c, &h_batch[i * hc * d..(i + 1) * hc * d], &pre_mix_batch[i * hc..(i + 1) * hc]);
            rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
            x_out[i * d..(i + 1) * d].copy_from_slice(&x);
        }
        if let Some(ref mut tc) = taps {
            if tc.want_last_hidden {
                tc.last_hidden = x_out.clone();
            }
        }
        gpu.htod_sync(sc.x_f32.ptr, &x_out)?;
        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, sc.lm_head.as_ref().unwrap(), sc.logits.ptr, m)?;
        gpu.launch(
            fm.argmax_rows_f32,
            (m as u32, 1, 1),
            256,
            0,
            &[Arg::P(sc.logits.ptr), Arg::P(sc.exp_idx.ptr), Arg::I(c.vocab as i32)],
        )?;
        let mut ids = vec![0u32; m];
        gpu.dtoh(&mut ids, sc.exp_idx.ptr)?;
        gpu.sync()?;
        if std::env::var_os("FITQ2_VERIFY_PROF").is_some() {
            let tv_head_ms = tv_h.elapsed().as_secs_f64() * 1000.0;
            eprintln!("verify-prof m={m} snap={tv_snap_ms:.2}ms layers={tv_layers_ms:.2}ms head={tv_head_ms:.2}ms total={:.2}ms", tv_all.elapsed().as_secs_f64() * 1000.0);
        }
        Ok((ids, snap))
    }

    /// Batched causal speculative verify pass across `B` streams (`B = 1..=8`), each with `k_tok` tokens (`1..=6`, `B * k_tok <= 48`).
    pub fn forward_verify_batch_greedy(
        &self,
        states: &mut [&mut CudaState],
        tokens_per_stream: &[Vec<u32>],
        mut taps: Option<&mut TapCapture>,
    ) -> Result<(Vec<Vec<u32>>, Vec<VerifySnap>)> {
        let b = states.len();
        anyhow::ensure!(b >= 1 && b <= 8 && tokens_per_stream.len() == b, "forward_verify_batch_greedy invalid B={b}");
        let k_tok = tokens_per_stream[0].len();
        anyhow::ensure!(k_tok >= 1 && k_tok <= 8, "k_tok={k_tok} out of 1..=8");
        for si in 0..b {
            anyhow::ensure!(tokens_per_stream[si].len() == k_tok, "stream {si} len {} != {k_tok}", tokens_per_stream[si].len());
        }
        let m = b * k_tok;
        anyhow::ensure!(m <= MAX_CHUNK, "m={m} > MAX_CHUNK");

        let mut snaps = Vec::with_capacity(b);
        for si in 0..b {
            snaps.push(self.snap_verify_slot(states[si], si, k_tok)?);
        }
        let c = &self.cfg;
        let d = c.dim;
        let hc = c.hc;
        if let Some(ref mut tc) = taps {
            tc.clear();
        }
        let mut h_batch = vec![0.0f32; m * hc * d];
        let mut pre_mix_batch = vec![0.0f32; m * hc];
        for si in 0..b {
            for r in 0..k_tok {
                let tok = tokens_per_stream[si][r];
                states[si].engram_hist.push(self.token_map[tok as usize] as i64);
                let row = si * k_tok + r;
                let mut e = self.embed[tok as usize * d..(tok as usize + 1) * d].to_vec();
                round_bf16_slice(&mut e);
                for k in 0..hc {
                    h_batch[(row * hc + k) * d..(row * hc + k + 1) * d].copy_from_slice(&e);
                }
                pre_mix_batch[row * hc] = 1.0;
            }
        }
        for l in 0..c.n_layers {
            let tp = taps.as_deref_mut();
            self.run_layer_batch_tap_ex(
                l, states, &mut h_batch, &mut pre_mix_batch,
                states[0].pos, false, tp, None, None, Some(&mut snaps),
            )?;
        }
        for si in 0..b {
            states[si].pos += k_tok;
        }
        {
            self.stats.lock().unwrap().steps += 1;
        }

        let (gpu, fm, sc) = (&self.g1.gpu, &self.g1.fm, &self.g1.sc);
        let mut x_out = vec![0.0f32; m * d];
        for i in 0..m {
            let mut x = hc_pre_pub(c, &h_batch[i * hc * d..(i + 1) * hc * d], &pre_mix_batch[i * hc..(i + 1) * hc]);
            rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
            x_out[i * d..(i + 1) * d].copy_from_slice(&x);
        }
        if let Some(ref mut tc) = taps {
            if tc.want_last_hidden {
                tc.last_hidden = x_out.clone();
            }
        }
        let mut all_ids = vec![0u32; m];
        let mut r0 = 0usize;
        while r0 < m {
            let ch = (m - r0).min(8);
            gpu.htod_sync(sc.x_f32.ptr, &x_out[r0 * d..(r0 + ch) * d])?;
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, sc.lm_head.as_ref().unwrap(), sc.logits.ptr, ch)?;
            gpu.launch(
                fm.argmax_rows_f32,
                (ch as u32, 1, 1),
                256,
                0,
                &[Arg::P(sc.logits.ptr), Arg::P(sc.exp_idx.ptr), Arg::I(c.vocab as i32)],
            )?;
            gpu.dtoh(&mut all_ids[r0..r0 + ch], sc.exp_idx.ptr)?;
            gpu.sync()?;
            r0 += ch;
        }
        let mut preds = Vec::with_capacity(b);
        for si in 0..b {
            preds.push(all_ids[si * k_tok..(si + 1) * k_tok].to_vec());
        }
        Ok((preds, snaps))
    }

    /// Run `g1.sc.lm_head` on `rows <= 8` hidden states `[rows, dim]` f32 on GPU 1 and write logits `[rows, vocab]` f32 to `out_ptr`.
    pub(crate) fn run_lm_head_f32(&self, x_ptr: u64, out_ptr: u64, rows: usize) -> Result<()> {
        let (gpu, fm, sc) = (&self.g1.gpu, &self.g1.fm, &self.g1.sc);
        gemm_f32_via_f16(gpu, fm, sc, x_ptr, sc.lm_head.as_ref().unwrap(), out_ptr, rows)
    }

    /// Causal single-stream chunk prefill with optional `TapCapture` (used to warm DSpark / DFly2 right after prefill).
    pub fn prefill_chunk_tap(
        &self,
        st: &mut CudaState,
        tokens: &[u32],
        need_logits: bool,
        mut taps: Option<&mut TapCapture>,
    ) -> Result<Option<Vec<f32>>> {
        let m = tokens.len();
        debug_assert!(m >= 1 && m <= MAX_CHUNK);
        let c = &self.cfg;
        let d = c.dim;
        let hc = c.hc;
        let pos0 = st.pos;
        if let Some(ref mut tc) = taps {
            tc.clear();
        }
        let mut h_batch = vec![0.0f32; m * hc * d];
        let mut pre_mix_batch = vec![0.0f32; m * hc];
        for i in 0..m {
            let tok = tokens[i];
            st.engram_hist.push(self.token_map[tok as usize] as i64);
            let mut e = self.embed[tok as usize * d..(tok as usize + 1) * d].to_vec();
            round_bf16_slice(&mut e);
            for k in 0..hc {
                h_batch[(i * hc + k) * d..(i * hc + k + 1) * d].copy_from_slice(&e);
            }
            pre_mix_batch[i * hc] = 1.0;
        }
        for l in 0..c.n_layers {
            let tp = taps.as_deref_mut();
            self.run_layer_batch_tap(l, &mut [st], &mut h_batch, &mut pre_mix_batch, pos0, true, tp, None, None)?;
        }
        st.pos += m;
        {
            self.stats.lock().unwrap().prefill_tokens += m as u64;
        }
        let want_lh = taps.as_ref().is_some_and(|tc| tc.want_last_hidden);
        if !need_logits && !want_lh {
            return Ok(None);
        }
        let (gpu, fm, sc) = (&self.g1.gpu, &self.g1.fm, &self.g1.sc);
        let (rows, start_i) = if want_lh { (m, 0) } else { (1usize, m - 1) };
        let mut x_out = vec![0.0f32; rows * d];
        for ri in 0..rows {
            let i = start_i + ri;
            let mut x = hc_pre_pub(c, &h_batch[i * hc * d..(i + 1) * hc * d], &pre_mix_batch[i * hc..(i + 1) * hc]);
            rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
            x_out[ri * d..(ri + 1) * d].copy_from_slice(&x);
        }
        if let Some(ref mut tc) = taps {
            if tc.want_last_hidden {
                tc.last_hidden = x_out.clone();
            }
        }
        if !need_logits {
            return Ok(None);
        }
        let last_off = if want_lh { (m - 1) * d } else { 0 };
        gpu.htod_sync(sc.x_f32.ptr, &x_out[last_off..last_off + d])?;
        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, sc.lm_head.as_ref().unwrap(), sc.logits.ptr, 1)?;
        let mut logits = vec![0.0f32; c.vocab];
        gpu.dtoh(&mut logits, sc.logits.ptr)?;
        gpu.sync()?;
        Ok(Some(logits))
    }
}

pub fn greedy(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

/// Gate 1: short single-stream greedy generation on 2× RTX 2080 Ti.
pub fn generate_cuda(m: &Fitq2CudaModel, prompt: &[u32], n: usize) -> Result<(Vec<u32>, f64, Vec<f64>)> {
    let mut st = CudaState::new(m, prompt.len() + n + 64)?;
    let t0 = Instant::now();
    let mut last_logits = Vec::new();
    for (ci, chunk) in prompt.chunks(MAX_CHUNK).enumerate() {
        let is_last = (ci + 1) * MAX_CHUNK >= prompt.len();
        if let Some(l) = m.forward_batch(&mut [&mut st], chunk, true, is_last)? {
            last_logits = l;
        }
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut out = Vec::with_capacity(n);
    let mut step_ms = Vec::with_capacity(n);
    for _ in 0..n {
        let next = greedy(&last_logits);
        out.push(next);
        let t = Instant::now();
        last_logits = m.forward_batch(&mut [&mut st], &[next], false, true)?.unwrap();
        step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    Ok((out, prefill_ms, step_ms))
}

/// Helper: run pre-MoE part of layer `l` on one chunk of `m` tokens from one stream,
/// returning `(x_norm_h [m*d], sh_out_h [m*d], gate_logits_h [m*E], f_pre [m*hc], f_post [m*hc], f_comb [m*hc*hc])`.
#[derive(Clone, Copy)]
struct GpuResChunk {
    h_ptr: u64,        // [m * hc * d] bf16
    x_norm_ptr: u64,   // [m * d] bf16
    moe_y_ptr: u64,    // [m * d] f32
    hc_mix_ptr: u64,   // [m * 24] f32
    g_logits_ptr: u64, // [m * E] f32
    pre_mix_ptr: u64,  // [m * 4] f32
}

struct GpuResBufs {
    h_all: Buf,
    x_norm_all: Buf,
    moe_y_all: Buf,
    hc_mix_f_all: Buf,
    g_logits_all: Buf,
    pre_mix_all: Buf,
    idx_tmp: Buf,
}

struct LayerAttnF16Cache {
    wq_a: u64,
    wq_b: u64,
    wkv: u64,
    wo_a: [u64; 8],
    wo_b: u64,
    scratch_off: usize,
}

impl Fitq2CudaModel {
    fn run_layer_pre_moe_seq(
        &self,
        l: usize,
        st: &mut CudaState,
        h_chunk: &mut [f32],
        pre_mix_chunk: &[f32],
        pos0: usize,
        m: usize,
        gpu_res: Option<GpuResChunk>,
        attn_cache: Option<&LayerAttnF16Cache>,
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let c = &self.cfg;
        let d = c.dim;
        let hc = c.hc;
        let gc = if l < SPLIT_LAYER { &self.g0 } else { &self.g1 };
        let (gpu, fm, sc) = (&gc.gpu, &gc.fm, &gc.sc);
        let lw = &self.layers[l];
        let mut st_local = Fitq2CudaStats::default();

        // 1. Engram (SSD pread + GPU0 GEMM + GPU0 gate)
        if lw.is_engram {
            let t0 = Instant::now();
            let li = c.engram_layers.iter().position(|&x| x == l).unwrap();
            let n = c.engram_ngram;
            let mult = &self.engram_multipliers[li];
            let per_layer = (n - 1) * c.engram_heads;
            let primes_flat: Vec<u64> = self.engram_primes[li].iter().flatten().copied().collect();
            let mut offsets = vec![0u64; per_layer];
            for i in 1..per_layer {
                offsets[i] = offsets[i - 1] + primes_flat[i - 1];
            }
            let mut all_ids = Vec::with_capacity(m * per_layer);
            for tok_i in 0..m {
                let hist = &st.engram_hist;
                let t_idx = pos0 + tok_i;
                let mut toks = [0i64; 8];
                let mut blocked = false;
                for s in 0..n {
                    let src = if t_idx >= s { hist[t_idx - s] } else { -1 };
                    blocked = blocked || t_idx < s || src == -1;
                    toks[s] = if blocked { c.engram_pad } else { src };
                }
                let mut rolling: i128 = (toks[0] as i128).wrapping_mul(mult[0] as i128);
                for i in 1..n {
                    rolling ^= (toks[i] as i128).wrapping_mul(mult[i] as i128);
                    for hd in 0..c.engram_heads {
                        let col = (i - 1) * c.engram_heads + hd;
                        all_ids.push(rolling.rem_euclid(primes_flat[col] as i128) as u64 + offsets[col]);
                    }
                }
            }
            let table = &self.engram_tables[&l];
            let hd = c.engram_dim;
            // Deduplicate and sort row IDs so SATA SSD NCQ sees ordered offsets & zero duplicate preads!
            let mut uniq: Vec<u64> = all_ids.clone();
            uniq.sort_unstable();
            uniq.dedup();
            let fetched: Vec<(u64, Vec<f32>)> = uniq
                .par_iter()
                .map(|&rid| Ok((rid, table.row(rid)?)))
                .collect::<Result<Vec<_>>>()?;
            let lut: HashMap<u64, Vec<f32>> = fetched.into_iter().collect();
            let mut eng_host = vec![0.0f32; all_ids.len() * hd];
            for (i, &rid) in all_ids.iter().enumerate() {
                eng_host[i * hd..(i + 1) * hd].copy_from_slice(&lut[&rid]);
            }
            st_local.engram_rows += uniq.len() as u64;
            gpu.htod_sync(sc.eng_in.ptr, &eng_host)?;
            gemm_f32_via_f16(gpu, fm, sc, sc.eng_in.ptr, lw.engram_wkv.as_ref().unwrap(), sc.eng_kv.ptr, m)?;
            if let Some(gr) = gpu_res {
                let nhd = (m * hc * d) as u32;
                gpu.launch(fm.bf16_to_f32, (nhd.div_ceil(256), 1, 1), 256, 0, &[
                    Arg::P(gr.h_ptr), Arg::P(sc.h_buf.ptr), Arg::I(nhd as i32),
                ])?;
            } else {
                gpu.htod_sync(sc.h_buf.ptr, h_chunk)?;
            }
            gpu.launch(
                fm.engram_gate_f32,
                ((m * hc) as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(sc.h_buf.ptr), Arg::P(sc.eng_kv.ptr),
                    Arg::P(lw.engram_qk_f32.as_ref().unwrap().ptr),
                    Arg::I(m as i32), Arg::I(hc as i32), Arg::I(d as i32), Arg::F(c.eps),
                ],
            )?;
            if gpu_res.is_none() {
                gpu.dtoh(h_chunk, sc.h_buf.ptr)?;
                gpu.sync()?;
            }
            st_local.engram_us += t0.elapsed().as_micros();
        }

        // 2. ON-GPU HC mixes + pre for attn (eliminates CPU hc_ms & h_chunk copies!)
        let t_hc = Instant::now();
        if let Some(gr) = gpu_res {
            if !lw.is_engram {
                let nhd = (m * hc * d) as u32;
                gpu.launch(fm.bf16_to_f32, (nhd.div_ceil(256), 1, 1), 256, 0, &[
                    Arg::P(gr.h_ptr), Arg::P(sc.h_buf.ptr), Arg::I(nhd as i32),
                ])?;
            }
            gpu.launch(fm.expand_pre4_to_24, (((m * 4) as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(gr.pre_mix_ptr), Arg::P(sc.hc_pre_in.ptr), Arg::I(m as i32),
            ])?;
        } else {
            if !lw.is_engram {
                gpu.htod_sync(sc.h_buf.ptr, h_chunk)?;
            }
            let mut pre_mix_24 = vec![0.0f32; m * 24];
            for i in 0..m {
                pre_mix_24[i * 24..i * 24 + hc].copy_from_slice(&pre_mix_chunk[i * hc..(i + 1) * hc]);
            }
            gpu.htod_sync(sc.hc_pre_in.ptr, &pre_mix_24)?;
        }
        gpu.launch(
            if m > 32 { fm.hc_mixes_p1_sh24 } else { fm.hc_mixes_p1_sh6 },
            (if m > 32 { 1 } else { 4 }, m as u32, 1), 256, 0,
            &[Arg::P(lw.hc_attn_fn_gpu.ptr), Arg::P(sc.h_buf.ptr), Arg::P(sc.hc_mix_a.ptr), Arg::I((hc * d) as i32), Arg::F(c.eps)],
        )?;
        gpu.launch(
            fm.hc_mixes_p2, (m as u32, 1, 1), 32, 0,
            &[Arg::P(lw.hc_attn_scale_gpu.ptr), Arg::P(lw.hc_attn_base_gpu.ptr), Arg::P(sc.hc_mix_a.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32)],
        )?;
        gpu.launch(
            fm.hc_pre,
            ((d as u32).div_ceil(256), m as u32, 1),
            256,
            0,
            &[
                Arg::P(sc.h_buf.ptr), Arg::P(sc.hc_pre_in.ptr),
                Arg::I(0), Arg::P(sc.x_f32.ptr), Arg::I(d as i32),
            ],
        )?;
        st_local.hc_us += t_hc.elapsed().as_micros();

        // 3. Attention projections on GPU (x_f32 already on GPU!)
        let t_d = Instant::now();
        let (hd, rd, nh) = (c.head_dim, c.rope_dim, c.n_heads);
        gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
            Arg::P(sc.x_f32.ptr), Arg::P(lw.attn_norm_f32.ptr), Arg::P(sc.x_f32.ptr),
            Arg::I(m as i32), Arg::I(d as i32), Arg::F(c.eps), Arg::I(1),
        ])?;
        let soff = attn_cache.map_or(0, |ac| ac.scratch_off);
        if let Some(ac) = attn_cache {
            gemm_f32_predeq(gpu, fm, sc, sc.x_f32.ptr, &lw.wq_a, ac.wq_a, sc.qr.ptr, m)?;
        } else {
            gemm_f32_via_f16_at(gpu, fm, sc, sc.x_f32.ptr, &lw.wq_a, sc.qr.ptr, m, soff)?;
        }
        gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
            Arg::P(sc.qr.ptr), Arg::P(lw.q_norm_f32.ptr), Arg::P(sc.qr.ptr),
            Arg::I(m as i32), Arg::I(c.q_lora as i32), Arg::F(c.eps), Arg::I(1),
        ])?;
        if let Some(ac) = attn_cache {
            gemm_f32_predeq(gpu, fm, sc, sc.qr.ptr, &lw.wq_b, ac.wq_b, sc.q.ptr, m)?;
        } else {
            gemm_f32_via_f16_at(gpu, fm, sc, sc.qr.ptr, &lw.wq_b, sc.q.ptr, m, soff)?;
        }
        let freqs_ptr = if lw.ratio > 0 { sc.comp_rope_freqs.ptr } else { sc.rope_freqs.ptr };
        let q_pairs = m * nh * (rd / 2);
        gpu.launch(fm.rope_batch, ((q_pairs as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(sc.q.ptr), Arg::P(freqs_ptr), Arg::I(m as i32), Arg::I(nh as i32),
            Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(pos0 as i32), Arg::I(0),
        ])?;
        if let Some(ac) = attn_cache {
            gemm_f32_predeq(gpu, fm, sc, sc.x_f32.ptr, &lw.wkv, ac.wkv, sc.kv.ptr, m)?;
        } else {
            gemm_f32_via_f16_at(gpu, fm, sc, sc.x_f32.ptr, &lw.wkv, sc.kv.ptr, m, soff)?;
        }
        gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
            Arg::P(sc.kv.ptr), Arg::P(lw.kv_norm_f32.ptr), Arg::P(sc.kv.ptr),
            Arg::I(m as i32), Arg::I(hd as i32), Arg::F(c.eps), Arg::I(0),
        ])?;
        gpu.launch(fm.rope_batch, (((m * (rd / 2)) as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(sc.kv.ptr), Arg::P(freqs_ptr), Arg::I(m as i32), Arg::I(1),
            Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(pos0 as i32), Arg::I(0),
        ])?;
        gpu.launch(fm.fake_fp8_rows, (((m * hd / 32) as u32).div_ceil(4), 1, 1), 128, 0, &[
            Arg::P(sc.kv.ptr), Arg::I((m * hd) as i32),
        ])?;
        st_local.dense_us += t_d.elapsed().as_micros();

        // 4. Window KV store (single contiguous dtod instead of m=256 calls!) + compressor + indexer + sparse attention
        let t_a = Instant::now();
        {
            let mut r = 0usize;
            while r < m {
                let slot = (pos0 + r) % WIN_CAP;
                let take = (m - r).min(WIN_CAP - slot);
                launch_f32_to_f16(
                    gpu, fm,
                    sc.kv.ptr + (r * hd * 4) as u64,
                    st.layers[l].win_kv.ptr + (slot * hd * 2) as u64,
                    take * hd,
                )?;
                r += take;
            }
        }
        let mut comp_lat_count = 0usize;
        if lw.is_kv_src {
            let ratio = lw.ratio;
            gemm_f32_via_f16_at(gpu, fm, sc, sc.x_f32.ptr, lw.comp_wkv.as_ref().unwrap(), sc.comp_kv.ptr, m, soff)?;
            if ratio == 1 {
                gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
                    Arg::P(sc.comp_kv.ptr), Arg::P(lw.comp_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.comp_lat.ptr),
                    Arg::I(m as i32), Arg::I(hd as i32), Arg::F(c.eps), Arg::I(0),
                ])?;
                comp_lat_count = m;
            } else {
                gemm_f32_via_f16_at(gpu, fm, sc, sc.x_f32.ptr, lw.comp_wgate.as_ref().unwrap(), sc.comp_sc.ptr, m, soff)?;
                let mut ckv = vec![0.0f32; m * hd];
                let mut csc = vec![0.0f32; m * hd];
                gpu.dtoh(&mut ckv, sc.comp_kv.ptr)?;
                gpu.dtoh(&mut csc, sc.comp_sc.ptr)?;
                gpu.sync()?;
                let mut lats = Vec::with_capacity((m / 2 + 1) * hd);
                let ls = &mut st.layers[l];
                for r in 0..m {
                    let t = pos0 + r;
                    let kv_r = &ckv[r * hd..(r + 1) * hd];
                    let sc_r = &csc[r * hd..(r + 1) * hd];
                    if t % 2 == 0 {
                        ls.comp_kv_prev.as_mut().unwrap().copy_from_slice(kv_r);
                        ls.comp_sc_prev.as_mut().unwrap().copy_from_slice(sc_r);
                    } else {
                        let kv0 = ls.comp_kv_prev.as_ref().unwrap();
                        let sc0 = ls.comp_sc_prev.as_ref().unwrap();
                        let mut v = vec![0.0f32; hd];
                        for j in 0..hd {
                            let mx = sc0[j].max(sc_r[j]);
                            let e0 = (sc0[j] - mx).exp();
                            let e1 = (sc_r[j] - mx).exp();
                            v[j] = (kv0[j] * e0 + kv_r[j] * e1) / (e0 + e1);
                        }
                        round_bf16_slice(&mut v);
                        lats.extend_from_slice(&v);
                    }
                }
                comp_lat_count = lats.len() / hd;
                if comp_lat_count > 0 {
                    gpu.htod_sync(sc.comp_lat.ptr, &lats)?;
                    gpu.launch(fm.rmsnorm_rows, (comp_lat_count as u32, 1, 1), 256, 0, &[
                        Arg::P(sc.comp_lat.ptr), Arg::P(lw.comp_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.comp_lat.ptr),
                        Arg::I(comp_lat_count as i32), Arg::I(hd as i32), Arg::F(c.eps), Arg::I(0),
                    ])?;
                }
            }
            st.comp_src = l;
            if lw.is_idx_src {
                st.idxk_src = l;
            }
            if comp_lat_count > 0 {
                if lw.is_idx_src {
                    gemm_f32_via_f16_at(gpu, fm, sc, sc.comp_lat.ptr, lw.idx_wk.as_ref().unwrap(), sc.idx_k.ptr, comp_lat_count, soff)?;
                    gpu.launch(fm.rmsnorm_rows, (comp_lat_count as u32, 1, 1), 256, 0, &[
                        Arg::P(sc.idx_k.ptr), Arg::P(lw.idx_k_norm_f32.as_ref().unwrap().ptr), Arg::P(sc.idx_k.ptr),
                        Arg::I(comp_lat_count as i32), Arg::I(c.idx_dim as i32), Arg::F(c.eps), Arg::I(0),
                    ])?;
                    let base_pos = if ratio == 1 { pos0 } else { st.layers[l].idx_k_len * 2 };
                    gpu.launch(fm.rope_batch_stride, (((comp_lat_count * (rd / 2)) as u32).div_ceil(256), 1, 1), 256, 0, &[
                        Arg::P(sc.idx_k.ptr), Arg::P(sc.comp_rope_freqs.ptr),
                        Arg::I(comp_lat_count as i32), Arg::I(c.idx_dim as i32), Arg::I(rd as i32),
                        Arg::I(base_pos as i32), Arg::I(ratio as i32),
                    ])?;
                    gpu.launch(fm.fake_fp4_rows, ((comp_lat_count * c.idx_dim / 32) as u32, 1, 1), 32, 0, &[
                        Arg::P(sc.idx_k.ptr), Arg::I((comp_lat_count * c.idx_dim) as i32), Arg::I(32), Arg::I(0),
                    ])?;
                    let off = st.layers[l].idx_k_len;
                    gpu.dtod(st.layers[l].idx_k.as_ref().unwrap().ptr + (off * c.idx_dim * 4) as u64, sc.idx_k.ptr, comp_lat_count * c.idx_dim * 4)?;
                    st.layers[l].idx_k_len += comp_lat_count;
                    st.idxk_src = l;
                }
                let base_pos = if ratio == 1 { pos0 } else { st.layers[l].comp_len * 2 };
                gpu.launch(fm.rope_batch_stride, (((comp_lat_count * (rd / 2)) as u32).div_ceil(256), 1, 1), 256, 0, &[
                    Arg::P(sc.comp_lat.ptr), Arg::P(sc.comp_rope_freqs.ptr),
                    Arg::I(comp_lat_count as i32), Arg::I(hd as i32), Arg::I(rd as i32),
                    Arg::I(base_pos as i32), Arg::I(ratio as i32),
                ])?;
                gpu.launch(fm.fake_fp4_rows, ((comp_lat_count * hd / 16) as u32, 1, 1), 16, 0, &[
                    Arg::P(sc.comp_lat.ptr), Arg::I((comp_lat_count * hd) as i32), Arg::I(16), Arg::I(1),
                ])?;
                let off = st.layers[l].comp_len;
                launch_f32_to_f16(gpu, fm, sc.comp_lat.ptr, st.layers[l].comp_kv.as_ref().unwrap().ptr + (off * hd * 2) as u64, comp_lat_count * hd)?;
                st.layers[l].comp_len += comp_lat_count;
            }
        }
        let mut active_comp_len = 0usize;
        let mut topk_host_k = 0usize;
        if lw.ratio > 0 {
            let cs = st.comp_src;
            active_comp_len = st.layers[cs].comp_len;
            if active_comp_len > 0 {
                topk_host_k = active_comp_len.min(c.idx_topk);
                if lw.is_idx_src {
                    if active_comp_len <= c.idx_topk {
                        gpu.launch(fm.fill_causal_topk, (((m * topk_host_k) as u32).div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(sc.topk_i32.ptr), Arg::I(m as i32), Arg::I(topk_host_k as i32),
                            Arg::I(pos0 as i32), Arg::I(lw.ratio as i32), Arg::I(active_comp_len as i32),
                        ])?;
                    } else {
                        gemm_f32_via_f16_at(gpu, fm, sc, sc.qr.ptr, lw.idx_wq_b.as_ref().unwrap(), sc.idx_q.ptr, m, soff)?;
                        gpu.launch(fm.rope_batch, (((m * c.idx_heads * (rd / 2)) as u32).div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(sc.idx_q.ptr), Arg::P(sc.comp_rope_freqs.ptr), Arg::I(m as i32),
                            Arg::I(c.idx_heads as i32), Arg::I(c.idx_dim as i32), Arg::I(rd as i32), Arg::I(pos0 as i32), Arg::I(0),
                        ])?;
                        gpu.launch(fm.fake_fp4_rows, ((m * c.idx_heads * c.idx_dim / 32) as u32, 1, 1), 32, 0, &[
                            Arg::P(sc.idx_q.ptr), Arg::I((m * c.idx_heads * c.idx_dim) as i32), Arg::I(32), Arg::I(0),
                        ])?;
                        gemm_f32_via_f16_at(gpu, fm, sc, sc.x_f32.ptr, lw.idx_weights_proj.as_ref().unwrap(), sc.idx_wts.ptr, m, soff)?;
                        let wscale = (c.idx_dim as f32).powf(-0.5) * (c.idx_heads as f32).powf(-0.5);
                        let kc_ptr = st.layers[st.idxk_src].idx_k.as_ref().unwrap().ptr;
                        // Tensor-Core cuBLAS indexer scoring (18x faster than scalar!) using idle dense_w_f16 scratch
                        let dots_bytes = m * c.idx_heads * active_comp_len * 4;
                        let q16_bytes = m * c.idx_heads * c.idx_dim * 2;
                        let k16_bytes = active_comp_len * c.idx_dim * 2;
                        if soff + dots_bytes + q16_bytes + k16_bytes <= sc.dense_w_f16.bytes {
                            let dots_ptr = sc.dense_w_f16.ptr + soff as u64;
                            let q16_ptr = dots_ptr + dots_bytes as u64;
                            let k16_ptr = q16_ptr + q16_bytes as u64;
                            launch_f32_to_f16(gpu, fm, sc.idx_q.ptr, q16_ptr, m * c.idx_heads * c.idx_dim)?;
                            launch_f32_to_f16(gpu, fm, kc_ptr, k16_ptr, active_comp_len * c.idx_dim)?;
                            gpu.gemm_f16(q16_ptr, k16_ptr, dots_ptr, m * c.idx_heads, c.idx_dim, active_comp_len, active_comp_len)?;
                            gpu.launch(fm.indexer_reduce_f32, (((m * active_comp_len) as u32).div_ceil(256), 1, 1), 256, 0, &[
                                Arg::P(dots_ptr), Arg::P(sc.idx_wts.ptr), Arg::P(sc.idx_scores.ptr),
                                Arg::I(m as i32), Arg::I(active_comp_len as i32), Arg::I(c.idx_heads as i32), Arg::F(wscale),
                            ])?;
                        } else {
                            gpu.launch(fm.indexer_score_f32, ((active_comp_len as u32).div_ceil(4), m as u32, 1), 128, 0, &[
                                Arg::P(sc.idx_q.ptr), Arg::P(kc_ptr), Arg::P(sc.idx_wts.ptr), Arg::P(sc.idx_scores.ptr),
                                Arg::I(m as i32), Arg::I(active_comp_len as i32), Arg::I(c.idx_heads as i32), Arg::I(c.idx_dim as i32), Arg::F(wscale),
                            ])?;
                        }
                        let mut scores_h = vec![0.0f32; m * active_comp_len];
                        gpu.dtoh(&mut scores_h, sc.idx_scores.ptr)?;
                        gpu.sync()?;
                        let mut tk = vec![-1i32; m * topk_host_k];
                        let is_cand_l = lw.is_cand_src;
                        let lw_ratio = lw.ratio;
                        let bs = c.cand_block;
                        let cblocks = c.cand_blocks;
                        tk.par_chunks_mut(topk_host_k).enumerate().for_each(|(r, tkr)| {
                            let end_r = ((pos0 + r + 1) / lw_ratio).min(active_comp_len);
                            if end_r == 0 { return; }
                            let sr = &scores_h[r * active_comp_len..r * active_comp_len + end_r];
                            let mut order: Vec<usize> = (0..end_r).collect();
                            if is_cand_l && end_r > cblocks * bs {
                                let nb = end_r.div_ceil(bs);
                                let mut bsc: Vec<(f32, usize)> = (0..nb)
                                    .map(|b| (sr[b * bs..((b + 1) * bs).min(end_r)].iter().cloned().fold(f32::NEG_INFINITY, f32::max), b))
                                    .collect();
                                let last_b = (end_r - 1) / bs;
                                bsc[last_b].0 = f32::INFINITY;
                                bsc.select_nth_unstable_by(cblocks, |a, b| b.0.partial_cmp(&a.0).unwrap());
                                let mut keep = vec![false; end_r];
                                for &(_, b) in &bsc[..cblocks] {
                                    for i in b * bs..((b + 1) * bs).min(end_r) { keep[i] = true; }
                                }
                                order.retain(|&i| keep[i]);
                            }
                            let take_k = topk_host_k.min(order.len());
                            if order.len() > take_k {
                                order.select_nth_unstable_by(take_k, |&a, &b| sr[b].partial_cmp(&sr[a]).unwrap());
                                order.truncate(take_k);
                            }
                            order.sort_unstable();
                            for (ki, &idx) in order.iter().enumerate() { tkr[ki] = idx as i32; }
                        });
                        gpu.htod_sync(sc.topk_i32.ptr, &tk)?;
                    }
                }
            }
        }
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let nh_pairs = (nh + 1) / 2;
        let cs = st.comp_src;
        let comp_ptr = if topk_host_k > 0 { st.layers[cs].comp_kv.as_ref().unwrap().ptr } else { 0u64 };
        let tk_ptr = if topk_host_k > 0 { sc.topk_i32.ptr } else { 0u64 };
        if hd == 512 && nh % 16 == 0 {
            gpu.launch(fm.attn_batch_tc_f16, (m as u32, (nh / 16) as u32, 1), 128, 0, &[
                Arg::P(sc.q.ptr), Arg::P(st.layers[l].win_kv.ptr), Arg::I(WIN_CAP as i32),
                Arg::P(comp_ptr), Arg::I(active_comp_len as i32), Arg::P(tk_ptr), Arg::I(topk_host_k as i32),
                Arg::P(lw.attn_sink_f32.ptr), Arg::P(sc.o.ptr),
                Arg::I(m as i32), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(pos0 as i32), Arg::I(c.window as i32), Arg::F(attn_scale),
            ])?;
        } else {
            gpu.launch(fm.attn_batch_f32, (((m * nh_pairs) as u32).div_ceil(4), 1, 1), 128, 0, &[
                Arg::P(sc.q.ptr), Arg::P(st.layers[l].win_kv.ptr), Arg::I(WIN_CAP as i32),
                Arg::P(comp_ptr), Arg::I(active_comp_len as i32), Arg::P(tk_ptr), Arg::I(topk_host_k as i32),
                Arg::P(lw.attn_sink_f32.ptr), Arg::P(sc.o.ptr),
                Arg::I(m as i32), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(pos0 as i32), Arg::I(c.window as i32), Arg::F(attn_scale),
            ])?;
        }
        gpu.launch(fm.rope_batch, ((q_pairs as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(sc.o.ptr), Arg::P(freqs_ptr), Arg::I(m as i32), Arg::I(nh as i32),
            Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(pos0 as i32), Arg::I(1),
        ])?;
        st_local.attn_us += t_a.elapsed().as_micros();

        // 5. On-GPU grouped wo_a + wo_b
        let t_d2 = Instant::now();
        gpu.launch(fm.fake_fp8_rows, (((m * nh * hd / 32) as u32).div_ceil(4), 1, 1), 128, 0, &[
            Arg::P(sc.o.ptr), Arg::I((m * nh * hd) as i32),
        ])?;
        let gsz = nh * hd / c.o_groups;
        let full_o = nh * hd;
        let full_r = c.o_groups * c.o_lora;
        // opt23: Zero-copy strided grouped wo_a GEMMs — 1 f32_to_f16 + 8 cublasGemmEx directly into sc.r!
        // Deletes ALL 8x extract_group_f16 + 8x insert_group_f32 launches (~40K launches on B=8 prefill!).
        launch_f32_to_f16(gpu, fm, sc.o.ptr, sc.x_f16.ptr, m * full_o)?;
        for gi in 0..c.o_groups {
            let wa = &lw.wo_a_groups[gi];
            let wa_ptr = if let Some(ac) = attn_cache {
                ac.wo_a[gi]
            } else {
                let p = sc.dense_w_f16.ptr + soff as u64;
                deq_i8_to_ptr(gpu, fm, wa, p)?;
                p
            };
            gpu.gemm_f16_strided(
                sc.x_f16.ptr + (gi * gsz * 2) as u64,
                wa_ptr,
                sc.r.ptr + (gi * c.o_lora * 4) as u64,
                m, gsz, c.o_lora, full_o, full_r,
            )?;
        }
        gpu.launch(fm.round_bf16, (((m * full_r) as u32).div_ceil(256), 1, 1), 256, 0, &[
            Arg::P(sc.r.ptr), Arg::I((m * full_r) as i32),
        ])?;
        if let Some(ac) = attn_cache {
            gemm_f32_predeq(gpu, fm, sc, sc.r.ptr, &lw.wo_b, ac.wo_b, sc.attn_out.ptr, m)?;
        } else {
            gemm_f32_via_f16_at(gpu, fm, sc, sc.r.ptr, &lw.wo_b, sc.attn_out.ptr, m, soff)?;
        }
        st_local.dense_us += t_d2.elapsed().as_micros();

        // 6. ON-GPU HC post (attn, in-place on h_buf!) + mixes/pre (ffn) — ZERO host copies!
        let t_hc2 = Instant::now();
        gpu.launch(
            fm.hc_post,
            ((d as u32).div_ceil(256), m as u32, 1),
            256,
            0,
            &[
                Arg::P(sc.h_buf.ptr), Arg::P(sc.attn_out.ptr),
                Arg::P(sc.hc_mix_a.ptr), Arg::I(d as i32),
            ],
        )?;
        gpu.launch(
            if m > 32 { fm.hc_mixes_p1_sh24 } else { fm.hc_mixes_p1_sh6 },
            (if m > 32 { 1 } else { 4 }, m as u32, 1), 256, 0,
            &[Arg::P(lw.hc_ffn_fn_gpu.ptr), Arg::P(sc.h_buf.ptr), Arg::P(sc.hc_mix_f.ptr), Arg::I((hc * d) as i32), Arg::F(c.eps)],
        )?;
        gpu.launch(
            fm.hc_mixes_p2, (m as u32, 1, 1), 32, 0,
            &[Arg::P(lw.hc_ffn_scale_gpu.ptr), Arg::P(lw.hc_ffn_base_gpu.ptr), Arg::P(sc.hc_mix_f.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32)],
        )?;
        gpu.launch(
            fm.hc_pre,
            ((d as u32).div_ceil(256), m as u32, 1),
            256,
            0,
            &[
                Arg::P(sc.h_buf.ptr), Arg::P(sc.hc_mix_a.ptr),
                Arg::I(0), Arg::P(sc.x_f32.ptr), Arg::I(d as i32),
            ],
        )?;
        // Save updated h_chunk & hc_mix_f on GPU (opt10) or download once for Phase B/D
        let (f_pre, f_post, f_comb) = if let Some(gr) = gpu_res {
            let nhd = (m * hc * d) as u32;
            gpu.launch(fm.f32_to_bf16, (nhd.div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(sc.h_buf.ptr), Arg::P(gr.h_ptr), Arg::I(nhd as i32),
            ])?;
            gpu.dtod(gr.hc_mix_ptr, sc.hc_mix_f.ptr, m * 24 * 4)?;
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let mut f_mix_24 = vec![0.0f32; m * 24];
            gpu.dtoh(h_chunk, sc.h_buf.ptr)?;
            gpu.dtoh(&mut f_mix_24, sc.hc_mix_f.ptr)?;
            gpu.sync()?;
            let mut f_pre = vec![0.0f32; m * hc];
            let mut f_post = vec![0.0f32; m * hc];
            let mut f_comb = vec![0.0f32; m * hc * hc];
            for i in 0..m {
                let row = &f_mix_24[i * 24..(i + 1) * 24];
                f_pre[i * hc..(i + 1) * hc].copy_from_slice(&row[0..4]);
                f_post[i * hc..(i + 1) * hc].copy_from_slice(&row[4..8]);
                f_comb[i * hc * hc..(i + 1) * hc * hc].copy_from_slice(&row[8..24]);
            }
            (f_pre, f_post, f_comb)
        };
        st_local.hc_us += t_hc2.elapsed().as_micros();

        // 7. FFN norm (when gpu_res is active, gate_w + shared expert are batched ONCE per matrix in Phase A2!)
        let t_d3 = Instant::now();
        gpu.launch(fm.rmsnorm_rows, (m as u32, 1, 1), 256, 0, &[
            Arg::P(sc.x_f32.ptr), Arg::P(lw.ffn_norm_f32.ptr), Arg::P(sc.x_f32.ptr),
            Arg::I(m as i32), Arg::I(d as i32), Arg::F(c.eps), Arg::I(1),
        ])?;
        let (x_norm_h, sh_out_h, g_logits_h) = if let Some(gr) = gpu_res {
            let nd = (m * d) as u32;
            gpu.launch(fm.f32_to_bf16, (nd.div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(sc.x_f32.ptr), Arg::P(gr.x_norm_ptr), Arg::I(nd as i32),
            ])?;
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.gate_w, sc.gate_logits.ptr, m)?;
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.sh_w1, sc.sh_g.ptr, m)?;
            gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, &lw.sh_w3, sc.sh_u.ptr, m)?;
            gpu.launch(fm.swiglu_sep, (((m * c.inter) as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(sc.sh_g.ptr), Arg::P(sc.sh_u.ptr), Arg::P(sc.sh_mid.ptr), Arg::I((m * c.inter) as i32), Arg::F(c.swiglu_limit),
            ])?;
            gemm_f32_via_f16(gpu, fm, sc, sc.sh_mid.ptr, &lw.sh_w2, sc.sh_out.ptr, m)?;
            let mut x_norm_h = vec![0.0f32; m * d];
            let mut sh_out_h = vec![0.0f32; m * d];
            let mut g_logits_h = vec![0.0f32; m * c.n_experts];
            gpu.dtoh(&mut x_norm_h, sc.x_f32.ptr)?;
            gpu.dtoh(&mut sh_out_h, sc.sh_out.ptr)?;
            gpu.dtoh(&mut g_logits_h, sc.gate_logits.ptr)?;
            gpu.sync()?;
            (x_norm_h, sh_out_h, g_logits_h)
        };
        st_local.dense_us += t_d3.elapsed().as_micros();

        let mut gs = self.stats.lock().unwrap();
        gs.engram_rows += st_local.engram_rows;
        gs.dense_us += st_local.dense_us;
        gs.attn_us += st_local.attn_us;
        gs.engram_us += st_local.engram_us;
        gs.hc_us += st_local.hc_us;
        Ok((x_norm_h, sh_out_h, g_logits_h, f_pre, f_post, f_comb))
    }

    /// **1-PASS STREAMING GPU TENSOR-CORE PREFILL** for `B` streams of length `L`!
    /// Each expert weight matrix (`152 GB` total) crosses PCIe Gen3 x16 **EXACTLY ONCE** across ALL
    /// `B * L` tokens in the super-batch (vs 64–512× before -> **50–100× faster prefill!**),
    /// decoded directly on GPU into FP16 scratch and executed on Turing Tensor Cores (`cuBLAS gemm_f16`).
    /// For `B >= 2`, pipelines microbatches across `GPU 0` (`L0..19`) and `GPU 1` (`L20..39`) simultaneously!
    pub fn prefill_one_pass(
        &self,
        states: &mut [CudaState],
        prompt: &[u32],
        chunk: usize,
    ) -> Result<(Vec<Vec<f32>>, Fitq2CudaStats)> {
        let b = states.len();
        let seq_len = prompt.len();
        let total_tok = b * seq_len;
        let before = *self.stats.lock().unwrap();
        let pp_mb = std::env::var("FITQ2_PP_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(if b >= 4 { b / 2 } else { 0 });
        if b < 2 || pp_mb == 0 || pp_mb >= b {
            let (_, logits, delta) = self.prefill_one_pass_range(states, prompt, chunk, 0, self.cfg.n_layers, None)?;
            return Ok((logits, delta));
        }

        let mb = pp_mb.clamp(1, b);
        let t_pp = Instant::now();
        // Safety: Stage 0 exclusively accesses g0 + layers[0..SPLIT_LAYER];
        // Stage 1 exclusively accesses g1 + layers[SPLIT_LAYER..n_layers].
        // Each microbatch slice is handed off sequentially from Stage 0 -> Stage 1 via sync_channel.
        #[derive(Clone, Copy)]
        struct ModelPtr(*const Fitq2CudaModel);
        unsafe impl Send for ModelPtr {}
        unsafe impl Sync for ModelPtr {}
        struct StateSlice(*mut CudaState, usize);
        unsafe impl Send for StateSlice {}
        let mp = ModelPtr(self);
        let slices: Vec<StateSlice> = states
            .chunks_mut(mb)
            .map(|c| StateSlice(c.as_mut_ptr(), c.len()))
            .collect();
        let n_mb = slices.len();
        let mut results: Vec<(usize, Vec<Vec<f32>>)> = Vec::with_capacity(n_mb);
        {
            let (tx_mid, rx_mid) = std::sync::mpsc::sync_channel::<Result<(usize, StateSlice, PrefillSplitIn)>>(1);
            let (tx_out, rx_out) = std::sync::mpsc::sync_channel::<Result<(usize, Vec<Vec<f32>>)>>(n_mb);
            let n_layers = self.cfg.n_layers;
            std::thread::scope(|sc| -> Result<()> {
                let mp0 = mp;
                let s0 = sc.spawn(move || {
                    let mp_ref = mp0;
                    let m = unsafe { &*mp_ref.0 };
                    for (idx, ss) in slices.into_iter().enumerate() {
                        let st_chunk = unsafe { std::slice::from_raw_parts_mut(ss.0, ss.1) };
                        match m.prefill_one_pass_range(st_chunk, prompt, chunk, 0, SPLIT_LAYER, None) {
                            Ok((Some(handoff), _, _)) => {
                                if tx_mid.send(Ok((idx, ss, handoff))).is_err() {
                                    break;
                                }
                            }
                            Ok((None, _, _)) => {
                                let _ = tx_mid.send(Err(anyhow::anyhow!("pipeline stage 0 missing handoff")));
                                break;
                            }
                            Err(e) => {
                                let _ = tx_mid.send(Err(e));
                                break;
                            }
                        }
                    }
                });
                let mp1 = mp;
                let s1 = sc.spawn(move || {
                    let mp_ref = mp1;
                    let m = unsafe { &*mp_ref.0 };
                    for msg in rx_mid {
                        let (idx, ss, handoff) = match msg {
                            Ok(v) => v,
                            Err(e) => { let _ = tx_out.send(Err(e)); break; }
                        };
                        let st_chunk = unsafe { std::slice::from_raw_parts_mut(ss.0, ss.1) };
                        match m.prefill_one_pass_range(st_chunk, prompt, chunk, SPLIT_LAYER, n_layers, Some(handoff)) {
                            Ok((_, logits, _)) => { let _ = tx_out.send(Ok((idx, logits))); }
                            Err(e) => { let _ = tx_out.send(Err(e)); break; }
                        }
                    }
                });
                for _ in 0..n_mb {
                    results.push(rx_out.recv().context("pipeline receiver closed")??);
                }
                s0.join().expect("pipeline stage 0 panicked");
                s1.join().expect("pipeline stage 1 panicked");
                Ok(())
            })?;
        }
        results.sort_by_key(|(idx, _)| *idx);
        let mut logits = Vec::with_capacity(b);
        for (_, l) in results {
            logits.extend(l);
        }
        eprintln!(
            "prefill B={b} L={total_tok} PIPELINE (mb={mb}, {n_mb} mbs) COMPLETE in {:.1} s ({:.1} tok/s)",
            t_pp.elapsed().as_secs_f32(),
            total_tok as f64 / t_pp.elapsed().as_secs_f64().max(1e-9),
        );
        let after = *self.stats.lock().unwrap();
        let delta = Fitq2CudaStats {
            steps: after.steps - before.steps,
            prefill_tokens: total_tok as u64,
            gpu_expert_hits: after.gpu_expert_hits - before.gpu_expert_hits,
            cpu_expert_hits: after.cpu_expert_hits - before.cpu_expert_hits,
            engram_rows: after.engram_rows - before.engram_rows,
            dense_us: after.dense_us - before.dense_us,
            attn_us: after.attn_us - before.attn_us,
            expert_gpu_us: after.expert_gpu_us - before.expert_gpu_us,
            expert_cpu_us: after.expert_cpu_us - before.expert_cpu_us,
            engram_us: after.engram_us - before.engram_us,
            hc_us: after.hc_us - before.hc_us,
        };
        Ok((logits, delta))
    }

    fn prefill_one_pass_range(
        &self,
        states: &mut [CudaState],
        prompt: &[u32],
        chunk: usize,
        l_start: usize,
        l_end: usize,
        split_in: Option<PrefillSplitIn>,
    ) -> Result<(Option<PrefillSplitIn>, Vec<Vec<f32>>, Fitq2CudaStats)> {
        let b = states.len();
        let seq_len = prompt.len();
        let total_tok = b * seq_len;
        let c = &self.cfg;
        let d = c.dim;
        let hc = c.hc;
        let ch = chunk.clamp(1, MAX_CHUNK);
        let before = *self.stats.lock().unwrap();

        // Decide whether the ENTIRE super-batch fits losslessly in BF16 (h_all + x_norm_all) + F32 (moe_y_all) on GPU(s)!
        let h_bf16_bytes = total_tok * hc * d * 2;
        let x_bf16_bytes = total_tok * d * 2;
        let y_f32_bytes = total_tok * d * 4;
        let mix_f32_bytes = total_tok * 24 * 4;
        let gl_f32_bytes = total_tok * c.n_experts * 4;
        let pre_f32_bytes = total_tok * hc * 4;
        let need_gpu_res = h_bf16_bytes + x_bf16_bytes + y_f32_bytes + mix_f32_bytes + gl_f32_bytes + pre_f32_bytes + MAX_EXP_TOK * 4;
        let (free0, _) = if l_start < SPLIT_LAYER { self.g0.gpu.mem_info().unwrap_or((0, 0)) } else { (usize::MAX, 0) };
        let (free1, _) = if l_end > SPLIT_LAYER { self.g1.gpu.mem_info().unwrap_or((0, 0)) } else { (usize::MAX, 0) };
        let margin = 64 * 1024 * 1024usize;
        let use_gpu_res = if let Some(ref si) = split_in {
            si.use_gpu_res
        } else {
            hc == 4 && free0 >= need_gpu_res + margin && free1 >= need_gpu_res + margin
        };
        let alloc_gpu_res = |gpu: &Gpu| -> Result<GpuResBufs> {
            Ok(GpuResBufs {
                h_all: gpu.alloc(h_bf16_bytes)?,
                x_norm_all: gpu.alloc(x_bf16_bytes)?,
                moe_y_all: gpu.alloc(y_f32_bytes)?,
                hc_mix_f_all: gpu.alloc(mix_f32_bytes)?,
                g_logits_all: gpu.alloc(gl_f32_bytes)?,
                pre_mix_all: gpu.alloc(pre_f32_bytes)?,
                idx_tmp: gpu.alloc(MAX_EXP_TOK * 4)?,
            })
        };

        // Populate Engram token history + initial h_all (or accept handoff from stage 0)
        let mut h_all = Vec::new();
        let mut pre_mix_all = Vec::new();
        let mut gpu_res_bufs: Option<GpuResBufs> = if let Some(si) = split_in {
            if si.use_gpu_res {
                let gr1 = alloc_gpu_res(&self.g1.gpu)?;
                self.g1.gpu.htod_sync(gr1.h_all.ptr, &si.h_bf16)?;
                self.g1.gpu.htod_sync(gr1.pre_mix_all.ptr, &si.pre_mix)?;
                pre_mix_all = si.pre_mix;
                Some(gr1)
            } else {
                h_all = si.h_f32;
                pre_mix_all = si.pre_mix;
                None
            }
        } else {
            h_all = if use_gpu_res { Vec::new() } else { vec![0.0f32; total_tok * hc * d] };
            let mut h_all_bf16_init = if use_gpu_res { vec![0u16; total_tok * hc * d] } else { Vec::new() };
            pre_mix_all = vec![0.0f32; total_tok * hc];
            let embed_slice = self.embed.as_slice();
            for si in 0..b {
                for &tok in prompt {
                    states[si].engram_hist.push(self.token_map[tok as usize] as i64);
                }
                if use_gpu_res {
                    h_all_bf16_init[si * seq_len * hc * d..(si + 1) * seq_len * hc * d]
                        .par_chunks_mut(hc * d)
                        .enumerate()
                        .for_each(|(ti, hdst)| {
                            let tok = prompt[ti] as usize;
                            let mut e = embed_slice[tok * d..(tok + 1) * d].to_vec();
                            round_bf16_slice(&mut e);
                            for j in 0..d {
                                let u = (e[j].to_bits() >> 16) as u16;
                                for k in 0..hc {
                                    hdst[k * d + j] = u;
                                }
                            }
                        });
                } else {
                    h_all[si * seq_len * hc * d..(si + 1) * seq_len * hc * d]
                        .par_chunks_mut(hc * d)
                        .enumerate()
                        .for_each(|(ti, hdst)| {
                            let tok = prompt[ti] as usize;
                            let mut e = embed_slice[tok * d..(tok + 1) * d].to_vec();
                            round_bf16_slice(&mut e);
                            for k in 0..hc {
                                hdst[k * d..(k + 1) * d].copy_from_slice(&e);
                            }
                        });
                }
                for ti in 0..seq_len {
                    pre_mix_all[(si * seq_len + ti) * hc] = 1.0;
                }
            }
            if use_gpu_res {
                let gr = alloc_gpu_res(&self.g0.gpu)?;
                self.g0.gpu.htod_sync(gr.h_all.ptr, &h_all_bf16_init)?;
                self.g0.gpu.htod_sync(gr.pre_mix_all.ptr, &pre_mix_all)?;
                drop(h_all_bf16_init);
                eprintln!(
                    "prefill B={b} L={total_tok} [L{l_start}..{l_end}]: opt10 GPU-RESIDENT BF16 super-batch ON ({:.0} MiB/GPU)",
                    need_gpu_res as f64 / (1024.0 * 1024.0),
                );
                Some(gr)
            } else {
                eprintln!(
                    "prefill B={b} L={total_tok} [L{l_start}..{l_end}]: opt10 GPU-resident skipped (need {:.0} MiB) -> host fallback",
                    (need_gpu_res + margin) as f64 / (1024.0 * 1024.0),
                );
                None
            }
        };

        // Reuse flattened layer scratch buffers across layers (skip unused host bufs when GPU-resident!)
        let mut x_norm_all = if use_gpu_res { Vec::new() } else { vec![0.0f32; total_tok * d] };
        let mut moe_y_all = if use_gpu_res { Vec::new() } else { vec![0.0f32; total_tok * d] };
        let mut g_logits_all = vec![0.0f32; total_tok * c.n_experts];
        let mut pinned_stage: Option<HostBuf> = HostBuf::new(32 * 1024 * 1024).ok();
        let mut f_pre_all = if use_gpu_res { Vec::new() } else { vec![0.0f32; total_tok * hc] };
        let mut f_post_all = if use_gpu_res { Vec::new() } else { vec![0.0f32; total_tok * hc] };
        let mut f_comb_all = if use_gpu_res { Vec::new() } else { vec![0.0f32; total_tok * hc * hc] };

        let t_pref = Instant::now();
        // Precompute unique sorted Engram row IDs for ALL Engram layers (L1, L14) straight from input tokens
        // and prefetch them asynchronously on a background thread (SlackTier / RowGather idea)!
        let engram_prefetch_ids: Vec<(usize, Vec<u64>)> = if l_start < SPLIT_LAYER {
            let hist0 = states[0].engram_hist.clone();
            c.engram_layers
                .iter()
                .enumerate()
                .filter_map(|(li, &el)| {
                    if el < l_start || el >= l_end { return None; }
                    let _ = self.engram_tables.get(&el)?;
                    let n = c.engram_ngram;
                    let mult = &self.engram_multipliers[li];
                    let per_layer = (n - 1) * c.engram_heads;
                    let primes_flat: Vec<u64> = self.engram_primes[li].iter().flatten().copied().collect();
                    let mut offsets = vec![0u64; per_layer];
                    for i in 1..per_layer {
                        offsets[i] = offsets[i - 1] + primes_flat[i - 1];
                    }
                    let start_t = hist0.len().saturating_sub(seq_len);
                    let mut ids = Vec::with_capacity(seq_len * per_layer);
                    for t_idx in start_t..hist0.len() {
                        let mut toks = [0i64; 8];
                        let mut blocked = false;
                        for s in 0..n {
                            let src = if t_idx >= s { hist0[t_idx - s] } else { -1 };
                            blocked = blocked || t_idx < s || src == -1;
                            toks[s] = if blocked { c.engram_pad } else { src };
                        }
                        let mut rolling: i128 = (toks[0] as i128).wrapping_mul(mult[0] as i128);
                        for i in 1..n {
                            rolling ^= (toks[i] as i128).wrapping_mul(mult[i] as i128);
                            for hd in 0..c.engram_heads {
                                let col = (i - 1) * c.engram_heads + hd;
                                ids.push(rolling.rem_euclid(primes_flat[col] as i128) as u64 + offsets[col]);
                            }
                        }
                    }
                    ids.sort_unstable();
                    ids.dedup();
                    Some((el, ids))
                })
                .collect()
        } else {
            Vec::new()
        };
        let engram_tables_ref = &self.engram_tables;
        std::thread::scope(|pf_scope| -> Result<()> {
        let _pf_handle = if !engram_prefetch_ids.is_empty() {
            Some(pf_scope.spawn(move || {
                // Warm L1 first (sequentially by layer, sorted by offset!) with parallel pread queue depth
                for (el, ids) in &engram_prefetch_ids {
                    if let Some(tbl) = engram_tables_ref.get(el) {
                        ids.par_iter().for_each(|&id| {
                            let _ = tbl.row(id);
                        });
                    }
                }
            }))
        } else {
            None
        };
        for l in l_start..l_end {
            let t_l = Instant::now();
            let gc = if l < SPLIT_LAYER { &self.g0 } else { &self.g1 };
            let lw = &self.layers[l];

            // At the GPU0 -> GPU1 split (single-pass mode), transfer h_all_bf16 + pre_mix_all ONCE
            if l == SPLIT_LAYER && l_start < SPLIT_LAYER {
                if let Some(gr0) = gpu_res_bufs.take() {
                    let mut h_tmp = vec![0u16; total_tok * hc * d];
                    let mut p_tmp = vec![0.0f32; total_tok * hc];
                    self.g0.gpu.dtoh(&mut h_tmp, gr0.h_all.ptr)?;
                    self.g0.gpu.dtoh(&mut p_tmp, gr0.pre_mix_all.ptr)?;
                    self.g0.gpu.sync()?;
                    drop(gr0);
                    let gr1 = alloc_gpu_res(&self.g1.gpu)?;
                    self.g1.gpu.htod_sync(gr1.h_all.ptr, &h_tmp)?;
                    self.g1.gpu.htod_sync(gr1.pre_mix_all.ptr, &p_tmp)?;
                    gpu_res_bufs = Some(gr1);
                }
            }

            // opt13: Pre-dequantize ALL attention dense matrices ONCE per layer on GPU0 non-Engram (171.5 MiB < 320 - 68 MiB!)
            let align256 = |x: usize| (x + 255) & !255;
            let attn_cache: Option<LayerAttnF16Cache> = if gpu_res_bufs.is_some() && !lw.is_engram && c.o_groups == 8 {
                let mut off = 0usize;
                let mut place = |w: &GpuMatF16| -> Result<Option<u64>> {
                    let bytes = align256(w.out * w.inp * 2);
                    if off + bytes > gc.sc.dense_w_f16.bytes.saturating_sub(70 * 1024 * 1024) {
                        return Ok(None);
                    }
                    let p = gc.sc.dense_w_f16.ptr + off as u64;
                    deq_i8_to_ptr(&gc.gpu, &gc.fm, w, p)?;
                    off += bytes;
                    Ok(Some(p))
                };
                if let (Some(wq_a), Some(wq_b), Some(wkv), Some(wo_b)) = (
                    place(&lw.wq_a)?, place(&lw.wq_b)?, place(&lw.wkv)?, place(&lw.wo_b)?,
                ) {
                    let mut wo_a = [0u64; 8];
                    let mut ok = true;
                    for gi in 0..8 {
                        if let Some(p) = place(&lw.wo_a_groups[gi])? { wo_a[gi] = p; } else { ok = false; break; }
                    }
                    if ok {
                        Some(LayerAttnF16Cache { wq_a, wq_b, wkv, wo_a, wo_b, scratch_off: off })
                    } else { None }
                } else { None }
            } else { None };

            // Phase A: pre-MoE (Engram, HC, Attn, ffn_norm) in `ch`-token chunks per stream
            for si in 0..b {
                for pos0 in (0..seq_len).step_by(ch) {
                    let m = (pos0 + ch).min(seq_len) - pos0;
                    let t_start = si * seq_len + pos0;
                    if let Some(gr) = gpu_res_bufs.as_ref() {
                        let chunk_res = GpuResChunk {
                            h_ptr: gr.h_all.ptr + (t_start * hc * d * 2) as u64,
                            x_norm_ptr: gr.x_norm_all.ptr + (t_start * d * 2) as u64,
                            moe_y_ptr: gr.moe_y_all.ptr + (t_start * d * 4) as u64,
                            hc_mix_ptr: gr.hc_mix_f_all.ptr + (t_start * 24 * 4) as u64,
                            g_logits_ptr: gr.g_logits_all.ptr + (t_start * c.n_experts * 4) as u64,
                            pre_mix_ptr: gr.pre_mix_all.ptr + (t_start * hc * 4) as u64,
                        };
                        let _ = self.run_layer_pre_moe_seq(l, &mut states[si], &mut [], &[], pos0, m, Some(chunk_res), attn_cache.as_ref())?;
                    } else {
                        let h_slice = &mut h_all[t_start * hc * d..(t_start + m) * hc * d];
                        let pm_slice = &pre_mix_all[t_start * hc..(t_start + m) * hc];
                        let (xn, sho, gl, fp, fo, fc) = self.run_layer_pre_moe_seq(l, &mut states[si], h_slice, pm_slice, pos0, m, None, None)?;
                        x_norm_all[t_start * d..(t_start + m) * d].copy_from_slice(&xn);
                        moe_y_all[t_start * d..(t_start + m) * d].copy_from_slice(&sho); // seed with shared expert
                        g_logits_all[t_start * c.n_experts..(t_start + m) * c.n_experts].copy_from_slice(&gl);
                        f_pre_all[t_start * hc..(t_start + m) * hc].copy_from_slice(&fp);
                        f_post_all[t_start * hc..(t_start + m) * hc].copy_from_slice(&fo);
                        f_comb_all[t_start * hc * hc..(t_start + m) * hc * hc].copy_from_slice(&fc);
                    }
                }
            }
            if let Some(gr) = gpu_res_bufs.as_ref() {
                // opt13 Phase A2: Dequant gate_w + sh_w1 + sh_w3 + sh_w2 ONCE per layer (71.25 MiB < 88 MiB on ALL 40 layers!)
                let td2 = Instant::now();
                let mut foff = 0usize;
                let g_ptr = gc.sc.dense_w_f16.ptr + foff as u64;
                deq_i8_to_ptr(&gc.gpu, &gc.fm, &lw.gate_w, g_ptr)?; foff += align256(lw.gate_w.out * lw.gate_w.inp * 2);
                let s1_ptr = gc.sc.dense_w_f16.ptr + foff as u64;
                deq_i8_to_ptr(&gc.gpu, &gc.fm, &lw.sh_w1, s1_ptr)?; foff += align256(lw.sh_w1.out * lw.sh_w1.inp * 2);
                let s3_ptr = gc.sc.dense_w_f16.ptr + foff as u64;
                deq_i8_to_ptr(&gc.gpu, &gc.fm, &lw.sh_w3, s3_ptr)?; foff += align256(lw.sh_w3.out * lw.sh_w3.inp * 2);
                let s2_ptr = gc.sc.dense_w_f16.ptr + foff as u64;
                deq_i8_to_ptr(&gc.gpu, &gc.fm, &lw.sh_w2, s2_ptr)?; foff += align256(lw.sh_w2.out * lw.sh_w2.inp * 2);
                // opt19: Super-batch Phase A2 at m=2048 (8x fewer cuBLAS weight re-reads!) using tail of dense_w_f16 (0 extra VRAM!)
                let a2_need_per_tok = d * 4 + d * 2 + c.inter * 4 * 3;
                let a2_free = gc.sc.dense_w_f16.bytes.saturating_sub(foff + 4096);
                let a2_max_m = (a2_free / a2_need_per_tok).min(2048).min(total_tok);
                if a2_max_m > ch {
                    let mut soff = foff;
                    let a2_x32 = gc.sc.dense_w_f16.ptr + soff as u64; soff += align256(a2_max_m * d * 4);
                    let a2_x16 = gc.sc.dense_w_f16.ptr + soff as u64; soff += align256(a2_max_m * d * 2);
                    let a2_g   = gc.sc.dense_w_f16.ptr + soff as u64; soff += align256(a2_max_m * c.inter * 4);
                    let a2_u   = gc.sc.dense_w_f16.ptr + soff as u64; soff += align256(a2_max_m * c.inter * 4);
                    let a2_mid = gc.sc.dense_w_f16.ptr + soff as u64; soff += align256(a2_max_m * c.inter * 4);
                    debug_assert!(soff <= gc.sc.dense_w_f16.bytes);
                    for t_start in (0..total_tok).step_by(a2_max_m) {
                        let m = (t_start + a2_max_m).min(total_tok) - t_start;
                        let nd = (m * d) as u32;
                        gc.gpu.launch(gc.fm.bf16_to_f32, (nd.div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(gr.x_norm_all.ptr + (t_start * d * 2) as u64),
                            Arg::P(a2_x32),
                            Arg::I(nd as i32),
                        ])?;
                        launch_f32_to_f16(&gc.gpu, &gc.fm, a2_x32, a2_x16, m * d)?;
                        gc.gpu.gemm_f16(a2_x16, g_ptr, gr.g_logits_all.ptr + (t_start * c.n_experts * 4) as u64, m, d, c.n_experts, c.n_experts)?;
                        gc.gpu.gemm_f16(a2_x16, s1_ptr, a2_g, m, d, c.inter, c.inter)?;
                        gc.gpu.gemm_f16(a2_x16, s3_ptr, a2_u, m, d, c.inter, c.inter)?;
                        gc.gpu.launch(gc.fm.swiglu_sep, (((m * c.inter) as u32).div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(a2_g), Arg::P(a2_u), Arg::P(a2_mid),
                            Arg::I((m * c.inter) as i32), Arg::F(c.swiglu_limit),
                        ])?;
                        launch_f32_to_f16(&gc.gpu, &gc.fm, a2_mid, a2_x16, m * c.inter)?;
                        gc.gpu.gemm_f16(a2_x16, s2_ptr, gr.moe_y_all.ptr + (t_start * d * 4) as u64, m, c.inter, d, d)?;
                    }
                } else {
                    for t_start in (0..total_tok).step_by(ch) {
                        let m = (t_start + ch).min(total_tok) - t_start;
                        let nd = (m * d) as u32;
                        gc.gpu.launch(gc.fm.bf16_to_f32, (nd.div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(gr.x_norm_all.ptr + (t_start * d * 2) as u64),
                            Arg::P(gc.sc.x_f32.ptr),
                            Arg::I(nd as i32),
                        ])?;
                        gemm_f32_predeq(&gc.gpu, &gc.fm, &gc.sc, gc.sc.x_f32.ptr, &lw.gate_w, g_ptr, gr.g_logits_all.ptr + (t_start * c.n_experts * 4) as u64, m)?;
                        gemm_f32_predeq(&gc.gpu, &gc.fm, &gc.sc, gc.sc.x_f32.ptr, &lw.sh_w1, s1_ptr, gc.sc.sh_g.ptr, m)?;
                        gemm_f32_predeq(&gc.gpu, &gc.fm, &gc.sc, gc.sc.x_f32.ptr, &lw.sh_w3, s3_ptr, gc.sc.sh_u.ptr, m)?;
                        gc.gpu.launch(gc.fm.swiglu_sep, (((m * c.inter) as u32).div_ceil(256), 1, 1), 256, 0, &[
                            Arg::P(gc.sc.sh_g.ptr), Arg::P(gc.sc.sh_u.ptr), Arg::P(gc.sc.sh_mid.ptr),
                            Arg::I((m * c.inter) as i32), Arg::F(c.swiglu_limit),
                        ])?;
                        gemm_f32_predeq(&gc.gpu, &gc.fm, &gc.sc, gc.sc.sh_mid.ptr, &lw.sh_w2, s2_ptr, gr.moe_y_all.ptr + (t_start * d * 4) as u64, m)?;
                    }
                }
                self.stats.lock().unwrap().dense_us += td2.elapsed().as_micros();
                // Single batched download of router logits per layer (syncs Phase A+A2 async launches!)
                gc.gpu.dtoh(&mut g_logits_all, gr.g_logits_all.ptr)?;
                gc.gpu.sync()?;
            }

            // Phase B: Top-6 routing across ALL total_tok tokens -> 384 buckets!
            let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_experts];
            let bias = &lw.gate_bias;
            let routes: Vec<[(usize, f32); 6]> = (0..total_tok)
                .into_par_iter()
                .map(|ti| {
                    let lr = &g_logits_all[ti * c.n_experts..(ti + 1) * c.n_experts];
                    let mut scores = [0.0f32; 384];
                    let mut best = [(f32::NEG_INFINITY, 0usize); 6];
                    for e in 0..c.n_experts {
                        let sc = softplus(lr[e]).sqrt();
                        scores[e] = sc;
                        let key = sc + bias[e];
                        if key > best[5].0 {
                            best[5] = (key, e);
                            let mut j = 5;
                            while j > 0 && best[j].0 > best[j - 1].0 {
                                best.swap(j, j - 1);
                                j -= 1;
                            }
                        }
                    }
                    let wsum: f32 = best.iter().map(|&(_, e)| scores[e]).sum::<f32>().max(1e-12);
                    let mut out = [(0usize, 0.0f32); 6];
                    for k in 0..6 {
                        let e = best[k].1;
                        out[k] = (e, scores[e] / wsum * c.route_scale);
                    }
                    out
                })
                .collect();
            for (ti, r) in routes.into_iter().enumerate() {
                for (e, wt) in r {
                    buckets[e].push((ti, wt));
                }
            }
            {
                let mut ec = self.expert_counts.lock().unwrap();
                for (e, bkt) in buckets.iter().enumerate() {
                    ec[l][e] += bkt.len() as u64;
                }
            }

            // Phase C: Execute EVERY active expert ONCE on GPU Tensor Cores.
            // When total_tok * d * 4 <= 400 MiB (up to ~20K tokens), upload x_norm_all + moe_y_all ONCE per layer
            // and gather/scatter-add DIRECTLY on GPU — deletes ~320 GB CPU copy/add + ~160 GB PCIe bounce + 7,360 syncs!
            let mut gpu_hits = 0u64;
            let mut cpu_hits = 0u64;
            let mut exp_gpu_us = 0u128;
            let mut exp_cpu_us = 0u128;
            let xy_bytes = total_tok * d * 4;
            let try_gpu_xy = if gpu_res_bufs.is_none() && xy_bytes <= 400 * 1024 * 1024 {
                if let (Ok(xd), Ok(yd)) = (
                    gc.gpu.alloc(xy_bytes),
                    gc.gpu.alloc(xy_bytes),
                ) {
                    gc.gpu.htod_sync(xd.ptr, &x_norm_all)?;
                    gc.gpu.htod_sync(yd.ptr, &moe_y_all)?;
                    Some((xd, yd))
                } else {
                    None
                }
            } else {
                None
            };
            let use_batched_iw = gpu_res_bufs.is_some() || try_gpu_xy.is_some();
            // Upload ALL routed (idx, wts) for the entire layer in 2 tiny transfers (ZERO per-expert htod_sync!)
            let (all_idx_buf, all_wts_buf, bucket_offs) = if use_batched_iw {
                let mut flat_idx = Vec::with_capacity(total_tok * 6);
                let mut flat_wts = Vec::with_capacity(total_tok * 6);
                let mut offs = vec![0usize; c.n_experts];
                for (e, items) in buckets.iter().enumerate() {
                    offs[e] = flat_idx.len();
                    for &(ti, wt) in items {
                        flat_idx.push(ti as i32);
                        flat_wts.push(wt);
                    }
                }
                // Pad tail by 8 zeros so m_pad=8 kernels on the final bucket never read past allocation.
                flat_idx.resize(flat_idx.len() + 8, 0);
                flat_wts.resize(flat_wts.len() + 8, 0.0);
                let ib = gc.gpu.upload(&flat_idx)?;
                let wb = gc.gpu.upload(&flat_wts)?;
                (Some(ib), Some(wb), offs)
            } else {
                (None, None, Vec::new())
            };
            let need_host_pack = !use_batched_iw;
            let mut x_pack = if need_host_pack { vec![0.0f32; MAX_EXP_TOK * d] } else { Vec::new() };
            let mut w_pack = if need_host_pack { vec![0.0f32; MAX_EXP_TOK] } else { Vec::new() };
            let mut o_pack = if need_host_pack { vec![0.0f32; MAX_EXP_TOK * d] } else { Vec::new() };

            if use_batched_iw && pinned_stage.is_some() {
                const SLOT_BYTES: usize = 16 * 1024 * 1024;
                let pack_cpu = |dst: &mut [u8], ce: &CpuExpert| -> Option<(usize, [usize; 7])> {
                    let a256 = |x: usize| (x + 255) & !255;
                    let mut off = 0usize;
                    let mut offs = [0usize; 7];
                    let put = |dst: &mut [u8], off: &mut usize, src: &[u8]| -> Option<usize> {
                        let start = *off;
                        let end = start + src.len();
                        if end > SLOT_BYTES { return None; }
                        dst[start..end].copy_from_slice(src);
                        *off = a256(end);
                        Some(start)
                    };
                    let f32_bytes = |s: &[f32]| -> &[u8] {
                        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) }
                    };
                    offs[0] = put(dst, &mut off, &ce.gu_tiles)?;
                    offs[1] = put(dst, &mut off, &ce.dn_tiles)?;
                    offs[2] = put(dst, &mut off, f32_bytes(&ce.gu_srow))?;
                    offs[3] = if let Some(s) = &ce.gu_out_signs { put(dst, &mut off, f32_bytes(s))? } else { 0 };
                    offs[4] = put(dst, &mut off, f32_bytes(&ce.dn_srow))?;
                    offs[5] = put(dst, &mut off, f32_bytes(&ce.dn_in_signs))?;
                    offs[6] = if let Some(s) = &ce.dn_out_signs { put(dst, &mut off, f32_bytes(s))? } else { 0 };
                    Some((off.min(SLOT_BYTES), offs))
                };
                let (Some(ib), Some(wb)) = (all_idx_buf.as_ref(), all_wts_buf.as_ref()) else {
                    unreachable!();
                };
                let mut gpu_items: Vec<(usize, usize, usize)> = Vec::new();
                let mut cpu_items: Vec<(usize, usize, usize)> = Vec::new();
                for (e, items) in buckets.iter().enumerate() {
                    if items.is_empty() { continue; }
                    let base_off = bucket_offs[e];
                    let is_gpu = matches!(lw.experts[e], ExpertSlot::Gpu(_));
                    for (ci_blk, ch_items) in items.chunks(MAX_EXP_TOK).enumerate() {
                        let rec = (e, base_off + ci_blk * MAX_EXP_TOK, ch_items.len());
                        if is_gpu { gpu_items.push(rec); } else { cpu_items.push(rec); }
                    }
                }
                let dev_slots = [gc.sc.exp_stream_raw.ptr, gc.sc.exp_stream_raw.ptr + SLOT_BYTES as u64];
                let pbuf = pinned_stage.as_mut().unwrap().as_mut_slice::<u8>();
                let (hslot0, hslot1) = pbuf.split_at_mut(SLOT_BYTES);
                let mut hslots: [&mut [u8]; 2] = [hslot0, hslot1];
                let mut slot_busy = [false, false];
                let mut slot_staged: [Option<(u64, [usize; 7])>; 2] = [None, None];
                let mut slot_exp: [Option<usize>; 2] = [None, None];

                // Helper: stage cpu_items[ci] into slot s on side DMA engine (free fn to avoid closure borrow overlap)
                let enqueue_cpu = |ci: usize, s: usize,
                                   hslots: &mut [&mut [u8]; 2],
                                   slot_busy: &mut [bool; 2],
                                   slot_staged: &mut [Option<(u64, [usize; 7])>; 2],
                                   slot_exp: &mut [Option<usize>; 2]| -> Result<bool> {
                    let (e, _, _) = cpu_items[ci];
                    let ExpertSlot::Cpu(ce) = &lw.experts[e] else { return Ok(false); };
                    if let (Some(pk), Some(pbuf)) = (ce.packed, lw.pinned_cpu_buf.as_ref()) {
                        if slot_busy[s] {
                            gc.gpu.wait(gc.sc.comp_done[s], true)?;
                        }
                        gc.gpu.htod_side(dev_slots[s], &pbuf.as_slice::<u8>()[pk.off..pk.off + pk.len])?;
                        gc.gpu.record(gc.sc.dma_done[s], true)?;
                        slot_busy[s] = true;
                        slot_staged[s] = Some((dev_slots[s], pk.offs));
                        slot_exp[s] = Some(e);
                        return Ok(true);
                    }
                    if slot_busy[s] {
                        gc.gpu.event_sync(gc.sc.dma_done[s])?;
                    }
                    let Some((nbytes, offs)) = pack_cpu(hslots[s], ce) else {
                        slot_staged[s] = None;
                        slot_exp[s] = None;
                        return Ok(false);
                    };
                    if slot_busy[s] {
                        gc.gpu.wait(gc.sc.comp_done[s], true)?;
                    }
                    gc.gpu.htod_side(dev_slots[s], &hslots[s][..nbytes])?;
                    gc.gpu.record(gc.sc.dma_done[s], true)?;
                    slot_busy[s] = true;
                    slot_staged[s] = Some((dev_slots[s], offs));
                    slot_exp[s] = Some(e);
                    Ok(true)
                };

                // 1. Kick off cpu_items[0] async pinned DMA BEFORE launching ALL GPU-resident experts!
                let mut cur_slot = 0usize;
                let mut staged_ok = false;
                if !cpu_items.is_empty() {
                    staged_ok = enqueue_cpu(0, 0, &mut hslots, &mut slot_busy, &mut slot_staged, &mut slot_exp)?;
                }

                // 2. Launch ALL GPU-resident experts asynchronously (overlaps completely with cpu_items[0] DMA!)
                let te_g = Instant::now();
                for &(e, off, nt) in &gpu_items {
                    gpu_hits += nt as u64;
                    let ExpertSlot::Gpu(ge) = &lw.experts[e] else { continue; };
                    let ip = ib.ptr + (off * 4) as u64;
                    let wp = wb.ptr + (off * 4) as u64;
                    let (x_dev, y_dev, x_is_bf16) = if let Some(gr) = gpu_res_bufs.as_ref() {
                        (gr.x_norm_all.ptr, gr.moe_y_all.ptr, true)
                    } else if let Some((xd, yd)) = try_gpu_xy.as_ref() {
                        (xd.ptr, yd.ptr, false)
                    } else {
                        (0u64, 0u64, false)
                    };
                    let on_gpu_xy = if x_dev != 0 { Some((x_dev, y_dev, ip, wp, nt, x_is_bf16)) } else { None };
                    static M8_PREFILL_MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    let m8_prefill_max = *M8_PREFILL_MAX.get_or_init(|| {
                        std::env::var("FITQ2_M8_PREFILL_MAX").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(16)
                    });
                    if x_dev != 0 && nt <= m8_prefill_max && (ge.gu_code_idx == 2 || ge.gu_code_idx == 4) && (ge.dn_code_idx == 2 || ge.dn_code_idx == 4) {
                        // opt29+34: Route small prefill buckets (nt <= m8_prefill_max, chunks of <=8) to m1_x2 / m8_xnv
                        // (40.4 us vs hmma75_fq1_t16 141.1 us -> 1.74-3.5x faster even at nt=9..16!)
                        let mut ch0 = 0usize;
                        while ch0 < nt {
                            let cnt = (nt - ch0).min(8);
                            self.run_gpu_expert_chunk_xy(gc, lw, ge, x_dev, x_is_bf16, ip + (ch0 * 4) as u64, wp + (ch0 * 4) as u64, cnt, y_dev)?;
                            ch0 += cnt;
                        }
                    } else {
                        let gu_os = ge.gu_out_signs.unwrap_or(0);
                        let dn_os = ge.dn_out_signs.unwrap_or(0);
                        self.run_expert_tc_on_gpu(
                            gc, lw.gu_sign_in_gpu.ptr,
                            ge.gu_streams, ge.gu_srow, gu_os, ge.gu_code_idx, ge.gu_unit, ge.gu_desc.centre,
                            ge.dn_streams, ge.dn_srow, ge.dn_in_signs, dn_os, ge.dn_code_idx, ge.dn_unit, ge.dn_desc.centre,
                            0, on_gpu_xy, &[], &[], &mut [],
                        )?;
                    }
                }
                exp_gpu_us += te_g.elapsed().as_micros();

                // 3. Ping-pong CPU experts: compute slot cur_slot while DMAing cpu_items[ci+1] into slot 1-cur_slot!
                let te_c = Instant::now();
                for ci in 0..cpu_items.len() {
                    let (e, off, nt) = cpu_items[ci];
                    cpu_hits += nt as u64;
                    let ExpertSlot::Cpu(ce) = &lw.experts[e] else { continue; };
                    let ip = ib.ptr + (off * 4) as u64;
                    let wp = wb.ptr + (off * 4) as u64;
                    let on_gpu_xy = if let Some(gr) = gpu_res_bufs.as_ref() {
                        Some((gr.x_norm_all.ptr, gr.moe_y_all.ptr, ip, wp, nt, true))
                    } else {
                        try_gpu_xy.as_ref().map(|(xd, yd)| (xd.ptr, yd.ptr, ip, wp, nt, false))
                    };
                    let this_staged = if staged_ok && slot_exp[cur_slot] == Some(e) {
                        gc.gpu.wait(gc.sc.dma_done[cur_slot], false)?;
                        slot_staged[cur_slot]
                    } else {
                        gc.gpu.side_sync()?;
                        None
                    };
                    let mut next_slot = cur_slot;
                    let mut next_ok = false;
                    if ci + 1 < cpu_items.len() {
                        if cpu_items[ci + 1].0 == e && this_staged.is_some() {
                            next_slot = cur_slot;
                            next_ok = true;
                        } else {
                            next_slot = 1 - cur_slot;
                            next_ok = enqueue_cpu(ci + 1, next_slot, &mut hslots, &mut slot_busy, &mut slot_staged, &mut slot_exp)?;
                        }
                    }
                    self.run_cpu_expert_stream_tc(
                        gc, lw.gu_sign_in_gpu.ptr, ce, lw.pinned_cpu_buf.as_ref(), on_gpu_xy, this_staged, &[], &[], &mut [],
                    )?;
                    if this_staged.is_some() && next_slot != cur_slot {
                        gc.gpu.record(gc.sc.comp_done[cur_slot], false)?;
                    } else if this_staged.is_some() {
                        // Same expert reused next iteration; will record when slot flips or loop ends
                        gc.gpu.record(gc.sc.comp_done[cur_slot], false)?;
                    }
                    cur_slot = next_slot;
                    staged_ok = next_ok;
                }
                gc.gpu.side_sync()?;
                exp_cpu_us += te_c.elapsed().as_micros();
            } else {
                for (e, items) in buckets.iter().enumerate() {
                    if items.is_empty() {
                        continue;
                    }
                    let base_off = if use_batched_iw { bucket_offs[e] } else { 0 };
                    for (ci_blk, ch_items) in items.chunks(MAX_EXP_TOK).enumerate() {
                        let nt = ch_items.len();
                        let off = base_off + ci_blk * MAX_EXP_TOK;
                        let on_gpu_xy = if let (Some(ib), Some(wb)) = (all_idx_buf.as_ref(), all_wts_buf.as_ref()) {
                            let ip = ib.ptr + (off * 4) as u64;
                            let wp = wb.ptr + (off * 4) as u64;
                            if let Some(gr) = gpu_res_bufs.as_ref() {
                                Some((gr.x_norm_all.ptr, gr.moe_y_all.ptr, ip, wp, nt, true))
                            } else {
                                try_gpu_xy.as_ref().map(|(xd, yd)| (xd.ptr, yd.ptr, ip, wp, nt, false))
                            }
                        } else {
                            None
                        };
                        if on_gpu_xy.is_none() {
                            for (ci, &(_, wt)) in ch_items.iter().enumerate() {
                                w_pack[ci] = wt;
                            }
                            x_pack[..nt * d]
                                .par_chunks_mut(d)
                                .enumerate()
                                .for_each(|(ci, dst)| {
                                    let ti = ch_items[ci].0;
                                    dst.copy_from_slice(&x_norm_all[ti * d..(ti + 1) * d]);
                                });
                        }
                        let te = Instant::now();
                        match &lw.experts[e] {
                            ExpertSlot::Gpu(ge) => {
                                gpu_hits += nt as u64;
                                let gu_os = ge.gu_out_signs.unwrap_or(0);
                                let dn_os = ge.dn_out_signs.unwrap_or(0);
                                self.run_expert_tc_on_gpu(
                                    gc,
                                    lw.gu_sign_in_gpu.ptr,
                                    ge.gu_streams, ge.gu_srow, gu_os, ge.gu_code_idx, ge.gu_unit, ge.gu_desc.centre,
                                    ge.dn_streams, ge.dn_srow, ge.dn_in_signs, dn_os, ge.dn_code_idx, ge.dn_unit, ge.dn_desc.centre,
                                    0,
                                    on_gpu_xy,
                                    if on_gpu_xy.is_some() { &[] } else { &x_pack[..nt * d] },
                                    if on_gpu_xy.is_some() { &[] } else { &w_pack[..nt] },
                                    if on_gpu_xy.is_some() { &mut [] } else { &mut o_pack[..nt * d] },
                                )?;
                                exp_gpu_us += te.elapsed().as_micros();
                            }
                            ExpertSlot::Cpu(ce) => {
                                cpu_hits += nt as u64;
                                self.run_cpu_expert_stream_tc(
                                    gc,
                                    lw.gu_sign_in_gpu.ptr,
                                    ce,
                                    lw.pinned_cpu_buf.as_ref(),
                                    on_gpu_xy,
                                    None,
                                    if on_gpu_xy.is_some() { &[] } else { &x_pack[..nt * d] },
                                    if on_gpu_xy.is_some() { &[] } else { &w_pack[..nt] },
                                    if on_gpu_xy.is_some() { &mut [] } else { &mut o_pack[..nt * d] },
                                )?;
                                exp_cpu_us += te.elapsed().as_micros();
                            }
                        }
                        if on_gpu_xy.is_none() {
                            for (ci, &(ti, _)) in ch_items.iter().enumerate() {
                                let dst = &mut moe_y_all[ti * d..(ti + 1) * d];
                                let src = &o_pack[ci * d..(ci + 1) * d];
                                for j in 0..d {
                                    dst[j] += src[j];
                                }
                            }
                        }
                    }
                }
            }
            if let Some((_xd, yd)) = try_gpu_xy {
                gc.gpu.dtoh(&mut moe_y_all, yd.ptr)?;
                gc.gpu.sync()?;
            }

            // Phase D: ON-GPU BF16 hc_post (0.13 s total!) or parallel in-place CPU fallback
            let thc = Instant::now();
            if let Some(gr) = gpu_res_bufs.as_ref() {
                gc.gpu.launch(gc.fm.hc_post_bf16, (total_tok as u32, 1, 1), 256, 0, &[
                    Arg::P(gr.h_all.ptr),
                    Arg::P(gr.moe_y_all.ptr),
                    Arg::P(gr.hc_mix_f_all.ptr),
                    Arg::I(d as i32),
                ])?;
                gc.gpu.launch(gc.fm.extract_pre4_from_mix24, (((total_tok * 4) as u32).div_ceil(256), 1, 1), 256, 0, &[
                    Arg::P(gr.hc_mix_f_all.ptr),
                    Arg::P(gr.pre_mix_all.ptr),
                    Arg::I(total_tok as i32),
                ])?;
                gc.gpu.sync()?;
            } else {
                h_all
                    .par_chunks_mut(hc * d)
                    .zip(moe_y_all.par_chunks(d))
                    .zip(f_post_all.par_chunks(hc))
                    .zip(f_comb_all.par_chunks(hc * hc))
                    .for_each(|(((h_row, my), post), comb)| {
                        if d <= 5120 && hc == 4 {
                            let (r0, rest) = h_row.split_at_mut(d);
                            let (r1, rest) = rest.split_at_mut(d);
                            let (r2, r3) = rest.split_at_mut(d);
                            let (p0, p1, p2, p3) = (post[0], post[1], post[2], post[3]);
                            let (c00, c01, c02, c03) = (comb[0], comb[1], comb[2], comb[3]);
                            let (c10, c11, c12, c13) = (comb[4], comb[5], comb[6], comb[7]);
                            let (c20, c21, c22, c23) = (comb[8], comb[9], comb[10], comb[11]);
                            let (c30, c31, c32, c33) = (comb[12], comb[13], comb[14], comb[15]);
                            for i in 0..d {
                                let xi = round_bf16(my[i]);
                                let (a, b, c_, e) = (r0[i], r1[i], r2[i], r3[i]);
                                r0[i] = round_bf16(p0 * xi + c00 * a + c10 * b + c20 * c_ + c30 * e);
                                r1[i] = round_bf16(p1 * xi + c01 * a + c11 * b + c21 * c_ + c31 * e);
                                r2[i] = round_bf16(p2 * xi + c02 * a + c12 * b + c22 * c_ + c32 * e);
                                r3[i] = round_bf16(p3 * xi + c03 * a + c13 * b + c23 * c_ + c33 * e);
                            }
                        } else {
                            let my_r: Vec<f32> = my.iter().map(|&v| round_bf16(v)).collect();
                            let nh = hc_post_pub(c, &my_r, h_row, post, comb);
                            h_row.copy_from_slice(&nh);
                        }
                    });
                pre_mix_all.copy_from_slice(&f_pre_all);
            }
            let hc_us = thc.elapsed().as_micros();

            {
                let mut gs = self.stats.lock().unwrap();
                gs.gpu_expert_hits += gpu_hits;
                gs.cpu_expert_hits += cpu_hits;
                gs.expert_gpu_us += exp_gpu_us;
                gs.expert_cpu_us += exp_cpu_us;
                gs.hc_us += hc_us;
            }
            if l % 5 == 0 || l == c.n_layers - 1 {
                eprintln!(
                    "prefill B={b} L={total_tok} layer {l}/{} | {:.2} s (exp_gpu={:.0}ms exp_stream_tc={:.0}ms) | elapsed {:.1} s",
                    c.n_layers,
                    t_l.elapsed().as_secs_f32(),
                    exp_gpu_us as f64 / 1000.0,
                    exp_cpu_us as f64 / 1000.0,
                    t_pref.elapsed().as_secs_f32(),
                );
            }
        }
        Ok(())
        })?;

        // If this is pipeline stage 0 (ends before SPLIT_LAYER), return handoff state for GPU 1!
        if l_end < c.n_layers {
            let out_split = if let Some(gr0) = gpu_res_bufs.take() {
                let mut h_tmp = vec![0u16; total_tok * hc * d];
                let mut p_tmp = vec![0.0f32; total_tok * hc];
                self.g0.gpu.dtoh(&mut h_tmp, gr0.h_all.ptr)?;
                self.g0.gpu.dtoh(&mut p_tmp, gr0.pre_mix_all.ptr)?;
                self.g0.gpu.sync()?;
                drop(gr0);
                PrefillSplitIn { h_bf16: h_tmp, h_f32: Vec::new(), pre_mix: p_tmp, use_gpu_res: true }
            } else {
                PrefillSplitIn { h_bf16: Vec::new(), h_f32: h_all, pre_mix: pre_mix_all, use_gpu_res: false }
            };
            let after = *self.stats.lock().unwrap();
            let delta = Fitq2CudaStats {
                steps: after.steps - before.steps,
                prefill_tokens: total_tok as u64,
                gpu_expert_hits: after.gpu_expert_hits - before.gpu_expert_hits,
                cpu_expert_hits: after.cpu_expert_hits - before.cpu_expert_hits,
                engram_rows: after.engram_rows - before.engram_rows,
                dense_us: after.dense_us - before.dense_us,
                attn_us: after.attn_us - before.attn_us,
                expert_gpu_us: after.expert_gpu_us - before.expert_gpu_us,
                expert_cpu_us: after.expert_cpu_us - before.expert_cpu_us,
                engram_us: after.engram_us - before.engram_us,
                hc_us: after.hc_us - before.hc_us,
            };
            return Ok((Some(out_split), Vec::new(), delta));
        }

        // Advance pos & compute last-token logits on GPU 1
        for si in 0..b {
            states[si].pos = seq_len;
        }
        let mut x_out = vec![0.0f32; b * d];
        if let Some(gr1) = gpu_res_bufs.take() {
            let mut h_last = vec![0u16; hc * d];
            let mut p_last = vec![0.0f32; hc];
            let mut h_last_f32 = vec![0.0f32; hc * d];
            for si in 0..b {
                let ti = si * seq_len + (seq_len - 1);
                self.g1.gpu.dtoh(&mut h_last, gr1.h_all.ptr + (ti * hc * d * 2) as u64)?;
                self.g1.gpu.dtoh(&mut p_last, gr1.pre_mix_all.ptr + (ti * hc * 4) as u64)?;
                self.g1.gpu.sync()?;
                for i in 0..hc * d {
                    h_last_f32[i] = f32::from_bits((h_last[i] as u32) << 16);
                }
                let mut x = hc_pre_pub(c, &h_last_f32, &p_last);
                rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
                x_out[si * d..(si + 1) * d].copy_from_slice(&x);
            }
            drop(gr1);
        } else {
            for si in 0..b {
                let ti = si * seq_len + (seq_len - 1);
                let mut x = hc_pre_pub(c, &h_all[ti * hc * d..(ti + 1) * hc * d], &pre_mix_all[ti * hc..(ti + 1) * hc]);
                rmsnorm_inplace(&mut x, &self.out_norm, c.eps);
                x_out[si * d..(si + 1) * d].copy_from_slice(&x);
            }
        }
        let (gpu, fm, sc) = (&self.g1.gpu, &self.g1.fm, &self.g1.sc);
        gpu.htod_sync(sc.x_f32.ptr, &x_out)?;
        gemm_f32_via_f16(gpu, fm, sc, sc.x_f32.ptr, sc.lm_head.as_ref().unwrap(), sc.logits.ptr, b)?;
        let mut flat_logits = vec![0.0f32; b * c.vocab];
        gpu.dtoh(&mut flat_logits, sc.logits.ptr).context("prefill lm_head dtoh")?;
        gpu.sync().context("prefill lm_head sync")?;
        eprintln!("prefill B={b} L={total_tok} [L{l_start}..{l_end}] COMPLETE in {:.1} s ({:.1} tok/s)", t_pref.elapsed().as_secs_f32(), total_tok as f64 / t_pref.elapsed().as_secs_f64().max(1e-9));
        let mut logits = Vec::with_capacity(b);
        for si in 0..b {
            logits.push(flat_logits[si * c.vocab..(si + 1) * c.vocab].to_vec());
        }
        let after = *self.stats.lock().unwrap();
        let delta = Fitq2CudaStats {
            steps: after.steps - before.steps,
            prefill_tokens: total_tok as u64,
            gpu_expert_hits: after.gpu_expert_hits - before.gpu_expert_hits,
            cpu_expert_hits: after.cpu_expert_hits - before.cpu_expert_hits,
            engram_rows: after.engram_rows - before.engram_rows,
            dense_us: after.dense_us - before.dense_us,
            attn_us: after.attn_us - before.attn_us,
            expert_gpu_us: after.expert_gpu_us - before.expert_gpu_us,
            expert_cpu_us: after.expert_cpu_us - before.expert_cpu_us,
            engram_us: after.engram_us - before.engram_us,
            hc_us: after.hc_us - before.hc_us,
        };
        Ok((None, logits, delta))
    }
}

/// Gate 2: batched prefill + decode for `B` concurrent streams, all with the SAME prompt length (e.g. 16,384).
/// Model stays resident in VRAM + RAM across calls!
pub fn bench_concurrent_swap(
    m: &mut Fitq2CudaModel,
    prompt: &[u32],
    batch: usize,
    decode_tokens: usize,
    chunk_size: usize,
) -> Result<(f64, f64, Vec<Vec<u32>>, Fitq2CudaStats)> {
    let swap_on = std::env::var("FITQ2_SWAP").ok().as_deref() == Some("1");
    if !swap_on {
        return bench_concurrent(m, prompt, batch, decode_tokens, chunk_size);
    }
    let swap_prefill_max: usize = std::env::var("FITQ2_SWAP_PREFILL_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let swap_min_heat: f64 = std::env::var("FITQ2_SWAP_MIN_HEAT").ok().and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let (mut swap_heat, mut swap_prev) = m.init_swap_state();
    let chunk = chunk_size.clamp(1, MAX_CHUNK);
    let mut states: Vec<CudaState> = (0..batch)
        .map(|_| CudaState::new(m, prompt.len() + decode_tokens + 64))
        .collect::<Result<Vec<_>>>()?;
    let tp = Instant::now();
    let (logits, pre_st) = m.prefill_one_pass(&mut states, prompt, chunk)?;
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;
    if swap_prefill_max > 0 {
        let ts0 = Instant::now();
        let nsw = m.maintain_swaps(&mut swap_heat, &mut swap_prev, swap_prefill_max, swap_min_heat, 1.0)?;
        if nsw > 0 {
            eprintln!("fitq2-swap: base(B={batch}) post-prefill promoted {nsw} experts in {:.1} ms", ts0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    let before = *m.stats.lock().unwrap();
    let mut outs = vec![Vec::with_capacity(decode_tokens); batch];
    let mut nexts: Vec<u32> = (0..batch).map(|si| greedy(&logits[si])).collect();
    drop(logits);
    let td = Instant::now();
    for step_i in 0..decode_tokens {
        for si in 0..batch {
            outs[si].push(nexts[si]);
        }
        let mut refs: Vec<&mut CudaState> = states.iter_mut().collect();
        nexts = m.forward_batch_greedy(&mut refs, &nexts)?;
        if step_i == 0 || (step_i + 1) % 8 == 0 {
            let el = td.elapsed().as_secs_f64() * 1000.0;
            eprintln!("decode B={batch} step {}/{decode_tokens} | {:.1} ms/step ({:.2} tok/s)", step_i + 1, el / (step_i + 1) as f64, (batch * (step_i + 1)) as f64 * 1000.0 / el);
        }
    }
    let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
    let after = *m.stats.lock().unwrap();
    let d_steps = decode_tokens.max(1) as f64;
    let d_gh = after.gpu_expert_hits - before.gpu_expert_hits;
    let d_ch = after.cpu_expert_hits - before.cpu_expert_hits;
    let d_gpct = if d_gh + d_ch > 0 { 100.0 * d_gh as f64 / (d_gh + d_ch) as f64 } else { 0.0 };
    eprintln!(
        "decode B={batch} breakdown (ms/step): dense={:.2} attn={:.2} exp_gpu={:.2} exp_cpu={:.2} engram={:.2} hc={:.2} | gpu_hit={d_gpct:.1}%",
        (after.dense_us - before.dense_us) as f64 / 1000.0 / d_steps,
        (after.attn_us - before.attn_us) as f64 / 1000.0 / d_steps,
        (after.expert_gpu_us - before.expert_gpu_us) as f64 / 1000.0 / d_steps,
        (after.expert_cpu_us - before.expert_cpu_us) as f64 / 1000.0 / d_steps,
        (after.engram_us - before.engram_us) as f64 / 1000.0 / d_steps,
        (after.hc_us - before.hc_us) as f64 / 1000.0 / d_steps,
    );
    Ok((prefill_ms, decode_ms, outs, pre_st))
}

pub fn bench_concurrent(
    m: &Fitq2CudaModel,
    prompt: &[u32],
    batch: usize,
    decode_tokens: usize,
    chunk_size: usize,
) -> Result<(f64, f64, Vec<Vec<u32>>, Fitq2CudaStats)> {
    let chunk = chunk_size.clamp(1, MAX_CHUNK);
    let mut states: Vec<CudaState> = (0..batch)
        .map(|_| CudaState::new(m, prompt.len() + decode_tokens + 64))
        .collect::<Result<Vec<_>>>()?;

    // 1-PASS streaming GPU Tensor-Core prefill across all `batch` streams!
    let tp = Instant::now();
    let (mut logits, pre_st) = m.prefill_one_pass(&mut states, prompt, chunk)?;
    let prefill_ms = tp.elapsed().as_secs_f64() * 1000.0;

    // Decode `decode_tokens` steps batched across all `batch` streams together (GPU argmax: 32 B D2H!).
    let before = *m.stats.lock().unwrap();
    let mut outs = vec![Vec::with_capacity(decode_tokens); batch];
    let mut nexts: Vec<u32> = (0..batch).map(|si| greedy(&logits[si])).collect();
    drop(logits);
    let td = Instant::now();
    for step_i in 0..decode_tokens {
        for si in 0..batch {
            outs[si].push(nexts[si]);
        }
        let mut refs: Vec<&mut CudaState> = states.iter_mut().collect();
        nexts = m.forward_batch_greedy(&mut refs, &nexts)?;
        if step_i == 0 || (step_i + 1) % 8 == 0 {
            let el = td.elapsed().as_secs_f64() * 1000.0;
            eprintln!("decode B={batch} step {}/{decode_tokens} | {:.1} ms/step ({:.2} tok/s)", step_i + 1, el / (step_i + 1) as f64, (batch * (step_i + 1)) as f64 * 1000.0 / el);
        }
    }
    let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
    let after = *m.stats.lock().unwrap();
    let d_steps = decode_tokens.max(1) as f64;
    let d_gh = after.gpu_expert_hits - before.gpu_expert_hits;
    let d_ch = after.cpu_expert_hits - before.cpu_expert_hits;
    let d_gpct = if d_gh + d_ch > 0 { 100.0 * d_gh as f64 / (d_gh + d_ch) as f64 } else { 0.0 };
    eprintln!(
        "decode B={batch} breakdown (ms/step): dense={:.2} attn={:.2} exp_gpu={:.2} exp_cpu={:.2} engram={:.2} hc={:.2} | gpu_hit={d_gpct:.1}%",
        (after.dense_us - before.dense_us) as f64 / 1000.0 / d_steps,
        (after.attn_us - before.attn_us) as f64 / 1000.0 / d_steps,
        (after.expert_gpu_us - before.expert_gpu_us) as f64 / 1000.0 / d_steps,
        (after.expert_cpu_us - before.expert_cpu_us) as f64 / 1000.0 / d_steps,
        (after.engram_us - before.engram_us) as f64 / 1000.0 / d_steps,
        (after.hc_us - before.hc_us) as f64 / 1000.0 / d_steps,
    );
    let delta = Fitq2CudaStats {
        steps: after.steps - before.steps,
        prefill_tokens: pre_st.prefill_tokens,
        gpu_expert_hits: pre_st.gpu_expert_hits + (after.gpu_expert_hits - before.gpu_expert_hits),
        cpu_expert_hits: pre_st.cpu_expert_hits + (after.cpu_expert_hits - before.cpu_expert_hits),
        engram_rows: pre_st.engram_rows + (after.engram_rows - before.engram_rows),
        dense_us: pre_st.dense_us + (after.dense_us - before.dense_us),
        attn_us: pre_st.attn_us + (after.attn_us - before.attn_us),
        expert_gpu_us: pre_st.expert_gpu_us + (after.expert_gpu_us - before.expert_gpu_us),
        expert_cpu_us: pre_st.expert_cpu_us + (after.expert_cpu_us - before.expert_cpu_us),
        engram_us: pre_st.engram_us + (after.engram_us - before.engram_us),
        hc_us: pre_st.hc_us + (after.hc_us - before.hc_us),
    };
    Ok((prefill_ms, decode_ms, outs, delta))
}
