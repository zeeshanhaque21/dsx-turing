//! Hybrid Dense-TP2 + Expert-EP2 for symmetric 2-GPU Turing (2x RTX 2080 Ti 22 GB).
//!
//! Splits the bandwidth-heavy dense sub-layers across GPU0 and GPU1 on T=1 decode steps while
//! keeping whole-expert adaptive EP2 untouched:
//!   1. Attention TP2: `q_b` (heads 0..H/2 vs H/2..H), `sparse_attn_tile75` (32 heads each),
//!      `o_a` (groups 0..G/2 vs G/2..G), and `o_b` (cols 0..C/2 vs C/2..C) run in parallel on
//!      GPU0 and GPU1 with ONE mapped-host all-reduce per layer (~18 us p50 on 2x 2080 Ti).
//!   2. Shared-Expert TP2: `sh_gate`/`sh_up` (rows 0..I0 vs I0..I) and `sh_down` (cols 0..I0
//!      vs I0..I, split on a 256-col super-block boundary) run in parallel during the MoE phase;
//!      GPU1 adds its shared-expert partial directly into `s1.out` before the existing `y_aux`
//!      handoff — ZERO extra sync and ZERO extra all-reduce.
//!
//! Enabled via `DSX_DENSE_TP2=1` (with `DSX_DENSE_TP2=0` fallback for A/B parity & timing).

use std::collections::HashMap;

use anyhow::{Result, ensure};

use super::{ATTN_SPLITS, DLayer, DMat, repack_q8};
use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Gpu, HostBuf, Kernel};
use crate::model::{Mat, Model};

/// Mapped-host exchange offsets (64 KiB pinned buffer, mapped into both GPU0 and GPU1).
pub const TP2_XCH_BYTES: usize = 65536;
pub const TP2_GO: u64 = 0;        // u32: GPU0 -> GPU1 (qr + win_row + comp_idx ready)
pub const TP2_DONE: u64 = 64;     // u32: GPU1 -> GPU0 (a1 partial output ready)
pub const TP2_A1: u64 = 16384;    // [dim] f32 (<= 49152 B)

const TP2_KERNELS: &[&str] = &[
    "gemv_q5p", "gemv_q5g4_1", "gemv_q5s8_1",
    "gemv_q6p", "gemv_q6g4", "gemv_q6s8",
    "gemv_q8r", "gemv_q8r1", "gemv_q8r_sk1", "gemv_q8g_bf", "gemv_q8r_gu",
    "gemv_f16", "gemv_bf16", "gemv_f32",
    "rope", "sparse_attn_tile", "sparse_attn_tile75", "sparse_attn_merge_rf",
    "round_bf16", "swiglu", "add_inplace", "tp2_fetch",
];

pub(crate) struct Tp2Layer {
    q_b1: DMat,
    sinks1: Buf,
    o_a1: DMat,
    o_b1: DMat,
    sh_gate1: DMat,
    sh_up1: DMat,
    sh_down1: DMat,
    pub(crate) window1: Buf,
    pub(crate) comp_cache1: Option<Buf>,
}

pub(crate) struct Tp2State {
    pub(crate) nh0: usize,
    pub(crate) nh1: usize,
    pub(crate) ng0: usize,
    pub(crate) ng1: usize,
    pub(crate) ob_c0: usize,
    pub(crate) inter0: usize,
    pub(crate) inter1: usize,
    pub(crate) k1: HashMap<&'static str, Kernel>,
    pub(crate) layers: Vec<Tp2Layer>,
    pub(crate) freqs: (Buf, Buf),
    // GPU1 scratch buffers
    pub(crate) qr: Buf,
    pub(crate) q: Buf,
    pub(crate) o: Buf,
    pub(crate) r: Buf,
    pub(crate) a1: Buf,
    pub(crate) attn_part: Buf,
    pub(crate) tokp: Buf,
    pub(crate) comp_idx: Buf,
    pub(crate) sh_tmp: Buf, // [g(inter1), u(inter1), hm(inter1)] f32
    // Mapped-host attention exchange (kept alive for the lifetime of Tp2State)
    pub(crate) xch: HostBuf,
    pub(crate) xdev0: u64,
    pub(crate) xdev1: u64,
    /// True after prefill/keep/restore/reset: sync window1 & comp_cache1 from GPU0 before next decode step.
    pub(crate) kv_dirty: bool,
    pub(crate) attn_tile75: bool,
    pub(crate) attn_seq: u32,
    #[allow(dead_code)]
    pub(crate) vram_bytes: usize,
}

/// Check whether `m` can run Hybrid Dense-TP2 cleanly.
pub(crate) fn supported(m: &Model) -> bool {
    let c = &m.cfg;
    if c.n_heads % 32 != 0 || c.o_groups % 2 != 0 || c.o_lora % 16 != 0 || c.inter < 512 {
        return false;
    }
    let ob_cols = c.o_groups * c.o_lora;
    if (ob_cols / 2) % 256 != 0 {
        return false;
    }
    let ok_col_ty = |ty: GType| matches!(ty, GType::Q5K | GType::Q6K | GType::Q8_0);
    m.layers.iter().all(|l| {
        ok_col_ty(l.o_b.ty)
            && ok_col_ty(l.sh_down.ty)
            && matches!(l.q_b.ty, GType::Q5K | GType::Q6K | GType::Q8_0 | GType::F16 | GType::BF16 | GType::F32)
            && matches!(l.o_a.ty, GType::Q5K | GType::Q6K | GType::Q8_0)
            && matches!(l.sh_gate.ty, GType::Q5K | GType::Q6K | GType::Q8_0 | GType::F16 | GType::BF16 | GType::F32)
            && matches!(l.sh_up.ty, GType::Q5K | GType::Q6K | GType::Q8_0 | GType::F16 | GType::BF16 | GType::F32)
    })
}

/// What `cuMemAlloc` takes from the device for one buffer of `n` bytes. Measured on the 2080 Ti (CUDA 13.5, 100 buffers per size
/// through cuMemGetInfo): up to 512 KiB they share pages (about n each), (512 KiB, 1 MiB] costs 1 MiB (a 0.8 MiB buffer measured
/// exactly 1 MiB, a 0.6 MiB one 0.68), above 1 MiB it is a whole number of 2 MiB pages (1 MiB + 1 B costs 2 MiB, 2 MiB + 1 B costs 4,
/// 3 MiB + 5 B costs 4, 20 MiB + 123 B costs 22). The mirror is ~25 buffers per layer, so the rounding is ~0.26 GB on the
/// AtomicChat IQ2_XS model: it has to be in the reserve.
fn dev_alloc(n: usize) -> usize {
    if n > (1 << 20) {
        n.next_multiple_of(2 << 20)
    } else if n > (512 << 10) {
        1 << 20
    } else {
        n
    }
}

/// Bytes of each device buffer `upload_rows` / `upload_cols` allocate for a `rows` x `k` slice of a `ty` matrix (keep in step with them).
fn plane_sizes(ty: GType, rows: usize, k: usize) -> Vec<usize> {
    let n = rows * k;
    match ty {
        GType::Q5K => vec![n / 2, n / 8, n / 16, n / 128 * 2],
        GType::Q6K => vec![n / 2, n / 4, n / 16, n / 256 * 2],
        GType::Q8_0 => vec![n, n / 32 * 2],
        ty => vec![rows * ty.row_bytes(k)],
    }
}

/// GPU1 VRAM the mirror needs: every buffer `Tp2State::new` allocates (half of q_b / o_a / o_b, the shared expert's I1 share, window
/// and KV rings, rope tables, scratch) at its size after the allocator's rounding, plus 48 MiB for the small-allocation pages and
/// anything unforeseen. It was b + b / 5 + 128 MiB: 4.19 GB on Maya-S IQ2_XXS, whose mirror is 3.38 GB packed and takes 3.64 GB on
/// the device (cuMemAlloc rounding, ~0.26 GB). Now 3.72 GB, so 51 more experts (1887 -> 1938, 0.47 GB) stay on GPU1 with
/// DSX_DENSE_TP2=1. The mirror's log line prints what the device really took against this reserve, and warns if it was short.
pub(crate) fn estimate_vram_bytes(m: &Model, max_ctx: usize) -> usize {
    let c = &m.cfg;
    let (nh, hd) = (c.n_heads, c.head_dim);
    let nh1 = nh - nh / 2;
    let ng1 = c.o_groups - c.o_groups / 2;
    let ob_c1 = ng1 * c.o_lora;
    let inter0 = (c.inter / 2) & !255;
    let inter1 = c.inter - inter0;
    // rope tables, then the scratch buffers of Tp2State::new
    let mut bufs: Vec<usize> = vec![
        m.ropes.0.freqs.len() * 4,
        m.ropes.1.freqs.len() * 4,
        c.q_lora * 4,
        nh1 * hd * 4,
        nh1 * hd * 4,
        ob_c1 * 4,
        c.dim * 4,
        ATTN_SPLITS * nh1 * (hd + 2) * 4,
        256 * 4,
        c.idx_topk * 4,
        3 * inter1 * 4,
    ];
    for l in &m.layers {
        bufs.extend(plane_sizes(l.q_b.ty, nh1 * hd, l.q_b.cols));
        bufs.push(std::mem::size_of_val(&l.sinks[nh / 2..nh]));
        bufs.extend(plane_sizes(l.o_a.ty, ob_c1, l.o_a.cols));
        bufs.extend(plane_sizes(l.o_b.ty, l.o_b.rows, ob_c1));
        bufs.extend(plane_sizes(l.sh_gate.ty, inter1, l.sh_gate.cols));
        bufs.extend(plane_sizes(l.sh_up.ty, inter1, l.sh_up.cols));
        bufs.extend(plane_sizes(l.sh_down.ty, l.sh_down.rows, inter1));
        bufs.push(c.window * hd * 2);
        if c.kv_sources.contains(&l.id) {
            bufs.push((max_ctx / l.ratio.max(1) + 1) * hd * 2);
        }
    }
    bufs.iter().map(|&n| dev_alloc(n)).sum::<usize>() + (48 << 20)
}

/// Upload rows `r0..r0+nr` of `w` onto `g` in the exact same packed layout as `GpuModel::new`.
fn upload_rows(g: &Gpu, w: &Mat, r0: usize, nr: usize) -> Result<DMat> {
    let k = w.cols;
    match w.ty {
        GType::Q5K => {
            let (mut lo, mut hb, mut sm, mut dd) = (
                vec![0u8; nr * k / 2],
                vec![0u8; nr * k / 8],
                vec![0u8; nr * k / 16],
                vec![0u16; nr * k / 128],
            );
            use rayon::prelude::*;
            lo.par_chunks_mut(k / 2)
                .zip(hb.par_chunks_mut(k / 8))
                .zip(sm.par_chunks_mut(k / 16))
                .zip(dd.par_chunks_mut(k / 128))
                .enumerate()
                .for_each(|(i, (((lo, hb), sm), dd))| {
                    crate::q6::from_q5k_row(w.row(r0 + i), lo, hb, sm, dd);
                });
            Ok(DMat {
                buf: g.upload(&lo)?,
                scale: None,
                ty: w.ty,
                rows: nr,
                cols: k,
                act_fp8: false,
                q8r: false,
                q6: Some((g.upload(&hb)?, g.upload(&sm)?, g.upload(&dd)?)),
            })
        }
        GType::Q6K => {
            let (mut lo, mut hi, mut sc, mut d) = (
                vec![0u8; nr * k / 2],
                vec![0u8; nr * k / 4],
                vec![0i8; nr * k / 16],
                vec![0u16; nr * k / 256],
            );
            use rayon::prelude::*;
            lo.par_chunks_mut(k / 2)
                .zip(hi.par_chunks_mut(k / 4))
                .zip(sc.par_chunks_mut(k / 16))
                .zip(d.par_chunks_mut(k / 256))
                .enumerate()
                .for_each(|(i, (((lo, hi), sc), d))| {
                    crate::q6::from_q6k_row(w.row(r0 + i), lo, hi, sc, d);
                });
            Ok(DMat {
                buf: g.upload(&lo)?,
                scale: None,
                ty: w.ty,
                rows: nr,
                cols: k,
                act_fp8: w.act_fp8,
                q8r: false,
                q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)),
            })
        }
        GType::Q8_0 => {
            let rb = w.ty.row_bytes(k);
            let slice = &w.bytes()[r0 * rb..(r0 + nr) * rb];
            let (qs, d) = repack_q8(slice, nr, k);
            Ok(DMat {
                buf: g.upload(&qs)?,
                scale: Some(g.upload(&d)?),
                ty: w.ty,
                rows: nr,
                cols: k,
                act_fp8: w.act_fp8,
                q8r: true,
                q6: None,
            })
        }
        _ => {
            let rb = w.ty.row_bytes(k);
            let slice = &w.bytes()[r0 * rb..(r0 + nr) * rb];
            Ok(DMat {
                buf: g.upload(slice)?,
                scale: None,
                ty: w.ty,
                rows: nr,
                cols: k,
                act_fp8: w.act_fp8,
                q8r: false,
                q6: None,
            })
        }
    }
}

/// Upload columns `c0..c0+nc` (both multiples of 256) of all rows of `w` onto `g`.
fn upload_cols(g: &Gpu, w: &Mat, c0: usize, nc: usize) -> Result<DMat> {
    ensure!(c0 % 256 == 0 && nc % 256 == 0 && c0 + nc <= w.cols, "TP2 col slice misaligned: {c0}..+{} of {}", nc, w.cols);
    let rows = w.rows;
    match w.ty {
        GType::Q5K => {
            let b0 = (c0 / 256) * 176;
            let b1 = ((c0 + nc) / 256) * 176;
            let (mut lo, mut hb, mut sm, mut dd) = (
                vec![0u8; rows * nc / 2],
                vec![0u8; rows * nc / 8],
                vec![0u8; rows * nc / 16],
                vec![0u16; rows * nc / 128],
            );
            use rayon::prelude::*;
            lo.par_chunks_mut(nc / 2)
                .zip(hb.par_chunks_mut(nc / 8))
                .zip(sm.par_chunks_mut(nc / 16))
                .zip(dd.par_chunks_mut(nc / 128))
                .enumerate()
                .for_each(|(r, (((lo, hb), sm), dd))| {
                    crate::q6::from_q5k_row(&w.row(r)[b0..b1], lo, hb, sm, dd);
                });
            Ok(DMat {
                buf: g.upload(&lo)?,
                scale: None,
                ty: w.ty,
                rows,
                cols: nc,
                act_fp8: false,
                q8r: false,
                q6: Some((g.upload(&hb)?, g.upload(&sm)?, g.upload(&dd)?)),
            })
        }
        GType::Q6K => {
            let b0 = (c0 / 256) * 210;
            let b1 = ((c0 + nc) / 256) * 210;
            let (mut lo, mut hi, mut sc, mut d) = (
                vec![0u8; rows * nc / 2],
                vec![0u8; rows * nc / 4],
                vec![0i8; rows * nc / 16],
                vec![0u16; rows * nc / 256],
            );
            use rayon::prelude::*;
            lo.par_chunks_mut(nc / 2)
                .zip(hi.par_chunks_mut(nc / 4))
                .zip(sc.par_chunks_mut(nc / 16))
                .zip(d.par_chunks_mut(nc / 256))
                .enumerate()
                .for_each(|(r, (((lo, hi), sc), d))| {
                    crate::q6::from_q6k_row(&w.row(r)[b0..b1], lo, hi, sc, d);
                });
            Ok(DMat {
                buf: g.upload(&lo)?,
                scale: None,
                ty: w.ty,
                rows,
                cols: nc,
                act_fp8: w.act_fp8,
                q8r: false,
                q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)),
            })
        }
        GType::Q8_0 => {
            let b0 = (c0 / 32) * 34;
            let b1 = ((c0 + nc) / 32) * 34;
            let mut raw = Vec::with_capacity(rows * (b1 - b0));
            for r in 0..rows {
                raw.extend_from_slice(&w.row(r)[b0..b1]);
            }
            let (qs, d) = repack_q8(&raw, rows, nc);
            Ok(DMat {
                buf: g.upload(&qs)?,
                scale: Some(g.upload(&d)?),
                ty: w.ty,
                rows,
                cols: nc,
                act_fp8: w.act_fp8,
                q8r: true,
                q6: None,
            })
        }
        ty => anyhow::bail!("TP2 unsupported col-split type {ty:?}"),
    }
}

fn dmat_bytes(d: &DMat) -> usize {
    d.buf.bytes
        + d.scale.as_ref().map_or(0, |b| b.bytes)
        + d.q6.as_ref().map_or(0, |(a, b, c)| a.bytes + b.bytes + c.bytes)
}

impl Tp2State {
    pub(crate) fn new(g0: &Gpu, g1: &Gpu, m: &Model, max_ctx: usize) -> Result<Self> {
        let c = &m.cfg;
        let (nh, hd) = (c.n_heads, c.head_dim);
        let (nh0, nh1) = (nh / 2, nh - nh / 2);
        let (ng0, ng1) = (c.o_groups / 2, c.o_groups - c.o_groups / 2);
        let ob_c0 = ng0 * c.o_lora;
        let ob_c1 = ng1 * c.o_lora;
        let inter0 = (c.inter / 2) & !255;
        let inter1 = c.inter - inter0;

        let xch = HostBuf::new(TP2_XCH_BYTES)?;
        let xdev0 = xch.dev_ptr(g0)?;
        let xdev1 = xch.dev_ptr(g1)?;

        g1.bind();
        let free_before = g1.mem_info()?.0;
        let mut k1 = HashMap::new();
        for &name in TP2_KERNELS {
            k1.insert(name, g1.kernel(name)?);
        }
        let attn_tile75 = g1.arch == 75 && std::env::var("DSX_ATTN_TILE75").map_or(true, |v| v != "0");
        if g1.arch == 75 {
            let _ = g1.set_smem_carveout(k1["sparse_attn_tile75"], 100);
        }

        let freqs = (super::f32buf(g1, &m.ropes.0.freqs)?, super::f32buf(g1, &m.ropes.1.freqs)?);

        let mut layers = Vec::with_capacity(c.n_layers);
        let mut vram_bytes = freqs.0.bytes + freqs.1.bytes;
        for l in &m.layers {
            let ratio = l.ratio.max(1);
            let is_src = c.kv_sources.contains(&l.id);
            let q_b1 = upload_rows(g1, &l.q_b, nh0 * hd, nh1 * hd)?;
            let sinks1 = g1.upload(&l.sinks[nh0..nh])?;
            let o_a1 = upload_rows(g1, &l.o_a, ng0 * c.o_lora, ng1 * c.o_lora)?;
            let o_b1 = upload_cols(g1, &l.o_b, ob_c0, ob_c1)?;
            let sh_gate1 = upload_rows(g1, &l.sh_gate, inter0, inter1)?;
            let sh_up1 = upload_rows(g1, &l.sh_up, inter0, inter1)?;
            let sh_down1 = upload_cols(g1, &l.sh_down, inter0, inter1)?;
            let window1 = g1.alloc_zeroed(c.window * hd * 2)?;
            let comp_cache1 = if is_src {
                Some(g1.alloc_zeroed((max_ctx / ratio + 1) * hd * 2)?)
            } else {
                None
            };
            vram_bytes += dmat_bytes(&q_b1)
                + sinks1.bytes
                + dmat_bytes(&o_a1)
                + dmat_bytes(&o_b1)
                + dmat_bytes(&sh_gate1)
                + dmat_bytes(&sh_up1)
                + dmat_bytes(&sh_down1)
                + window1.bytes
                + comp_cache1.as_ref().map_or(0, |b| b.bytes);
            layers.push(Tp2Layer { q_b1, sinks1, o_a1, o_b1, sh_gate1, sh_up1, sh_down1, window1, comp_cache1 });
        }

        let qr = g1.alloc_zeroed(c.q_lora * 4)?;
        let q = g1.alloc_zeroed(nh1 * hd * 4)?;
        let o = g1.alloc_zeroed(nh1 * hd * 4)?;
        let r = g1.alloc_zeroed(ob_c1 * 4)?;
        let a1 = g1.alloc_zeroed(c.dim * 4)?;
        let attn_part = g1.alloc_zeroed(ATTN_SPLITS * nh1 * (hd + 2) * 4)?;
        let tokp = g1.alloc_zeroed(256 * 4)?;
        let comp_idx = g1.alloc_zeroed(c.idx_topk * 4)?;
        let sh_tmp = g1.alloc_zeroed(3 * inter1 * 4)?;
        vram_bytes += qr.bytes + q.bytes + o.bytes + r.bytes + a1.bytes + attn_part.bytes + tokp.bytes + comp_idx.bytes + sh_tmp.bytes;

        // what the device really gave up, against the reserve gpumodel set aside (a short reserve would have failed the allocations)
        let on_device = free_before.saturating_sub(g1.mem_info()?.0);
        let reserved = estimate_vram_bytes(m, max_ctx);
        g0.bind();
        eprintln!(
            "hybrid dense-TP2: GPU1 mirrors upper half of q_b/o_a/o_b (heads {nh0}..{nh}, groups {ng0}..{}) + shared expert ({inter0}+{inter1}) ({:.2} GB VRAM on GPU1: {:.2} GB on the device after allocator rounding, {:.2} GB reserved)",
            c.o_groups,
            vram_bytes as f64 / 1e9,
            on_device as f64 / 1e9,
            reserved as f64 / 1e9
        );
        if on_device > reserved {
            eprintln!("hybrid dense-TP2: the mirror took {:.0} MiB more than estimate_vram_bytes reserved", (on_device - reserved) as f64 / (1 << 20) as f64);
        }
        Ok(Self {
            nh0,
            nh1,
            ng0,
            ng1,
            ob_c0,
            inter0,
            inter1,
            k1,
            layers,
            freqs,
            qr,
            q,
            o,
            r,
            a1,
            attn_part,
            tokp,
            comp_idx,
            sh_tmp,
            xch,
            xdev0,
            xdev1,
            kv_dirty: true,
            attn_tile75,
            attn_seq: 0,
            vram_bytes,
        })
    }

    /// Copy window rings and active compressed KV rows from GPU0 -> GPU1 (called once after prefill/keep/restore).
    pub(crate) fn sync_kv_from_gpu0(&mut self, g0: &Gpu, g1: &Gpu, layers0: &[DLayer], m: &Model) -> Result<()> {
        if !self.kv_dirty {
            return Ok(());
        }
        let c = &m.cfg;
        let hd = c.head_dim;
        let win_bytes = c.window * hd * 2;
        let mut stage = vec![0u8; win_bytes];
        g0.sync()?;
        g1.sync()?;
        for (li, (l0, l1)) in layers0.iter().zip(self.layers.iter()).enumerate() {
            g0.bind();
            g0.dtoh(&mut stage, l0.window.ptr)?;
            g0.sync()?;
            g1.bind();
            g1.htod(l1.window1.ptr, &stage)?;
            if let (Some(c0), Some(c1)) = (l0.comp_cache.as_ref(), l1.comp_cache1.as_ref()) {
                let n = l0.n_comp;
                if n > 0 {
                    let cb = n * hd * 2;
                    let mut cstage = vec![0u8; cb];
                    g0.bind();
                    g0.dtoh(&mut cstage, c0.ptr)?;
                    g0.sync()?;
                    g1.bind();
                    g1.htod(c1.ptr, &cstage)?;
                }
            }
            let _ = li;
        }
        g1.sync()?;
        g0.bind();
        self.kv_dirty = false;
        Ok(())
    }

    /// Launch T=1 GEMV on GPU1 for any dense matrix `w` (Q5_K, Q6_K, Q8_0, F16, BF16, F32).
    fn gemv1(&self, g1: &Gpu, w: &DMat, x: u64, y: u64) -> Result<()> {
        let (n, k) = (w.rows, w.cols);
        if w.q6.is_some() {
            let ([lo, hi, sc, d], base, _) = w.planes(0);
            let s8 = n >= 16384 && k <= 2048 && (k / 32) % 8 == 0;
            let (kn, rpb) = if base == "gemv_q5p" {
                if s8 { ("gemv_q5s8_1", 64) } else if n >= 512 { ("gemv_q5g4_1", 16) } else { ("gemv_q5p", 4) }
            } else if s8 {
                ("gemv_q6s8", 64)
            } else if n >= 512 {
                ("gemv_q6g4", 16)
            } else {
                ("gemv_q6p", 4)
            };
            return g1.launch(
                self.k1[kn],
                ((n as u32).div_ceil(rpb), 1, 1),
                128,
                0,
                &[
                    Arg::P(lo), Arg::P(x), Arg::P(y),
                    Arg::I(n as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(n as i32),
                    Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(n as i32), Arg::I(0),
                ],
            );
        }
        let (wp, sp, _) = w.ptrs(0);
        let (kn, per_block) = match w.ty {
            GType::Q8_0 if w.q8r && n < 2048 => ("gemv_q8r_sk1", 1u32),
            GType::Q8_0 if w.q8r => ("gemv_q8r1", 4),
            GType::F16 => ("gemv_f16", 4),
            GType::BF16 => ("gemv_bf16", 4),
            GType::F32 => ("gemv_f32", 4),
            t => anyhow::bail!("TP2 GPU1 unsupported gemv type {t:?}"),
        };
        g1.launch(
            self.k1[kn],
            ((n as u32).div_ceil(per_block), 1, 1),
            128,
            0,
            &[Arg::P(wp), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(n as i32), Arg::P(sp)],
        )
    }

    /// Enqueue GPU1's upper-half attention for layer `li` on GPU1's stream (zero host sync).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_attn_gpu1(
        &self,
        g1: &Gpu,
        m: &Model,
        li: usize,
        pos: usize,
        comp_src: usize,
        n_comp_rows: usize,
        have_latent: bool,
        n_comp_dst: usize,
        is_idx_src: bool,
        seq: u32,
    ) -> Result<()> {
        let c = &m.cfg;
        let hd = c.head_dim;
        let w = c.window;
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        let l1 = &self.layers[li];

        // 1. Wait for GPU0 to finish q_a + kv + indexer and fetch inputs in one fused kernel launch.
        g1.wait_value(self.xdev1 + TP2_GO, seq)?;
        let win_dst = l1.window1.ptr + ((pos % w) * hd * 2) as u64;
        let comp_dst = if have_latent {
            l1.comp_cache1.as_ref().unwrap().ptr + (n_comp_dst * hd * 2) as u64
        } else {
            0
        };
        let (ci_dst, ci_n) = if is_idx_src && n_comp_rows > 0 {
            (self.comp_idx.ptr, n_comp_rows as i32)
        } else {
            (0, 0)
        };
        g1.launch(
            self.k1["tp2_fetch"],
            (1, 1, 1),
            512,
            0,
            &[
                Arg::P(self.xdev1),
                Arg::P(self.qr.ptr),
                Arg::I(c.q_lora as i32),
                Arg::P(win_dst),
                Arg::I(hd as i32),
                Arg::P(comp_dst),
                Arg::P(ci_dst),
                Arg::I(ci_n),
            ],
        )?;

        // 2. Upper-half q_b (heads nh0..nh) + RoPE.
        self.gemv1(g1, &l1.q_b1, self.qr.ptr, self.q.ptr)?;
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        g1.launch(
            self.k1["rope"],
            (1, ((self.nh1 * c.rope_dim / 2) as u32).div_ceil(256), 1),
            256,
            0,
            &[
                Arg::P(self.q.ptr),
                Arg::P(f.ptr),
                Arg::I(self.nh1 as i32),
                Arg::I(hd as i32),
                Arg::I(c.rope_dim as i32),
                Arg::I((self.nh1 * hd) as i32),
                Arg::I(pos as i32),
                Arg::I(0),
            ],
        )?;

        // 3. Upper-half sparse attention (nh1 = 32 heads) + merged inverse RoPE + fake FP8.
        let comp_ptr = if n_comp_rows > 0 {
            self.layers[comp_src].comp_cache1.as_ref().unwrap().ptr
        } else {
            0
        };
        let s = (w + n_comp_rows).div_ceil(32);
        let scale = 1.0 / (hd as f32).sqrt();
        let tile_k = if self.attn_tile75 && hd == 512 { "sparse_attn_tile75" } else { "sparse_attn_tile" };
        g1.launch(
            self.k1[tile_k],
            (1, (self.nh1 / 16) as u32, s as u32),
            256,
            0,
            &[
                Arg::P(self.q.ptr), Arg::P(l1.window1.ptr), Arg::P(self.tokp.ptr), Arg::I(w as i32),
                Arg::P(comp_ptr), Arg::P(self.comp_idx.ptr), Arg::I(n_comp_rows as i32),
                Arg::P(self.attn_part.ptr), Arg::I(self.nh1 as i32), Arg::I(hd as i32), Arg::F(scale),
            ],
        )?;
        g1.launch(
            self.k1["sparse_attn_merge_rf"],
            (1, self.nh1 as u32, 1),
            (hd / 2) as u32,
            0,
            &[
                Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(l1.sinks1.ptr), Arg::P(self.o.ptr),
                Arg::I(self.nh1 as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(pos as i32),
            ],
        )?;

        // 4. Upper-half o_a (groups ng0..ng) + bf16 rounding.
        let gsz = (self.nh1 * hd) / self.ng1;
        let oa_rows = self.ng1 * c.o_lora;
        let mut rounded = false;
        if l1.o_a1.q8r {
            let (wp, sp, _) = l1.o_a1.ptrs(0);
            g1.launch(
                self.k1["gemv_q8g_bf"],
                ((oa_rows as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[Arg::P(wp), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I(oa_rows as i32), Arg::I(gsz as i32), Arg::I(c.o_lora as i32), Arg::I(gsz as i32), Arg::P(sp)],
            )?;
            rounded = true;
        } else if l1.o_a1.q6.is_some() {
            let ([lo, hi, sc, d], _, _) = l1.o_a1.planes(0);
            let s8 = oa_rows >= 16384 && gsz <= 2048 && (gsz / 32) % 8 == 0;
            let (kn, rpb) = if l1.o_a1.ty == GType::Q5K {
                if s8 { ("gemv_q5s8_1", 64) } else { ("gemv_q5g4_1", 16) }
            } else if s8 {
                ("gemv_q6s8", 64)
            } else {
                ("gemv_q6g4", 16)
            };
            g1.launch(
                self.k1[kn],
                ((oa_rows as u32).div_ceil(rpb), 1, 1),
                128,
                0,
                &[
                    Arg::P(lo), Arg::P(self.o.ptr), Arg::P(self.r.ptr),
                    Arg::I(oa_rows as i32), Arg::I(gsz as i32), Arg::I(1), Arg::I(gsz as i32), Arg::I(oa_rows as i32),
                    Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(c.o_lora as i32), Arg::I(gsz as i32),
                ],
            )?;
        }
        if !rounded {
            g1.launch(
                self.k1["round_bf16"],
                ((oa_rows as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(self.r.ptr), Arg::I(oa_rows as i32)],
            )?;
        }

        // 5. Upper-half o_b (cols ob_c0..ob_cols) -> a1 [dim] -> pinned host -> signal DONE.
        self.gemv1(g1, &l1.o_b1, self.r.ptr, self.a1.ptr)?;
        unsafe {
            g1.dtoh_ptr((self.xch.host_ptr() as *mut u8).add(TP2_A1 as usize), self.a1.ptr, c.dim * 4)?;
        }
        g1.write_value(self.xdev1 + TP2_DONE, seq)
    }

    /// Enqueue GPU1's upper-half shared expert for layer `li` and accumulate into `out_ptr` (`s1.out`).
    pub(crate) fn enqueue_shared_gpu1(&self, g1: &Gpu, m: &Model, li: usize, x_ptr: u64, out_ptr: u64) -> Result<()> {
        let c = &m.cfg;
        let l1 = &self.layers[li];
        let g_ptr = self.sh_tmp.ptr;
        let u_ptr = self.sh_tmp.ptr + (self.inter1 * 4) as u64;
        let hm_ptr = self.sh_tmp.ptr + (2 * self.inter1 * 4) as u64;
        self.gemv1(g1, &l1.sh_gate1, x_ptr, g_ptr)?;
        self.gemv1(g1, &l1.sh_up1, x_ptr, u_ptr)?;
        g1.launch(
            self.k1["swiglu"],
            ((self.inter1 as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(self.inter1 as i32), Arg::P(0), Arg::P(hm_ptr), Arg::I(self.inter1 as i32), Arg::F(c.swiglu_limit)],
        )?;
        self.gemv1(g1, &l1.sh_down1, hm_ptr, self.a1.ptr)?;
        g1.launch(
            self.k1["add_inplace"],
            ((c.dim as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[Arg::P(out_ptr), Arg::P(self.a1.ptr), Arg::I(c.dim as i32)],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dev_alloc_rounds_big_buffers_to_2mib_pages() {
        assert_eq!(dev_alloc(4), 4);
        assert_eq!(dev_alloc(512 << 10), 512 << 10);
        assert_eq!(dev_alloc(700 << 10), 1 << 20);
        assert_eq!(dev_alloc(1 << 20), 1 << 20);
        assert_eq!(dev_alloc((1 << 20) + 1), 2 << 20);
        assert_eq!(dev_alloc(2 << 20), 2 << 20);
        assert_eq!(dev_alloc((2 << 20) + 1), 4 << 20);
        assert_eq!(dev_alloc((3 << 20) + 5), 4 << 20);
        assert_eq!(dev_alloc((20 << 20) + 123), 22 << 20);
    }

    #[test]
    fn plane_sizes_match_the_upload_layouts() {
        // Q8_0 repacked: qs 1 B per weight + one f16 scale per 32 = 17/16 B per weight
        assert_eq!(plane_sizes(GType::Q8_0, 128, 1024).iter().sum::<usize>(), 128 * 1024 * 17 / 16);
        // Q6_K planes add up to the 210 B / 256 weights block, Q5_K's lo / hb / sm / dd to 45/64 B per weight
        assert_eq!(plane_sizes(GType::Q6K, 64, 512).iter().sum::<usize>(), 64 * 512 / 256 * 210);
        assert_eq!(plane_sizes(GType::Q5K, 64, 512).iter().sum::<usize>(), 64 * 512 * 45 / 64);
        assert_eq!(plane_sizes(GType::F16, 8, 256), vec![8 * 256 * 2]);
    }
}
