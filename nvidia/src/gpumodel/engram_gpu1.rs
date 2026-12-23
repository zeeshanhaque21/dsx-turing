//! Wave 18E: decode's Engram `engram_kv` Q8_0 GEMMs on the aux GPU (GPU1), off the main GPU's stream.
//!
//! The two `engram_kv` projections (Q8_0, 25600 x 6144 on Maya-XS) cost 0.95 ms of GPU0's busy time a batched step
//! (`gemv_q8_imma75`, 2 calls at layers 1 and 14) while GPU1 is ~85% idle. The first projection (layer 1) is needed
//! right after the row gather finishes (`Engram rows waited` ~1.1 ms in situ), so moving it to GPU1 cannot hide it
//! and only adds the return copy; the later projection (layer 14) has its rows gathered long before the main GPU
//! reaches it and is fully hidden. So only the non-first Engram layers' weights (`layers[eidx]` Some) live on GPU1,
//! repacked Q8_0; the first stays on the main GPU.
//!
//! Decode enqueues the GEMV on GPU1's lowest-priority `eng` stream (the aux expert plan owns its main stream), copies
//! the result to a pinned host slot and raises a mapped-host flag; the main GPU waits for the flag on its stream,
//! copies the slot into its device buffer and raises a read flag that the next GPU1 use of that slot waits on. The
//! kernels and their arguments are the main GPU's (`gemv_rows_ld_tile`), so the outputs are bit-identical.
//!
//! Prefill (`prefill_engram`, more than MAXT rows) stays on the main GPU's cuBLAS path, which dequantizes the weights
//! to f16 in `pb.w16` before one `gemm_f16` call over the whole matrix; a chunked GEMM on GPU1 changes cuBLAS's
//! reduction order (nrms ~1e-5, not bit-exact). The raw GGUF Q8_0 blocks of the offloaded layers are kept in a pinned
//! host copy (`raw_host`) and copied to the main GPU in row chunks into a small staging buffer, then `dequant_f16`
//! (type 8, the same values as the repacked type 1008 path) fills `pb.w16`. Small prefill and verify passes
//! (<= MAXT rows) take the decode GEMV path on the `eng` stream.

use super::vram::dev_alloc;
use super::{repack_q8, DMat};
use crate::gpu::{Arg, Buf, Gpu, HostBuf, Kernel};
use crate::handoff::{token_tiles, MAXT, MAX_BATCH};
use anyhow::{Context, Result};
use std::collections::HashMap;

/// mapped-host exchange header before the per-layer result slots
const XCH_HEADER: usize = 4096;
/// write flag of Engram layer `eidx` in the exchange header (64-byte lines apart)
fn wr_flag_off(eidx: usize) -> usize {
    debug_assert!(eidx * 64 < 1024, "engram_gpu1: layer index {eidx} outside the flag page");
    64 * eidx
}
/// read flag base in the exchange header
const RD_FLAG_BASE: usize = 1024;
fn rd_flag_off(eidx: usize) -> usize {
    debug_assert!(RD_FLAG_BASE + eidx * 64 < XCH_HEADER, "engram_gpu1: layer index {eidx} outside the flag page");
    RD_FLAG_BASE + 64 * eidx
}
/// VRAM kept free on GPU1 after the weights and scratch are allocated (the lazy kernel code and CUDA bookkeeping)
pub const MIN_FREE_BYTES: usize = 128 << 20;
/// raw weight bytes per main-GPU staging chunk (`dequant_raw_to_f16`)
const RAW_STAGE_BYTES: usize = 8 << 20;

/// The main GPU's `gemv_rows_ld_tile` choices for a repacked Q8_0 matrix, as the engine set them at setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemvSel {
    pub imma_q8: bool,
    pub imma_q8_t1: bool,
    pub q8r1: bool,
    pub q8r4: bool,
    pub sk1: bool,
    /// Wave 17 `eng`: `gemv_q8_imma75_u4` in place of `gemv_q8_imma75` (bit-identical)
    pub u4: bool,
}

/// The Engram `engram_kv` projections offloaded to an aux GPU, with the pinned exchange that returns their results.
pub struct EngramGpu1 {
    /// repacked Q8_0 weights on GPU1 (index = position in `cfg.engram_layers`; None = kept on the main GPU)
    layers: Vec<Option<DMat>>,
    /// decode/verify scratch on GPU1
    in_buf: Buf,
    out_buf: Buf,
    actq: Buf,
    /// pinned input staging per offloaded layer, `[MAXT][cols]` f32 (prefill/verify rows from a host `Vec`)
    in_host: Vec<Option<HostBuf>>,
    /// pinned raw GGUF Q8_0 blocks per offloaded layer (for the main GPU's prefill `dequant_f16`)
    raw_host: Vec<Option<HostBuf>>,
    /// main-GPU staging for `dequant_raw_to_f16`, `[raw_stage_rows][cols/32][34]`
    raw_stage: Buf,
    raw_stage_rows: usize,
    k: HashMap<&'static str, Kernel>,
    /// mapped host exchange: flags + one result slot per Engram layer
    xch: HostBuf,
    xch_dev0: u64,
    xch_dev1: u64,
    slot_elems: usize,
    rows: usize,
    cols: usize,
    wr_seq: Vec<u32>,
    rd_seq: Vec<u32>,
}

/// device bytes of the Q8_0 weights (repacked: int8 `[rows][cols]` + f16 scales `[rows][cols/32]`)
fn weight_bytes(shape: (usize, usize)) -> usize {
    let (rows, cols) = shape;
    dev_alloc(rows * cols) + dev_alloc(rows * (cols / 32) * 2)
}

impl EngramGpu1 {
    /// GPU1 VRAM `new` allocates for weights of `shapes` (the offloaded layers) and decode/verify scratch, in the
    /// allocator's rounded device bytes.
    pub fn need_bytes(shapes: &[(usize, usize)]) -> usize {
        let Some(&(rows, cols)) = shapes.first() else { return 0 };
        shapes.iter().map(|&s| weight_bytes(s)).sum::<usize>()
            + dev_alloc(MAXT * cols * 4)
            + dev_alloc(MAX_BATCH * rows * 4)
            + dev_alloc(512 * 1024 + MAXT * (cols / 256) * 4)
    }

    /// Bytes of main-GPU VRAM `new` allocates for the raw-weight staging buffer.
    pub fn gpu0_extra_bytes(shapes: &[(usize, usize)]) -> usize {
        let Some(&(rows, cols)) = shapes.first() else { return 0 };
        let rb = (cols / 32) * 34;
        let stage_rows = (RAW_STAGE_BYTES / rb).clamp(1, rows);
        dev_alloc(stage_rows * rb)
    }

    /// Uploads the Q8_0 weights `weights[eidx] = Some((rows, cols, raw GGUF Q8_0 bytes))` of the offloaded layers to
    /// `g1`, keeps a pinned host copy of their raw blocks for the main GPU's prefill path, and allocates the exchange
    /// and scratch.
    pub fn new(g0: &Gpu, g1: &Gpu, weights: &[Option<(usize, usize, &[u8])>]) -> Result<EngramGpu1> {
        let some: Vec<(usize, usize, &[u8])> = weights.iter().flatten().copied().collect();
        anyhow::ensure!(!some.is_empty(), "engram_gpu1: no offloaded weights");
        let (rows, cols) = (some[0].0, some[0].1);
        anyhow::ensure!(cols % 256 == 0 && rows > 0 && cols > 0, "engram_gpu1: shape {rows}x{cols} is not a Q8_0 Engram projection");
        for &(r, c, raw) in &some {
            anyhow::ensure!(r == rows && c == cols, "engram_gpu1: Engram projections differ in shape ({r}x{c} vs {rows}x{cols})");
            anyhow::ensure!(raw.len() == r * (c / 32) * 34, "engram_gpu1: raw Q8_0 bytes {} for {r}x{c}", raw.len());
        }
        g1.bind();
        let mut k = HashMap::new();
        for n in [
            "gemv_q8r",
            "gemv_q8r1",
            "gemv_q8r4",
            "gemv_q8r_sk",
            "gemv_q8r_sk1",
            "quant_act_q8_75",
            "gemv_q8_imma75",
            "gemv_q8_imma75_u4",
        ] {
            k.insert(n, g1.kernel(n).with_context(|| format!("GPU{} kernel {n}", g1.ordinal))?);
        }
        let n = weights.len();
        let mut layers: Vec<Option<DMat>> = Vec::with_capacity(n);
        let mut raw_host: Vec<Option<HostBuf>> = Vec::with_capacity(n);
        let mut in_host: Vec<Option<HostBuf>> = Vec::with_capacity(n);
        for w in weights {
            match *w {
                Some((r, c, raw)) => {
                    let (qs, d) = repack_q8(raw, r, c);
                    layers.push(Some(DMat {
                        buf: g1.upload(&qs)?,
                        scale: Some(g1.upload(&d)?),
                        ty: crate::gguf::GType::Q8_0,
                        rows: r,
                        cols: c,
                        act_fp8: false,
                        q8r: true,
                        q6: None,
                    }));
                    let mut hb = HostBuf::new(raw.len())?;
                    hb.as_mut_slice::<u8>()[..raw.len()].copy_from_slice(raw);
                    raw_host.push(Some(hb));
                    in_host.push(Some(HostBuf::new(MAXT * c * 4)?));
                }
                None => {
                    layers.push(None);
                    raw_host.push(None);
                    in_host.push(None);
                }
            }
        }
        let in_buf = g1.alloc(MAXT * cols * 4)?;
        let out_buf = g1.alloc(MAX_BATCH * rows * 4)?;
        let actq = g1.alloc(512 * 1024 + MAXT * (cols / 256) * 4)?;
        let rb = (cols / 32) * 34;
        let raw_stage_rows = (RAW_STAGE_BYTES / rb).clamp(1, rows);
        let raw_stage = g0.alloc(raw_stage_rows * rb)?;
        let slot_elems = MAX_BATCH * rows;
        anyhow::ensure!(XCH_HEADER + n * slot_elems * 4 < 8 << 30, "engram_gpu1: exchange too large");
        let xch = HostBuf::new(XCH_HEADER + n * slot_elems * 4)?;
        let xch_dev0 = xch.dev_ptr(g0)?;
        let xch_dev1 = xch.dev_ptr(g1)?;
        Ok(EngramGpu1 {
            layers,
            in_buf,
            out_buf,
            actq,
            in_host,
            raw_host,
            raw_stage,
            raw_stage_rows,
            k,
            xch,
            xch_dev0,
            xch_dev1,
            slot_elems,
            rows,
            cols,
            wr_seq: vec![0; n],
            rd_seq: vec![0; n],
        })
    }

    pub fn layers(&self) -> usize {
        self.layers.len()
    }

    /// whether layer `eidx`'s weights are on GPU1 (its GEMV can be offloaded; otherwise it runs on the main GPU)
    pub fn has_layer(&self, eidx: usize) -> bool {
        self.layers.get(eidx).is_some_and(Option::is_some)
    }

    fn slot_host_ptr(&self, eidx: usize) -> *mut u8 {
        unsafe { self.xch.host_ptr().add(XCH_HEADER + eidx * self.slot_elems * 4) }
    }

    /// Copies `src` (`[t][cols]` f32, `t <= MAXT`) into the pinned input staging of layer `eidx` and returns its
    /// host address (for [`enqueue_decode`](Self::enqueue_decode) in the prefill/verify path, where the rows come
    /// from a host `Vec` rather than a pinned staging buffer).
    pub fn stage_input(&mut self, eidx: usize, src: &[f32]) -> Result<*const u8> {
        anyhow::ensure!(self.has_layer(eidx), "engram_gpu1: layer {eidx} is not on GPU1");
        let Some(hb) = self.in_host[eidx].as_mut() else { unreachable!() };
        let h = hb.as_mut_slice::<f32>();
        anyhow::ensure!(src.len() <= h.len(), "engram_gpu1: input {} floats > staging {}", src.len(), h.len());
        h[..src.len()].copy_from_slice(src);
        Ok(hb.host_ptr() as *const u8)
    }

    /// Enqueues the decode/verify GEMV for `t` rows (`1..=MAX_BATCH`) on `g1`'s lowest-priority eng stream: waits for
    /// the slot's previous read, uploads `src` (pinned host, `[t][cols]` f32, `t` rows in MAXT-row tiles), runs the
    /// main GPU's GEMV kernels, copies the result (`[t][rows]` f32) to the mapped-host slot `eidx` and raises its
    /// write flag. Returns `(write_seq, read_seq)` for [`consume_to_gpu0`](Self::consume_to_gpu0).
    pub fn enqueue_decode(&mut self, g1: &Gpu, eidx: usize, src: *const u8, t: usize, sel: &GemvSel) -> Result<(u32, u32)> {
        anyhow::ensure!(t >= 1 && t <= MAX_BATCH, "engram_gpu1: {t} rows outside 1..={MAX_BATCH}");
        anyhow::ensure!(self.has_layer(eidx), "engram_gpu1: layer {eidx} is not on GPU1");
        let Self { layers, in_buf, out_buf, actq, k, xch, xch_dev1, slot_elems, rows, cols, wr_seq, rd_seq, .. } = self;
        let w = layers[eidx].as_ref().context("engram_gpu1: layer missing")?;
        anyhow::ensure!(w.rows == *rows && w.cols == *cols, "engram_gpu1: layer shape");
        let slots = xch.host_ptr() as usize + XCH_HEADER + eidx * *slot_elems * 4;
        let wseq = wr_seq[eidx] + 1;
        let rseq = rd_seq[eidx] + 1;
        wr_seq[eidx] = wseq;
        rd_seq[eidx] = rseq;
        g1.bind();
        g1.wait_value_eng(*xch_dev1 + rd_flag_off(eidx) as u64, rseq - 1)?;
        for (t0, tile) in token_tiles(t) {
            unsafe { g1.htod_eng_ptr(in_buf.ptr, src.add(t0 * *cols * 4), tile * *cols * 4)? };
            let y = out_buf.ptr + (t0 * *rows * 4) as u64;
            gemv_q8_tile_eng(g1, k, actq.ptr, w, in_buf.ptr, y, tile, t > 1, *cols, *rows, sel)?;
        }
        g1.dtoh_eng_ptr(slots as *mut u8, out_buf.ptr, t * *rows * 4)?;
        g1.write_value_eng(*xch_dev1 + wr_flag_off(eidx) as u64, wseq)?;
        Ok((wseq, rseq))
    }

    /// Main GPU stream: waits for `seq.0` on the slot's write flag, copies the slot (`[t][rows]` f32) into `dst_dev`,
    /// and raises the slot's read flag (`seq.1`) so GPU1 may reuse it.
    pub fn consume_to_gpu0(&self, g0: &Gpu, eidx: usize, seq: (u32, u32), dst_dev: u64, t: usize) -> Result<()> {
        let (wr, rd) = seq;
        anyhow::ensure!(t >= 1 && t <= MAX_BATCH, "engram_gpu1: {t} rows outside 1..={MAX_BATCH}");
        anyhow::ensure!(self.has_layer(eidx), "engram_gpu1: layer {eidx} is not on GPU1");
        g0.bind();
        g0.wait_value(self.xch_dev0 + wr_flag_off(eidx) as u64, wr)?;
        g0.htod_ptr(dst_dev, self.slot_host_ptr(eidx) as *const u8, t * self.rows * 4)?;
        g0.write_value(self.xch_dev0 + rd_flag_off(eidx) as u64, rd)?;
        Ok(())
    }

    /// Main GPU: fills `w16` (`[rows][cols]` f16) with the layer's dequantized weights for the prefill cuBLAS GEMM.
    /// The raw GGUF Q8_0 blocks come from the pinned host copy into a small device staging buffer in row chunks; the
    /// main GPU's `dequant_f16` of type 8 writes the exact f16 values the repacked type 1008 path writes
    /// (`(float)q * __half2float(scale)`, same rounding as `ld_h(blk) * (float)q`), so the prefill GEMM is bit-exact.
    pub fn dequant_raw_to_f16(&self, g0: &Gpu, dequant_f16: Kernel, eidx: usize, w16: u64, rows: usize, cols: usize) -> Result<()> {
        anyhow::ensure!(eidx < self.raw_host.len(), "engram_gpu1: layer {eidx} of {}", self.raw_host.len());
        anyhow::ensure!(rows == self.rows && cols == self.cols, "engram_gpu1: shape {rows}x{cols} vs {}x{}", self.rows, self.cols);
        let raw_hb = self.raw_host[eidx].as_ref().context("engram_gpu1: layer not offloaded")?;
        let rb = (cols / 32) * 34;
        let raw = raw_hb.as_slice::<u8>();
        anyhow::ensure!(raw.len() >= rows * rb, "engram_gpu1: raw copy {} < {}", raw.len(), rows * rb);
        let mut r0 = 0usize;
        while r0 < rows {
            let rn = self.raw_stage_rows.min(rows - r0);
            let chunk = &raw[r0 * rb..(r0 + rn) * rb];
            g0.htod(self.raw_stage.ptr, chunk)?;
            g0.launch(
                dequant_f16,
                ((cols as u32).div_ceil(256), rn as u32, 1),
                256,
                0,
                &[
                    Arg::I(8),
                    Arg::P(self.raw_stage.ptr),
                    Arg::P(0),
                    Arg::P(w16 + (r0 * cols * 2) as u64),
                    Arg::I(rn as i32),
                    Arg::I(cols as i32),
                ],
            )?;
            r0 += rn;
        }
        Ok(())
    }
}

/// One tile of `gemv_rows_ld_tile` for a repacked Q8_0 matrix, on `g`'s eng stream: the same kernel selection,
/// arguments and grid as the main GPU's path (bit-identical).
#[allow(clippy::too_many_arguments)]
fn gemv_q8_tile_eng(g: &Gpu, k: &HashMap<&'static str, Kernel>, actq: u64, w: &DMat, x: u64, y: u64, t: usize, multi: bool, ldx: usize, ldy: usize, sel: &GemvSel) -> Result<()> {
    let (n, cols) = (w.rows, w.cols);
    let (wp, sp, _) = w.ptrs(0);
    let imma_t_ok = (1..=MAXT).contains(&t) && (multi || sel.imma_q8_t1);
    if sel.imma_q8 && n >= 1024 && cols % 256 == 0 && (sp & 15) == 0 && t * cols <= 512 * 1024 && imma_t_ok {
        let (xq_ptr, xd_ptr) = (actq, actq + (512 * 1024) as u64);
        g.launch_eng(
            k["quant_act_q8_75"],
            ((cols / 256) as u32, t as u32, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(cols as i32), Arg::I(ldx as i32), Arg::P(xq_ptr), Arg::P(xd_ptr)],
        )?;
        let kn = if sel.u4 { "gemv_q8_imma75_u4" } else { "gemv_q8_imma75" };
        return g.launch_eng(
            k[kn],
            ((n as u32).div_ceil(16), 1, 1),
            128,
            0,
            &[Arg::P(wp), Arg::P(xq_ptr), Arg::P(xd_ptr), Arg::P(y), Arg::I(n as i32), Arg::I(cols as i32), Arg::I(t as i32), Arg::I(ldy as i32), Arg::P(sp)],
        );
    }
    let sk = n < 2048;
    let mut kn = if sk { "gemv_q8r_sk" } else { "gemv_q8r" };
    if kn == "gemv_q8r" && multi && n % 16 == 0 && sel.q8r4 {
        kn = "gemv_q8r4";
    }
    if kn == "gemv_q8r" && !multi && sel.q8r1 {
        kn = "gemv_q8r1";
    }
    if kn == "gemv_q8r_sk" && !multi && sel.sk1 {
        kn = "gemv_q8r_sk1";
    }
    let per_block = if sk { 1 } else if kn == "gemv_q8r4" { 16 } else { 4 };
    g.launch_eng(
        k[kn],
        ((n as u32).div_ceil(per_block), 1, 1),
        128,
        0,
        &[Arg::P(wp), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(cols as i32), Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(ldy as i32), Arg::P(sp)],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_and_slot_layout_is_disjoint() {
        for n in 1..=8usize {
            for e in 0..n {
                assert!(wr_flag_off(e) + 4 <= RD_FLAG_BASE, "layer {e}");
                assert!(rd_flag_off(e) + 4 <= XCH_HEADER, "layer {e}");
            }
        }
        assert_eq!(wr_flag_off(0), 0);
        assert_eq!(rd_flag_off(0), 1024);
    }

    #[test]
    fn maya_engram_need_bytes_fits_gpu1_headroom() {
        let shape = (25600usize, 6144usize);
        // repacked Q8_0: qs 150 MiB (75 x 2 MiB exactly) + scales 10 MiB (5 x 2 MiB) per layer
        assert_eq!(weight_bytes(shape), 160 << 20);
        // one offloaded projection (layer 14) + decode scratch
        assert_eq!(EngramGpu1::need_bytes(&[shape]), (160 << 20) + 196_608 + (4 << 20) + (1 << 20));
        assert_eq!(EngramGpu1::gpu0_extra_bytes(&[shape, shape]), 8 << 20);
        assert!(EngramGpu1::need_bytes(&[shape]) + MIN_FREE_BYTES < 511 << 20, "the server's 511 MiB GPU1 free holds the weights, scratch and headroom");
    }
}
