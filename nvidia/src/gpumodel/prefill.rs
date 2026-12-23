//! Prefill: a chunk of prompt tokens through the encoder half (layers 0..=20) for every token, and through the
//! decoder half only for the last `tail` tokens of the prompt. Decoder layers keep just a 128-token window of their
//! own; their long-range KV and index keys come from layer 20 (model.py kv_source_layers / SWA bounded replay), so
//! skipping the decoder for older prompt tokens gives the same caches as decoding token by token.
//!
//! Dense weights are dequantized to f16 per layer and multiplied with cuBLAS (f32 accumulation). Routed experts
//! run as one grouped GEMM per expert over the tokens routed to it; experts resident on no GPU are copied in from
//! the RAM arena (hugepage, full PCIe speed) or the mmapped file, split between the main GPU and the aux GPUs whose
//! links are as fast (`AuxPrefill::stream`) in proportion to their link bandwidth.

use super::*;
use crate::gguf::GType;

/// prefill weight expansion to f16: the 8-wide kernel for the IQ codebook types (GGUF blocks or repacked), else
/// dequant_f16; same arguments
fn dq_iq8(ty: i32, cols: usize) -> bool {
    matches!(ty, 16 | 17 | 19 | 22 | 2016 | 2017 | 2019 | 2022) && cols % 256 == 0
}
pub(crate) fn dq_kernel(k: &std::collections::HashMap<&'static str, crate::gpu::Kernel>, ty: i32, cols: usize) -> crate::gpu::Kernel {
    k[if dq_iq8(ty, cols) { "dequant_f16_iq8" } else { "dequant_f16" }]
}
/// T16 experts in prefill: y = had(had(x * suh) @ W_inner) * svh, done on the activations around one GEMM.
/// `x16` [nt][k] f16 (left as is unless `tx16` == `x16`), `tx16` scratch [nt][k], `y` [nt][n] f32.
#[allow(clippy::too_many_arguments)]
pub(crate) fn t16_linear(g: &crate::gpu::Gpu, k: &std::collections::HashMap<&'static str, crate::gpu::Kernel>, ty: i32, w: u64, x16: u64, tx16: u64, w16: u64, y: u64, nt: usize, kin: usize, nout: usize, post: bool) -> Result<()> {
    let (gt, repacked) = if ty >= 2000 { (GType::from_id(ty as u32 - 2000)?, 1) } else { (GType::from_id(ty as u32)?, 0) };
    let k2 = crate::t16::k2(gt).unwrap();
    let tb = crate::t16::trellis_bytes(k2, kin, nout) as u64;
    if t16_warp_had() {
        g.launch(k["t16_pre_warp"], (((kin / 128 * nt) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(x16), Arg::P(tx16), Arg::P(w + tb), Arg::I(kin as i32), Arg::I(nt as i32)])?;
    } else {
        g.launch(k["t16_pre"], ((kin / 128) as u32, nt as u32, 1), 128, 0, &[Arg::P(x16), Arg::P(tx16), Arg::P(w + tb), Arg::I(kin as i32)])?;
    }
    g.launch(k[if t16_specialized_dq() { "dequant_t16_f16_specialized" } else { "dequant_t16_f16" }], ((kin as u32).div_ceil(512), (nout / 16) as u32, 1), 512, 0, &[Arg::I(k2 as i32), Arg::P(w), Arg::P(w16), Arg::I(nout as i32), Arg::I(kin as i32), Arg::I(repacked)])?;
    g.gemm_f16(tx16, w16, y, nt, kin, nout, nout)?;
    if post && t16_warp_had() {
        g.launch(k["t16_post_warp"], (((nout / 128 * nt) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(y), Arg::P(w + tb + 2 * kin as u64), Arg::I(nout as i32), Arg::F(t16_gain(nout < kin, k2)), Arg::I(nt as i32)])?;
    } else if post {
        g.launch(k["t16_post"], ((nout / 128) as u32, nt as u32, 1), 128, 0, &[Arg::P(y), Arg::P(w + tb + 2 * kin as u64), Arg::I(nout as i32), Arg::F(t16_gain(nout < kin, k2))])?;
    }
    Ok(())
}

fn t16_warp_had() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DSX_T16_WARP_HAD").is_ok_and(|v| v == "1"))
}
fn t16_specialized_dq() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DSX_T16_SPECIALIZED_DQ").is_ok_and(|v| v == "1"))
}
fn t16_fused_post_gu() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DSX_T16_FUSED_POST_GU").is_ok_and(|v| v == "1"))
}
/// Turing tensor-core prefill indexer (indexer_score_tc75); DSX_INDEX_TC=0 keeps the CUDA-core indexer_score (kill switch)
fn index_tc() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DSX_INDEX_TC").is_ok_and(|v| v == "0"))
}
/// Fused IQ2_XXS / IQ1_S prefill expert GEMM on f16 tensor cores (iq2xxs_gemm_hmma75_* / iq1s_gemm_hmma75_*, turing_custom.cuh):
/// reads the raw expert bytes once instead of expanding them to f16 (dequant_f16_iq8) for cuBLAS. On by default on sm_75;
/// DSX_PREFILL_HMMA=0 keeps dequant_f16_iq8 + cuBLAS (kill switch, and the A/B baseline: the fused sums differ from cuBLAS's in
/// the last bits)
fn prefill_hmma() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DSX_PREFILL_HMMA").is_ok_and(|v| v == "0"))
}
/// DSX_PREFILL_HMMA_MAX_M: the most tokens an expert may have for the fused kernel (default 256, where it still beat
/// dequant_f16_iq8 + cuBLAS by 1.10x on gate / up and 1.38x on down on a 2080 Ti; 2.1-4.9x at 16-64, 1.4-1.7x at 128)
fn prefill_hmma_max_m() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PREFILL_HMMA_MAX_M").ok().and_then(|v| v.parse().ok()).unwrap_or(256))
}
/// the fused kernels by tile: (name, weight rows per block, tokens per block), chosen by `hmma_tile` (grid = (rows /
/// weight rows, tokens / tokens per block), block 128; the kernel header in turing_custom.cuh)
const HMMA_TILES: [(&str, usize, usize); 3] = [("iq2xxs_gemm_hmma75_t16", 32, 16), ("iq2xxs_gemm_hmma75_t32", 64, 32), ("iq2xxs_gemm_hmma75_t64", 64, 64)];
/// the IQ1_S twins of HMMA_TILES: the same tiles and launch contract
const HMMA_TILES_IQ1S: [(&str, usize, usize); 3] = [("iq1s_gemm_hmma75_t16", 32, 16), ("iq1s_gemm_hmma75_t32", 64, 32), ("iq1s_gemm_hmma75_t64", 64, 64)];
/// the fused kernels for type id `ty` (IQ1_S: 19 as GGUF blocks, 2019 repacked; else IQ2_XXS)
fn hmma_tiles(ty: i32) -> &'static [(&'static str, usize, usize); 3] {
    if matches!(ty, 19 | 2019) { &HMMA_TILES_IQ1S } else { &HMMA_TILES }
}
/// index into the tile table for `m` tokens: up to 16 the first, up to 64 the second, else the third
fn hmma_tile(m: usize) -> usize {
    if m <= 16 { 0 } else if m <= 64 { 1 } else { 2 }
}
/// whether the fused kernel can read this matrix: IQ2_XXS or IQ1_S as GGUF blocks (16 / 19, 2-byte aligned) or repacked (2016 /
/// 2019, 4-byte aligned), k a whole number of 256-weight blocks (so the f16 rows' stride is a multiple of 8), x 16-byte aligned
fn hmma_reads(ty: i32, w: u64, x: u64, kin: usize) -> bool {
    let w_align = if ty >= 2000 { 4 } else { 2 };
    matches!(ty, 16 | 19 | 2016 | 2019) && kin % 256 == 0 && w % w_align == 0 && x % 16 == 0
}
/// Preserve diagnostic builds using an archived kernel image when new experiments are disabled.
pub(crate) fn load_optional_kernels(g: &Gpu, k: &mut std::collections::HashMap<&'static str, crate::gpu::Kernel>) -> Result<()> {
    if g.arch == 75 && index_tc() {
        let kern = g.kernel("indexer_score_tc75")?;
        g.bind();
        let _ = g.set_smem_carveout(kern, 100); // 3 blocks x 16 KB of static smem per SM need the 64 KB carveout
        k.insert("indexer_score_tc75", kern);
    }
    if g.arch == 75 && prefill_hmma() {
        // static smem <= 25 KB per block; the kernels were measured and tuned under the driver's default carveout
        for (name, _, _) in HMMA_TILES {
            k.insert(name, g.kernel(name)?);
        }
        // IQ1_S keeps its 8 KB codebook in smem: 14 / 21 / 31 KB per block, 4 / 3 / 2 blocks per SM need the 64 KB carveout
        // optional: a kernel image from before the IQ1_S GEMM lacks them, and IQ1_S experts then take dequant + cuBLAS
        for (name, _, _) in HMMA_TILES_IQ1S {
            if let Ok(kern) = g.kernel(name) {
                g.bind();
                let _ = g.set_smem_carveout(kern, 100);
                k.insert(name, kern);
            }
        }
    }
    if t16_warp_had() {
        for name in ["t16_pre_warp", "t16_post_warp"] { k.insert(name, g.kernel(name)?); }
    }
    if t16_fused_post_gu() { k.insert("t16_post_gu_warp", g.kernel("t16_post_gu_warp")?); }
    if t16_specialized_dq() { k.insert("dequant_t16_f16_specialized", g.kernel("dequant_t16_f16_specialized")?); }
    Ok(())
}
/// experiment: extra output gain on T16 matrices in prefill, per role and bits x 2, e.g. DSX_T16_GAIN=gu4=1.06,dn5=1.02
/// (gu = gate and up, dn = down; k2 3 / 4 / 5 = 1.5 / 2 / 2.5 bits). Default 1: the shipped gain is baked into svh.
fn t16_gain(gate_up: bool, k2: usize) -> f32 {
    static G: std::sync::OnceLock<Vec<(bool, usize, f32)>> = std::sync::OnceLock::new();
    let g = G.get_or_init(|| {
        std::env::var("DSX_T16_GAIN").unwrap_or_default().split(',').filter_map(|it| {
            let (rk, v) = it.split_once('=')?;
            let gu = rk.starts_with("gu");
            Some((gu, rk[2..].parse().ok()?, v.parse().ok()?))
        }).collect()
    });
    g.iter().find(|e| e.0 == gate_up && e.1 == k2).map_or(1.0, |e| e.2)
}

/// T16 ids: 1010-1012 stored layout (streamed from RAM or the file), 3010-3012 repacked (GPU store, 2000 + id)
pub(crate) fn is_t16(ty: i32) -> bool {
    (1010..=1012).contains(&ty) || (3010..=3012).contains(&ty)
}

pub(crate) fn dq_grid(ty: i32, rows: usize, cols: usize) -> (u32, u32, u32) {
    let per = if dq_iq8(ty, cols) { 8 } else { 1 };
    (((cols / per) as u32).div_ceil(256), rows as u32, 1)
}

/// one worst-case staging buffer: any expert's raw gate + up + down (at most 8.5 bits per weight)
fn stage_bytes(c: &crate::model::Config) -> usize {
    3 * c.inter * c.dim / 32 * 34 + 4096
}

/// A GPU's staging ring takes at most this many worst-case experts' bytes of VRAM (`aux_prefill_bytes` reserves them on
/// an aux GPU); the ring's slots are cut to the model's real experts, so a 2-bit model gets 4x as many as a Q8_0 one
const RING_BUDGET_SLOTS: usize = 4;
/// most slots a ring gets, whatever the experts weigh
const MAX_SLOTS: usize = 16;

/// the most one expert's gate + up + down weigh in `m`: what a staging slot must hold
fn max_expert_bytes(m: &Model) -> usize {
    m.layers.iter().flat_map(|l| l.experts.iter()).map(|x| x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()).max().unwrap_or(0)
}

/// (bytes per slot, slots) of a staging ring for experts of at most `max_expert` bytes: as many slots as `budget` bytes
/// hold, between 2 and `cap`
fn ring_slots(max_expert: usize, budget: usize, cap: usize) -> (usize, usize) {
    let slot = max_expert.div_ceil(256) * 256 + 256;
    (slot, (budget / slot).clamp(2, cap.clamp(2, MAX_SLOTS)))
}

/// the old copy-ahead depth: without prefetch a deeper ring has nothing to hold, and its VRAM comes out of GPU0's resident
/// experts (16 slots of a 9 MB IQ2_XXS expert cost 14 of them, and 4K prefill got slower, not faster)
const COPY_AHEAD_SLOTS: usize = 4;

/// the ring's slot cap: DSX_PREFILL_RING_SLOTS, else the copy-ahead depth, or MAX_SLOTS when DSX_PREFILL_PREFETCH=1
/// queues whole layers ahead of the router
fn ring_cap(env: Option<usize>, prefetch: bool) -> usize {
    env.unwrap_or(if prefetch { MAX_SLOTS } else { COPY_AHEAD_SLOTS })
}

fn ring_plan(m: &Model) -> (usize, usize) {
    let env = std::env::var("DSX_PREFILL_RING_SLOTS").ok().and_then(|v| v.parse().ok());
    ring_slots(max_expert_bytes(m), RING_BUDGET_SLOTS * stage_bytes(&m.cfg), ring_cap(env, prefill_prefetch_on()))
}

/// VRAM an aux GPU's prefill buffers take (placement leaves this free); `stream` adds the expert staging ring
pub(crate) fn aux_prefill_bytes(c: &crate::model::Config, tmax: usize, stream: bool) -> usize {
    tmax * (c.dim * 16 + c.inter * 10 + 64) + c.inter * c.dim * 2 + (256 << 20) + if stream { RING_BUDGET_SLOTS * stage_bytes(c) } else { 0 }
}

/// A GPU's ring of staging buffers for streamed experts. The side stream copies an expert into a slot once the main
/// stream is done with the slot's previous one (`ev_free`, recorded after every use); the main stream computes from the
/// slot once the copy is done (`ev_ready`). A slot's `tag` is the (layer, expert) of its latest copy, so a copy queued
/// ahead of the router (`prefill_prefetch`) is used when the layer then wants that expert in that slot and is simply
/// overwritten when not: the weights each expert computes with, and the order it computes in, never change.
struct Ring {
    buf: Vec<Buf>,
    ev_ready: Vec<crate::gpu::Event>,
    ev_free: Vec<crate::gpu::Event>,
    tag: std::cell::RefCell<Vec<Option<(usize, usize)>>>,
    /// DSX_PROF: copies queued ahead of the router, slots found already holding their expert, and copies queued late
    prefetched: std::cell::Cell<usize>,
    /// DSX_PROF, DSX_PREFILL_OPT: copies queued once the layer's split was known (`prefill_kick`; found in place when wanted, so they count as hits too)
    kicked: std::cell::Cell<usize>,
    hits: std::cell::Cell<usize>,
    misses: std::cell::Cell<usize>,
    /// DSX_PROF: this GPU's expert GEMMs by path: the fused HMMA kernel per tile (HMMA_TILES, HMMA_TILES_IQ1S), dequant + cuBLAS for an
    /// expert the fused kernel could read but with more than DSX_PREFILL_HMMA_MAX_M tokens, and dequant + cuBLAS for the rest
    gemm_hmma: [std::cell::Cell<usize>; 3],
    gemm_big_m: std::cell::Cell<usize>,
    gemm_other: std::cell::Cell<usize>,
}

impl Ring {
    fn new(g: &Gpu, slot: usize, slots: usize) -> Result<Ring> {
        Ok(Ring {
            buf: (0..slots).map(|_| g.alloc(slot)).collect::<Result<_>>()?,
            ev_ready: (0..slots).map(|_| g.event()).collect::<Result<_>>()?,
            ev_free: (0..slots).map(|_| g.event()).collect::<Result<_>>()?,
            tag: std::cell::RefCell::new(vec![None; slots]),
            prefetched: Default::default(),
            kicked: Default::default(),
            hits: Default::default(),
            misses: Default::default(),
            gemm_hmma: Default::default(),
            gemm_big_m: Default::default(),
            gemm_other: Default::default(),
        })
    }
    /// a GPU that streams no experts
    fn none() -> Ring {
        Ring {
            buf: vec![],
            ev_ready: vec![],
            ev_free: vec![],
            tag: Default::default(),
            prefetched: Default::default(),
            kicked: Default::default(),
            hits: Default::default(),
            misses: Default::default(),
            gemm_hmma: Default::default(),
            gemm_big_m: Default::default(),
            gemm_other: Default::default(),
        }
    }
    fn len(&self) -> usize {
        self.buf.len()
    }
    fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
}

/// Wave 19C DSX_PROF diagnostics: host seconds in queue_expert's staging (ring copy / waits) and GEMM parts
static W19C_STAGE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static W19C_GEMM_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// DSX_PREFILL_ASYNC_AUX=0: the aux GPUs' x and sums go through host waits (`event_sync`, `sync`) as before, instead of
/// stream waits on events and a sum copied back in slabs
fn async_aux() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DSX_PREFILL_ASYNC_AUX").is_ok_and(|v| v == "0"))
}

/// slabs an aux GPU's sum travels back in: its copy out of slab s overlaps this GPU's copy in of slab s - 1
const SUM_SLABS: usize = 4;

/// the non-empty row ranges of `n` rows in SUM_SLABS slabs
fn sum_slabs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..SUM_SLABS).map(move |s| (n * s / SUM_SLABS, n * (s + 1) / SUM_SLABS)).filter(|(lo, hi)| lo < hi)
}

/// DSX_PREFILL_PREFETCH=1 (or DSX_WAVE17P word `prefetch`): a layer's experts are queued for streaming before its
/// router has run. Off by default: on 4K prefill 90-99% of the queued copies were not the experts the router then asked
/// for (3 of 528 slots hit on GPU1), and the 16-slot ring it wants evicts experts from GPU0 (+0.15 s). Without it a
/// layer's experts queue once its router ran. With the `prefetch` word `prefill_moe` takes the same router-independent
/// link split (every non-resident expert in expert order), so an expert no token reached no longer shifts the rest.
fn prefill_prefetch_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DSX_PREFILL_PREFETCH").is_ok_and(|v| v == "1") || wave17p().prefetch)
}

/// DSX_PREFILL_PREFETCH_MIN_N: layers with fewer rows are not prefetched (default 1024: from there on a layer's router
/// all but surely gives every expert a token, so the experts queued ahead are the ones it asks for)
fn prefetch_min_n() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PREFILL_PREFETCH_MIN_N").ok().and_then(|v| v.parse().ok()).unwrap_or(1024))
}

/// Wave 14P buffers (allocated only with `prefill_opt2`): separate router buffers so the shared expert can be queued
/// before the router's rows are read on the host, the pinned embedding table and CPU-job x download, and their events.
struct PrefillOpt2 {
    sel: Buf,
    wts: Buf,
    h_host: crate::gpu::HostBuf,
    x32_host: crate::gpu::HostBuf,
    ev_dl: crate::gpu::Event,
    ev_dl_done: crate::gpu::Event,
}

pub struct PrefillBufs {
    pub tmax: usize,
    h: Buf,
    x: Buf,
    a: Buf,
    qr: Buf,
    q: Buf,
    kv: Buf,
    o: Option<Buf>,
    r: Buf,
    mix_a: Buf,
    mix_f: Buf,
    act16: Buf,
    w16: Buf,
    wins: Buf,
    winidx: Buf,
    pos: Buf,
    lat: Buf,
    ckv: Buf,
    csc: Buf,
    iq: Buf,
    iw: Buf,
    score: Buf,
    ns: Buf,
    compidx: Buf,
    keep: Buf,
    keep_tail: Buf,
    tmp: Option<Buf>,
    // experts
    gx16: Buf,
    /// T16: the gathered rows times one matrix's suh, Hadamard-transformed
    tx16: Buf,
    gg: Buf,
    gu: Buf,
    h16: Buf,
    go: Buf,
    rows: Buf,
    wrow: Buf,
    /// staging ring of the experts no GPU holds
    ring: Ring,
    /// x shipped to the aux GPUs (prefill_moe_aux): the copy's event and pinned f16 staging
    ev_x: crate::gpu::Event,
    x_host: crate::gpu::HostBuf,
    /// Wave 18C `ship`: the layer's f16 x the par stream copies to `x_host`; separate from `act16`, which the shared
    /// expert's GEMMs overwrite on the main stream (None when `DSX_WAVE18C=0`: the pre-18C path allocates nothing)
    ship16: Option<Buf>,
    /// device bytes `ship16` took (measured across its allocation); the placement budget adds them back so the expert
    /// cap, placement and outputs do not depend on the `ship` word
    ship16_dev: usize,
    /// Wave 18C `ship`: recorded on the main stream before the par-stream shipment forks
    ev_ship: crate::gpu::Event,
    /// pinned staging for small per-layer uploads (positions, index rows), bump-allocated within a pass
    stage: crate::gpu::HostBuf,
    stage_off: std::cell::Cell<usize>,
    out: Buf,
    logits: Buf,
    attn_tc: crate::attn::SparseAttnTc,
    o2: Option<PrefillOpt2>,
}

/// An aux GPU's share of prefill: its resident experts run there on activations shipped over its link
/// (moving ~42 MB of activations per layer beats moving its ~0.6 GB of weights per layer over an x4 link). An aux GPU
/// with a link as fast as the main GPU's also takes a share of the streamed experts (its own staging buffers, copies
/// on its side stream), so both links carry the arena.
pub struct AuxPrefill {
    x16: Buf,
    rows: Buf,
    wrow: Buf,
    gx16: Buf,
    /// T16: the gathered rows times one matrix's suh, Hadamard-transformed
    tx16: Buf,
    gg: Buf,
    gu: Buf,
    h16: Buf,
    go: Buf,
    w16: Buf,
    out: Buf,
    out_host: crate::gpu::HostBuf,
    /// pinned copies of the layer's token rows and weights (uploaded without a host sync)
    idx_host: crate::gpu::HostBuf,
    /// streamed-expert staging ring (empty when this GPU takes no share of the stream)
    ring: Ring,
    /// recorded after each slab of the sum is copied to `out_host` (the main GPU's stream waits for them)
    ev_ret: Vec<crate::gpu::Event>,
    /// host -> device GB/s of this GPU's link: its share of the streamed experts
    pub link_gbs: f64,
    k: std::collections::HashMap<&'static str, crate::gpu::Kernel>,
}

impl AuxPrefill {
    /// `stream`: take a share of the streamed experts (link_gbs > 0 weighs it against the main GPU's link)
    pub fn new(g1: &Gpu, m: &Model, tmax: usize, stream: bool, link_gbs: f64) -> Result<AuxPrefill> {
        let c = &m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let mut k = std::collections::HashMap::new();
        for n in ["gather_h", "dequant_f16", "dequant_f16_iq8", "swiglu_rows_f16", "scatter_add", "fwht_rows_f16", "add_noise_rows", "dequant_t16_f16", "t16_pre", "t16_post"] {
            k.insert(n, g1.kernel(n)?);
        }
        load_optional_kernels(g1, &mut k)?;
        let (slot, slots) = ring_plan(m);
        Ok(AuxPrefill {
            x16: g1.alloc(tmax * d * 2)?,
            rows: g1.alloc(tmax * 8 * 4)?,
            wrow: g1.alloc(tmax * 8 * 4)?,
            gx16: g1.alloc(tmax * d * 2)?,
            tx16: g1.alloc(tmax * d * 2)?,
            gg: g1.alloc(tmax * inter * 4)?,
            gu: g1.alloc(tmax * inter * 4)?,
            h16: g1.alloc(tmax * inter * 2)?,
            go: g1.alloc(tmax * d * 4)?,
            w16: g1.alloc(inter * d * 2)?,
            out: g1.alloc(tmax * d * 4)?,
            out_host: crate::gpu::HostBuf::new(tmax * d * 4)?,
            idx_host: crate::gpu::HostBuf::new(tmax * 8 * 4 * 2)?,
            ring: if stream { Ring::new(g1, slot, slots)? } else { Ring::none() },
            ev_ret: (0..SUM_SLABS).map(|_| g1.event()).collect::<Result<_>>()?,
            link_gbs,
            k,
        })
    }
}

/// One GPU's routed-expert work for a prefill layer: its buffers, store and staging (queue_expert enqueues one expert)
struct ExpQueue<'a> {
    g: &'a Gpu,
    k: &'a std::collections::HashMap<&'static str, crate::gpu::Kernel>,
    /// gathers the expert's token rows of x into gx16 (f32 x on the main GPU, f16 x16 on an aux GPU)
    gather: &'static str,
    x: u64,
    rows: u64,
    wrow: u64,
    gx16: u64,
    tx16: u64,
    gg: u64,
    gu: u64,
    h16: u64,
    go: u64,
    w16: u64,
    out: u64,
    store: Option<&'a crate::experts::GpuExperts>,
    ring: &'a Ring,
    /// streamed experts queued so far this layer: the next one takes ring slot `nstaged % ring.len()`
    nstaged: usize,
    /// DSX_WAVE17P word `prefetch`: each expert's ring slot is its position in the router-independent link list
    /// (`slots[e] % ring.len()`, the slot `prefill_prefetch` copied it into), not the running streamed-expert count, so
    /// an expert with no token between two others does not shift them off the slots queued ahead; None: `nstaged`
    slots: Option<&'a [usize]>,
}

impl ExpQueue<'_> {
    /// y[nt][nout] (f32) = x[nt][kin] (f16) . W[nout][kin]^T for one expert matrix of type `ty` at `w` on this GPU's main
    /// stream: the fused HMMA kernel when it loaded (sm_75, DSX_PREFILL_HMMA != 0), reads this matrix and nt <=
    /// DSX_PREFILL_HMMA_MAX_M, else the weights expanded to f16 in `w16` and cuBLAS. The two read the same bytes and write the
    /// same f32 rows, so the callers' stream order (ring events, scatter_add) is the same either way.
    #[allow(clippy::too_many_arguments)]
    fn gemm(&self, ty: i32, w: u64, x: u64, y: u64, nt: usize, kin: usize, nout: usize) -> Result<()> {
        let t = hmma_tile(nt);
        let (name, rows_per_block, tokens_per_block) = hmma_tiles(ty)[t];
        let bump = |c: &std::cell::Cell<usize>| c.set(c.get() + 1);
        match self.k.get(name).filter(|_| hmma_reads(ty, w, x, kin)) {
            Some(&kern) if nt <= prefill_hmma_max_m() => {
                bump(&self.ring.gemm_hmma[t]);
                // (w, ty, x, ldx, y, M, N, k, ldy), grid (row tiles, token tiles), block 128
                return self.g.launch(
                    kern,
                    (nout.div_ceil(rows_per_block) as u32, nt.div_ceil(tokens_per_block) as u32, 1),
                    128,
                    0,
                    &[Arg::P(w), Arg::I(ty), Arg::P(x), Arg::I(kin as i32), Arg::P(y), Arg::I(nt as i32), Arg::I(nout as i32), Arg::I(kin as i32), Arg::I(nout as i32)],
                );
            }
            Some(_) => bump(&self.ring.gemm_big_m),
            None => bump(&self.ring.gemm_other),
        }
        self.g.launch(dq_kernel(self.k, ty, kin), dq_grid(ty, nout, kin), 256, 0, &[Arg::I(ty), Arg::P(w), Arg::P(0), Arg::P(self.w16), Arg::I(nout as i32), Arg::I(kin as i32)])?;
        self.g.gemm_f16(x, self.w16, y, nt, kin, nout, nout)
    }
}

/// DSX_NOISE=A-B:REL (sensitivity probe, prefill path): every routed expert output of layers A..=B gets Gaussian noise
/// of REL x its per-token RMS before it is added
fn noise_rel(li: usize) -> Option<f32> {
    static N: std::sync::OnceLock<Option<(usize, usize, f32)>> = std::sync::OnceLock::new();
    let n = N.get_or_init(|| {
        let v = std::env::var("DSX_NOISE").ok()?;
        let (r, rel) = v.split_once(':')?;
        let (a, b) = r.split_once('-').unwrap_or((r, r));
        Some((a.parse().ok()?, b.parse().ok()?, rel.parse().ok()?))
    });
    n.and_then(|(a, b, rel)| (li >= a && li <= b).then_some(rel))
}

/// DSX_STREAM_MAIN_W=x: the main GPU's link counts x times its own speed when streamed experts are split between it
/// and the streaming aux GPUs. Default 2: an aux GPU also computes its resident experts (twice the main GPU's on 2x
/// RTX 3090), and on PCIe 3.0 x16 links an expert's compute costs about as much as its copy; best of 1-3 on an 8K
/// prompt (warm prefill 15.6 s streaming on the main GPU alone, 14.4-15.4 s at 1, 12.9-13.3 s at 2, 13.5 s at 3)
/// DSX_PREFILL_CPU_MAX_N: chunks longer than this stream every expert. Default 4096 with `DSX_PREFILL_OPT` and `DSX_PREFILL_OPT2`
/// on (Wave 14P), 1024 with the planner on and `DSX_PREFILL_OPT2=0` (Wave 13P/14A), 512 with the planner off (the pre-13P
/// cap, so the kill switch restores it). On .102 the CPU share helped at 60-300 tokens (server turns 1137 -> 738 ms,
/// 2227 -> 1698 ms), was 2% slower at 1024 and 5-20% slower at 2048-3000 (few experts have few tokens there, the x
/// download stalls the stream, and the CPU competes for DRAM with the link); on 2x RTX 2080 Ti the opt planner's R2
/// share measured 1891 ms against 2391 ms at 512 (1.26x) at 1024 and 4021 against 4051 ms at 4096 before Wave 14P.
/// Wave 14P (R2 150): at 4096 tokens the cap 4096 measured 3410 ms against 3704 ms with the share off there (cap 2048
/// or 1024: -8%); with `DSX_PREFILL_OPT2=0` the 4096 share measured 3836 ms, so it pays only with Wave 14P's overlap.
fn prefill_cpu_max_n() -> usize {
    static P: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(v) = *P.get_or_init(|| std::env::var("DSX_PREFILL_CPU_MAX_N").ok().and_then(|v| v.parse().ok())) {
        return v;
    }
    if !PrefillBufs::opt() {
        512
    } else if prefill_opt2() {
        4096
    } else {
        1024
    }
}

/// DSX_PREFILL_CPU=0: prefill streams every expert no GPU holds (no CPU share)
fn prefill_cpu() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PREFILL_CPU").map_or(true, |v| v != "0"))
}

/// DSX_PRE_CPU_US: the CPU's estimated time for one expert and one token in prefill (default 200: 1.2 ms per 6-expert
/// token at 14 threads on .102); more tokens scale by pre_cpu_cost
fn pre_cpu_us() -> f64 {
    static P: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PRE_CPU_US").ok().and_then(|v| v.parse().ok()).unwrap_or(200.0))
}

/// -1: `DSX_PREFILL_OPT` not read yet, else 0 / 1 (`PrefillBufs::opt`)
static PREFILL_OPT: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

impl PrefillBufs {
    /// DSX_PREFILL_OPT=0: prefill as it was before Wave 13P (kill switch and the A/B baseline; also turns off Wave 14P's
    /// overlap, `PrefillBufs::o2`). Default 1:
    /// - the CPU's share of a layer's experts (`cpu_share`) is balanced against every link that streams (the main GPU's and the
    ///   streaming aux GPUs'), not the main GPU's alone, and stops where the layer's longer side stops shrinking;
    /// - the CPU job holds each expert's tokens in one window (`pack_cpu_windows`), so the CPU reads the expert once: windows of 16
    ///   consecutive rows split an expert's tokens, and it was read once per window its tokens fell in (up to once per token),
    ///   which the share's cost never counted;
    /// - an IQ1_S expert the 2-bit shadow covers is charged the R2 kernel's cost (`pre_cpu_cost_r2`);
    /// - each GPU's first streamed experts start copying as soon as the split is known (`prefill_kick`), ahead of the CPU job's x
    ///   download and the shared expert, which the links waited for.
    /// No kernel changes. The kick changes no bit; a different CPU share and windows change which experts the CPU sums and in what
    /// order, so the f32 sums differ in the last bits (as any other CPU share does).
    pub fn opt() -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        match PREFILL_OPT.load(Relaxed) {
            -1 => {
                let on = !std::env::var("DSX_PREFILL_OPT").is_ok_and(|v| v == "0");
                PREFILL_OPT.store(on as i8, Relaxed);
                on
            }
            v => v == 1,
        }
    }

    /// Switch `opt` for this process, from here on (an in-process A/B: the `gpu_prefill_opt` probe)
    pub fn set_opt(on: bool) {
        PREFILL_OPT.store(on as i8, std::sync::atomic::Ordering::Relaxed);
    }

    /// Wave 14P's overlap state, when it is on (allocated with `DSX_PREFILL_OPT2` and `DSX_PREFILL_OPT`): the planner's
    /// kill switch restores the pre-13P path, overlap included
    fn o2(&self) -> Option<&PrefillOpt2> {
        self.o2.as_ref().filter(|_| PrefillBufs::opt())
    }
}

// host-begin (the planner below, with its tests at the end of the file, runs on its own: nvidia/tools/prefill_opt_host.sh)
/// DSX_PREFILL_OPT2=0: Wave 13P prefill as Wave 14A left it (kill switch and the A/B baseline). Default 1 (Wave 14P,
/// only with `DSX_PREFILL_OPT` on: the pre-13P planner is its own baseline):
/// - prefill_moe queues the aux x shipment and the shared expert before its host-side planning, and the CPU job's
///   f32 x download runs on the par stream into pinned memory, so host packing overlaps the GPUs
/// - the chunk embedding table uploads from pinned memory (`PrefillOpt2::h_host`) instead of blocking on a
///   pageable copy, and the per-chunk tables go through the pinned stage
/// - the defaults of `DSX_PRE_CPU_US_R2` (150) and `DSX_PREFILL_CPU_MAX_N` (4096) differ (see those functions)
/// On 2x RTX 2080 Ti (R2 150, cap 4096, on-leg ms, `DSX_PREFILL_OPT2=1` against `=0`): 256 1000 / 1007, 512 1296 / 1314,
/// 1024 1740 / 1836, 4096 3410 / 3836, 8x32 packed 1245 / 1252 (no regression at any size).
fn prefill_opt2() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DSX_PREFILL_OPT2").is_ok_and(|v| v == "0"))
}

/// An expert's CPU cost for nt tokens in units of one token's: the multi-token kernel decodes each tile once per up to
/// 8 tokens (t16k::gemv_multi; cpubench t16 at 14 threads on .102: x1.18 at 2 tokens, x1.67 at 4, x2.66 at 8, x5.29
/// at 16), linear in between and beyond
fn pre_cpu_cost(nt: usize) -> f64 {
    curve(&[(1.0, 1.0), (2.0, 1.18), (4.0, 1.67), (8.0, 2.66), (16.0, 5.29)], nt)
}

/// `p` (points in increasing tokens) interpolated at `nt` tokens, and extended past its last point with the slope of its last interval
fn curve(p: &[(f64, f64); 5], nt: usize) -> f64 {
    let x = nt as f64;
    for w in p.windows(2) {
        if x <= w[1].0 {
            return w[0].1 + (x - w[0].0) / (w[1].0 - w[0].0) * (w[1].1 - w[0].1);
        }
    }
    p[4].1 + (x - p[4].0) * (p[4].1 - p[3].1) / (p[4].0 - p[3].0)
}

/// `pre_cpu_cost` for an IQ1_S expert the 2-bit shadow covers (`rows_iq1_s_r2`), all its tokens in one window. The kernel reads the
/// expert once for every token it takes and is DRAM bound until its arithmetic catches up: llvm-mca's Broadwell cycles per 74-byte
/// block are 25.1 at 1 token, 65 at 4 and 115 at 8 (x1.19 for the measured one-token speedup, 2.01x against the model's 2.39x),
/// against the ~65 cycles a block gets at the 48.2 GB/s the pool reads: free to 2 tokens, x1.2 at 4, x2.1 at 8, x3.9 at 16, where
/// T16's curve above is x1.67 / x2.66 / x5.29. From the model, not measured on the rig: `gpu_prefill_opt` sweeps `DSX_PRE_CPU_US_R2`.
fn pre_cpu_cost_r2(nt: usize) -> f64 {
    curve(&[(1.0, 1.0), (2.0, 1.0), (4.0, 1.2), (8.0, 2.1), (16.0, 3.9)], nt)
}

/// DSX_PRE_CPU_US_R2: the R2 kernel's time for one expert and one token in prefill with the links streaming beside it.
/// Default 150 with `DSX_PREFILL_OPT2` on (Wave 14P: swept 100 / 125 / 150 / 200 us at cap 4096 on 2x RTX 2080 Ti, on-leg
/// ms at 256 / 512 / 1024 / 4096 / 8x32 packed: 100 1063 / 1398 / 1912 / 3617 / 1325, 125 1022 / 1329 / 1808 / 3477 / 1276,
/// 150 1000 / 1296 / 1740 / 3410 / 1245, 200 1039 / 1319 / 1745 / 3369 / 1284: 150 best on four of the five, 200 1.2%
/// ahead at 4096), 250 with it off (Wave 13P/14A as shipped: an R2 expert of Maya-XS is 10.6 MB, 220 us at the pool's
/// 48.2 GB/s and 300 us at the 35 GB/s the 55 GB/s DRAM leaves while the two links read 20 GB/s of it; DSX_PRE_CPU_US,
/// 200, is T16's on a 12700K). `DSX_PRE_CPU_US` set still wins.
fn pre_cpu_us_r2() -> f64 {
    static P: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    if let Some(v) = *P.get_or_init(|| std::env::var("DSX_PRE_CPU_US_R2").ok().and_then(|v| v.parse().ok())) {
        return v;
    }
    if prefill_opt2() {
        150.0
    } else {
        250.0
    }
}

/// The experts the CPU takes of `cand` (expert, tokens, bytes a link carries; sorted by tokens, which is cheapest first while the cost only grows with tokens).
/// `link_bps`: what the links that stream carry in all, `cost(e, nt)`: the CPU's seconds for expert `e` with `nt` tokens. `legacy` is
/// the old rule: take the next expert while the CPU's time stays under what is left of the links' (the layer waits on whichever side is
/// longer, so that leaves the CPU a margin of the expert it did not take); else take it while it shortens the layer's longer side.
/// The first expert that is refused ends the loop. With a cost that only grows with tokens the rest would be refused too; with a cost that differs by expert
/// (R2 or not) it can stop early, which leaves the layer no longer than it was, only not as short as it could be.
fn cpu_share(cand: &[(usize, usize, f64)], link_bps: f64, cost: impl Fn(usize, usize) -> f64, legacy: bool) -> Vec<usize> {
    cpu_share_tail(cand, link_bps, cost, 0.0, legacy)
}

/// `cpu_share` with `tail` seconds of fixed link-side work (the aux GPU's f32 sum return and add, which the CPU job
/// overlaps) already on the link side
fn cpu_share_tail(cand: &[(usize, usize, f64)], link_bps: f64, cost: impl Fn(usize, usize) -> f64, tail: f64, legacy: bool) -> Vec<usize> {
    let mut link_s: f64 = cand.iter().map(|c| c.2 / link_bps).sum::<f64>() + tail;
    let mut cpu_s = 0.0;
    let mut taken = vec![];
    for &(e, nt, bytes) in cand {
        let (cc, cl) = (cost(e, nt), bytes / link_bps);
        let go = if legacy {
            cpu_s + cc <= link_s - cl
        } else {
            (cpu_s + cc).max(link_s - cl) < cpu_s.max(link_s)
        };
        if !go {
            break;
        }
        cpu_s += cc;
        link_s -= cl;
        taken.push(e);
    }
    taken
}

/// One window of the CPU job: the original rows whose x it holds (in this order), and its experts with their routing weights over
/// those rows ([expert][row], 0 where a row is not routed to it), as `PrefillJob.windows` takes them
#[derive(Debug, PartialEq)]
struct CpuWindow {
    rows: Vec<usize>,
    ids: Vec<usize>,
    w: Vec<f32>,
}

/// The CPU experts (`(expert, rows, routing weights)`) in windows of at most `mw` rows with each expert's rows in one window (an
/// expert of more than `mw` rows takes `ceil(rows / mw)`): the CPU reads an expert once per window it is in, so an expert's tokens
/// that sit in different row windows cost a read each. An expert goes to the window that has most of its rows already (and room for
/// the rest), else a window of its own; a row can sit in several windows (its x is copied into each).
fn pack_cpu_windows(experts: &[(usize, &[i32], &[f32])], mw: usize) -> Vec<CpuWindow> {
    struct Win {
        rows: Vec<usize>,
        slot: std::collections::HashMap<usize, usize>,
        ex: Vec<(usize, Vec<(usize, f32)>)>,
    }
    let mut wins: Vec<Win> = vec![];
    for &(e, rows, w) in experts {
        for (rc, wc) in rows.chunks(mw).zip(w.chunks(mw)) {
            // (rows the window lacks, window index) of the window with most of rc and room for the rest
            let best = wins
                .iter()
                .enumerate()
                .map(|(i, win)| (rc.iter().filter(|&&r| !win.slot.contains_key(&(r as usize))).count(), i))
                .filter(|&(miss, i)| wins[i].rows.len() + miss <= mw)
                .min();
            let i = match best {
                Some((_, i)) => i,
                None => {
                    wins.push(Win {
                        rows: vec![],
                        slot: Default::default(),
                        ex: vec![],
                    });
                    wins.len() - 1
                }
            };
            let win = &mut wins[i];
            let mut at = vec![];
            for (&r, &x) in rc.iter().zip(wc) {
                let r = r as usize;
                let s = *win.slot.entry(r).or_insert_with(|| {
                    win.rows.push(r);
                    win.rows.len() - 1
                });
                at.push((s, x));
            }
            win.ex.push((e, at));
        }
    }
    wins.into_iter()
        .map(|win| {
            let t = win.rows.len();
            let mut w = vec![0f32; win.ex.len() * t];
            for (i, (_, at)) in win.ex.iter().enumerate() {
                for &(s, x) in at {
                    w[i * t + s] = x;
                }
            }
            CpuWindow {
                rows: win.rows,
                ids: win.ex.iter().map(|x| x.0).collect(),
                w,
            }
        })
        .collect()
}

/// DSX_WAVE17P (read once): Wave 17P's prefill switches. `0` / `off` = d8e921f; unset / `1` / `all` = the verified
/// winners (`WAVE17P_DEFAULT`); else a comma-separated list of words: `prefetch` (`prefill_prefetch` on, with the
/// streamed experts' link split and ring slots independent of which experts got a token), `bw` (the links' aggregate
/// bandwidth the CPU share planner credits shrunk by the measured DRAM contention at large row counts), `r2n` (the R2
/// per-token cost rising with the layer's row count), `pack` (reserved: hoisting the packed pass's compressor projections).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Wave17p {
    pub prefetch: bool,
    pub bw: bool,
    pub r2n: bool,
    pub pack: bool,
}

/// the verified winner: `r2n` (flat zero effect below 1024 rows; measured at 4096 in the A-B-B-A probe)
const WAVE17P_DEFAULT: Wave17p = Wave17p { prefetch: false, bw: false, r2n: true, pack: false };

fn wave17p_parse(v: Option<&str>) -> Wave17p {
    match v {
        None | Some("1") | Some("all") => WAVE17P_DEFAULT,
        Some("0") | Some("off") => Wave17p::default(),
        Some(s) => {
            let mut w = Wave17p::default();
            for it in s.split(',') {
                match it.trim() {
                    "prefetch" => w.prefetch = true,
                    "bw" => w.bw = true,
                    "r2n" => w.r2n = true,
                    "pack" => w.pack = true,
                    _ => {}
                }
            }
            w
        }
    }
}

fn wave17p() -> Wave17p {
    static W: std::sync::OnceLock<Wave17p> = std::sync::OnceLock::new();
    *W.get_or_init(|| wave17p_parse(std::env::var("DSX_WAVE17P").ok().as_deref()))
}

/// `us` (the flat R2 per-token cost) scaled by the layer's rows: 150 us holds below 1024 rows and rises linearly to 200 us
/// at 4096 (Wave 14P's sweep: R2 200 beat 150 by 1.2% at 4096 while 150 won 256 / 512 / 1024 / 8x32 packed). At large row
/// counts the CPU pool reads the arena out of DRAM beside the two links and the GPUs and the R2 kernel runs slower than
/// the flat cost charges it (`wait CPU experts` 157 ms in the Wave 14P 4K profile at R2 150).
fn r2_rows_scale(us: f64, n: usize) -> f64 {
    us + 50.0 * ((n as f64 - 1024.0) / (4096.0 - 1024.0)).clamp(0.0, 1.0)
}

/// `pre_cpu_us_r2()` under DSX_WAVE17P word `r2n`; `DSX_PRE_CPU_US_R2` or `DSX_PRE_CPU_US` set still wins, and with the
/// word off (or `DSX_WAVE17P=0`) the cost stays flat.
fn pre_cpu_us_r2_n(us: f64, n: usize) -> f64 {
    if !wave17p().r2n || std::env::var_os("DSX_PRE_CPU_US_R2").is_some() || std::env::var_os("DSX_PRE_CPU_US").is_some() {
        return us;
    }
    r2_rows_scale(us, n)
}

/// the links' aggregate bandwidth the CPU-share planner credits, scaled with the layer's rows: the links read the arena
/// from the same DRAM as the CPU pool, and the effective link rate measured over the moe fell from 11.67 GB/s at 1024 rows
/// to 9.06 GB/s at 4096 (0.78x). The planner balances the CPU against the links at the startup 24 GB/s whatever the row
/// count; from 1024 rows up the credited share shrinks with that ratio and below 1024 rows it is unchanged.
fn link_agg_rows(agg: f64, n: usize) -> f64 {
    agg * (1.0 - (1.0 - 9.06 / 11.67) * ((n as f64 - 1024.0) / (4096.0 - 1024.0)).clamp(0.0, 1.0))
}

/// `agg` under DSX_WAVE17P word `bw`; unchanged with the word off
fn pre_link_agg(agg: f64, n: usize) -> f64 {
    if wave17p().bw {
        link_agg_rows(agg, n)
    } else {
        agg
    }
}

/// DSX_WAVE18C (read once): Wave 18C's prefill switches. `0` / `off` = the pre-18C path; unset / `1` / `all` = the verified
/// winners (`WAVE18C_DEFAULT`); else a comma-separated list of words:
/// - `ship`: `prefill_ship_x` runs its `to_f16` and device->host copy on the par stream (from a dedicated `ship16`
///   buffer), overlapping the shared expert GEMMs on the main stream instead of serializing the main stream behind the
///   copy. Copy only: the bytes shipped are unchanged.
/// - `pack`: the CPU job's `x` rows are copied into `job.x` in parallel across host threads (same bytes, same order).
///   Opt-in: measured 0.05 s serial against 0.08 s parallel over a 4K pass's 40 layers (the ~1-2 ms/layer copy sits under
///   the shared expert), so it is not in the default.
/// - `pack_prof`: with DSX_PROF set, print a packed pass's section times (MoE, attention, Engram, head) once per pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Wave18c {
    pub ship: bool,
    pub pack: bool,
    pub pack_prof: bool,
}

/// the verified winner: `ship` (measured on the rig); `pack_prof` is the DSX_PROF packed-pass report
const WAVE18C_DEFAULT: Wave18c = Wave18c { ship: true, pack: false, pack_prof: true };

fn wave18c_parse(v: Option<&str>) -> Wave18c {
    match v {
        None | Some("1") | Some("all") => WAVE18C_DEFAULT,
        Some("0") | Some("off") => Wave18c::default(),
        Some(s) => {
            let mut w = Wave18c::default();
            for it in s.split(',') {
                match it.trim() {
                    "ship" => w.ship = true,
                    "pack" => w.pack = true,
                    "pack_prof" => w.pack_prof = true,
                    _ => {}
                }
            }
            w
        }
    }
}

fn wave18c() -> Wave18c {
    static W: std::sync::OnceLock<Wave18c> = std::sync::OnceLock::new();
    *W.get_or_init(|| wave18c_parse(std::env::var("DSX_WAVE18C").ok().as_deref()))
}

/// DSX_WAVE19C (read once): Wave 19C's prefill switches. `0` / `off` = the pre-19C path; unset / `1` / `all` = the verified
/// winners (`WAVE19C_DEFAULT`); else a comma-separated list of words:
/// - `auxilv`: the aux GPU's expert list interleaves its streamed experts evenly among its resident experts (the
///   resident-first order left the 4-slot staging ring full and the aux link idle while the resident experts ran).
/// - `linkfix`: the link planner charges the streaming aux GPU only the f16 x it receives ahead of its experts, not the
///   f32 sum it sends back after them (the return runs in the tail beside the main GPU's inbound copy).
/// - `calib`: the CPU-share planner is calibrated to measured costs: links at the 20 GB/s aggregate two links sustain
///   together (not the 24 GB/s of the two solo startups), the CPU's R2 curve x1.72 and T16 curve x1.36 (actual job
///   time over the estimates on the rig), and the fixed f32 sum return added to the link side (the CPU job runs
///   during it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct Wave19c {
    pub auxilv: bool,
    pub linkfix: bool,
    pub calib: bool,
}

/// the verified winners: all three words (`calib` applies to chunks of 128 rows and up; smaller chunks keep the old
/// planner, which measured better there)
const WAVE19C_DEFAULT: Wave19c = Wave19c { auxilv: true, linkfix: true, calib: true };

fn wave19c_parse(v: Option<&str>) -> Wave19c {
    match v {
        None | Some("1") | Some("all") => WAVE19C_DEFAULT,
        Some("0") | Some("off") => Wave19c::default(),
        Some(s) => {
            let mut w = Wave19c::default();
            for it in s.split(',') {
                match it.trim() {
                    "auxilv" => w.auxilv = true,
                    "linkfix" => w.linkfix = true,
                    "calib" => w.calib = true,
                    _ => {}
                }
            }
            w
        }
    }
}

fn wave19c() -> Wave19c {
    static W: std::sync::OnceLock<Wave19c> = std::sync::OnceLock::new();
    *W.get_or_init(|| wave19c_parse(std::env::var("DSX_WAVE19C").ok().as_deref()))
}

/// `res` and `streamed` in their own order, with the streamed entries spread evenly among the resident ones (a
/// resident-first list fills the staging ring once and stalls the aux link until the residents finish); exact same
/// entries, so the same experts and the same arithmetic in a different stream order.
fn interleave_aux_spans(res: Vec<(usize, usize, usize)>, streamed: Vec<(usize, usize, usize)>) -> Vec<(usize, usize, usize)> {
    if res.is_empty() || streamed.is_empty() {
        let mut v = res;
        v.extend(streamed);
        return v;
    }
    let (nr, ns) = (res.len(), streamed.len());
    let (mut out, mut si, mut acc) = (Vec::with_capacity(nr + ns), 0usize, 0usize);
    for r in res {
        out.push(r);
        acc += ns;
        while si < ns && acc >= nr {
            out.push(streamed[si]);
            si += 1;
            acc -= nr;
        }
    }
    while si < ns {
        out.push(streamed[si]);
        si += 1;
    }
    out
}

/// `job.x` for the CPU job: the rows `rows` of `xsrc` (width `d`) copied back to back, in parallel across host threads;
/// same bytes in the same order as the serial copy. A row may repeat (a row in several windows): each entry copies it.
fn pack_rows_x_par(rows: &[usize], xsrc: &[f32], d: usize) -> Vec<f32> {
    let total = rows.len();
    if total == 0 {
        return vec![];
    }
    let mut xs = vec![0f32; total * d];
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 16).min(total);
    let per = total.div_ceil(nt);
    std::thread::scope(|sc| {
        for (t, dst) in xs.chunks_mut(per * d).enumerate() {
            let g0 = t * per;
            sc.spawn(move || {
                for (i, row) in dst.chunks_mut(d).enumerate() {
                    let r = rows[g0 + i];
                    row.copy_from_slice(&xsrc[r * d..(r + 1) * d]);
                }
            });
        }
    });
    xs
}
// host-end

/// tokens per pass of the decode kernels over prefill's few-token resident experts
const PRE_DEV_TB: usize = 64;

/// DSX_PRE_DEV_NT: resident experts with at most this many tokens in a prefill chunk run on decode's T16 kernels (0 =
/// off, the default: on .102 at 60-1024 tokens it was no faster, the dequant overlapping the link's copies, and the
/// int8 activations cost KL 0.1965 -> 0.2010). At 6: dequant + GEMM costs ~110 us per expert (three f16 copies of the weights at ~640 GB/s) plus ~10
/// launches; the decode kernels read the expert's ~7.4 MB once per token, ~15 us each
fn pre_dev_nt() -> usize {
    static P: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_PRE_DEV_NT").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

fn stream_main_weight(symmetric_aux: bool) -> f64 {
    static ENV_W: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    if let Some(v) = *ENV_W.get_or_init(|| std::env::var("DSX_STREAM_MAIN_W").ok().and_then(|v| v.parse().ok())) {
        return v;
    }
    // Two symmetric x16 links share prefill expert streaming 1:1 (default 2.0 was tuned for x16+x4 where GPU1's link
    // was slow and GPU1 already carried a larger fixed expert set).
    if symmetric_aux { 1.0 } else { 2.0 }
}

/// How the experts no GPU holds are shared over the links that stream them: link 0 is the main GPU's, link j the
/// streaming aux GPU `streamers[j - 1]`'s. Each expert goes to the link that frees up first with it queued.
struct LinkPlan {
    /// each link's relative speed
    bw: Vec<f64>,
    /// seconds' worth of bytes (in units of 1 / speed) queued on each link
    queued: Vec<f64>,
    streamers: Vec<usize>,
}

impl LinkPlan {
    /// the link a streamed expert of `bytes` goes to (queued there)
    fn pick(&mut self, bytes: f64) -> usize {
        let j = (0..self.bw.len()).min_by(|&i, &j| (self.queued[i] + bytes / self.bw[i]).total_cmp(&(self.queued[j] + bytes / self.bw[j]))).unwrap();
        self.queued[j] += bytes / self.bw[j];
        j
    }
}

pub(crate) const SUB: usize = 256; // indexer queries per pass (bounds the [queries][positions] score matrix)

impl PrefillBufs {
    fn attn_out(&self) -> u64 { self.o.as_ref().map_or(self.q.ptr, |b| b.ptr) }
    fn tmp_ptr(&self) -> u64 { self.tmp.as_ref().map_or(self.q.ptr, |b| b.ptr) }
    fn tmp_bytes(&self) -> usize { self.tmp.as_ref().map_or(self.q.bytes, |b| b.bytes) }
    pub(crate) fn ship16_dev_bytes(&self) -> usize { self.ship16_dev }

    /// `cone`: the decoder rows the final chunk holds (`GpuModel::cone`)
    pub fn new(g: &Gpu, m: &Model, tmax: usize, max_ctx: usize, cone: usize) -> Result<PrefillBufs> {
        let c = &m.cfg;
        let tmax = tmax.max(1);
        let f = |n: usize| g.alloc(n * 4);
        let hq = c.n_heads * c.head_dim;
        let max_in = hq.max(c.hc * c.dim).max(6144);
        let max_w = (32768 * 1280).max(c.dim * 8192).max(25600 * 6144).max(c.n_experts * c.dim);
        let nb = max_ctx / c.cand_block + 1;
        let reuse = std::env::var("DSX_PREFILL_REUSE_BUFFERS").is_ok_and(|v| v == "1");
        let o2 = if prefill_opt2() && PrefillBufs::opt() {
            Some(PrefillOpt2 {
                sel: g.alloc(tmax * c.top_k * 4)?,
                wts: g.alloc(tmax * c.top_k * 4)?,
                h_host: crate::gpu::HostBuf::new(tmax * c.hc * c.dim * 4)?,
                x32_host: crate::gpu::HostBuf::new(tmax * c.dim * 4)?,
                ev_dl: g.event()?,
                ev_dl_done: g.event()?,
            })
        } else {
            None
        };
        let (ship16, ship16_dev) = if wave18c().ship {
            let free0 = g.mem_info().map(|(f, _)| f).unwrap_or(0);
            let b = g.alloc(tmax * c.dim * 2)?;
            let free1 = g.mem_info().map(|(f, _)| f).unwrap_or(0);
            (Some(b), free0.saturating_sub(free1))
        } else {
            (None, 0)
        };
        Ok(PrefillBufs {
            tmax,
            h: f(tmax * c.hc * c.dim)?,
            x: f(tmax * c.dim)?,
            a: f(tmax * c.dim)?,
            qr: f(tmax * c.q_lora)?,
            q: f(tmax * if reuse { hq.max(25600.max(c.n_experts)) } else { hq })?,
            kv: f(tmax * c.head_dim)?,
            // Attention CTAs own disjoint token/head slices and load their Q into registers
            // before writing O. Split-K small attention writes O only in its later merge kernel.
            o: if reuse { None } else { Some(f(tmax * hq)?) },
            r: f(tmax * c.o_groups * c.o_lora)?,
            mix_a: f(tmax * 24)?,
            mix_f: f(tmax * 24)?,
            act16: g.alloc(tmax * max_in * 2)?,
            w16: g.alloc(max_w * 2)?,
            wins: g.alloc((c.window + tmax) * c.head_dim * 2)?,
            winidx: g.alloc(tmax * c.window * 4)?,
            pos: g.alloc(tmax * 4)?,
            lat: f(tmax * c.head_dim)?,
            ckv: f(tmax * c.head_dim)?,
            csc: f(tmax * c.head_dim)?,
            iq: f(tmax * c.idx_heads * c.idx_dim)?,
            iw: f(tmax * c.idx_heads)?,
            score: f(SUB * max_ctx)?,
            ns: g.alloc(tmax * 4)?,
            compidx: g.alloc(tmax * c.idx_topk * 4)?,
            keep: g.alloc(SUB * nb)?,
            keep_tail: g.alloc(cone * nb)?,
            // Engram/router scratch is dead before attention Q is projected.
            tmp: if reuse { None } else { Some(f(tmax * 25600.max(c.n_experts))?) },
            gx16: g.alloc(tmax * c.dim * 2)?,
            tx16: g.alloc(tmax * c.dim * 2)?,
            gg: f(tmax * c.inter)?,
            gu: f(tmax * c.inter)?,
            h16: g.alloc(tmax * c.inter * 2)?,
            go: f(tmax * c.dim)?,
            rows: g.alloc(tmax * 8 * 4)?,
            wrow: f(tmax * 8)?,
            ring: {
                let (slot, slots) = ring_plan(m);
                Ring::new(g, slot, slots)?
            },
            ev_x: {
                let e = g.event()?;
                // recorded once so every stream wait on it (including the main stream's after-layer wait) has a record
                g.record(e, false)?;
                e
            },
            x_host: crate::gpu::HostBuf::new(tmax * c.dim * 2)?,
            ship16,
            ship16_dev,
            ev_ship: g.event()?,
            stage: crate::gpu::HostBuf::new(if o2.is_some() { 32 << 20 } else { 8 << 20 })?,
            stage_off: std::cell::Cell::new(0),
            out: f(tmax * c.dim)?,
            logits: f(crate::handoff::MAXT * c.vocab)?, // [rows][vocab]: a verify pass's logits
            attn_tc: crate::attn::SparseAttnTc::new(g)?,
            o2,
        })
    }
}

fn type_id(t: GType) -> i32 {
    match t {
        GType::Fp8B32 => 1000,
        t => t as u32 as i32,
    }
}

impl GpuModel<'_> {
    /// Ship this layer's expert input toward the aux GPUs: f16 on the main GPU, copied into pinned host memory. Only
    /// queued here; prefill_moe_aux waits for the copy's event once the main GPU's shared expert is queued behind it.
    fn prefill_ship_x(&self, pb: &PrefillBufs, x: u64, n: usize) -> Result<()> {
        let d = self.m.cfg.dim;
        let xh = unsafe { std::slice::from_raw_parts_mut(pb.x_host.host_ptr() as *mut u16, n * d) };
        if wave18c().ship {
            // Wave 18C `ship`: `to_f16` and the copy to pinned host memory run on the par stream (otherwise idle during
            // prefill), off the main stream the shared expert GEMMs follow on. The source is `ship16`, which the main
            // stream never writes; each layer's end waits for `ev_x` on the main stream before the next layer's
            // attention half can overwrite `x` (the aux GPUs still wait on the same `ev_x`).
            let s16 = pb.ship16.as_ref().expect("Wave 18C ship: ship16 buffer");
            self.g.bind();
            self.g.par_after_main(pb.ev_ship)?;
            self.g.launch_par(self.k["to_f16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(s16.ptr), Arg::I((n * d) as i32)])?;
            self.g.dtoh_par(xh, s16.ptr)?;
            self.g.record_par(pb.ev_x)
        } else {
            self.g.launch(self.k["to_f16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.act16.ptr), Arg::I((n * d) as i32)])?;
            self.g.dtoh(xh, pb.act16.ptr)?;
            self.g.record(pb.ev_x, false)
        }
    }

    /// expert (li, e)'s raw gate, up and down weights: the arena's copy, else the file's
    fn expert_parts(&self, li: usize, e: usize) -> (&[u8], &[u8], &[u8]) {
        let ex = &self.m.layers[li].experts[e];
        match self.arena.and_then(|a| a.get(li, e)) {
            Some([g, u, dn]) => (g, u, dn),
            None => (ex.gate.bytes(), ex.up.bytes(), ex.down.bytes()),
        }
    }

    /// Copy expert (li, e)'s raw weights into slot `b` of `ring` on `g`'s side stream once the main stream is done with
    /// the slot's previous expert (`ev_free[b]`, recorded after its last use), and record `ev_ready[b]`.
    fn ring_copy(&self, g: &Gpu, ring: &Ring, b: usize, li: usize, e: usize) -> Result<()> {
        let (gb, ub, db) = self.expert_parts(li, e);
        let (base, room) = (ring.buf[b].ptr, ring.buf[b].bytes);
        anyhow::ensure!(gb.len() + ub.len() + db.len() <= room, "expert {e} of layer {li} ({} bytes) does not fit its {room}-byte prefill staging slot", gb.len() + ub.len() + db.len());
        g.bind();
        g.wait(ring.ev_free[b], true)?;
        g.htod_side(base, gb)?;
        g.htod_side(base + gb.len() as u64, ub)?;
        g.htod_side(base + (gb.len() + ub.len()) as u64, db)?;
        g.record(ring.ev_ready[b], true)?;
        ring.tag.borrow_mut()[b] = Some((li, e));
        Ok(())
    }

    /// Expert (li, e) in slot `b` of `ring` for the main stream: copied now unless the slot's latest copy is that expert
    /// (queued ahead by `prefill_prefetch`); the main stream waits for the copy. Returns the expert's (gate, up, down)
    /// device pointers and (gate, down) type ids.
    fn stage_expert(&self, g: &Gpu, ring: &Ring, b: usize, li: usize, e: usize) -> Result<(u64, u64, u64, i32, i32)> {
        if ring.tag.borrow()[b] == Some((li, e)) {
            ring.hits.set(ring.hits.get() + 1);
        } else {
            ring.misses.set(ring.misses.get() + 1);
            self.ring_copy(g, ring, b, li, e)?;
        }
        g.bind();
        g.wait(ring.ev_ready[b], false)?;
        let ex = &self.m.layers[li].experts[e];
        let (gb, ub, _) = self.expert_parts(li, e);
        let (gl, ul) = (gb.len() as u64, ub.len() as u64);
        let base = ring.buf[b].ptr;
        Ok((base, base + gl, base + gl + ul, type_id(ex.gate.ty), type_id(ex.down.ty)))
    }

    /// Queue layer `li`'s first streamed experts before its router has run (the copies then run through its attention
    /// and shared expert, while both PCIe links would otherwise idle). The split is the one `prefill_moe` makes when
    /// every expert gets a token; where the router then disagrees, the slots are copied again as before, so what is
    /// computed, and in what order, is the same either way.
    fn prefill_prefetch(&self, pb: &PrefillBufs, li: usize, n: usize) -> Result<()> {
        if !prefill_prefetch_on() || n < prefetch_min_n() || self.verify_t > 0 || self.skip_experts {
            return Ok(());
        }
        if self.worker.is_some() && prefill_cpu() && n <= prefill_cpu_max_n() {
            return Ok(()); // the CPU takes a share of the experts: the split depends on the router
        }
        let mut plan = self.link_plan(n);
        let mut lists: Vec<Vec<usize>> = vec![vec![]; plan.bw.len()];
        for e in 0..self.m.cfg.n_experts {
            if !self.resident_any(li, e) {
                let j = plan.pick(self.expert_bytes(li, e));
                lists[j].push(e);
            }
        }
        for (j, list) in lists.iter().enumerate() {
            let (g, ring) = if j == 0 {
                (&self.g, &pb.ring)
            } else {
                let a = &self.aux[plan.streamers[j - 1]];
                (&a.g, &a.pre.as_ref().unwrap().ring)
            };
            for (b, &e) in list.iter().take(ring.len()).enumerate() {
                // only from the arena (pinned): a copy from the file's pageable mapping makes the host wait for the side
                // stream, here before the layer's attention is queued, so the main stream could run dry. That slot is
                // copied when the experts are queued, as before.
                if self.arena.and_then(|a| a.get(li, e)).is_none() {
                    continue;
                }
                self.ring_copy(g, ring, b, li, e)?;
                ring.prefetched.set(ring.prefetched.get() + 1);
            }
        }
        self.g.bind();
        Ok(())
    }

    /// DSX_PREFILL_OPT: `prefill_prefetch`'s copies, queued once the layer's split is known instead of before its router ran: the
    /// first streamed experts of each GPU's queue (`main`, `aux[i]`: the spans `prefill_moe` queues, in its order), each into the slot
    /// `queue_expert` will take it from, ahead of the CPU job's x download, the shared expert and the aux GPUs' setup that the links
    /// waited for (the expert loop starts behind them). Only from the arena (pinned memory, as in `prefill_prefetch`). A slot that
    /// already holds its expert is left, and `stage_expert` finds each of these in place, so what is computed and in what order is unchanged.
    fn prefill_kick(&self, pb: &PrefillBufs, li: usize, main: &[(usize, usize, usize)], aux: &[Vec<(usize, usize, usize)>], slots: Option<&[usize]>) -> Result<()> {
        let kick = |g: &Gpu, ring: &Ring, store: Option<&crate::experts::GpuExperts>, spans: &[(usize, usize, usize)]| -> Result<()> {
            let streamed = spans.iter().map(|s| s.0).filter(|&e| store.and_then(|s| s.slot_ptrs(li, e)).is_none());
            let list: Vec<(usize, usize)> = match slots {
                Some(s) => streamed.filter(|&e| s[e] < ring.len()).map(|e| (s[e], e)).collect(),
                None => streamed.take(ring.len()).enumerate().collect(),
            };
            for (b, e) in list {
                if self.arena.and_then(|a| a.get(li, e)).is_none() || ring.tag.borrow()[b] == Some((li, e)) {
                    continue;
                }
                self.ring_copy(g, ring, b, li, e)?;
                ring.kicked.set(ring.kicked.get() + 1);
            }
            Ok(())
        };
        kick(&self.g, &pb.ring, self.exp0.as_ref(), main)?;
        for (a, spans) in self.aux.iter().zip(aux) {
            if let (Some(gp), false) = (a.pre.as_ref(), spans.is_empty()) {
                kick(&a.g, &gp.ring, Some(&a.exp), spans)?;
            }
        }
        self.g.bind();
        Ok(())
    }

    /// true when some GPU's store holds expert (li, e): it is not streamed
    fn resident_any(&self, li: usize, e: usize) -> bool {
        self.exp0.as_ref().is_some_and(|s| s.has(li, e)) || self.aux.iter().any(|a| a.pre.is_some() && !self.skip_experts && a.exp.has(li, e))
    }

    /// bytes of expert (li, e) as the file holds them (what a link carries when it is streamed)
    fn expert_bytes(&self, li: usize, e: usize) -> f64 {
        let ex = &self.m.layers[li].experts[e];
        (ex.gate.bytes().len() + ex.up.bytes().len() + ex.down.bytes().len()) as f64
    }

    /// The links the streamed experts of a layer of `n` rows are shared over: the main GPU's, and each streaming aux
    /// GPU's, each to start with the f16 x it receives and the f32 sum it sends back. Link speeds count in quarters of
    /// the main GPU's, so run-to-run noise in the startup measurement does not move experts between GPUs (which changes
    /// the order of the f32 sums, and so the output in the last bits)
    fn link_plan(&self, n: usize) -> LinkPlan {
        let d = self.m.cfg.dim;
        let streamers: Vec<usize> = (0..self.aux.len()).filter(|&i| !self.skip_experts && self.aux[i].pre.as_ref().is_some_and(|p| !p.ring.is_empty())).collect();
        let rel = |gbs: f64| ((gbs / self.main_gbs * 4.0).round() / 4.0).max(0.25);
        let aux_rels: Vec<f64> = streamers.iter().map(|&i| rel(self.aux[i].pre.as_ref().unwrap().link_gbs)).collect();
        let symmetric_aux = !aux_rels.is_empty() && aux_rels.iter().all(|&r| r >= 0.75);
        let bw: Vec<f64> = std::iter::once(stream_main_weight(symmetric_aux)).chain(aux_rels).collect();
        // the aux GPU's f16 x receive before its experts (2 bytes per row element), and (pre-19C) its f32 sum
        // return, which in fact runs in the tail beside the main GPU's inbound copy rather than in this phase
        let aux_head = if wave19c().linkfix { 2 } else { 6 };
        let queued = bw.iter().enumerate().map(|(j, b)| if j == 0 { 0.0 } else { (n * d * aux_head) as f64 / b }).collect();
        LinkPlan { bw, queued, streamers }
    }

    /// Prepare the aux GPUs for this layer's experts: x (shipped by prefill_ship_x), the token rows and weights, a
    /// zeroed sum. Returns one queue per aux GPU with work (`spans[i]`: its resident experts, then the streamed ones it
    /// was given, so the first copies overlap the resident experts' compute).
    fn prefill_aux_begin<'a>(&'a self, pb: &PrefillBufs, li: usize, n: usize, spans: &[Vec<(usize, usize, usize)>], all_rows: &[i32], all_w: &[f32], slots: Option<&'a [usize]>) -> Result<Vec<(usize, ExpQueue<'a>, Vec<(usize, usize, usize)>)>> {
        let d = self.m.cfg.dim;
        // the aux GPUs' streams wait for the x copy (an event), not the host and not the rest of GPU0's queue: a full
        // sync here stalled every layer behind the shared expert while no weights were copying, and the host waiting
        // for the event held back the copies it would have queued meanwhile (DSX_PREFILL_ASYNC_AUX=0: the host waits)
        if !async_aux() {
            self.g.event_sync(pb.ev_x)?;
        }
        let xh = unsafe { std::slice::from_raw_parts(pb.x_host.host_ptr() as *const u16, n * d) };
        let nr = all_rows.len();
        let mut qs = vec![];
        for (i, (a, spans)) in self.aux.iter().zip(spans).enumerate() {
            if spans.is_empty() {
                continue;
            }
            let (g1, gp, s1) = (&a.g, a.pre.as_ref().unwrap(), &a.exp);
            // token rows and weights through pinned memory, so the uploads queue without a host sync (the previous
            // layer's copies are done: this GPU's stream finished before the sum this GPU's last layer sent back, which
            // this GPU's stream waited for before the router's download that precedes this call)
            let (rows_h, w_h) = unsafe {
                let p = gp.idx_host.host_ptr();
                std::ptr::copy_nonoverlapping(all_rows.as_ptr() as *const u8, p, nr * 4);
                std::ptr::copy_nonoverlapping(all_w.as_ptr() as *const u8, p.add(nr * 4), nr * 4);
                (std::slice::from_raw_parts(p as *const i32, nr), std::slice::from_raw_parts(p.add(nr * 4) as *const f32, nr))
            };
            if async_aux() {
                g1.bind();
                g1.wait(pb.ev_x, false)?;
            }
            g1.htod(gp.x16.ptr, xh)?;
            g1.htod(gp.rows.ptr, rows_h)?;
            g1.htod(gp.wrow.ptr, w_h)?;
            g1.memset(gp.out.ptr, n * d * 4)?;
            let (list, streamed): (Vec<_>, Vec<_>) = spans.iter().copied().partition(|s| s1.slot_ptrs(li, s.0).is_some());
            anyhow::ensure!(streamed.is_empty() || !gp.ring.is_empty(), "streamed experts given to an aux GPU without staging buffers");
            let list = if wave19c().auxilv { interleave_aux_spans(list, streamed) } else { let mut l = list; l.extend(streamed); l };
            let q = ExpQueue { g: g1, k: &gp.k, gather: "gather_h", x: gp.x16.ptr, rows: gp.rows.ptr, wrow: gp.wrow.ptr, gx16: gp.gx16.ptr, tx16: gp.tx16.ptr, gg: gp.gg.ptr, gu: gp.gu.ptr, h16: gp.h16.ptr, go: gp.go.ptr, w16: gp.w16.ptr, out: gp.out.ptr, store: Some(s1), ring: &gp.ring, nstaged: 0, slots };
            qs.push((i, q, list));
        }
        self.g.bind();
        Ok(qs)
    }

    /// Enqueue one routed expert on `q`'s GPU over its `nt` token rows starting at `off`: weights from the GPU's
    /// store, else staged from the arena; the weighted output is added into q.out.
    fn queue_expert(&self, q: &mut ExpQueue, li: usize, e: usize, off: usize, nt: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let rot = c.expert_rot[li];
        let g = q.g;
        let rows_p = q.rows + (off * 4) as u64;
        let w_p = q.wrow + (off * 4) as u64;
        g.launch(q.k[q.gather], ((d as u32).div_ceil(256), nt as u32, 1), 256, 0, &[Arg::P(q.x), Arg::P(rows_p), Arg::P(q.gx16), Arg::I(d as i32)])?;
        if rot {
            // rotated experts store W.R: rotate the activations (R x, R h), not the weights
            g.launch(q.k["fwht_rows_f16"], ((d / 128) as u32, nt as u32, 1), 128, 0, &[Arg::P(q.gx16), Arg::I(d as i32)])?;
        }
        // expert weights on the device: the GPU's store, else copied on its side stream into one of the staging
        // buffers while the main stream computes the previous experts
        let mut staged = None;
        let t_stage = std::time::Instant::now();
        let (gp, up, dp, gt, dt) = match q.store.and_then(|s| s.slot_ptrs(li, e)) {
            Some(p) => p,
            None => {
                let b = match q.slots {
                    Some(s) => s[e] % q.ring.len(),
                    None => {
                        let b = q.nstaged % q.ring.len();
                        q.nstaged += 1;
                        b
                    }
                };
                staged = Some(b);
                self.stage_expert(g, q.ring, b, li, e)?
            }
        };
        W19C_STAGE_NS.fetch_add(t_stage.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t_gemm = std::time::Instant::now();
        let fused_post = is_t16(gt) && t16_fused_post_gu();
        for (wp, yp) in [(gp, q.gg), (up, q.gu)] {
            if is_t16(gt) {
                t16_linear(g, q.k, gt, wp, q.gx16, q.tx16, q.w16, yp, nt, d, inter, !fused_post)?;
                continue;
            }
            q.gemm(gt, wp, q.gx16, yp, nt, d, inter)?;
        }
        if fused_post {
            let ty = if gt >= 2000 { gt - 2000 } else { gt };
            let k2 = crate::t16::k2(GType::from_id(ty as u32)?).unwrap();
            let scale = crate::t16::trellis_bytes(k2, d, inter) as u64 + 2 * d as u64;
            g.launch(q.k["t16_post_gu_warp"], (((inter / 128 * nt) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(q.gg), Arg::P(q.gu), Arg::P(gp + scale), Arg::P(up + scale), Arg::P(w_p), Arg::P(q.h16), Arg::I(inter as i32), Arg::I(nt as i32), Arg::F(t16_gain(inter < d, k2)), Arg::F(c.swiglu_limit)])?;
        } else {
        g.launch(q.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), nt as u32, 1), 256, 0, &[Arg::P(q.gg), Arg::P(q.gu), Arg::P(w_p), Arg::P(q.h16), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        }
        if rot {
            g.launch(q.k["fwht_rows_f16"], ((inter / 128) as u32, nt as u32, 1), 128, 0, &[Arg::P(q.h16), Arg::I(inter as i32)])?;
        }
        if is_t16(dt) {
            t16_linear(g, q.k, dt, dp, q.h16, q.h16, q.w16, q.go, nt, inter, d, true)?;
        } else {
            q.gemm(dt, dp, q.h16, q.go, nt, inter, d)?;
        }
        W19C_GEMM_NS.fetch_add(t_gemm.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        if let Some(rel) = noise_rel(li) {
            g.launch(q.k["add_noise_rows"], (nt as u32, 1, 1), 256, 0, &[Arg::P(q.go), Arg::I(d as i32), Arg::F(rel), Arg::I((li * 1000 + e + 1) as i32)])?;
        }
        g.launch(q.k["scatter_add"], ((d as u32).div_ceil(256), nt as u32, 1), 256, 0, &[Arg::P(q.go), Arg::P(rows_p), Arg::P(q.out), Arg::I(d as i32)])?;
        if let Some(b) = staged {
            // the slot is free for the side stream's next copy into it once everything queued above has run
            g.record(q.ring.ev_free[b], false)?;
        }
        Ok(())
    }

    /// y[n][w.rows] = x[n][w.cols] . W^T through f16 tensor cores (W dequantized into pb.w16 first)
    /// upload `src` to `dst` in stream order without blocking the host: copied into the pass's pinned staging first
    /// (blocking upload when the staging is full)
    fn up<T: Copy>(&self, pb: &PrefillBufs, dst: u64, src: &[T]) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        let off = pb.stage_off.get();
        if off + bytes > pb.stage.bytes {
            return self.g.htod_sync(dst, src);
        }
        let host = unsafe {
            let p = pb.stage.host_ptr().add(off);
            std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, p, bytes);
            std::slice::from_raw_parts(p as *const T, src.len())
        };
        pb.stage_off.set((off + bytes).div_ceil(256) * 256);
        self.g.htod(dst, host)
    }

    fn gemm(&self, pb: &PrefillBufs, w: &DMat, x: u64, y: u64, n: usize) -> Result<()> {
        if n <= crate::handoff::MAXT {
            // a few rows (verify passes, tiny chunks): decode's GEMV with n columns reads the weight once, no f16 copy
            return self.gemv_t(w, x, y, n);
        }
        if w.q6.is_some() {
            return self.gemm_q6(pb, w, 0, w.rows, w.cols, x, w.cols, y, w.rows, n);
        }
        let (wp, sp, id) = w.ptrs(0);
        self.gemm_raw(pb, id, wp, sp, w.rows, w.cols, w.act_fp8, x, y, n)
    }

    /// `gemm` for the dense matrices the batched decode step runs as one fused Q6 GEMM (q_a, q_b, kv, o_b): a verify pass of a few rows
    /// takes the same GEMM (`gemv_t_step`, from `q6k_min_m` rows). The compressor, indexer and Engram matrices stay on `gemm`, as does
    /// everything in a tiny prefill chunk, which is not a verify pass
    fn gemm_d(&self, pb: &PrefillBufs, w: &DMat, x: u64, y: u64, n: usize) -> Result<()> {
        if n <= crate::handoff::MAXT {
            return self.gemv_t_step(w, x, y, n, false);
        }
        self.gemm(pb, w, x, y, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_raw(&self, pb: &PrefillBufs, ty: i32, wp: u64, sp: u64, rows: usize, cols: usize, act_fp8: bool, x: u64, y: u64, n: usize) -> Result<()> {
        let g = &self.g;
        let nx = n * cols;
        let mut xin = x;
        if act_fp8 {
            g.launch(self.k["fake_fp8_copy"], ((nx as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.tmp_ptr()), Arg::I(nx as i32)])?;
            xin = pb.tmp_ptr();
        }
        g.launch(self.k["to_f16"], ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(xin), Arg::P(pb.act16.ptr), Arg::I(nx as i32)])?;
        g.launch(dq_kernel(&self.k, ty, cols), dq_grid(ty, rows, cols), 256, 0, &[Arg::I(ty), Arg::P(wp), Arg::P(sp), Arg::P(pb.w16.ptr), Arg::I(rows as i32), Arg::I(cols as i32)])?;
        g.gemm_f16(pb.act16.ptr, pb.w16.ptr, y, n, cols, rows, rows)
    }

    pub(super) fn hc_mixes_rows(&self, fnw: &(DMat, Buf, Buf), h: u64, out: u64, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        // tiled: 4 rows x 4 tokens per block, the same dots as hc_dots
        self.g.launch(self.k["hc_dots_t"], (6, (n as u32).div_ceil(4), 1), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(h), Arg::P(out), Arg::I((c.hc * c.dim) as i32), Arg::F(c.eps), Arg::I(n as i32)])?;
        self.g.launch(self.k["hc_finish_w"], ((n as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(out), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::I(n as i32)])
    }

    pub(super) fn rms_rows(&self, x: u64, w: &Buf, out: u64, n: usize, rows: usize, round: bool) -> Result<()> {
        self.g.launch(self.k["rmsnorm"], (rows as u32, 1, 1), 1024, 0, &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(self.m.cfg.eps), Arg::I(round as i32)])
    }

    pub(super) fn rope_rows(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: u64, rows: usize, inverse: bool) -> Result<()> {
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(self.k["rope_pos"], (rows as u32, 1, 1), 256, 0, &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(self.m.cfg.rope_dim as i32), Arg::I((heads * hd) as i32), Arg::P(pos), Arg::I(inverse as i32)])
    }

    /// Prefill `tokens` at positions self.pos.. ; `last` = this chunk ends the prompt (run the decoder tail and
    /// return the logits of the final token).
    pub fn prefill_chunk(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool) -> Result<Option<Vec<f32>>> {
        Ok(self.prefill_pass(pb, tokens, last, false)?.map(|mut v| v.pop().unwrap()))
    }

    /// Feed up to 8 tokens in one pass (speculative-decoding verify) and return the logits after each of them.
    /// Attention runs batched as in prefill; the experts go through the decode handoff (main GPU / aux GPUs / CPU).
    pub fn verify(&mut self, pb: &PrefillBufs, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        anyhow::ensure!(!tokens.is_empty() && tokens.len() <= crate::handoff::MAXT && self.worker.is_some(), "verify: 1..=8 tokens, handoff path");
        self.enqueue_aux(tokens.len())?;
        // set only once nothing before the pass can fail, so an error leaves no stale verify flag (it now routes the Q6 GEMVs)
        self.verify_t = tokens.len();
        self.g.bind();
        let r = self.prefill_pass(pb, tokens, true, true);
        self.verify_t = 0;
        self.seq_base += self.n_visits() as u32;
        Ok(r?.unwrap())
    }

    pub(super) fn prefill_pass(&mut self, pb: &PrefillBufs, tokens: &[u32], last: bool, all_logits: bool) -> Result<Option<Vec<Vec<f32>>>> {
        // the final chunk of a prompt holds the decoder cone (every earlier chunk skips the decoder half), so a chunk
        // size below it cannot prefill a longer prompt: say so up front, before any state moves
        anyhow::ensure!(
            tokens.len() <= pb.tmax,
            "a prefill chunk of {} tokens does not fit the prefill buffers ({} tokens, --chunk); a prompt longer than the chunk ends in a chunk of the {}-token decoder cone, so use --chunk >= {} (or a prompt of at most --chunk tokens)",
            tokens.len(),
            pb.tmax,
            self.cone(),
            self.cone()
        );
        self.mark_tp2_kv_dirty();
        // tiering: prefill is busy time (no page-cache warming or SSD copies beside it)
        if let Some(t) = self.tier {
            t.note_busy();
        }
        self.adapt_flush()?;
        if pb.stage_off.get() > 0 {
            // the previous pass's staged uploads may still be in flight
            self.g.sync()?;
            pb.stage_off.set(0);
        }
        let m = self.m;
        let c = &m.cfg;
        let (d, hc, nh, w) = (c.dim, c.hc, c.n_heads, c.window);
        let tn = tokens.len();
        let p0 = self.pos;
        let g = &self.g;
        g.bind();
        // ---- per-chunk host tables: positions, window rows (ring slot or W + chunk row)
        let posv: Vec<i32> = (0..tn).map(|t| (p0 + t) as i32).collect();
        if pb.o2().is_some() {
            self.up(pb, pb.pos.ptr, &posv)?;
        } else {
            g.htod_sync(pb.pos.ptr, &posv)?;
        }
        let mut widx = vec![-1i32; tn * w];
        for t in 0..tn {
            let p = p0 + t;
            for i in 0..w {
                let q = p as i64 - (w as i64 - 1) + i as i64;
                if q < 0 {
                    continue;
                }
                let q = q as usize;
                widx[t * w + i] = if q >= p0 { (w + q - p0) as i32 } else { (q % w) as i32 };
            }
        }
        if pb.o2().is_some() {
            self.up(pb, pb.winidx.ptr, &widx)?;
        } else {
            g.htod_sync(pb.winidx.ptr, &widx)?;
        }
        // ---- image rows of this chunk (chunk-local ranges), embedding + engram history
        self.img_rows.clear();
        for (start, rows) in &self.images {
            let (lo, hi) = (*start.max(&p0), (start + rows.len() / d).min(p0 + tn));
            if lo < hi {
                self.img_rows.push((lo - p0, hi - p0));
            }
        }
        let in_img = |t: usize| self.img_rows.iter().any(|&(lo, hi)| t >= lo && t < hi);
        for (t, &tk) in tokens.iter().enumerate() {
            // image positions take no part in an n-gram (model.py: DEAD)
            self.engram_hist.push(if in_img(t) { -1 } else { c.engram_token_map[tk as usize] as i64 });
        }
        // Engram rows depend only on the tokens: gather every Engram layer's rows for the chunk on a helper thread
        // (layer 1's first), while the GPUs run the layers before them (DSX_ENGRAM_PREFETCH=0: inline, per layer). The
        // thread starts before the embeddings are built and uploaded (~0.1 s of host work at 4K tokens that the first
        // Engram layer would otherwise wait on top of)
        let prefetch = m.engram.is_some() && !c.engram_layers.is_empty() && std::env::var("DSX_ENGRAM_PREFETCH").map_or(true, |v| v != "0");
        let hist = if prefetch { self.engram_hist.clone() } else { vec![] };
        std::thread::scope(|sc| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::channel();
            if prefetch {
                let hist = &hist;
                sc.spawn(move || {
                    for eidx in 0..c.engram_layers.len() {
                        if tx.send(engram_gather(m, hist, tn, eidx)).is_err() {
                            break;
                        }
                    }
                });
            }
            let mut e = vec![0f32; d];
            if let Some(o2) = pb.o2() {
                let hbuf = unsafe { std::slice::from_raw_parts_mut(o2.h_host.host_ptr() as *mut f32, tn * hc * d) };
                for (t, &tk) in tokens.iter().enumerate() {
                    let p = p0 + t;
                    match self.images.iter().find(|(s, r)| p >= *s && p < s + r.len() / d) {
                        Some((s, r)) => e.copy_from_slice(&r[(p - s) * d..(p - s + 1) * d]),
                        None => m.embed.dequant(tk as usize, &mut e),
                    }
                    for k in 0..hc {
                        hbuf[(t * hc + k) * d..(t * hc + k + 1) * d].copy_from_slice(&e);
                    }
                }
                self.g.htod(pb.h.ptr, &hbuf[..tn * hc * d])?;
            } else {
                let mut hbuf = vec![0f32; tn * hc * d];
                for (t, &tk) in tokens.iter().enumerate() {
                    let p = p0 + t;
                    match self.images.iter().find(|(s, r)| p >= *s && p < s + r.len() / d) {
                        Some((s, r)) => e.copy_from_slice(&r[(p - s) * d..(p - s + 1) * d]),
                        None => m.embed.dequant(tk as usize, &mut e),
                    }
                    for k in 0..hc {
                        hbuf[(t * hc + k) * d..(t * hc + k + 1) * d].copy_from_slice(&e);
                    }
                }
                self.g.htod_sync(pb.h.ptr, &hbuf)?;
            }
            let mut pre = vec![0f32; tn * 24];
            for t in 0..tn {
                pre[t * 24] = 1.0;
            }
            if pb.o2().is_some() {
                self.up(pb, pb.mix_f.ptr, &pre)?;
            } else {
                self.g.htod_sync(pb.mix_f.ptr, &pre)?;
            }
            self.prefill_layers(pb, tn, p0, last, all_logits, prefetch.then_some(&rx))
        })?;
        // a copy queued ahead of a layer that then did not use it (a GPU with fewer streamed experts than slots) must not
        // outlive the pass: the arena may move experts once prefill is idle, and the main streams' waits never cover it
        self.g.side_sync()?;
        for a in &self.aux {
            if a.pre.as_ref().is_some_and(|p| !p.ring.is_empty()) {
                a.g.side_sync()?;
            }
        }
        self.g.bind();
        if self.prof.is_some() {
            self.ring_stats(pb);
        }
        let _ = nh;
        self.pos += tn;
        if !last {
            self.g.sync()?;
            return Ok(None);
        }
        let _ = all_logits;
        // logits of the final token (or of every token for a verify pass)
        let rows: Vec<usize> = if all_logits { (0..tn).collect() } else { vec![tn - 1] };
        for &t in &rows {
            let off = |base: u64, width: usize| base + (t * width * 4) as u64;
            self.g.launch(self.k["hc_pre"], (1, 1, 1), 256, 0, &[Arg::P(off(pb.h.ptr, hc * d)), Arg::P(off(pb.mix_f.ptr, 24)), Arg::I(0), Arg::P(off(pb.x.ptr, d)), Arg::I(d as i32)])?;
            self.rms_rows(off(pb.x.ptr, d), &self.out_norm, off(pb.x.ptr, d), d, 1, false)?;
        }
        if rows.len() > 1 && rows.len() <= crate::handoff::MAXT {
            // every row of a verify pass (rows 0..tn, contiguous): one pass over the head
            self.gemv_t_step(&self.head, pb.x.ptr, pb.logits.ptr, rows.len(), false)?;
            let all: Vec<f32> = self.g.download(pb.logits.ptr, rows.len() * c.vocab)?;
            return Ok(Some(all.chunks(c.vocab).map(|r| r.to_vec()).collect()));
        }
        let mut out = vec![];
        for t in rows {
            self.gemv(&self.head, pb.x.ptr + (t * d * 4) as u64, pb.logits.ptr)?;
            out.push(self.g.download(pb.logits.ptr, c.vocab)?);
        }
        Ok(Some(out))
    }

    /// DSX_PROF: how the staging rings did this pass (experts queued ahead of the router, found in place when wanted,
    /// queued late), and which GEMM path each GPU's expert matrices took (fused HMMA per tile, or dequant + cuBLAS)
    fn ring_stats(&self, pb: &PrefillBufs) {
        let line = |name: String, r: &Ring| {
            let (p, k, h, m) = (r.prefetched.take(), r.kicked.take(), r.hits.take(), r.misses.take());
            if p + h + m > 0 {
                eprintln!("prefill ring {name}: {} slots, {p} experts queued ahead of the router, {k} right after its split, {h} in place when wanted, {m} queued late", r.len());
            }
            let t = [r.gemm_hmma[0].take(), r.gemm_hmma[1].take(), r.gemm_hmma[2].take()];
            let (big, other) = (r.gemm_big_m.take(), r.gemm_other.take());
            if t.iter().sum::<usize>() + big + other > 0 {
                eprintln!(
                    "prefill expert GEMMs {name}: {} fused HMMA (t16 {}, t32 {}, t64 {}), {big} dequant + cuBLAS with more than {} tokens, {other} dequant + cuBLAS otherwise",
                    t.iter().sum::<usize>(),
                    t[0],
                    t[1],
                    t[2],
                    prefill_hmma_max_m()
                );
            }
        };
        line("GPU0".into(), &pb.ring);
        for (i, a) in self.aux.iter().enumerate() {
            if let Some(p) = a.pre.as_ref() {
                line(format!("aux {i}"), &p.ring);
            }
        }
    }

    /// The layers of one prefill chunk; `rx` delivers the prefetched Engram rows (`engram_gather`) in layer order.
    fn prefill_layers(&mut self, pb: &PrefillBufs, tn: usize, p0: usize, last: bool, all_logits: bool, rx: Option<&std::sync::mpsc::Receiver<Result<EngramRows>>>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, hc, w) = (c.dim, c.hc, c.window);
        // decoder visit V recomputes the last (visits - V) * W tokens: exactly the cone the final token and the
        // decode windows depend on (each visit's window reaches one window further back than the next one's; with the
        // loop adapter the core layers are visited once per pass)
        let nv = self.n_visits();
        let rows_at = |vi: usize, li: usize| if li <= c.cand_layer || all_logits { tn } else { tn.min((nv - vi) * w) };
        for vi in 0..nv {
            let (li, pass) = self.visit(vi);
            let enc = li <= c.cand_layer; // layers 0..=20 see every token
            if !enc && !last {
                break;
            }
            // eval (logits at every position) needs the decoder on every row
            let n = rows_at(vi, li);
            let r0 = tn - n;
            self.cur_visit = vi;
            self.cur_pass = pass;
            self.cur_lora = self.lp.as_ref().and_then(|g| g.lora(li, pass));
            if let Some(p) = self.lp.as_ref().and_then(|g| g.enters(vi)) {
                let na = self.lp.as_ref().unwrap().na;
                anyhow::ensure!(n <= na, "loop: pass {p} needs {n} rows, the anchor kept {na}");
                self.loop_enter(p, pb.h.ptr + (r0 * hc * d * 4) as u64, pb.mix_f.ptr + (r0 * 24 * 4) as u64, n, na - n)?;
                if p + 1 == self.lp.as_ref().unwrap().lp.passes {
                    self.lp.as_mut().unwrap().np = n;
                }
            }
            // this layer's first streamed experts start copying now, under its Engram wait, attention and shared expert
            self.prefill_prefetch(pb, li, n)?;
            if let Some(eidx) = c.engram_layers.iter().position(|&x| x == li) {
                let tq = std::time::Instant::now();
                // image rows pass through untouched (model.py: the gate is shut on image tokens)
                let row = hc * d * 4;
                let saved: Vec<(usize, usize, crate::gpu::Buf)> = self
                    .img_rows
                    .iter()
                    .map(|&(lo, hi)| -> Result<_> {
                        let b = self.g.alloc((hi - lo) * row)?;
                        self.g.dtod(b.ptr, pb.h.ptr + (lo * row) as u64, (hi - lo) * row)?;
                        Ok((lo, hi, b))
                    })
                    .collect::<Result<_>>()?;
                self.prefill_engram(pb, li, eidx, tn, p0, rx)?;
                for (lo, hi, b) in &saved {
                    self.g.dtod(pb.h.ptr + (lo * row) as u64, b.ptr, (hi - lo) * row)?;
                }
                if !saved.is_empty() {
                    self.g.sync()?;
                }
                if self.prof.is_some() {
                    self.g.sync()?;
                    *self.prof.as_mut().unwrap().entry("prefill engram").or_default() += tq.elapsed().as_secs_f64();
                }
            }
            if let (true, Some(k), Some(b)) = (self.verify_t > 0, self.hid_layers.iter().position(|&x| x == li), self.hid_buf.as_ref()) {
                // DSpark: a verify pass's residuals at a target layer, row t per token (as `step` does for one)
                let row = hc * d * 4;
                self.g.dtod(b.ptr + (k * crate::handoff::MAXT * row) as u64, pb.h.ptr, tn * row)?;
            }
            if let (true, Some(k), Some(b)) = (self.verify_t == 0 && last, self.hid_layers.iter().position(|&x| x == li), self.hid_pre.as_ref()) {
                // DSpark: a prompt chunk's last <= window rows at a target layer (the cone always computes them)
                let row = hc * d * 4;
                let first = tn.saturating_sub(w).max(r0);
                self.g.dtod(b.ptr + (k * w * row) as u64, pb.h.ptr + (first * row) as u64, (tn - first) * row)?;
                self.hid_pre_span = (p0 + first, tn - first);
            }
            let hrow = |base: u64, width: usize| base + (r0 * width * 4) as u64;
            // attention half
            let l = &self.layers[li];
            self.hc_mixes_rows(&l.hc_attn, hrow(pb.h.ptr, hc * d), hrow(pb.mix_a.ptr, 24), n)?;
            self.g.launch(self.k["hc_pre"], (n as u32, 1, 1), 256, 0, &[Arg::P(hrow(pb.h.ptr, hc * d)), Arg::P(hrow(pb.mix_f.ptr, 24)), Arg::I(0), Arg::P(hrow(pb.x.ptr, d)), Arg::I(d as i32)])?;
            self.rms_rows(hrow(pb.x.ptr, d), &l.attn_norm, hrow(pb.x.ptr, d), d, n, true)?;
            let tq = std::time::Instant::now();
            self.loop_swap_ring(li, pass);
            let r = self.prefill_attention(pb, li, r0, n, tn, p0 + r0, false);
            self.loop_swap_ring(li, pass);
            r?;
            if self.prof.is_some() {
                self.g.sync()?;
                *self.prof.as_mut().unwrap().entry("prefill attention+indexer").or_default() += tq.elapsed().as_secs_f64();
            }
            self.g.launch(self.k["hc_post"], (n as u32, 1, 1), 256, 0, &[Arg::P(hrow(pb.h.ptr, hc * d)), Arg::P(hrow(pb.a.ptr, d)), Arg::P(hrow(pb.mix_a.ptr, 24)), Arg::I(d as i32)])?;
            // ffn half
            let l = &self.layers[li];
            self.g.launch(self.k["hc_pre"], (n as u32, 1, 1), 256, 0, &[Arg::P(hrow(pb.h.ptr, hc * d)), Arg::P(hrow(pb.mix_a.ptr, 24)), Arg::I(0), Arg::P(hrow(pb.x.ptr, d)), Arg::I(d as i32)])?;
            self.hc_mixes_rows(&l.hc_ffn, hrow(pb.h.ptr, hc * d), hrow(pb.mix_f.ptr, 24), n)?;
            self.rms_rows(hrow(pb.x.ptr, d), &l.ffn_norm, hrow(pb.x.ptr, d), d, n, true)?;
            let tq = std::time::Instant::now();
            self.prefill_moe(pb, li, r0, n)?;
            if self.prof.is_some() {
                self.g.sync()?;
                *self.prof.as_mut().unwrap().entry("prefill moe").or_default() += tq.elapsed().as_secs_f64();
            }
            self.g.launch(self.k["hc_post"], (n as u32, 1, 1), 256, 0, &[Arg::P(hrow(pb.h.ptr, hc * d)), Arg::P(hrow(pb.a.ptr, d)), Arg::P(hrow(pb.mix_f.ptr, 24)), Arg::I(d as i32)])?;
            if wave18c().ship {
                // Wave 18C `ship`: the par-stream shipment read this layer's `x`; finish it before the next layer's
                // attention half (or the final logits' row) overwrites `x`
                self.g.bind();
                self.g.wait(pb.ev_x, false)?;
            }
            if let Some(g) = self.lp.as_ref() {
                if vi == g.anchor_visit() && last {
                    // the rows the first later pass enters with (later passes use fewer)
                    let v1 = g.first_entry_visit();
                    let na = rows_at(v1, g.visits[v1].0);
                    anyhow::ensure!(na <= g.rows, "loop: {na} rows past the anchor buffer ({}); a shorter evaluation or prefill chunk fits", g.rows);
                    self.loop_anchor(pb.h.ptr + ((tn - na) * hc * d * 4) as u64, pb.mix_f.ptr + ((tn - na) * 24 * 4) as u64, na)?;
                    self.lp.as_mut().unwrap().na = na;
                } else if g.pass_end(vi) == Some(g.lp.passes - 1) && g.lp.cd_omega != 0.0 {
                    let np = g.np;
                    self.loop_cd(hrow(pb.h.ptr, hc * d), n, np - n)?;
                }
            }
        }
        (self.cur_visit, self.cur_pass, self.cur_lora) = (0, 0, None);
        Ok(())
    }

    fn prefill_engram(&mut self, pb: &PrefillBufs, li: usize, eidx: usize, tn: usize, p0: usize, rx: Option<&std::sync::mpsc::Receiver<Result<EngramRows>>>) -> Result<()> {
        let c = &self.m.cfg;
        let t_w = std::time::Instant::now();
        let r = match rx {
            Some(rx) => rx.recv().map_err(|_| anyhow::anyhow!("engram prefetch thread ended early"))??,
            None => engram_gather(self.m, &self.engram_hist, tn, eidx)?,
        };
        anyhow::ensure!(r.eidx == eidx, "engram rows for layer index {} arrived for {eidx}", r.eidx);
        let ebuf = r.rows;
        if std::env::var_os("DSX_PROF").is_some() {
            eprintln!("engram L{li}: {} rows, {} distinct, hash {:.0} ms, gather {:.0} ms, waited {:.0} ms", r.n, r.distinct, r.hash_s * 1e3, r.gather_s * 1e3, t_w.elapsed().as_secs_f64() * 1e3);
        }
        let _ = p0;
        if self.eng_gpu1.as_ref().is_some_and(|eg| eg.has_layer(eidx)) {
            // Wave 18E: this projection lives on the aux GPU. Up to MAXT rows take the decode GEMV path on its eng
            // stream; larger chunks stay on the main GPU's cuBLAS path (bit-exact), its f16 weights dequantized from
            // the pinned raw Q8_0 blocks. Either way the result lands in `pb.tmp_ptr()` in stream order.
            let sel = self.engram_gemv_sel();
            let eg = self.eng_gpu1.as_mut().unwrap();
            let g1 = &self.aux[0].g;
            if tn <= crate::handoff::MAXT {
                let src = eg.stage_input(eidx, &ebuf)?;
                let seq = eg.enqueue_decode(g1, eidx, src, tn, &sel)?;
                eg.consume_to_gpu0(&self.g, eidx, seq, pb.tmp_ptr(), tn)?;
            } else {
                // The main GPU's cuBLAS path (`gemm_raw`): to_f16 of x, the Q8_0 weights dequantized to f16 in
                // `pb.w16` (from the pinned raw blocks, since the GPU0 copy is not kept), then the same `gemm_f16`
                // call over the whole matrix. A chunked GEMM on GPU1 changes cuBLAS's reduction order.
                let input = pb.attn_out();
                self.g.htod_sync(input, &ebuf)?;
                let wm = self.m.layers[li].engram_kv.as_ref().unwrap();
                let nx = tn * wm.cols;
                self.g.launch(self.k["to_f16"], ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(input), Arg::P(pb.act16.ptr), Arg::I(nx as i32)])?;
                eg.dequant_raw_to_f16(&self.g, self.k["dequant_f16"], eidx, pb.w16.ptr, wm.rows, wm.cols)?;
                self.g.gemm_f16(pb.act16.ptr, pb.w16.ptr, pb.tmp_ptr(), tn, wm.cols, wm.rows, wm.rows)?;
            }
        } else {
            // Tiny GEMVs read their f32 source directly; unlike GEMM they do not pack it
            // before writing the destination. Keep Engram input separate from shared Q/tmp.
            let input = if pb.tmp.is_none() && tn <= crate::handoff::MAXT { pb.w16.ptr } else { pb.attn_out() };
            self.g.htod_sync(input, &ebuf)?;
            let l = &self.layers[li];
            let kvw = l.engram_kv.as_ref().unwrap();
            self.gemm(pb, kvw, input, pb.tmp_ptr(), tn)?;
        }
        let l = &self.layers[li];
        self.g.launch(self.k["engram_gate_t"], (c.hc as u32, tn as u32, 1), 1024, 0, &[Arg::P(pb.h.ptr), Arg::P(pb.tmp_ptr()), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)])
    }

    /// The projections of one layer's attention that act on each row alone and come before the attention proper, for rows
    /// `r0..r0 + n` of the flat row buffers (`x`, `pos`): Q (`q_a`, its norm, and unless the scratch shares Q's buffer `q_b` and
    /// RoPE) and K/V (`kv`, norm, RoPE, the fp8 round trip). The results land at row `o0` of `qr`, `q` and `kv`: 0 for one
    /// sequence's pass, `r0` for the one pass over all of a packed pass's rows (`attn_hoist_pre`).
    fn attn_pre(&self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, o0: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hd, nh) = (c.dim, c.head_dim, c.n_heads);
        let compressed = self.m.layers[li].ratio > 0;
        let (x, posr) = (pb.x.ptr + (r0 * d * 4) as u64, pb.pos.ptr + (r0 * 4) as u64);
        let qr = pb.qr.ptr + (o0 * c.q_lora * 4) as u64;
        let q = pb.q.ptr + (o0 * nh * hd * 4) as u64;
        let kv = pb.kv.ptr + (o0 * hd * 4) as u64;
        let l = &self.layers[li];
        let lora = self.cur_lora;
        self.gemm_d(pb, &l.q_a, x, qr, n)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.wq_a, x, d, false, qr, c.q_lora, n, super::looped::Z_WQA, lo.scale)?;
        }
        self.rms_rows(qr, &l.q_a_norm, qr, c.q_lora, n, true)?;
        if pb.tmp.is_some() {
            self.gemm_d(pb, &l.q_b, qr, q, n)?;
            if let Some(lo) = &lora {
                self.lora_add(&lo.wq_b, qr, c.q_lora, false, q, nh * hd, n, super::looped::Z_WQB, lo.scale)?;
            }
            self.rope_rows(q, nh, hd, compressed, posr, n, false)?;
        }
        self.gemm_d(pb, &l.kv, x, kv, n)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.wkv, x, d, false, kv, hd, n, super::looped::Z_WKV, lo.scale)?;
        }
        self.rms_rows(kv, &l.kv_norm, kv, hd, n, false)?;
        self.rope_rows(kv, 1, hd, compressed, posr, n, false)?;
        self.fake_fp8(kv, n * hd)
    }

    /// What follows the attention kernel and acts on each row alone: the inverse RoPE and fp8 round trip of the attention output at
    /// row `o0` of its buffer, the grouped `o_a`, `round_bf16` and `o_b`, into rows `r0..r0 + n` of `a`. Row `o0` is 0 for one
    /// sequence's pass and `r0` after the attention of every sequence of a packed pass (`prefill_packed_layers`).
    fn attn_post(&self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, o0: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, hd, nh) = (c.dim, c.head_dim, c.n_heads);
        let compressed = self.m.layers[li].ratio > 0;
        let posr = pb.pos.ptr + (r0 * 4) as u64;
        let o = pb.attn_out() + (o0 * nh * hd * 4) as u64;
        let r = pb.r.ptr + (o0 * c.o_groups * c.o_lora * 4) as u64;
        let l = &self.layers[li];
        let lora = self.cur_lora;
        self.rope_rows(o, nh, hd, compressed, posr, n, true)?;
        if let Some(lo) = &lora {
            self.lora_down(&lo.wo_a, o, nh * hd, false, n, super::looped::Z_WOA)?;
        }
        self.fake_fp8(o, n * nh * hd)?;
        // grouped output projection: group gi takes o[:, gi*gsz..] -> r[:, gi*olora..]
        let gsz = nh * hd / c.o_groups;
        if n <= crate::handoff::MAXT && l.o_a.q6.is_some() && c.o_lora % 16 == 0 {
            let (planes, _, _) = l.o_a.planes(0);
            let [lo, hi, sc, d_p] = planes;
            let oa_rows = c.o_groups * c.o_lora;
            // a verify pass of `q6k_min_m` rows or more: one fused f16 tensor-core GEMM, the weights read once (each group reads its slice of
            // the row, as in the batched step); false = it does not apply (Q5_K, fewer rows, DSX_VERIFY_Q6K_HMMA=0, a tiny chunk): the tile below
            let fused = self.verify_hmma() && l.o_a.ty != GType::Q5K && self.gemv_q6k_hmma(&planes, oa_rows, gsz, o, nh * hd, r, oa_rows, n, c.o_lora, gsz)?;
            if !fused {
                let kn = if l.o_a.ty == GType::Q5K { "gemv_q5g4" } else { "gemv_q6g4" };
                self.g.launch(
                    self.k[kn],
                    ((oa_rows as u32).div_ceil(16), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(lo), Arg::P(o), Arg::P(r),
                        Arg::I(oa_rows as i32), Arg::I(gsz as i32), Arg::I(n as i32), Arg::I((nh * hd) as i32), Arg::I(oa_rows as i32),
                        Arg::P(hi), Arg::P(sc), Arg::P(d_p), Arg::I(c.o_lora as i32), Arg::I(gsz as i32),
                    ],
                )?;
            }
        } else {
            for gi in 0..c.o_groups {
                // gather the group's columns: o is [n][nh*hd]; GEMM with ld = nh*hd needs a strided input -> copy via to_f16 per row block
                self.gemm_group(pb, &l.o_a, gi * c.o_lora, c.o_lora, gsz, o + (gi * gsz * 4) as u64, nh * hd, r + (gi * c.o_lora * 4) as u64, c.o_groups * c.o_lora, n)?;
            }
        }
        let nr = n * c.o_groups * c.o_lora;
        if let Some(lo) = &lora {
            self.lora_up(&lo.wo_a, r, c.o_groups * c.o_lora, n, super::looped::Z_WOA, lo.scale)?;
        }
        self.g.launch(self.k["round_bf16"], ((nr as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(r), Arg::I(nr as i32)])?;
        let a = pb.a.ptr + (r0 * d * 4) as u64;
        self.gemm_d(pb, &l.o_b, r, a, n)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.wo_b, r, c.o_groups * c.o_lora, false, a, d, n, super::looped::Z_WOB, lo.scale)?;
        }
        Ok(())
    }

    /// Attention half of layer `li` for chunk rows `r0..r0 + n` (`x` and `a` rows, the position and window-index tables
    /// and the indexer's candidate rows are indexed by chunk row). `pr0` is the absolute position of row `r0` in the
    /// sequence whose state is swapped in; `tn` = `r0 + n`. A packed pass calls it once per sequence with the sequence's
    /// own rows, so nothing of one sequence can reach another's caches.
    /// `hoisted`: a packed pass already ran the projections that act on each row alone over all its rows
    /// (`attn_hoist_pre`), their results sit at row `r0` of `qr`, `q`, `kv`, `iq` and `iw`, and `attn_post` follows over all the
    /// rows at once (this sequence's attention output is at row `r0` of its buffer); else they run here (`attn_pre`,
    /// `attn_post`), at row 0 of those buffers, as before.
    #[allow(clippy::too_many_arguments)]
    fn prefill_attention(&mut self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, tn: usize, pr0: usize, hoisted: bool) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, hd, nh, w) = (c.dim, c.head_dim, c.n_heads, c.window);
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        let rowp = |base: u64, width: usize, bytes: usize| base + (r0 * width * bytes) as u64;
        let x = rowp(pb.x.ptr, d, 4);
        let posr = rowp(pb.pos.ptr, 1, 4);
        // where this sequence's rows sit in qr, q, kv, the attention output, iq and iw
        let o0 = if hoisted { r0 } else { 0 };
        let at0 = |base: u64, width: usize| base + (o0 * width * 4) as u64;
        let lora = self.cur_lora;
        if !hoisted {
            self.attn_pre(pb, li, r0, n, 0)?;
        }
        let l = &self.layers[li];
        // combined window rows: [ring (W) | chunk rows]; this pass covers chunk rows r0..r0+n
        self.g.dtod(pb.wins.ptr, l.window.ptr, w * hd * 2)?;
        if !hoisted {
            // (a hoisted pass stored the chunk rows of every sequence at once)
            self.store_bf16(pb.kv.ptr, pb.wins.ptr + ((w + r0) * hd * 2) as u64, n * hd)?;
        }
        // the ring keeps the newest W positions for decode
        self.g.launch(self.k["ring_scatter"], (n as u32, 1, 1), 128, 0, &[Arg::P(pb.wins.ptr + ((w + r0) * hd * 2) as u64), Arg::P(l.window.ptr), Arg::I(pr0 as i32), Arg::I(n as i32), Arg::I(w as i32), Arg::I(hd as i32)])?;
        let mut kcomp = 0usize;
        if compressed {
            let is_src = c.kv_sources.contains(&li);
            let mut new_lat = 0usize; // latents appended by this chunk (pre-RoPE copies in pb.lat)
            let mut lat_pos: Vec<i32> = vec![];
            if is_src {
                let l = &self.layers[li];
                if ratio == 1 {
                    self.gemm(pb, l.comp_kv.as_ref().unwrap(), x, pb.lat.ptr, n)?;
                    self.rms_rows(pb.lat.ptr, l.comp_norm.as_ref().unwrap(), pb.lat.ptr, hd, n, false)?;
                    new_lat = n;
                    lat_pos = (0..n).map(|t| (pr0 + t) as i32).collect();
                } else {
                    self.gemm(pb, l.comp_kv.as_ref().unwrap(), x, pb.ckv.ptr, n)?;
                    self.gemm(pb, l.comp_gate.as_ref().unwrap(), x, pb.csc.ptr, n)?;
                    if let (true, Some(v)) = (self.verify_t > 0, self.vrows.as_ref()) {
                        // speculative verify: keep this layer's per-token rows for keep()'s carry
                        let base = v.ptr + (li * 2 * crate::handoff::MAXT * hd * 4) as u64;
                        self.g.dtod(base, pb.ckv.ptr, n * hd * 4)?;
                        self.g.dtod(base + (crate::handoff::MAXT * hd * 4) as u64, pb.csc.ptr, n * hd * 4)?;
                    }
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    let off = pr0 % 2; // 1: the first group's first token is in the carried state
                    let total = off + n;
                    let groups = total / 2;
                    if groups > 0 {
                        self.g.launch(self.k["compress_pairs"], (groups as u32, 1, 1), 512, 0, &[Arg::P(pb.ckv.ptr), Arg::P(pb.csc.ptr), Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::I(off as i32), Arg::P(pb.lat.ptr), Arg::I(hd as i32)])?;
                        self.rms_rows(pb.lat.ptr, l.comp_norm.as_ref().unwrap(), pb.lat.ptr, hd, groups, false)?;
                    }
                    // a trailing half group waits in the state (slot 0 = position with p % 2 == 0)
                    if total % 2 == 1 {
                        let last = n - 1;
                        self.g.dtod(ks.ptr, pb.ckv.ptr + (last * hd * 4) as u64, hd * 4)?;
                        self.g.dtod(ss.ptr, pb.csc.ptr + (last * hd * 4) as u64, hd * 4)?;
                    }
                    new_lat = groups;
                    // group g ends at chunk row 2g + 1 - off: position p_end; the latent sits at p_end + 1 - ratio
                    lat_pos = (0..groups).map(|gi| (pr0 + 2 * gi + 1 - off + 1 - 2) as i32).collect();
                }
                self.comp_src = li;
            }
            // index keys from this chunk's latents (owners), then queries for the n rows
            if c.index_sources.contains(&li) {
                let tq = std::time::Instant::now();
                self.prefill_indexer(pb, li, r0, n, pr0, new_lat, &lat_pos, hoisted)?;
                if self.prof.is_some() {
                    self.g.sync()?;
                    *self.prof.as_mut().unwrap().entry("prefill . indexer").or_default() += tq.elapsed().as_secs_f64();
                }
            }
            if new_lat > 0 {
                let l = &self.layers[li];
                self.up(pb, pb.ns.ptr, &lat_pos)?;
                self.rope_rows(pb.lat.ptr, 1, hd, true, pb.ns.ptr, new_lat, false)?;
                self.fake_fp4(pb.lat.ptr, new_lat * hd, 16, true)?;
                let nc = l.n_comp;
                self.store_bf16(pb.lat.ptr, l.comp_cache.as_ref().unwrap().ptr + (nc * hd * 2) as u64, new_lat * hd)?;
                self.layers[li].n_comp += new_lat;
            }
            kcomp = c.idx_topk;
        }
        // Finish every scratch user before Q overwrites the shared buffer. Indexer
        // queries use qr, so delaying q_b leaves their values and all equations unchanged.
        if pb.tmp.is_none() {
            // (never hoisted: `prefill_packed_layers` hoists only where Q has a buffer of its own, so o0 is 0 here)
            debug_assert!(!hoisted);
            let l = &self.layers[li];
            self.gemm_d(pb, &l.q_b, pb.qr.ptr, pb.q.ptr, n)?;
            if let Some(lo) = &lora {
                self.lora_add(&lo.wq_b, pb.qr.ptr, c.q_lora, false, pb.q.ptr, nh * hd, n, super::looped::Z_WQB, lo.scale)?;
            }
            self.rope_rows(pb.q.ptr, nh, hd, compressed, posr, n, false)?;
        }
        let _ = tn;
        let l = &self.layers[li];
        let comp_ptr = if kcomp > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        let cidx = rowp(pb.compidx.ptr, c.idx_topk, 4);
        // this sequence's queries and the rows its attention writes
        let (q, o) = (at0(pb.q.ptr, nh * hd), at0(pb.attn_out(), nh * hd));
        if self.prof.is_some() {
            self.g.sync()?;
        }
        let tq = std::time::Instant::now();
        if n > 8 {
            // many queries: tensor-core kernel (5x the CUDA-core one at 4K tokens, same results to a bf16 step)
            pb.attn_tc.launch(&self.g, q, pb.wins.ptr, rowp(pb.winidx.ptr, w, 4), w, comp_ptr, cidx, kcomp, l.sinks.ptr, o, n, nh, hd)?;
        } else {
            self.sparse_attn_small(n, q, pb.wins.ptr, rowp(pb.winidx.ptr, w, 4), w, comp_ptr, cidx, kcomp, l.sinks.ptr, o)?;
        }
        if self.prof.is_some() {
            self.g.sync()?;
            *self.prof.as_mut().unwrap().entry("prefill . sparse_attn kernel").or_default() += tq.elapsed().as_secs_f64();
        }
        if !hoisted {
            self.attn_post(pb, li, r0, n, 0)?;
        }
        Ok(())
    }

    /// The part of a packed pass's attention at layer `li` that acts on each row alone and comes first, run once over rows
    /// `r0..r0 + n` (every sequence's rows at once) where `prefill_attention` would run it once per sequence: Q and K/V
    /// (`attn_pre`), the chunk rows of the window buffer, and the indexer's queries and head weights (`index_queries`) on a layer
    /// that has an indexer. Every weight is read once, not once per sequence; each result sits at the flat row it has everywhere
    /// else, so the sequence that owns rows `r0'..r0' + n'` finds them at row `r0'` (`prefill_attention` with `hoisted`).
    fn attn_hoist_pre(&self, pb: &PrefillBufs, li: usize, r0: usize, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (hd, w) = (c.head_dim, c.window);
        self.attn_pre(pb, li, r0, n, r0)?;
        // the chunk rows of the combined window buffer [ring (W) | rows of every sequence]: the ring part is each sequence's own
        // (`prefill_attention` copies it in), the rows are row-independent
        self.store_bf16(pb.kv.ptr + (r0 * hd * 4) as u64, pb.wins.ptr + ((w + r0) * hd * 2) as u64, n * hd)?;
        if self.m.layers[li].ratio > 0 && c.index_sources.contains(&li) {
            self.index_queries(pb, li, r0, n, r0)?;
        }
        Ok(())
    }

    /// q6-plane weights: rows [r0, r0 + rows) dequantized to f16, x packed from stride ldx, y with stride ldy
    #[allow(clippy::too_many_arguments)]
    fn gemm_q6(&self, pb: &PrefillBufs, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        let g = &self.g;
        let ([lo, hi, sc, d], _, dk) = w.planes(r0);
        let kk = w.cols;
        g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        g.launch(self.k[dk], ((kk as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::P(lo), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::P(pb.w16.ptr), Arg::I(rows as i32), Arg::I(kk as i32)])?;
        g.gemm_f16(pb.act16.ptr, pb.w16.ptr, y, n, k, rows, ldy)
    }

    /// y[n][ldy] (cols y0..) = x[n][ldx] (cols x0..x0+k) . W[r0..r0+rows]^T  (strided operands for the grouped wo_a)
    #[allow(clippy::too_many_arguments)]
    fn gemm_group(&self, pb: &PrefillBufs, w: &DMat, r0: usize, rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, n: usize) -> Result<()> {
        if n <= crate::handoff::MAXT && w.q6.is_none() && k == w.cols {
            // a few rows: decode's GEMV reads the strided operands directly
            return self.gemv_rows_ld(w, r0, rows, x, ldx, y, ldy, n);
        }
        if w.q6.is_some() {
            return self.gemm_q6(pb, w, r0, rows, k, x, ldx, y, ldy, n);
        }
        let g = &self.g;
        // pack x columns into act16 [n][k]
        g.launch(self.k["pack_f16"], ((k as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(x), Arg::I(ldx as i32), Arg::P(pb.act16.ptr), Arg::I(k as i32)])?;
        let (wp, sp, id) = w.ptrs(r0);
        g.launch(dq_kernel(&self.k, id, k), dq_grid(id, rows, k), 256, 0, &[Arg::I(id), Arg::P(wp), Arg::P(sp), Arg::P(pb.w16.ptr), Arg::I(rows as i32), Arg::I(k as i32)])?;
        g.gemm_f16(pb.act16.ptr, pb.w16.ptr, y, n, k, rows, ldy)
    }

    /// The indexer's queries (`idx_q_b` of the normed `q_a` rows at row `o0` of `qr`, RoPE at the rows' positions, fp4 round trip) and
    /// per-head weights (`idx_proj` of `x`, scaled) for rows `r0..r0 + n` of the flat row buffers, into row `o0` of `iq` and `iw`
    fn index_queries(&self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, o0: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (id, nhh, d) = (c.idx_dim, c.idx_heads, c.dim);
        let l = &self.layers[li];
        let x = pb.x.ptr + (r0 * d * 4) as u64;
        let qr = pb.qr.ptr + (o0 * c.q_lora * 4) as u64;
        let iq = pb.iq.ptr + (o0 * nhh * id * 4) as u64;
        let iw = pb.iw.ptr + (o0 * nhh * 4) as u64;
        self.gemm(pb, l.idx_q_b.as_ref().unwrap(), qr, iq, n)?;
        self.rope_rows(iq, nhh, id, true, pb.pos.ptr + (r0 * 4) as u64, n, false)?;
        self.fake_fp4(iq, n * nhh * id, 32, false)?;
        self.gemm(pb, l.idx_proj.as_ref().unwrap(), x, iw, n)?;
        let wscale = (id as f32).powf(-0.5) * (nhh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (((n * nhh) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(iw), Arg::I((n * nhh) as i32), Arg::F(wscale)])
    }

    /// `hoisted`: `attn_hoist_pre` already projected this layer's index queries for every row of the pass (at row `r0` of `iq` and `iw`)
    #[allow(clippy::too_many_arguments)]
    fn prefill_indexer(&mut self, pb: &PrefillBufs, li: usize, r0: usize, n: usize, pr0: usize, new_lat: usize, lat_pos: &[i32], hoisted: bool) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let ratio = m.layers[li].ratio;
        let (id, nhh) = (c.idx_dim, c.idx_heads);
        // where this sequence's rows sit in iq and iw
        let o0 = if hoisted { r0 } else { 0 };
        if c.kv_sources.contains(&li) {
            if new_lat > 0 {
                let l = &self.layers[li];
                // keys from the pre-RoPE latents
                self.gemm(pb, l.idx_k.as_ref().unwrap(), pb.lat.ptr, pb.ckv.ptr, new_lat)?;
                self.rms_rows(pb.ckv.ptr, l.idx_k_norm.as_ref().unwrap(), pb.ckv.ptr, id, new_lat, false)?;
                self.up(pb, pb.ns.ptr, lat_pos)?;
                self.rope_rows(pb.ckv.ptr, 1, id, true, pb.ns.ptr, new_lat, false)?;
                self.fake_fp4(pb.ckv.ptr, new_lat * id, 32, false)?;
                let ni = l.n_idx;
                self.store_bf16(pb.ckv.ptr, l.idx_cache.as_ref().unwrap().ptr + (ni * id * 2) as u64, new_lat * id)?;
                self.layers[li].n_idx += new_lat;
            }
            self.idxk_src = li;
        }
        if !hoisted {
            self.index_queries(pb, li, r0, n, 0)?;
        }
        let kc = self.layers[self.idxk_src].idx_cache.as_ref().unwrap().ptr;
        let nbmax = self.max_ctx / c.cand_block + 1;
        let cone = self.cone(); // decoder queries whose candidate masks layer 20 keeps
        let tn_all = r0 + n; // chunk length (every pass ends at the chunk's last row)
        let keep0 = tn_all.saturating_sub(cone); // chunk row of keep_tail row 0
        let tail_start = if li == c.cand_layer { keep0 } else { usize::MAX };
        // Turing tensor-core indexer: 32 heads x 128 dims only (its fragment layout), loaded only when g.arch == 75 and DSX_INDEX_TC != 0
        let tc75 = self.g.arch == 75 && nhh == 32 && id == 128 && self.k.contains_key("indexer_score_tc75");
        for s0 in (0..n).step_by(SUB) {
            let rows = SUB.min(n - s0);
            let ns: Vec<i32> = (0..rows).map(|t| ((pr0 + s0 + t + 1) / ratio) as i32).collect();
            let n_max = *ns.last().unwrap() as usize;
            if n_max == 0 {
                // nothing visible yet: no compressed rows for these queries
                let neg = vec![-1i32; rows * c.idx_topk];
                self.up(pb, pb.compidx.ptr + ((r0 + s0) * c.idx_topk * 4) as u64, &neg)?;
                continue;
            }
            self.up(pb, pb.ns.ptr, &ns)?;
            let (qp, wp) = (pb.iq.ptr + ((o0 + s0) * nhh * id * 4) as u64, pb.iw.ptr + ((o0 + s0) * nhh * 4) as u64);
            if tc75 {
                // 4 queries per block; the position tiles split over `seg` blocks per query group so ~6 blocks per SM queue (3 resident)
                let qb = rows.div_ceil(4);
                let seg = (self.g.sms * 6).div_ceil(qb).clamp(1, n_max.div_ceil(64));
                self.g.launch(
                    self.k["indexer_score_tc75"],
                    (qb as u32, seg as u32, 1),
                    128,
                    0,
                    &[Arg::P(qp), Arg::P(kc), Arg::P(wp), Arg::P(pb.score.ptr), Arg::P(pb.ns.ptr), Arg::I(n_max as i32), Arg::I(nhh as i32), Arg::I(id as i32), Arg::I(rows as i32)],
                )?;
            } else {
                self.g.launch(
                    self.k["indexer_score"],
                    ((n_max as u32).div_ceil(8), rows as u32, 1),
                    256,
                    0,
                    &[Arg::P(qp), Arg::P(kc), Arg::P(wp), Arg::P(pb.score.ptr), Arg::P(pb.ns.ptr), Arg::I(n_max as i32), Arg::I(nhh as i32), Arg::I(id as i32)],
                )?;
            }
            let rr = crate::topk::Rows { scores: pb.score.ptr, lds: n_max, rows, ns: pb.ns.ptr, n_max };
            // the top-k scratch is shared with decode: never let a pass write past it
            let need = crate::topk::TopK::topk_scratch(n_max, c.idx_topk, rows).max(if li == c.cand_layer { crate::topk::TopK::blocks_scratch(n_max, c.cand_block, c.cand_blocks, rows) } else { 0 });
            anyhow::ensure!(need <= self.topk_scratch.bytes, "top-k scratch: {need} bytes needed for {rows} rows of {n_max}, {} allocated", self.topk_scratch.bytes);
            let out = pb.compidx.ptr + ((r0 + s0) * c.idx_topk * 4) as u64;
            if li == c.cand_layer {
                self.topk.blocks(&self.g, &rr, c.cand_block, c.cand_blocks, pb.keep.ptr, nbmax, self.topk_scratch.ptr)?;
                self.topk.topk(&self.g, &rr, c.idx_topk, 0, nbmax, c.cand_block, out, c.idx_topk, self.topk_scratch.ptr)?;
                // keep the candidate masks of the decoder tail's queries for layers 24..36
                for t in 0..rows {
                    let q = r0 + s0 + t; // chunk row (r0 is 0 in a single sequence's pass, a sequence's first row in a packed one)
                    if q >= tail_start {
                        self.g.dtod(pb.keep_tail.ptr + ((q - tail_start) * nbmax) as u64, pb.keep.ptr + (t * nbmax) as u64, nbmax)?;
                    }
                }
            } else if li > c.cand_layer {
                // decoder index layers: queries are the tail rows, masks saved by layer 20
                let mask = pb.keep_tail.ptr + ((r0 + s0 - keep0) * nbmax) as u64;
                self.topk.topk(&self.g, &rr, c.idx_topk, mask, nbmax, c.cand_block, out, c.idx_topk, self.topk_scratch.ptr)?;
            } else {
                self.topk.topk(&self.g, &rr, c.idx_topk, 0, nbmax, c.cand_block, out, c.idx_topk, self.topk_scratch.ptr)?;
            }
        }
        Ok(())
    }

    /// the shared expert over all `n` rows into `pb.out` (gate/up, swiglu, down); independent of the router
    fn prefill_shared_expert(&self, pb: &PrefillBufs, li: usize, x: u64, n: usize) -> Result<()> {
        let c = &self.m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let l = &self.layers[li];
        self.gemm(pb, &l.sh_gate, x, pb.gg.ptr, n)?;
        self.gemm(pb, &l.sh_up, x, pb.gu.ptr, n)?;
        let lora = self.cur_lora;
        if let Some(lo) = &lora {
            self.lora_add(&lo.w1, x, d, false, pb.gg.ptr, inter, n, super::looped::Z_W1, lo.scale)?;
            self.lora_add(&lo.w3, x, d, false, pb.gu.ptr, inter, n, super::looped::Z_W3, lo.scale)?;
        }
        self.g.launch(self.k["swiglu_rows_f16"], ((inter as u32).div_ceil(256), n as u32, 1), 256, 0, &[Arg::P(pb.gg.ptr), Arg::P(pb.gu.ptr), Arg::P(0), Arg::P(pb.h16.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        let sd = &l.sh_down;
        if sd.q6.is_some() {
            // h16 is already f16: dequant + GEMM directly
            let ([lo, hi, sc, d], _, dk) = sd.planes(0);
            let kk = sd.cols;
            self.g.launch(self.k[dk], ((kk as u32).div_ceil(256), sd.rows as u32, 1), 256, 0, &[Arg::P(lo), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::P(pb.w16.ptr), Arg::I(sd.rows as i32), Arg::I(kk as i32)])?;
        }
        let (sdw, sds, sdid) = sd.ptrs(0);
        if sd.q6.is_none() {
            self.g.launch(dq_kernel(&self.k, sdid, sd.cols), dq_grid(sdid, sd.rows, sd.cols), 256, 0, &[Arg::I(sdid), Arg::P(sdw), Arg::P(sds), Arg::P(pb.w16.ptr), Arg::I(sd.rows as i32), Arg::I(sd.cols as i32)])?;
        }
        if sd.act_fp8 {
            // FP8 checkpoint: the down input is fake-quantized to FP8 first (bf16 h -> f32 -> fp8 -> f16)
            bail!("prefill with the FP8 checkpoint's shared expert is not wired (use a GGUF export)");
        }
        self.g.gemm_f16(pb.h16.ptr, pb.w16.ptr, pb.out.ptr, n, inter, d, d)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.w2, pb.h16.ptr, inter, true, pb.out.ptr, d, n, super::looped::Z_W2, lo.scale)?;
        }
        Ok(())
    }

    fn prefill_moe(&mut self, pb: &PrefillBufs, li: usize, r0: usize, n: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, inter) = (c.dim, c.inter);
        let x = pb.x.ptr + (r0 * d * 4) as u64;
        if self.verify_t > 0 {
            // a verify pass (<= 8 tokens): experts through the decode handoff (main GPU / aux GPUs / CPU), no weight streaming
            let a = pb.a.ptr + (r0 * d * 4) as u64;
            return self.moe_fast_t(li, x, a, n);
        }
        let tp0 = std::time::Instant::now();
        let mut tr = tp0;
        let l = &self.layers[li];
        let o2 = pb.o2();
        // Wave 14P: start the CPU job's f32 x download now on the par stream (x is complete on the main stream), into
        // pinned memory, so it runs under the router and the shared expert instead of blocking the host after them
        let dl_started = match o2 {
            Some(o2) if self.worker.is_some() && prefill_cpu() && n <= prefill_cpu_max_n() => {
                self.g.par_after_main(o2.ev_dl)?;
                let xh = unsafe { std::slice::from_raw_parts_mut(o2.x32_host.host_ptr() as *mut f32, n * d) };
                self.g.dtoh_par(xh, x)?;
                self.g.record_par(o2.ev_dl_done)?;
                true
            }
            _ => false,
        };
        let mut dl_waited = false;
        // router (exact f32)
        // inputs are bf16-rounded, so bf16 x bf16 with f32 accumulation is exact
        self.g.launch(self.k["to_bf16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(pb.act16.ptr), Arg::I((n * d) as i32)])?;
        self.g.gemm_bf16(pb.act16.ptr, l.gate_w.buf.ptr, pb.tmp_ptr(), n, d, c.n_experts, c.n_experts)?;
        let (sel_buf, wts_buf) = match o2 {
            Some(o2) => (o2.sel.ptr, o2.wts.ptr), // [n][k] each; separate from gg/go so the shared expert can run first
            None => (pb.gg.ptr, pb.go.ptr),       // [n][k] each; both free until the experts run
        };
        self.g.launch(self.k["router_topk"], (n as u32, 1, 1), 32, 0, &[Arg::P(pb.tmp_ptr()), Arg::P(l.gate_bias.ptr), Arg::P(sel_buf), Arg::P(wts_buf), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
        // tokens inside an image span select with the vision bias (model.py Gate: bias_vl)
        if let Some(bvl) = &l.gate_bias_vl {
            for &(lo, hi) in &self.img_rows {
                let (a, b) = (lo.max(r0), hi.min(r0 + n));
                if a >= b {
                    continue;
                }
                let t0 = a - r0;
                let (ek, k4) = ((t0 * c.n_experts * 4) as u64, (t0 * c.top_k * 4) as u64);
                self.g.launch(self.k["router_topk"], ((b - a) as u32, 1, 1), 32, 0, &[Arg::P(pb.tmp_ptr() + ek), Arg::P(bvl.ptr), Arg::P(sel_buf + k4), Arg::P(wts_buf + k4), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
            }
        }
        let sel: Vec<i32> = self.g.download(sel_buf, n * c.top_k)?;
        let wts: Vec<f32> = self.g.download(wts_buf, n * c.top_k)?;
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill moe . router host dl").or_default() += tr.elapsed().as_secs_f64();
        }
        tr = std::time::Instant::now();
        if o2.is_some() {
            if !self.skip_experts {
                // queue the aux x shipment (if an aux GPU could take any of this layer's experts: one of them resident
                // there, or a streaming aux GPU when some expert of the layer is no GPU's resident one) and the shared
                // expert (independent of this layer's routed split) before the host-side planning below, so the GPUs
                // and links run while the host builds the CPU job
                let aux_maybe = self.aux.iter().any(|a| {
                    a.pre.as_ref().is_some_and(|p| {
                        (0..c.n_experts).any(|e| a.exp.has(li, e)) || (!p.ring.is_empty() && (0..c.n_experts).any(|e| !self.resident_any(li, e)))
                    })
                });
                if aux_maybe {
                    self.prefill_ship_x(pb, x, n)?;
                }
            }
            self.prefill_shared_expert(pb, li, x, n)?;
        }
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill moe . router host ship+shared").or_default() += tr.elapsed().as_secs_f64();
        }
        tr = std::time::Instant::now();
        // routed experts grouped by expert
        let mut by: Vec<Vec<(i32, f32)>> = vec![vec![]; c.n_experts];
        for t in 0..n {
            for j in 0..c.top_k {
                by[sel[t * c.top_k + j] as usize].push((t as i32, wts[t * c.top_k + j]));
            }
        }
        let ml = &m.layers[li];
        // one upload of every expert's token rows and weights, then the per-expert kernels run without host syncs
        let mut all_rows: Vec<i32> = Vec::with_capacity(n * c.top_k);
        let mut all_w: Vec<f32> = Vec::with_capacity(n * c.top_k);
        let mut spans = vec![];
        for (e, toks) in by.iter().enumerate() {
            if !toks.is_empty() {
                spans.push((e, all_rows.len(), toks.len()));
                all_rows.extend(toks.iter().map(|x| x.0));
                all_w.extend(toks.iter().map(|x| x.1));
            }
        }
        if o2.is_some() {
            // pinned stage uploads: the shared expert is already queued on the main stream, a sync would wait for it
            self.up(pb, pb.rows.ptr, &all_rows)?;
            self.up(pb, pb.wrow.ptr, &all_w)?;
        } else {
            self.g.htod_sync(pb.rows.ptr, &all_rows)?;
            self.g.htod_sync(pb.wrow.ptr, &all_w)?;
        }
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill moe . router host by+up").or_default() += tr.elapsed().as_secs_f64();
        }
        tr = std::time::Instant::now();
        // each aux GPU takes its resident experts; the experts on no GPU stream in over the main GPU's link and the
        // streaming aux GPUs' links, each to the GPU whose link frees up first (bytes / relative link speed, an aux
        // GPU starting with the f16 x it receives and the f32 sum it sends back). Link speeds count in quarters of the
        // main GPU's, so run-to-run noise in the startup measurement does not move experts between GPUs (which
        // changes the order of the f32 sums, and so the output in the last bits)
        let mut plan = self.link_plan(n);
        let mut aux_spans: Vec<Vec<(usize, usize, usize)>> = vec![vec![]; self.aux.len()];
        let mut main_spans = Vec::with_capacity(spans.len());
        // the CPU worker's share: of the experts no GPU holds, those with the fewest tokens (`cpu_share`: while the CPU's estimated
        // time stays below what is left for the main GPU's link, and with DSX_PREFILL_OPT while it shortens the layer against every
        // link that streams): a few-token expert costs a link its whole weight, the CPU only a GEMV per token
        let resident = |e: usize| self.resident_any(li, e);
        let opt = PrefillBufs::opt();
        let mut on_cpu = vec![false; c.n_experts];
        let mut cpu_spans = vec![];
        if self.worker.is_some() && prefill_cpu() && n <= prefill_cpu_max_n() {
            // the link speed in 4 GB/s steps: startup measurement noise must not move experts between the CPU and the
            // GPU (a different split changes the order of the f32 sums, and so the outputs in the last bits)
            let link = ((self.main_gbs / 4.0).round() * 4.0).max(1.0) * 1e9;
            let mut cand: Vec<(usize, usize, f64)> = spans
                .iter()
                .filter(|sp| !resident(sp.0))
                .map(|sp| {
                    let ex = &ml.experts[sp.0];
                    (sp.0, sp.2, (ex.gate.bytes().len() + ex.up.bytes().len() + ex.down.bytes().len()) as f64)
                })
                .collect();
            cand.sort_by_key(|c| c.1);
            let taken = if opt {
                // every link that streams carries a share of what the CPU leaves (the main GPU's link alone counted twice the time)
                let step = |gbs: f64| ((gbs / 4.0).round() * 4.0).max(1.0) * 1e9;
                let w19c = wave19c();
                // tiny chunks (n < 128) measured neutral-to-worse with the calibrated curve: keep the old planner there
                let cal = w19c.calib && n >= 128;
                let agg0 = pre_link_agg(link + plan.streamers.iter().map(|&i| step(self.aux[i].pre.as_ref().unwrap().link_gbs)).sum::<f64>(), n);
                let agg = if cal { agg0 * (20.0 / 24.0) } else { agg0 };
                // an IQ1_S expert whose three matrices the 2-bit shadow covers runs the R2 kernel (the shadow is keyed by the arena's bytes,
                // which is where the CPU job reads them); any other expert keeps the old curve
                let shadow = crate::cpu::iq1s_shadow::active().filter(|_| crate::cpu::qdot::iq1s_kernel_is_auto());
                let covered = |e: usize| {
                    matches!(ml.experts[e].gate.ty, GType::Iq1S)
                        && shadow.zip(self.arena.and_then(|a| a.get(li, e))).and_then(|(s, [g, u, d])| s.get(g, u, d)).is_some_and(|m| m.iter().all(|x| x.is_some()))
                };
                let (us_r2, us) = (if std::env::var_os("DSX_PRE_CPU_US").is_some() { pre_cpu_us() } else { pre_cpu_us_r2_n(pre_cpu_us_r2(), n) }, pre_cpu_us());
                let (f_r2, f_t16, tail) = if cal {
                    // measured on the rig: the CPU job runs 1.72x the R2 curve and 1.36x the T16 curve, and the f32 sum
                    // return (4 bytes a row element) comes back over the link at ~8.4 GB/s while the CPU job runs
                    let has_aux = self.aux.iter().any(|a| a.pre.is_some());
                    (1.72, 1.36, if has_aux { (4 * n * d) as f64 / 8.4e9 } else { 0.0 })
                } else {
                    (1.0, 1.0, 0.0)
                };
                let cost = |e: usize, nt: usize| if covered(e) { pre_cpu_cost_r2(nt) * us_r2 * 1e-6 * f_r2 } else { pre_cpu_cost(nt) * us * 1e-6 * f_t16 };
                let taken = cpu_share_tail(&cand, agg, &cost, tail, false);
                if std::env::var_os("DSX_PRE_CPU_LOG").is_some() {
                    let cpu_s: f64 = cand.iter().filter(|c| taken.contains(&c.0)).map(|c| cost(c.0, c.1)).sum();
                    let link_s: f64 = cand.iter().filter(|c| !taken.contains(&c.0)).map(|c| c.2 / agg).sum();
                    let r2 = cand.iter().filter(|c| covered(c.0)).count();
                    eprintln!("pre-cpu share layer {li}: n {n}, {} of {} streamed experts on the CPU ({r2} with the R2 shadow), est CPU {:.1} ms, est links {:.1} ms at {:.1} GB/s", taken.len(), cand.len(), cpu_s * 1e3, link_s * 1e3, agg / 1e9);
                }
                taken
            } else {
                cpu_share(&cand, link, |_, nt| pre_cpu_cost(nt) * pre_cpu_us() * 1e-6, true)
            };
            for e in taken {
                on_cpu[e] = true;
            }
        }
        // DSX_WAVE17P word `prefetch`: `prefill_prefetch` queued its copies with the split the layer makes when every
        // non-resident expert has tokens (expert order, `plan.pick`, `link_plan` the same), each expert into the slot of
        // its position in its link's list. Take the same split and the same slots here instead of calling `plan.pick` and
        // `nstaged` only for the experts the router gave tokens: an expert with none used to shift every later expert
        // onto the other link and off the slot queued ahead of the router.
        let prefetch_cpu_off = !(self.worker.is_some() && prefill_cpu() && n <= prefill_cpu_max_n());
        let fixed: Option<(Vec<usize>, Vec<usize>)> = (wave17p().prefetch && prefill_prefetch_on() && prefetch_cpu_off).then(|| {
            let mut lp = self.link_plan(n);
            let (mut link, mut pos, mut count) =
                (vec![usize::MAX; c.n_experts], vec![usize::MAX; c.n_experts], vec![0usize; lp.bw.len()]);
            for e in 0..c.n_experts {
                if !resident(e) {
                    let j = lp.pick(self.expert_bytes(li, e));
                    link[e] = j;
                    pos[e] = count[j];
                    count[j] += 1;
                }
            }
            (link, pos)
        });
        let fixed_slots: Option<&[usize]> = fixed.as_ref().map(|f| f.1.as_slice());
        let dry = std::env::var_os("DSX_PRE_CPU_DRY").is_some();
        for sp in spans {
            let e = sp.0;
            if on_cpu[e] {
                cpu_spans.push(sp);
            }
            if on_cpu[e] && !dry {
            } else if self.exp0.as_ref().is_some_and(|s| s.has(li, e)) {
                main_spans.push(sp);
            } else if let Some(i) = self.aux.iter().position(|a| a.pre.is_some() && !self.skip_experts && a.exp.has(li, e)) {
                aux_spans[i].push(sp);
            } else {
                let j = match &fixed {
                    Some(f) => f.0[e],
                    None => plan.pick(self.expert_bytes(li, e)),
                };
                if j == 0 { main_spans.push(sp) } else { aux_spans[plan.streamers[j - 1]].push(sp) }
            }
        }
        if opt && !self.skip_experts {
            self.prefill_kick(pb, li, &main_spans, &aux_spans, fixed_slots)?;
        }
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill moe . router host plan+kick").or_default() += tr.elapsed().as_secs_f64();
        }
        tr = std::time::Instant::now();
        // GPU0's resident experts with few tokens: decode's T16 kernels over all their picks at once (no f16 copy of the
        // weights, ~7 launches per 64 tokens instead of ~10 per expert); the rest keep dequant + GEMM
        let ntd = pre_dev_nt();
        let (dev_spans, spans): (Vec<_>, Vec<_>) = if ntd > 0 && self.exp0.as_ref().is_some_and(|s| s.is_t16_layer(li)) {
            main_spans.into_iter().partition(|&(e, _, nt)| nt <= ntd && self.exp0.as_ref().unwrap().has(li, e))
        } else {
            (vec![], main_spans)
        };
        let k = c.top_k;
        let al = |b: usize| b.div_ceil(256) * 256;
        let (o_sel, o_wts) = (al(n * c.n_experts * 4), al(n * c.n_experts * 4) + al(n * k * 4));
        let (o_out, o_scr) = (o_wts + al(n * k * 4), o_wts + al(n * k * 4) + al(n * d * 4));
        let need = o_scr + crate::experts::T16Ptrs::bytes(PRE_DEV_TB * k, d, inter);
        let (dev_spans, spans) = if !dev_spans.is_empty() && need > pb.tmp_bytes() {
            // no room in the scratch: everything through dequant + GEMM
            let mut all = spans;
            all.extend(dev_spans);
            (vec![], all)
        } else {
            (dev_spans, spans)
        };
        // the CPU's experts start now, in windows of PREFILL_WINDOW rows (DSX_PREFILL_OPT: windows that hold each expert's rows
        // together, `pack_cpu_windows`), and run through the GPUs' whole layer
        let cpu_job = !cpu_spans.is_empty();
        // DSX_PREFILL_OPT: the original row of each row of the job's x (its windows' rows one after the other, a row in as many
        // windows as hold an expert it is routed to); empty: the job's rows are the chunk's
        let mut cpu_rows: Vec<usize> = vec![];
        if cpu_job {
            let t_wait = std::time::Instant::now();
            let xpinned: Option<&[f32]> = match o2 {
                Some(o2) if dl_started => {
                    // the par copy into x32_host must be done before the host reads it (and before a later layer
                    // re-records ev_dl_done)
                    self.g.bind();
                    self.g.event_sync(o2.ev_dl_done)?;
                    dl_waited = true;
                    Some(unsafe { std::slice::from_raw_parts(o2.x32_host.host_ptr() as *const f32, n * d) })
                }
                _ => None,
            };
            if self.prof.is_some() {
                *self.prof.as_mut().unwrap().entry("prefill moe . cpu job x wait").or_default() += t_wait.elapsed().as_secs_f64();
            }
            let t_pack = std::time::Instant::now();
            let mut job = crate::handoff::PrefillJob {
                layer: li,
                n,
                windows: vec![],
                x: if xpinned.is_some() { vec![] } else { self.g.download::<f32>(x, n * d)? },
                out: vec![],
            };
            let xsrc: &[f32] = xpinned.unwrap_or(&job.x);
            if opt && !dry {
                let t_win = std::time::Instant::now();
                let mw = if cpu_spans.iter().any(|&(e, _, _)| crate::t16::k2(ml.experts[e].gate.ty).is_some()) { crate::cpu::moe::PREFILL_WINDOW } else { crate::cpu::moe::MAX_TOKENS };
                let ex: Vec<(usize, &[i32], &[f32])> = cpu_spans.iter().map(|&(e, off, nt)| (e, &all_rows[off..off + nt], &all_w[off..off + nt])).collect();
                // windows first (the window layout does not depend on x), then the job's x: each window's rows one after
                // the other (`cpu_rows` is that order); Wave 18C `pack` copies them across host threads, same bytes
                for win in pack_cpu_windows(&ex, mw) {
                    job.windows.push((cpu_rows.len(), win.rows.len(), win.ids, win.w));
                    cpu_rows.extend(win.rows);
                }
                if self.prof.is_some() {
                    *self.prof.as_mut().unwrap().entry("prefill moe . cpu job windows (host)").or_default() += t_win.elapsed().as_secs_f64();
                }
                let t_xs = std::time::Instant::now();
                let xs = if wave18c().pack {
                    pack_rows_x_par(&cpu_rows, xsrc, d)
                } else {
                    let mut xs = Vec::with_capacity(cpu_rows.len() * d);
                    for &r in &cpu_rows {
                        xs.extend_from_slice(&xsrc[r * d..(r + 1) * d]);
                    }
                    xs
                };
                if self.prof.is_some() {
                    *self.prof.as_mut().unwrap().entry("prefill moe . cpu job xs copy (host)").or_default() += t_xs.elapsed().as_secs_f64();
                }
                job.n = cpu_rows.len();
                job.x = xs;
            } else {
                if let Some(px) = xpinned {
                    job.x = px.to_vec();
                }
                let mt = crate::cpu::moe::PREFILL_WINDOW;
                for t0 in (0..n).step_by(mt) {
                    let t = mt.min(n - t0);
                    let (mut ids, mut w) = (vec![], vec![]);
                    for &(e, off, nt) in &cpu_spans {
                        let rows = &all_rows[off..off + nt];
                        if !rows.iter().any(|&r| (r as usize) >= t0 && (r as usize) < t0 + t) {
                            continue;
                        }
                        let i = ids.len();
                        ids.push(e);
                        w.resize((i + 1) * t, 0.0);
                        for (k, &r) in rows.iter().enumerate() {
                            let r = r as usize;
                            if r >= t0 && r < t0 + t {
                                w[i * t + r - t0] = all_w[off + k];
                            }
                        }
                    }
                    job.windows.push((t0, t, ids, w));
                }
            }
            self.worker.as_ref().unwrap().pre.submit(job);
            if self.prof.is_some() {
                *self.prof.as_mut().unwrap().entry("prefill moe . cpu job pack (host)").or_default() += t_pack.elapsed().as_secs_f64();
            }
        }
        if let (Some(o2), true, false) = (o2, dl_started, dl_waited) {
            // no CPU job took the copy: wait for it before returning, so neither the next layer overwriting x nor its
            // download (which re-records ev_dl_done) can meet this one still in flight
            self.g.bind();
            self.g.event_sync(o2.ev_dl_done)?;
        }
        let use_aux = aux_spans.iter().any(|v| !v.is_empty());
        if use_aux && o2.is_none() {
            self.prefill_ship_x(pb, x, n)?;
        }
        let tp1 = std::time::Instant::now();
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill moe . router host pack").or_default() += tr.elapsed().as_secs_f64();
        }
        // shared expert over all rows -> out (already queued with opt2)
        if o2.is_none() {
            self.prefill_shared_expert(pb, li, x, n)?;
        }
        if self.skip_experts {
            // profiling only: shared expert alone
            let a = pb.a.ptr + (r0 * d * 4) as u64;
            self.g.dtod(a, pb.out.ptr, n * d * 4)?;
            return Ok(());
        }
        if self.prof.is_some() && !self.prof_host {
            let t_sw = std::time::Instant::now();
            self.g.sync()?;
            if let Some(p) = self.prof.as_mut() {
                *p.entry("prefill moe . router shared gpu wait").or_default() += t_sw.elapsed().as_secs_f64();
            }
        }
        self.prof_mark("prefill moe . router+shared+aux ship", tp0)?;
        if !dev_spans.is_empty() {
            let tpd = std::time::Instant::now();
            let s0 = self.exp0.as_ref().unwrap();
            let mut on_dev = vec![false; c.n_experts];
            for &(e, _, _) in &dev_spans {
                on_dev[e] = true;
            }
            // picks of the other experts point at one that is not resident here, so the kernels skip them
            let sentinel = (0..c.n_experts).find(|&e| !s0.has(li, e)).unwrap_or(0) as i32;
            let sel_dev: Vec<i32> = sel.iter().map(|&e| if on_dev[e as usize] { e } else { sentinel }).collect();
            let base = pb.tmp_ptr();
            self.up(pb, base + o_sel as u64, &sel_dev)?;
            self.up(pb, base + o_wts as u64, &wts)?;
            for t0 in (0..n).step_by(PRE_DEV_TB) {
                let tb = PRE_DEV_TB.min(n - t0);
                s0.run_t16_ext(&self.g, li, base + (o_sel + t0 * k * 4) as u64, base + (o_wts + t0 * k * 4) as u64, k, tb, x + (t0 * d * 4) as u64, base + (o_out + t0 * d * 4) as u64, base + o_scr as u64)?;
            }
            self.g.launch(self.k["add_inplace"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.out.ptr), Arg::P(base + o_out as u64), Arg::I((n * d) as i32)])?;
            self.prof_mark("prefill moe . resident few-token experts (decode kernels)", tpd)?;
        }
        // the aux GPUs start once x has reached pinned memory (queued ahead of the shared expert, which covers the wait)
        let t_ab = std::time::Instant::now();
        let mut qs = if use_aux { self.prefill_aux_begin(pb, li, n, &aux_spans, &all_rows, &all_w, fixed_slots)? } else { vec![] };
        let aux_begin_s = t_ab.elapsed().as_secs_f64();
        // (a slot is free for the side stream's next copy once the main stream is past its last use, which every use
        // records: no marker is needed at the start of the layer, and none queued behind the shared expert would let the
        // first copies start while it runs)
        let main = ExpQueue { g: &self.g, k: &self.k, gather: "gather_f16", x, rows: pb.rows.ptr, wrow: pb.wrow.ptr, gx16: pb.gx16.ptr, tx16: pb.tx16.ptr, gg: pb.gg.ptr, gu: pb.gu.ptr, h16: pb.h16.ptr, go: pb.go.ptr, w16: pb.w16.ptr, out: pb.out.ptr, store: self.exp0.as_ref(), ring: &pb.ring, nstaged: 0, slots: fixed_slots };
        qs.insert(0, (usize::MAX, main, spans));
        // enqueue round-robin by progress through each GPU's list: a CUDA stream takes ~1K queued operations before
        // the host blocks, so queueing one GPU's whole layer first would idle the others behind it
        let mut next = vec![0usize; qs.len()];
        let (mut q_main, mut q_aux) = (0f64, 0f64);
        let t_qloop = std::time::Instant::now();
        while let Some(j) = (0..qs.len()).filter(|&j| next[j] < qs[j].2.len()).min_by(|&a, &b| (next[a] as f64 / qs[a].2.len() as f64).total_cmp(&(next[b] as f64 / qs[b].2.len() as f64))) {
            let (e, off, nt) = qs[j].2[next[j]];
            next[j] += 1;
            let t_one = std::time::Instant::now();
            self.queue_expert(&mut qs[j].1, li, e, off, nt)?;
            if j == 0 { q_main += t_one.elapsed().as_secs_f64(); } else { q_aux += t_one.elapsed().as_secs_f64(); }
        }
        let qloop_s = t_qloop.elapsed().as_secs_f64();
        let t_dtoh = std::time::Instant::now();
        for (i, q, _) in qs.iter().skip(1) {
            let gp = self.aux[*i].pre.as_ref().unwrap();
            let oh = unsafe { std::slice::from_raw_parts_mut(gp.out_host.host_ptr() as *mut f32, n * d) };
            if async_aux() {
                // the sum leaves in slabs, each followed by its event: this GPU's stream copies a slab in as soon as it
                // has arrived, while the next slab is still on its way out
                for (s, (lo, hi)) in sum_slabs(n).enumerate() {
                    q.g.dtoh(&mut oh[lo * d..hi * d], q.out + (lo * d * 4) as u64)?;
                    q.g.record(gp.ev_ret[s], false)?;
                }
            } else {
                q.g.dtoh(oh, q.out)?;
            }
        }
        let dtoh_s = t_dtoh.elapsed().as_secs_f64();
        drop(qs);
        self.g.bind();
        if let Some(p) = self.prof.as_mut() {
            *p.entry("prefill moe . expert host aux begin").or_default() += aux_begin_s;
            *p.entry("prefill moe . expert host qloop").or_default() += qloop_s;
            *p.entry("prefill moe . expert host qmain").or_default() += q_main;
            *p.entry("prefill moe . expert host qaux").or_default() += q_aux;
            *p.entry("prefill moe . expert host aux dtoh").or_default() += dtoh_s;
            let st = W19C_STAGE_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
            let gm = W19C_GEMM_NS.swap(0, std::sync::atomic::Ordering::Relaxed);
            *p.entry("prefill moe . expert host stage").or_default() += st as f64 * 1e-9;
            *p.entry("prefill moe . expert host gemm").or_default() += gm as f64 * 1e-9;
        }
        if self.prof.is_some() && !self.prof_host {
            let t_gw = std::time::Instant::now();
            self.g.sync()?;
            if let Some(p) = self.prof.as_mut() {
                *p.entry("prefill moe . expert gpu0 wait").or_default() += t_gw.elapsed().as_secs_f64();
            }
        }
        self.prof_mark("prefill moe . expert loops", tp1)?;
        let tp2 = std::time::Instant::now();
        for (a, sp) in self.aux.iter().zip(&aux_spans) {
            if sp.is_empty() {
                continue;
            }
            let gp = a.pre.as_ref().unwrap();
            if async_aux() {
                // no host wait: this GPU's stream waits for each slab's event, and every later use of the aux GPU's
                // buffers (next layer's x, token rows, sum) is queued behind the router's download of that layer, which
                // this stream passes only after these waits
                self.g.bind();
                for (s, (lo, hi)) in sum_slabs(n).enumerate() {
                    self.g.wait(gp.ev_ret[s], false)?;
                    self.g.htod(pb.go.ptr + (lo * d * 4) as u64, &gp.out_host.as_slice::<f32>()[lo * d..hi * d])?;
                }
            } else {
                a.g.sync()?;
                self.g.bind();
                self.g.htod(pb.go.ptr, &gp.out_host.as_slice::<f32>()[..n * d])?;
            }
            self.g.launch(self.k["add_inplace"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.out.ptr), Arg::P(pb.go.ptr), Arg::I((n * d) as i32)])?;
        }
        self.prof_mark("prefill moe . wait aux GPUs + add", tp2)?;
        if cpu_job {
            let tp3 = std::time::Instant::now();
            let job = self.worker.as_ref().unwrap().pre.wait();
            self.prof_mark("prefill moe . wait CPU experts", tp3)?;
            if std::env::var_os("DSX_PRE_CPU_DRY").is_some() {
                // debugging: the GPUs computed these experts too; the CPU's sums are dropped. DSX_PRE_CPU_CMP=1: the
                // CPU's experts once more on the GPU alone, into a zeroed buffer, against the CPU's sums
                if std::env::var_os("DSX_PRE_CPU_CMP").is_some() {
                    let cmp = self.g.alloc(n * d * 4)?;
                    self.g.memset(cmp.ptr, n * d * 4)?;
                    let mut q = ExpQueue { g: &self.g, k: &self.k, gather: "gather_f16", x, rows: pb.rows.ptr, wrow: pb.wrow.ptr, gx16: pb.gx16.ptr, tx16: pb.tx16.ptr, gg: pb.gg.ptr, gu: pb.gu.ptr, h16: pb.h16.ptr, go: pb.go.ptr, w16: pb.w16.ptr, out: cmp.ptr, store: self.exp0.as_ref(), ring: &pb.ring, nstaged: 0, slots: None };
                    for &(e, off, nt) in &cpu_spans {
                        self.queue_expert(&mut q, li, e, off, nt)?;
                    }
                    let gpu: Vec<f32> = self.g.download(cmp.ptr, n * d)?;
                    let num: f64 = job.out.iter().zip(&gpu).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
                    let den: f64 = gpu.iter().map(|b| (*b as f64).powi(2)).sum();
                    let (mut worst, mut wr) = (0f64, 0usize);
                    for r in 0..n {
                        let nr: f64 = (0..d).map(|i| ((job.out[r * d + i] - gpu[r * d + i]) as f64).powi(2)).sum();
                        let dr: f64 = (0..d).map(|i| (gpu[r * d + i] as f64).powi(2)).sum();
                        if dr > 0.0 && (nr / dr).sqrt() > worst {
                            worst = (nr / dr).sqrt();
                            wr = r;
                        }
                    }
                    eprintln!("pre-cpu cmp layer {li}: r0 {r0} n {n}, {} experts on the CPU, CPU vs GPU rel {:.3e}, worst row {wr} rel {worst:.3e}", cpu_spans.len(), (num / den.max(1e-30)).sqrt());
                }
                return self.finish_moe(pb, r0, n);
            }
            // in stream order: the last experts may still be using go (a synchronous copy is not ordered against the
            // stream and overwrote it, nondeterministic outputs); from pageable memory the call returns once staged
            if cpu_rows.is_empty() {
                self.g.htod(pb.go.ptr, &job.out)?;
                self.g.launch(self.k["add_inplace"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(pb.out.ptr), Arg::P(pb.go.ptr), Arg::I((n * d) as i32)])?;
            } else {
                // DSX_PREFILL_OPT: the job's rows are its windows' one after the other. Each window's sums go to the rows they belong to
                // (a window's rows are distinct, so scatter_add's writes do not meet; the windows queue one after the other)
                for &(t0, t, _, _) in &job.windows {
                    let idx: Vec<i32> = cpu_rows[t0..t0 + t].iter().map(|&r| r as i32).collect();
                    self.g.htod(pb.go.ptr, &job.out[t0 * d..(t0 + t) * d])?;
                    self.g.htod(pb.rows.ptr, &idx)?;
                    self.g.launch(self.k["scatter_add"], ((d as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(pb.go.ptr), Arg::P(pb.rows.ptr), Arg::P(pb.out.ptr), Arg::I(d as i32)])?;
                }
            }
        }
        self.finish_moe(pb, r0, n)
    }

    /// a = bf16(out)
    fn finish_moe(&self, pb: &PrefillBufs, r0: usize, n: usize) -> Result<()> {
        let d = self.m.cfg.dim;
        let a = pb.a.ptr + (r0 * d * 4) as u64;
        self.g.dtod(a, pb.out.ptr, n * d * 4)?;
        self.g.launch(self.k["round_bf16"], (((n * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::I((n * d) as i32)])
    }
}

/// DSX_PACKED_PREFILL=0: one sequence per prefill pass, as before (kill switch and the A/B baseline). Default 1: sequences
/// waiting in `--parallel` slots share one pass (`GpuModel::prefill_packed`).
pub fn packed_prefill_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("DSX_PACKED_PREFILL").is_ok_and(|v| v == "0"))
}

/// One sequence of a packed prefill pass: the KV slot it lives in, the prompt tokens of this chunk (the slot's `pos` is
/// where they start) and whether the chunk ends the prompt (then its last token's logits come back).
pub struct PackedSeq<'t> {
    pub slot: usize,
    pub tokens: &'t [u32],
    pub last: bool,
}

/// -1: `DSX_PACKED_HOIST` not read yet, else 0 / 1 (`PackedSeq::hoist`)
static PACKED_HOIST: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

impl PackedSeq<'_> {
    /// DSX_PACKED_HOIST=0: each sequence of a packed pass projects its own Q, K/V, indexer queries and attention output (Wave 9B, the A/B
    /// baseline). Default 1: those projections run once over all the pass's rows (`GpuModel::attn_hoist_pre`, `attn_post`), so each
    /// attention weight is dequantized and read once a layer, not once a sequence. A pass whose prefill buffers share Q with the
    /// scratch (DSX_PREFILL_REUSE_BUFFERS=1) never hoists.
    pub fn hoist() -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        match PACKED_HOIST.load(Relaxed) {
            -1 => {
                let on = !std::env::var("DSX_PACKED_HOIST").is_ok_and(|v| v == "0");
                PACKED_HOIST.store(on as i8, Relaxed);
                on
            }
            v => v == 1,
        }
    }

    /// Switch `hoist` for this process, from here on (an in-process A/B: the `gpu_packed_prefill` timing probe)
    pub fn set_hoist(on: bool) {
        PACKED_HOIST.store(on as i8, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Where each sequence of a packed pass sits in the flat `[total][..]` row buffers. Sequences that end their prompt go last:
/// only they run the decoder half, so their rows `fin0..total` are the one contiguous range its layers work on.
pub(crate) struct PackLayout {
    /// `order[k]`: index in the caller's list of the k-th sequence in the flat buffers (stable: the caller's order within
    /// each of the two groups)
    pub order: Vec<usize>,
    /// flat row of the k-th sequence's first token
    pub off: Vec<usize>,
    pub total: usize,
    /// first row of a sequence that ends its prompt (`total` when none does)
    pub fin0: usize,
}

/// `chunks`: (tokens, ends the prompt) per sequence in the caller's order
pub(crate) fn pack_layout(chunks: &[(usize, bool)]) -> PackLayout {
    let mut order: Vec<usize> = (0..chunks.len()).collect();
    order.sort_by_key(|&i| chunks[i].1); // stable: false (more to come) before true
    let (mut off, mut total, mut fin0) = (Vec::with_capacity(order.len()), 0, None);
    for &i in &order {
        if chunks[i].1 && fin0.is_none() {
            fin0 = Some(total);
        }
        off.push(total);
        total += chunks[i].0;
    }
    PackLayout { order, off, total, fin0: fin0.unwrap_or(total) }
}

/// The per-row tables of a packed chunk, `seqs` = (absolute position of the sequence's first token, tokens, flat row of its
/// first token) in packed order, `w` the attention window. Returns (position per flat row, window entries per flat row).
/// Row t of a sequence at position p attends the positions p - (w - 1)..=p. An entry older than the chunk is its ring slot
/// (`q % w`); a chunk row is row `w + off + (q - first position)` of `PrefillBufs::wins`, which holds the sequence's ring in
/// its first `w` rows and every sequence's chunk rows after them: so a row only ever names its own sequence's rows.
pub(crate) fn pack_tables(seqs: &[(usize, usize, usize)], w: usize) -> (Vec<i32>, Vec<i32>) {
    let total = seqs.iter().map(|s| s.2 + s.1).max().unwrap_or(0);
    let (mut posv, mut widx) = (vec![0i32; total], vec![-1i32; total * w]);
    for &(p0, len, off) in seqs {
        for t in 0..len {
            let p = p0 + t;
            posv[off + t] = p as i32;
            for i in 0..w {
                let q = p as i64 - (w as i64 - 1) + i as i64;
                if q < 0 {
                    continue;
                }
                let q = q as usize;
                widx[(off + t) * w + i] = if q >= p0 { (w + off + q - p0) as i32 } else { (q % w) as i32 };
            }
        }
    }
    (posv, widx)
}

/// One Engram layer's rows of every packed sequence, in flat row order: each sequence's n-grams are hashed from that
/// sequence's own token history (`hist`, `tn` = the tokens of this chunk), so none reaches across a boundary.
pub(crate) fn engram_gather_packed(m: &Model, seqs: &[(Vec<i64>, usize)], eidx: usize) -> Result<EngramRows> {
    let mut out = EngramRows { eidx, rows: vec![], n: 0, distinct: 0, hash_s: 0.0, gather_s: 0.0 };
    for (hist, tn) in seqs {
        let r = engram_gather(m, hist, *tn, eidx)?;
        out.rows.extend_from_slice(&r.rows);
        out.n += r.n;
        out.distinct += r.distinct;
        out.hash_s += r.hash_s;
        out.gather_s += r.gather_s;
    }
    Ok(out)
}

impl GpuModel<'_> {
    /// Prefill one chunk of each of `seqs` (each in its own KV slot) in a single pass and return, per sequence in the caller's
    /// order, the logits of its last token when its chunk ends the prompt.
    ///
    /// Everything that does not depend on which sequence a row belongs to runs once over all `total` rows as one
    /// `[total][..]` pass: the embeddings, hyper-connection mixes and norms, the router, the shared expert, the routed
    /// experts (each streamed or computed once for every row that picked it, where `total` single passes read it `total`
    /// times), the Engram gate, and (`PackedSeq::hoist`, DSX_PACKED_HOIST=0 turns it off) the attention's projections that act on
    /// each row alone: `q_a`, `q_b`, `kv`, the indexer's queries, `o_a`, `o_b`. What is per sequence runs once per sequence on
    /// that sequence's rows, with its KV slot swapped in (`swap_slot`): the window, compressed KV and indexer caches, the
    /// compressor and the indexer's keys, scores and top-k, and the causal attention (the RoPE positions are one table,
    /// `pack_tables`). The head runs on the last row of each sequence that ends its prompt.
    ///
    /// Falls back to one `prefill_slot_chunk` per sequence (same results as calling them yourself) with
    /// DSX_PACKED_PREFILL=0, a single sequence, or when the pass cannot be packed (`can_pack`).
    pub fn prefill_packed(&mut self, slots: &mut [KvSlot], seqs: &[PackedSeq<'_>]) -> Result<Vec<Option<Vec<f32>>>> {
        if let Some(s) = seqs.iter().find(|s| s.slot >= slots.len()) {
            bail!("prefill_packed: slot {} of {} KV slots", s.slot, slots.len());
        }
        if !self.can_pack(slots, seqs) {
            return seqs.iter().map(|s| self.prefill_slot_chunk(&mut slots[s.slot], s.tokens, s.last)).collect();
        }
        super::batch::pin_issue_thread();
        let pb = self.pb.take().ok_or_else(|| anyhow::anyhow!("prefill buffers not allocated"))?;
        let r = self.prefill_packed_pass(&pb, slots, seqs);
        self.pb = Some(pb);
        r
    }

    /// whether `seqs` can run as one packed pass: two or more, in distinct slots that hold them, within the prefill buffers
    /// and the rows of candidate masks the decoder half keeps (`cone`), on the plain path (no verify pass, loop adapter,
    /// DSpark hidden-state capture or images)
    fn can_pack(&self, slots: &[KvSlot], seqs: &[PackedSeq<'_>]) -> bool {
        let Some(pb) = self.pb.as_ref() else { return false };
        let mut ids: Vec<usize> = seqs.iter().map(|s| s.slot).collect();
        ids.sort_unstable();
        ids.dedup();
        let total: usize = seqs.iter().map(|s| s.tokens.len()).sum();
        packed_prefill_enabled()
            && seqs.len() >= 2
            && ids.len() == seqs.len()
            && seqs.iter().all(|s| !s.tokens.is_empty() && slots[s.slot].pos + s.tokens.len() <= self.max_ctx)
            && total <= pb.tmax.min(self.cone())
            && self.lp.is_none()
            && self.hid_layers.is_empty()
            && self.images.is_empty()
            && self.verify_t == 0
    }

    fn prefill_packed_pass(&mut self, pb: &PrefillBufs, slots: &mut [KvSlot], seqs: &[PackedSeq<'_>]) -> Result<Vec<Option<Vec<f32>>>> {
        let t_pass = std::time::Instant::now();
        let prof0 = if wave18c().pack_prof { self.prof.clone() } else { None };
        self.mark_tp2_kv_dirty();
        if let Some(t) = self.tier {
            t.note_busy();
        }
        self.adapt_flush()?;
        if pb.stage_off.get() > 0 {
            // the previous pass's staged uploads may still be in flight
            self.g.sync()?;
            pb.stage_off.set(0);
        }
        let m = self.m;
        let c = &m.cfg;
        let (d, hc, w) = (c.dim, c.hc, c.window);
        let lay = pack_layout(&seqs.iter().map(|s| (s.tokens.len(), s.last)).collect::<Vec<_>>());
        let total = lay.total;
        let ord: Vec<&PackedSeq<'_>> = lay.order.iter().map(|&i| &seqs[i]).collect();
        // where each sequence's chunk starts: its slot's position
        let p0s: Vec<usize> = ord.iter().map(|s| slots[s.slot].pos).collect();
        let tab: Vec<(usize, usize, usize)> = (0..ord.len()).map(|k| (p0s[k], ord[k].tokens.len(), lay.off[k])).collect();
        let (posv, widx) = pack_tables(&tab, w);
        self.g.bind();
        if pb.o2().is_some() {
            self.up(pb, pb.pos.ptr, &posv)?;
            self.up(pb, pb.winidx.ptr, &widx)?;
        } else {
            self.g.htod_sync(pb.pos.ptr, &posv)?;
            self.g.htod_sync(pb.winidx.ptr, &widx)?;
        }
        self.img_rows.clear();
        // each sequence's token history grows in its own slot; the n-grams of a row are hashed from that history alone
        let mut hists: Vec<(Vec<i64>, usize)> = Vec::with_capacity(ord.len());
        for s in &ord {
            let sl = &mut slots[s.slot];
            sl.engram_hist.extend(s.tokens.iter().map(|&tk| c.engram_token_map[tk as usize] as i64));
            hists.push((sl.engram_hist.clone(), s.tokens.len()));
        }
        // as `prefill_pass`: the Engram rows of every Engram layer (layer 1's first) are gathered on a helper thread while the
        // GPUs run the layers before them. Always (DSX_ENGRAM_PREFETCH=0 does not apply): the inline gather in `prefill_engram`
        // reads the history of the slot swapped into the model, which is none of the packed sequences'
        let prefetch = m.engram.is_some() && !c.engram_layers.is_empty();
        std::thread::scope(|sc| -> Result<()> {
            let (tx, rx) = std::sync::mpsc::channel();
            if prefetch {
                let hists = &hists;
                sc.spawn(move || {
                    for eidx in 0..c.engram_layers.len() {
                        if tx.send(engram_gather_packed(m, hists, eidx)).is_err() {
                            break;
                        }
                    }
                });
            }
            let mut e = vec![0f32; d];
            if let Some(o2) = pb.o2() {
                let hbuf = unsafe { std::slice::from_raw_parts_mut(o2.h_host.host_ptr() as *mut f32, total * hc * d) };
                let mut row = 0;
                for s in &ord {
                    for &tk in s.tokens {
                        m.embed.dequant(tk as usize, &mut e);
                        for k in 0..hc {
                            hbuf[(row * hc + k) * d..(row * hc + k + 1) * d].copy_from_slice(&e);
                        }
                        row += 1;
                    }
                }
                self.g.htod(pb.h.ptr, &hbuf[..total * hc * d])?;
            } else {
                let mut hbuf = vec![0f32; total * hc * d];
                let mut row = 0;
                for s in &ord {
                    for &tk in s.tokens {
                        m.embed.dequant(tk as usize, &mut e);
                        for k in 0..hc {
                            hbuf[(row * hc + k) * d..(row * hc + k + 1) * d].copy_from_slice(&e);
                        }
                        row += 1;
                    }
                }
                self.g.htod_sync(pb.h.ptr, &hbuf)?;
            }
            let mut pre = vec![0f32; total * 24];
            for t in 0..total {
                pre[t * 24] = 1.0;
            }
            if pb.o2().is_some() {
                self.up(pb, pb.mix_f.ptr, &pre)?;
            } else {
                self.g.htod_sync(pb.mix_f.ptr, &pre)?;
            }
            self.prefill_packed_layers(pb, slots, &ord, &lay, &p0s, prefetch.then_some(&rx))
        })?;
        // as `prefill_pass`: no copy queued ahead of a layer may outlive the pass
        self.g.side_sync()?;
        for a in &self.aux {
            if a.pre.as_ref().is_some_and(|p| !p.ring.is_empty()) {
                a.g.side_sync()?;
            }
        }
        self.g.bind();
        if self.prof.is_some() {
            self.ring_stats(pb);
        }
        for s in &ord {
            slots[s.slot].pos += s.tokens.len();
        }
        let mut out: Vec<Option<Vec<f32>>> = vec![None; seqs.len()];
        if lay.fin0 == total {
            self.g.sync()?;
            if wave18c().pack_prof {
                packed_prof_report(&self.prof, &prof0, ord.len(), total, t_pass.elapsed().as_secs_f64() * 1e3);
            }
            return Ok(out);
        }
        // the head on the last row of each sequence that ends its prompt: the same ops as a single sequence's pass
        let t_head = std::time::Instant::now();
        for (k, s) in ord.iter().enumerate() {
            if !s.last {
                continue;
            }
            let t = lay.off[k] + s.tokens.len() - 1;
            let off = |base: u64, width: usize| base + (t * width * 4) as u64;
            self.g.launch(self.k["hc_pre"], (1, 1, 1), 256, 0, &[Arg::P(off(pb.h.ptr, hc * d)), Arg::P(off(pb.mix_f.ptr, 24)), Arg::I(0), Arg::P(off(pb.x.ptr, d)), Arg::I(d as i32)])?;
            self.rms_rows(off(pb.x.ptr, d), &self.out_norm, off(pb.x.ptr, d), d, 1, false)?;
            self.gemv(&self.head, off(pb.x.ptr, d), pb.logits.ptr)?;
            out[lay.order[k]] = Some(self.g.download(pb.logits.ptr, c.vocab)?);
        }
        self.prof_mark("prefill packed head", t_head)?;
        if wave18c().pack_prof {
            packed_prof_report(&self.prof, &prof0, ord.len(), total, t_pass.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out)
    }

    /// The layers of a packed pass (`prefill_layers` for several sequences): everything token-independent over the flat rows,
    /// the attention half once per sequence. The encoder half works on all `total` rows; the decoder half only on the rows of
    /// the sequences that end their prompt (`lay.fin0..total`, all of their rows: each is at most the decoder window, which
    /// is what a single sequence's pass would compute too).
    fn prefill_packed_layers(&mut self, pb: &PrefillBufs, slots: &mut [KvSlot], ord: &[&PackedSeq<'_>], lay: &PackLayout, p0s: &[usize], rx: Option<&std::sync::mpsc::Receiver<Result<EngramRows>>>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let (d, hc) = (c.dim, c.hc);
        let total = lay.total;
        // The projections that act on each row alone run once over the rows of all the sequences (`attn_hoist_pre`, `attn_post`), not
        // once per sequence, unless DSX_PACKED_HOIST=0 or Q shares its buffer with the scratch the GEMMs use (DSX_PREFILL_REUSE_BUFFERS=1:
        // Q and the attention output would be overwritten by a later sequence's GEMMs before the sequence that owns them ran)
        let hoist = PackedSeq::hoist() && pb.tmp.is_some() && pb.o.is_some();
        for vi in 0..self.n_visits() {
            let (li, pass) = self.visit(vi);
            let enc = li <= c.cand_layer; // layers 0..=20 see every row
            if !enc && lay.fin0 == total {
                break;
            }
            let (r0, n) = if enc { (0, total) } else { (lay.fin0, total - lay.fin0) };
            self.cur_visit = vi;
            self.cur_pass = pass;
            self.prefill_prefetch(pb, li, n)?;
            if let Some(eidx) = c.engram_layers.iter().position(|&x| x == li) {
                let t_eng = std::time::Instant::now();
                self.prefill_engram(pb, li, eidx, total, 0, rx)?;
                self.prof_mark("prefill packed engram", t_eng)?;
            }
            let hrow = |base: u64, width: usize| base + (r0 * width * 4) as u64;
            // attention half (Wave 18C `pack_prof`: DSX_PROF breaks it into hoisted dense projections and the
            // per-sequence loop that calls `prefill_attention` once per sequence)
            let t_attn = std::time::Instant::now();
            let l = &self.layers[li];
            self.hc_mixes_rows(&l.hc_attn, hrow(pb.h.ptr, hc * d), hrow(pb.mix_a.ptr, 24), n)?;
            self.g.launch(self.k["hc_pre"], (n as u32, 1, 1), 256, 0, &[Arg::P(hrow(pb.h.ptr, hc * d)), Arg::P(hrow(pb.mix_f.ptr, 24)), Arg::I(0), Arg::P(hrow(pb.x.ptr, d)), Arg::I(d as i32)])?;
            self.rms_rows(hrow(pb.x.ptr, d), &l.attn_norm, hrow(pb.x.ptr, d), d, n, true)?;
            if hoist {
                let t_proj = std::time::Instant::now();
                self.attn_hoist_pre(pb, li, r0, n)?;
                self.prof_mark("prefill packed attention . projections", t_proj)?;
            }
            let t_seq = std::time::Instant::now();
            for (k, s) in ord.iter().enumerate() {
                if !enc && !s.last {
                    continue;
                }
                let slot = &mut slots[s.slot];
                self.swap_slot(slot);
                let r = self.prefill_attention(pb, li, lay.off[k], s.tokens.len(), lay.off[k] + s.tokens.len(), p0s[k], hoist);
                self.swap_slot(slot);
                r?;
            }
            self.prof_mark("prefill packed attention . per-seq", t_seq)?;
            if hoist {
                let t_proj = std::time::Instant::now();
                self.attn_post(pb, li, r0, n, r0)?;
                self.prof_mark("prefill packed attention . projections", t_proj)?;
            }
            self.g.launch(self.k["hc_post"], (n as u32, 1, 1), 256, 0, &[Arg::P(hrow(pb.h.ptr, hc * d)), Arg::P(hrow(pb.a.ptr, d)), Arg::P(hrow(pb.mix_a.ptr, 24)), Arg::I(d as i32)])?;
            self.prof_mark("prefill packed attention", t_attn)?;
            // ffn half
            let l = &self.layers[li];
            self.g.launch(self.k["hc_pre"], (n as u32, 1, 1), 256, 0, &[Arg::P(hrow(pb.h.ptr, hc * d)), Arg::P(hrow(pb.mix_a.ptr, 24)), Arg::I(0), Arg::P(hrow(pb.x.ptr, d)), Arg::I(d as i32)])?;
            self.hc_mixes_rows(&l.hc_ffn, hrow(pb.h.ptr, hc * d), hrow(pb.mix_f.ptr, 24), n)?;
            self.rms_rows(hrow(pb.x.ptr, d), &l.ffn_norm, hrow(pb.x.ptr, d), d, n, true)?;
            let t_moe = std::time::Instant::now();
            self.prefill_moe(pb, li, r0, n)?;
            self.prof_mark("prefill packed moe", t_moe)?;
            self.g.launch(self.k["hc_post"], (n as u32, 1, 1), 256, 0, &[Arg::P(hrow(pb.h.ptr, hc * d)), Arg::P(hrow(pb.a.ptr, d)), Arg::P(hrow(pb.mix_f.ptr, 24)), Arg::I(d as i32)])?;
            if wave18c().ship {
                // Wave 18C `ship`: the par-stream shipment read this layer's `x`; finish it before the next layer's
                // attention half (or the head's rows) overwrites `x`
                self.g.bind();
                self.g.wait(pb.ev_x, false)?;
            }
        }
        (self.cur_visit, self.cur_pass, self.cur_lora) = (0, 0, None);
        Ok(())
    }
}

/// Wave 18C `pack_prof` (under DSX_PROF): one packed pass's section times since `before`, in ms. The pass sections
/// (`prefill packed moe` / `attention` / `engram` / `head`) are `prof_mark` entries; the host CPU-job pack and x wait
/// are wall-clock entries from `prefill_moe`, and the MoE's inner sections are its own `prof_mark` entries. `other` is
/// whatever of the pass's wall time the sections do not account for (table/embedding prep, hc/norm scaffolding, side syncs).
fn packed_prof_report(
    prof: &Option<std::collections::BTreeMap<&'static str, f64>>,
    before: &Option<std::collections::BTreeMap<&'static str, f64>>,
    seqs: usize,
    rows: usize,
    total_ms: f64,
) {
    let (Some(p), Some(b)) = (prof, before) else { return };
    let ms = |k: &str| (p.get(k).copied().unwrap_or(0.0) - b.get(k).copied().unwrap_or(0.0)) * 1e3;
    let (moe, attn, eng, head) = (ms("prefill packed moe"), ms("prefill packed attention"), ms("prefill packed engram"), ms("prefill packed head"));
    eprintln!(
        "prefill packed prof: {seqs} seqs, {rows} rows, {total_ms:.0} ms total: moe {moe:.0} ms (router+shared+aux ship {:.0}, expert loops {:.0}, wait aux GPUs + add {:.0}, wait CPU experts {:.0}, cpu job x wait {:.0}, cpu job pack host {:.0} (windows {:.0}, xs copy {:.0})), attention {attn:.0} ms (dense projections {:.0}, per-seq {:.0}; sparse_attn kernel {:.0}, indexer {:.0}), engram {eng:.0} ms, head {head:.0} ms, other/dense {:.0} ms",
        ms("prefill moe . router+shared+aux ship"),
        ms("prefill moe . expert loops"),
        ms("prefill moe . wait aux GPUs + add"),
        ms("prefill moe . wait CPU experts"),
        ms("prefill moe . cpu job x wait"),
        ms("prefill moe . cpu job pack (host)"),
        ms("prefill moe . cpu job windows (host)"),
        ms("prefill moe . cpu job xs copy (host)"),
        ms("prefill packed attention . projections"),
        ms("prefill packed attention . per-seq"),
        ms("prefill . sparse_attn kernel"),
        ms("prefill . indexer"),
        (total_ms - moe - attn - eng - head).max(0.0),
    );
}

/// One Engram layer's rows for the last `tn` tokens of `hist`, in per-token order ([tn][(ngram-1)*heads][dim]).
pub(crate) struct EngramRows {
    eidx: usize,
    rows: Vec<f32>,
    n: usize,
    distinct: usize,
    hash_s: f64,
    gather_s: f64,
}

unsafe extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
}

/// DSX_ENGRAM_WILLNEED=1: queue the kernel's readahead for every Engram row before reading any. Off by default: the 4K
/// prefill gather is already hidden behind the layers, cold-cache A/B runs were 7% faster without it (same logits), and
/// the extra madvise calls cost +0.45 s when they were on. (`engram_gather.rs`'s decode gather has its own switch.)
fn engram_willneed() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("DSX_ENGRAM_WILLNEED").is_ok_and(|v| v == "1"))
}

/// CPUs the gather threads run on: all but the thread that issues GPU work's (a gather thread time-slicing with it delays
/// its kernel launches). The expert pool sleeps during prefill, so everything else is free.
fn gather_cpus() -> &'static [usize] {
    static C: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    C.get_or_init(|| crate::cpu::pool::topology().all_but_main())
}

/// Ask the kernel to read the pages of `row` ahead (madvise WILLNEED: queued, not waited for)
pub(crate) fn willneed(row: &[u8]) {
    const PAGE: usize = 4096;
    let a = row.as_ptr() as usize & !(PAGE - 1);
    let e = (row.as_ptr() as usize + row.len()).div_ceil(PAGE) * PAGE;
    // ignored when it fails (memory that is not a file mapping has nothing to read ahead)
    unsafe { madvise(a as *mut std::ffi::c_void, e - a, 3) };
}

/// Hash the chunk's n-grams, read the distinct rows on 32 plain threads (deep NVMe queue; rayon's pool shares cores
/// with the spinning CPU-expert workers), then expand them back to per-token order. A 4K-token chunk's ~98K rows are
/// all different and mostly not in the page cache. With DSX_ENGRAM_WILLNEED=1 each thread first queues the reads of its
/// whole share; by default it faults its rows in one at a time, and the 32 threads keep the drive's queue deep. They run
/// on every CPU but the GPU-issue thread's (`gather_cpus`).
pub(crate) fn engram_gather(m: &Model, hist: &[i64], tn: usize, eidx: usize) -> Result<EngramRows> {
    let c = &m.cfg;
    let tabs = m.engram.as_ref().ok_or_else(|| anyhow::anyhow!("engram tables not loaded"))?;
    let tab = tabs.layer(eidx, c.engram_dim)?;
    let tab = &tab;
    let hd = c.engram_dim;
    let base = hist.len() - tn; // history index of the chunk's first token
    let per = (c.engram_ngram - 1) * c.engram_heads;
    let t_h = std::time::Instant::now();
    let ids: Vec<u64> = (0..tn).flat_map(|t| m.engram_hashes_for(&hist[..base + t + 1], eidx)).collect();
    let hash_s = t_h.elapsed().as_secs_f64();
    let mut uniq: Vec<u64> = ids.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let mut ubuf = vec![0f32; uniq.len() * hd];
    let nthreads = 32;
    let willneed_on = engram_willneed();
    let cpus = gather_cpus();
    let per_thread = uniq.len().div_ceil(nthreads).max(1);
    std::thread::scope(|sc| {
        for (chunk, idc) in ubuf.chunks_mut(per_thread * hd).zip(uniq.chunks(per_thread)) {
            sc.spawn(move || {
                crate::cpu::pool::pin_to_set(cpus);
                if willneed_on {
                    for &row in idc {
                        willneed(tab.row_bytes(row as usize));
                    }
                }
                for (o, &row) in chunk.chunks_mut(hd).zip(idc) {
                    tab.row(row as usize, o);
                }
            });
        }
    });
    let mut rows = vec![0f32; tn * per * hd];
    for (o, id) in rows.chunks_mut(hd).zip(&ids) {
        let u = uniq.binary_search(id).unwrap();
        o.copy_from_slice(&ubuf[u * hd..(u + 1) * hd]);
    }
    let gather_s = t_h.elapsed().as_secs_f64() - hash_s;
    Ok(EngramRows { eidx, rows, n: ids.len(), distinct: uniq.len(), hash_s, gather_s })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 4096 x 2880 experts: Q8_0 (the worst case the budget is cut from) and IQ2_XXS (Maya-S, ~9.14 MB)
    const Q8: usize = 3 * 4096 * 2880 / 32 * 34;
    const BUDGET: usize = RING_BUDGET_SLOTS * (Q8 + 4096);

    #[test]
    fn the_ring_follows_the_experts_within_the_old_budget() {
        // a Q8_0 model keeps the old four slots; a 2-bit one gets 16 in no more VRAM
        assert_eq!(ring_slots(Q8, BUDGET, MAX_SLOTS).1, 4);
        let (slot, slots) = ring_slots(9_140_000, BUDGET, MAX_SLOTS);
        assert_eq!(slots, 16);
        assert!(slot >= 9_140_000 && slot % 256 == 0 && slot * slots <= BUDGET);
        // the cap lowers it (DSX_PREFILL_RING_SLOTS=4 is the old copy-ahead depth), never past MAX_SLOTS or below 2
        assert_eq!(ring_slots(9_140_000, BUDGET, 4).1, 4);
        assert_eq!(ring_slots(1_000_000, BUDGET, 1000).1, MAX_SLOTS);
        assert_eq!(ring_slots(1_000_000, BUDGET, 0).1, 2);
        // an expert bigger than the budget still gets the two slots that let a copy overlap a compute
        assert_eq!(ring_slots(BUDGET, BUDGET, MAX_SLOTS).1, 2);
    }

    #[test]
    fn the_ring_is_the_copy_ahead_depth_unless_prefetching() {
        // no prefetch (the default): 4 slots, so GPU0 keeps its experts; the env var wins either way
        assert_eq!(ring_cap(None, false), 4);
        assert_eq!(ring_slots(9_140_000, BUDGET, ring_cap(None, false)).1, 4);
        assert_eq!(ring_cap(None, true), MAX_SLOTS);
        assert_eq!((ring_cap(Some(8), false), ring_cap(Some(8), true)), (8, 8));
    }

    #[test]
    fn a_sum_travels_in_slabs_that_tile_its_rows() {
        assert_eq!(sum_slabs(0).count(), 0);
        for n in 1..300 {
            let slabs: Vec<_> = sum_slabs(n).collect();
            assert!(!slabs.is_empty() && slabs.len() <= SUM_SLABS, "n {n}");
            let mut at = 0;
            for (lo, hi) in slabs {
                assert!(lo == at && hi > lo, "n {n}: {lo}..{hi} after {at}");
                at = hi;
            }
            assert_eq!(at, n);
        }
    }

    /// the streamed experts go to the link that frees up first, in expert order: the same picks whether `prefill_prefetch`
    /// makes them ahead of the router (every expert present) or `prefill_moe` after it (the same experts, in the same order)
    #[test]
    fn links_share_the_experts_deterministically() {
        let picks = |bw: Vec<f64>, queued: Vec<f64>, n: usize| {
            let mut p = LinkPlan { streamers: (0..bw.len() - 1).collect(), bw, queued };
            (0..n).map(|_| p.pick(9.0e6)).collect::<Vec<_>>()
        };
        assert_eq!(picks(vec![1.0, 1.0], vec![0.0, 0.0], 6), [0, 1, 0, 1, 0, 1]);
        // a link twice as fast takes twice as many (a tie goes to the lower link), and one that starts with x queued takes fewer
        assert_eq!(picks(vec![2.0, 1.0], vec![0.0, 0.0], 6), [0, 0, 1, 0, 0, 1]);
        assert_eq!(picks(vec![1.0, 1.0], vec![0.0, 2.5e7], 4), [0, 0, 0, 1]);
        // and the same picks every time
        assert_eq!(picks(vec![1.0, 1.0, 0.5], vec![0.0; 3], 20), picks(vec![1.0, 1.0, 0.5], vec![0.0; 3], 20));
    }

    /// every streamed expert goes to exactly one link, in proportion to the link weights: DSX_STREAM_MAIN_W is the main
    /// GPU's weight against a streaming aux GPU's 1.0, so a main weight w takes w / (w + 1) of the experts (0 = the aux GPU
    /// streams alone, the A/B control for the main GPU's share); two equal x16 links default to 1:1
    #[test]
    fn streamed_experts_split_over_the_links_by_weight() {
        let split = |main_w: f64, n: usize| {
            let mut p = LinkPlan { streamers: vec![0], bw: vec![main_w, 1.0], queued: vec![0.0; 2] };
            let mut taken = [0usize; 2];
            for _ in 0..n {
                taken[p.pick(9.0e6)] += 1;
            }
            taken
        };
        for w in [0.5, 0.82, 1.0, 1.22, 2.0] {
            for n in [0, 1, 2, 3, 255, 256, 257, 300] {
                let t = split(w, n);
                assert_eq!(t[0] + t[1], n, "w {w} n {n}: an expert dropped or taken twice");
                assert!((t[0] as f64 - n as f64 * w / (w + 1.0)).abs() <= 1.0, "w {w} n {n}: {t:?}");
            }
        }
        // a zero weight takes nothing, on either side
        assert_eq!(split(0.0, 257), [0, 257]);
        let mut main_only = LinkPlan { streamers: vec![0], bw: vec![1.0, 0.0], queued: vec![0.0; 2] };
        assert!((0..257).all(|_| main_only.pick(9.0e6) == 0));
        // equal x16 links weigh 1 against 1; the x16 + x4 pair the old default was tuned for weighs the main link 2
        // (the weight is read from the environment once: skipped when it is set)
        if std::env::var_os("DSX_STREAM_MAIN_W").is_none() {
            assert_eq!((stream_main_weight(true), stream_main_weight(false)), (1.0, 2.0));
        }
    }

    #[test]
    fn a_packed_pass_puts_the_sequences_that_end_their_prompt_last() {
        // (rows, ends its prompt): two continuing chunks and two final ones, interleaved
        let l = pack_layout(&[(10, true), (20, false), (5, true), (7, false)]);
        assert_eq!(l.order, vec![1, 3, 0, 2], "continuing sequences first, each group in the caller's order");
        assert_eq!(l.off, vec![0, 20, 27, 37]);
        assert_eq!((l.total, l.fin0), (42, 27));
        // none ends its prompt: no decoder rows; all end: the decoder half works on every row
        let none = pack_layout(&[(8, false), (9, false)]);
        assert_eq!((none.total, none.fin0, none.order.clone()), (17, 17, vec![0, 1]));
        let all = pack_layout(&[(8, true), (9, true)]);
        assert_eq!((all.total, all.fin0), (17, 0));
    }

    /// what `prefill_pass` builds for one sequence of `tn` tokens from `p0`
    fn single_tables(p0: usize, tn: usize, w: usize) -> (Vec<i32>, Vec<i32>) {
        let posv: Vec<i32> = (0..tn).map(|t| (p0 + t) as i32).collect();
        let mut widx = vec![-1i32; tn * w];
        for t in 0..tn {
            let p = p0 + t;
            for i in 0..w {
                let q = p as i64 - (w as i64 - 1) + i as i64;
                if q < 0 {
                    continue;
                }
                let q = q as usize;
                widx[t * w + i] = if q >= p0 { (w + q - p0) as i32 } else { (q % w) as i32 };
            }
        }
        (posv, widx)
    }

    #[test]
    fn one_packed_sequence_has_the_tables_of_a_single_pass() {
        for (p0, tn) in [(0, 1), (0, 40), (5, 33), (127, 9), (128, 64), (1000, 200)] {
            assert_eq!(pack_tables(&[(p0, tn, 0)], 128), single_tables(p0, tn, 128), "p0 {p0} tn {tn}");
        }
    }

    #[test]
    fn a_packed_row_names_only_its_own_sequences_rows() {
        let w = 16;
        // three sequences at different positions, one starting inside a ring that has wrapped, laid out back to back
        let seqs = [(0usize, 7usize, 0usize), (40, 12, 7), (3, 5, 19)];
        let (posv, widx) = pack_tables(&seqs, w);
        assert_eq!(posv.len(), 24);
        for &(p0, len, off) in &seqs {
            let own = (w + off) as i32..(w + off + len) as i32;
            for t in 0..len {
                let row = off + t;
                assert_eq!(posv[row], (p0 + t) as i32);
                for (i, &e) in widx[row * w..(row + 1) * w].iter().enumerate() {
                    let q = (p0 + t) as i64 - (w as i64 - 1) + i as i64;
                    if q < 0 {
                        assert_eq!(e, -1, "before position 0 nothing is attended");
                    } else if (q as usize) < p0 {
                        assert_eq!(e, (q as usize % w) as i32, "older than the chunk: the ring slot");
                    } else {
                        // a chunk row of this sequence (never another's), and never ahead of the row itself
                        assert!(own.contains(&e), "row {row} entry {i} = {e} outside its own rows {own:?}");
                        assert_eq!(e, (w + off) as i32 + (q as usize - p0) as i32);
                        assert!(e <= (w + row) as i32, "causal: row {row} reads ahead of itself");
                    }
                }
            }
        }
    }
}

// host-test-begin (nvidia/tools/prefill_opt_host.sh runs this module and the planner above on their own, without the crate)
#[cfg(test)]
mod opt_tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// `n` rows routed to `top_k` of `ne` experts each (distinct per row): per expert its rows (ascending) and a small-integer weight per row
    fn routing(rng: &mut Rng, n: usize, ne: usize, top_k: usize) -> Vec<(Vec<i32>, Vec<f32>)> {
        let mut by = vec![(vec![], vec![]); ne];
        for r in 0..n {
            let mut picked = vec![];
            while picked.len() < top_k {
                let e = rng.below(ne);
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            for e in picked {
                by[e].0.push(r as i32);
                by[e].1.push(1.0 + rng.below(7) as f32);
            }
        }
        by
    }

    /// (expert, tokens, bytes) of the experts that got a token, fewest tokens first (the order `prefill_moe` hands `cpu_share`)
    fn cands(by: &[(Vec<i32>, Vec<f32>)], bytes: f64) -> Vec<(usize, usize, f64)> {
        let mut c: Vec<_> = by
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.0.is_empty())
            .map(|(e, b)| (e, b.0.len(), bytes))
            .collect();
        c.sort_by_key(|c| c.1);
        c
    }

    /// seconds of the layer's longer side for the CPU set `taken` (the CPU's experts, the links carry the rest)
    fn makespan(cand: &[(usize, usize, f64)], taken: &[usize], link_bps: f64, cost: &dyn Fn(usize, usize) -> f64) -> f64 {
        let cpu: f64 = cand.iter().filter(|c| taken.contains(&c.0)).map(|c| cost(c.0, c.1)).sum();
        let link: f64 = cand.iter().filter(|c| !taken.contains(&c.0)).map(|c| c.2 / link_bps).sum();
        cpu.max(link)
    }

    #[test]
    fn the_old_cpu_share_rule_is_what_it_was() {
        // the loop `prefill_moe` had inline before it called cpu_share
        let old = |cand: &[(usize, usize, f64)], link: f64| {
            let mut link_s: f64 = cand.iter().map(|c| c.2 / link).sum();
            let mut cpu_s = 0.0;
            let mut on = vec![];
            for &(e, nt, bytes) in cand {
                let (cc, cl) = (pre_cpu_cost(nt) * 200.0 * 1e-6, bytes / link);
                if cpu_s + cc > link_s - cl {
                    break;
                }
                cpu_s += cc;
                link_s -= cl;
                on.push(e);
            }
            on
        };
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for case in 0..40 {
            let by = routing(&mut rng, 32 + 16 * case, 256, 6);
            let cand = cands(&by, 7.14e6);
            for link in [12e9, 24e9] {
                assert_eq!(
                    cpu_share(&cand, link, |_, nt| pre_cpu_cost(nt) * 200.0 * 1e-6, true),
                    old(&cand, link),
                    "case {case} link {link}"
                );
            }
        }
    }

    #[test]
    fn the_new_cpu_share_never_lengthens_a_layer_and_beats_the_old_rule() {
        let mut rng = Rng(0xD1B5_4A32_D192_ED03);
        let mut took_more = 0;
        for case in 0..60 {
            let n = [32, 128, 256, 512][case % 4];
            let by = routing(&mut rng, n, 256, 6);
            let cand = cands(&by, 7.14e6);
            // every third expert has no R2 shadow and costs what T16's curve says, as `prefill_moe` prices a partly covered layer
            let cost = |e: usize, nt: usize| {
                if e % 3 == 0 {
                    pre_cpu_cost(nt) * 200.0 * 1e-6
                } else {
                    pre_cpu_cost_r2(nt) * 250.0 * 1e-6
                }
            };
            for link in [12e9, 24e9] {
                let new = cpu_share(&cand, link, cost, false);
                let old = cpu_share(&cand, link, cost, true);
                let (m0, mn, mo) = (
                    makespan(&cand, &[], link, &cost),
                    makespan(&cand, &new, link, &cost),
                    makespan(&cand, &old, link, &cost),
                );
                assert!(mn <= m0, "case {case}: the CPU's share must not lengthen the layer ({mn} > {m0})");
                assert!(mn <= mo, "case {case}: the new rule is the old one's prefix and more ({mn} > {mo})");
                assert!(
                    new.len() >= old.len() && new[..old.len()] == old[..],
                    "case {case}: the old rule's experts come first"
                );
                took_more += (new.len() > old.len()) as usize;
            }
        }
        assert!(took_more > 0, "the new rule never took an expert more than the old one");
    }

    #[test]
    fn two_links_halve_what_the_cpu_has_to_beat() {
        let mut rng = Rng(7);
        let by = routing(&mut rng, 256, 256, 6);
        let cand = cands(&by, 7.14e6);
        let cost = |_: usize, nt: usize| pre_cpu_cost_r2(nt) * 250.0 * 1e-6;
        let one = cpu_share(&cand, 12e9, cost, false);
        let two = cpu_share(&cand, 24e9, cost, false);
        assert!(
            !two.is_empty() && two.len() < one.len(),
            "a layer's links streaming twice as fast leave the CPU fewer experts: {} against {}",
            two.len(),
            one.len()
        );
    }

    #[test]
    fn the_r2_curve_is_free_to_two_tokens_and_under_t16s_after() {
        assert_eq!(pre_cpu_cost_r2(1), 1.0);
        assert_eq!(pre_cpu_cost_r2(2), 1.0);
        assert_eq!(pre_cpu_cost(1), 1.0);
        let mut last = 0.0;
        for nt in 1..=64 {
            let (r2, t16) = (pre_cpu_cost_r2(nt), pre_cpu_cost(nt));
            assert!(r2 >= last, "the cost never falls with more tokens: {nt}");
            assert!(nt == 1 || r2 < t16, "R2 is cheaper than T16 from 2 tokens: {nt}: {r2} against {t16}");
            last = r2;
        }
        assert!(
            (pre_cpu_cost(8) - 2.66).abs() < 1e-12 && (pre_cpu_cost(16) - 5.29).abs() < 1e-12,
            "the T16 curve is unchanged"
        );
        // past 16 tokens each curve goes on at the slope of its 8 to 16 interval
        assert!((pre_cpu_cost(24) - (5.29 + 8.0 * (5.29 - 2.66) / 8.0)).abs() < 1e-12);
        assert!((pre_cpu_cost_r2(32) - (3.9 + 16.0 * (3.9 - 2.1) / 8.0)).abs() < 1e-12);
    }

    /// the (expert, row, weight) triples a list of windows holds, sorted
    fn triples(wins: &[CpuWindow]) -> Vec<(usize, usize, u32)> {
        let mut v = vec![];
        for win in wins {
            let t = win.rows.len();
            assert_eq!(win.w.len(), win.ids.len() * t);
            for (i, &e) in win.ids.iter().enumerate() {
                for (s, &r) in win.rows.iter().enumerate() {
                    if win.w[i * t + s] != 0.0 {
                        v.push((e, r, win.w[i * t + s].to_bits()));
                    }
                }
            }
        }
        v.sort();
        v
    }

    #[test]
    fn packed_windows_hold_every_expert_row_once_and_each_expert_in_one_window() {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for (n, mw) in [(32, 16), (256, 16), (256, 32), (512, 32), (100, 7)] {
            let by = routing(&mut rng, n, 256, 6);
            // the CPU takes the experts with the fewest tokens, and one with more than a window's rows
            let cpu: Vec<usize> = cands(&by, 1.0)
                .iter()
                .take(90)
                .map(|c| c.0)
                .chain(std::iter::once(by.iter().position(|b| b.0.len() > mw).unwrap_or(0)))
                .collect();
            let mut cpu = cpu;
            cpu.sort();
            cpu.dedup();
            let ex: Vec<(usize, &[i32], &[f32])> = cpu.iter().map(|&e| (e, &by[e].0[..], &by[e].1[..])).collect();
            let wins = pack_cpu_windows(&ex, mw);
            let mut want: Vec<(usize, usize, u32)> = ex
                .iter()
                .flat_map(|&(e, rows, w)| rows.iter().zip(w).map(move |(&r, x)| (e, r as usize, x.to_bits())))
                .collect();
            want.sort();
            assert_eq!(triples(&wins), want, "n {n} mw {mw}: every (expert, row, weight) of the CPU, once");
            for win in &wins {
                assert!(win.rows.len() <= mw && !win.rows.is_empty(), "a window holds at most {mw} rows");
                let mut r = win.rows.clone();
                r.sort();
                r.dedup();
                assert_eq!(r.len(), win.rows.len(), "a window's rows are distinct (scatter_add writes one row once)");
            }
            for &(e, rows, _) in &ex {
                let k = wins.iter().map(|w| w.ids.iter().filter(|&&i| i == e).count()).sum::<usize>();
                assert_eq!(k, rows.len().div_ceil(mw), "expert {e}: one window per {mw} rows");
            }
            assert_eq!(wins, pack_cpu_windows(&ex, mw), "deterministic");
            // windows are filled, not one per expert: the rows of all the experts, mw to a window, give the fewest there could be
            let pairs: usize = ex.iter().map(|e| e.1.len()).sum();
            assert!(
                wins.len() <= pairs.div_ceil(mw) * 3 / 2 + 1,
                "n {n} mw {mw}: {} windows for {pairs} (expert, row) pairs",
                wins.len()
            );
        }
    }

    /// what the CPU does for window `win`: out[row] += weight * f(expert, row) over its experts, in exact integers
    fn run(win: &CpuWindow, out: &mut [i64], f: &dyn Fn(usize, usize) -> i64, rows_of: &dyn Fn(usize) -> usize) {
        let t = win.rows.len();
        for (i, &e) in win.ids.iter().enumerate() {
            for (s, &r) in win.rows.iter().enumerate() {
                let w = win.w[i * t + s];
                if w != 0.0 {
                    out[rows_of(s)] += w as i64 * f(e, r);
                }
            }
        }
    }

    #[test]
    fn packed_windows_sum_to_what_row_windows_sum_to() {
        let mut rng = Rng(0x0F0F_1234_ABCD_9876);
        let f = |e: usize, r: usize| ((e * 131 + r * 7) % 1000) as i64 - 500;
        for (n, mw) in [(64, 32), (256, 32), (256, 16)] {
            let by = routing(&mut rng, n, 128, 6);
            let cpu: Vec<usize> = cands(&by, 1.0).iter().take(50).map(|c| c.0).collect();
            let ex: Vec<(usize, &[i32], &[f32])> = cpu.iter().map(|&e| (e, &by[e].0[..], &by[e].1[..])).collect();
            // the row windows of the old job: 16 consecutive rows, each expert with a row in it
            let mut old = vec![0i64; n];
            for t0 in (0..n).step_by(16) {
                let t = 16.min(n - t0);
                let rows: Vec<usize> = (t0..t0 + t).collect();
                let (mut ids, mut w) = (vec![], vec![]);
                for &(e, er, ew) in &ex {
                    if er.iter().any(|&r| (r as usize) >= t0 && (r as usize) < t0 + t) {
                        let mut row = vec![0f32; t];
                        for (&r, &x) in er.iter().zip(ew) {
                            if (r as usize) >= t0 && (r as usize) < t0 + t {
                                row[r as usize - t0] = x;
                            }
                        }
                        ids.push(e);
                        w.extend(row);
                    }
                }
                run(&CpuWindow { rows: rows.clone(), ids, w }, &mut old, &f, &|s| t0 + s);
            }
            // the packed job: each window's sums go to the rows its x rows came from
            let mut packed = vec![0i64; n];
            for win in pack_cpu_windows(&ex, mw) {
                let rows = win.rows.clone();
                run(&win, &mut packed, &f, &|s| rows[s]);
            }
            assert_eq!(packed, old, "n {n} mw {mw}");
        }
    }

    #[test]
    fn packing_cuts_the_passes_over_the_cpus_experts() {
        // a pass = one expert in one window: what the CPU reads from DRAM
        let mut rng = Rng(0xBADC_0FFE_E0DD_F00D);
        for n in [128usize, 256, 512] {
            let by = routing(&mut rng, n, 256, 6);
            let cand = cands(&by, 1.0);
            let cpu: Vec<usize> = cand.iter().take(cand.len() / 2).map(|c| c.0).collect();
            let ex: Vec<(usize, &[i32], &[f32])> = cpu.iter().map(|&e| (e, &by[e].0[..], &by[e].1[..])).collect();
            let old: usize = ex
                .iter()
                .map(|&(_, rows, _)| {
                    (0..n)
                        .step_by(16)
                        .filter(|&t0| rows.iter().any(|&r| (r as usize) >= t0 && (r as usize) < t0 + 16))
                        .count()
                })
                .sum();
            let new: usize = pack_cpu_windows(&ex, 32).iter().map(|w| w.ids.len()).sum();
            assert_eq!(new, ex.len(), "every expert of at most 32 rows is read once");
            assert!(new * 3 < old * 2, "n {n}: {new} passes against {old} (at least a third fewer)");
        }
    }

    /// DSX_WAVE17P words: `0` none, unset / `1` / `all` the verified defaults, else the listed ones.
    #[test]
    fn wave17p_parse_words() {
        let none = Wave17p::default();
        assert_eq!(wave17p_parse(None), WAVE17P_DEFAULT);
        assert_eq!(wave17p_parse(Some("1")), WAVE17P_DEFAULT);
        assert_eq!(wave17p_parse(Some("all")), WAVE17P_DEFAULT);
        assert_eq!(wave17p_parse(Some("0")), none);
        assert_eq!(wave17p_parse(Some("off")), none);
        assert_eq!(wave17p_parse(Some("prefetch")), Wave17p { prefetch: true, ..none });
        assert_eq!(wave17p_parse(Some("bw")), Wave17p { bw: true, ..none });
        assert_eq!(wave17p_parse(Some("r2n")), Wave17p { r2n: true, ..none });
        assert_eq!(wave17p_parse(Some("pack")), Wave17p { pack: true, ..none });
        assert_eq!(wave17p_parse(Some("prefetch,bw,r2n,pack")), Wave17p { prefetch: true, bw: true, r2n: true, pack: true });
        assert_eq!(wave17p_parse(Some("bw, r2n")), Wave17p { bw: true, r2n: true, ..none });
        assert_eq!(wave17p_parse(Some("bogus")), none);
        // the shipped default is the r2n word alone
        assert_eq!(WAVE17P_DEFAULT, Wave17p { r2n: true, ..none });
    }

    /// DSX_WAVE18C words: `0` none, unset / `1` / `all` the verified defaults, else the listed ones
    #[test]
    fn wave18c_parse_words() {
        let none = Wave18c::default();
        assert_eq!(wave18c_parse(None), WAVE18C_DEFAULT);
        assert_eq!(wave18c_parse(Some("1")), WAVE18C_DEFAULT);
        assert_eq!(wave18c_parse(Some("all")), WAVE18C_DEFAULT);
        assert_eq!(wave18c_parse(Some("0")), none);
        assert_eq!(wave18c_parse(Some("off")), none);
        assert_eq!(wave18c_parse(Some("ship")), Wave18c { ship: true, ..none });
        assert_eq!(wave18c_parse(Some("pack")), Wave18c { pack: true, ..none });
        assert_eq!(wave18c_parse(Some("pack_prof")), Wave18c { pack_prof: true, ..none });
        assert_eq!(wave18c_parse(Some("ship,pack")), Wave18c { ship: true, pack: true, ..none });
        assert_eq!(wave18c_parse(Some(" ship , pack_prof ")), Wave18c { ship: true, pack_prof: true, ..none });
        assert_eq!(wave18c_parse(Some("bogus")), none);
        assert!(WAVE18C_DEFAULT.ship && !WAVE18C_DEFAULT.pack && WAVE18C_DEFAULT.pack_prof);
    }

    /// DSX_WAVE19C words: `0` none, unset / `1` / `all` the verified defaults, else the listed ones
    #[test]
    fn wave19c_parse_words() {
        let none = Wave19c::default();
        assert_eq!(wave19c_parse(None), WAVE19C_DEFAULT);
        assert_eq!(wave19c_parse(Some("1")), WAVE19C_DEFAULT);
        assert_eq!(wave19c_parse(Some("all")), WAVE19C_DEFAULT);
        assert_eq!(wave19c_parse(Some("0")), none);
        assert_eq!(wave19c_parse(Some("off")), none);
        assert_eq!(wave19c_parse(Some("auxilv")), Wave19c { auxilv: true, ..none });
        assert_eq!(wave19c_parse(Some("linkfix")), Wave19c { linkfix: true, ..none });
        assert_eq!(wave19c_parse(Some("calib")), Wave19c { calib: true, ..none });
        assert_eq!(wave19c_parse(Some("auxilv,linkfix,calib")), Wave19c { auxilv: true, linkfix: true, calib: true });
        assert_eq!(wave19c_parse(Some(" calib , auxilv ")), Wave19c { auxilv: true, calib: true, ..none });
        assert_eq!(wave19c_parse(Some("bogus")), none);
        assert!(WAVE19C_DEFAULT.auxilv && WAVE19C_DEFAULT.linkfix && WAVE19C_DEFAULT.calib);
    }

    /// the aux interleave keeps both lists' order and spreads the streamed entries evenly among the residents
    #[test]
    fn interleave_aux_spans_spreads() {
        let res: Vec<(usize, usize, usize)> = (0..10).map(|i| (i, 0, 1)).collect();
        let strm: Vec<(usize, usize, usize)> = (100..104).map(|i| (i, 0, 2)).collect();
        let out = interleave_aux_spans(res.clone(), strm.clone());
        assert_eq!(out.len(), 14);
        assert_eq!(out.iter().filter(|x| x.0 < 100).copied().collect::<Vec<_>>(), res);
        assert_eq!(out.iter().filter(|x| x.0 >= 100).copied().collect::<Vec<_>>(), strm);
        assert_eq!(out.iter().enumerate().filter(|(_, x)| x.0 >= 100).map(|(i, _)| i).collect::<Vec<_>>(), vec![3, 6, 10, 13]);
        assert_eq!(interleave_aux_spans(vec![], strm.clone()), strm);
        assert_eq!(interleave_aux_spans(res.clone(), vec![]), res);
        assert_eq!(interleave_aux_spans(vec![], vec![]), vec![]);
        let one = vec![(7usize, 0, 1)];
        assert_eq!(interleave_aux_spans(one.clone(), strm[..1].to_vec()), vec![one[0], strm[0]]);
    }

    /// the fixed link-side tail moves the CPU balance toward more CPU experts (and is a no-op at 0)
    #[test]
    fn cpu_share_tail_moves_toward_cpu() {
        let cand: Vec<(usize, usize, f64)> = (0..10).map(|i| (i, i + 1, 10e6)).collect();
        let cost = |_: usize, nt: usize| nt as f64 * 1e-4;
        let base = cpu_share(&cand, 20e9, cost, false);
        assert_eq!(cpu_share_tail(&cand, 20e9, cost, 0.0, false), base);
        let more = cpu_share_tail(&cand, 20e9, cost, 5e-3, false);
        assert!(more.len() > base.len(), "tail should let the CPU take more experts: {} vs {}", more.len(), base.len());
    }

    /// the parallel CPU-job x copy writes the same rows, in the same order, as the serial copy (repeated rows included)
    #[test]
    fn packed_rows_x_matches_the_serial_copy() {
        let d = 37;
        let xsrc: Vec<f32> = (0..50 * d).map(|i| (i as f64 * 0.25) as f32).collect();
        let rows = [3usize, 17, 3, 0, 49, 17, 2, 48, 1, 3, 17, 49, 5, 5, 5];
        let want: Vec<f32> = rows.iter().flat_map(|&r| xsrc[r * d..(r + 1) * d].iter().copied()).collect();
        assert_eq!(pack_rows_x_par(&rows, &xsrc, d), want);
        assert_eq!(pack_rows_x_par(&[7usize], &xsrc, d), xsrc[7 * d..8 * d]);
        assert_eq!(pack_rows_x_par(&[], &xsrc, d), Vec::<f32>::new());
    }

    /// the n-scaled R2 cost and link aggregate: flat below 1024 rows, 200 us / 9.06/11.67 x at 4096, linear between
    #[test]
    fn wave17p_row_scaling() {
        assert_eq!(r2_rows_scale(150.0, 1), 150.0);
        assert_eq!(r2_rows_scale(150.0, 1024), 150.0);
        assert_eq!(r2_rows_scale(150.0, 4096), 200.0);
        assert_eq!(r2_rows_scale(150.0, 8192), 200.0);
        assert!((r2_rows_scale(150.0, 2560) - 175.0).abs() < 1e-9);
        assert_eq!(link_agg_rows(24e9, 512), 24e9);
        assert_eq!(link_agg_rows(24e9, 1024), 24e9);
        assert!((link_agg_rows(24e9, 4096) - 24e9 * 9.06 / 11.67).abs() < 1.0);
        assert_eq!(link_agg_rows(24e9, 8192), link_agg_rows(24e9, 4096));
    }
}
// host-test-end
