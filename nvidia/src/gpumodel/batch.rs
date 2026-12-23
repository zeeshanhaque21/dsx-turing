//! Continuous-batching GPU decode path (`B <= MAX_BATCH = 32` concurrent sequences) with O(1) zero-copy KV slot swaps.
//!
//! Each active request owns a [`KvSlot`] holding its own per-layer window rings, compressed KV cache,
//! indexer key cache, compressor carry state, Engram token history, and position counter (~58 MB VRAM
//! per 16K-context slot on DeepSeek-V4.1-Flash, i.e., ~0.46 GB for 8 concurrent 16K streams and ~1.8 GB for 32).
//!
//! * Prefill chunks (`P-steps`) and single-stream decode (`B == 1`) perform an O(1) pointer swap
//!   ([`GpuModel::swap_slot`]) so `B == 1` gets full Hybrid Dense-TP2 at zero overhead.
//! * Multi-stream decode (`2 <= B <= MAX_BATCH`) runs [`GpuModel::decode_batch_step`]:
//!   - Batched dense GEMMs (`q_a`, `q_b`, `kv`, `o_a`, `o_b`, `engram_kv`, `head`, `gate_w`) read
//!     dense weights once per tile of 8 streams (`MAXT`: the kernels' accumulator width; `gemv_q8_imma75` / `gemv_q5g4` /
//!     `gemv_q5s8`), so once for all streams up to 8 and `ceil(B / 8)` times beyond. Q6 planes (and the shared expert's) are the
//!     exception: from 4 streams (`DSX_Q6K_HMMA`) one fused f16 tensor-core GEMM (`GpuModel::gemv_q6k_hmma`) reads them once for all
//!     `B <= MAX_BATCH`.
//!   - Per-stream KV compression and indexer run per stream; the window stores (`kv_norm_rope_store_batch`: one launch for
//!     all streams) and the attention (`sparse_attn_tile75_batch` + `sparse_attn_merge_rf_batch`: one launch each per chunk
//!     of 8 streams) take every stream's `KvSlot` pointers from per-layer descriptors (`AttnDesc`), in place of three
//!     launches per stream and layer. `DSX_BATCH_ATTN=0` restores the per-stream launches.
//!   - Routed + shared MoE runs through `moe_fast_t(li, x, a, B)` across GPU0 + GPU1 + Broadwell AVX2
//!     multi-token CPU worker (where `nt=4` costs only 1.54x of `nt=1`!). The GPUs' resident experts run in one pass over
//!     all B tokens (`GpuExperts::run_device_fast`: `moe_gu_fast32` / `moe_down_fast32` walk the groups of 8 tokens inside
//!     a block, 5 launches a layer instead of 4 per tile; `DSX_MOE_BATCH32=0` runs tiles of 8 again), the CPU's in one
//!     `CpuMoe::forward` over all B tokens (an expert once, its tokens in tiles of 8 per row slab: `qdot::dot_rows_sel`;
//!     under `DSX_DEFER=R` once per set, the experts of ranks below R and the deferred ones are two `forward` calls, so an
//!     expert picked at both kinds of rank is read twice).
//!   - No host sync inside the pass: step inputs are staged in pinned memory and uploaded asynchronously, and the Engram
//!     rows of all streams are gathered by a helper thread while layer 0 runs (the only sync is the readback: 8 bytes a stream, or a logits row for a stream that wants it; `decode_batch_step_read`).
//!
//! Parity: row `i` of a batch is bit-identical to the single-token `step` of the same stream (same placement, same
//! kernels per row, and the hyper-connection dots reduced in the decode order: see `hc_mixes_dec`). The one exception is
//! the fused f16 Q6 GEMM (`GpuModel::gemv_q6k_hmma`, from `DSX_Q6K_HMMA_MIN_M` = 4 streams, only on sm_75 with Q6 planes):
//! it rounds x to f16, so a step of that many streams or more differs from `step` (and from a smaller step) in the
//! last bits (nrms ~3e-4 per GEMM), while its own rows stay identical in any such step. `DSX_Q6K_HMMA=0` restores the
//! exact parity. With `DSX_WAVE14A` on (default), a chunk of streams whose grid fills the SMs takes the attention's
//! 32-row split partition (`batch_attn_splits`) in place of the single-token path's 16-row one: the split boundaries
//! and with them the last bits of the online-softmax sums and the merge differ (before the fake-FP8 round ~1e-7
//! relative), so those rows are not bit-identical to `step` or to a smaller batch; `DSX_WAVE14A=0` restores the
//! 16-row partition, and `DSX_ATTN_TILE16=0` runs both paths on 32-row splits. With `DSX_WAVE16B` on (default
//! `WAVE16B_WIN`), the batched attention stores each split's numerator normalized by the split's l as half (`part16`: the
//! same sums before the 16-bit rounding, nrms ~2e-4 of the partial numerators and of the merged a / L; the fake-FP8
//! epilogue's coarse rounding then moves a few output values by one e4m3 step), and takes the 32-row split partition from
//! one wave of the tile kernel (`split32`, 3 blocks per SM in place of Wave 14A's two): the 152-token prompt's rows
//! 221..329 halve their splits. Neither is bit-identical to `step` or to a smaller batch; `DSX_WAVE16B=0` restores the
//! d8e921f kernels and partition.

use anyhow::{Result, anyhow, ensure};

use super::{ATTN_SPLITS_MAIN, ActRows, GpuModel, RowResidual, wave10_fuse, wave18b, wave19b};
use crate::gguf::GType;
use crate::gpu::{Arg, Buf, HostBuf, Kernel};
use crate::handoff::MAX_BATCH;
use crate::model::Model;
use crate::topk::{BATCH_PACK, BatchRow};

/// Streams one Wave 18B `compb` `gemv_q8r_sk1_batch` launch holds (`COMP_BATCH_PACK` in kernels/wave18b_kernels.cuh;
/// the kernel takes the 8 (x, y) pairs as scalar pointer arguments).
const COMP_BATCH: usize = 8;

/// Wave 5: batched multi-stream speculative verification (`GpuModel::verify_batch`). A child module (its file sits beside
/// this one) so it reads `BatchScratch`'s buffers and the helpers below without widening their visibility.
#[path = "batch_spec.rs"]
pub mod spec;

/// Per-layer persistent KV state owned by one concurrent sequence slot.
pub struct SlotLayer {
    pub window: Buf,
    pub comp_cache: Option<Buf>,
    pub idx_cache: Option<Buf>,
    pub comp_state: Option<(Buf, Buf)>,
    pub n_comp: usize,
    pub n_idx: usize,
}

/// Complete persistent decode state of one concurrent sequence in GPU0 VRAM.
pub struct KvSlot {
    pub layers: Vec<SlotLayer>,
    pub pos: usize,
    pub engram_hist: Vec<i64>,
    pub comp_src: usize,
    pub idxk_src: usize,
    pub topk_k: usize,
    pub comp_idx: Buf,
    pub keep: Buf,
    pub vram_bytes: usize,
}

impl KvSlot {
    /// Allocate a fresh KV slot on GPU0 for up to `max_ctx` tokens.
    pub fn new(gm: &GpuModel, max_ctx: usize) -> Result<Self> {
        let m = gm.m;
        let c = &m.cfg;
        let g = &gm.g;
        let mut layers = Vec::with_capacity(c.n_layers);
        let mut vram_bytes = 0usize;
        for (li, l) in m.layers.iter().enumerate() {
            let ratio = l.ratio.max(1);
            let is_src = c.kv_sources.contains(&li);
            let window = g.alloc_zeroed(c.window * c.head_dim * 2)?;
            let comp_cache = if is_src {
                Some(g.alloc_zeroed((max_ctx / ratio + 1) * c.head_dim * 2)?)
            } else {
                None
            };
            let idx_cache = if is_src {
                Some(g.alloc_zeroed((max_ctx / ratio + 1) * c.idx_dim * 2)?)
            } else {
                None
            };
            let comp_state = if is_src && ratio > 1 {
                Some((g.alloc_zeroed(ratio * c.head_dim * 4)?, g.alloc_zeroed(ratio * c.head_dim * 4)?))
            } else {
                None
            };
            vram_bytes += window.bytes
                + comp_cache.as_ref().map_or(0, |b| b.bytes)
                + idx_cache.as_ref().map_or(0, |b| b.bytes)
                + comp_state.as_ref().map_or(0, |(a, b)| a.bytes + b.bytes);
            layers.push(SlotLayer { window, comp_cache, idx_cache, comp_state, n_comp: 0, n_idx: 0 });
        }
        let comp_idx = g.alloc_zeroed(c.idx_topk * 4)?;
        let keep = g.alloc_zeroed(max_ctx / c.cand_block + 1)?;
        vram_bytes += comp_idx.bytes + keep.bytes;
        Ok(Self {
            layers,
            pos: 0,
            engram_hist: Vec::with_capacity(max_ctx.min(4096)),
            comp_src: 0,
            idxk_src: 0,
            topk_k: 0,
            comp_idx,
            keep,
            vram_bytes,
        })
    }

    /// GPU0 VRAM one slot takes at `max_ctx`, as the device counts it: every buffer `new` allocates, each rounded as `cuMemAlloc`
    /// rounds it (`vram::dev_alloc`). The packed sum was 24.5% low at 32 slots (1913.7 against 2382.4 MB), and the reserve sized
    /// from it came out of the headroom.
    pub fn estimate_bytes(m: &crate::model::Model, max_ctx: usize) -> usize {
        let c = &m.cfg;
        let ratios: Vec<usize> = m.layers.iter().map(|l| l.ratio).collect();
        super::vram::SlotShape { window: c.window, head_dim: c.head_dim, idx_dim: c.idx_dim, idx_topk: c.idx_topk, cand_block: c.cand_block, ratios: &ratios, sources: &c.kv_sources }
            .device_bytes(max_ctx)
    }

    /// Reset sequence counters so this slot can serve a new request without reallocating VRAM.
    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.n_comp = 0;
            l.n_idx = 0;
        }
        self.pos = 0;
        self.engram_hist.clear();
        self.comp_src = 0;
        self.idxk_src = 0;
        self.topk_k = 0;
    }
}

/// Dedicated scratch buffers on GPU0 for batched decode steps of up to `rows <= MAX_BATCH` streams (about 1 MB a row of
/// DeepSeek V4, half of it the logits), plus the pinned host staging that feeds them.
pub struct BatchScratch {
    h: Buf,       // [rows][hc * dim] f32
    x: Buf,       // [rows][dim] f32
    a: Buf,       // [rows][dim] f32
    qr: Buf,      // [rows][q_lora] f32
    q: Buf,       // [rows][nh * hd] f32
    kv: Buf,      // [rows][hd] f32
    o: Buf,       // [rows][nh * hd] f32
    r: Buf,       // [rows][o_groups * o_lora] f32
    iq: Buf,      // [rows][idx_heads * idx_dim] f32: the indexer's queries of an indexer layer, every stream's row at once
    iw: Buf,      // [rows][idx_heads] f32: each stream's scaled idx_proj weights (Wave 16A `idx`'s `indexer_score_batch` argument)
    mix_a: Buf,   // [rows][24] f32
    /// [2][rows][24] f32: layer `li`'s ffn mixes are half `li % 2` (`mix_f(li)`), so the previous layer's, whose post weights
    /// DSX_DEFER's deferred CPU experts need one layer later, are intact in the other half
    mix_f: Buf,
    pos: Buf,     // [rows] i32
    tokp: Buf,    // [rows][256] i32
    eng_in: Buf,  // [rows][(ngram - 1) * heads * edim] f32
    eng_kv: Buf,  // [rows][(hc + 1) * dim] f32
    logits: Buf,  // [rows][vocab] f32
    hc_part: Buf, // [rows][25][HC_SPLITS] f32: split partial dots of the hyper-connection mixes
    hc_cnt: Buf,  // [rows] u32: `hc_part_fin`'s arrival counters (zero between launches: the last block of a row puts its counter back)
    /// [n_layers][rows] [`AttnDesc`]: layer `li`'s per-stream attention descriptors (the batched attention kernels' view of
    /// every stream's KV slot), uploaded from `attn_host` once per layer (DSX_WAVE12C=0 or merge), or stored by the window-store launch from its argument (`wave12c`)
    attn: Buf,
    /// [rows] [`SampleDraw`], then [rows][2] u32 (token, non-finite flag): the device side of `sample_f32_batch` (draws up, picks back)
    samp: Buf,
    /// pinned: `samp`'s layout again, the draws the host writes and the picks it reads
    samp_host: HostBuf,
    /// pinned: `attn`'s staging, one region per layer so the async uploads of a step never see a later layer's writes (with the Wave 12C window store the
    /// launch's argument is copied from it instead: nothing is uploaded)
    attn_host: HostBuf,
    /// pinned: the step's inputs, laid out as [`Stage`]
    stage: HostBuf,
    /// streams the buffers hold (`new`'s `rows`)
    rows: usize,
    /// elements of `Stage::h` (rows * hc * dim)
    n_h: usize,
    /// pinned: every Engram layer's rows for the active streams, [engram layer][stream][(ngram - 1) * heads * edim] f32
    eng_host: HostBuf,
    /// the Wave 12C kernels `DSX_WAVE12C` asks for: (`sparse_attn_merge_rf_batch12c`, `kv_norm_rope_store_batch12c`)
    k12c: (Option<Kernel>, Option<Kernel>),
    /// the Wave 16B kernels `DSX_WAVE16B` asks for: the 16-bit split-partial tile and merge, and the spill-free tile
    k16b: Wave16bKernels,
}

/// Wave 16B kernels (`DSX_WAVE16B`), each present only when its word asked for it: `tile16` + `merge16` (16-bit split
/// partials) and `tile_ns` / `tile16_ns` (the spill-free pass loop, with the float or the 16-bit partials).
#[derive(Clone, Copy, Default)]
struct Wave16bKernels {
    tile16: Option<Kernel>,
    merge16: Option<Kernel>,
    tile_ns: Option<Kernel>,
    tile16_ns: Option<Kernel>,
}

/// DSX_BATCH_PROF=1: one line per batched decode step (wall time, CPU worker busy / wait, picks, expert reads)
fn batch_prof() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("DSX_BATCH_PROF").is_ok_and(|v| v == "1"))
}

/// DSX_ADAPT_FLUSH=1 (read once): a batched step waits for every in-flight expert replacement before it starts, as it did
/// before replacements were left to copy during the step (the A/B baseline).
fn adapt_flush_per_step() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_ADAPT_FLUSH").is_ok_and(|v| v == "1"))
}

/// DSX_BATCH_ATTN=0 (read once): the per-stream attention launches (`kv_norm_rope_store`, `sparse_attn_tile75`,
/// `sparse_attn_merge_rf` once per stream and layer) of the step before the batched kernels. Default: one launch of each
/// per layer (the tile and merge per chunk of `MAXT` streams, the size of the split-partials buffer).
fn batch_attn() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_BATCH_ATTN").map_or(true, |v| v != "0"))
}

/// DSX_WAVE14A (read once; default `1`): the Wave 14A changes of the batched decode step, as (split, kernel): `1` both, `0` neither (the
/// Milestone 12BC baseline, the A/B switch), `split` or `kernel` one of them, to tell their gains apart:
/// * Attention splits: a chunk of streams that still gives the tile kernel at least two waves of its 3 blocks per SM runs 32-row splits
///   (`batch_attn_splits`: `ceil(rows / 32)` in place of `attn_splits`' `ceil(rows / 16)`). `sparse_attn_tile75_batch` already takes a split
///   count sized for 32-row tiles (two 16-row passes with the online-softmax rescale between them), so the split partials it writes and the
///   merge reads are halved (at B = 8, 640 rows: 20 splits, 21.1 MB of fp32 partials in place of 40 splits and 42.1 MB). The split boundaries
///   differ from the 16-row partition, so those rows' attention output matches the single-token step to the last bits of the online-softmax
///   sums, not bit for bit (`tests/gpu_wave14a.rs`); with `DSX_ATTN_TILE16=0` both paths already use 32-row splits and nothing changes.
/// * `hc_part_fin14a` for `hc_part_fin` from B = 4 rows (`hc_part_fin14a_for`): 8 dots per block (4 groups of 8 dots, the last the sum of
///   squares) in place of 1: each block's h slice is read once for its 8 dots (4 reads of h a row in place of 25), the same partials and the
///   same bits. Below B = 4 the 4-block grid underfills the SMs (13.4 us a call against 9.0 at B = 1, 15.4 against 15.9 at B = 4, 20.1
///   against 25.2 at B = 8; `tests/gpu_wave14a.rs` `hc_part_fin_cost`; in situ nsys at B = 8: 1.72 against 2.07 ms a step, 80 calls).
fn wave14a() -> (bool, bool) {
    static ON: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave14a_parse(std::env::var("DSX_WAVE14A").ok().as_deref()))
}

/// `DSX_WAVE14A` word to (split, kernel): `0` neither, `split` splits only, `kernel` the kernel only, anything else (incl. unset and `1`) both.
fn wave14a_parse(v: Option<&str>) -> (bool, bool) {
    match v {
        Some("0") => (false, false),
        Some("split") => (true, false),
        Some("kernel") => (false, true),
        _ => (true, true),
    }
}

/// `hc_part_fin14a` for `hc_part_fin` only from B = 4 rows and with the kernel switch on: at B = 1 its 4 x 1 x 8 = 32 blocks underfill the
/// 68 SMs (gpu_wave14a: 13.4 us a call against 9.0; B = 4: 15.4 against 15.9; B = 8: 20.1 against 25.2).
fn hc_part_fin14a_for(batch: usize, kernel_on: bool) -> bool {
    kernel_on && batch >= 4
}

/// Splits of a batched stream's `rows` attention rows: `s16` is the 16-row partition `attn_splits` gives. With Wave 14A on, the 32-row
/// partition `ceil(rows / 32)` when the chunk's tile grid (`chunk_streams` streams x `head_blocks` blocks of 16 heads x `s32` splits) still
/// holds two waves of the tile kernel's 3 blocks per SM, else `s16`. `s16 <= s32` (already 32-row splits, or a shape `attn_splits` gives 32-row
/// tiles) keeps `s16`, so only the 16-row partitions change.
fn batch_attn_splits(rows: usize, s16: usize, chunk_streams: usize, head_blocks: usize, sms: usize) -> usize {
    batch_attn_splits_gate(rows, s16, chunk_streams, head_blocks, 2 * 3 * sms.max(1))
}

/// `batch_attn_splits` with the tile-grid block threshold explicit (`gate`): the 32-row partition `ceil(rows / 32)` when
/// the chunk's tile grid (`chunk_streams` x `head_blocks` 16-head blocks x `s32` splits) reaches `gate` blocks, a partition
/// that is already 32-row (`s16 <= s32`) unchanged. Wave 14A passes two waves of 3 blocks per SM (`408`); Wave 16B's
/// `split32` passes one (`3 * sms`, 204), or whatever `DSX_WAVE16B_SPLIT_GATE` says.
fn batch_attn_splits_gate(rows: usize, s16: usize, chunk_streams: usize, head_blocks: usize, gate: usize) -> usize {
    let s32 = rows.div_ceil(32).max(1);
    if s16 <= s32 {
        s16
    } else if chunk_streams * head_blocks * s32 >= gate {
        s32
    } else {
        s16
    }
}

/// DSX_WAVE16B (read once; default `1` = the winning subset, [`WAVE16B_WIN`]): the Wave 16B changes of the batched
/// attention, as (part16, split32, spill). Words (comma or `+` separated): `0` none (the d8e921f baseline, the A/B switch);
/// `part16`, `split32`, `spill` one each; `1` or `all` the winning subset.
/// * `part16`: the tile writes each split's numerator normalized by that split's l as half (`sparse_attn_tile75_batch16`:
///   a row is hd halfs of acc / l then m, l as f32, hd * 2 + 8 bytes in place of (hd + 2) * 4), and
///   `sparse_attn_merge_rf_batch12c16` reads it back as half2 and multiplies by l_z * f_z, the same sum before the 16-bit
///   rounding of acc / l. Halves the attention's partial round trip through DRAM (724.5 MB written + 724.5 MB read a step
///   at B = 8, 16-row splits on the 152-token prompt).
/// * `split32`: `batch_attn_splits_gate` takes the 32-row partition from one wave of the tile kernel's 3 blocks per SM
///   (`wave16b_split_gate`: 3 * sms, 204) in place of Wave 14A's two waves (408): a 152-token B = 8 prompt (rows 221..329)
///   runs half the splits and writes and reads half the partials. `DSX_WAVE16B_SPLIT_GATE=N` overrides the gate for
///   screening (`0` = always 32-row when finer splits exist).
/// * `spill`: `sparse_attn_tile75_batch_ns` (and `sparse_attn_tile75_batch16_ns`) restructure the pass loop so ptxas needs no
///   stack slot (0 B spill in place of 8 B, same 80 registers and 3 blocks / SM), same arithmetic and same partials.
fn wave16b() -> (bool, bool, bool) {
    static ON: std::sync::OnceLock<(bool, bool, bool)> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave16b_parse(std::env::var("DSX_WAVE16B").ok().as_deref()))
}

/// The subset `DSX_WAVE16B=1` (and unset) selects: set from the in-situ screen of the words (`logs/wave16b-hw/RESULTS.md`):
/// each word won on its own (tile + merge ms/step at B = 8 static same-routing, 40 layers: baseline 4.173 + 1.877 =
/// 6.050, part16 3.255 + 1.016 = 4.271, split32 3.438 + 1.033 = 4.471, spill 3.945 + 1.884 = 5.829; all three together
/// 3.024 + 0.490 = 3.514).
const WAVE16B_WIN: (bool, bool, bool) = (true, true, true);

/// `DSX_WAVE16B` words to (part16, split32, spill).
fn wave16b_parse(v: Option<&str>) -> (bool, bool, bool) {
    let Some(s) = v else { return WAVE16B_WIN };
    let mut w = (false, false, false);
    for word in s.split(|c| c == ',' || c == '+').map(str::trim).filter(|x| !x.is_empty()) {
        match word {
            "0" => return (false, false, false),
            "1" | "all" => w = (w.0 || WAVE16B_WIN.0, w.1 || WAVE16B_WIN.1, w.2 || WAVE16B_WIN.2),
            "part16" => w.0 = true,
            "split32" => w.1 = true,
            "spill" => w.2 = true,
            _ => {}
        }
    }
    w
}

/// `split32`'s block gate for the 32-row split partition: one wave of the tile kernel's 3 blocks per SM (`3 * sms`, 204 at
/// 68 SMs). `DSX_WAVE16B_SPLIT_GATE=N` overrides it for screening (e.g. `0`: always 32-row when finer splits exist).
fn wave16b_split_gate(sms: usize) -> usize {
    static G: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let o = *G.get_or_init(|| std::env::var("DSX_WAVE16B_SPLIT_GATE").ok().and_then(|v| v.trim().parse::<usize>().ok()));
    o.unwrap_or(3 * sms.max(1))
}

/// DSX_WAVE12C (read once; default `1`) picks the Wave 12C kernels of the batched attention, as (merge, descriptors): `1` both, `0` neither (the A/B baseline: the
/// kernels and the per-layer upload of Wave 11), `merge` or `desc` one of them, to tell their gains apart. Same bits by construction and in host emulation (`nvidia/tools/wave12c_host_emu.sh`);
/// `tests/gpu_wave12c_merge.rs` is the check to run on a GPU.
/// * merge: `sparse_attn_merge_rf_batch12c` for `sparse_attn_merge_rf_batch`: the split partials of a (stream, head) are loaded once and their weights computed once, not
///   by each of the block's 256 threads in S / 4 rounds of dependent loads (1.92 ms a step at B = 8 on the rig).
/// * desc: the attention descriptors of a layer go to the window-store launch as its argument (`kv_norm_rope_store_batch12c` stores them for the kernels after it)
///   in place of a `cuMemcpyHtoDAsync` before it: 40 copy-engine round trips a step on the decode stream, each queued behind the swap stream's copies.
fn wave12c() -> (bool, bool) {
    static ON: std::sync::OnceLock<(bool, bool)> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DSX_WAVE12C").as_deref() {
        Ok("0") => (false, false),
        Ok("merge") => (true, false),
        Ok("desc") => (false, true),
        _ => (true, true),
    })
}
/// Streams whose descriptors one `kv_norm_rope_store_batch12c` launch takes (`BATCH_ATTN_PACK` in batch32_kernels.cuh): every stream a step can hold
const PACK_ROWS: usize = MAX_BATCH;
const _: () = assert!(PACK_ROWS == 32 && std::mem::size_of::<[AttnDesc; PACK_ROWS]>() == 1280);
/// `MERGE12C_S` in batch32_kernels.cuh sizes the merge's shared arrays by the splits a stream can have: a larger `ATTN_SPLITS_MAIN` needs it raised
const _: () = assert!(ATTN_SPLITS_MAIN == 64);

/// DSX_BATCH_FUSE=0 (read once): the launches the step merged stay apart, as before: hc_pre and rmsnorm (`hc_pre_norm_rows`), and the f16
/// conversion of an activation shared by two fused Q6 GEMMs (q_a / kv, q_b / idx_q_b). Same bits either way; the switch is the A/B baseline.
fn batch_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_BATCH_FUSE").map_or(true, |v| v != "0"))
}

/// DSX_GPU_SAMPLE (read once): how a batched step reads its next tokens back. `1` (default): the device reduces each stream's logits row to its
/// token (`sample_f32_batch`: a greedy stream's argmax, an untruncated temperature stream's categorical draw) and 8 bytes a stream reach the host in
/// place of the vocabulary (4.1 MB at 8 streams, copied and scanned on the host: 2.4 ms a step, measured by `readback_latency`); `greedy`: the argmax only (a sampled stream downloads
/// its logits as before); `0`: every stream downloads its logits (the A/B baseline).
#[derive(Clone, Copy, PartialEq, Eq)]
enum GpuSample {
    Off,
    Greedy,
    On,
}

fn gpu_sample() -> GpuSample {
    static M: std::sync::OnceLock<GpuSample> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("DSX_GPU_SAMPLE").as_deref() {
        Ok("0") => GpuSample::Off,
        Ok("greedy") => GpuSample::Greedy,
        _ => GpuSample::On,
    })
}

/// Whether DSX_GPU_SAMPLE lets the device draw a temperature stream's token (`RowRead::Sample`): a caller takes the stream's `uniform_draw` only
/// then, so with the switch off (or `greedy`) the sampler's random stream is the CPU path's, draw for draw.
pub fn device_sampling() -> bool {
    gpu_sample() == GpuSample::On
}

/// What a stream of a batched step needs of its logits (`GpuModel::decode_batch_step_read`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowRead {
    /// the argmax: the lowest id among equal logits, a NaN never wins (the CPU's `sample::argmax`, bit for bit)
    Greedy,
    /// one draw from the untruncated softmax at `temperature` (> 0, finite) with the stream's `uniform` in [0, 1) (`Sampler::uniform_draw`): the
    /// CPU sampler's distribution at top_p >= 1, not its bits (f32 weights)
    Sample { temperature: f32, uniform: f64 },
    /// the whole logits row (top_p < 1, logit penalties, a caller that wants the numbers)
    Full,
}

/// A stream's result of a batched step: the token of a `Greedy` / `Sample` read, the logits of a `Full` one.
pub enum RowOut {
    Token(u32),
    Logits(Vec<f32>),
}

/// One stream's draw for `sample_f32_batch`: `SampleDraw` in sample.cuh (same layout, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SampleDraw {
    temperature: f32,
    active: i32,
    uniform: f64,
}
const _: () = assert!(std::mem::size_of::<SampleDraw>() == 16);
/// Bytes of `BatchScratch::samp` a stream takes: its draw (16) and its pick (token + non-finite flag, 2 x u32)
const SAMP_ROW_BYTES: usize = std::mem::size_of::<SampleDraw>() + 8;

/// One stream's view of its KV slot for one layer: `BatchAttn` in batch32_kernels.cuh (same layout, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnDesc {
    /// the layer's window ring [window][head_dim] bf16
    win: u64,
    /// the compressed cache the layer attends (0 without compressed rows)
    comp: u64,
    /// the stream's top-k row indices
    comp_idx: u64,
    /// compressed rows attended
    k: i32,
    /// attention splits of this stream
    s: i32,
    pos: i32,
    pad: i32,
}
const _: () = assert!(std::mem::size_of::<AttnDesc>() == 40);

/// One stream's indexer_score arguments for `indexer_score_batch` (Wave 16A `idx`): `IdxDesc` in dsx.cu (same layout, 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IdxDesc {
    /// the stream's queries [idx_heads][idx_dim] f32 (`scratch.iq` row)
    q: u64,
    /// the stream's idx_cache rows [n][idx_dim] bf16
    k: u64,
    /// the stream's scaled idx_proj weights [idx_heads] f32 (`scratch.iw` row)
    w: u64,
    /// the stream's score row [n] f32 (a slice of `attn_part`)
    score: u64,
    /// the stream's visible-row count (in its `tokp` row)
    n_vis: u64,
    /// positions (end) of the stream
    n: i32,
    pad: i32,
}
const _: () = assert!(std::mem::size_of::<IdxDesc>() == 48);
/// Streams whose descriptors one `indexer_score_batch` launch takes (`IDX_BATCH_PACK` in dsx.cu): every stream a step can hold
const IDX_PACK: usize = MAX_BATCH;
const _: () = assert!(IDX_PACK == 32 && std::mem::size_of::<[IdxDesc; IDX_PACK]>() == 1536);

/// Splits of the 16K-long hyper-connection dots: the single-token decode's `hc_mixes` uses 8, and so must every batch row
/// (a different reduction tree changes the mixes in the last float bit, and the routers amplify that into other experts)
const HC_SPLITS: usize = 8;

/// Typed views of [`BatchScratch::stage`] for one step: `h` [rows][hc * dim] f32, `pre` [rows][24] f32, `pos` [rows] i32,
/// `tokp` [rows][256] i32 (consecutive, all 4-byte elements).
struct Stage<'a> {
    h: &'a mut [f32],
    pre: &'a mut [f32],
    pos: &'a mut [i32],
    tokp: &'a mut [i32],
}

impl BatchScratch {
    /// Most streams one batched step can hold for this model: `MAX_BATCH`, or 16 with T16 experts (the CPU's T16 kernels take
    /// at most `PREFILL_WINDOW` tokens a call; a longer call would panic the CPU worker and leave the GPU waiting on it).
    pub fn max_rows(m: &Model) -> usize {
        // T16 is per layer (placement only forbids mixing it with other types inside a layer), so look at every expert
        let t16 = m.layers.iter().flat_map(|l| &l.experts).any(|e| [e.gate.ty, e.up.ty, e.down.ty].into_iter().any(|t| crate::t16::k2(t).is_some()));
        if t16 { MAX_BATCH.min(crate::cpu::moe::PREFILL_WINDOW) } else { MAX_BATCH }
    }

    /// GPU0 VRAM to leave for a batch engine of `rows` streams besides its KV slots. For up to `MAXT` rows it is the flat
    /// 16 MiB the engine always reserved (a step's scratch is about 8 MB at 8 rows, plus slack), so `--parallel 8` and
    /// `bench-batch --streams 1,4,8` place their experts as before. Past `MAXT` it adds what the extra rows take: the step
    /// buffers (`estimate_bytes`) and the main GPU's `out0` and expert staging (`GpuModel::reserve_batch_rows`).
    pub fn reserve_bytes(m: &Model, rows: usize) -> usize {
        let more = rows.saturating_sub(crate::handoff::MAXT);
        // + the growth of the main GPU's `actq` for the fused Q6 GEMM's f16 rows (`reserve_batch_rows`, only when that GEMM can run): none while
        // the widest activation row of `rows` streams fits the 1 MiB (Maya: up to 15 rows), 1 MiB at 32. (Reserved on any arch: a MiB of slack.)
        let q6k = if super::q6k_hmma_min_m() <= rows { super::q6k_x16_bytes(&m.cfg, rows).saturating_sub(super::ACTQ_BYTES) } else { 0 };
        (16 << 20)
            + Self::estimate_bytes(m, rows)
            - Self::estimate_bytes(m, rows.min(crate::handoff::MAXT))
            + 3 * more * m.cfg.dim * 4
            + q6k
            // the main GPU's expert scratch for the one-pass MoE kernels (`GpuExperts::reserve_rows`)
            + crate::experts::GpuExperts::fast_rows_bytes(m.cfg.dim, m.cfg.inter, rows)
            // the main GPU's PCIe streaming lane (DSX_PCIE_OFFLOAD=both; 0 otherwise)
            + super::pcie_offload::reserve_bytes(m)
    }

    /// GPU0 bytes of the step buffers `new` allocates for `rows` streams (the pinned staging is host memory), so a caller
    /// can leave room for them before the experts take the rest of the VRAM. `new` checks that this is what it allocated.
    pub fn estimate_bytes(m: &Model, rows: usize) -> usize {
        let c = &m.cfg;
        let eng_per = (c.engram_ngram.saturating_sub(1)) * c.engram_heads * c.engram_dim;
        // per row, in the field order of `new`: h x a qr q kv o r iq iw mix_a mix_f pos tokp eng_in eng_kv logits hc_part hc_cnt attn samp
        let row = c.hc * c.dim + c.dim + c.dim + c.q_lora + 2 * c.n_heads * c.head_dim + c.head_dim + c.o_groups * c.o_lora + (c.idx_heads * c.idx_dim).max(1) + c.idx_heads + 24 + 2 * 24 + 1 + 256 + eng_per.max(1) + (c.hc + 1) * c.dim + c.vocab + 25 * HC_SPLITS + 1 + c.n_layers * std::mem::size_of::<AttnDesc>() / 4 + SAMP_ROW_BYTES / 4;
        rows * row * 4
    }

    /// Buffers for steps of up to `rows` streams (`1..=max_rows`): size them by the most streams the engine will run, as
    /// `--parallel 8` or `bench-batch --streams 1,4,8` then reserve what they always did, not the 32-row maximum.
    pub fn new(gm: &mut GpuModel, rows: usize) -> Result<Self> {
        ensure!((1..=Self::max_rows(gm.m)).contains(&rows), "batch scratch for {rows} streams: this model takes 1..={}", Self::max_rows(gm.m));
        // the rest of the step's buffers (`out0`, the experts' staging) for more than MAXT rows
        gm.reserve_batch_rows(rows)?;
        let c = &gm.m.cfg;
        let g = &gm.g;
        let fz = |n: usize| g.alloc_zeroed(n.max(1) * 4);
        let eng_per = (c.engram_ngram.saturating_sub(1)) * c.engram_heads * c.engram_dim;
        let s = Self {
            h: fz(rows * c.hc * c.dim)?,
            x: fz(rows * c.dim)?,
            a: fz(rows * c.dim)?,
            qr: fz(rows * c.q_lora)?,
            q: fz(rows * c.n_heads * c.head_dim)?,
            kv: fz(rows * c.head_dim)?,
            o: fz(rows * c.n_heads * c.head_dim)?,
            r: fz(rows * c.o_groups * c.o_lora)?,
            iq: fz(rows * (c.idx_heads * c.idx_dim).max(1))?,
            iw: fz(rows * c.idx_heads)?,
            mix_a: fz(rows * 24)?,
            mix_f: fz(2 * rows * 24)?,
            pos: fz(rows)?,
            tokp: fz(rows * 256)?,
            eng_in: fz(rows * eng_per.max(1))?,
            eng_kv: fz(rows * (c.hc + 1) * c.dim)?,
            logits: fz(rows * c.vocab)?,
            hc_part: fz(rows * 25 * HC_SPLITS)?,
            hc_cnt: fz(rows)?,
            attn: g.alloc_zeroed(c.n_layers * rows * std::mem::size_of::<AttnDesc>())?,
            samp: g.alloc_zeroed(rows * SAMP_ROW_BYTES)?,
            samp_host: HostBuf::new(rows * SAMP_ROW_BYTES)?,
            attn_host: HostBuf::new(c.n_layers * rows * std::mem::size_of::<AttnDesc>())?,
            stage: HostBuf::new(4 * rows * (c.hc * c.dim + 24 + 1 + 256))?,
            rows,
            n_h: rows * c.hc * c.dim,
            eng_host: HostBuf::new(4 * rows * c.engram_layers.len() * eng_per.max(1))?,
            k12c: {
                let (merge, desc) = wave12c();
                (if merge { Some(g.kernel("sparse_attn_merge_rf_batch12c")?) } else { None }, if desc { Some(g.kernel("kv_norm_rope_store_batch12c")?) } else { None })
            },
            k16b: {
                let (p16, _, spill) = wave16b();
                let kk = Wave16bKernels {
                    tile16: if p16 { Some(g.kernel("sparse_attn_tile75_batch16")?) } else { None },
                    merge16: if p16 { Some(g.kernel("sparse_attn_merge_rf_batch12c16")?) } else { None },
                    tile_ns: if spill { Some(g.kernel("sparse_attn_tile75_batch_ns")?) } else { None },
                    tile16_ns: if p16 && spill { Some(g.kernel("sparse_attn_tile75_batch16_ns")?) } else { None },
                };
                // 3 blocks of 17.8 KB static smem per SM need the 64 KB carve-out, as for `sparse_attn_tile75_batch`
                g.bind();
                for k in [kk.tile16, kk.tile16_ns, kk.tile_ns].into_iter().flatten() {
                    let _ = g.set_smem_carveout(k, 100);
                }
                kk
            },
        };
        let got: usize = [&s.h, &s.x, &s.a, &s.qr, &s.q, &s.kv, &s.o, &s.r, &s.iq, &s.iw, &s.mix_a, &s.mix_f, &s.pos, &s.tokp, &s.eng_in, &s.eng_kv, &s.logits, &s.hc_part, &s.hc_cnt, &s.attn, &s.samp].iter().map(|b| b.bytes).sum();
        ensure!(got == Self::estimate_bytes(gm.m, rows), "BatchScratch::estimate_bytes ({}) is out of step with what new allocated ({got})", Self::estimate_bytes(gm.m, rows));
        Ok(s)
    }

    /// Layer `li`'s ffn mixes ([rows][24] f32). The attention half of layer `li` collapses its input with the previous
    /// layer's ffn mixes, `mix_f(li + 1)` (for layer 0, the initial pre-mix staged by the step); the final head norm reads
    /// `mix_f(n_layers - 1)`.
    fn mix_f(&self, li: usize) -> u64 {
        self.mix_f.ptr + ((li % 2) * self.rows * 24 * 4) as u64
    }

    /// The staging views. `decode_batch_step` holds `&mut GpuModel`, so one step at a time uses them, and the GPU's reads
    /// of this memory (async copies) are complete when the step returns (its logits download is a stream sync).
    #[allow(clippy::mut_from_ref)]
    fn stage(&self) -> Stage<'_> {
        let (nh, np, nq, nt) = (self.n_h, self.rows * 24, self.rows, self.rows * 256);
        unsafe {
            let h = self.stage.host_ptr() as *mut f32;
            Stage {
                h: std::slice::from_raw_parts_mut(h, nh),
                pre: std::slice::from_raw_parts_mut(h.add(nh), np),
                pos: std::slice::from_raw_parts_mut(h.add(nh + np) as *mut i32, nq),
                tokp: std::slice::from_raw_parts_mut(h.add(nh + np + nq) as *mut i32, nt),
            }
        }
    }
}

impl BatchScratch {
    /// Layer `li`'s `rows` attention descriptors: the pinned host staging to fill and the device address it uploads to.
    /// `decode_batch_step` holds `&mut GpuModel`, so one step at a time writes them, and the GPU's reads (the async upload)
    /// are complete when the step returns (its logits download is a stream sync).
    #[allow(clippy::mut_from_ref)]
    fn attn_stage(&self, li: usize) -> (&mut [AttnDesc], u64) {
        let off = li * self.rows;
        let host = unsafe { std::slice::from_raw_parts_mut((self.attn_host.host_ptr() as *mut AttnDesc).add(off), self.rows) };
        (host, self.attn.ptr + (off * std::mem::size_of::<AttnDesc>()) as u64)
    }

    /// The pinned draws of the step (`rows` of them, uploaded to `samp`). One step at a time writes them, and the GPU's read (the async upload)
    /// is complete when the step returns (its readback is a stream sync).
    #[allow(clippy::mut_from_ref)]
    fn draws_stage(&self) -> &mut [SampleDraw] {
        unsafe { std::slice::from_raw_parts_mut(self.samp_host.host_ptr() as *mut SampleDraw, self.rows) }
    }

    /// Where `sample_f32_batch`'s picks live: the pinned destination of their copy back, and their device address (after the draws)
    fn picks_host(&self) -> *mut u8 {
        unsafe { self.samp_host.host_ptr().add(self.rows * std::mem::size_of::<SampleDraw>()) }
    }

    fn picks_dev(&self) -> u64 {
        self.samp.ptr + (self.rows * std::mem::size_of::<SampleDraw>()) as u64
    }

    /// The last step's picks of its first `b` streams, [b][2] u32 (token, non-finite flag): valid once the step's readback has synced
    fn picks(&self, b: usize) -> &[u32] {
        unsafe { std::slice::from_raw_parts(self.picks_host() as *const u32, 2 * b) }
    }
}

/// Gathers the Engram rows of the batch's streams for every Engram layer into pinned memory on a helper thread, and
/// reports each layer's completion in order, so layer 1 waits for its own rows only (the later layer's finish behind
/// layers 1..13). Joined on drop: the thread never outlives the step, whatever path leaves it.
struct RowGather {
    done: std::sync::mpsc::Receiver<Result<()>>,
    th: Option<std::thread::JoinHandle<()>>,
}

impl RowGather {
    /// `tails[s]`: the last `engram_ngram` history entries of stream `s`; `out`/`len`: the pinned f32 buffer (as address)
    fn spawn(m: &Model, tails: Vec<Vec<i64>>, out: usize, len: usize) -> RowGather {
        let (tx, done) = std::sync::mpsc::channel();
        // the model outlives the step and this thread is joined by `Drop` before the step returns
        let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
        // DSX_WAVE15B `engram`: one thread gathers every row (no scoped spawn per phase) on the helper CPUs the
        // aux-enqueue thread does not own, so it is not time-sliced against the step's GPU1 launches
        let one = crate::gpumodel::wave15b().engram;
        let th = std::thread::spawn(move || {
            let aux = &crate::cpu::pool::topology().aux;
            let cpus: &[usize] = if one && aux.len() > 1 { &aux[..aux.len() - 1] } else { aux };
            crate::cpu::pool::pin_to_set(cpus);
            let out = unsafe { std::slice::from_raw_parts_mut(out as *mut f32, len) };
            // every Engram layer's row ids first: the pages of all of them are queued for read at once (`prefetch`)
            let t0 = std::time::Instant::now();
            let ids: Vec<Vec<Vec<u64>>> = (0..ms.cfg.engram_layers.len()).map(|eidx| tails.iter().map(|t| ms.engram_hashes_for(t, eidx)).collect()).collect();
            let t_hash = t0.elapsed();
            if one {
                Self::prefetch_serial(ms, &ids);
            } else {
                Self::prefetch(ms, &ids);
            }
            let mut t_rows = vec![t_hash, t0.elapsed()];
            for (eidx, rows) in ids.iter().enumerate() {
                let r = if one { Self::layer_serial(ms, rows, eidx, out) } else { Self::layer(ms, rows, eidx, out) };
                t_rows.push(t0.elapsed());
                let failed = r.is_err();
                let _ = tx.send(r);
                if failed {
                    return;
                }
            }
            if batch_prof() {
                let f = |i: usize| t_rows[i].as_secs_f64() * 1e3;
                eprintln!("  gather: ids at {:.2} ms, rows queued at {:.2}, Engram layers done at {}", f(0), f(1), (2..t_rows.len()).map(|i| format!("{:.2}", f(i))).collect::<Vec<_>>().join(" / "));
            }
        });
        RowGather { done, th: Some(th) }
    }

    /// Queue the page read of every row of every Engram layer (layer 1's first) before any is copied. The table is a file
    /// far larger than the page cache holds and a row is a random 264-byte read: copying them one page fault after another
    /// kept GPU0 idle for ~7 ms at layer 1 of a divergent B = 8 step (2 threads x ~100 us of NVMe latency x ~96 rows).
    /// Queued together they cost about one device latency. `DSX_ROWGATHER_WILLNEED=0` skips it (A/B).
    fn prefetch(m: &Model, ids: &[Vec<Vec<u64>>]) {
        if !Self::willneed_on() {
            return;
        }
        let Some(tabs) = m.engram.as_ref() else { return };
        let Ok(layers) = (0..ids.len()).map(|e| tabs.layer(e, m.cfg.engram_dim)).collect::<Result<Vec<_>>>() else { return };
        // distinct (layer, row) in layer order: streams that share n-grams read one row
        let mut rows: Vec<(usize, u64)> = ids.iter().enumerate().flat_map(|(e, per_stream)| per_stream.iter().flatten().map(move |&r| (e, r))).collect();
        rows.sort_unstable();
        rows.dedup();
        let (layers, rows) = (&layers, &rows);
        let nt = Self::threads();
        std::thread::scope(|sc| {
            for w in 0..nt {
                sc.spawn(move || {
                    crate::cpu::pool::pin_to_set(&crate::cpu::pool::topology().aux);
                    for &(e, r) in rows.iter().skip(w).step_by(nt) {
                        super::prefill::willneed(layers[e].row_bytes(r as usize));
                    }
                });
            }
        });
    }

    /// helper threads per layer: one per helper CPU, between 2 and 4 (`DSX_ROWGATHER_THREADS` overrides). They are pinned
    /// to the helper CPUs, so more of them than CPUs only time-slice there; they never touch the expert pool's cores,
    /// whose barriers a stray thread stalls. The knob is for cold Engram tables: a page fault waiting on NVMe holds no
    /// CPU, so more threads keep more reads in flight.
    fn threads() -> usize {
        std::env::var("DSX_ROWGATHER_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or_else(|| crate::cpu::pool::topology().aux.len().clamp(2, 4), |n| n.clamp(1, 16))
    }

    /// Rows of layer `eidx` for all streams: each is a random 264-byte read from the mmapped table, dealt over `threads()`
    /// plain threads (not rayon: its pool shares cores with the spinning CPU-expert workers; uncached rows are NVMe reads,
    /// so the parallelism is what hides them behind the layers before the first Engram layer)
    fn layer(m: &Model, rows: &[Vec<u64>], eidx: usize, out: &mut [f32]) -> Result<()> {
        let c = &m.cfg;
        let Some(tabs) = m.engram.as_ref() else { return Ok(()) };
        let ed = c.engram_dim;
        let row_floats = (c.engram_ngram - 1) * c.engram_heads * ed;
        let tab = tabs.layer(eidx, ed)?;
        let tab = &tab;
        let base = eidx * rows.len() * row_floats;
        let nt = Self::threads();
        let mut groups: Vec<Vec<(usize, &mut [f32])>> = (0..nt).map(|_| vec![]).collect();
        let mut i = 0;
        for (ids, dst) in rows.iter().zip(out[base..base + rows.len() * row_floats].chunks_mut(row_floats)) {
            for (&rid, o) in ids.iter().zip(dst.chunks_mut(ed)) {
                groups[i % nt].push((rid as usize, o));
                i += 1;
            }
        }
        std::thread::scope(|sc| {
            for grp in groups {
                sc.spawn(move || {
                    crate::cpu::pool::pin_to_set(&crate::cpu::pool::topology().aux);
                    for (row, o) in grp {
                        tab.row(row, o);
                    }
                });
            }
        });
        Ok(())
    }

    /// `prefetch` on the gather thread itself (DSX_WAVE15B `engram`): the same distinct rows in layer order, queued
    /// with one thread instead of a scoped spawn per phase. The spawns (2 threads, pinned) ran on the helper CPUs
    /// against the aux-enqueue thread and cost 0.5-2 ms a step, most of the Engram wait.
    fn prefetch_serial(m: &Model, ids: &[Vec<Vec<u64>>]) {
        if !Self::willneed_on() {
            return;
        }
        let Some(tabs) = m.engram.as_ref() else { return };
        let Ok(layers) = (0..ids.len()).map(|e| tabs.layer(e, m.cfg.engram_dim)).collect::<Result<Vec<_>>>() else { return };
        let mut rows: Vec<(usize, u64)> = ids.iter().enumerate().flat_map(|(e, per_stream)| per_stream.iter().flatten().map(move |&r| (e, r))).collect();
        rows.sort_unstable();
        rows.dedup();
        for &(e, r) in &rows {
            super::prefill::willneed(layers[e].row_bytes(r as usize));
        }
    }

    /// `prefetch`'s `DSX_ROWGATHER_WILLNEED=0` switch (`false`: no readahead queued)
    fn willneed_on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("DSX_ROWGATHER_WILLNEED").map_or(true, |v| v != "0"))
    }

    /// `layer` on the gather thread itself (DSX_WAVE15B `engram`): the same rows into the same slots, in order
    fn layer_serial(m: &Model, rows: &[Vec<u64>], eidx: usize, out: &mut [f32]) -> Result<()> {
        let c = &m.cfg;
        let Some(tabs) = m.engram.as_ref() else { return Ok(()) };
        let ed = c.engram_dim;
        let row_floats = (c.engram_ngram - 1) * c.engram_heads * ed;
        let tab = tabs.layer(eidx, ed)?;
        let base = eidx * rows.len() * row_floats;
        for (ids, dst) in rows.iter().zip(out[base..base + rows.len() * row_floats].chunks_mut(row_floats)) {
            for (&rid, o) in ids.iter().zip(dst.chunks_mut(ed)) {
                tab.row(rid as usize, o);
            }
        }
        Ok(())
    }

    /// Wait for the next Engram layer's rows (call once per Engram layer, in layer order).
    fn wait(&self) -> Result<()> {
        self.done.recv().map_err(|_| anyhow!("engram gather thread died"))?
    }
}

impl Drop for RowGather {
    fn drop(&mut self) {
        if let Some(th) = self.th.take() {
            let _ = th.join();
        }
    }
}

/// Pin the calling thread to the GPU-issue CPU (`topology().main`), once per thread. `GpuModel::new` does it for the thread
/// that builds a GGUF model, which is the one `bench-batch` and the server's engine thread step it on; this covers a model
/// stepped from any other thread or loaded from another source, which would otherwise float over the CPU expert pool's
/// cores and stall its barriers. `topology()` is read first: its first use must come before any thread pins itself.
pub(super) fn pin_issue_thread() {
    thread_local!(static PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    if !PINNED.with(|p| p.replace(true)) {
        let main = crate::cpu::pool::topology().main;
        if !crate::cpu::pool::pin_to(main) {
            eprintln!("batch: could not pin the stepping thread to cpu {main}");
        }
    }
}

impl GpuModel<'_> {
    /// O(1) zero-copy swap of GPU0's active KV/sequence state with `slot`.
    pub fn swap_slot(&mut self, slot: &mut KvSlot) {
        debug_assert_eq!(self.layers.len(), slot.layers.len());
        for (gl, sl) in self.layers.iter_mut().zip(slot.layers.iter_mut()) {
            std::mem::swap(&mut gl.window, &mut sl.window);
            std::mem::swap(&mut gl.comp_cache, &mut sl.comp_cache);
            std::mem::swap(&mut gl.idx_cache, &mut sl.idx_cache);
            std::mem::swap(&mut gl.comp_state, &mut sl.comp_state);
            std::mem::swap(&mut gl.n_comp, &mut sl.n_comp);
            std::mem::swap(&mut gl.n_idx, &mut sl.n_idx);
        }
        std::mem::swap(&mut self.pos, &mut slot.pos);
        std::mem::swap(&mut self.engram_hist, &mut slot.engram_hist);
        std::mem::swap(&mut self.comp_src, &mut slot.comp_src);
        std::mem::swap(&mut self.idxk_src, &mut slot.idxk_src);
        std::mem::swap(&mut self.topk_k, &mut slot.topk_k);
        std::mem::swap(&mut self.comp_idx, &mut slot.comp_idx);
        std::mem::swap(&mut self.keep, &mut slot.keep);
        self.mark_tp2_kv_dirty();
    }

    /// Prefill one chunk of prompt tokens into `slot` via O(1) zero-copy swap.
    pub fn prefill_slot_chunk(&mut self, slot: &mut KvSlot, tokens: &[u32], last: bool) -> Result<Option<Vec<f32>>> {
        pin_issue_thread();
        let pb =self.pb.take().ok_or_else(|| anyhow::anyhow!("prefill buffers not allocated"))?;
        self.swap_slot(slot);
        let res = self.prefill_chunk(&pb, tokens, last);
        self.swap_slot(slot);
        self.pb = Some(pb);
        res
    }

    /// Advance `active.len()` (`1 <= B <= MAX_BATCH`) concurrent decode sequences by one token each.
    ///
    /// * When `B == 1`, delegates to the single-token `step` path via O(1) slot swap (getting full Hybrid Dense-TP2).
    /// * When `2 <= B <= MAX_BATCH`, batches all dense projections, shared experts, and routed MoE (`moe_fast_t`) across
    ///   all `B` streams, so weights are read once per step (once per 8 streams for the dense GEMMs, whose kernels hold
    ///   at most `MAXT` = 8 rows; the GPU experts read an expert once for all streams unless `DSX_MOE_BATCH32=0`).
    ///
    /// `DSX_DEFER=R` applies to every row: the CPU experts a row's router ranked R or lower enter that row's residual one
    /// layer later (`moe_fast_rows`), so GPU0 runs the next layer's attention, dense half and own experts while the CPU
    /// still computes them; the last layer waits for all of them before the head. Row i is split like the single-token
    /// `step` of its stream, but the bit-exact parity above is only for DSX_DEFER unset (then nothing is deferred and the
    /// CPU worker's `defer_on` flag stays 0; `DSX_DEFER=0` means "defer every CPU expert", not "off"), and, with Q6 planes
    /// on sm_75, for DSX_Q6K_HMMA=0 or fewer streams than `DSX_Q6K_HMMA_MIN_M` (the fused f16 Q6 GEMM rounds x).
    /// `DSX_BATCH_PROF=1` prints each step's wall time and the CPU worker's busy / wait time, picks and expert reads.
    /// `DSX_DUMP=dir` writes row 0's residual after each layer
    /// (positions < 4, `bat{row}_p{pos}_l{layer}.bin`, next to the native step's `gpu_*` files).
    pub fn decode_batch_step(
        &mut self,
        scratch: &BatchScratch,
        slots: &mut [KvSlot],
        active: &[usize],
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>> {
        let read = vec![RowRead::Full; active.len()];
        let rows = self.decode_batch_step_read(scratch, slots, active, tokens, &read)?;
        Ok(rows.into_iter().map(|r| if let RowOut::Logits(l) = r { l } else { unreachable!("a Full read returns its logits") }).collect())
    }

    /// `decode_batch_step` reading back what each stream asked for (`read`, one per active stream): a `Greedy` or `Sample` stream's next token is
    /// chosen on GPU0 right after the head (`sample_f32_batch`) and 8 bytes of it reach the host; a `Full` stream's logits row is downloaded,
    /// and only its row. The step's layers, adaptive placement and tiering are `decode_batch_step`'s, bit for bit; DSX_GPU_SAMPLE=0 reads every
    /// stream as `Full`, `greedy` reads a `Sample` stream as `Full`.
    pub fn decode_batch_step_read(
        &mut self,
        scratch: &BatchScratch,
        slots: &mut [KvSlot],
        active: &[usize],
        tokens: &[u32],
        read: &[RowRead],
    ) -> Result<Vec<RowOut>> {
        ensure!(read.len() == active.len(), "decode_batch_step_read: {} reads for {} streams", read.len(), active.len());
        let read: Vec<RowRead> = read
            .iter()
            .map(|&r| match (gpu_sample(), r) {
                (GpuSample::Off, _) | (GpuSample::Greedy, RowRead::Sample { .. }) => RowRead::Full,
                (_, r) => r,
            })
            .collect();
        let r = self.decode_batch_step_inner(scratch, slots, active, tokens, &read);
        // GPU1's plan is handed to the aux-enqueue thread: it is joined whichever way the step ended, before anything
        // else (an inline enqueue, another step) uses GPU1's streams
        let joined = self.aux_join();
        let out = r?;
        joined?;
        Ok(out)
    }

    fn decode_batch_step_inner(
        &mut self,
        scratch: &BatchScratch,
        slots: &mut [KvSlot],
        active: &[usize],
        tokens: &[u32],
        read: &[RowRead],
    ) -> Result<Vec<RowOut>> {
        let b = active.len();
        ensure!(b >= 1 && b <= scratch.rows && tokens.len() == b, "decode_batch_step: batch size {b} (tokens {}) outside 1..={} (the scratch's rows)", tokens.len(), scratch.rows);
        pin_issue_thread();
        if b == 1 {
            let si = active[0];
            self.swap_slot(&mut slots[si]);
            // a greedy stream takes argmax_f32's 8 bytes (`step_argmax`); the others the whole logits (`step`)
            let r = if read[0] == RowRead::Greedy { self.step_argmax(tokens[0]).map(RowOut::Token) } else { self.step(tokens[0]).map(RowOut::Logits) };
            self.swap_slot(&mut slots[si]);
            return Ok(vec![r?]);
        }

        ensure!(self.worker.is_some() && !self.skip_experts, "decode_batch_step requires the CPU/aux handoff worker");
        // the CPU worker's and the PCIe lanes' counters are only for DSX_BATCH_PROF's line: reading them every step is atomics and a lock before the first launch
        let t_step = std::time::Instant::now();
        let (cpu0, pcie0) = if batch_prof() { (Some(self.cpu_stats()), self.worker.as_ref().and_then(|w| w.pcie_stats())) } else { (None, None) };
        // Replacements the last step started (up to DSX_ADAPT) keep copying and repacking on the side stream while this step
        // computes: only the finished ones are committed here. `adapt_flush` waited for every one (~0.8 ms an expert, ~7 ms of
        // GPU0 idle at the start of every step with DSX_ADAPT=8). A replacement's victim left its table when it started and
        // its new expert enters only at its commit, so no kernel reads a slot a copy is writing, and the CPU computes both
        // until then: the order `step` has always had (a replacement started after token t commits after token t + 1).
        // DSX_ADAPT_FLUSH=1 waits for them all as before (A/B).
        if adapt_flush_per_step() {
            self.adapt_flush()?;
        } else {
            self.adapt_commit()?;
        }
        let t_commit = t_step.elapsed();
        self.mark_tp2_kv_dirty();
        let m = self.m;
        let c = &m.cfg;
        let (d, hc, hd, nh, w) = (c.dim, c.hc, c.head_dim, c.n_heads, c.window);
        self.g.bind();

        for &si in active {
            ensure!(slots[si].pos + 1 <= self.max_ctx, "slot {si} context full");
        }

        // 1. Each stream's Engram history and the rows its newest n-grams name, gathered by a helper thread from here on
        // (it reads the table's cold pages, ~7 ms with nothing else to do; layer 1 is the first to need them), and the
        // embedding rows of the tokens (cold file pages too) queued for read.
        let mut tails: Vec<Vec<i64>> = Vec::with_capacity(b);
        for (&si, &tk) in active.iter().zip(tokens.iter()) {
            let sl = &mut slots[si];
            sl.engram_hist.push(c.engram_token_map[tk as usize] as i64);
            // `engram_hashes_for` reads the newest `engram_ngram` entries only
            tails.push(sl.engram_hist[sl.engram_hist.len().saturating_sub(c.engram_ngram)..].to_vec());
        }
        let t_pre = t_step.elapsed();
        let gather = (m.engram.is_some() && !c.engram_layers.is_empty())
            .then(|| RowGather::spawn(m, tails, scratch.eng_host.host_ptr() as usize, scratch.eng_host.bytes / 4));
        for &tk in tokens {
            super::prefill::willneed(m.embed.row(tk as usize));
        }
        let t_spawn = t_step.elapsed();

        // 2. Embeddings, initial pre-mix, per-slot positions & window index tables: staged in pinned memory and uploaded
        // asynchronously.
        let st = scratch.stage();
        st.pre[..b * 24].fill(0.0);
        st.tokp[..b * 256].fill(-1);
        let mut e = vec![0f32; d];
        for (bi, (&si, &tk)) in active.iter().zip(tokens.iter()).enumerate() {
            let sl = &mut slots[si];
            m.embed.dequant(tk as usize, &mut e);
            for k in 0..hc {
                st.h[(bi * hc + k) * d..(bi * hc + k + 1) * d].copy_from_slice(&e);
            }
            st.pre[bi * 24] = 1.0;
            let t = sl.pos;
            st.pos[bi] = t as i32;
            let tp = &mut st.tokp[bi * 256..bi * 256 + w + 2];
            let oldest = t % w + 1;
            for (j, i) in (oldest..w).chain(0..oldest).enumerate() {
                tp[j] = if i > t { -1 } else { i as i32 };
            }
            tp[w] = ((t + 1) / 1) as i32;
            tp[w + 1] = ((t + 1) / 2) as i32;
        }
        let t_embed = t_step.elapsed();
        self.g.htod(scratch.h.ptr, &st.h[..b * hc * d])?;
        self.g.htod(scratch.mix_f(1), &st.pre[..b * 24])?; // the "previous layer's" mixes for layer 0's attention collapse
        self.g.htod(scratch.pos.ptr, &st.pos[..b])?;
        self.g.htod(scratch.tokp.ptr, &st.tokp[..b * 256])?;

        let eng_row = (c.engram_ngram - 1) * c.engram_heads * c.engram_dim;
        let t_stage = t_step.elapsed();

        // 3. GPU1's batched expert pass for all 40 layers (T = b): enqueued by the aux-enqueue thread when there is one, so
        // GPU0's first layer does not wait for ~300 launches of another GPU (they take ~2 ms); GPU0's flag waits are
        // device-side, so the order the two threads run in does not matter.
        if self.aux_enq.is_some() {
            self.aux_start_t(b)?;
        } else {
            self.enqueue_aux_batch(b)?;
        }
        self.g.bind();
        let t_aux = t_step.elapsed();

        // 4. Walk all 40 layers with batched dense GEMMs + per-slot KV/attention + batched MoE.
        let gsz = nh * hd / c.o_groups;
        let oa_rows = c.o_groups * c.o_lora;
        let scale = 1.0 / (hd as f32).sqrt();
        let tile_k = if self.attn_tile75 && hd == 512 { "sparse_attn_tile75" } else { "sparse_attn_tile" };
        // the batched attention kernels are the 16-head tile75 kernel's, so they need the same head dim as `tile_k` above
        let batched = batch_attn() && self.attn_tile75 && hd == 512 && nh % 16 == 0;
        let dump = std::env::var_os("DSX_DUMP").is_some() && active.iter().any(|&si| slots[si].pos < 4);
        // time the host spent waiting for the Engram gather (the enqueue of every layer after it waits too): DSX_BATCH_PROF
        let mut eng_wait = std::time::Duration::ZERO;

        for li in 0..c.n_layers {
            self.cur_visit = li;
            self.cur_pass = 0;
            self.cur_lora = None;
            let ratio = m.layers[li].ratio;
            let compressed = ratio > 0;
            let is_src = compressed && c.kv_sources.contains(&li);
            let is_idx_src = compressed && c.index_sources.contains(&li);

            // 3a. Batched Engram (if present on this layer): its rows were staged by the helper thread; copy in stream order.
            if let (Some(eidx), Some(g)) = (c.engram_layers.iter().position(|&x| x == li), gather.as_ref()) {
                let t_wait = std::time::Instant::now();
                g.wait()?;
                eng_wait += t_wait.elapsed();
                if self.eng_gpu1.as_ref().is_some_and(|eg| eg.has_layer(eidx)) {
                    // Wave 18E: the GEMV runs on the aux GPU (its low-priority eng stream reads the pinned rows and
                    // writes the mapped-host slot); the main stream waits the slot's flag and copies it into
                    // `scratch.eng_kv`
                    let sel = self.engram_gemv_sel();
                    let eg = self.eng_gpu1.as_mut().unwrap();
                    let g1 = &self.aux[0].g;
                    let src = unsafe { scratch.eng_host.host_ptr().add(eidx * b * eng_row * 4) };
                    let seq = eg.enqueue_decode(g1, eidx, src, b, &sel)?;
                    eg.consume_to_gpu0(&self.g, eidx, seq, scratch.eng_kv.ptr, b)?;
                } else {
                    let rows = &scratch.eng_host.as_slice::<f32>()[eidx * b * eng_row..(eidx + 1) * b * eng_row];
                    self.g.htod(scratch.eng_in.ptr, rows)?;
                    let l = &self.layers[li];
                    self.gemv_t(l.engram_kv.as_ref().unwrap(), scratch.eng_in.ptr, scratch.eng_kv.ptr, b)?;
                }
                let l = &self.layers[li];
                self.g.launch(
                    self.k["engram_gate_t"],
                    (hc as u32, b as u32, 1),
                    1024,
                    0,
                    &[Arg::P(scratch.h.ptr), Arg::P(scratch.eng_kv.ptr), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(d as i32), Arg::F(c.eps)],
                )?;
            }

            // 3b. Batched attention pre-norm + hyper-connection mixes. When q_a is a fused Q6 GEMM the pre-norm launch also leaves x's f16 rows in `actq`
            // (DSX_WAVE10_FUSE), which q_a and kv then take.
            let x_act0: ActRows = {
                let l = &self.layers[li];
                self.hc_mixes_dec(scratch, &l.hc_attn, scratch.mix_a.ptr, b)?;
                self.hc_pre_rms_rows_act(scratch, scratch.mix_f(li + 1), &l.attn_norm, true, b, &l.q_a)?
            };

            // 3c. Batched q_a, q_a_norm, q_b, rope, kv across all B streams (weights read ONCE!).
            // q_a and kv read one x, q_b and an indexer layer's idx_q_b one qr: each pair of fused Q6 GEMMs converts its rows to f16 once
            // (`gemv_t_b_act`; DSX_BATCH_FUSE=0 converts for every GEMM), so kv runs right after q_a. `qr_act` carries qr's copy to idx_q_b.
            let fuse = batch_fuse();
            let mut qr_act: ActRows = None;
            {
                let l = &self.layers[li];
                // q_a and kv as one launch over one f16 copy of x (the pre-norm launch made it: `x_act0`; DSX_Q6K_PAIR=0, or a shape it does not take: the two GEMMs)
                if !(fuse && self.gemv_q6k_pair(&l.q_a, &l.kv, scratch.x.ptr, scratch.qr.ptr, scratch.kv.ptr, b, x_act0)?) {
                    let x_act = self.gemv_t_b_act(&l.q_a, scratch.x.ptr, scratch.qr.ptr, b, x_act0)?;
                    if fuse {
                        self.gemv_t_b_act(&l.kv, scratch.x.ptr, scratch.kv.ptr, b, x_act)?;
                    }
                }
                // q_a_norm and the f16 copy of qr that q_b (and an indexer layer's idx_q_b) read: one launch when q_b is a fused Q6 GEMM (DSX_WAVE10_FUSE)
                let qb_act = if fuse && wave10_fuse() && self.q6k_fusable(&l.q_b, b) && l.q_b.cols == c.q_lora && c.q_lora % 8 == 0 {
                    self.g.launch(
                        self.k["rms_act_f16"],
                        (b as u32, 1, 1),
                        1024,
                        0,
                        &[Arg::P(scratch.qr.ptr), Arg::P(l.q_a_norm.ptr), Arg::P(scratch.qr.ptr), Arg::P(self.actq.ptr), Arg::I(c.q_lora as i32), Arg::F(c.eps), Arg::I(1)],
                    )?;
                    Some((scratch.qr.ptr, c.q_lora, b))
                } else {
                    self.rms_rows(scratch.qr.ptr, &l.q_a_norm, scratch.qr.ptr, c.q_lora, b, true)?;
                    None
                };
                let act = self.gemv_t_b_act(&l.q_b, scratch.qr.ptr, scratch.q.ptr, b, qb_act)?;
                if fuse {
                    qr_act = act;
                }
                self.rope_pos_rows_18b(scratch.q.ptr, nh, hd, compressed, scratch.pos.ptr, b, false)?;
                if !fuse {
                    self.gemv_t_b(&l.kv, scratch.x.ptr, scratch.kv.ptr, b)?;
                }
            }

            // 3d. Per-stream window store, optional KV compression & indexer, and sparse attention. Batched (the default): the
            // loop runs each stream's compression and indexer and collects its KV pointers into descriptors, then three
            // launches (per chunk of MAXT streams for the attention) store every stream's window row and attend; the window
            // store and the compression do not read each other's buffers, so their order across streams does not matter.
            // The indexer's query projection of every stream, once: idx_q_b is a Q6 matrix, so one fused GEMM reads it once for all B rows
            // (a gemv_q6g4 launch per stream and indexer layer re-read it B times), then the rope and the fp4 round trip run over the B
            // rows in one launch each. Rows of streams without a compressed row yet are computed and not read.
            if is_idx_src && active.iter().any(|&si| (slots[si].pos + 1) / ratio > 0) {
                let (id, ih) = (c.idx_dim, c.idx_heads);
                self.gemv_t_b_act(self.layers[li].idx_q_b.as_ref().unwrap(), scratch.qr.ptr, scratch.iq.ptr, b, qr_act)?;
                self.rope_pos_rows_18b(scratch.iq.ptr, ih, id, true, scratch.pos.ptr, b, false)?;
                self.fake_fp4(scratch.iq.ptr, b * ih * id, 32, false)?;
            }
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            let (descs, descs_dev) = scratch.attn_stage(li);
            // Wave 16A `idx`: one `indexer_score_batch` for every stream of this indexer layer in place of a launch a stream
            // (B = 1 and a layer whose score rows do not fit `attn_part` keep the per-stream launch). The streams' score rows
            // share `attn_part` (a scratch the attention launches after this loop rewrite) at stride max_end: bisected per
            // stream like the per-stream launch's [n] row.
            let idx_max_end = if is_idx_src { active.iter().map(|&si| (slots[si].pos + 1) / ratio).max().unwrap_or(0) } else { 0 };
            let bidx = batched && b > 1 && is_idx_src && crate::gpumodel::wave16a().idx && b <= IDX_PACK && idx_max_end.saturating_mul(b) <= self.attn_part.bytes / 4;
            let mut idx_pk = [IdxDesc::default(); IDX_PACK];
            let mut idx_slots = [0usize; IDX_PACK];
            let mut idx_rows = 0usize;
            // Wave 18B `compb`: each compressed source layer's comp_kv / comp_gate for every active stream in one
            // `gemv_q8r_sk1_batch` launch per role and chunk of up to 8 streams (in place of one `gemv_q8r_sk1` a stream:
            // 56 launches/step -> 7 at B = 8). Only when the one-row `gemv` would pick `gemv_q8r_sk1` for the weights
            // (`gemv_q8r_sk1_ok`); anything else keeps the per-stream launches. A ratio-1 layer's per-stream latents go to
            // their own rows of `scratch.r` (free until 3e; only self.lat otherwise), the ratio-2 layers' to their slots.
            let compb_layer = b > 1
                && wave18b().compb
                && compressed
                && is_src
                && self.layers[li].comp_kv.as_ref().is_some_and(|w| self.gemv_q8r_sk1_ok(w))
                && (ratio == 1 || self.layers[li].comp_gate.as_ref().is_some_and(|w| self.gemv_q8r_sk1_ok(w)))
                && (ratio > 1 || scratch.r.bytes >= b * hd * 4);
            if compb_layer {
                let l = &self.layers[li];
                let wkv = l.comp_kv.as_ref().unwrap();
                let wg = if ratio > 1 { l.comp_gate.as_ref() } else { None };
                let mut kv_xy = [(0u64, 0u64); COMP_BATCH];
                let mut g_xy = [(0u64, 0u64); COMP_BATCH];
                let mut n = 0usize;
                for (bi, &si) in active.iter().enumerate() {
                    let x_i = scratch.x.ptr + (bi * d * 4) as u64;
                    if ratio == 1 {
                        kv_xy[n] = (x_i, scratch.r.ptr + (bi * hd * 4) as u64);
                    } else {
                        let slot = slots[si].pos % ratio;
                        let (ks, ss) = slots[si].layers[li].comp_state.as_ref().unwrap();
                        kv_xy[n] = (x_i, ks.ptr + (slot * hd * 4) as u64);
                        g_xy[n] = (x_i, ss.ptr + (slot * hd * 4) as u64);
                    }
                    n += 1;
                    if n == COMP_BATCH {
                        self.gemv_q8r_sk1_batch_launch(wkv, &kv_xy, n)?;
                        if let Some(gw) = wg {
                            self.gemv_q8r_sk1_batch_launch(gw, &g_xy, n)?;
                        }
                        n = 0;
                    }
                }
                if n > 0 {
                    self.gemv_q8r_sk1_batch_launch(wkv, &kv_xy, n)?;
                    if let Some(gw) = wg {
                        self.gemv_q8r_sk1_batch_launch(gw, &g_xy, n)?;
                    }
                }
            }
            for (bi, &si) in active.iter().enumerate() {
                let sl = &mut slots[si];
                let t = sl.pos;
                let x_i = scratch.x.ptr + (bi * d * 4) as u64;
                let q_i = scratch.q.ptr + (bi * nh * hd * 4) as u64;
                let kv_i = scratch.kv.ptr + (bi * hd * 4) as u64;
                let o_i = scratch.o.ptr + (bi * nh * hd * 4) as u64;
                let tokp_i = scratch.tokp.ptr + (bi * 256 * 4) as u64;
                let lat_i = if compb_layer && ratio == 1 { scratch.r.ptr + (bi * hd * 4) as u64 } else { self.lat.ptr };

                let l = &self.layers[li];
                let win_ptr = sl.layers[li].window.ptr;
                if !batched {
                    self.g.launch(
                        self.k["kv_norm_rope_store"],
                        (1, 1, 1),
                        1024,
                        0,
                        &[Arg::P(kv_i), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(win_ptr + ((t % w) * hd * 2) as u64)],
                    )?;
                }

                let mut n_comp_rows = 0usize;
                if compressed {
                    let compress_len = (t + 1) / ratio;
                    let mut have_latent = false;
                    if is_src {
                        if ratio == 1 {
                            if !compb_layer {
                                self.gemv(l.comp_kv.as_ref().unwrap(), x_i, self.lat.ptr)?;
                            }
                            self.rmsnorm(lat_i, l.comp_norm.as_ref().unwrap(), lat_i, hd, false)?;
                            have_latent = true;
                        } else {
                            let (ks, ss) = sl.layers[li].comp_state.as_ref().unwrap();
                            let slot = t % ratio;
                            if !compb_layer {
                                self.gemv(l.comp_kv.as_ref().unwrap(), x_i, ks.ptr + (slot * hd * 4) as u64)?;
                                self.gemv(l.comp_gate.as_ref().unwrap(), x_i, ss.ptr + (slot * hd * 4) as u64)?;
                            }
                            if (t + 1) % ratio == 0 {
                                self.g.launch(self.k["compress_pool"], (1, 1, 1), 512, 0, &[Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::P(self.lat.ptr), Arg::I(ratio as i32), Arg::I(hd as i32)])?;
                                self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                                have_latent = true;
                            }
                        }
                        sl.comp_src = li;
                    }
                    if is_idx_src {
                        if compress_len == 0 {
                            sl.topk_k = 0;
                        } else if bidx {
                            // Wave 16A `idx`: this stream's pre-work now (idx_k row, idx_proj weights into its `iw` row, scale);
                            // the indexer score of every stream runs in one launch and the topk after the loop
                            let iq_i = scratch.iq.ptr + (bi * c.idx_heads * c.idx_dim * 4) as u64;
                            let iw_i = scratch.iw.ptr + (bi * c.idx_heads * 4) as u64;
                            let (kc, nvis, end) = self.indexer_pre_slot(li, sl, t, have_latent, x_i, iw_i, tokp_i, lat_i)?;
                            let score = self.attn_part.ptr + (bi * idx_max_end * 4) as u64;
                            idx_pk[idx_rows] = IdxDesc { q: iq_i, k: kc, w: iw_i, score, n_vis: nvis, n: end as i32, pad: 0 };
                            idx_slots[idx_rows] = si;
                            idx_rows += 1;
                        } else {
                            self.indexer_for_slot(li, sl, t, have_latent, x_i, scratch.iq.ptr + (bi * c.idx_heads * c.idx_dim * 4) as u64, tokp_i, lat_i)?;
                        }
                    }
                    if have_latent {
                        self.rope(lat_i, 1, hd, true, t + 1 - ratio, false)?;
                        self.fake_fp4(lat_i, hd, 16, true)?;
                        let n = sl.layers[li].n_comp;
                        self.store_bf16(lat_i, sl.layers[li].comp_cache.as_ref().unwrap().ptr + (n * hd * 2) as u64, hd)?;
                        sl.layers[li].n_comp += 1;
                    }
                    n_comp_rows = sl.topk_k;
                }
                if bidx {
                    continue; // Wave 16A `idx`: the stream's topk and attention descriptor follow the batched indexer after this loop
                }

                let l = &self.layers[li];
                let comp_ptr = if n_comp_rows > 0 { sl.layers[sl.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
                let rows_attn = w + n_comp_rows;
                let s16 = self.attn_splits(hd, rows_attn)?;
                let s = if batched && wave14a().0 {
                    let chunk_start = bi / crate::handoff::MAXT * crate::handoff::MAXT;
                    let n_chunk = crate::handoff::MAXT.min(b - chunk_start);
                    if wave16b().1 {
                        batch_attn_splits_gate(rows_attn, s16, n_chunk, nh / 16, wave16b_split_gate(self.g.sms))
                    } else {
                        batch_attn_splits(rows_attn, s16, n_chunk, nh / 16, self.g.sms)
                    }
                } else {
                    s16
                };
                if batched {
                    descs[bi] = AttnDesc { win: win_ptr, comp: comp_ptr, comp_idx: sl.comp_idx.ptr, k: n_comp_rows as i32, s: s as i32, pos: t as i32, pad: 0 };
                    continue;
                }
                self.g.launch(
                    self.k[tile_k],
                    (1, (nh / 16) as u32, s as u32),
                    256,
                    0,
                    &[Arg::P(q_i), Arg::P(win_ptr), Arg::P(tokp_i), Arg::I(w as i32), Arg::P(comp_ptr), Arg::P(sl.comp_idx.ptr), Arg::I(n_comp_rows as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)],
                )?;
                self.g.launch(
                    self.k["sparse_attn_merge_rf"],
                    (1, nh as u32, 1),
                    (hd / 2) as u32,
                    0,
                    &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(o_i), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32)],
                )?;
            }
            if bidx && idx_rows > 0 {
                // Wave 16A `idx`: one indexer_score_batch for every stream of this layer, then each stream's topk on its score row
                self.g.launch(
                    self.k["indexer_score_batch"],
                    ((idx_max_end as u32).div_ceil(8), idx_rows as u32, 1),
                    256,
                    0,
                    &[Arg::Raw(idx_pk.as_ptr() as usize), Arg::I(c.idx_heads as i32), Arg::I(c.idx_dim as i32)],
                )?;
                // Wave 18B `topkb`: the single-level topk (and, on the candidate layer, block-max) levels of every stream
                // of this layer in one `topk_level_batch` launch (72 launches/step -> 9 at B = 8), per-stream descriptors
                // by value; multi-level rows and the grid-wide block-max path fall back to the per-stream launches.
                let bs = c.cand_block;
                let mut done = false;
                if wave18b().topkb && idx_rows > 1 && idx_rows <= BATCH_PACK {
                    let mut rows_blk = [BatchRow::default(); BATCH_PACK];
                    let mut rows_top = [BatchRow::default(); BATCH_PACK];
                    for r in 0..idx_rows {
                        let si = idx_slots[r];
                        let dsc = idx_pk[r];
                        let end = dsc.n as usize;
                        let nb = end.div_ceil(bs) as i32;
                        let sl = &slots[si];
                        rows_blk[r] = BatchRow {
                            scores: dsc.score,
                            keep: sl.keep.ptr,
                            lds: dsc.n,
                            ldin: nb,
                            n: dsc.n,
                            ldk: nb,
                            ..Default::default()
                        };
                        let mask = if li > c.cand_layer { sl.keep.ptr } else { 0 };
                        rows_top[r] = BatchRow {
                            scores: dsc.score,
                            mask,
                            pos: sl.comp_idx.ptr,
                            lds: dsc.n,
                            ldm: nb,
                            ldin: dsc.n,
                            n: dsc.n,
                            ..Default::default()
                        };
                    }
                    let blk_ok = li != c.cand_layer || crate::topk::batch_ok(&rows_blk[..idx_rows], c.cand_blocks, bs, 1);
                    if blk_ok && crate::topk::batch_ok(&rows_top[..idx_rows], c.idx_topk, bs, 0) {
                        if li == c.cand_layer {
                            self.topk.batch(&self.g, &rows_blk[..idx_rows], c.cand_blocks, bs, 1)?;
                        }
                        self.topk.batch(&self.g, &rows_top[..idx_rows], c.idx_topk, bs, 0)?;
                        for r in 0..idx_rows {
                            slots[idx_slots[r]].topk_k = c.idx_topk.min(idx_pk[r].n as usize);
                        }
                        done = true;
                    }
                }
                if !done {
                    for r in 0..idx_rows {
                        let si = idx_slots[r];
                        let dsc = idx_pk[r];
                        self.indexer_topk_slot(li, &mut slots[si], dsc.score, dsc.n as usize)?;
                    }
                }
            }
            if bidx {
                // every stream's attention descriptor, now that its topk_k is known
                for (bi, &si) in active.iter().enumerate() {
                    let sl = &slots[si];
                    let t = sl.pos;
                    let n_comp_rows = sl.topk_k;
                    let comp_ptr = if n_comp_rows > 0 { sl.layers[sl.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
                    let rows_attn = w + n_comp_rows;
                    let s16 = self.attn_splits(hd, rows_attn)?;
                    let s = if wave14a().0 {
                        let chunk_start = bi / crate::handoff::MAXT * crate::handoff::MAXT;
                        let n_chunk = crate::handoff::MAXT.min(b - chunk_start);
                        batch_attn_splits(rows_attn, s16, n_chunk, nh / 16, self.g.sms)
                    } else {
                        s16
                    };
                    descs[bi] = AttnDesc { win: sl.layers[li].window.ptr, comp: comp_ptr, comp_idx: sl.comp_idx.ptr, k: n_comp_rows as i32, s: s as i32, pos: t as i32, pad: 0 };
                }
            }
            if batched {
                let l = &self.layers[li];
                // every stream's window row in one launch
                if let Some(k) = scratch.k12c.1.filter(|_| b <= PACK_ROWS) {
                    // Wave 12C: the descriptors are the launch's argument, and the kernel stores them in `descs_dev` for the two kernels after it in the stream
                    let mut pk = [AttnDesc::default(); PACK_ROWS];
                    pk[..b].copy_from_slice(&descs[..b]);
                    self.g.launch(
                        k,
                        (b as u32, 1, 1),
                        1024,
                        0,
                        &[
                            Arg::P(scratch.kv.ptr),
                            Arg::P(l.kv_norm.ptr),
                            Arg::I(hd as i32),
                            Arg::F(c.eps),
                            Arg::P(f.ptr),
                            Arg::I(c.rope_dim as i32),
                            Arg::Raw(pk.as_ptr() as usize),
                            Arg::P(descs_dev),
                            Arg::I(w as i32),
                        ],
                    )?;
                } else {
                    self.g.htod(descs_dev, &descs[..b])?;
                    self.g.launch(
                        self.k["kv_norm_rope_store_batch"],
                        (b as u32, 1, 1),
                        1024,
                        0,
                        &[Arg::P(scratch.kv.ptr), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::P(descs_dev), Arg::I(w as i32)],
                    )?;
                }
                // Attention and merge per chunk of MAXT streams: every stream of a chunk keeps its split partials in a slot of
                // `attn_part` (the 8 `ATTN_SPLITS_MAIN`-split slots it has always had), so the buffer, and with it the
                // experts' placement, is the same as without batching. Each stream runs its own split count (`attn_splits`),
                // so a stream's output is the single-stream launch's.
                // Wave 16B picks the tile and merge kernels of the chunk: part16 runs the 16-bit partial layout (part_ld
                // in bytes, a row of hd halfs of acc / l then m, l) with the 12c16 merge; spill swaps in the spill-free
                // tile of the same layout. Without them the d8e921f kernels (part_ld in floats).
                let (tile_k, merge_k, part16) = match (scratch.k16b.tile16, scratch.k16b.merge16) {
                    (Some(t16), Some(m16)) => (scratch.k16b.tile16_ns.unwrap_or(t16), m16, true),
                    _ => (scratch.k16b.tile_ns.unwrap_or(self.k["sparse_attn_tile75_batch"]), scratch.k12c.0.unwrap_or(self.k["sparse_attn_merge_rf_batch"]), false),
                };
                let part_ld = if part16 { ATTN_SPLITS_MAIN * nh * (hd * 2 + 8) } else { ATTN_SPLITS_MAIN * nh * (hd + 2) };
                for (c0, n) in crate::handoff::token_tiles(b) {
                    let dc = descs_dev + (c0 * std::mem::size_of::<AttnDesc>()) as u64;
                    let s_max = descs[c0..c0 + n].iter().map(|d| d.s).max().unwrap_or(1).max(1) as u32;
                    self.g.launch(
                        tile_k,
                        (n as u32, (nh / 16) as u32, s_max),
                        256,
                        0,
                        &[Arg::P(scratch.q.ptr + (c0 * nh * hd * 4) as u64), Arg::P(scratch.tokp.ptr + (c0 * 256 * 4) as u64), Arg::I(256), Arg::I(w as i32), Arg::P(self.attn_part.ptr), Arg::I(part_ld as i32), Arg::P(dc), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)],
                    )?;
                    self.g.launch(
                        merge_k,
                        (n as u32, nh as u32, 1),
                        (hd / 2) as u32,
                        0,
                        &[Arg::P(self.attn_part.ptr), Arg::I(part_ld as i32), Arg::P(l.sinks.ptr), Arg::P(scratch.o.ptr + (c0 * nh * hd * 4) as u64), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::P(dc)],
                    )?;
                }
            }

            // 3e. Batched grouped o_a, bf16 rounding, o_b, and attention hc_post across all B streams!
            {
                let l = &self.layers[li];
                if l.o_a.q6.is_some() && c.o_lora % 16 == 0 {
                    let (planes, _, _) = l.o_a.planes(0);
                    let [lo, hi, sc, d_p] = planes;
                    let (kn, rpb) = if l.o_a.ty == GType::Q5K { ("gemv_q5g4", 16) } else { ("gemv_q6g4", 16) };
                    // Q6 planes: all b rows in one fused f16 tensor-core GEMM (o_a's 8 groups read their slice of o), the weights read once;
                    // false = it does not apply (Q5_K, fewer rows than DSX_Q6K_HMMA_MIN_M, DSX_Q6K_HMMA=0): the tiles below
                    let fused = l.o_a.ty != GType::Q5K && self.gemv_q6k_hmma(&planes, oa_rows, gsz, scratch.o.ptr, nh * hd, scratch.r.ptr, oa_rows, b, c.o_lora, gsz)?;
                    if !fused {
                        // the kernel holds MAXT rows of x: more streams run in tiles of 8, each row the same dot in any tile
                        Self::for_token_tiles(b, scratch.o.ptr, nh * hd, scratch.r.ptr, oa_rows, |x, y, tile| {
                            self.g.launch(
                                self.k[kn],
                                ((oa_rows as u32).div_ceil(rpb), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(lo), Arg::P(x), Arg::P(y),
                                    Arg::I(oa_rows as i32), Arg::I(gsz as i32), Arg::I(tile as i32), Arg::I((nh * hd) as i32), Arg::I(oa_rows as i32),
                                    Arg::P(hi), Arg::P(sc), Arg::P(d_p), Arg::I(c.o_lora as i32), Arg::I(gsz as i32),
                                ],
                            )
                        })?;
                    }
                } else {
                    for gi in 0..c.o_groups {
                        self.gemv_rows_ld(
                            &l.o_a,
                            gi * c.o_lora,
                            c.o_lora,
                            scratch.o.ptr + (gi * gsz * 4) as u64,
                            nh * hd,
                            scratch.r.ptr + (gi * c.o_lora * 4) as u64,
                            oa_rows,
                            b,
                        )?;
                    }
                }
                let nr = b * oa_rows;
                // Wave 19B `obhc`: o_b's Q6 GEMM with the closing hc_post in its epilogue (hc_post_grid skipped below)
                let mut obhc_done = false;
                if wave10_fuse() && self.q6k_fusable(&l.o_b, b) && l.o_b.cols == oa_rows && oa_rows % 8 == 0 {
                    // bf16 rounding of o_a's rows and o_b's f16 copy of them in one launch (DSX_WAVE10_FUSE)
                    self.round_act_launch(scratch.r.ptr, self.actq.ptr, oa_rows, b)?;
                    if wave19b().obhc {
                        let planes = l.o_b.planes(0).0;
                        obhc_done = self.gemv_q6k_hmma_obhc(
                            &planes,
                            l.o_b.rows,
                            l.o_b.cols,
                            scratch.r.ptr,
                            oa_rows,
                            scratch.a.ptr,
                            l.o_b.rows,
                            b,
                            l.o_b.rows,
                            scratch.h.ptr,
                            scratch.mix_a.ptr,
                            d,
                            true,
                        )?;
                    }
                    if !obhc_done {
                        self.gemv_t_b_act(&l.o_b, scratch.r.ptr, scratch.a.ptr, b, Some((scratch.r.ptr, oa_rows, b)))?;
                    }
                } else {
                    self.g.launch(self.k["round_bf16"], ((nr as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(scratch.r.ptr), Arg::I(nr as i32)])?;
                    self.gemv_t_b(&l.o_b, scratch.r.ptr, scratch.a.ptr, b)?;
                }
                if !obhc_done {
                    self.hc_post_launch(scratch.h.ptr, scratch.a.ptr, scratch.mix_a.ptr, d, b)?;
                }
            }

            // 3f. Batched FFN pre-norm, mixes, MoE (GPU0 + GPU1 + Broadwell multi-token CPU!), and hc_post.
            let ffn_act: ActRows = {
                let l = &self.layers[li];
                // hc_mixes_dec reads h and writes mix_f(li), not x: it runs first so hc_pre and the norm are one launch
                self.hc_mixes_dec(scratch, &l.hc_ffn, scratch.mix_f(li), b)?;
                // with the shared expert's gate a fused Q6 GEMM, that launch also leaves x's f16 rows in `actq` (DSX_WAVE10_FUSE)
                self.hc_pre_rms_rows_act(scratch, scratch.mix_a.ptr, &l.ffn_norm, true, b, &l.sh_gate)?
            };
            // DSX_DEFER: each row's low-ranked CPU experts enter its residual in the next layer, with this layer's post
            // weights (`mix_f(li)`, read there as `prev_mix`); the last layer waits for all of them inside this call, so
            // every row's residual is complete before the head. Unset, the call is exact.
            self.moe_fast_rows(li, scratch.x.ptr, scratch.a.ptr, b, Some(RowResidual { h: scratch.h.ptr, prev_mix: scratch.mix_f(li + 1), mix: scratch.mix_f(li), x_act: ffn_act, stage: scratch.o.ptr, stage_bytes: scratch.o.bytes }))?;
            // DSX_WAVE10_FUSE: the closing hc_post ran inside the combine launch (`combine_post_rows`)
            if !std::mem::take(&mut self.post_ffn_done) {
                self.hc_post_launch(scratch.h.ptr, scratch.a.ptr, scratch.mix_f(li), d, b)?;
            }
            if dump {
                // same files as the native step (`gpu_p{pos}_l{li}.bin`), tag `bat{row}`: each row's residual after the layer
                let hv: Vec<f32> = self.g.download(scratch.h.ptr, b * hc * d)?;
                for (bi, &si) in active.iter().enumerate() {
                    crate::model::dump(&format!("bat{bi}"), slots[si].pos, li, &hv[bi * hc * d..(bi + 1) * hc * d]);
                }
            }
        }
        (self.cur_visit, self.cur_pass, self.cur_lora) = (0, 0, None);

        // 5. Batched out_norm + head logits across all B streams (head read ONCE!).
        self.hc_pre_rms_rows(scratch, scratch.mix_f(c.n_layers - 1), &self.out_norm, false, b)?;
        self.gemv_t_b(&self.head, scratch.x.ptr, scratch.logits.ptr, b)?;
        if read.iter().any(|r| *r != RowRead::Full) {
            self.enqueue_sample(scratch, read)?;
        }
        let t_enq = t_step.elapsed();
        // the step's only host sync (it also completes every async copy out of the pinned staging above)
        let out = self.read_rows(scratch, read)?;
        // The next step starts from these tokens (a caller feeds a stream's pick back): queue the page reads of their embedding rows now, so they run during
        // `after_pass` and the caller's turnaround and not at the next step's staging, which dequantises the rows right after queueing them (a cold row is an
        // NVMe read there). A hint only: the step has no use for a token nobody feeds back, and WILLNEED of a resident page costs one syscall. DSX_WAVE10_FUSE=0 skips it.
        if wave10_fuse() {
            for r in &out {
                if let RowOut::Token(tk) = r {
                    super::prefill::willneed(m.embed.row(*tk as usize));
                }
            }
        }
        // sample_f32_batch's second word per stream: any non-finite logit (the single-token step's warning, once)
        if !self.warned_nan && read.iter().any(|r| *r != RowRead::Full) && scratch.picks(b).chunks(2).any(|p| p[1] != 0) {
            self.warned_nan = true;
            eprintln!("warning: non-finite logits in a batched step of {b} streams; the routers fall back to valid experts");
        }
        // GPU0 is done, so GPU1's plan is fully enqueued; this only collects the aux thread's result
        self.aux_join()?;
        drop(gather);
        if batch_prof() {
            let (ms, cs) = (t_step.elapsed().as_secs_f64() * 1e3, self.cpu_stats().since(&cpu0.unwrap_or_default()));
            let busy = cs.busy_ns as f64 * 1e-6;
            eprintln!(
                "batch step B={b}: {ms:.1} ms, CPU busy {busy:.1} ms ({:.0}%) wait {:.1} ms, picks {} (CPU {}), CPU expert reads {}, DSX_DEFER {}",
                100.0 * busy / ms.max(1e-9),
                cs.idle_ns as f64 * 1e-6,
                cs.picks,
                cs.cpu_picks,
                cs.unique,
                crate::handoff::defer().map_or("off".to_string(), |r| r.to_string())
            );
            let f = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            eprintln!(
                "  host: layer 0 launched at {:.2} ms (commit {:.2}, stage {:.2} = history {:.2} + gather thread and page reads {:.2} + embedding rows {:.2} + uploads {:.2}, aux enqueue {:.2}), Engram rows waited {:.2} ms, last launch at {:.1} ms, logits back at {:.1} ms",
                f(t_aux),
                f(t_commit),
                f(t_stage - t_commit),
                f(t_pre - t_commit),
                f(t_spawn - t_pre),
                f(t_embed - t_spawn),
                f(t_stage - t_embed),
                f(t_aux - t_stage),
                f(eng_wait),
                f(t_enq),
                ms
            );
            if let (Some(a), Some(b)) = (pcie0, self.worker.as_ref().and_then(|w| w.pcie_stats())) {
                let s = b.since(&a);
                eprintln!("  PCIe offloaded experts {} ({} picks over {} layers, {} lane results recomputed by the CPU), CPU waited {:.1} ms for the lanes", s.experts, s.picks, s.layers, s.fallbacks, s.wait_ns as f64 * 1e-6);
            }
        }

        for &si in active {
            slots[si].pos += 1;
        }
        self.seq_base += self.n_visits() as u32;
        let t_after = std::time::Instant::now();
        self.after_pass(b)?;
        if batch_prof() {
            eprintln!("  host: after_pass (expert replacements, tiering) {:.2} ms", t_after.elapsed().as_secs_f64() * 1e3);
        }
        Ok(out)
    }

    /// Queue the device's reduction of the head's logits after the head: the draws up (`Greedy` and `Full` streams `active = 0`: they get the
    /// argmax, a `Full` stream's is ignored), `sample_f32_batch` over all `read.len()` rows, and 8 bytes a stream back into the pinned picks.
    fn enqueue_sample(&self, scratch: &BatchScratch, read: &[RowRead]) -> Result<()> {
        let (b, vocab) = (read.len(), self.m.cfg.vocab);
        let draws = if read.iter().any(|r| matches!(r, RowRead::Sample { .. })) {
            for (d, r) in scratch.draws_stage().iter_mut().zip(read) {
                *d = match *r {
                    RowRead::Sample { temperature, uniform } => SampleDraw { temperature, active: 1, uniform },
                    _ => SampleDraw::default(),
                };
            }
            self.g.htod_ptr(scratch.samp.ptr, scratch.samp_host.host_ptr(), b * std::mem::size_of::<SampleDraw>())?;
            scratch.samp.ptr
        } else {
            0 // every stream is greedy: the kernel reads no draws
        };
        self.g.launch(self.k["sample_f32_batch"], (b as u32, 1, 1), 1024, 0, &[Arg::P(scratch.logits.ptr), Arg::I(vocab as i32), Arg::I(vocab as i32), Arg::P(draws), Arg::P(scratch.picks_dev())])?;
        self.g.dtoh_ptr(scratch.picks_host(), scratch.picks_dev(), b * 8)
    }

    /// The step's one host sync, then every stream's result: the token `sample_f32_batch` left in the pinned picks, or a `Full` stream's logits row
    /// (its own download: the streams that asked for a token never copy their logits).
    fn read_rows(&self, scratch: &BatchScratch, read: &[RowRead]) -> Result<Vec<RowOut>> {
        let (b, vocab) = (read.len(), self.m.cfg.vocab);
        self.g.sync()?;
        let picks = scratch.picks(b);
        read.iter()
            .enumerate()
            .map(|(bi, r)| -> Result<RowOut> {
                match r {
                    RowRead::Full => Ok(RowOut::Logits(self.g.download::<f32>(scratch.logits.ptr + (bi * vocab * 4) as u64, vocab)?)),
                    _ => Ok(RowOut::Token(picks[2 * bi])),
                }
            })
            .collect()
    }

    /// `hc_pre` of `b` rows of `scratch.h` with the 4 pre weights at `mix` ([b][24] f32) into `scratch.x`, then `rmsnorm(x, w)` in place: one
    /// launch (`hc_pre_norm_rows`, bit-identical to the pair), or the pair when DSX_BATCH_FUSE=0 or dim > 8192 (the kernel's 8 x 1024 row cache).
    fn hc_pre_rms_rows(&self, scratch: &BatchScratch, mix: u64, w: &Buf, round: bool, b: usize) -> Result<()> {
        let c = &self.m.cfg;
        let d = c.dim;
        if batch_fuse() && d <= 8192 {
            return self.g.launch(
                self.k["hc_pre_norm_rows"],
                ((d as u32).div_ceil(1024), b as u32, 1),
                1024,
                0,
                &[Arg::P(scratch.h.ptr), Arg::P(mix), Arg::P(scratch.x.ptr), Arg::P(w.ptr), Arg::I(d as i32), Arg::F(c.eps), Arg::I(round as i32)],
            );
        }
        self.g.launch(self.k["hc_pre"], (b as u32, 1, 1), 256, 0, &[Arg::P(scratch.h.ptr), Arg::P(mix), Arg::I(0), Arg::P(scratch.x.ptr), Arg::I(d as i32)])?;
        self.rms_rows(scratch.x.ptr, w, scratch.x.ptr, d, b, round)
    }

    /// `hc_pre_rms_rows`, and when the f16 copy of its output `x` feeds a fused Q6 GEMM (`w`, taking x as its input) that copy too: `hc_pre_norm_act_rows`
    /// is `hc_pre_norm_rows` and `q6k_act_f16_75` in one launch (DSX_WAVE10_FUSE). Returns the rows `actq` then holds, for the GEMM to take (`gemv_t_b_act`);
    /// None after the plain launches.
    fn hc_pre_rms_rows_act(&self, scratch: &BatchScratch, mix: u64, w: &Buf, round: bool, b: usize, gemm: &super::DMat) -> Result<ActRows> {
        let c = &self.m.cfg;
        let d = c.dim;
        if wave10_fuse() && batch_fuse() && d <= 8192 && d % 8 == 0 && gemm.cols == d && self.q6k_fusable(gemm, b) {
            self.g.launch(
                self.k["hc_pre_norm_act_rows"],
                ((d as u32).div_ceil(1024), b as u32, 1),
                1024,
                0,
                &[Arg::P(scratch.h.ptr), Arg::P(mix), Arg::P(scratch.x.ptr), Arg::P(w.ptr), Arg::I(d as i32), Arg::F(c.eps), Arg::I(round as i32), Arg::P(self.actq.ptr)],
            )?;
            return Ok(Some((scratch.x.ptr, d, b)));
        }
        self.hc_pre_rms_rows(scratch, mix, w, round, b)?;
        Ok(None)
    }

    /// Hyper-connection mixes of `b` rows of `scratch.h`, bit-identical to the single-token decode's `hc_mixes`
    /// (`hc_part` x 8 splits, then `hc_reduce` + the warp `hc_finish_w` = its `hc_reduce_finish`). Prefill's
    /// `hc_mixes_rows` (`hc_dots_t`) sums the dots in another order. DSX_WAVE10_FUSE: one launch (`hc_part_fin`: the last block of a row reduces and finishes it).
    fn hc_mixes_dec(&self, scratch: &BatchScratch, fnw: &(super::DMat, Buf, Buf), out: u64, b: usize) -> Result<()> {
        let c = &self.m.cfg;
        let hcd = (c.hc * c.dim) as i32;
        if wave10_fuse() {
            // Wave 14A: 8 dots a block (`HCPF_GROUP` in wave10a_kernels.cuh), 4 groups of the 25 dots, from B = 4 rows.
            // Wave 19B `hc`: rows shared across dot groups (R rows a block, G groups): grid (G, b / R, S).
            let (kn, gx, gy) = if wave19b().hc && wave14a().1 && b >= 4 && b % 4 == 0 {
                ("hc_part_fin19b", 6u32, (b / 4) as u32)
            } else if wave19b().hc && wave14a().1 && b >= 4 && b % 2 == 0 {
                ("hc_part_fin19b_r2", 4u32, (b / 2) as u32)
            } else if hc_part_fin14a_for(b, wave14a().1) {
                ("hc_part_fin14a", 4u32, b as u32)
            } else {
                ("hc_part_fin", 25u32, b as u32)
            };
            return self.g.launch(
                self.k[kn],
                (gx, gy, HC_SPLITS as u32),
                256,
                0,
                &[
                    Arg::P(fnw.0.buf.ptr), Arg::P(scratch.h.ptr), Arg::P(scratch.hc_part.ptr), Arg::I(hcd), Arg::I(HC_SPLITS as i32), Arg::F(c.eps), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr),
                    Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::P(out), Arg::P(scratch.hc_cnt.ptr),
                ],
            );
        }
        self.g.launch(self.k["hc_part"], (25, b as u32, HC_SPLITS as u32), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(scratch.h.ptr), Arg::P(scratch.hc_part.ptr), Arg::I(hcd), Arg::I(HC_SPLITS as i32)])?;
        self.g.launch(self.k["hc_reduce"], (b as u32, 1, 1), 32, 0, &[Arg::P(scratch.hc_part.ptr), Arg::P(out), Arg::I(hcd), Arg::I(HC_SPLITS as i32), Arg::F(c.eps)])?;
        self.g.launch(self.k["hc_finish_w"], ((b as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(out), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::I(b as i32)])
    }

    /// Wave 18B `grid`: `rope_pos_grid` with the (head, pair) loop split over grid.y (`ceil(heads * rd / 2 / 256)` blocks a
    /// row) in place of `rope_pos` (one block a row); bit-identical (every pair independent), `rope_pos` when the word is off.
    fn rope_pos_rows_18b(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: u64, rows: usize, inverse: bool) -> Result<()> {
        if !wave18b().grid {
            return self.rope_rows(x, heads, hd, compressed, pos, rows, inverse);
        }
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        let rd = self.m.cfg.rope_dim;
        let splits = ((heads * rd / 2) as u32).div_ceil(256).max(1);
        self.g.launch(
            self.k["rope_pos_grid"],
            (rows as u32, splits, 1),
            256,
            0,
            &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(rd as i32), Arg::I((heads * hd) as i32), Arg::P(pos), Arg::I(inverse as i32)],
        )
    }

    /// Wave 18B `grid`: `hc_post_grid` (grid (ceil(d / 256), b), block 256) in place of `hc_post` (grid (b, 1)); the same
    /// `hc_post_elem` per element, so bit-identical. Falls back to `hc_post` with the word off.
    fn hc_post_launch(&self, h: u64, x: u64, mixes: u64, d: usize, b: usize) -> Result<()> {
        if wave18b().grid {
            return self.g.launch(
                self.k["hc_post_grid"],
                ((d as u32).div_ceil(256), b as u32, 1),
                256,
                0,
                &[Arg::P(h), Arg::P(x), Arg::P(mixes), Arg::I(d as i32)],
            );
        }
        self.g.launch(self.k["hc_post"], (b as u32, 1, 1), 256, 0, &[Arg::P(h), Arg::P(x), Arg::P(mixes), Arg::I(d as i32)])
    }

    /// Wave 18B `grid`: `round_act_f16_b512` (block 512, float4 rounding, same row max and conversion) in place of
    /// `round_act_f16` (block 256) when ldx % 8 == 0 and the rows are 16-byte aligned (both already required by
    /// `act_f16_row`); bit-identical.
    fn round_act_launch(&self, x: u64, y: u64, ldx: usize, b: usize) -> Result<()> {
        let wide = wave18b().grid && ldx % 8 == 0 && x % 16 == 0 && y % 16 == 0;
        let (kn, block) = if wide { ("round_act_f16_b512", 512u32) } else { ("round_act_f16", 256u32) };
        self.g.launch(self.k[kn], (b as u32, 1, 1), block, 0, &[Arg::P(x), Arg::P(y), Arg::I(ldx as i32)])
    }

    /// One Wave 18B `compb` launch: n <= COMP_BATCH streams of `w`'s Q8R GEMV in a single `gemv_q8r_sk1_batch` launch
    /// (grid (rows, n), block 128; the (x, y) pairs as scalar pointer arguments, 0 HtoD copies). Same per-stream arithmetic
    /// as `gemv_q8r_sk1` (the one-row `gemv` call it replaces), bit-identical.
    fn gemv_q8r_sk1_batch_launch(&self, w: &super::DMat, xy: &[(u64, u64); COMP_BATCH], n: usize) -> Result<()> {
        let (wp, sp, _) = w.ptrs(0);
        let mut args = vec![Arg::I(n as i32), Arg::P(wp), Arg::I(w.rows as i32), Arg::I(w.cols as i32), Arg::P(sp)];
        for &(x, y) in xy {
            args.push(Arg::P(x));
            args.push(Arg::P(y));
        }
        self.g.launch(self.k["gemv_q8r_sk1_batch"], (w.rows as u32, n as u32, 1), 128, 0, &args)
    }

    /// One stream's indexer query projection weights and (when `have_latent`) its new idx_cache row: the per-stream part
    /// of `indexer_for_slot`, with the idx_proj output written to `iw_i` (the per-stream launch writes `self.iw`; Wave
    /// 16A `idx` batches the scores of every stream and gives each its own `scratch.iw` row). Returns `(k, n_vis, end)`.
    #[allow(clippy::too_many_arguments)]
    fn indexer_pre_slot(&self, li: usize, sl: &mut KvSlot, t: usize, have_latent: bool, x_i: u64, iw_i: u64, tokp_i: u64, lat: u64) -> Result<(u64, u64, usize)> {
        let m = self.m;
        let c = &m.cfg;
        let ratio = m.layers[li].ratio;
        let (id, nh) = (c.idx_dim, c.idx_heads);
        let l = &self.layers[li];
        if c.kv_sources.contains(&li) {
            if have_latent {
                self.gemv(l.idx_k.as_ref().unwrap(), lat, self.tmp.ptr)?;
                self.rmsnorm(self.tmp.ptr, l.idx_k_norm.as_ref().unwrap(), self.tmp.ptr, id, false)?;
                self.rope(self.tmp.ptr, 1, id, true, t + 1 - ratio, false)?;
                self.fake_fp4(self.tmp.ptr, id, 32, false)?;
                let n = sl.layers[li].n_idx;
                self.store_bf16(self.tmp.ptr, sl.layers[li].idx_cache.as_ref().unwrap().ptr + (n * id * 2) as u64, id)?;
                sl.layers[li].n_idx += 1;
            }
            sl.idxk_src = li;
        }
        self.gemv(l.idx_proj.as_ref().unwrap(), x_i, iw_i)?;
        let wscale = (id as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (1, 1, 1), 32, 0, &[Arg::P(iw_i), Arg::I(nh as i32), Arg::F(wscale)])?;
        let end = (t + 1) / ratio;
        let nvis = tokp_i + 4 * (c.window + if ratio == 1 { 0 } else { 1 }) as u64;
        let kc = sl.layers[sl.idxk_src].idx_cache.as_ref().unwrap().ptr;
        Ok((kc, nvis, end))
    }

    /// One stream's topk over its `end` indexer scores at `score_ptr` (the second half of `indexer_for_slot`): the
    /// candidate-block mask on the candidate layer, the top-k `comp_idx` and `topk_k`.
    fn indexer_topk_slot(&self, li: usize, sl: &mut KvSlot, score_ptr: u64, end: usize) -> Result<()> {
        let c = &self.m.cfg;
        let rows = crate::topk::Rows { scores: score_ptr, lds: end, rows: 1, ns: 0, n_max: end };
        if li == c.cand_layer {
            self.topk.blocks(&self.g, &rows, c.cand_block, c.cand_blocks, sl.keep.ptr, end.div_ceil(c.cand_block), self.topk_scratch.ptr)?;
        }
        let mask = if li > c.cand_layer { sl.keep.ptr } else { 0 };
        self.topk.topk(&self.g, &rows, c.idx_topk, mask, end.div_ceil(c.cand_block), c.cand_block, sl.comp_idx.ptr, c.idx_topk, self.topk_scratch.ptr)?;
        sl.topk_k = c.idx_topk.min(end);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer_for_slot(
        &self,
        li: usize,
        sl: &mut KvSlot,
        t: usize,
        have_latent: bool,
        x_i: u64,
        iq_i: u64,
        tokp_i: u64,
        lat: u64,
    ) -> Result<()> {
        let (id, nh) = (self.m.cfg.idx_dim, self.m.cfg.idx_heads);
        let (kc, nvis, end) = self.indexer_pre_slot(li, sl, t, have_latent, x_i, self.iw.ptr, tokp_i, lat)?;
        // this stream's queries (projected, roped and rounded for all streams by the layer loop): iq_i
        self.g.launch(
            self.k["indexer_score"],
            ((end as u32).div_ceil(8), 1, 1),
            256,
            0,
            &[Arg::P(iq_i), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::I(nh as i32), Arg::I(id as i32)],
        )?;
        self.indexer_topk_slot(li, sl, self.score.ptr, end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Wave 14A's batched split choice: the 32-row partition only when its tile grid still holds two waves of 3 blocks per SM,
    /// and never in place of a partition that is already 32-row (DSX_ATTN_TILE16=0).
    #[test]
    fn batch_attn_splits_halves_only_with_two_waves_and_keeps_32_row_partitions() {
        let sms = 68;
        // 640 rows (window 128 + top-512): 16-row splits 40, 32-row splits 20
        assert_eq!(batch_attn_splits(640, 40, 8, 4, sms), 20); // B = 8: 8 x 4 x 20 = 640 blocks >= 408
        assert_eq!(batch_attn_splits(640, 40, 4, 4, sms), 40); // B = 4: 320 blocks < 408
        assert_eq!(batch_attn_splits(640, 40, 2, 4, sms), 40); // B = 2: 160 blocks
        // a 32-row partition already (DSX_ATTN_TILE16=0, or a non-tile75 shape) is left alone
        assert_eq!(batch_attn_splits(640, 20, 8, 4, sms), 20);
        // few rows: 128 rows (window only): s16 8, s32 4; 8 x 4 x 4 = 128 blocks < 408
        assert_eq!(batch_attn_splits(128, 8, 8, 4, sms), 8);
        // 512 rows: s16 32, s32 16; 8 x 4 x 16 = 512 blocks >= 408
        assert_eq!(batch_attn_splits(512, 32, 8, 4, sms), 16);
        // the split count is the same for every stream of a chunk; a stream's own row count decides its partition
        assert_eq!(batch_attn_splits(1, 1, 8, 4, sms), 1);
        assert_eq!(batch_attn_splits(33, 3, 8, 4, sms), 3); // blocks 8 x 4 x 2 = 64 < 408 -> stays 3
        assert_eq!(batch_attn_splits(33, 3, 32, 8, sms), 2); // 32 x 8 x 2 = 512 >= 408 -> 2
    }

    /// `DSX_WAVE14A` words: `0` neither, `split` / `kernel` one each, `1` and unset both.
    #[test]
    fn wave14a_parse_words() {
        assert_eq!(wave14a_parse(None), (true, true));
        assert_eq!(wave14a_parse(Some("1")), (true, true));
        assert_eq!(wave14a_parse(Some("0")), (false, false));
        assert_eq!(wave14a_parse(Some("split")), (true, false));
        assert_eq!(wave14a_parse(Some("kernel")), (false, true));
    }

    /// `hc_part_fin14a` starts at B = 4 rows and only with the kernel switch on.
    #[test]
    fn hc_part_fin14a_starts_at_b4() {
        assert!(!hc_part_fin14a_for(1, true));
        assert!(!hc_part_fin14a_for(3, true));
        assert!(hc_part_fin14a_for(4, true));
        assert!(hc_part_fin14a_for(8, true));
        assert!(!hc_part_fin14a_for(8, false));
    }

    /// The `hc_part_fin14a` launch covers the 25 dots of `hc_part_fin` in groups of 8: 4 groups (8, 8, 8, 1).
    #[test]
    fn hc_part_fin14a_covers_25_dots_in_4_groups_of_8() {
        assert_eq!((25 + 8 - 1) / 8, 4);
        assert!(4 * 8 >= 25);
        assert!(3 * 8 < 25);
    }

    /// `DSX_WAVE16B` words: `0` none, `part16` / `split32` / `spill` one each, `1` and unset the winning subset.
    #[test]
    fn wave16b_parse_words() {
        assert_eq!(wave16b_parse(None), WAVE16B_WIN);
        assert_eq!(wave16b_parse(Some("1")), WAVE16B_WIN);
        assert_eq!(wave16b_parse(Some("all")), WAVE16B_WIN);
        assert_eq!(wave16b_parse(Some("0")), (false, false, false));
        assert_eq!(wave16b_parse(Some("part16")), (true, false, false));
        assert_eq!(wave16b_parse(Some("split32")), (false, true, false));
        assert_eq!(wave16b_parse(Some("spill")), (false, false, true));
        assert_eq!(wave16b_parse(Some("part16+spill")), (true, false, true));
        assert_eq!(wave16b_parse(Some("part16,split32,spill")), (true, true, true));
        assert_eq!(wave16b_parse(Some(" split32 , spill ")), (false, true, true));
    }

    /// `split32`'s one-wave gate (204 at 68 SMs) takes the 32-row partition where Wave 14A's two-wave gate (408) keeps
    /// 16-row; a `0` gate always takes it when finer splits exist. The 152-token B = 8 shapes: rows 224 (s16 14, s32 7),
    /// rows 320 (s16 20, s32 10), rows 128 (s16 8, s32 4), rows 640 (s16 40, s32 20).
    #[test]
    fn batch_attn_splits_gate_one_wave_threshold() {
        let sms = 68;
        assert_eq!(wave16b_split_gate(sms), 3 * sms);
        assert_eq!(batch_attn_splits_gate(224, 14, 8, 4, 3 * sms), 7); // 8 x 4 x 7 = 224 >= 204
        assert_eq!(batch_attn_splits(224, 14, 8, 4, sms), 14); // 224 < 408 -> Wave 14A keeps 16-row
        assert_eq!(batch_attn_splits_gate(320, 20, 8, 4, 3 * sms), 10); // 8 x 4 x 10 = 320 >= 204
        assert_eq!(batch_attn_splits(320, 20, 8, 4, sms), 20);
        assert_eq!(batch_attn_splits_gate(128, 8, 8, 4, 3 * sms), 8); // 8 x 4 x 4 = 128 < 204 -> stays 16-row
        assert_eq!(batch_attn_splits_gate(128, 8, 8, 4, 0), 4); // gate 0: 32-row anyway
        assert_eq!(batch_attn_splits_gate(640, 40, 8, 4, 3 * sms), 20); // 8 x 4 x 20 = 640 >= 204 (as Wave 14A)
        assert_eq!(batch_attn_splits_gate(640, 40, 4, 4, 3 * sms), 20); // B = 4: 4 x 4 x 20 = 320 >= 204
        assert_eq!(batch_attn_splits(640, 40, 4, 4, sms), 40); // Wave 14A B = 4: 320 < 408
        assert_eq!(batch_attn_splits_gate(640, 20, 8, 4, 3 * sms), 20); // already 32-row: unchanged
    }
}
