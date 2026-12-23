//! Decode on GPU0: the dense half of every layer on the GPU, routed experts on the CPU.
//! Step for step the same math as model.rs's reference (`ref_step`), so the two can be compared per token.

use crate::gguf::GType;
use crate::gpu::{Arg, Buf, Gpu, Kernel};
use crate::hostcache::{Extent, HostCacheArena};
use crate::model::{Mat, Model, dot, matvec};
use crate::numerics::{round_bf16, silu};
use anyhow::{Context, Result, bail};

mod batch;
mod dspark;
pub mod engram_gpu1;
mod looped;
pub mod pcie_offload;
pub mod pcie_plan;
mod prefill;
mod tp2;
mod vision;
mod vram;
pub use batch::spec as batch_spec;
pub use batch::{device_sampling, BatchScratch, KvSlot, RowOut, RowRead};
pub use dspark::{DsparkGpu, DsparkStream};
pub use vision::{VisionWeights, encode_image};
pub use vram::{HEADROOM_ENV, KV_GAP_WARN, LOW_FREE_MIB, batch_headroom, free_line};
pub use prefill::{PackedSeq, PrefillBufs, packed_prefill_enabled};
use std::collections::HashMap;

struct DMat {
    buf: Buf,
    scale: Option<Buf>,
    ty: GType,
    rows: usize,
    cols: usize,
    act_fp8: bool,
    /// Q8_0 repacked at upload: buf = int8 [rows][cols], scale = f16 [rows][cols/32] (coalesced 16-byte loads)
    q8r: bool,
    /// DSX_DENSE_Q6: requantized to 6 bits (q6.rs planes): buf = lo nibbles, q6 = (hi codes, sub-scales, super-scales)
    q6: Option<(Buf, Buf, Buf)>,
}

impl DMat {
    /// plane weights (q6 or Q5_K) at row r0: [lo, hi, sc, d] pointers and the (GEMV, f16 dequant) kernels
    fn planes(&self, r0: usize) -> ([u64; 4], &'static str, &'static str) {
        let (hi, sc, d) = self.q6.as_ref().unwrap();
        let k = self.cols;
        if self.ty == GType::Q5K {
            return ([self.buf.ptr + (r0 * k / 2) as u64, hi.ptr + (r0 * k / 8) as u64, sc.ptr + (r0 * k / 16) as u64, d.ptr + (r0 * k / 128 * 2) as u64], "gemv_q5p", "dequant_q5p_f16");
        }
        ([self.buf.ptr + (r0 * k / 2) as u64, hi.ptr + (r0 * k / 4) as u64, sc.ptr + (r0 * k / 16) as u64, d.ptr + (r0 * k / 256 * 2) as u64], "gemv_q6p", "dequant_q6p_f16")
    }

    /// (weight pointer, scale pointer, dequant type id) for rows starting at r0
    fn ptrs(&self, r0: usize) -> (u64, u64, i32) {
        if self.q8r {
            return (self.buf.ptr + (r0 * self.cols) as u64, self.scale.as_ref().unwrap().ptr + (r0 * (self.cols / 32) * 2) as u64, 1008);
        }
        let rb = self.ty.row_bytes(self.cols);
        // FP8: one scale row per 32 weight rows; FP4: one per weight row
        let srow = if self.ty == GType::Fp4 { r0 } else { r0 / 32 };
        let sp = self.scale.as_ref().map_or(0, |s| s.ptr + (srow * (self.cols / 32)) as u64);
        let id = if self.ty == GType::Fp8B32 { 1000 } else { self.ty as u32 as i32 };
        (self.buf.ptr + (r0 * rb) as u64, sp, id)
    }
}

/// Q8_0 blocks -> (int8 [rows][k], f16 bits [rows][k/32])
fn repack_q8(raw: &[u8], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = k / 32;
    let mut qs = vec![0u8; rows * k];
    let mut d = vec![0u8; rows * nb * 2];
    for b in 0..rows * nb {
        let blk = &raw[b * 34..b * 34 + 34];
        d[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        qs[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
    }
    (qs, d)
}

/// A Q8_0 matrix repacked (int8 `[rows][cols]` + f16 scales `[rows][cols/32]`) uploaded to `g`
fn upload_q8_0(g: &Gpu, w: &Mat) -> Result<DMat> {
    let (qs, d) = repack_q8(w.bytes(), w.rows, w.cols);
    Ok(DMat { buf: g.upload(&qs)?, scale: Some(g.upload(&d)?), ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: true, q6: None })
}

struct DLayer {
    q_a: DMat,
    q_a_norm: Buf,
    q_b: DMat,
    kv: DMat,
    kv_norm: Buf,
    o_a: DMat,
    o_b: DMat,
    sinks: Buf,
    attn_norm: Buf,
    ffn_norm: Buf,
    comp_kv: Option<DMat>,
    comp_gate: Option<DMat>,
    comp_norm: Option<Buf>,
    idx_q_b: Option<DMat>,
    idx_proj: Option<DMat>,
    idx_k: Option<DMat>,
    idx_k_norm: Option<Buf>,
    hc_attn: (DMat, Buf, Buf), // fn (f16), scale, base
    hc_ffn: (DMat, Buf, Buf),
    gate_w: DMat,
    gate_bias: Buf,
    gate_bias_vl: Option<Buf>,
    sh_gate: DMat,
    sh_up: DMat,
    sh_down: DMat,
    engram_kv: Option<DMat>,
    engram_qk: Option<Buf>,
    // caches
    window: Buf,       // bf16 [W][hd]
    comp_cache: Option<Buf>, // bf16 [max/ratio][hd] (kv source layers)
    idx_cache: Option<Buf>,  // bf16 [max/ratio][idx_dim] (index-key owners)
    comp_state: Option<(Buf, Buf)>, // kv_state, score_state f32 [ratio][hd]
    n_comp: usize,
    n_idx: usize,
}

pub struct GpuModel<'m> {
    /// Hybrid Dense-TP2: the thread that enqueues GPU1's token plan beside the main thread's layers (DSX_ASYNC_AUX_ENQUEUE=0
    /// runs the plan inline instead). GPU1's attention and shared-expert work for every layer has to be queued before layer
    /// 0 can finish (GPU0 waits for GPU1's half): hundreds of CUDA calls, 2.4 ms of host time (measured), with GPU0 idle
    /// through it (DSX_EVPROF stage 8: 2.84 ms/token with TP2, 0.44 without). GPU1's work waits on device-side flags, so its enqueue order against
    /// GPU0's does not matter: this thread issues it, from the same `run_aux_plan` as the inline path (the same calls in the
    /// same order, so the output is bit-identical), while the main thread starts GPU0's layers. One job per token.
    /// Declared first so it drops first: dropping joins the thread before `aux`, `tp2` and `g`, which it uses, go away.
    aux_enq: Option<crate::cpu::pool::Helper>,
    pub m: &'m Model,
    pub g: Gpu,
    k: HashMap<&'static str, Kernel>,
    layers: Vec<DLayer>,
    head: DMat,
    out_norm: Buf,
    freqs: (Buf, Buf),
    /// the GPU `with_placement_draft` set the DSpark stack's room aside on
    pub draft_gpu: i32,
    // work buffers (T = 1)
    h: Buf,
    x: Buf,
    a: Buf,
    qr: Buf,
    q: Buf,
    kvv: Buf,
    o: Buf,
    r: Buf,
    mix_a: Buf,
    mix_f: Buf,
    /// decode hc mixes on GPU0's par stream: partial sums, and the fork / join events
    hc_part: Buf,
    hc_fork: crate::gpu::Event,
    hc_join: crate::gpu::Event,
    /// DSX_PAR_ATTN fork / join (see attention)
    attn_fork: crate::gpu::Event,
    attn_join: crate::gpu::Event,
    /// Wave 19B `comb`: exchange prefetch on the pf streams: the main stream records pf_fork once the layer's attention
    /// (and so scratch.o's last reader) is enqueued, the pf lanes wait it and their producer flags, and the main stream
    /// waits pf_join before combine_post_rows_s. Created on first use (with the pf streams) so the model's VRAM
    /// placement is the same with the word on or off.
    pf_fork: Option<crate::gpu::Event>,
    pf_join: [Option<crate::gpu::Event>; 2],
    par_attn: bool,
    tmp: Buf,
    tmp2: Buf,
    iq: Buf,
    iw: Buf,
    score: Buf,
    /// split-K attention partials [8 tokens][ATTN_SPLITS_MAIN splits][heads][head_dim + 2] f32
    attn_part: Buf,
    nvis: Buf,
    win_idx: Buf,
    comp_idx: Buf,
    logits: Buf,
    lat: Buf,
    actq: Buf,
    pub pos: usize,
    max_ctx: usize,
    comp_src: usize,
    idxk_src: usize,
    topk_rows: Vec<i32>,
    /// DSpark: layers whose input residual `step` copies aside (`capture_hidden`), and where to
    hid_layers: Vec<usize>,
    hid_buf: Option<Buf>,
    /// DSpark: a prompt pass's residuals of its last <= window rows per target layer ([layer][window][hc][dim]) and
    /// (first position, rows) of the last pass that wrote them
    hid_pre: Option<Buf>,
    pub hid_pre_span: (usize, usize),
    candidates: Vec<bool>,
    engram_hist: Vec<i64>,
    /// routed experts on the CPU pool (GSQ block types); None = reference matvec (FP4 checkpoint)
    cpu_moe: Option<crate::cpu::moe::CpuMoe>,
    /// seconds spent in CPU experts / everything else, for profiling
    pub t_experts: f64,
    /// experts resident on the main GPU / on the aux GPUs (each in its own context)
    exp0: Option<crate::experts::GpuExperts>,
    aux: Vec<Aux>,
    out0: Buf,
    /// per-token constants (window slots, visible compressed rows per ratio), uploaded once per token
    tokp: Buf,
    tokp_host: crate::gpu::HostBuf,
    /// pinned staging of a decode step's host-built inputs and its 8-byte result (SH_* f32-word offsets): copies in and
    /// out of it are plain async DMA, with no driver staging copy and no host sync before the layers
    step_host: crate::gpu::HostBuf,
    /// `step_argmax`: argmax_f32's [token, non-finite flag] (2 x u32) on the device
    amax: Buf,
    /// DSX_EVPROF: when the previous `step` returned and the position it left (the caller's time between two tokens is a
    /// stage of its own; a prefill, restore or slot swap in between moves the position and voids the gap)
    ev_last_end: Option<(std::time::Instant, usize)>,
    /// device addresses of every layer's wo_a weights, sorted. One token runs wo_a's groups in one warp-per-row launch
    /// (gemv_q8g), so `gemv_rows_ld` must keep a Q8_0 group slice of it on that arithmetic at any token count, never the
    /// split-K kernel it picks below 2048 rows (a block per row, 4 warps splitting k: another summation order, so another
    /// last bit and, after the bf16 rounding, an occasional other value): B = 1 and B >= 2 agree to the bit only then
    oa_bufs: Vec<u64>,
    topk: crate::topk::TopK,
    topk_scratch: Buf,
    keep: Buf,
    topk_k: usize,
    /// sync-free expert handoff (GGUF models): mapped exchange buffer, CPU worker thread, sequence base
    xch: Option<&'static crate::handoff::Xch>,
    worker: Option<crate::handoff::CpuWorker>,
    arena: Option<&'static crate::experts::Arena>,
    /// adaptive residency (the main GPU's store and fast-linked aux stores): replacements started per token per store
    /// (DSX_ADAPT, default 8; 0 = static placement)
    adapt: usize,
    /// DSX_WAVE18D: (ramp budget, CPU-pick fraction low, high) for the convergence ramp; 0 = off (plain `adapt` budget and stages)
    adapt_ramp: (usize, f64, f64),
    /// [routed picks, CPU picks, distinct CPU expert reads] at the previous adapt_step, for the ramp's CPU-pick fraction
    adapt_prev: (u64, u64, u64),
    pub adapt_swaps: usize,
    pub adapt_s: f64,
    /// on_cpu flag changes from adapt_step, applied after the token's sync (the CPU worker may still be running the token)
    adapt_flags: Vec<(usize, bool)>,
    /// automatic tiering (tier.rs): fixed-set stores take run-time moves; moves in flight ((layer, expert), prefetch slot)
    /// automatic tiering state when this model owns it (the first model of the process)
    tier: Option<&'static crate::tier::Tier>,
    tier_swap: bool,
    /// set after a failed run-time move: no further moves this run (tier_step_logged)
    tier_off: bool,
    /// the background thread; stopped and joined when the model is dropped
    tier_thread: Option<crate::tier::Thread>,
    tier_moves: Vec<((usize, usize), usize)>,
    pub tier_swaps: usize,
    /// decode tokens so far, and the layer whose expert kernels this token times (every tier::SAMPLE_EVERY tokens)
    tier_tokens: u64,
    tier_sample: Option<usize>,
    tev0: Option<[crate::gpu::Event; 2]>,
    /// the main GPU's waits in the sampled layer: before the CPU's experts, after them, after the aux GPUs'
    twait: Option<Vec<crate::gpu::Event>>,
    /// one-token Q8_0 GEMVs on gemv_q8r1 (DSX_Q8R1=0: gemv_q8r, for A/Bs)
    q8r1: bool,
    /// multi-token Q8_0 GEMVs (verify passes, drafts) on gemv_q8r4: with DSpark only (`draft` > 0), DSX_Q8R4=1/0 forces it
    q8r4: bool,
    /// one-token split-k GEMVs on the *_sk1 kernels (DSX_SK1=0: the generic ones, for A/Bs)
    sk1: bool,
    /// one-token deferred decode: injection + post-weights copy inside the combine launch (DSX_COMBINE_FUSED=0: separate)
    combine_fused: bool,
    /// one token: wo_a's rounding inside its GEMV, shared gate + up + swiglu in one launch (DSX_FUSE2=0: separate)
    fuse2: bool,
    /// one token: attention merge + inverse RoPE + fake FP8 in one launch (DSX_FUSE3=0: separate)
    fuse3: bool,
    qb_rope: bool,
    /// one token: the sublayers' closing hc_post inside o_b's GEMV and combine_post (DSX_FUSE4=1; off by default)
    fuse4: bool,
    /// Turing sm_75: 16-row 3-blocks/SM split-K attention (DSX_ATTN_TILE75=0 disables)
    attn_tile75: bool,
    /// Turing sm_75: m8n8k16 INT8 tensor-core Q8_0 GEMM for 2 <= T <= 8 (DSX_IMMA_Q8=0 disables; DSX_IMMA_Q8_T1=1 also enables T=1)
    imma_q8: bool,
    imma_q8_t1: bool,
    /// Turing sm_75: the batched decode step's Q6-plane GEMVs of at least this many rows are one fused f16 tensor-core GEMM
    /// (`gemv_q6k_hmma`; `q6k_hmma_min_m`: DSX_Q6K_HMMA / DSX_Q6K_HMMA_MIN_M), usize::MAX = never
    q6k_min_m: usize,
    /// the verify passes of one stream (B = 1 speculative decoding, `verify_t > 0`) take that GEMM too, from `q6k_min_m` rows (DSX_VERIFY_Q6K_HMMA=0 keeps
    /// them on `gemv_q6g4` / `gemv_q6s8`, the A/B baseline)
    q6k_verify: bool,
    /// DSX_Q6K_HMMA_BN=16|32|64: rows per block of that GEMM, instead of the host's pick by row count
    q6k_bn: Option<usize>,
    post_attn_done: bool,
    post_ffn_done: bool,
    warned_nan: bool,
    /// DSX_ENGRAM_PERSIST=1: persistent threads gather the rows into eng_host (declared first: dropped before it)
    eng_gather: Option<crate::engram_gather::EngramGather>,
    /// DSX_WAVE18E: the Engram `engram_kv` Q8_0 projections on the aux GPU (decode off the main GPU's stream)
    eng_gpu1: Option<engram_gpu1::EngramGpu1>,
    /// DSX_DENSE_TP2=1: Hybrid Dense-TP2 (attention + shared expert split across GPU0 and GPU1)
    tp2: Option<tp2::Tp2State>,
    /// pinned staging for this token's Engram rows ([engram layer][rows][dim] f32)
    eng_host: crate::gpu::HostBuf,
    /// DSX_ROUTE_BIAS=x: per-layer selection bonus x for GPU-resident experts ([layers][E] f32), off by default
    bonus: Option<Buf>,
    pub pb: Option<PrefillBufs>,
    /// > 0 while a verify pass runs: prefill's experts go through the decode handoff
    verify_t: usize,
    /// DSX_VERIFY_TAIL=1: verify passes (t > 1) drop singleton CPU tail picks well below their row's best
    /// (verify_route_mask); row 0, the guaranteed token, is never pruned. Off by default.
    verify_tail: bool,
    /// DSX_VERIFY_TAIL_THR: a slot goes when its weight is below thr * its row's rank-0 weight (default 0.15)
    verify_tail_thr: f32,
    /// DSX_VERIFY_TAIL_MIN_RK: lowest rank that may be dropped (default 2; the kernel clamps it to >= 1)
    verify_tail_min_rk: i32,
    /// [layer][expert] u8, 1 = resident on the main GPU or an aux GPU (never pruned), 0 = the CPU computes it;
    /// Some exactly when verify_tail
    res_mask: Option<Buf>,
    /// speculative verify passes: the state before the pass (rewound for rejected tokens) and each ratio-2 compressor
    /// layer's per-token kv / score rows from the pass ([layer][2][MAXT][hd] f32), for the carried half pair
    vsnap: Option<Snapshot>,
    vrows: Option<Buf>,
    vpass: Option<(usize, usize, Vec<(usize, usize)>)>, // (first position, tokens, counters after the pass)
    /// DSX_PREGATE=1 (decode statistics): layer L+1's router applied to layer L's expert input, top-8 per layer, next to
    /// the actual top-6 ([layer][16] i32: 8 predicted, 6 actual); counted per token into pregate_stats
    pregate: Option<Buf>,
    /// [picks, predicted in top-6, predicted in top-8, CPU picks, CPU picks predicted in top-8]
    pub pregate_stats: [u64; 5],
    /// DSX_DEFER: each layer's ffn output mix (post, 4 f32) by layer parity, so its deferred experts can enter the
    /// residual with their own layer's weights one layer later
    dpost: Buf,
    /// image spans of the current prompt: (first position, span rows [len][dim] f32)
    pub images: Vec<(usize, Vec<f32>)>,
    /// image rows of the chunk being prefilled, chunk-local [lo, hi)
    img_rows: Vec<(usize, usize)>,
    skip_experts: bool,
    prof_host: bool,
    /// the exchange's address in the main GPU's context
    xch_dev: u64,
    /// the main GPU's host -> device GB/s (weighs its share of prefill's streamed experts against streaming aux GPUs)
    main_gbs: f64,
    seq_base: u32,
    pub n_routed: [usize; 3], // routed expert evaluations served by the main GPU, the aux GPUs, the CPU
    /// DSX_EVPROF=1: timed events per decode layer on the main GPU ([layer][EV_N]) and each aux GPU; ms sums per stage
    ev0: Vec<crate::gpu::Event>,
    pub evprof: Option<std::collections::BTreeMap<&'static str, f64>>,
    spin_wait: bool,
    /// DSX_PROF=1: seconds per section (synchronizing after each), summed over steps
    pub prof: Option<std::collections::BTreeMap<&'static str, f64>>,
    /// the loop adapter (`--loop`): its weights, rings and row buffers; None runs every layer once
    lp: Option<looped::GpuLoop>,
    /// the visit being enqueued: its index in the token's walk, its pass and its LoRA
    cur_visit: usize,
    cur_pass: usize,
    cur_lora: Option<looped::LoraPtrs>,
}

/// A GPU besides the main one, holding routed experts only: decode experts through the exchange, its share of
/// prefill on shipped activations.
struct Aux {
    g: Gpu,
    exp: crate::experts::GpuExperts,
    pre: Option<prefill::AuxPrefill>,
    /// the exchange's address in this GPU's context
    xdev: u64,
    /// replacements at run time like the main GPU's store (its host link is at least half as fast as the main one's;
    /// slower links keep a static hot set)
    adaptive: bool,
    /// DSX_EVPROF: [layer][4] timed events
    ev: Vec<crate::gpu::Event>,
    /// tiering: timed events around one sampled layer's experts
    tev: Option<[crate::gpu::Event; 2]>,
}

/// What one aux enqueue (`enqueue_aux`) reads from the model and the token's walk then changes, copied by value when the
/// token starts: the aux-enqueue thread runs on this while the main thread enqueues the main GPU's layers.
struct AuxPlan {
    t: usize,
    use_tp2: bool,
    /// a batched decode step (`decode_batch_step`: GPU0 publishes each layer's x on its par stream, raising `XREADY`)
    batch_decode: bool,
    pos: usize,
    seq_base: u32,
    /// `tp2.attn_seq` at the call
    attn_seq: u32,
    /// the layer whose expert kernels this token times (tiering)
    tier_sample: Option<usize>,
    /// (layer, pass) per visit
    visits: Vec<(usize, usize)>,
    /// Dense-TP2 only, per layer: (comp_src, n_comp_rows, have_latent, n_comp_dst, is_idx_src)
    tp2_plan: Vec<(usize, usize, bool, usize, bool)>,
}

/// One aux enqueue for the aux-enqueue thread: the plan by value, and raw pointers to what it only reads.
///
/// SAFETY of `run`, which `GpuModel::aux_start` upholds: the pointers stay valid, and what they point to stays unchanged,
/// until `aux_join` returns (`step_inner` joins before it moves `pos`, `seq_base` and `tp2.attn_seq`, `step_core` joins
/// before anything else touches GPU1, `decode_batch_step` joins before it returns, whichever way it ended, and dropping the
/// model joins first). Nothing else uses GPU1's context, streams or
/// `Aux` meanwhile: the main GPU's walk uses `self.g`, `self.aux.len()` and read-only fields of `tp2`.
struct AuxJob {
    m: *const Model,
    xch: *const crate::handoff::Xch,
    aux: *const [Aux],
    /// null unless the plan uses Dense-TP2
    tp2: *const tp2::Tp2State,
    /// `tokp_host[..window + 2]`: pinned, filled before the job starts, read by GPU1's DMA when its stream reaches the copy
    hp: *const i32,
    hp_len: usize,
    plan: AuxPlan,
}
unsafe impl Send for AuxJob {}

impl AuxJob {
    fn run(self) -> Result<()> {
        let (m, xch, aux, tp2) = unsafe { (&*self.m, &*self.xch, &*self.aux, self.tp2.as_ref()) };
        let hp: &[i32] = if self.hp_len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(self.hp, self.hp_len) } };
        run_aux_plan(m, xch, aux, tp2, hp, &self.plan)
    }
}

/// The aux GPUs' part of one pass over all layers (`plan.t` tokens): per layer each waits for the main GPU's picks, runs its
/// resident ones and hands its sum back in its own slot. With Dense-TP2 (`tp2` is Some, T=1) GPU1 also runs the upper half of
/// attention (q_b, sparse_attn, o_a, o_b) and the upper half of the shared expert. Touches only the aux GPUs' contexts and
/// streams, and reads the model, `plan` and `hp`; nothing here depends on the main thread's state, so it runs on any thread.
fn run_aux_plan(m: &Model, xch: &crate::handoff::Xch, aux: &[Aux], tp2: Option<&tp2::Tp2State>, hp: &[i32], plan: &AuxPlan) -> Result<()> {
    let c = &m.cfg;
    let t = plan.t;
    let w15 = wave15a();
    // Wave 15A (fast stores, up to MAXT tokens, no Dense-TP2): `y` writes the aux sum straight into the exchange; `pub` starts
    // the aux GPU's x copy on XREADY (GPU0's par stream copied it before route) and `x` reads x straight from the exchange
    let direct_base = !plan.use_tp2 && t <= crate::handoff::MAXT;
    let pub_ok = w15.publish && plan.batch_decode && !plan.use_tp2 && t > 1 && t <= crate::handoff::MAXT;
    for (i, a) in aux.iter().enumerate() {
        let (g1, s1) = (&a.g, &a.exp);
        // this thread's current context: `wait_value` / `write_value` do not bind one themselves
        g1.bind();
        let tp2 = tp2.filter(|_| plan.use_tp2 && i == 0);
        if let Some(tp2) = tp2 {
            g1.htod(tp2.tokp.ptr, &hp[..c.window + 2])?;
        }
        let fast = direct_base && s1.fast_store();
        for (vi, &(li, pass)) in plan.visits.iter().enumerate() {
            let seq = plan.seq_base + vi as u32 + 1;
            if let Some(tp2) = tp2 {
                let (csrc, ncr, hl, ncdst, is_idx) = plan.tp2_plan[li];
                let aseq = plan.attn_seq + li as u32 + 1;
                tp2.enqueue_attn_gpu1(g1, m, li, plan.pos, csrc, ncr, hl, ncdst, is_idx, aseq)?;
            }
            let ev = |k: usize| if a.ev.is_empty() || pass > 0 { Ok(()) } else { g1.record(a.ev[li * 4 + k], false) };
            let direct = fast && !s1.is_t16_layer(li);
            // x read straight from the exchange where `pub` is not already hiding its copy (single-token steps, or DSX_WAVE15A=x)
            let x_direct = direct && w15.x && !pub_ok;
            let x_ptr = if x_direct { a.xdev + crate::handoff::X as u64 } else { s1.x.ptr };
            let out_ptr = if direct && w15.y { a.xdev + crate::handoff::aux_y(i, c.dim) as u64 } else { s1.out.ptr };
            if !pub_ok {
                g1.wait_value(a.xdev + crate::handoff::ROUTE as u64, seq)?;
            } else {
                // pub: x lands before route, start its copy on the earlier flag
                g1.wait_value(a.xdev + crate::handoff::XREADY as u64, seq)?;
            }
            ev(0)?;
            if !x_direct {
                g1.htod(s1.x.ptr, xch.x(t))?;
            }
            if pub_ok {
                g1.wait_value(a.xdev + crate::handoff::ROUTE as u64, seq)?;
            }
            g1.htod(s1.sel.ptr, xch.sel(t * c.top_k))?;
            g1.htod(s1.wts.ptr, xch.wts(t * c.top_k))?;
            ev(1)?;
            let timed = if t == 1 && pass == 0 && plan.tier_sample == Some(li) { a.tev } else { None };
            if let Some([e0, _]) = timed {
                g1.record(e0, false)?;
            }
            if direct {
                s1.run_device_fast_host(g1, li, s1.sel.ptr, s1.wts.ptr, c.top_k, t, x_ptr, out_ptr)?;
            } else if t == 1 {
                s1.run_device(g1, li, s1.sel.ptr, s1.wts.ptr, c.top_k, x_ptr, out_ptr)?;
                if let Some(tp2) = tp2 {
                    tp2.enqueue_shared_gpu1(g1, m, li, s1.x.ptr, s1.out.ptr)?;
                }
            } else {
                s1.run_device_fast(g1, li, s1.sel.ptr, s1.wts.ptr, c.top_k, t, x_ptr, out_ptr)?;
            }
            if let Some([_, e1]) = timed {
                g1.record(e1, false)?;
            }
            ev(2)?;
            if !(direct && w15.y) {
                g1.dtoh(xch.y_aux(i, t), s1.out.ptr)?;
            }
            ev(3)?;
            g1.write_value(a.xdev + crate::handoff::aux_flag(i) as u64, seq)?;
        }
    }
    Ok(())
}

/// A visible GPU as placement sees it.
#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub ordinal: i32,
    pub name: String,
    pub total: usize,
    /// host -> device GB/s from pinned memory (the link: x16 vs x4)
    pub h2d_gbs: f64,
}

/// Every visible GPU (DSX_GPUS="0,2" limits them): memory and measured host -> device bandwidth.
pub fn probe_gpus() -> Result<Vec<GpuInfo>> {
    let only: Option<Vec<i32>> = std::env::var("DSX_GPUS").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect());
    let ords: Vec<i32> = (0..Gpu::count()?).filter(|i| only.as_ref().is_none_or(|o| o.contains(i))).collect();
    crate::gpu::pick_kernels(&ords)?;
    let gs: Vec<Gpu> = ords.iter().map(|&o| Gpu::new(o)).collect::<Result<_>>()?;
    let Some(g0) = gs.first() else { bail!("no CUDA devices") };
    g0.bind();
    let stage = crate::gpu::HostBuf::new(64 << 20)?;
    gs.iter().map(|g| Ok(GpuInfo { ordinal: g.ordinal, name: g.name.clone(), total: g.mem_info()?.1, h2d_gbs: g.h2d_gbs(&stage)? })).collect()
}

/// The main GPU (dense weights, KV, prefill, the expert cache that swaps): the best host link, within 15%, then
/// the most memory. DSX_MAIN_GPU=<ordinal> picks one (for comparisons: a GPU with faster memory but a slower host link).
pub fn pick_main(gpus: &[GpuInfo]) -> i32 {
    if let Some(o) = std::env::var("DSX_MAIN_GPU").ok().and_then(|v| v.trim().parse::<i32>().ok()) {
        if gpus.iter().any(|g| g.ordinal == o) {
            return o;
        }
        eprintln!("DSX_MAIN_GPU={o}: no such GPU, picking by host link");
    }
    let best = gpus.iter().map(|g| g.h2d_gbs).fold(0.0, f64::max);
    gpus.iter().filter(|g| g.h2d_gbs >= 0.85 * best).max_by_key(|g| g.total).map_or(0, |g| g.ordinal)
}

/// Where routed experts live besides the CPU.
#[derive(Clone, Debug)]
pub struct Placement {
    /// < 0: everything the main GPU has free after the dense half, caches and prefill buffers, minus `-gpu0_gb` GB
    /// of headroom
    pub gpu0_gb: f64,
    /// per aux GPU (every visible GPU but the main one); < 0: its free memory minus that headroom; 0 = no aux GPUs
    pub aux_gb: f64,
    /// CPU experts copied into a hugepage RAM arena (the rest stay in the mmapped file)
    pub arena_gb: f64,
    /// prefill chunk (tokens per pass); 0 = no prefill buffers
    pub prefill_chunk: usize,
    /// expert hotness ranking (rank.json: [[layer, expert, tokens], ...] hottest first); GPUs take the hottest,
    /// then the arena, the coldest stay in the file. None = layer-major round robin.
    pub rank: Option<std::path::PathBuf>,
    /// the engine will run batched decode steps (B >= 2): `DSX_WAVE15B`'s hot-expert balance gives the main GPU its
    /// proportional share of the hottest experts. A single-token engine (B = 1 only) keeps the aux GPU store hottest,
    /// because there the main GPU's serial stream (dense half, shared expert, its own experts) is the longer path and
    /// the batched imbalance does not exist.
    pub batch_decode: bool,
}

pub const KERNELS: &[&str] = &[
    "gemv_q8_0", "gemv_f16", "gemv_f32", "rmsnorm", "round_bf16", "rope", "fake_fp8", "fake_fp4", "hc_mixes", "hc_pre",
    "hc_post", "sparse_attn", "sparse_attn_tile", "sparse_attn_merge", "store_bf16", "indexer_score", "indexer_score_batch", "compress_pool", "router_topk", "swiglu", "add_inplace",
    "engram_gate", "scale_bf16", "gemv_fp8b32", "gemv_fp8b32_o", "gemv_fp4", "dsp_argmax_add", "gemv_fp4_sel", "dsp_moe_sum", "dsp_gather_bf16", "dsp_count", "gemv_bf16", "fake_fp8_copy", "gemv_q2_0", "gemv_ptq1_0", "gemv_q3_k", "publish_route", "combine_experts", "spin_wait", "rope_pos", "compress_pairs", "gather_f16", "swiglu_rows_f16", "scatter_add", "engram_gate_t", "dequant_f16", "dequant_f16_iq8", "dequant_t16_f16", "t16_pre", "t16_post", "to_f16", "ring_scatter", "pack_f16", "gemv_q8r", "gemv_q8r4", "hc_dots", "hc_dots_t", "hc_finish", "hc_finish_w", "gemv_q8g", "hc_pre_mb", "hc_post_mb", "to_bf16", "gemv_q8r_sk", "gemv_f16_sk", "gemv_bf16_sk", "gemv_f32_sk", "hc_part", "hc_reduce", "gemv_q6p", "dequant_q6p_f16", "gemv_q5p", "dequant_q5p_f16", "gemv_q6g4", "gemv_q6g8", "gemv_q6s8", "gemv_q5p4",
    "fwht_rows_f16", "hc_reduce_finish", "kv_norm_rope_store", "add_noise_rows", "hc_add_post", "hc_pre_norm", "router_publish", "gemv_q8r1", "gemv_bf16_sk1", "gemv_f16_sk1", "gemv_q8r_sk1", "combine_post", "gemv_q8g_bf", "gemv_q8r_gu", "sparse_attn_merge_rf", "gemv_q8r1_rope", "gemv_q8r1_post", "vit_rmsnorm", "vit_bias_add", "vit_rope_split", "vit_softmax", "vit_heads_merge", "vit_swiglu", "vit_unfold3", "vit_gelu_bias", "vit_to_bf16",
    "lora_down", "lora_up", "loop_entry_z", "loop_entry_out", "loop_cd",
    "sparse_attn_tile75", "gemv_q8_imma75", "quant_act_q8_75", "verify_route_mask", "dsp_cut_len",
    "gemv_q8_imma75_u4", "gemv_q8_imma75_u4cs", "gemv_bf16_sk_r2", "gemv_bf16_sk1_r2", "gemv_bf16_sk_r4", "gemv_bf16_sk_p2", "gemv_bf16_sk1_p2", "gemv_bf16_sk_p4",
    "gemv_q5g4", "gemv_q5g4_1", "gemv_q5s8", "gemv_q5s8_1",
    "gemv_q8r1_col", "gemv_q6g4_1_col", "gemv_q5g4_1_col", "tp2_publish", "tp2_fetch", "add_inplace_vol",
    "hc_add_post_rows", "argmax_f32",
    "q6k_act_f16_75", "q6k_gemm_hmma75_m16_r64", "q6k_gemm_hmma75_m16_r32", "q6k_gemm_hmma75_m16_r16", "q6k_gemm_hmma75_m32_r64", "q6k_gemm_hmma75_m32_r32", "q6k_gemm_hmma75_m32_r16",
    "q6k_gemm_hmma75_m8_r32", "q6k_gemm_hmma75_m8_r16",
    "q6k_gemm_hmma75_m8_r16_pair", "q6k_gemm_hmma75_m8_r16_swiglu", "q6k_gemm_hmma75_m8_r32_k512", "q6k_gemm_hmma75_m8_r16_k512",
    "q6k_gemm_hmma75_m8_r16_pair_k512", "q6k_gemm_hmma75_m8_r32_k512t", "q6k_gemm_hmma75_m8_r16_k512t",
    "kv_norm_rope_store_batch", "sparse_attn_tile75_batch", "sparse_attn_merge_rf_batch", "hc_pre_norm_rows",
    "sample_f32_batch",
    "hc_part_fin", "hc_part_fin14a", "hc_pre_norm_act_rows", "rms_act_f16", "round_act_f16", "swiglu_act_f16", "combine_post_rows", "combine_post_rows16a",
    "hc_post_grid", "round_act_f16_b512", "swiglu_act_f16_b512", "q6k_act_f16_75_b1024", "rope_pos_grid", "gemv_q8r_sk1_batch",
];

/// DSX_WAVE10_FUSE=0 (read once): the batched step's launches of Wave 10A stay apart, as before: hc_part + hc_reduce + hc_finish_w, the f16 conversion of an
/// activation after hc_pre_norm_rows / rmsnorm / round_bf16 / swiglu, the shared expert's second conversion of x, and combine_experts + hc_add_post_rows + hc_post.
/// Same bits by construction and in host emulation (`nvidia/tools/wave10a_host_emu.sh`); tests/gpu_wave10a_fusion.rs is the check to run on a GPU. The switch is the A/B
/// baseline, and it also turns off the embedding-row prefetch of the picks (`decode_batch_step_inner`). Default on.
pub(crate) fn wave10_fuse() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_WAVE10_FUSE").map_or(true, |v| v != "0"))
}

/// DSX_WAVE15A (read once; default `1` = `pub` + `y`): the batched decode step's aux exchange and layer publish, in place of the
/// copy-engine round trips a layer (`y` device -> host, and the main GPU's copy of `x` in `publish_route`; 160 copies and 1.19 ms
/// of GPU1 memcpy a step at B = 8 on the RTX 2080 Ti rig). Same kernels, same bits. Words (comma separated): `0` none (the A/B
/// baseline); `1`/`all` (unset) `pub` + `y`:
/// * `pub` (default): the main GPU's `x` copy to the exchange runs on its par stream beside the router GEMV and topk, and raises
///   `XREADY` before `route`; the aux GPU starts its `x` copy on `XREADY`, so the copy overlaps the rest of the router.
///   `publish_route` then only publishes `sel`, `wts` and the flag (`copy_x = 0`). Batched decode steps of 2..=32 rows.
/// * `y` (default): the aux Gpu's down kernel (`moe_down_fast`, `moe_down_fast_iq1s`) stores `out` straight into the exchange's
///   aux slot with a system-scope fence before the stream raises its flag, and the `y` device -> host copy is not made.
/// * `x` (opt-in, off by default): the aux GPU's `quant_act` reads `x` straight from the exchange (`xdev + XCH_X`) in place of
///   its `x` copy, where `pub` is not already hiding that copy (single-token steps, or `DSX_WAVE15A=x`). With `pub` on, the
///   early copy is hidden under the router and direct reads cost more (quant_act +13 us a call) than they save.
/// Only for a fast (repacked) store, a non-T16 layer and at most `MAXT` tokens (longer batches and Dense-TP2 keep their copies).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave15a {
    pub x: bool,
    pub y: bool,
    /// par-stream `x` publish overlapped with the router, and the aux GPU's early `x` copy on `XREADY`
    pub publish: bool,
}

pub(crate) fn wave15a() -> Wave15a {
    static ON: std::sync::OnceLock<Wave15a> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave15a_parse(std::env::var("DSX_WAVE15A").ok().as_deref()))
}

/// `DSX_WAVE15A` word to its switches: `0` none, unset or `1`/`all` = `pub` + `y` (the shipped defaults), else the listed words
/// (`x`, `y`, `pub`).
fn wave15a_parse(v: Option<&str>) -> Wave15a {
    let default = Wave15a { x: false, y: true, publish: true };
    match v {
        None => default,
        Some(w) if matches!(w.trim(), "0" | "off" | "false") => Wave15a::default(),
        Some(w) if matches!(w.trim(), "1" | "all" | "on" | "true") => default,
        Some(w) => {
            let mut r = Wave15a::default();
            for part in w.split(',') {
                match part.trim() {
                    "1" | "all" | "on" | "true" => return default,
                    "x" => r.x = true,
                    "y" => r.y = true,
                    "pub" | "publish" => r.publish = true,
                    _ => {}
                }
            }
            r
        }
    }
}

/// DSX_WAVE16A (read once; default `1` = the measured winning subset, below): the Wave 16A bandwidth changes of the
/// batched decode step, as named words (comma separated): `0` none (the d8e921f baseline); `1`/`all` (unset) the
/// default below; `idx` and `comb` one each:
/// * `idx`: `indexer_score_batch` (dsx.cu) runs the indexer scores of all streams of an indexer layer in one launch
///   (grid (ceil(max_end / 8), streams), the per-stream descriptors passed by value, 0 HtoD copies), in place of one
///   `indexer_score` launch a stream. B = 1, a layer without indexer rows and a step whose score rows do not fit the
///   shared scratch (`attn_part`) keep the per-stream launch. Same arithmetic, bit-identical.
/// * `comb`: `combine_post_rows16a` (wave10a_kernels.cuh), combine_post_rows with four elements a thread, float4 loads
///   of every array and `ld.volatile.global.v4.f32` of the mapped-host exchange slots. dim % 4 == 0 and 16-byte aligned
///   arrays only (combine_post_rows runs otherwise). Same arithmetic, bit-identical.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave16a {
    pub idx: bool,
    pub comb: bool,
}

/// the measured winning subset of `DSX_WAVE16A=1`: `idx` (`indexer_score` 64 launches, 0.694 ms of GPU0 time a step at
/// B = 8 -> `indexer_score_batch` 8 launches, 0.148 ms). `comb` (`combine_post_rows16a`) was neutral in situ
/// (1.804 -> 1.776 ms/step) and stays an opt-in word.
pub(crate) const WAVE16A_DEFAULT: Wave16a = Wave16a { idx: true, comb: false };

pub(crate) fn wave16a() -> Wave16a {
    static ON: std::sync::OnceLock<Wave16a> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave16a_parse(std::env::var("DSX_WAVE16A").ok().as_deref()))
}

/// `DSX_WAVE16A` word to its switches: `0` none, unset or `1`/`all` = the defaults, else the listed words (`idx`, `comb`).
fn wave16a_parse(v: Option<&str>) -> Wave16a {
    match v {
        None => WAVE16A_DEFAULT,
        Some(w) if matches!(w.trim(), "0" | "off" | "false") => Wave16a::default(),
        Some(w) if matches!(w.trim(), "1" | "all" | "on" | "true") => WAVE16A_DEFAULT,
        Some(w) => {
            let mut r = Wave16a::default();
            for part in w.split(',') {
                match part.trim() {
                    "1" | "all" | "on" | "true" => return WAVE16A_DEFAULT,
                    "idx" => r.idx = true,
                    "comb" => r.comb = true,
                    _ => {}
                }
            }
            r
        }
    }
}

/// DSX_WAVE18B (read once; default `1` = the measured winning subset, below): the GPU0 small-grid and per-stream launches
/// of the batched decode step, as named words (comma separated): `0` none (the 200c79c baseline); `1`/`all` (unset) the
/// default below; `grid`, `compb`, `topkb` one each. All bit-identical to the kernels they replace:
/// * `grid`: the small-grid launches of the batched step spread over more blocks / threads: `hc_post_grid`
///   (grid (ceil(d/256), B) in place of (B, 1): 160 blocks at d = 5120, B = 8, same hc_post_elem per element);
///   `round_act_f16_b512`, `swiglu_act_f16_b512` (block 512 in place of 256, float4 for the rounding/swiglu pass: the
///   same row max, per-element expressions and conversions), `q6k_act_f16_75_b1024` (block 1024 for ldx >= 16384, the
///   o_a shape; smaller rows are faster at block 256 and keep it); `rope_pos_grid` (grid (rows, pair split) in place of
///   (rows, 1): every (head, pair) independent). Each launch keeps the original kernel when its alignment/shape guard
///   fails.
/// * `compb`: `gemv_q8r_sk1_batch` runs `comp_kv` and `comp_gate` of every active stream of a compressed source layer in
///   one launch per role (grid (rows, streams), up to 8 streams a launch, the per-stream (x, y) pairs as scalar pointer
///   arguments: 0 HtoD copies), in place of one `gemv_q8r_sk1` a stream: at B = 8, 56 launches/step -> 7 (4 compressed
///   source layers: three ratio-2 with two roles, one ratio-1 with `comp_kv` only, whose per-stream latent rows use
///   `scratch.r`). The row arithmetic, warp sum and 4-warp sum are gemv_q8r_sk1's.
/// * `topkb`: `topk_level_batch` runs the single-level topk (and candidate-block) levels of every stream of an indexer
///   layer in one launch (grid (1, streams), block 1024, per-stream descriptors by value: 0 HtoD copies), in place of
///   one `topk_level` per stream and level: at B = 8, 72 launches/step -> 9 (8 indexer layers, one with the extra
///   candidate-block level). Multi-level rows and the grid-wide block-max path keep the per-stream launches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave18b {
    pub grid: bool,
    pub compb: bool,
    pub topkb: bool,
}

/// the measured winning subset of `DSX_WAVE18B=1` (set from the in-situ screen; `logs/wave18b-hw/RESULTS.md`)
pub(crate) const WAVE18B_DEFAULT: Wave18b = Wave18b { grid: true, compb: true, topkb: true };

pub(crate) fn wave18b() -> Wave18b {
    static ON: std::sync::OnceLock<Wave18b> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave18b_parse(std::env::var("DSX_WAVE18B").ok().as_deref()))
}

/// `DSX_WAVE18B` word to its switches: `0` none, unset or `1`/`all`/`on`/`true` = the defaults, else the listed words
/// (`grid`, `compb`, `topkb`).
fn wave18b_parse(v: Option<&str>) -> Wave18b {
    match v {
        None => WAVE18B_DEFAULT,
        Some(w) if matches!(w.trim(), "0" | "off" | "false") => Wave18b::default(),
        Some(w) if matches!(w.trim(), "1" | "all" | "on" | "true") => WAVE18B_DEFAULT,
        Some(w) => {
            let mut r = Wave18b::default();
            for part in w.split(',') {
                match part.trim() {
                    "1" | "all" | "on" | "true" => return WAVE18B_DEFAULT,
                    "grid" => r.grid = true,
                    "compb" => r.compb = true,
                    "topkb" => r.topkb = true,
                    _ => {}
                }
            }
            r
        }
    }
}

/// DSX_WAVE19B (read once; default = the measured winning subset, below): Wave 19B's changes of the batched decode step,
/// as named words (comma separated): `0` none (the d05d3fe baseline); `1`/`all` (unset) the default below; `hc`, `comb`
/// and `obhc` one each. Every word is bit-identical to the path it replaces:
/// * `hc`: `hc_part_fin19b` / `hc_part_fin19b_r2` (kernels/wave19b_kernels.cuh) in place of `hc_part_fin14a` for
///   batched steps of at least 4 rows (R = 4 rows a block over G = 6 dot groups when the batch is a multiple of 4, else
///   R = 2 over G = 4 groups when it is even; odd batches keep `hc_part_fin14a`). Each block applies its weight rows to
///   R rows of h at once, so the layer's hc matrix is read T / R times instead of T.
/// * `comb`: the layer's mapped-host exchange slots (`combine_post_rows`' inputs: y_cpu, the deferred CPU slots, the
///   deferred injection slot and the aux GPUs' slots) are copied into device memory by the copy engine on two
///   lowest-priority `pf` streams as each producer's flag is raised (overlapping the layer's shared-expert GEMMs), and
///   `combine_post_rows_s` combines the device copy in place of `combine_post_rows` reading mapped host memory at the
///   end of the layer. The host falls back to `combine_post_rows` when the staging buffer (`scratch.o`, dead after the
///   layer's o_b) cannot hold the layer's slots.
/// * `obhc` (opt-in): `hc_post` of the attention half fused into `o_b`'s Q6 GEMM epilogue
///   (`q6k_gemm_hmma75_m8_r16_obhc`) in place of the `hc_post_grid` launch after o_b: bit-identical (6 cases in
///   gpu_wave19b) but the epilogue's 1.3 MB residual traffic in 32-byte sectors costs more than the removed launch
///   (nsys: 80.5 us against 75.8 + 3.5 us), so it is not in the default.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Wave19b {
    pub hc: bool,
    pub comb: bool,
    pub obhc: bool,
}

/// the measured winning subset of `DSX_WAVE19B=1` (set from the hardware verification; logs/wave19b-hw/RESULTS.md):
/// `hc` and `comb` win cleanly and bit-identically; `obhc` is opt-in (bit-identical but ~+0.05 ms/step in situ)
pub(crate) const WAVE19B_DEFAULT: Wave19b = Wave19b { hc: true, comb: true, obhc: false };

pub(crate) fn wave19b() -> Wave19b {
    static ON: std::sync::OnceLock<Wave19b> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave19b_parse(std::env::var("DSX_WAVE19B").ok().as_deref()))
}

/// `DSX_WAVE19B` word to its switches: `0` none, unset or `1`/`all`/`on`/`true` = the defaults, else the listed words
/// (`hc`, `comb`, `obhc`).
fn wave19b_parse(v: Option<&str>) -> Wave19b {
    match v {
        None => WAVE19B_DEFAULT,
        Some(w) if matches!(w.trim(), "0" | "off" | "false") => Wave19b::default(),
        Some(w) if matches!(w.trim(), "1" | "all" | "on" | "true") => WAVE19B_DEFAULT,
        Some(w) => {
            let mut r = Wave19b::default();
            for part in w.split(',') {
                match part.trim() {
                    "1" | "all" | "on" | "true" => return WAVE19B_DEFAULT,
                    "hc" => r.hc = true,
                    "comb" => r.comb = true,
                    "obhc" => r.obhc = true,
                    _ => {}
                }
            }
            r
        }
    }
}

/// `combine_post_rows16a` loads 16-byte `float4`s from every array and every exchange slot: `dim % 4 == 0` and all
/// 16-byte aligned. Otherwise (or without the `comb` word) `combine_post_rows` runs.
pub fn combine_post_rows16a_fits(dim: usize, a: u64, out0: u64, xch: u64, h: u64, n_aux: usize, c2: usize, c3: usize, inj_off: i32) -> bool {
    let al = |p: u64| p % 16 == 0;
    if dim % 4 != 0 || !al(a) || !al(out0) || !al(h) || !al(xch) {
        return false;
    }
    let mut ok = al(xch + crate::handoff::y_cpu_off(dim) as u64) && al(xch + c2 as u64) && al(xch + c3 as u64);
    for j in 0..n_aux {
        ok &= al(xch + crate::handoff::aux_y(j, dim) as u64);
    }
    if inj_off >= 0 {
        ok &= al(xch + inj_off as u64);
    }
    ok
}

/// threads a block of `combine_post_rows16a` runs (4 elements a thread: ceil(dim / 4 / 64) blocks a row)
const COMBINE16A_BLOCK: u32 = 64;

/// DSX_WAVE15B (read once; default `1` = the verified winners, below): the startup expert-placement balance across the GPU
/// stores and the batched step's Engram row gather. Same weights, same kernels, same bits: only which GPU a resident
/// expert lives on and which thread gathers the Engram rows changes. The placement words apply to batched decode
/// engines only (`Placement::batch_decode`); a single-token engine keeps the 2baefc2 split. Words (comma separated):
/// `0` none (the 2baefc2 behavior); `1`/`all` (unset) the defaults below (`balance` + `engram`); `balance` the placement
/// rebalance alone; `gpu0first` the main GPU (store 0) takes the hottest experts before the aux stores; `interleave`
/// or `interleave=<w>` every store takes a share of the hot ranking in proportion to its room (store 0's share scaled
/// by `w`, default `WAVE15B_W0`); `engram` the single-thread Engram row gather on the helper CPUs the aux-enqueue
/// thread does not own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Wave15b {
    pub place: PlaceBalance,
    pub engram: bool,
}

/// How `experts::place` splits the hot ranking between the stores when `DSX_WAVE15B` names a placement strategy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PlaceBalance {
    /// 2baefc2: stores fill in their `group` order (a static aux store before the adaptive main GPU), least-filled first
    Off,
    /// the main GPU (store 0) takes the hottest experts before any aux store takes one
    Gpu0First,
    /// all stores share the ranking in proportion to `cap * weight` (store 0's by `w0`, the aux stores' by 1)
    Interleave { w0: f64 },
}

/// the default GPU0 share multiplier of the `interleave` placement (see `Wave15b`): 1.0, the plain capacity
/// proportion; the measured optimum (the GPU0 tail 175 us and the GPU1 work 176 us a layer in the Wave 15B trace)
pub(crate) const WAVE15B_W0: f64 = 1.0;

/// the verified defaults: the placement rebalance (`interleave` at `WAVE15B_W0`) and the batched Engram gather on one
/// thread (`engram`), the two components measured as wins
pub(crate) const WAVE15B_DEFAULT: Wave15b = Wave15b { place: PlaceBalance::Interleave { w0: WAVE15B_W0 }, engram: true };

pub(crate) fn wave15b() -> Wave15b {
    static ON: std::sync::OnceLock<Wave15b> = std::sync::OnceLock::new();
    *ON.get_or_init(|| wave15b_parse(std::env::var("DSX_WAVE15B").ok().as_deref()))
}

/// `DSX_WAVE15B` word to its switches: `0` none, unset or `1`/`all` = the defaults, else the listed words (`balance`,
/// `gpu0first`, `interleave`, `interleave=<w>`, `engram`).
fn wave15b_parse(v: Option<&str>) -> Wave15b {
    let off = Wave15b { place: PlaceBalance::Off, engram: false };
    match v {
        None => WAVE15B_DEFAULT,
        Some(w) if matches!(w.trim(), "0" | "off" | "false") => off,
        Some(w) if matches!(w.trim(), "1" | "all" | "on" | "true") => WAVE15B_DEFAULT,
        Some(w) => {
            let mut r = off;
            for part in w.split(',') {
                let p = part.trim();
                match p {
                    "1" | "all" | "on" | "true" => return WAVE15B_DEFAULT,
                    "balance" => r.place = WAVE15B_DEFAULT.place,
                    "gpu0first" => r.place = PlaceBalance::Gpu0First,
                    "interleave" => r.place = PlaceBalance::Interleave { w0: WAVE15B_W0 },
                    "engram" => r.engram = true,
                    _ => {
                        if let Some(x) = p.strip_prefix("interleave=").and_then(|s| s.parse::<f64>().ok()).filter(|x| x.is_finite() && *x > 0.0) {
                            r.place = PlaceBalance::Interleave { w0: x };
                        }
                    }
                }
            }
            r
        }
    }
}

/// DSX_WAVE18E (read once; default `1`): decode's Engram `engram_kv` Q8_0 GEMMs run on the aux GPU (GPU1), off the main
/// GPU's stream; `0` keeps them on the main GPU (the A/B baseline). Same kernels, arguments and bits. Enabled only when the
/// model's Engram projections are Q8_0, an aux GPU is present and GPU1 has the room (see `with_placement_draft`).
pub(crate) fn wave18e() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_WAVE18E").map_or(true, |v| !matches!(v.trim(), "0" | "off" | "false")))
}

/// The rows the fused Q6 GEMM's f16 copy in `actq` was made from: (x pointer, row stride in floats, row count). `gemv_t_b_act` threads it from one
/// GEMM to the next over the same x; it is never stored, so a stale key cannot outlive the caller's block.
type ActRows = Option<(u64, usize, usize)>;

/// bytes of `actq`, the dense GEMVs' activation scratch (the INT8 path's int8 rows in its first 512 KB and f32 scales after them, the fused
/// Q6 GEMM's f16 rows and f32 scales: `q6k_x16_bytes`)
const ACTQ_BYTES: usize = 8 * 32768 * 4;

/// the most tokens the fused Q6 GEMM takes (4 token tiles of 8 in `q6k_gemm_hmma75_m32_*`): more rows run on the old kernels
const Q6K_MAX_T: usize = 32;

/// Rows per block of the fused Q6 GEMM (`q6k_gemm_hmma75_*_r{16,32,64}`) for a matrix of `rows` rows with `t` rows of x, before the group check;
/// `DSX_Q6K_HMMA_BN` overrides it. Up to 8 rows of x: 32 from 8192 rows on, else 16. In-model per call at 8 streams (us, r16 / r32 / r64): head 2285 /
/// 2252 / 2606, o_a 105 / 85 / 86, q_b 86 / 84 / 86, sh_gate / up 47 / 49 / 50, o_b / sh_down 66 / 67 / 73, q_a 31 / 32 / 40, kv 22 / 26 / 37: that rule is
/// the fastest of the three on all seven shapes, and 14 percent ahead of the old r64 on the head. More rows of x keep the older rule (64 from 8192 rows,
/// 32 from 2048, else 16).
pub fn q6k_auto_bn(rows: usize, t: usize) -> usize {
    if t <= 8 {
        if rows >= 8192 { 32 } else { 16 }
    } else if rows >= 8192 {
        64
    } else if rows >= 2048 {
        32
    } else {
        16
    }
}

/// DSX_Q6K_B8_OPT: on unless "0" / "off" / "false". Up to 8 rows of x the fused Q6 GEMM runs `q6k_gemm_hmma75_m8_r{32,16}` (one token tile, a whole 256-weight
/// chunk per pass: half the HMMAs and twice the bytes in flight per block) instead of the m16 kernels; every row is bit-identical either way. 0 is the A/B baseline.
pub fn q6k_b8_opt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("DSX_Q6K_B8_OPT").as_deref(), Ok("0" | "off" | "false")))
}

/// DSX_Q6K_PAIR: on unless "0" / "off" / "false". Two fused Q6 GEMMs over one x of a batched step (q_a + kv, the shared expert's gate + up) run as ONE launch of
/// `q6k_gemm_hmma75_m8_r16_pair` (every row has the bits of the two separate launches) over one f16 copy of x: kv's 32 blocks no longer leave 36 of 68 SMs idle, and a
/// launch and a tail go (and a conversion, where Wave 10A's pre-norm launch has not made x's f16 copy). 0 is the A/B baseline.
fn q6k_pair() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("DSX_Q6K_PAIR").as_deref(), Ok("0" | "off" | "false")))
}

/// DSX_Q6K_SWIGLU: off unless "1" / "on" / "true", and only with DSX_Q6K_PAIR on. The shared expert's gate + up + SwiGLU run as ONE launch (`q6k_gemm_hmma75_m8_r16_swiglu`: both rows
/// tiles against one x tile, h written from the accumulators) instead of the pair kernel and the `swiglu_act_f16` / `swiglu` launch; the h rows are those of `swiglu` up to one bf16 step. On the
/// RTX 2080 Ti the fused launch is about 4% slower than the pair kernel plus `swiglu` (test_q6k_b8_suite_pair_swiglu_head: 66.8 / 68.6 / 69.8 us against 64.1 / 65.7 / 67.3 at B = 1 / 4 / 8) and,
/// beside Wave 10A's `swiglu_act_f16` (which also makes the down GEMM's f16 copy), saves no launch: it stays an opt-in.
fn q6k_swiglu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DSX_Q6K_SWIGLU").as_deref(), Ok("1" | "on" | "true")))
}

/// DSX_Q6K_HEAD_OPT: 1 (unset) = the head (`Q6K_HEAD_ROWS` rows or more) runs `q6k_gemm_hmma75_m8_r32_k512`, 2 = `q6k_gemm_hmma75_m8_r16_k512`, 0 / "off" / "false" / any other number = the m8 kernel. The k512
/// kernels take two 256-weight chunks per pass (twice the contiguous bytes per row and pass, half the barriers). 1 gives every row the bits of the automatic m8_r32 it replaces; 2 the bits of
/// m8_r16 (4 K-split partials instead of 2, so the logits move by ~1e-7 relative). A forced DSX_Q6K_HMMA_BN keeps its m8 kernel. On the RTX 2080 Ti the head runs 1.56x faster
/// (1.55 ms -> 0.99 ms at B = 8, test_q6k_b8_suite_pair_swiglu_head) with 1 and 2 equal: 1 is the default, 0 the A/B baseline.
fn q6k_head_opt() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DSX_Q6K_HEAD_OPT").as_deref() {
        Ok("off" | "false") => 0,
        Ok(v) => v.parse().unwrap_or(1),
        Err(_) => 1,
    })
}

/// rows from which DSX_Q6K_HEAD_OPT applies: the LM head (129280 rows in Maya); no other dense Q6 matrix has more than 32768
pub const Q6K_HEAD_ROWS: usize = 65536;

/// the k512 kernel and its rows per block that DSX_Q6K_HEAD_OPT (`head_opt`) puts in place of the m8 kernel `kn` for a matrix of `rows` rows and `k` columns; None keeps `kn`
pub fn q6k_head_kernel(kn: &str, rows: usize, k: usize, head_opt: u8) -> Option<(&'static str, usize)> {
    if rows < Q6K_HEAD_ROWS || k % 512 != 0 || !kn.starts_with("q6k_gemm_hmma75_m8_") {
        return None;
    }
    match head_opt {
        1 => Some(("q6k_gemm_hmma75_m8_r32_k512", 32)),
        2 => Some(("q6k_gemm_hmma75_m8_r16_k512", 16)),
        _ => None,
    }
}

/// DSX_Q6K_K512: 1 (unset) = every dense fused Q6 GEMM of up to 8 rows of x whose k is a multiple of 512 (`q_a`, `kv`, `sh_gate`, `sh_up`, `o_a`, `o_b`) runs the k512 kernel of the rows per block its
/// m8 kernel had (`q6k_dense_k512_kernel`), and the pair launches (`q_a` + `kv`, gate + up) run `q6k_gemm_hmma75_m8_r16_pair_k512`; 2 = also the matrices whose k is 256 mod 512 (`q_b`, `idx_q_b` k 1280,
/// `sh_down` k 2304) on `q6k_gemm_hmma75_m8_{r32,r16}_k512t`; 0 / "off" / "false" = the Milestone 11 launches (k512 on the head alone, `DSX_Q6K_HEAD_OPT`). Every row has the bits of the m8 kernel it replaces, so
/// no logit moves. The LM head stays with `DSX_Q6K_HEAD_OPT`, and a forced `DSX_Q6K_HMMA_BN` keeps its m8 kernel.
fn q6k_k512() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("DSX_Q6K_K512").as_deref() {
        Ok("0" | "off" | "false") => 0,
        Ok("2") => 2,
        _ => 1,
    })
}

/// the k512 kernel that DSX_Q6K_K512 (`mode`) puts in place of the m8 kernel `kn` (`bn` rows per block) of a dense matrix of `rows` rows and `k` columns (`k % 256 == 0`); None keeps `kn`. The k512 kernel
/// keeps the rows per block, so every row has the bits of the m8 kernel (Wave 11B's table: r16 wins on 2304 and 5120 rows, r32 on 8192 rows and up, the m8 rule's own split). The head (`Q6K_HEAD_ROWS` rows
/// or more) is `q6k_head_kernel`'s; k % 512 == 256 takes the k512t kernel and only in mode 2. A k8192 r16 matrix (the o_b projection, 5120 rows) keeps its m8_r16 kernel: in situ timing
/// on the RTX 2080 Ti rig put m8_r16 at 75.4 us a call against 76.9 us for k512 (Wave 12B, reconfirmed in Wave 15A: 3.014 ms against 3.077 ms a step, 40 calls).
pub fn q6k_dense_k512_kernel(kn: &str, bn: usize, rows: usize, k: usize, mode: u8) -> Option<&'static str> {
    if mode == 0 || rows >= Q6K_HEAD_ROWS || !kn.starts_with("q6k_gemm_hmma75_m8_") || (bn == 16 && k >= 8192) {
        return None;
    }
    match (bn, k % 512 == 0, mode) {
        (32, true, _) => Some("q6k_gemm_hmma75_m8_r32_k512"),
        (16, true, _) => Some("q6k_gemm_hmma75_m8_r16_k512"),
        (32, false, 2) => Some("q6k_gemm_hmma75_m8_r32_k512t"),
        (16, false, 2) => Some("q6k_gemm_hmma75_m8_r16_k512t"),
        _ => None,
    }
}

/// the pair kernel for matrices of `k` columns: the k512 one (two 256-weight chunks per pass) when DSX_Q6K_K512 (`mode`) is on and k is a multiple of 512, else the Wave 11B pair kernel
pub fn q6k_pair_kernel(k: usize, mode: u8) -> &'static str {
    if mode >= 1 && k % 512 == 0 { "q6k_gemm_hmma75_m8_r16_pair_k512" } else { "q6k_gemm_hmma75_m8_r16_pair" }
}

/// The fused Q6 GEMM kernel for `t` rows of x and `bn` rows per block (16 / 32 / 64). `b8_opt`: `q6k_b8_opt()`; the m8 kernels exist for r32 and r16 only, so a forced r64 keeps m16.
pub fn q6k_kernel_name(t: usize, bn: usize, b8_opt: bool) -> &'static str {
    match (t <= 8 && b8_opt && bn != 64, t <= 16, bn) {
        (true, _, 32) => "q6k_gemm_hmma75_m8_r32",
        (true, _, _) => "q6k_gemm_hmma75_m8_r16",
        (false, true, 64) => "q6k_gemm_hmma75_m16_r64",
        (false, true, 32) => "q6k_gemm_hmma75_m16_r32",
        (false, true, _) => "q6k_gemm_hmma75_m16_r16",
        (false, false, 64) => "q6k_gemm_hmma75_m32_r64",
        (false, false, 32) => "q6k_gemm_hmma75_m32_r32",
        (false, false, _) => "q6k_gemm_hmma75_m32_r16",
    }
}

/// the widest activation row a Q6-plane GEMV reads (q_a / kv / head: dim, q_b: q_lora, o_a: n_heads * head_dim, o_b: o_groups * o_lora, sh_down: inter)
fn q6k_xcols(c: &crate::model::Config) -> usize {
    c.dim.max(c.q_lora).max(c.n_heads * c.head_dim).max(c.o_groups * c.o_lora).max(c.inter)
}

/// `actq` bytes the fused Q6 GEMM needs for a batched step of `rows` streams: the f16 rows and the f32 scales after them (`q6k_act_f16_75`)
pub(crate) fn q6k_x16_bytes(c: &crate::model::Config, rows: usize) -> usize {
    rows * (2 * q6k_xcols(c) + 4)
}

/// Batched-step rows from which a Q6-plane GEMV runs as one fused f16 tensor-core GEMM (`q6k_gemm_hmma75_*`) instead of tiles of `MAXT` rows of
/// `gemv_q6g4` / `gemv_q6s8` (usize::MAX = never). DSX_Q6K_HMMA=0 (or off / false) turns it off; unset 4; =1 from 2 rows; DSX_Q6K_HMMA_MIN_M=n from n rows
/// (a row of a step is bit-identical in any step of at least that many rows; below it the old kernels run, and a plain B = 1 step always does; a
/// verify pass of one stream is such a step too unless DSX_VERIFY_Q6K_HMMA=0, `q6k_verify_on`).
fn q6k_hmma_min_m() -> usize {
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let n = std::env::var("DSX_Q6K_HMMA_MIN_M").ok().and_then(|v| v.parse::<usize>().ok());
        match std::env::var("DSX_Q6K_HMMA").as_deref() {
            Ok("0" | "off" | "false") => usize::MAX,
            Ok("1") => n.unwrap_or(2),
            _ => n.unwrap_or(4),
        }
    })
}

/// DSX_VERIFY_Q6K_HMMA: on unless "0" / "off" / "false" (and, in effect, only while DSX_Q6K_HMMA leaves the GEMM on: `q6k_min_m`)
fn q6k_verify_on(v: Option<&str>) -> bool {
    !matches!(v, Some("0" | "off" | "false"))
}

/// verify-pass Q6 GEMVs with at least `q6k_min_m` rows: [ran fused, fell back to the old kernels]. A fallback here is a scratch or shape the GEMM
/// does not take (the rows below `q6k_min_m` are not counted), so a run can show that it never fell back silently
static VERIFY_Q6K: [std::sync::atomic::AtomicU64; 2] = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// (fused, fallbacks) of the verify passes so far, see `VERIFY_Q6K`
pub fn verify_q6k_counts() -> (u64, u64) {
    (VERIFY_Q6K[0].load(std::sync::atomic::Ordering::Relaxed), VERIFY_Q6K[1].load(std::sync::atomic::Ordering::Relaxed))
}

fn f32buf(g: &Gpu, v: &[f32]) -> Result<Buf> {
    g.upload(v)
}

impl<'m> GpuModel<'m> {
    pub fn new(m: &'m Model, ordinal: i32, max_ctx: usize) -> Result<GpuModel<'m>> {
        Self::with_placement(m, ordinal, max_ctx, Placement { gpu0_gb: 0.0, aux_gb: 0.0, arena_gb: 0.0, prefill_chunk: 0, rank: None, batch_decode: false })
    }

    /// `ordinal` < 0: pick the main GPU by measurement (pick_main); every other GPU becomes an aux expert store
    /// unless `pl.aux_gb` is 0.
    pub fn with_placement(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement) -> Result<GpuModel<'m>> {
        Self::with_placement_draft(m, ordinal, max_ctx, pl, 0)
    }

    /// `with_placement`, leaving `draft` bytes for the DSpark stack on one GPU before experts fill them: the aux GPU
    /// with the most expert room when the stack takes at most a quarter of it (an aux GPU holds colder experts than
    /// the main one, and the draft then runs beside the main GPU instead of taking its memory), else the main GPU.
    /// DSX_DSPARK_GPU=<ordinal> picks one. The choice is `draft_gpu`.
    pub fn with_placement_draft(m: &'m Model, ordinal: i32, max_ctx: usize, pl: Placement, draft: usize) -> Result<GpuModel<'m>> {
        // before any thread is spawned: they inherit this one's scheduling class (an ssh-launched process starts on SCHED_IDLE)
        crate::cpu::pool::ensure_normal_priority();
        let probe = if ordinal < 0 || pl.aux_gb != 0.0 { probe_gpus()? } else { vec![] };
        let ordinal = if ordinal >= 0 { ordinal } else { pick_main(&probe) };
        if probe.len() > 1 {
            for p in &probe {
                eprintln!("GPU{} {}: {:.1} GB, host link {:.1} GB/s{}", p.ordinal, p.name, p.total as f64 / 1e9, p.h2d_gbs, if p.ordinal == ordinal { " (main)" } else { "" });
            }
        }
        let g = Gpu::new(ordinal)?;
        let mut k = HashMap::new();
        for &n in KERNELS {
            k.insert(n, g.kernel(n)?);
        }
        if g.arch == 75 {
            g.bind();
            let _ = g.set_smem_carveout(k["sparse_attn_tile75"], 100);
            // 3 blocks of up to 19.5 KB static smem per SM need the 64 KB carve-out (ptxas: 0 spills at 72..140 registers)
            for n in ["q6k_gemm_hmma75_m16_r64", "q6k_gemm_hmma75_m16_r32", "q6k_gemm_hmma75_m16_r16", "q6k_gemm_hmma75_m32_r64", "q6k_gemm_hmma75_m32_r32", "q6k_gemm_hmma75_m32_r16", "q6k_gemm_hmma75_m8_r32", "q6k_gemm_hmma75_m8_r16",
                "q6k_gemm_hmma75_m8_r16_pair", "q6k_gemm_hmma75_m8_r16_swiglu", "q6k_gemm_hmma75_m8_r32_k512", "q6k_gemm_hmma75_m8_r16_k512", "q6k_gemm_hmma75_m8_r16_pair_k512",
                "q6k_gemm_hmma75_m8_r32_k512t", "q6k_gemm_hmma75_m8_r16_k512t"] {
                let _ = g.set_smem_carveout(k[n], 100);
            }
            let _ = g.set_smem_carveout(k["sparse_attn_tile75_batch"], 100);
        }
        prefill::load_optional_kernels(&g, &mut k)?;
        let c = &m.cfg;
        let dense_q6 = std::env::var_os("DSX_DENSE_Q6").is_some();
        // Wave 18E: can the Engram `engram_kv` Q8_0 projections live on the first aux GPU? Decided before the dense
        // upload; the main GPU's expert cap below reserves their bytes so the placement matches DSX_WAVE18E=0. The
        // upload to GPU1 happens at the end of setup if GPU1 has the room; otherwise they are uploaded to the main GPU.
        let offload_eng = wave18e()
            && g.arch == 75
            && !dense_q6
            && !std::env::var("DSX_ENGRAM_FP8").is_ok_and(|v| v == "1")
            && draft == 0
            && !std::env::var("DSX_DENSE_TP2").is_ok_and(|v| v == "1")
            && pl.aux_gb != 0.0
            && probe.iter().any(|p| p.ordinal != ordinal)
            && c.engram_layers.len() >= 2
            && c.engram_layers.iter().all(|&li| {
                m.layers.get(li).and_then(|l| l.engram_kv.as_ref()).is_some_and(|w| {
                    w.ty == GType::Q8_0
                        && !w.act_fp8
                        && w.rows == (c.hc + 1) * c.dim
                        && w.cols == (c.engram_ngram.saturating_sub(1)) * c.engram_heads * c.engram_dim
                        && w.cols % 256 == 0
                })
            });
        // main-GPU device bytes the `engram_kv` uploads take (reserved out of its expert budget when offloaded)
        let engram_g0_bytes: usize = if offload_eng {
            c.engram_layers
                .iter()
                .enumerate()
                .filter(|&(eidx, _)| eidx >= 1)
                .filter_map(|(_, &li)| m.layers.get(li)?.engram_kv.as_ref())
                .map(|w| vram::dev_alloc(w.rows * w.cols) + vram::dev_alloc(w.rows * (w.cols / 32) * 2))
                .sum()
        } else {
            0
        };
        let up = |w: &Mat| -> Result<DMat> {
            if w.ty == GType::Q8_0 && dense_q6 && w.cols % 256 == 0 {
                // decode the Q8_0 rows, requantize to 6 bits (ggml's Q6_K algorithm), upload as planes
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                    let mut x = vec![0f32; k];
                    w.dequant(r, &mut x);
                    crate::q6::quantize_row(&x, lo, hi, sc, d);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: w.act_fp8, q8r: false, q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)) });
            }
            if w.ty == GType::Q6K {
                // llama.cpp Q6_K (e.g. Unsloth's attention / head): the same codes, scales and d in the q6 planes, exact
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hi, mut sc, mut d) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 4], vec![0i8; rows * k / 16], vec![0u16; rows * k / 256]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hi.par_chunks_mut(k / 4)).zip(sc.par_chunks_mut(k / 16)).zip(d.par_chunks_mut(k / 256)).enumerate().for_each(|(r, (((lo, hi), sc), d))| {
                    crate::q6::from_q6k_row(w.row(r), lo, hi, sc, d);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: w.act_fp8, q8r: false, q6: Some((g.upload(&hi)?, g.upload(&sc)?, g.upload(&d)?)) });
            }
            if w.ty == GType::Q5K {
                // llama.cpp Q5_K (shared experts in some layers): exact 5-bit planes (q6.rs from_q5k_row)
                let (rows, k) = (w.rows, w.cols);
                let (mut lo, mut hb, mut sm, mut dd) = (vec![0u8; rows * k / 2], vec![0u8; rows * k / 8], vec![0u8; rows * k / 16], vec![0u16; rows * k / 128]);
                use rayon::prelude::*;
                lo.par_chunks_mut(k / 2).zip(hb.par_chunks_mut(k / 8)).zip(sm.par_chunks_mut(k / 16)).zip(dd.par_chunks_mut(k / 128)).enumerate().for_each(|(r, (((lo, hb), sm), dd))| {
                    crate::q6::from_q5k_row(w.row(r), lo, hb, sm, dd);
                });
                return Ok(DMat { buf: g.upload(&lo)?, scale: None, ty: w.ty, rows, cols: k, act_fp8: false, q8r: false, q6: Some((g.upload(&hb)?, g.upload(&sm)?, g.upload(&dd)?)) });
            }
            if w.ty == GType::Q8_0 {
                let (qs, d) = repack_q8(w.bytes(), w.rows, w.cols);
                return Ok(DMat { buf: g.upload(&qs)?, scale: Some(g.upload(&d)?), ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: true, q6: None });
            }
            let scale = if w.scale_bytes().is_empty() { None } else { Some(g.upload(w.scale_bytes())?) };
            Ok(DMat { buf: g.upload(w.bytes())?, scale, ty: w.ty, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: false, q6: None })
        };
        let upo = |w: &Option<Mat>| -> Result<Option<DMat>> { w.as_ref().map(up).transpose() };
        // DSX_ENGRAM_FP8=1: an F16 engram wkv goes up as FP8 + 32x32 E8M0 scales (the checkpoint's layout), half the
        // bytes for its bandwidth-bound decode GEMV; only when the conversion is exact (the F16 came from that FP8)
        let engram_fp8 = std::env::var("DSX_ENGRAM_FP8").is_ok_and(|v| v == "1");
        let up_engram = |w: &Option<Mat>| -> Result<Option<DMat>> {
            let Some(w) = w else { return Ok(None) };
            if engram_fp8 && w.ty == GType::F16 {
                let h: &[half::f16] = unsafe { std::slice::from_raw_parts(w.bytes().as_ptr().cast(), w.rows * w.cols) };
                if let Some((q, sc)) = crate::numerics::f16_to_fp8b32(h, w.rows, w.cols) {
                    eprintln!("engram: {} as FP8 (exact), {:.0} MB", w.name, (q.len() + sc.len()) as f64 / 1e6);
                    return Ok(Some(DMat { buf: g.upload(&q)?, scale: Some(g.upload(&sc)?), ty: GType::Fp8B32, rows: w.rows, cols: w.cols, act_fp8: w.act_fp8, q8r: false, q6: None }));
                }
                eprintln!("engram: {} is not exact FP8, kept F16", w.name);
            }
            up(w).map(Some)
        };
        let upv = |v: &Option<Vec<f32>>| -> Result<Option<Buf>> { v.as_ref().map(|v| f32buf(&g, v)).transpose() };
        let f32mat = |v: &[f32], rows: usize| -> Result<DMat> {
            Ok(DMat { buf: g.upload(v)?, scale: None, ty: GType::F32, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None })
        };
        let bf16mat = |v: &[f32], rows: usize| -> Result<DMat> {
            let h: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
            debug_assert!(v.iter().zip(&h).all(|(a, b)| b.to_f32() == *a), "router weights are not exact bf16");
            Ok(DMat { buf: g.upload(&h)?, scale: None, ty: GType::BF16, rows, cols: v.len() / rows, act_fp8: false, q8r: false, q6: None })
        };
        let f16mat = f32mat; // hc fn matrices: kept f32 (exact for both F16 GGUF and F32 checkpoint values)
        let bf16zeros = |n: usize| g.alloc_zeroed(n * 2);
        let mut layers = vec![];
        for l in &m.layers {
            let eng_moved = offload_eng && c.engram_layers.iter().position(|&x| x == l.id).is_some_and(|eidx| eidx >= 1);
            let ratio = l.ratio.max(1);
            let is_src = c.kv_sources.contains(&l.id);
            layers.push(DLayer {
                q_a: up(&l.q_a)?,
                q_a_norm: f32buf(&g, &l.q_a_norm)?,
                q_b: up(&l.q_b)?,
                kv: up(&l.kv)?,
                kv_norm: f32buf(&g, &l.kv_norm)?,
                o_a: up(&l.o_a)?,
                o_b: up(&l.o_b)?,
                sinks: f32buf(&g, &l.sinks)?,
                attn_norm: f32buf(&g, &l.attn_norm)?,
                ffn_norm: f32buf(&g, &l.ffn_norm)?,
                comp_kv: upo(&l.comp_kv)?,
                comp_gate: upo(&l.comp_gate)?,
                comp_norm: upv(&l.comp_norm)?,
                idx_q_b: upo(&l.idx_q_b)?,
                idx_proj: upo(&l.idx_proj)?,
                idx_k: upo(&l.idx_k)?,
                idx_k_norm: upv(&l.idx_k_norm)?,
                // the hc fn matrices are F16 in the GGUF; the reference keeps them as f32 copies of those f16 values
                hc_attn: (f16mat(&l.hc_attn_fn, 24)?, f32buf(&g, &l.hc_attn_scale)?, f32buf(&g, &l.hc_attn_base)?),
                hc_ffn: (f16mat(&l.hc_ffn_fn, 24)?, f32buf(&g, &l.hc_ffn_scale)?, f32buf(&g, &l.hc_ffn_base)?),
                gate_w: bf16mat(&l.gate_w, c.n_experts)?,
                gate_bias: f32buf(&g, &l.gate_bias)?,
                gate_bias_vl: l.gate_bias_vl.as_ref().map(|b| f32buf(&g, b)).transpose()?,
                sh_gate: up(&l.sh_gate)?,
                sh_up: up(&l.sh_up)?,
                sh_down: up(&l.sh_down)?,
                engram_kv: if eng_moved { None } else { up_engram(&l.engram_kv)? },
                engram_qk: upv(&l.engram_qk)?,
                window: bf16zeros(c.window * c.head_dim)?,
                comp_cache: if is_src { Some(bf16zeros(max_ctx / ratio * c.head_dim)?) } else { None },
                idx_cache: if is_src { Some(bf16zeros(max_ctx / ratio * c.idx_dim)?) } else { None },
                comp_state: if is_src && ratio > 1 {
                    Some((g.alloc_zeroed(ratio * c.head_dim * 4)?, g.alloc_zeroed(ratio * c.head_dim * 4)?))
                } else {
                    None
                },
                n_comp: 0,
                n_idx: 0,
            });
        }
        let d = c.dim;
        let fz = |n: usize| g.alloc_zeroed(n * 4);
        let adapt = std::env::var("DSX_ADAPT").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        // DSX_WAVE18D ramps the swap budget only on batched-decode engines; single-token engines keep `adapt` exactly
        let adapt_ramp = if adapt > 0 && pl.batch_decode { wave18d() } else { (0, 0.0, 0.0) };
        let gm = GpuModel {
            head: up(&m.head)?,
            out_norm: f32buf(&g, &m.out_norm)?,
            freqs: (f32buf(&g, &m.ropes.0.freqs)?, f32buf(&g, &m.ropes.1.freqs)?),
            h: fz(c.hc * d)?,
            x: fz(d)?,
            a: fz(d)?,
            qr: fz(c.q_lora)?,
            q: fz(c.n_heads * c.head_dim)?,
            kvv: fz(c.head_dim)?,
            o: fz(c.n_heads * c.head_dim)?,
            r: fz(c.o_groups * c.o_lora)?,
            mix_a: fz(24)?,
            mix_f: fz(24)?,
            hc_part: fz(25 * 8)?,
            hc_fork: g.event()?,
            hc_join: g.event()?,
            attn_fork: g.event()?,
            attn_join: g.event()?,
            pf_fork: None,
            pf_join: [None, None],
            // window 34: +0.04 ms/token (36.01 -> 36.05 tok/s teacher-forced), under the 0.1 ms bar: opt-in
            par_attn: std::env::var("DSX_PAR_ATTN").is_ok_and(|v| v == "1"),
            tmp: fz(1 << 18)?,
            tmp2: fz(32768)?,
            iq: fz(c.idx_heads * c.idx_dim)?,
            iw: fz(c.idx_heads)?,
            score: fz(max_ctx)?,
            attn_part: fz(8 * ATTN_SPLITS_MAIN * c.n_heads * (c.head_dim + 2))?,
            nvis: g.alloc_zeroed(4 * 8)?,
            win_idx: g.alloc_zeroed(4 * c.window)?,
            comp_idx: g.alloc_zeroed(4 * c.idx_topk)?,
            logits: fz(c.vocab)?,
            lat: fz(c.head_dim)?,
            // a verify pass's f16 rows for the fused Q6 GEMM (up to MAXT of them) must fit too, or every verify GEMV would quietly run the old
            // kernels: 524 KB at Maya's widest row, inside ACTQ_BYTES, so this only ever grows the scratch for a model with wider rows
            actq: g.alloc_zeroed(if g.arch == 75 && q6k_hmma_min_m() <= crate::handoff::MAXT { ACTQ_BYTES.max(q6k_x16_bytes(c, crate::handoff::MAXT)) } else { ACTQ_BYTES })?,
            out0: fz(crate::handoff::MAXT * c.dim)?, // [t][dim]: verify passes run up to MAXT tokens (`reserve_batch_rows` grows it)
            tokp: g.alloc_zeroed(4 * 256)?,
            tokp_host: crate::gpu::HostBuf::new(1 << 20)?,
            step_host: crate::gpu::HostBuf::new((SH_H + c.hc * c.dim) * 4)?,
            amax: g.alloc_zeroed(16)?,
            ev_last_end: None,
            topk: crate::topk::TopK::new(&g)?,
            // shared by decode (1 row) and the prefill indexer (up to prefill::SUB rows per pass)
            topk_scratch: g.alloc_zeroed(crate::topk::TopK::topk_scratch(max_ctx, c.idx_topk, prefill::SUB).max(crate::topk::TopK::blocks_scratch(max_ctx, c.cand_block, c.cand_blocks, prefill::SUB)).max(64))?,
            keep: g.alloc_zeroed(max_ctx / c.cand_block + 64)?,
            topk_k: 0,
            xch: None,
            worker: None,
            arena: None,
            adapt,
            adapt_ramp,
            adapt_prev: (0, 0, 0),
            adapt_swaps: 0,
            adapt_s: 0.0,
            adapt_flags: vec![],
            tier: None,
            tier_swap: false,
            tier_off: false,
            tier_thread: None,
            tier_moves: vec![],
            tier_swaps: 0,
            tier_tokens: 0,
            tier_sample: None,
            tev0: None,
            twait: None,
            q8r1: std::env::var("DSX_Q8R1").map_or(true, |v| v != "0"),
            q8r4: std::env::var("DSX_Q8R4").map_or(draft > 0, |v| v != "0"),
            sk1: std::env::var("DSX_SK1").map_or(true, |v| v != "0"),
            combine_fused: std::env::var("DSX_COMBINE_FUSED").map_or(true, |v| v != "0"),
            fuse2: std::env::var("DSX_FUSE2").map_or(true, |v| v != "0"),
            fuse3: std::env::var("DSX_FUSE3").map_or(true, |v| v != "0"),
            qb_rope: std::env::var("DSX_QB_ROPE").is_ok_and(|v| v == "1"),
            // window 34: 36.05 -> 36.03 tok/s teacher-forced (no gain): opt-in
            fuse4: std::env::var("DSX_FUSE4").is_ok_and(|v| v == "1"),
            attn_tile75: g.arch == 75 && std::env::var("DSX_ATTN_TILE75").map_or(true, |v| v != "0"),
            imma_q8: g.arch == 75 && std::env::var("DSX_IMMA_Q8").map_or(true, |v| v != "0"),
            imma_q8_t1: g.arch == 75 && std::env::var("DSX_IMMA_Q8_T1").is_ok_and(|v| v == "1"),
            q6k_min_m: if g.arch == 75 { q6k_hmma_min_m() } else { usize::MAX },
            q6k_verify: g.arch == 75 && q6k_verify_on(std::env::var("DSX_VERIFY_Q6K_HMMA").ok().as_deref()),
            q6k_bn: std::env::var("DSX_Q6K_HMMA_BN").ok().and_then(|v| v.parse().ok()).filter(|b| [16, 32, 64].contains(b)),
            post_attn_done: false,
            post_ffn_done: false,
            warned_nan: false,
            eng_gather: None,
            eng_gpu1: None,
            tp2: None,
            aux_enq: None,
            eng_host: crate::gpu::HostBuf::new(4 << 20)?,
            bonus: None,
            pb: None,
            verify_t: 0,
            verify_tail: std::env::var("DSX_VERIFY_TAIL").is_ok_and(|v| v == "1"),
            verify_tail_thr: std::env::var("DSX_VERIFY_TAIL_THR").ok().and_then(|v| v.parse().ok()).unwrap_or(0.15),
            verify_tail_min_rk: std::env::var("DSX_VERIFY_TAIL_MIN_RK").ok().and_then(|v| v.parse().ok()).unwrap_or(2),
            res_mask: None,
            vsnap: None,
            vrows: None,
            vpass: None,
            pregate: if std::env::var_os("DSX_PREGATE").is_some() { Some(g.alloc_zeroed(c.n_layers * 16 * 4 + 4096)?) } else { None },
            pregate_stats: [0; 5],
            dpost: g.alloc_zeroed(64)?,
            images: Vec::new(),
            img_rows: Vec::new(),
            skip_experts: std::env::var_os("DSX_SKIP_EXPERTS").is_some(),
            prof_host: std::env::var("DSX_PROF").is_ok_and(|v| v == "host"),
            xch_dev: 0,
            main_gbs: probe.iter().find(|p| p.ordinal == ordinal).map_or(1.0, |p| p.h2d_gbs),
            seq_base: 0,
            oa_bufs: {
                let mut v: Vec<u64> = layers.iter().map(|l| l.o_a.buf.ptr).collect();
                v.sort_unstable();
                v
            },
            layers,
            k,
            g,
            m,
            pos: 0,
            max_ctx,
            comp_src: usize::MAX,
            idxk_src: usize::MAX,
            topk_rows: vec![],
            hid_layers: vec![],
            hid_buf: None,
            hid_pre: None,
            hid_pre_span: (0, 0),
            candidates: vec![],
            engram_hist: vec![],
            cpu_moe: if matches!(m.src, crate::model::Source::Gguf(_)) {
                let topo = crate::cpu::pool::topology(); // first use: before this thread pins itself
                crate::cpu::pool::pin_to(topo.main); // the caller spins too; keep it off the workers' cores
                Some(crate::cpu::moe::CpuMoe::new(crate::cpu::pool::Pool::new(
                    &topo.sync_pool(),
                    std::time::Duration::from_millis(200),
                )))
            } else {
                None
            },
            t_experts: 0.0,
            exp0: None,
            aux: vec![],
            draft_gpu: -1,
            n_routed: [0; 3],
            ev0: vec![],
            evprof: None,
            spin_wait: std::env::var_os("DSX_SPIN_WAIT").is_some(),
            prof: std::env::var_os("DSX_PROF").map(|_| Default::default()),
            lp: None,
            cur_visit: 0,
            cur_pass: 0,
            cur_lora: None,
        };
        let mut gm = gm;
        if m.engram.is_some() && std::env::var("DSX_ENGRAM_PERSIST").is_ok_and(|v| v == "1") {
            let out = gm.eng_host.as_mut_slice::<f32>();
            gm.eng_gather = Some(crate::engram_gather::EngramGather::new(m, out, gm.prof.is_some())?);
            eprintln!("engram: rows gathered by persistent threads (layer 1's first)");
        }
        // the loop adapter's visits decide the prefill cone, so it comes first; its buffers, like prefill's, before the
        // experts take the rest of VRAM
        let lp = crate::looped::Loop::get().filter(|l| l.passes > 1);
        let visits = crate::looped::Loop::visits(lp, c.n_layers);
        if let Some(l) = lp {
            anyhow::ensure!(draft == 0, "--loop and DSpark (--dspark) together are not supported");
            let first = visits.iter().position(|&v| v == (l.core.0, 1)).expect("a pass 1");
            let rows = if pl.prefill_chunk > 0 { pl.prefill_chunk.min((visits.len() - first) * c.window).max(crate::handoff::MAXT) } else { 1 };
            gm.lp = Some(looped::GpuLoop::new(&gm.g, l, c, rows)?);
            let cone = gm.cone();
            if pl.prefill_chunk > 0 && pl.prefill_chunk < cone {
                eprintln!("loop: prompts longer than the prefill chunk ({}) need a chunk of at least {cone} tokens (--chunk)", pl.prefill_chunk);
            }
        }
        gm.pb = Some(PrefillBufs::new(&gm.g, m, pl.prefill_chunk, max_ctx, gm.cone())?);
        let ship_dev = gm.pb.as_ref().map_or(0, |p| p.ship16_dev_bytes());
        let mut gpu0_bytes = if pl.gpu0_gb < 0.0 {
            let (free, _) = gm.g.mem_info()?;
            // Wave 18C `ship`: `ship16` is allocated inside PrefillBufs; add its device bytes back so the expert cap
            // matches the pre-18C budget. Wave 18E offload: keep the expert cap of the run that has `engram_kv` on the
            // main GPU, so the placement (expert sets on both GPUs, CPU picks and outputs) is identical between
            // DSX_WAVE18C=0 / DSX_WAVE18E=0 and the defaults
            free.saturating_add(ship_dev).saturating_sub((-pl.gpu0_gb * 1e9) as usize).saturating_sub(engram_g0_bytes)
        } else {
            (pl.gpu0_gb * 1e9) as usize
        };
        // aux GPUs: every other probed GPU, each with its free memory minus headroom and its prefill buffers
        let mut aux_g: Vec<(Gpu, usize, bool, bool, f64)> = vec![]; // GPU, expert bytes, adaptive, streams prefill, link GB/s
        if pl.aux_gb != 0.0 {
            let main_bw = probe.iter().find(|p| p.ordinal == ordinal).map_or(0.0, |p| p.h2d_gbs);
            let others = probe.iter().filter(|p| p.ordinal != ordinal).count();
            if others > crate::handoff::MAX_AUX {
                eprintln!("{others} other GPUs: using the first {} (DSX_GPUS picks which)", crate::handoff::MAX_AUX);
            }
            for p in probe.iter().filter(|p| p.ordinal != ordinal).take(crate::handoff::MAX_AUX) {
                let ga = Gpu::new(p.ordinal)?;
                // a link at least half as fast as the main GPU's: the store swaps experts like the main one and takes a
                // share of prefill's streamed experts (DSX_AUX_ADAPTIVE=1/0 and DSX_AUX_STREAM=1/0 override each)
                let fast = p.h2d_gbs >= 0.5 * main_bw;
                let adaptive = std::env::var("DSX_AUX_ADAPTIVE").map_or(fast, |v| v == "1");
                let stream = pl.prefill_chunk > 0 && std::env::var("DSX_AUX_STREAM").map_or(fast, |v| v == "1");
                let pre1 = if pl.prefill_chunk > 0 { prefill::aux_prefill_bytes(c, pl.prefill_chunk, stream) } else { 0 };
                // the PCIe streaming lane (DSX_PCIE_OFFLOAD) is built on the first aux GPU after the experts are placed
                let pre1 = pre1 + if aux_g.is_empty() { pcie_offload::aux_reserve_bytes(m, pl.arena_gb > 0.0) } else { 0 };
                let (free, _) = ga.mem_info()?;
                let bytes = if pl.aux_gb < 0.0 { free.saturating_sub((-pl.aux_gb * 1e9) as usize + pre1) } else { ((pl.aux_gb * 1e9) as usize).min(free.saturating_sub(pre1)) };
                aux_g.push((ga, bytes, gm.adapt > 0 && adaptive, stream, p.h2d_gbs));
            }
            gm.g.bind();
            // swapping aux stores need RAM copies of their experts: when the arena cannot hold them, they would push
            // more than 5% of the expert bytes out to the file (prefill then streams those from the page cache, the CPU
            // computes them from there), so the stores keep fixed sets unless DSX_AUX_ADAPTIVE=1 asks otherwise
            let swap_bytes: usize = aux_g.iter().filter(|a| a.2).map(|a| a.1).sum();
            if swap_bytes > 0 && pl.arena_gb > 0.0 && std::env::var_os("DSX_AUX_ADAPTIVE").is_none() {
                let total: usize = m.layers.iter().flat_map(|l| l.experts.iter()).map(|x| x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len()).sum();
                let cap = (pl.arena_gb * 1e9) as usize;
                let extra = total.saturating_sub(cap) - total.saturating_sub(cap + swap_bytes);
                if extra > total / 20 {
                    eprintln!("aux GPUs keep fixed expert sets: their RAM copies need ~{:.0} GB more arena than --arena-gb {} (DSX_AUX_ADAPTIVE=1 swaps anyway)", extra as f64 / 1e9, pl.arena_gb);
                    for a in aux_g.iter_mut() {
                        a.2 = false;
                    }
                }
            }
        }
        gm.draft_gpu = gm.g.ordinal;
        if draft > 0 {
            let want = std::env::var("DSX_DSPARK_GPU").ok().and_then(|v| v.trim().parse::<i32>().ok());
            // on an aux GPU the stack also needs a copy of the main head, its own kernel module and scratch
            let aux_need = draft + gm.head.buf.bytes + gm.head.scale.as_ref().map_or(0, |s| s.bytes) + (512 << 20);
            let pick = match want {
                Some(o) => aux_g.iter().position(|a| a.0.ordinal == o && a.1 >= aux_need),
                None => aux_g.iter().enumerate().filter(|(_, a)| a.1 >= 4 * aux_need).max_by_key(|(_, a)| a.1).map(|(i, _)| i),
            };
            let set = match pick {
                Some(i) => {
                    aux_g[i].1 -= aux_need;
                    gm.draft_gpu = aux_g[i].0.ordinal;
                    aux_need
                }
                None => {
                    gpu0_bytes = gpu0_bytes.saturating_sub(draft);
                    draft
                }
            };
            eprintln!("DSpark draft: GPU{} ({:.2} GB set aside)", gm.draft_gpu, set as f64 / 1e9);
        }
        let mut prior: Vec<(usize, usize, u64)> = vec![];
        // automatic tiering (tier.rs): what this machine learned in earlier runs with this model (and overlay), if anything
        let model_paths: Vec<std::path::PathBuf> = match &m.src {
            crate::model::Source::Gguf(g) => g.paths.clone(),
            _ => vec![],
        };
        // DSX_TIER=0: tiering is inert. No state is looked for, read or written (no directory probed), nothing counted,
        // measured or moved, no staging buffers; --tier-reset deletes nothing; the placement below is --rank alone
        let tier_on = crate::tier::enabled();
        if !tier_on {
            eprintln!("tier: off (DSX_TIER=0): startup order from --rank alone, nothing learned, measured or moved{}",
                      if crate::tier::reset_requested() { "; --tier-reset ignored" } else { "" });
        }
        let tier_state = (tier_on && !model_paths.is_empty())
            .then(|| (crate::tier::state_path(&model_paths), crate::tier::models_id(&model_paths), crate::tier::state_name(&model_paths)));
        let candidates = if tier_on { crate::tier::state_candidates(&model_paths) } else { vec![] };
        if tier_on && crate::tier::reset_requested() {
            if let Some((_, _, name)) = &tier_state {
                let id = crate::tier::models_id(&model_paths);
                let n: usize = candidates.iter().map(|st| crate::tier::reset_files(st, &id)).sum::<usize>() + crate::tier::reset_ssd(name);
                eprintln!("tier: reset ({n} files removed): starting from the shipped ranking");
            }
        }
        let saved = crate::tier::load_for_start(tier_on, tier_state.as_ref().map(|(st, id, _)| (st.as_path(), id.as_str())), &candidates, c.n_layers, c.n_experts);
        let learned = saved.learned.clone();
        let rank: Option<Vec<(usize, usize)>> = match &pl.rank {
            None => None,
            Some(p) => {
                let v: Vec<(usize, usize, u64)> = serde_json::from_slice(&std::fs::read(p).with_context(|| format!("--rank {}", p.display()))?)
                    .with_context(|| format!("--rank {}", p.display()))?;
                prior = v.clone();
                let mut seen = std::collections::HashSet::new();
                let mut r: Vec<(usize, usize)> = v.into_iter().map(|(l, e, _)| (l, e)).filter(|x| seen.insert(*x)).collect();
                // experts the ranking does not cover go last, layer-major
                for e in 0..c.n_experts {
                    for l in 0..c.n_layers {
                        if seen.insert((l, e)) {
                            r.push((l, e));
                        }
                    }
                }
                Some(r)
            }
        };
        // learned usage reorders the startup placement (GPU stores, then arena, then file) toward what this machine uses
        let rank = if learned.tokens > 0.0 {
            eprintln!("tier: placement from {:.0} learned tokens ({:.0}% learned, {:.0}% shipped ranking)", learned.tokens, learned.alpha() * 100.0, (1.0 - learned.alpha()) * 100.0);
            Some(crate::tier::blend_rank(&prior, &learned, c.n_layers, c.n_experts))
        } else {
            rank
        };
        // DSX_DENSE_TP2=1: reserve VRAM on GPU1 for mirrored upper-half dense weights + KV rings before experts fill it.
        let want_tp2 = std::env::var("DSX_DENSE_TP2").is_ok_and(|v| v == "1") && aux_g.len() == 1 && tp2::supported(m);
        if want_tp2 {
            let need = tp2::estimate_vram_bytes(m, max_ctx);
            if aux_g[0].1 > need + (1 << 30) {
                aux_g[0].1 -= need;
            } else {
                eprintln!("hybrid dense-TP2: GPU1 has insufficient free VRAM ({:.2} GB < {:.2} GB needed), disabled", aux_g[0].1 as f64 / 1e9, need as f64 / 1e9);
            }
        }
        // static stores take the hottest experts first; the adaptive ones (the main GPU, fast-linked aux GPUs) the next
        let caps: Vec<usize> = std::iter::once(gpu0_bytes).chain(aux_g.iter().map(|a| a.1)).collect();
        let group: Vec<u8> = std::iter::once(1).chain(aux_g.iter().map(|a| a.2 as u8)).collect();
        // GPUs by UUID (stable across CUDA_VISIBLE_DEVICES orders): tiering keeps its measurements per GPU
        let uuids: Vec<String> = std::iter::once(crate::gpu::uuid(ordinal)).chain(aux_g.iter().map(|a| crate::gpu::uuid(a.0.ordinal))).collect();
        let mut tier_stores: Vec<crate::tier::StoreInfo> = vec![];
        if caps.iter().any(|&b| b > 0) {
            // the balance split is for batched decode engines; a single-token engine keeps the 2baefc2 split (see Placement)
            let strategy = if pl.batch_decode { wave15b().place } else { PlaceBalance::Off };
            let sets = crate::experts::place(m, rank.as_deref(), &caps, &group, strategy);
            // staging for in-flight replacements: the largest expert's raw bytes
            let max_raw = (0..c.n_layers)
                .flat_map(|l| (0..c.n_experts).map(move |e| (l, e)))
                .map(|(l, e)| { let x = &m.layers[l].experts[e]; x.gate.bytes().len() + x.up.bytes().len() + x.down.bytes().len() })
                .max()
                .unwrap_or(0);
            if !sets[0].is_empty() {
                let mut s0 = crate::experts::GpuExperts::new(&gm.g, m, &sets[0])?;
                // DSX_ADAPT_EARLY: replacements start before a token's sync and commit after the next token's, so a stage is
                // busy for two tokens and twice the stages are needed
                // DSX_WAVE18D stages cover the ramp's higher early budget (DSX_ADAPT=0 still allocates none)
                let stages = if gm.adapt > 0 { gm.adapt.max(gm.adapt_ramp.0) } else { 0 };
                s0.enable_swaps(&gm.g, if adapt_early() { 2 } else { 1 } * stages, max_raw)?;
                // tiering: a fixed set takes run-time moves, one at a time (one staging buffer)
                let tier_moves = tier_on && gm.adapt == 0 && s0.is_fast();
                if tier_moves {
                    s0.enable_swaps(&gm.g, 1, max_raw)?;
                }
                tier_stores.push(crate::tier::StoreInfo {
                    uuid: uuids[0].clone(),
                    name: gm.g.name.clone(),
                    link_gbs: probe.iter().find(|p| p.ordinal == ordinal).map_or(0.0, |p| p.h2d_gbs),
                    tier_swaps: tier_moves,
                    swaps: s0.swap_room() > 0,
                });
                gm.exp0 = Some(s0);
            } else {
                // store 0 is always the main GPU's (tier.rs locations count stores from it)
                tier_stores.push(crate::tier::StoreInfo { uuid: uuids[0].clone(), name: gm.g.name.clone(), link_gbs: 0.0, tier_swaps: false, swaps: false });
            }
            let mut msg = format!("experts resident: GPU{ordinal} {} ({:.1} GB{})", sets[0].len(), gm.exp0.as_ref().map_or(0, |x| x.bytes) as f64 / 1e9,
                                  if tier_stores[0].tier_swaps { ", tier moves" } else { "" });
            for ((ga, _, adaptive, stream, bw), set) in aux_g.into_iter().zip(sets.iter().skip(1)) {
                if set.is_empty() {
                    continue;
                }
                let mut exp = crate::experts::GpuExperts::new(&ga, m, set)?;
                let adaptive = adaptive && exp.is_fast();
                if adaptive {
                    // DSX_ADAPT_AUX: in-flight replacements on aux GPUs (default DSX_ADAPT)
                    let n = std::env::var("DSX_ADAPT_AUX").ok().and_then(|v| v.parse().ok()).unwrap_or(gm.adapt);
                    let stages = if n > 0 { n.max(gm.adapt_ramp.0) } else { 0 };
                    exp.enable_swaps(&ga, if adapt_early() { 2 } else { 1 } * stages, max_raw)?;
                }
                let tier_moves = tier_on && !adaptive && exp.is_fast();
                if tier_moves {
                    exp.enable_swaps(&ga, 1, max_raw)?;
                }
                tier_stores.push(crate::tier::StoreInfo { uuid: crate::gpu::uuid(ga.ordinal), name: ga.name.clone(), link_gbs: bw, tier_swaps: tier_moves, swaps: exp.swap_room() > 0 });
                let pre = if pl.prefill_chunk > 0 { Some(prefill::AuxPrefill::new(&ga, m, pl.prefill_chunk, stream, bw)?) } else { None };
                msg += &format!(", GPU{} {} ({:.1} GB, {}{}, {bw:.1} GB/s link)", ga.ordinal, set.len(), exp.bytes as f64 / 1e9,
                                if adaptive { "adaptive" } else if tier_moves { "static, tier moves" } else { "static" }, if stream { ", streams prefill experts" } else { "" });
                gm.aux.push(Aux { g: ga, exp, pre, xdev: 0, adaptive, ev: vec![], tev: None });
            }
            gm.g.bind();
            eprintln!("{msg}");
        }
        if let Some(x) = std::env::var("DSX_ROUTE_BIAS").ok().and_then(|v| v.parse::<f32>().ok()) {
            let mut b = vec![0f32; c.n_layers * c.n_experts];
            for l in 0..c.n_layers {
                for e in 0..c.n_experts {
                    if gm.resident(l, e) {
                        b[l * c.n_experts + e] = x;
                    }
                }
            }
            gm.bonus = Some(gm.g.upload(&b)?);
            eprintln!("route bias {x} toward GPU-resident experts (changes the model's routing)");
        }
        // Wave 19B kernels: loaded after expert placement (cuModuleGetFunction allocates code memory that would shift the
        // placement budget), so DSX_WAVE19B=0, the default and the pre-Wave-19B placement stay identical.
        gm.g.bind();
        for n in ["hc_part_fin19b", "hc_part_fin19b_r2", "combine_post_rows_s", "q6k_gemm_hmma75_m8_r16_obhc"] {
            let kern = gm.g.kernel(n)?;
            if n == "q6k_gemm_hmma75_m8_r16_obhc" {
                let _ = gm.g.set_smem_carveout(kern, 100);
            }
            gm.k.insert(n, kern);
        }
        if gm.verify_tail {
            // verify_route_mask: one block, t <= 8, k <= 8, E <= 512 (it traps otherwise, so refuse here instead)
            anyhow::ensure!(c.n_experts <= 512 && c.top_k <= 8, "DSX_VERIFY_TAIL=1 needs <= 512 experts and top-k <= 8 (this model: {} experts, top-{})", c.n_experts, c.top_k);
            gm.res_mask = Some(gm.g.upload(&gm.res_table())?);
            eprintln!("verify tail pruning on: singleton CPU picks below {} x their row's best, rank >= {} (row 0 exact; changes the verify pass's routing)", gm.verify_tail_thr, gm.verify_tail_min_rk.max(1));
        }
        if gm.cpu_moe.is_some() && std::env::var_os("DSX_SYNC_MOE").is_none() {
            // the CPU worker owns the pool from here on
            gm.cpu_moe = None;
            let xch: &'static crate::handoff::Xch = Box::leak(Box::new(crate::handoff::Xch::new(c.dim)?));
            let on_cpu: Vec<Vec<bool>> = (0..c.n_layers)
                .map(|l| {
                    (0..c.n_experts)
                        .map(|e| !gm.resident(l, e))
                        .collect()
                })
                .collect();
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
            let arena: Option<&'static crate::experts::Arena> = if pl.arena_gb > 0.0 {
                let order: Vec<(usize, usize)> = rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect());
                // the CPU's experts, and those an adaptive store may evict back to it
                let adaptive0 = gm.adapt > 0 && gm.exp0.as_ref().is_some_and(|s| s.is_fast());
                let cpu: Vec<(usize, usize)> = order
                    .into_iter()
                    .filter(|&(l, e)| {
                        on_cpu[l][e] || (adaptive0 && gm.exp0.as_ref().unwrap().has(l, e)) || gm.aux.iter().any(|a| a.adaptive && a.exp.has(l, e))
                    })
                    .collect();
                m.drop_page_cache();
                let t = std::time::Instant::now();
                let (a, rest) = crate::experts::Arena::new(m, &cpu, (pl.arena_gb * 1e9) as usize)?;
                eprintln!("arena: {} experts, {:.1} GB in {:.0} s; {} left in the file", a.len(), a.bytes as f64 / 1e9, t.elapsed().as_secs_f64(), rest.len());
                // If O_DIRECT was unavailable the arena filled through the mmap: evict those pages again now that the
                // arena owns the bytes, before the server starts serving at near-full RAM.
                m.drop_page_cache();
                Some(Box::leak(Box::new(a)))
            } else {
                None
            };
            gm.arena = arena;
            // the IQ1_S experts the CPU computes get a 2-bit shadow copy to compute from (cpu::iq1s_shadow, DSX_IQ1S_REPACK=0 for
            // none): only those no GPU holds now, hottest first. An expert an adaptive store hands back later has none and runs
            // on the arena's IQ1_S bytes, to the same bits.
            if let Some(a) = arena {
                let order: Vec<(usize, usize)> = rank.clone().unwrap_or_else(|| (0..c.n_experts).flat_map(|e| (0..c.n_layers).map(move |l| (l, e))).collect());
                crate::cpu::iq1s_shadow::setup(order.into_iter().filter(|&(l, e)| on_cpu[l][e]).filter_map(|(l, e)| {
                    let x = &m.layers[l].experts[e];
                    a.get(l, e).map(|w| crate::cpu::iq1s_shadow::Src { gu: x.gate.ty, dn: x.down.ty, w })
                }));
            }
            // before the CPU worker starts: it counts picks into the process-wide tier state when there is one
            let tier = tier_on.then(|| crate::tier::Tier::init(c.n_layers, c.n_experts));
            // PCIe streaming of CPU experts (DSX_PCIE_OFFLOAD=0|gpu1|both, default gpu1): the lanes DMA a share of each layer's
            // arena experts to an aux GPU (and the main one) and add their sums to the CPU's. Off allocates nothing; a lane that
            // cannot be built (no aux GPU, no VRAM) leaves the CPU worker as it was.
            let pcie = {
                let cfg = pcie_plan::Config::from_env().map_err(|e| anyhow::anyhow!(e))?;
                let aux0 = gm.aux.first().map(|a| a.g.ordinal);
                let lanes: Vec<i32> = match cfg.mode {
                    pcie_plan::Mode::Off => vec![],
                    pcie_plan::Mode::Gpu1 => aux0.into_iter().collect(),
                    pcie_plan::Mode::Both => aux0.into_iter().chain([gm.g.ordinal]).collect(),
                };
                match (cfg.active(), arena) {
                    (true, Some(a)) if lanes.len() == cfg.mode.lanes() => match pcie_offload::PcieOffload::new(ms, a, cfg, &lanes) {
                        Ok(p) => p.map(std::sync::Arc::new),
                        Err(e) => {
                            eprintln!("pcie offload: off ({e:#})");
                            None
                        }
                    },
                    (true, _) => {
                        eprintln!("pcie offload: off (needs the pinned expert arena and {} streaming GPU(s): {} here)", cfg.mode.lanes(), lanes.len());
                        None
                    }
                    _ => None,
                }
            };
            gm.g.bind();
            gm.worker = Some(crate::handoff::CpuWorker::spawn_with(ms, xch, on_cpu, c.top_k, arena, visits.iter().map(|v| v.0).collect(), pcie));
            // tiering state is per process: only the first model's shape gets it (a second model, e.g. in a bench, runs without)
            let tier_ok = tier.is_some_and(|t| t.claim(c.n_layers, c.n_experts));
            if let (true, Some(tier), Some(path), Some((state, id, name))) = (tier_ok, tier, model_paths.first().cloned(), tier_state.clone()) {
                gm.tier = Some(tier);
                let ne = c.n_experts;
                // where every expert is computed from now: a GPU store, the arena, else the file side
                for l in 0..c.n_layers {
                    for e in 0..ne {
                        let loc = if gm.exp0.as_ref().is_some_and(|s| s.has(l, e)) {
                            crate::tier::LOC_GPU
                        } else if let Some(i) = gm.aux.iter().position(|a| a.exp.has(l, e)) {
                            crate::tier::LOC_GPU + 1 + i as u8
                        } else if arena.is_some_and(|a| a.get(l, e).is_some()) {
                            crate::tier::LOC_ARENA
                        } else {
                            crate::tier::LOC_FILE
                        };
                        tier.set_loc(l, e, loc);
                        tier.set_in_arena(l, e, arena.is_some_and(|a| a.get(l, e).is_some()));
                    }
                }
                // experts swap only within the same quant types
                let mut kinds: HashMap<(crate::gguf::GType, crate::gguf::GType), u32> = HashMap::new();
                let keys: Vec<u32> = (0..c.n_layers * ne)
                    .map(|i| {
                        let x = &m.layers[i / ne].experts[i % ne];
                        let n = kinds.len() as u32;
                        *kinds.entry((x.gate.ty, x.down.ty)).or_insert(n)
                    })
                    .collect();
                tier.set_keys(keys);
                let lens: Vec<[u32; 3]> = (0..c.n_layers)
                    .flat_map(|l| (0..ne).map(move |e| (l, e)))
                    .map(|(l, e)| {
                        let x = &m.layers[l].experts[e];
                        [x.gate.bytes().len() as u32, x.up.bytes().len() as u32, x.down.bytes().len() as u32]
                    })
                    .collect();
                // moves from the CPU need a fixed-set store, exchanges two stores that can swap, arena moves an arena
                if tier_stores.iter().any(|s| s.tier_swaps) || tier_stores.iter().filter(|s| s.swaps).count() >= 2 || arena.is_some() {
                    // pinned slots for the experts on their way to a GPU (the background thread fills them); an exchange
                    // carries two experts
                    let max_raw = lens.iter().map(|l| l.iter().map(|&n| n as usize).sum::<usize>()).max().unwrap_or(0);
                    match crate::gpu::HostBuf::new(crate::tier::PREFETCH_SLOTS * 2 * max_raw) {
                        Ok(b) => {
                            let b: &'static crate::gpu::HostBuf = Box::leak(Box::new(b));
                            tier.set_prefetch(crate::tier::Prefetch::new(b.host_ptr(), 2 * max_raw, crate::tier::PREFETCH_SLOTS));
                            gm.tier_swap = true;
                        }
                        Err(e) => eprintln!("tier: no prefetch buffer ({e}): GPU sets stay as placed"),
                    }
                    gm.g.bind();
                }
                tier.set_stores(tier_stores.clone());
                if gm.exp0.is_some() {
                    gm.tev0 = Some([gm.g.timed_event()?, gm.g.timed_event()?]);
                }
                // before the CPU wait, after it, after each aux GPU's wait
                gm.twait = Some((0..2 + gm.aux.len()).map(|_| gm.g.timed_event()).collect::<Result<Vec<_>>>()?);
                for a in gm.aux.iter_mut() {
                    a.tev = Some([a.g.timed_event()?, a.g.timed_event()?]);
                }
                gm.g.bind();
                let file_side: Vec<(usize, usize)> = (0..c.n_layers * ne).filter(|&i| tier.loc(i) == crate::tier::LOC_FILE).map(|i| (i / ne, i % ne)).collect();
                let fs_bytes: u64 = file_side.iter().map(|&(l, e)| lens[l * ne + e].iter().map(|&n| n as u64).sum::<u64>()).sum();
                // the model's medium, measured: a slow one (HDD, network, SATA) gets an SSD buffer for the file side
                let read = crate::tier::measure_read_mb_s(&path);
                let slow = crate::tier::rotational(&path) == Some(true) || read.is_some_and(|v| v < crate::tier::SLOW_READ_MB_S);
                // copies to another disk only when asked for (DSX_TIER_SSD=1); a slow medium is announced either way
                if slow && fs_bytes > 0 {
                    if crate::tier::opt_in("DSX_TIER_SSD") {
                        crate::tier::attach_ssd(tier, &path, &id, &name, lens, fs_bytes);
                    } else {
                        eprintln!("tier: model on a slow medium; DSX_TIER_SSD=1 would copy up to {:.0} GB of its file side into an SSD buffer on another device",
                                  (fs_bytes.min(crate::tier::SSD_MAX_BYTES)) as f64 / 1e9);
                    }
                }
                let warm = crate::tier::opt_in("DSX_TIER_WARM");
                if warm {
                    eprintln!("tier: page-cache warming on (DSX_TIER_WARM=1): pauses read up to {:.0} GB of the hottest file-side experts",
                              crate::tier::WARM_MAX_BYTES as f64 / 1e9);
                }
                eprintln!("tier: {} experts on the file side ({:.1} GB), model medium {}{}; state {}", file_side.len(), fs_bytes as f64 / 1e9,
                          read.map_or("unmeasured".to_string(), |v| format!("{v:.0} MB/s")), if slow { " (slow)" } else { "" }, state.display());
                let files: Vec<String> = model_paths.iter().map(|p| p.display().to_string()).collect();
                let bg = crate::tier::Background {
                    tier, state, id, files, top_k: c.top_k, saved,
                    model_disk: crate::tier::disk_key(&path), model_read_mb_s: read, slow_media: slow, warm,
                };
                crate::tier::remove_stale_temps(&bg.state);
                let mb: &'static ModelExperts = Box::leak(Box::new(ModelExperts(ms, arena)));
                gm.tier_thread = crate::tier::Tier::spawn(bg, mb);
            }
            // adaptive residency starts from the calibration prior: each expert's expected decayed score (its share of
            // the calibration tokens per layer x 1 / (1 - decay)), so placed experts keep their slots until the live
            // routing disagrees, instead of every slot looking idle at the first token
            if let Some(w) = gm.worker.as_ref() {
                let per_layer: u64 = prior.iter().filter(|x| x.0 == 0).map(|x| x.2).sum::<u64>().max(1) / c.top_k as u64;
                for &(l, e, n) in &prior {
                    let v = n as f32 / per_layer as f32 / (1.0 - crate::handoff::decay());
                    w.score[l * c.n_experts + e].store(v.to_bits(), std::sync::atomic::Ordering::Relaxed);
                }
            }
            gm.xch_dev = xch.buf.dev_ptr(&gm.g)?;
            for a in gm.aux.iter_mut() {
                a.xdev = xch.buf.dev_ptr(&a.g)?;
            }
            gm.g.bind();
            gm.xch = Some(xch);
        }
        if want_tp2 && gm.aux.len() == 1 && gm.worker.is_some() {
            match tp2::Tp2State::new(&gm.g, &gm.aux[0].g, m, max_ctx) {
                Ok(st) => {
                    gm.tp2 = Some(st);
                    // DSX_ASYNC_AUX_ENQUEUE=0: GPU1's token plan is enqueued inline on the main thread, as before (A/B)
                    if !std::env::var("DSX_ASYNC_AUX_ENQUEUE").is_ok_and(|v| v == "0") {
                        // pinned to the helper CPU of the coordinator's core: the coordinator only waits for layer 0's route meanwhile
                        let cpus: Vec<usize> = crate::cpu::pool::topology().aux.last().copied().into_iter().collect();
                        match crate::cpu::pool::Helper::spawn("aux-enqueue", &cpus) {
                            Ok(e) => {
                                gm.aux_enq = Some(e);
                                eprintln!("hybrid dense-TP2: GPU1's token plan is enqueued by the aux-enqueue thread (DSX_ASYNC_AUX_ENQUEUE=0: inline)");
                            }
                            Err(e) => eprintln!("aux-enqueue thread failed to start ({e:#}); GPU1's token plan is enqueued inline"),
                        }
                    }
                }
                Err(e) => eprintln!("hybrid dense-TP2 init failed ({e:#}); continuing without TP2"),
            }
        }
        // a batched decode step hands GPU1's whole step to this thread too (`decode_batch_step`), Dense-TP2 or not
        if gm.aux_enq.is_none() && !gm.aux.is_empty() && gm.worker.is_some() && !std::env::var("DSX_ASYNC_AUX_ENQUEUE").is_ok_and(|v| v == "0") {
            let cpus: Vec<usize> = crate::cpu::pool::topology().aux.last().copied().into_iter().collect();
            match crate::cpu::pool::Helper::spawn("aux-enqueue", &cpus) {
                Ok(e) => gm.aux_enq = Some(e),
                Err(e) => eprintln!("aux-enqueue thread failed to start ({e:#}); a batched step enqueues GPU1's plan inline"),
            }
        }
        if std::env::var_os("DSX_EVPROF").is_some() {
            for _ in 0..c.n_layers * EV_N {
                gm.ev0.push(gm.g.timed_event()?);
            }
            for a in gm.aux.iter_mut() {
                for _ in 0..c.n_layers * 4 {
                    a.ev.push(a.g.timed_event()?);
                }
            }
            gm.g.bind();
            gm.evprof = Some(Default::default());
        }
        // Wave 18E: upload the Engram kv projections to GPU1 and switch decode (and small prefill/verify) onto it if
        // GPU1 has the room; else upload them to the main GPU (its expert cap left their bytes free above).
        if offload_eng {
            // only the non-first Engram projections are offloaded (the first is gather-bound at step start; the later
            // ones are gathered long before the main GPU reaches them); the first stays on the main GPU
            let weights: Vec<Option<(usize, usize, &[u8])>> = c
                .engram_layers
                .iter()
                .enumerate()
                .map(|(eidx, &li)| {
                    if eidx == 0 {
                        return None;
                    }
                    let w = m.layers[li].engram_kv.as_ref().expect("engram_kv checked above");
                    Some((w.rows, w.cols, w.bytes()))
                })
                .collect();
            let shapes: Vec<(usize, usize)> = weights.iter().flatten().map(|&(r, cc, _)| (r, cc)).collect();
            let need = engram_gpu1::EngramGpu1::need_bytes(&shapes) + engram_gpu1::MIN_FREE_BYTES;
            let mut done = false;
            if let Some(a) = gm.aux.first() {
                let g1 = &a.g;
                if g1.arch == 75 && !want_tp2 {
                    let free = g1.mem_info().map(|(f, _)| f).unwrap_or(0);
                    if free >= need {
                        g1.bind();
                        match engram_gpu1::EngramGpu1::new(&gm.g, g1, &weights) {
                            Ok(eg) => {
                                let free_after = g1.mem_info().map(|(f, _)| f).unwrap_or(0);
                                eprintln!(
                                    "engram: kv projections on GPU{} ({} MB, {} MiB free after, {} MiB on GPU{} staging), decode offloaded (DSX_WAVE18E=0: GPU{})",
                                    g1.ordinal,
                                    shapes.iter().map(|&(r, cc)| r * cc).sum::<usize>() / 1_000_000,
                                    free_after >> 20,
                                    engram_gpu1::EngramGpu1::gpu0_extra_bytes(&shapes) >> 20,
                                    gm.g.ordinal,
                                    gm.g.ordinal
                                );
                                gm.eng_gpu1 = Some(eg);
                                gm.g.bind();
                                done = true;
                            }
                            Err(e) => eprintln!("engram: GPU{} upload failed ({e:#}); keeping them on GPU{}", g1.ordinal, gm.g.ordinal),
                        }
                    } else {
                        eprintln!(
                            "engram: GPU{} has {} MiB free, needs {} MiB (weights, scratch and headroom): keeping them on GPU{}",
                            g1.ordinal,
                            free >> 20,
                            need >> 20,
                            gm.g.ordinal
                        );
                    }
                }
            }
            if !done {
                gm.g.bind();
                for (eidx, &li) in c.engram_layers.iter().enumerate() {
                    if eidx == 0 {
                        continue;
                    }
                    let w = m.layers[li].engram_kv.as_ref().expect("engram_kv checked above");
                    gm.layers[li].engram_kv = Some(upload_q8_0(&gm.g, w)?);
                }
            }
        }
        // the loop's extra visits go through the CPU worker's handoff (DSX_SYNC_MOE and HF checkpoints have none)
        anyhow::ensure!(gm.lp.is_none() || gm.worker.is_some(), "--loop needs the CPU expert worker (a GGUF export, DSX_SYNC_MOE unset)");
        Ok(gm)
    }

    /// true when a GPU store (main or aux) holds expert e of layer l
    fn resident(&self, l: usize, e: usize) -> bool {
        self.exp0.as_ref().is_some_and(|s| s.has(l, e)) || self.aux.iter().any(|a| a.exp.has(l, e))
    }

    /// [layer][expert] residency for verify_route_mask: 1 = a GPU store (main or aux) holds it, 0 = the CPU computes it
    fn res_table(&self) -> Vec<u8> {
        let ne = self.m.cfg.n_experts;
        (0..self.m.cfg.n_layers * ne).map(|i| self.resident(i / ne, i % ne) as u8).collect()
    }

    /// Re-upload the residency table after experts changed stores (commit_swaps); a no-op unless DSX_VERIFY_TAIL=1.
    /// An evicted victim stays 1 until its replacement commits (the CPU computes it meanwhile): the stale entry only
    /// spares a pick from pruning, never prunes a GPU-resident one.
    fn sync_res_mask(&self) -> Result<()> {
        if let Some(b) = &self.res_mask {
            self.g.htod_sync(b.ptr, &self.res_table())?;
        }
        Ok(())
    }

    fn tp2_active(&self) -> bool {
        self.tp2.is_some()
            && self.aux.len() == 1
            && self.worker.is_some()
            && !self.skip_experts
            && self.fuse3
            && self.m.cfg.head_dim == 512
            && self.lp.is_none()
            && self.cur_lora.is_none()
    }

    pub(crate) fn mark_tp2_kv_dirty(&mut self) {
        if let Some(tp2) = self.tp2.as_mut() {
            tp2.kv_dirty = true;
        }
    }

    /// T=1 column-range GEMV on GPU0 for Hybrid Dense-TP2: sums columns [0, col_end) with full row stride w.cols.
    fn gemv_col_end(&self, w: &DMat, x: u64, y: u64, col_end: usize) -> Result<()> {
        let (n, k) = (w.rows, w.cols);
        if w.q6.is_some() {
            let ([lo, hi, sc, d], base, _) = w.planes(0);
            let kn = if base == "gemv_q5p" { "gemv_q5g4_1_col" } else { "gemv_q6g4_1_col" };
            return self.g.launch(
                self.k[kn],
                ((n as u32).div_ceil(16), 1, 1),
                128,
                0,
                &[
                    Arg::P(lo), Arg::P(x), Arg::P(y),
                    Arg::I(n as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(n as i32),
                    Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(col_end as i32),
                ],
            );
        }
        if w.ty == GType::Q8_0 && w.q8r {
            let (wp, sp, _) = w.ptrs(0);
            return self.g.launch(
                self.k["gemv_q8r1_col"],
                ((n as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[Arg::P(wp), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::I(col_end as i32), Arg::P(sp)],
            );
        }
        bail!("gemv_col_end unsupported type {:?}", w.ty)
    }

    /// The aux GPUs' part of one pass over all layers (T tokens): per layer each waits for the main GPU's picks, runs
    /// its resident ones and hands its sum back in its own slot. When Hybrid Dense-TP2 is active at T=1, GPU1 also
    /// runs the upper half of attention (q_b, sparse_attn, o_a, o_b) and the upper half of the shared expert.
    /// Inline on the calling thread; `step_inner` hands the same work to the aux-enqueue thread (`aux_start`).
    fn enqueue_aux(&self, t: usize) -> Result<()> {
        self.enqueue_aux_plan(t, false)
    }

    /// `enqueue_aux` for a batched decode step (`decode_batch_step`, rows `t > 1`: the plan may wait on `XREADY`).
    fn enqueue_aux_batch(&self, t: usize) -> Result<()> {
        self.enqueue_aux_plan(t, true)
    }

    fn enqueue_aux_plan(&self, t: usize, batch_decode: bool) -> Result<()> {
        let Some(xch) = self.xch else { return Ok(()) };
        let plan = self.aux_plan_with(t, batch_decode);
        let hp: &[i32] = if plan.use_tp2 { &self.tokp_host.as_slice::<i32>()[..self.m.cfg.window + 2] } else { &[] };
        run_aux_plan(self.m, xch, &self.aux, self.tp2.as_ref(), hp, &plan)
    }

    /// What `run_aux_plan` needs from the model for a pass of `t` tokens, by value: every field the pass then changes
    /// (`pos`, `seq_base`, `tp2.attn_seq`, the layers' `n_comp`) is read here, before the walk moves it.
    fn aux_plan_with(&self, t: usize, batch_decode: bool) -> AuxPlan {
        let c = &self.m.cfg;
        let use_tp2 = t == 1 && self.tp2_active();
        // Precompute per-layer KV/indexer schedule deterministically from self.pos for GPU1's TP2 attention.
        let tp2_plan: Vec<(usize, usize, bool, usize, bool)> = if use_tp2 {
            let pos = self.pos;
            let mut comp_src = self.comp_src;
            let mut topk_k = self.topk_k;
            (0..c.n_layers)
                .map(|li| {
                    let ratio = self.m.layers[li].ratio;
                    let compressed = ratio > 0;
                    let mut have_latent = false;
                    let mut n_comp_rows = 0usize;
                    let is_idx_src = compressed && c.index_sources.contains(&li);
                    let n_comp_dst = self.layers[li].n_comp;
                    if compressed {
                        let compress_len = (pos + 1) / ratio;
                        let is_src = c.kv_sources.contains(&li);
                        if is_src {
                            have_latent = ratio == 1 || (pos + 1) % ratio == 0;
                            comp_src = li;
                        }
                        if is_idx_src {
                            topk_k = if compress_len == 0 { 0 } else { compress_len.min(c.idx_topk) };
                        }
                        n_comp_rows = topk_k;
                    }
                    (comp_src, n_comp_rows, have_latent, n_comp_dst, is_idx_src)
                })
                .collect()
        } else {
            vec![]
        };
        AuxPlan {
            t,
            use_tp2,
            batch_decode,
            pos: self.pos,
            seq_base: self.seq_base,
            attn_seq: self.tp2.as_ref().map_or(0, |s| s.attn_seq),
            tier_sample: self.tier_sample,
            visits: (0..self.n_visits()).map(|vi| self.visit(vi)).collect(),
            tp2_plan,
        }
    }

    /// Dense-TP2, T=1: hand GPU1's token plan to the aux-enqueue thread and return at once. Call after `tokp_host` is
    /// filled (GPU1's DMA reads it when its stream reaches the copy) and after `sync_kv_from_gpu0`; `aux_join` before
    /// anything the plan read moves.
    fn aux_start(&mut self) -> Result<()> {
        self.aux_start_t(1)
    }

    /// `aux_start` for a pass of `t` tokens (a batched decode step: `t` rows, no Dense-TP2, so no host rows for GPU1's DMA).
    fn aux_start_t(&mut self, t: usize) -> Result<()> {
        let xch = self.xch.context("aux enqueue needs the exchange")?;
        // t > 1 is the batched decode step (`aux_start_t(1)` is the single-token aux start)
        let plan = self.aux_plan_with(t, t > 1);
        let hp = &self.tokp_host.as_slice::<i32>()[..self.m.cfg.window + 2];
        let job = AuxJob {
            m: self.m,
            xch,
            aux: &self.aux[..],
            tp2: self.tp2.as_ref().map_or(std::ptr::null(), |s| s as *const _),
            hp: hp.as_ptr(),
            hp_len: hp.len(),
            plan,
        };
        let enq = self.aux_enq.as_mut().context("the aux-enqueue thread is off")?;
        enq.start(move || {
            // The main thread is already enqueuing GPU0's layers, which wait for flags this plan's GPU1 work writes. A plan
            // that fails (or panics) halfway leaves them waiting forever, and so the `g.sync()` that follows the error: the
            // inline path returned its error before GPU0 had any work queued. Abort instead of hanging, as the CPU pool's
            // workers do for the same reason (DSX_ASYNC_AUX_ENQUEUE=0 gets the inline path's plain error back).
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.run())) {
                Ok(Ok(())) => Ok(()),
                Ok(Err(e)) => {
                    eprintln!("fatal: GPU1's token plan failed ({e:#}); GPU0 would wait for it forever (rerun with DSX_ASYNC_AUX_ENQUEUE=0 for a plain error)");
                    std::process::abort()
                }
                Err(_) => {
                    eprintln!("fatal: the aux-enqueue thread panicked while enqueuing GPU1's token plan; GPU0 would wait for it forever");
                    std::process::abort()
                }
            }
        })
        .map_err(|e| anyhow::anyhow!("aux enqueue: {e}"))
    }

    /// Wait for the aux-enqueue thread (a no-op when it is off or idle).
    fn aux_join(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        let Some(e) = self.aux_enq.as_mut() else { return Ok(()) };
        let r = e.join().map_err(|m| anyhow::anyhow!("aux enqueue: {m}"));
        if let Some(p) = self.prof.as_mut() {
            *p.entry("host: aux enqueue join wait").or_default() += t.elapsed().as_secs_f64();
        }
        r
    }

    /// The aux GPUs' token plan when it has to be queued before layer 0: Hybrid Dense-TP2 (GPU1's attention is half of each
    /// layer's) or DSX_AUX_LATE=0. Otherwise it waits for layer 0's attention, which cannot start before the router
    /// publishes. With the aux-enqueue thread this only hands the plan over (`aux_start`).
    fn aux_early(&mut self, aux_pending: &mut bool) -> Result<()> {
        if !*aux_pending || !(self.tp2_active() || std::env::var("DSX_AUX_LATE").is_ok_and(|v| v == "0")) {
            return Ok(());
        }
        if self.tp2_active() {
            let mut tp2 = self.tp2.take().unwrap();
            let r = tp2.sync_kv_from_gpu0(&self.g, &self.aux[0].g, &self.layers, self.m);
            self.tp2 = Some(tp2);
            r?;
        }
        *aux_pending = false;
        if self.aux_enq.is_some() && self.tp2_active() {
            self.aux_start()?;
        } else {
            self.enqueue_aux(1)?;
        }
        self.g.bind();
        Ok(())
    }

    /// Router, shared expert and the main GPU's resident experts here; CPU and aux GPUs through the exchange; no host
    /// sync.
    /// `x` [t][dim] in, `a` [t][dim] out (t <= MAX_BATCH for a batched step, <= MAXT for a verify pass). One decode token (`step`) defers under DSX_DEFER; a verify pass (t
    /// tokens of one stream, `prefill_moe`) stays exact.
    fn moe_fast_t(&mut self, li: usize, x: u64, a: u64, t: usize) -> Result<()> {
        self.moe_fast_rows(li, x, a, t, None)
    }

    /// `moe_fast_t`, and with `rows` (a batched decode step: t rows, each its own stream's token) DSX_DEFER defers per row:
    /// the CPU's low-ranked experts of every row enter that row's residual one layer later, with the post weights of the
    /// layer they belong to (`RowResidual`).
    fn moe_fast_rows(&mut self, li: usize, x: u64, a: u64, t: usize, rows: Option<RowResidual>) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        // the handoff counts visits (with the loop adapter the core layers come once per pass)
        let vi = self.cur_visit;
        let seq = self.seq_base + vi as u32 + 1;
        let lora = self.cur_lora;
        let sampled = self.cur_pass == 0 && self.tier_sample == Some(li);
        let l = &self.layers[li];
        // Wave 15A: a batched step copies this layer's x to the exchange on the par stream, beside the router, and raises
        // XREADY for the aux GPUs before route. The main stream only waits for it just before publish_route, by which time
        // the router GEMV and topk have hidden the copy. Under DSX_DEFER the copy must also wait for the CPU's XACK of the
        // previous layer's x (the exchange holds one x slot), as publish_route always did.
        let x_pub = rows.is_some() && t > 1 && t <= crate::handoff::MAX_BATCH && !self.skip_experts && self.xch.is_some() && wave15a().publish;
        if x_pub {
            let xch = self.xch.unwrap();
            if crate::handoff::defer().is_some() && self.verify_t == 0 && vi > 0 {
                self.flag_wait(self.xch_dev + crate::handoff::XACK as u64, seq - 1)?;
            }
            self.g.par_after_main(self.hc_fork)?;
            let dst = unsafe { (xch.buf.host_ptr() as *mut u8).add(crate::handoff::X) };
            self.g.dtoh_par_ptr(dst, x, t * d * 4)?;
            self.g.write_value_par(self.xch_dev + crate::handoff::XREADY as u64, seq)?;
            self.g.record_par(self.hc_join)?;
        }
        self.ev(li, 1)?;
        self.gemv_t(&l.gate_w, x, self.tmp.ptr, t)?;
        let idx_buf = self.tmp2.ptr; // [t][k] i32 then [t][k] f32 at +ROUTE_WTS_OFF
        // one token: top-k and publish in one launch (router_publish, below)
        let fused = t == 1 && !self.skip_experts && self.pregate.is_none();
        if !fused {
            self.g.launch(self.k["router_topk"], (t as u32, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + ROUTE_WTS_OFF), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
        }
        // DSX_VERIFY_TAIL=1, verify passes only (t <= 8 by verify()'s contract): drop singleton CPU tail picks well below
        // their row's best, in place on the picks, before publish_route and the GPU experts read them. first_row = 1: row 0,
        // the guaranteed token, stays exact. Dropped slots become idx -1 / weight 0 and every consumer of idx_buf must skip
        // idx < 0 while still counting t * k slots.
        if t > 1 && self.verify_t > 0 && self.verify_tail {
            if let Some(res) = &self.res_mask {
                self.g.launch(
                    self.k["verify_route_mask"],
                    (1, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(idx_buf),                                  // int *idx
                        Arg::P(idx_buf + ROUTE_WTS_OFF),                            // float *wts
                        Arg::I(t as i32),                                 // int t
                        Arg::I(c.top_k as i32),                           // int k
                        Arg::I(c.n_experts as i32),                       // int E
                        Arg::F(c.route_scale),                            // float route_scale
                        Arg::P(0),                                        // const int *len_ptr: keep every row
                        Arg::P(res.ptr + (li * c.n_experts) as u64),      // const unsigned char *res: this layer's residency
                        Arg::F(self.verify_tail_thr),                     // float thr
                        Arg::I(self.verify_tail_min_rk),                  // int min_rk
                        Arg::I(1),                                        // int first_row: row 0 never pruned
                        Arg::I(1),                                        // int do_prune
                        Arg::P(0),                                        // int *union_out: not needed
                    ],
                )?;
            }
        }
        if let (Some(pg), 1) = (self.pregate.as_ref(), t) {
            // actual picks of this layer next to the prediction made one layer earlier
            self.g.dtod(pg.ptr + (li * 64 + 32) as u64, idx_buf, c.top_k * 4)?;
            if li + 1 < c.n_layers && std::env::var("DSX_PREGATE").is_ok_and(|v| v == "1") {
                let ln = &self.layers[li + 1];
                let scratch = pg.ptr + (c.n_layers * 64) as u64; // [8] i32 then [8] f32 weights
                self.gemv_t(&ln.gate_w, x, self.tmp.ptr, 1)?;
                self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(ln.gate_bias.ptr), Arg::P(pg.ptr + ((li + 1) * 64) as u64), Arg::P(scratch + 32), Arg::I(c.n_experts as i32), Arg::I(8), Arg::F(c.route_scale), Arg::P(0)])?;
            }
        }
        self.ev(li, 2)?;
        let d0 = self.xch_dev;
        if self.skip_experts {
            // profiling only (DSX_SKIP_EXPERTS=1): the dense half without routed experts (wrong output)
            let l = &self.layers[li];
            let inter = c.inter;
            let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (t * inter * 4) as u64, self.tmp.ptr + (2 * t * inter * 4) as u64);
            self.gemv_t(&l.sh_gate, x, g_ptr, t)?;
            self.gemv_t(&l.sh_up, x, u_ptr, t)?;
            self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
            return self.gemv_t(&l.sh_down, hm, a, t);
        }
        // DSX_DEFER (decode): the CPU may still be reading the previous layer's picks and input; publishing overwrites them.
        // One token, or the rows of a batched step; never a verify pass (its residual is not self.h, and it must stay exact).
        // The CPU worker learns which from the exchange flag, stored before this pass's publish is enqueued.
        let deferred = crate::handoff::defer().is_some() && self.verify_t == 0 && (t == 1 || rows.is_some());
        if let Some(xc) = self.xch {
            xc.set_defer(deferred);
            // a batched decode step (its rows are different streams) may stream CPU experts through the GPUs (`pcie_offload`)
            xc.set_batch(rows.is_some());
        }
        if deferred && vi > 0 && !x_pub {
            self.flag_wait(d0 + crate::handoff::XACK as u64, seq - 1)?;
        }
        if fused {
            self.g.launch(self.k["router_publish"], (1, 1, 1), 1024, 0, &[Arg::P(self.tmp.ptr), Arg::P(self.layers[li].gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + ROUTE_WTS_OFF), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li)), Arg::P(x), Arg::I(d as i32), Arg::P(d0), Arg::I(seq as i32)])?;
        } else {
            if x_pub {
                // wait for the par-stream x copy before raising route (the CPU and the aux GPUs read x after route)
                self.g.wait(self.hc_join, false)?;
            }
            self.g.launch(self.k["publish_route"], (1, 1, 1), 1024, 0, &[Arg::P(idx_buf), Arg::P(idx_buf + ROUTE_WTS_OFF), Arg::I(c.top_k as i32), Arg::P(x), Arg::I(d as i32), Arg::P(d0), Arg::I(seq as i32), Arg::I(t as i32), Arg::I((!x_pub) as i32)])?;
        }
        let fuse_rows = rows.is_some() && wave10_fuse();
        // the CPU's experts: this visit's (or, deferred, the previous visit's; the last visit, and with the loop adapter
        // the anchor and the end of each pass, wait for their own too: the residual there must be complete)
        let nv = self.n_visits();
        let flush = |v: usize| v + 1 == nv || self.lp.as_ref().is_some_and(|g| g.flush(v));
        let last = flush(vi);
        let carried = vi > 0 && !flush(vi - 1);
        // Wave 19B `comb`: the exchange slots this layer's combine reads are staged into device scratch (`scratch.o`,
        // dead after o_b until the next layer's attention) by the copy engine on the two lowest-priority pf streams, each
        // as its producer's flag is raised, while the main stream runs its own experts and the shared expert; the
        // combine then reads device memory (`combine_post_rows_s`) instead of mapped host memory. The slot mask is the
        // host's: no flag has to be waited on here. Only batched fused combines (rows Some, t > 1) and a buffer that
        // holds every active slot take it; everything else keeps the main-stream waits and `combine_post_rows`.
        let mut pf_active = false;
        let mut cpu_mask = 1;
        let mut inj_off = -1i32;
        if wave19b().comb && fuse_rows && t > 1 {
            // the pf events (and streams, on first use) are created here, after model load has placed the experts
            let (pf_fork, pf_join) = {
                let mut f = self.pf_fork;
                if f.is_none() {
                    f = Some(self.g.event()?);
                    self.pf_fork = f;
                }
                let mut j = self.pf_join;
                for e in j.iter_mut() {
                    if e.is_none() {
                        *e = Some(self.g.event()?);
                    }
                }
                self.pf_join = j;
                (f.unwrap(), [j[0].unwrap(), j[1].unwrap()])
            };
            if let (Some(xc), Some(r)) = (self.xch.as_ref(), rows) {
                if deferred {
                    let slot = |v: usize| if v % 2 == 0 { 2 } else { 4 };
                    if carried {
                        let off = if (vi - 1) % 2 == 0 { crate::handoff::y_cpu2(d) } else { crate::handoff::y_cpu3(d) };
                        inj_off = off as i32;
                    }
                    if last {
                        cpu_mask |= slot(vi);
                    }
                }
                let (n_aux, n) = (self.aux.len(), t * d);
                let slots = 1 + ((cpu_mask & 2) != 0) as usize + ((cpu_mask & 4) != 0) as usize + (inj_off >= 0) as usize + n_aux;
                let xch_host = xc.buf.host_ptr() as u64;
                if r.stage != 0 && xch_host != 0 && r.stage_bytes >= slots * n * 4 {
                    pf_active = true;
                    let nb = n * 4;
                    // the attention kernels (scratch.o's last reader) are ahead of this point on the main stream
                    self.g.record(pf_fork, false)?;
                    self.g.pf_wait(0, pf_fork)?;
                    self.g.pf_wait(1, pf_fork)?;
                    // lane 0: the deferred CPU slot (previous visit), then the aux GPUs' slots
                    if inj_off >= 0 {
                        let off = if (vi - 1) % 2 == 0 { crate::handoff::y_cpu2(d) } else { crate::handoff::y_cpu3(d) };
                        self.g.wait_value_pf(0, d0 + crate::handoff::CPUD as u64, seq - 1)?;
                        self.g.copy_htod_pf(0, r.stage + (3 * n * 4) as u64, xch_host + off as u64, nb)?;
                    }
                    for j in 0..n_aux {
                        self.g.wait_value_pf(0, d0 + crate::handoff::aux_flag(j) as u64, seq)?;
                        self.g.copy_htod_pf(0, r.stage + ((4 + j) * n * 4) as u64, xch_host + crate::handoff::aux_y(j, d) as u64, nb)?;
                    }
                    self.g.record_pf(0, pf_join[0])?;
                    // lane 1: the CPU's immediate slot (bit 0) and, on the last visit, its deferred slot (bit 1 or 2)
                    self.g.wait_value_pf(1, d0 + crate::handoff::CPU as u64, seq)?;
                    // the deferred slot's flag is raised only when this step defers (the CPU worker's defer_rank):
                    // without DSX_DEFER (or on a verify pass) CPUD never reaches seq, so waiting on it would hang the lane
                    if last && deferred {
                        self.g.wait_value_pf(1, d0 + crate::handoff::CPUD as u64, seq)?;
                    }
                    self.g.copy_htod_pf(1, r.stage, xch_host + crate::handoff::y_cpu_off(d) as u64, nb)?;
                    if cpu_mask & 2 != 0 {
                        self.g.copy_htod_pf(1, r.stage + (n * 4) as u64, xch_host + crate::handoff::y_cpu2(d) as u64, nb)?;
                    }
                    if cpu_mask & 4 != 0 {
                        self.g.copy_htod_pf(1, r.stage + (2 * n * 4) as u64, xch_host + crate::handoff::y_cpu3(d) as u64, nb)?;
                    }
                    self.g.record_pf(1, pf_join[1])?;
                }
            }
        }
        let timed = if t == 1 && sampled { self.tev0 } else { None };
        if let Some([a, _]) = timed {
            self.g.record(a, false)?;
        }
        match self.exp0.as_ref() {
            Some(s0) if t == 1 => s0.run_device(&self.g, li, idx_buf, idx_buf + ROUTE_WTS_OFF, c.top_k, x, self.out0.ptr)?,
            Some(s0) => s0.run_device_fast(&self.g, li, idx_buf, idx_buf + ROUTE_WTS_OFF, c.top_k, t, x, self.out0.ptr)?,
            None => self.g.memset(self.out0.ptr, t * d * 4)?,
        }
        if let Some([_, b]) = timed {
            self.g.record(b, false)?;
        }
        self.ev(li, 3)?;
        let inter = c.inter;
        let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (t * inter * 4) as u64, self.tmp.ptr + (2 * t * inter * 4) as u64);
        let l = &self.layers[li];
        // the rows of `hm` (swiglu's output) whose f16 copy `actq` holds when the shared expert's down GEMM can take it (`swiglu_act_f16`)
        let mut hm_act: ActRows = None;
        // Hybrid Dense-TP2 (T=1): GPU0 runs shared expert rows 0..inter0; GPU1 runs inter0..inter into y_aux (zero extra sync!)
        if t == 1 && self.tp2_active() {
            let inter0 = self.tp2.as_ref().unwrap().inter0;
            self.gemv_rows(&l.sh_gate, 0, inter0, x, g_ptr)?;
            self.gemv_rows(&l.sh_up, 0, inter0, x, u_ptr)?;
            self.g.launch(self.k["swiglu"], ((inter0 as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter0 as i32), Arg::P(0), Arg::P(hm), Arg::I(inter0 as i32), Arg::F(c.swiglu_limit)])?;
            self.gemv_col_end(&self.layers[li].sh_down, hm, a, inter0)?;
        } else {
            // one token, Q8_0 gate and up on the one-row-per-warp path: both dots and swiglu in one launch (gemv_q8r_gu)
            let gu = |w: &DMat| w.ty == GType::Q8_0 && w.q8r && !w.act_fp8 && w.rows >= 2048;
            if t == 1 && self.fuse2 && self.q8r1 && gu(&l.sh_gate) && gu(&l.sh_up) && lora.is_none() {
                let ((gw, gs, _), (uw, us, _)) = (l.sh_gate.ptrs(0), l.sh_up.ptrs(0));
                self.g.launch(self.k["gemv_q8r_gu"], ((inter as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(gw), Arg::P(gs), Arg::P(uw), Arg::P(us), Arg::P(x), Arg::P(hm), Arg::I(inter as i32), Arg::I(l.sh_gate.cols as i32), Arg::F(c.swiglu_limit)])?;
            } else {
                // a batched step with DSX_WAVE10_FUSE: gate and up read one x, so its f16 copy is made once (the ffn pre-norm launch made it: `x_act`, unless the
                // router's GEMV may have used `actq` since), and swiglu's output feeds the down GEMM's own f16 copy in the same launch (`swiglu_act_f16`)
                let fused10 = fuse_rows && lora.is_none();
                let x_act = rows.and_then(|r| r.x_act).filter(|_| fused10 && !self.gemv_uses_actq(&l.gate_w));
                // DSX_Q6K_PAIR / DSX_Q6K_SWIGLU: gate and up as one launch (and swiglu in it), taking `x_act`'s f16 copy when there is one
                let paired = if lora.is_some() { None } else { self.gemv_q6k_gate_up(&l.sh_gate, &l.sh_up, &l.sh_down, x, [g_ptr, u_ptr, hm], t, rows.is_some(), c.swiglu_limit, x_act, fused10)? };
                if let Some(act) = paired {
                    hm_act = act;
                } else {
                    if fused10 {
                        let g_act = self.gemv_t_b_act(&l.sh_gate, x, g_ptr, t, x_act)?;
                        self.gemv_t_b_act(&l.sh_up, x, u_ptr, t, g_act)?;
                    } else {
                        self.gemv_t_step(&l.sh_gate, x, g_ptr, t, rows.is_some())?;
                        self.gemv_t_step(&l.sh_up, x, u_ptr, t, rows.is_some())?;
                        if let Some(lo) = &lora {
                            self.lora_add(&lo.w1, x, d, false, g_ptr, inter, t, looped::Z_W1, lo.scale)?;
                            self.lora_add(&lo.w3, x, d, false, u_ptr, inter, t, looped::Z_W3, lo.scale)?;
                        }
                    }
                    if fused10 && self.q6k_fusable(&l.sh_down, t) && l.sh_down.cols == inter && inter % 8 == 0 {
                        self.swiglu_act_launch(g_ptr, u_ptr, inter, hm, self.actq.ptr, t, c.swiglu_limit)?;
                        hm_act = Some((hm, inter, t));
                    } else {
                        self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
                    }
                }
            }
            if hm_act.is_some() {
                self.gemv_t_b_act(&self.layers[li].sh_down, hm, a, t, hm_act)?;
            } else {
                self.gemv_t_step(&self.layers[li].sh_down, hm, a, t, rows.is_some())?;
            }
            if let Some(lo) = &lora {
                self.lora_add(&lo.w2, hm, inter, false, a, d, t, looped::Z_W2, lo.scale)?;
            }
        }
        self.ev(li, 4)?;
        // tiering: in the sampled layer, time the main GPU's waits for the CPU's experts and then the aux GPUs'
        let waits = if t == 1 && sampled { self.twait.clone() } else { None };
        if let Some(w) = &waits {
            self.g.record(w[0], false)?;
        }
        // one token, deferred: the injection and the 16-byte post-weights copy go into the combine launch (combine_post)
        let fuse = deferred && rows.is_none() && self.combine_fused;
        if !pf_active {
            self.flag_wait(d0 + crate::handoff::CPU as u64, seq)?;
            if deferred {
                // deferred slots: even visits bit 1, odd visits bit 2
                let slot = |v: usize| if v % 2 == 0 { 2 } else { 4 };
                // deferred experts enter the residual with their own layer's output weights (adding them to the next layer's
                // expert output instead mixes them with the wrong weights: KL 0.395 vs 0.383 at DSX_DEFER=3)
                let inject = true;
                if inject && rows.is_none() {
                    // this layer's output weights (mix_f, from the par stream), for its own deferred experts next layer. (A
                    // batched step computes its mixes on the main stream and alternates their buffers by layer, so the post
                    // weights of the previous layer are still in `rows.prev_mix`.)
                    self.hc_join_main()?;
                    if !fuse {
                        self.g.dtod(self.dpost.ptr + ((vi % 2) * 16) as u64, self.mix_f.ptr + 16, 16)?;
                    }
                }
                if carried {
                    self.flag_wait(d0 + crate::handoff::CPUD as u64, seq - 1)?;
                    if inject {
                        let off = if (vi - 1) % 2 == 0 { crate::handoff::y_cpu2(d) } else { crate::handoff::y_cpu3(d) };
                        if let Some(r) = rows {
                            // every row's deferred sum into its own [hc][dim] residual with its own previous-layer post weights
                            // (mixes are [t][24] f32, post at +4): one launch, grid (ceil(dim / 256), t), per row hc_add_post's
                            // arithmetic (it was t launches per layer, up to 8 x 40 per step)
                            debug_assert_eq!(c.hc, 4, "hc_add_post_rows, like hc_add_post, is written for 4 streams");
                            if fuse_rows {
                                // `combine_post_rows` below adds it to every row's residual, right before the closing hc_post (DSX_WAVE10_FUSE)
                                inj_off = off as i32;
                            } else {
                                let (y, post) = (d0 + off as u64, r.prev_mix + 16);
                                self.g.launch(self.k["hc_add_post_rows"], ((d as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(r.h), Arg::P(y), Arg::P(post), Arg::I(d as i32)])?;
                            }
                        } else if fuse {
                            inj_off = off as i32;
                        } else {
                            self.hc_join_main()?;
                            self.g.launch(self.k["hc_add_post"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(d0 + off as u64), Arg::P(self.dpost.ptr + (((vi - 1) % 2) * 16) as u64), Arg::I(d as i32)])?;
                        }
                    } else {
                        cpu_mask |= slot(vi - 1);
                    }
                }
                if last {
                    self.flag_wait(d0 + crate::handoff::CPUD as u64, seq)?;
                    cpu_mask |= slot(vi);
                }
            }
        }
        self.ev(li, 5)?;
        if let Some(w) = &waits {
            self.g.record(w[1], false)?;
        }
        if !pf_active {
            for i in 0..self.aux.len() {
                self.flag_wait(d0 + crate::handoff::aux_flag(i) as u64, seq)?;
                if let Some(w) = &waits {
                    self.g.record(w[2 + i], false)?;
                }
            }
        }
        self.ev(li, 6)?;
        if fuse {
            let prev = self.dpost.ptr + (((vi + 1) % 2) * 16) as u64; // (vi - 1) % 2, used only when carried
            self.g.launch(
                self.k["combine_post"],
                ((d as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(cpu_mask), Arg::I(self.aux.len() as i32), Arg::I(crate::handoff::y_cpu2(d) as i32), Arg::I(crate::handoff::y_cpu3(d) as i32), Arg::P(self.h.ptr), Arg::I(inj_off), Arg::P(prev), Arg::P(self.dpost.ptr + ((vi % 2) * 16) as u64), Arg::P(self.mix_f.ptr), Arg::I(self.fuse4 as i32)],
            )?;
            // the layer's closing hc_post ran inside combine_post
            self.post_ffn_done = self.fuse4;
        } else if let (true, Some(r)) = (fuse_rows, rows) {
            // a batched step: combine_experts, the deferred experts' injection and the layer's closing hc_post in one launch (DSX_WAVE10_FUSE)
            let (n_aux, c2, c3) = (self.aux.len(), crate::handoff::y_cpu2(d), crate::handoff::y_cpu3(d));
            if pf_active {
                // Wave 19B `comb`: the staged device slots (pf_join is recorded after both lanes' copies)
                self.g.wait(self.pf_join[0].expect("pf_join[0] set when pf_active"), false)?;
                self.g.wait(self.pf_join[1].expect("pf_join[1] set when pf_active"), false)?;
                self.g.launch(
                    self.k["combine_post_rows_s"],
                    ((d as u32).div_ceil(256), t as u32, 1),
                    256,
                    0,
                    &[Arg::P(r.stage), Arg::P(a), Arg::P(self.out0.ptr), Arg::I(d as i32), Arg::I(cpu_mask), Arg::I(n_aux as i32), Arg::I(inj_off), Arg::P(r.h), Arg::P(r.prev_mix + 16), Arg::P(r.mix)],
                )?;
            } else {
                let args = [Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(cpu_mask), Arg::I(n_aux as i32), Arg::I(c2 as i32), Arg::I(c3 as i32), Arg::P(r.h), Arg::I(inj_off), Arg::P(r.prev_mix + 16), Arg::P(r.mix)];
                if wave16a().comb && combine_post_rows16a_fits(d, a, self.out0.ptr, d0, r.h, n_aux, c2, c3, inj_off) {
                    // Wave 16A `comb`: four elements a thread, float4 (volatile for the exchange slots) loads of every array
                    self.g.launch(self.k["combine_post_rows16a"], (((d / 4) as u32).div_ceil(COMBINE16A_BLOCK), t as u32, 1), COMBINE16A_BLOCK, 0, &args)?;
                } else {
                    self.g.launch(self.k["combine_post_rows"], ((d as u32).div_ceil(256), t as u32, 1), 256, 0, &args)?;
                }
            }
            self.post_ffn_done = true;
        } else {
            self.g.launch(self.k["combine_experts"], (((t * d) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(a), Arg::P(self.out0.ptr), Arg::P(d0), Arg::I(d as i32), Arg::I(cpu_mask), Arg::I(self.aux.len() as i32), Arg::I(t as i32), Arg::I(crate::handoff::y_cpu2(d) as i32), Arg::I(crate::handoff::y_cpu3(d) as i32)])?;
        }
        self.ev(li, 7)
    }

    /// Splits of `rows` attention rows (window + compressed) for the small-T attention. sparse_attn_tile75's preferred launch
    /// is 16-row splits: one pass per block, twice the blocks of sparse_attn_tile's 32-row splits (turing_custom.cuh). With
    /// Dense-TP2 on, GPU1's half of the heads (tp2.rs) runs 32-row splits, and this half must partition alike for TP2 to stay
    /// bit-identical to one GPU, so tile75 keeps 32 rows there. Every launch of this attention on the main GPU takes its
    /// split count from here (sparse_attn_small, the fused decode paths, batch.rs), so a batch row and a single-token step
    /// run the same partition.
    /// DSX_ATTN_TILE16=0 keeps 32-row splits everywhere (the A/B switch for this change: the kernel's own test covers 16-row
    /// splits, the end-to-end decode time has not been measured).
    pub(crate) fn attn_splits(&self, hd: usize, rows: usize) -> Result<usize> {
        static TILE16: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let tile16 = *TILE16.get_or_init(|| std::env::var("DSX_ATTN_TILE16").map_or(true, |v| v != "0"));
        let tile = if tile16 && self.attn_tile75 && hd == 512 && self.tp2.is_none() { 16 } else { 32 };
        let s = rows.div_ceil(tile);
        anyhow::ensure!(s <= ATTN_SPLITS_MAIN, "attention over {rows} rows: more than {ATTN_SPLITS_MAIN} splits");
        Ok(s)
    }

    /// attention for t <= 8 queries (sparse_attn's contract): split-K partials, then the merge with the sink.
    /// DSX_OLD_ATTN=1 runs the serial single-kernel version.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sparse_attn_small(&self, t: usize, q: u64, win: u64, win_idx: u64, w: usize, comp: u64, comp_idx: u64, k: usize, sinks: u64, o: u64) -> Result<()> {
        let c = &self.m.cfg;
        let (nh, hd) = (c.n_heads, c.head_dim);
        let scale = 1.0 / (hd as f32).sqrt();
        if std::env::var_os("DSX_OLD_ATTN").is_some() {
            return self.g.launch(self.k["sparse_attn"], (t as u32, (nh / 8) as u32, 1), 256, 0, &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)]);
        }
        let s = self.attn_splits(hd, w + k)?;
        let tile_k = if self.attn_tile75 && hd == 512 { "sparse_attn_tile75" } else { "sparse_attn_tile" };
        self.g.launch(self.k[tile_k], (t as u32, (nh / 16) as u32, s as u32), 256, 0, &[Arg::P(q), Arg::P(win), Arg::P(win_idx), Arg::I(w as i32), Arg::P(comp), Arg::P(comp_idx), Arg::I(k as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)])?;
        self.g.launch(self.k["sparse_attn_merge"], (t as u32, nh as u32, 1), 256, 0, &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(sinks), Arg::P(o), Arg::I(nh as i32), Arg::I(hd as i32)])
    }

    /// DSX_WAVE18D: the replacements `adapt_step` may start now. Between the base `adapt` and the ramp budget, scaled by
    /// the fraction of picks the CPU answered since the previous call: `high` and above gets the ramp budget (the
    /// placement is still cold), `low` and below the base budget (steady state); linear in between.
    fn adapt_budget(&mut self) -> usize {
        let (top, lo, hi) = self.adapt_ramp;
        let base = self.adapt;
        if top <= base {
            return base;
        }
        let Some(w) = self.worker.as_ref() else { return base };
        let (tp, cp, up) = (
            w.picks[0].load(std::sync::atomic::Ordering::Relaxed),
            w.picks[1].load(std::sync::atomic::Ordering::Relaxed),
            w.unique.load(std::sync::atomic::Ordering::Relaxed),
        );
        let (pt, pc, pu) = std::mem::replace(&mut self.adapt_prev, (tp, cp, up));
        if tp <= pt {
            return base;
        }
        let frac = cp.saturating_sub(pc) as f64 / (tp - pt) as f64;
        // same-routing workloads (every stream on the same tokens): few distinct CPU experts per pick, budget stays base
        if frac <= lo || cp.saturating_sub(pc) > 4 * up.saturating_sub(pu) {
            base
        } else if frac >= hi {
            top
        } else {
            base + ((top - base) as f64 * (frac - lo) / (hi - lo)).round() as usize
        }
    }

    /// Between tokens, on every adaptive store (the main GPU's, fast-linked aux GPUs'): make finished replacements
    /// resident, then start up to `adapt` more per store: non-resident experts with the highest decayed usage take the
    /// slot of the coldest same-typed resident across the stores with room.
    /// The GPUs and the CPU worker are idle here (step downloaded the logits). An expert is computed by exactly one
    /// side in every token: the CPU stops at commit, starts again at eviction.
    /// Runs after the token's last launch and before its sync, while GPU0 still computes the last layer and the head:
    /// picks replacements and starts them (their copies wait for the token on the side stream); the victims' on_cpu flags
    /// go to `adapt_flags` for after the sync. Finished replacements are committed after the sync (`adapt_commit`).
    fn adapt_step(&mut self) -> Result<()> {
        let ne = self.m.cfg.n_experts;
        let budget = self.adapt_budget();
        let (Some(w), Some(arena)) = (self.worker.as_ref(), self.arena) else { return Ok(()) };
        // replacements in flight on any store, tiering's included
        let pending: std::collections::HashSet<(usize, usize)> =
            self.exp0.iter().flat_map(|s| s.pending()).chain(self.aux.iter().flat_map(|a| a.exp.pending())).collect();
        let tier = self.tier;
        let flags = &mut self.adapt_flags;
        let mut stores: Vec<(&Gpu, &mut crate::experts::GpuExperts)> =
            self.exp0.as_mut().map(|s| (&self.g, s)).into_iter().chain(self.aux.iter_mut().filter(|a| a.adaptive).map(|a| (&a.g, &mut a.exp))).collect();
        // at most `adapt` new replacements per token (the stages hold two tokens' worth; DSX_WAVE18D: the ramp budget)
        let room: usize = stores.iter().map(|(_, s)| s.swap_room()).sum::<usize>().min(budget);
        if room == 0 {
            return Ok(());
        }
        let sc = |l: usize, e: usize| f32::from_bits(w.score[l * ne + e].load(std::sync::atomic::Ordering::Relaxed));
        // only the `room * 4` hottest candidates and, per store and quant type, the `room` coldest residents are ever looked at (the loop below starts
        // at most `room` replacements): DSX_ADAPT_SELECT keeps just those as the experts stream by, in place of sorting every eligible candidate and
        // every resident each token (measured on the rig with DSX_BATCH_PROF=1: the `after_pass` of a B = 8 step falls from 1.40 to 0.55 ms, 1.41 to 0.61 ms at
        // B = 4). Same sets, except that equal scores break by first seen where the unstable sort left them in no defined order.
        let select = adapt_select();
        let mut cand: Vec<(f32, usize, usize)> = Vec::new();
        if select {
            let k = room * 4;
            for i in 0..w.score.len() {
                let (l, e) = (i / ne, i % ne);
                let v = sc(l, e);
                // the cheap tests first; a score no hotter than the coldest kept cannot enter
                if !(v >= 1.0) || !w.on_cpu[i].load(std::sync::atomic::Ordering::Relaxed) || (cand.len() == k && v.total_cmp(&cand[k - 1].0) != std::cmp::Ordering::Greater) {
                    continue;
                }
                if !pending.contains(&(l, e)) && arena.get(l, e).is_some() {
                    keep_best(&mut cand, k, (v, l, e), |a, b| b.0.total_cmp(&a.0));
                }
            }
        } else {
            cand = (0..w.score.len())
                .filter_map(|i| {
                    let (l, e) = (i / ne, i % ne);
                    let v = sc(l, e);
                    (v >= 1.0 && w.on_cpu[i].load(std::sync::atomic::Ordering::Relaxed) && !pending.contains(&(l, e)) && arena.get(l, e).is_some()).then_some((v, l, e))
                })
                .collect();
            cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
            cand.truncate(room * 4);
        }
        // per store: residents by quant types, coldest last (popped first)
        type Victims = std::collections::HashMap<(crate::gguf::GType, crate::gguf::GType), Vec<(f32, usize, usize)>>;
        let mut victims: Vec<Victims> = stores
            .iter()
            .map(|(_, s)| {
                let mut v: Victims = Default::default();
                if select {
                    // a handful of quant types: a linear scan of their lists is cheaper than hashing the pair of every resident
                    let mut lists: Vec<((crate::gguf::GType, crate::gguf::GType), Vec<(f32, usize, usize)>)> = Vec::new();
                    for ((vl, ve), key) in s.residents_typed() {
                        let score = sc(vl, ve);
                        let at = match lists.iter().position(|(k, _)| *k == key) {
                            Some(at) => at,
                            None => {
                                lists.push((key, Vec::new()));
                                lists.len() - 1
                            }
                        };
                        let list = &mut lists[at].1;
                        // the list is coldest first: a resident not colder than its hottest (once `room` are kept) cannot enter
                        if list.len() == room && score.total_cmp(&list[room - 1].0) != std::cmp::Ordering::Less {
                            continue;
                        }
                        // an expert tiering exchanged in to take work off a late GPU stays while it rests
                        if tier.is_some_and(|t| t.rests(vl, ve)) {
                            continue;
                        }
                        keep_best(list, room, (score, vl, ve), |a, b| a.0.total_cmp(&b.0));
                    }
                    for (key, mut list) in lists {
                        list.reverse(); // coldest last
                        v.insert(key, list);
                    }
                    return v;
                }
                for (vl, ve) in s.residents() {
                    // an expert tiering exchanged in to take work off a late GPU stays while it rests
                    if tier.is_some_and(|t| t.rests(vl, ve)) {
                        continue;
                    }
                    v.entry(s.types(vl, ve).unwrap()).or_default().push((sc(vl, ve), vl, ve));
                }
                for x in v.values_mut() {
                    x.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
                }
                v
            })
            .collect();
        let mut started = 0;
        for &(v, l, e) in cand.iter() {
            if started == room {
                break;
            }
            let x = &self.m.layers[l].experts[e];
            let key = (x.gate.ty, x.down.ty);
            let best = (0..stores.len())
                .filter(|&i| stores[i].1.swap_room() > 0)
                .filter_map(|i| victims[i].get(&key).and_then(|list| list.last()).map(|&(vs, _, _)| (vs, i)))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((vs, i)) = best else { continue };
            if vs >= v * 0.5 {
                continue; // hysteresis: replace only clearly colder residents
            }
            let (_, vl, ve) = victims[i].get_mut(&key).unwrap().pop().unwrap();
            let raw = arena.get(l, e).unwrap();
            let (g, s) = &mut stores[i];
            if !s.begin_swap(g, (vl, ve), (l, e), raw)? {
                break;
            }
            flags.push((vl * ne + ve, true));
            if let Some(t) = tier {
                t.set_loc(vl, ve, if arena.get(vl, ve).is_some() { crate::tier::LOC_ARENA } else { crate::tier::LOC_FILE });
            }
            started += 1;
            self.adapt_swaps += 1;
            if let Some(t) = tier {
                t.note_adaptive_swap();
            }
        }
        Ok(())
    }

    /// After a token's sync: make finished replacements resident (table writes precede the next token's kernels)
    fn adapt_commit(&mut self) -> Result<()> {
        self.commit_swaps(false)
    }

    /// Before a multi-token pass (prefill, verify, eval): finish and commit every in-flight replacement.
    pub(crate) fn adapt_flush(&mut self) -> Result<()> {
        self.commit_swaps(true)
    }

    /// Commit finished replacements on every store that swaps (adaptive ones, and fixed sets taking tiering's moves):
    /// the CPU stops computing the new experts, tiering learns their store and frees their prefetch slots.
    fn commit_swaps(&mut self, all: bool) -> Result<()> {
        let ne = self.m.cfg.n_experts;
        let Some(w) = self.worker.as_ref() else { return Ok(()) };
        let tier = self.tier;
        let mut done: Vec<(usize, usize, usize)> = vec![];
        if let Some(s) = self.exp0.as_mut() {
            for (l, e) in s.commit_ready(&self.g, all)? {
                done.push((0, l, e));
            }
        }
        for (i, a) in self.aux.iter_mut().enumerate() {
            for (l, e) in a.exp.commit_ready(&a.g, all)? {
                done.push((i + 1, l, e));
            }
        }
        let swapped = !done.is_empty();
        for (st, l, e) in done {
            w.on_cpu[l * ne + e].store(false, std::sync::atomic::Ordering::Relaxed);
            if let Some(t) = tier {
                t.set_loc(l, e, crate::tier::LOC_GPU + st as u8);
                if let Some(k) = self.tier_moves.iter().position(|m| m.0 == (l, e)) {
                    let (_, slot) = self.tier_moves.swap_remove(k);
                    // an exchange has two copies in flight: the slot is free once both landed
                    if !self.tier_moves.iter().any(|m| m.1 == slot) {
                        if let Some(pf) = t.prefetch() {
                            pf.release(slot);
                        }
                    }
                }
            }
        }
        if swapped {
            self.sync_res_mask()?;
        }
        self.g.bind();
        Ok(())
    }

    /// Between tokens (and, with `idle`, in a pause): start at most one of tiering's planned moves, checked against the
    /// current state (a stale plan is dropped). GPU moves use the protocol of adapt_step: a victim leaves its store's
    /// table now and the CPU computes it from the next token on; the new expert enters a table only at commit, after its
    /// copy completed.
    /// * A move from the CPU: the new expert (on no GPU) replaces a colder resident of a fixed-set store.
    /// * An exchange: the new expert leaves a late GPU for an early one, whose colder victim takes its slot there. Both
    ///   leave their tables before either copy starts, so no expert is ever resident on two GPUs; until their copies
    ///   land, the CPU computes both.
    /// * A move into the arena (pauses only): a hot expert of the file side takes a cold one's place in the arena.
    fn tier_step(&mut self, idle: bool) -> Result<bool> {
        let (Some(t), Some(w)) = (self.tier, self.worker.as_ref()) else { return Ok(false) };
        if self.tier_off {
            return Ok(false);
        }
        let Some(pf) = t.prefetch() else { return Ok(false) };
        let Some((slot, mv)) = pf.take(idle) else { return Ok(false) };
        let m = self.m;
        let ne = m.cfg.n_experts;
        let ((l, e), (vl, ve)) = (mv.new, mv.victim);
        let (x, v) = (&m.layers[l].experts[e], &m.layers[vl].experts[ve]);
        let types = (x.gate.ty, x.down.ty);
        let fits = |raw: [&[u8]; 3], x: &crate::model::Expert| raw[0].len() == x.gate.bytes().len() && raw[1].len() == x.up.bytes().len() && raw[2].len() == x.down.bytes().len();
        let busy = self.exp0.iter().flat_map(|s| s.pending()).chain(self.aux.iter().flat_map(|a| a.exp.pending())).any(|p| p == (l, e) || p == (vl, ve));
        let on_cpu = |l: usize, e: usize| w.on_cpu[l * ne + e].load(std::sync::atomic::Ordering::Relaxed);
        let side = |(l, e): (usize, usize)| if self.arena.is_some_and(|a| a.get(l, e).is_some()) { crate::tier::LOC_ARENA } else { crate::tier::LOC_FILE };
        let (loc_new, loc_victim) = (side((l, e)), side((vl, ve)));
        if mv.store == crate::tier::TO_ARENA {
            // the new expert has no arena copy and is the CPU's or a GPU resident; the victim's copy is either read by the CPU (it computes the
            // victim) or by nobody (the victim is resident on a fixed-set store; an adaptive store's residents keep theirs).
            // Nothing is in a copy, and once the streams are done nothing reads the arena in a pause.
            let victim_ok = (on_cpu(vl, ve) && !self.resident(vl, ve))
                || (self.exp0.as_ref().is_some_and(|s| s.has(vl, ve)) && self.adapt == 0)
                || self.aux.iter().any(|a| !a.adaptive && a.exp.has(vl, ve));
            // (a GPU resident gets a copy before an exchange takes it into an adaptive store)
            let ok = idle && !busy && (on_cpu(l, e) || self.resident(l, e)) && loc_new == crate::tier::LOC_FILE && victim_ok
                && self.arena.is_some_and(|a| a.get(vl, ve).is_some());
            let mut done = false;
            if let (true, Some(arena), Some(raw)) = (ok, self.arena, pf.parts(slot)) {
                if fits(raw, x) {
                    self.g.sync()?;
                    self.g.side_sync()?;
                    for a in &self.aux {
                        a.g.sync()?;
                        a.g.side_sync()?;
                    }
                    // the victim's slot holds the new expert's bytes from here on, so the victim's 2-bit shadow
                    // (cpu::iq1s_shadow) is of other weights: forget it while the CPU worker is idle (this pause)
                    let victim_gate = arena.get(vl, ve).map(|p| p[0]);
                    done = arena.replace((vl, ve), (l, e), raw);
                    if let (true, Some(g)) = (done, victim_gate) {
                        crate::cpu::iq1s_shadow::forget(g);
                    }
                }
            }
            if done {
                if t.loc(l * ne + e) == crate::tier::LOC_FILE {
                    t.set_loc(l, e, crate::tier::LOC_ARENA);
                }
                t.set_in_arena(l, e, true);
                t.set_in_arena(vl, ve, false);
                if t.loc(vl * ne + ve) == crate::tier::LOC_ARENA {
                    t.set_loc(vl, ve, crate::tier::LOC_FILE);
                }
                t.note_done(&mv);
                self.tier_swaps += 1;
            }
            pf.release(slot);
            self.g.bind();
            return Ok(done);
        }
        // every store by its tiering index: the main GPU's, then the aux GPUs'
        let new_on_gpu = self.resident(l, e);
        let adapt0 = self.adapt;
        let mut stores: Vec<Option<(&Gpu, &mut crate::experts::GpuExperts, bool)>> =
            std::iter::once(self.exp0.as_mut().map(|s| (&self.g, s, adapt0 > 0))).chain(self.aux.iter_mut().map(|a| Some((&a.g, &mut a.exp, a.adaptive)))).collect();
        let mut started = false;
        match mv.from {
            None => {
                if let (true, Some(Some((g, s, adaptive))), Some(raw)) = (!busy && !new_on_gpu && on_cpu(l, e), stores.get_mut(mv.store), pf.parts(slot)) {
                    // the victim is the CPU's from the next token on: with an arena it has its copy there
                    let copy = self.arena.is_none() || loc_victim == crate::tier::LOC_ARENA;
                    if copy && !*adaptive && s.has(vl, ve) && s.swap_room() > 0 && s.types(vl, ve) == Some(types) && fits(raw, x) {
                        let r = s.begin_swap(g, (vl, ve), (l, e), raw);
                        // whatever happened, a victim that left the table is the CPU's (an error may come after it left)
                        if !s.has(vl, ve) {
                            self.adapt_flags.push((vl * ne + ve, true));
                            t.set_loc(vl, ve, loc_victim);
                        }
                        if s.is_pending(l, e) {
                            self.tier_moves.push(((l, e), slot));
                        }
                        match r {
                            Ok(v) => started = v,
                            Err(err) => {
                                if !s.is_pending(l, e) {
                                    pf.release(slot);
                                }
                                self.g.bind();
                                return Err(err.context("tier: move from the CPU"));
                            }
                        }
                    }
                }
            }
            Some(src) if src != mv.store && src.max(mv.store) < stores.len() => {
                let (lo, hi) = stores.split_at_mut(src.max(mv.store));
                let (a, b) = (&mut lo[src.min(mv.store)], &mut hi[0]);
                let (from, to) = if src < mv.store { (a, b) } else { (b, a) };
                if let (false, Some((gf, sf, af)), Some((gt, st, at)), Some(raw), Some(vraw)) = (busy, from.as_mut(), to.as_mut(), pf.parts(slot), pf.victim_parts(slot)) {
                    // an adaptive store keeps an arena copy of each resident: whoever enters one must have it
                    let copies = (!*at || loc_new == crate::tier::LOC_ARENA) && (!*af || loc_victim == crate::tier::LOC_ARENA);
                    let ready = copies && sf.has(l, e) && st.has(vl, ve) && sf.swap_room() > 0 && st.swap_room() > 0
                        && sf.types(l, e) == Some(types) && st.types(vl, ve) == Some(types) && fits(raw, x) && fits(vraw, v);
                    if ready {
                        // both checks passed on this thread, so the second begin_swap is not refused; it can still fail
                        // on a CUDA error, after either half took its victim out of the table
                        let r1 = st.begin_swap(gt, (vl, ve), (l, e), raw);
                        let r2 = if matches!(r1, Ok(true)) { Some(sf.begin_swap(gf, (l, e), (vl, ve), vraw)) } else { None };
                        let whole = matches!(r2, Some(Ok(true)));
                        // half an exchange: the copy into `to` must not land while (l, e) is still resident in `from`
                        // (two GPUs would compute it); it is dropped and its slot stays unused until the next start
                        let mut cancel_err = None;
                        if !whole && sf.has(l, e) && st.is_pending(l, e) {
                            if let Err(err) = st.cancel_swap(gt, (l, e)) {
                                cancel_err = Some(err);
                            }
                        }
                        // every expert that left a table and is not in flight into the other store is the CPU's
                        // (an in-flight one is computed by the CPU until its commit too)
                        if !st.has(vl, ve) {
                            self.adapt_flags.push((vl * ne + ve, true));
                            t.set_loc(vl, ve, loc_victim);
                        }
                        if !sf.has(l, e) {
                            self.adapt_flags.push((l * ne + e, true));
                            t.set_loc(l, e, loc_new);
                        }
                        if st.is_pending(l, e) {
                            self.tier_moves.push(((l, e), slot));
                        }
                        if sf.is_pending(vl, ve) {
                            self.tier_moves.push(((vl, ve), slot));
                        }
                        let err = match (r1, r2) {
                            (Err(e), _) | (_, Some(Err(e))) => Some(e),
                            (_, Some(Ok(false))) => Some(anyhow::anyhow!("the second half was refused")),
                            _ => None,
                        };
                        if let Some(err) = cancel_err.or(err) {
                            if !self.tier_moves.iter().any(|m| m.1 == slot) {
                                pf.release(slot);
                            }
                            self.g.bind();
                            return Err(err.context(format!("tier: exchange of ({l}, {e}) and ({vl}, {ve})")));
                        }
                        started = whole;
                    }
                }
            }
            Some(_) => {}
        }
        if started {
            t.note_done(&mv);
            self.tier_swaps += 1;
        } else {
            pf.release(slot);
        }
        self.g.bind();
        Ok(started)
    }

    /// `tier_step` for callers that must go on: tiering never fails a user's request. An error is logged and stops
    /// tiering's run-time moves for this run (copies already in flight still commit); the CPU flags it set stay valid.
    fn tier_step_logged(&mut self, idle: bool) -> bool {
        match self.tier_step(idle) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("tier: run-time moves off for this run: {e:#}");
                self.tier_off = true;
                self.g.bind();
                false
            }
        }
    }

    /// While the server is idle (a pause of tier::IDLE_MS): one slice of tiering's moves on the engine thread. Commits
    /// finished copies and starts the next prefetched move (at most one in flight per store) or does one arena move; no
    /// token runs, so a victim's CPU flag is set at once. Returns true while moves remain (the caller comes back at once).
    pub fn tier_idle(&mut self) -> Result<bool> {
        let Some(t) = self.tier else { return Ok(false) };
        if !self.tier_swap || !t.is_idle() {
            return Ok(false);
        }
        self.commit_swaps(false)?;
        let started = self.tier_step_logged(true);
        if let Some(w) = self.worker.as_ref() {
            for (i, v) in self.adapt_flags.drain(..) {
                w.on_cpu[i].store(v, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(started || !self.tier_moves.is_empty())
    }

    /// After a sampled token's sync: its timed layer's expert-kernel time per store and the main GPU's waits, for
    /// tiering's measurements. A failed query only loses the sample: measurement never fails a token.
    fn tier_collect(&mut self) -> Result<()> {
        if self.tier_sample.take().is_none() {
            return Ok(());
        }
        let _ = self.tier_collect_inner();
        self.g.bind();
        Ok(())
    }

    fn tier_collect_inner(&mut self) -> Result<()> {
        let Some(t) = self.tier else { return Ok(()) };
        if let Some([a, b]) = self.tev0 {
            if self.g.done(b)? {
                t.note_gpu_ms(0, self.g.elapsed_ms(a, b)? as f64);
            }
        }
        if let Some(w) = self.twait.clone() {
            if self.g.done(*w.last().unwrap())? {
                let aux: Vec<f64> = (2..w.len()).map(|k| self.g.elapsed_ms(w[k - 1], w[k]).map(|x| x as f64)).collect::<Result<_>>()?;
                t.note_waits(self.g.elapsed_ms(w[0], w[1])? as f64, &aux);
            }
        }
        for (i, x) in self.aux.iter().enumerate() {
            if let Some([a, b]) = x.tev {
                x.g.bind();
                if x.g.done(b)? {
                    t.note_gpu_ms(i + 1, x.g.elapsed_ms(a, b)? as f64);
                }
            }
        }
        self.g.bind();
        Ok(())
    }

    /// DSX_PROF=1: synchronize GPU0 and add the time since `t0` under `name` (prefill profiling)
    pub(crate) fn prof_mark(&mut self, name: &'static str, t0: std::time::Instant) -> Result<()> {
        if self.prof.is_some() && !self.prof_host {
            self.g.sync()?;
            *self.prof.as_mut().unwrap().entry(name).or_default() += t0.elapsed().as_secs_f64();
        }
        Ok(())
    }

    /// DSX_PROF=host: add host time since `t0` under `name`
    fn hmark(&mut self, t0: std::time::Instant, name: &'static str) {
        if self.prof_host {
            *self.prof.as_mut().unwrap().entry(name).or_default() += t0.elapsed().as_secs_f64();
        }
    }

    /// GPU0's stream waits for a handoff flag: a spinning kernel (DSX_SPIN_WAIT) or cuStreamWaitValue32
    fn flag_wait(&self, addr: u64, seq: u32) -> Result<()> {
        if self.spin_wait {
            // the CPU flag's spin records GPU-side handoff time per layer
            let d0 = self.xch_dev;
            let diag = if addr == d0 + crate::handoff::CPU as u64 { d0 + (crate::handoff::DIAG + 16 * ((seq - 1) as usize % self.n_visits())) as u64 } else { 0 };
            self.g.launch(self.k["spin_wait"], (1, 1, 1), 1, 0, &[Arg::P(addr), Arg::I(seq as i32), Arg::P(diag)])
        } else {
            self.g.wait_value(addr, seq)
        }
    }

    /// DSX_EVPROF: record stage `k` of layer `li` on GPU0's stream
    fn ev(&self, li: usize, k: usize) -> Result<()> {
        if self.ev0.is_empty() { Ok(()) } else { self.g.record(self.ev0[li * EV_N + k], false) }
    }

    /// DSX_EVPROF: add this step's per-stage GPU times (events are complete once the logits are downloaded)
    fn ev_collect(&mut self) -> Result<()> {
        if self.ev0.is_empty() {
            return Ok(());
        }
        const N0: [&str; 7] = EV_LAYER;
        // (from, to, name) inside stage 0; attention parts split encoder (0-19) / decoder
        const SUB: [(usize, usize, &str); 8] = [(0, 8, "0a engram"), (8, 9, "0b hc+norm"), (9, 11, "0c q"), (11, 12, "0d kv"), (12, 13, "0e compress+indexer"), (13, 14, "0f sparse_attn"), (14, 10, "0g o proj"), (10, 1, "0h hc post/pre+norm")];
        let mut acc = std::collections::BTreeMap::new();
        for li in 0..self.m.cfg.n_layers {
            for &(a, b, name) in &SUB {
                let v = self.g.elapsed_ms(self.ev0[li * EV_N + a], self.ev0[li * EV_N + b])? as f64;
                *acc.entry(name).or_insert(0f64) += v;
                if (12..=14).contains(&a) {
                    let tag: &'static str = match (a, li < 20) { (12, true) => "   enc compress+indexer", (12, false) => "   dec compress+indexer", (13, true) => "   enc sparse_attn", (13, false) => "   dec sparse_attn", (_, true) => "   enc o proj", (_, false) => "   dec o proj" };
                    *acc.entry(tag).or_insert(0f64) += v;
                }
            }
            for k in 0..7 {
                *acc.entry(N0[k]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + k], self.ev0[li * EV_N + k + 1])? as f64;
            }
            const LW: [&str; 40] = ["w00", "w01", "w02", "w03", "w04", "w05", "w06", "w07", "w08", "w09", "w10", "w11", "w12", "w13", "w14", "w15", "w16", "w17", "w18", "w19", "w20", "w21", "w22", "w23", "w24", "w25", "w26", "w27", "w28", "w29", "w30", "w31", "w32", "w33", "w34", "w35", "w36", "w37", "w38", "w39"];
            if li < 40 {
                *acc.entry(LW[li]).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 4], self.ev0[li * EV_N + 5])? as f64;
            }
            if li + 1 < self.m.cfg.n_layers {
                *acc.entry(EV_NEXT).or_insert(0f64) += self.g.elapsed_ms(self.ev0[li * EV_N + 7], self.ev0[(li + 1) * EV_N])? as f64;
            }
        }
        // outside the layer walk: the token's start (host-built inputs, their copies, the Engram publish) up to layer 0's
        // first event, and the last layer's combine up to the end of the head (post, out norm, logits, argmax, 8-byte copy)
        let last = self.visit(self.n_visits() - 1).0;
        *acc.entry(EV_PROLOGUE).or_insert(0f64) += self.g.elapsed_ms(self.ev0[15], self.ev0[0])? as f64;
        *acc.entry(EV_HEAD).or_insert(0f64) += self.g.elapsed_ms(self.ev0[last * EV_N + 7], self.ev0[last * EV_N + 15])? as f64;
        // aux GPUs: summed over all of them
        for a in &self.aux {
            const N1: [&str; 3] = ["aux: htod", "aux: experts", "aux: dtoh"];
            for li in 0..self.m.cfg.n_layers {
                for k in 0..3 {
                    *acc.entry(N1[k]).or_insert(0f64) += a.g.elapsed_ms(a.ev[li * 4 + k], a.ev[li * 4 + k + 1])? as f64;
                }
                if li + 1 < self.m.cfg.n_layers {
                    *acc.entry("aux: dtoh -> next route").or_insert(0f64) += a.g.elapsed_ms(a.ev[li * 4 + 3], a.ev[(li + 1) * 4])? as f64;
                }
            }
        }
        self.g.bind();
        let p = self.evprof.as_mut().unwrap();
        for (k, v) in acc {
            *p.entry(k).or_default() += v;
        }
        *p.entry("steps").or_default() += 1.0;
        Ok(())
    }

    fn moe_fast(&mut self, li: usize) -> Result<()> {
        let (x, a) = (self.x.ptr, self.a.ptr);
        self.moe_fast_t(li, x, a, 1)
    }

    /// y[t][w.rows] = W x[t] for t <= MAX_BATCH rows of x (row stride w.cols; tiles of MAXT rows each: `for_token_tiles`)
    fn gemv_t(&self, w: &DMat, x: u64, y: u64, t: usize) -> Result<()> {
        self.gemv_rows_t(w, 0, w.rows, x, y, t)
    }

    /// `gemv_t_b` when `batched` (the rows of a batched decode step) or in a verify pass (`verify_hmma`), else `gemv_t` (a plain B = 1 step)
    fn gemv_t_step(&self, w: &DMat, x: u64, y: u64, t: usize, batched: bool) -> Result<()> {
        if batched || self.verify_hmma() { self.gemv_t_b(w, x, y, t) } else { self.gemv_t(w, x, y, t) }
    }

    /// inside a verify pass (`verify`: 1 to MAXT tokens of one stream) whose Q6 GEMVs may run as the fused GEMM (`q6k_verify`)
    fn verify_hmma(&self) -> bool {
        self.verify_t > 0 && self.q6k_verify
    }

    /// `gemv_t` for the rows of a batched decode step or a verify pass: a Q6-plane matrix runs as one fused f16 tensor-core GEMM when
    /// `gemv_q6k_hmma` takes it, anything else (and every plain B = 1 step, which keeps `gemv_t`) as before
    fn gemv_t_b(&self, w: &DMat, x: u64, y: u64, t: usize) -> Result<()> {
        self.gemv_t_b_act(w, x, y, t, None).map(|_| ())
    }

    /// `gemv_t_b` over rows whose f16 copy `actq` may already hold. `act` is the rows (x, row stride, count) the caller's last fused GEMM converted,
    /// with no write to `x` or `actq` since: the same rows are not converted again (a layer's q_a and kv read one x, its q_b and idx_q_b one qr; the
    /// conversion is the same bits either way). Returns what `actq` holds afterwards: the rows just converted or reused, None after a GEMV that
    /// may use `actq` for its own activations (the INT8 path) or whose state the caller cannot know.
    fn gemv_t_b_act(&self, w: &DMat, x: u64, y: u64, t: usize, act: ActRows) -> Result<ActRows> {
        if w.q6.is_some() && w.ty != GType::Q5K {
            let reuse = act == Some((x, w.cols, t));
            if self.gemv_q6k_hmma_x(&w.planes(0).0, w.rows, w.cols, x, w.cols, y, w.rows, t, w.rows, 0, reuse)? {
                return Ok(Some((x, w.cols, t)));
            }
        }
        self.gemv_t(w, x, y, t)?;
        Ok(None)
    }

    /// y[t][ldy] = the Q6 planes `p` = [lo, hi, sc, d] (`rows` x `k`) times x[t][ldx] f32, the `t` rows of a batched decode step, as one fused
    /// f16 tensor-core GEMM (`q6k_gemm_hmma75_*`, turing_custom.cuh): every weight is read once for all `t` rows, where `gemv_q6g4` /
    /// `gemv_q6s8` read the matrix once per tile of MAXT rows. Row r reads x + (r / rpg) * xgs (o_a's groups; a plain GEMV: rpg = rows,
    /// xgs = 0). Returns false, having launched nothing, when it does not apply (not sm_75 or switched off, fewer than `q6k_min_m` rows, a
    /// shape or scratch the kernel does not take): the caller runs the old kernels. A row's bits are the same in any batch of at least
    /// `q6k_min_m` rows (the K order depends on the matrix, not on `t`), and differ from the old kernels' by the f16 rounding of x
    /// (nrms ~3e-4 per GEMM in host emulation; `test_q6k_gemm_hmma75_accuracy_and_edges` measures it on the GPU).
    #[allow(clippy::too_many_arguments)]
    fn gemv_q6k_hmma(&self, p: &[u64; 4], rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize, rpg: usize, xgs: usize) -> Result<bool> {
        self.gemv_q6k_hmma_x(p, rows, k, x, ldx, y, ldy, t, rpg, xgs, false)
    }

    /// `gemv_q6k_hmma`; `reuse_act`: `actq` already holds these rows' f16 copy (`gemv_t_b_act`), so `q6k_act_f16_75` is not launched again
    #[allow(clippy::too_many_arguments)]
    fn gemv_q6k_hmma_x(&self, p: &[u64; 4], rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize, rpg: usize, xgs: usize, reuse_act: bool) -> Result<bool> {
        let fused = self.gemv_q6k_hmma_launch(p, rows, k, x, ldx, y, ldy, t, rpg, xgs, reuse_act)?;
        if self.verify_t > 0 && (self.q6k_min_m..=Q6K_MAX_T).contains(&t) {
            VERIFY_Q6K[!fused as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(fused)
    }

    /// What `gemv_q6k_hmma_launch` runs for these shapes: the rows per block and the kernel's name, None when it takes none of them (the caller then runs the
    /// old kernels). Pure: a fused kernel that converts the activation for the GEMM ahead of it asks the same question (`q6k_fusable`).
    #[allow(clippy::too_many_arguments)]
    fn q6k_hmma_plan(&self, rows: usize, k: usize, ldx: usize, t: usize, rpg: usize, xgs: usize) -> Option<(usize, &'static str)> {
        if t < self.q6k_min_m || t > Q6K_MAX_T || rows == 0 || k % 256 != 0 || ldx % 8 != 0 || xgs % 8 != 0 || t * (2 * ldx + 4) > self.actq.bytes {
            return None;
        }
        // rows per block: one x slice per block (rpg % bn == 0, or a single group), and enough blocks to fill the SMs
        let auto = q6k_auto_bn(rows, t);
        let bn = [self.q6k_bn.unwrap_or(auto), 32, 16].into_iter().find(|&b| rpg >= rows || rpg % b == 0)?;
        // DSX_Q6K_HEAD_OPT: the LM head (65536 rows or more) may run its k512 kernel, with its own rows per block
        let kn = q6k_kernel_name(t, bn, q6k_b8_opt());
        let head = if self.q6k_bn.is_none() { q6k_head_kernel(kn, rows, k, q6k_head_opt()) } else { None };
        let (kn, bn) = head.unwrap_or((kn, bn));
        // DSX_Q6K_K512: the other dense matrices take the k512 kernel of the same rows per block (the head is `head`'s, a forced rows per block keeps its m8 kernel)
        let kn = if self.q6k_bn.is_none() && head.is_none() { q6k_dense_k512_kernel(kn, bn, rows, k, q6k_k512()).unwrap_or(kn) } else { kn };
        Some((bn, kn))
    }

    /// Whether `gemv_t_b_act(w, x, .., t, _)` runs the fused Q6 GEMM, so that `actq` holding x's f16 rows (made by another kernel, `ActRows`) is used and not redone.
    fn q6k_fusable(&self, w: &DMat, t: usize) -> bool {
        w.q6.is_some() && w.ty != GType::Q5K && self.q6k_hmma_plan(w.rows, w.cols, w.cols, t, w.rows, 0).is_some()
    }

    /// Whether the GEMV of `w` (`gemv_rows_ld_tile`) may write `actq`: FP8 activations (`fake_fp8_copy`) and the INT8 tensor-core path. An f16 copy of x in `actq`
    /// does not outlive such a GEMV.
    fn gemv_uses_actq(&self, w: &DMat) -> bool {
        w.act_fp8 || (w.ty == GType::Q8_0 && w.q8r)
    }

    /// Wave 18B `grid`: the activation pre-pass of the fused Q6 GEMM, `q6k_act_f16_75_b1024` (block 1024) in place of
    /// `q6k_act_f16_75` (block 256) when its 16-byte row alignment holds, ldx >= 16384 (the o_a row width; smaller rows
    /// measured faster at block 256) and `DSX_WAVE18B` `grid` is on. Same arithmetic.
    fn q6k_act_launch(&self, x: u64, x16: u64, ldx: usize, t: usize) -> Result<()> {
        let wide = wave18b().grid && ldx >= 16384 && ldx % 8 == 0 && x % 16 == 0 && x16 % 16 == 0;
        let (kn, block) = if wide { ("q6k_act_f16_75_b1024", 1024u32) } else { ("q6k_act_f16_75", 256u32) };
        self.g.launch(self.k[kn], (t as u32, 1, 1), block, 0, &[Arg::P(x), Arg::P(x16), Arg::I(ldx as i32)])
    }

    /// Wave 18B `grid`: the shared expert's swiglu + down's f16 copy, `swiglu_act_f16_b512` (block 512, float4) in place
    /// of `swiglu_act_f16` (block 256) when its 16-byte row alignment and inter % 8 hold and `DSX_WAVE18B` `grid` is on.
    /// Same per-element expressions and row max (bit-identical).
    #[allow(clippy::too_many_arguments)]
    fn swiglu_act_launch(&self, g: u64, u: u64, inter: usize, h: u64, y: u64, t: usize, lim: f32) -> Result<()> {
        let wide = wave18b().grid && inter % 8 == 0 && g % 16 == 0 && u % 16 == 0 && h % 16 == 0 && y % 16 == 0;
        let (kn, block) = if wide { ("swiglu_act_f16_b512", 512u32) } else { ("swiglu_act_f16", 256u32) };
        self.g.launch(
            self.k[kn],
            (t as u32, 1, 1),
            block,
            0,
            &[Arg::P(g), Arg::P(u), Arg::I(inter as i32), Arg::P(h), Arg::P(y), Arg::I(inter as i32), Arg::F(lim)],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_q6k_hmma_launch(&self, p: &[u64; 4], rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize, rpg: usize, xgs: usize, reuse_act: bool) -> Result<bool> {
        let Some((bn, kn)) = self.q6k_hmma_plan(rows, k, ldx, t, rpg, xgs) else { return Ok(false) };
        let [lo, hi, sc, d] = *p;
        let x16 = self.actq.ptr; // [t][ldx] f16 rows, then the t f32 inverse scales
        if !reuse_act {
            self.q6k_act_launch(x, x16, ldx, t)?;
        }
        self.g.launch(
            self.k[kn],
            ((rows as u32).div_ceil(bn as u32), 1, 1),
            128,
            0,
            &[
                Arg::P(lo), Arg::P(x16), Arg::P(x16 + (t * ldx * 2) as u64), Arg::P(y), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(ldy as i32),
                Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(rpg as i32), Arg::I(xgs as i32),
            ],
        )?;
        Ok(true)
    }

    /// Wave 19B `obhc`: `gemv_q6k_hmma_launch` for the o_b projection with the closing attention `hc_post` in its epilogue
    /// (`q6k_gemm_hmma75_m8_r16_obhc`, turing_custom.cuh): y stays unwritten and `h` [t][4][hcd] is updated in place from
    /// the GEMM's output values, exactly hc_post_grid's bits. Only the plain m8_r16 kernel of the automatic plan applies
    /// (arch 75, rpg = rows = ldy = hcd, no k512 / head replacement, up to 8 tokens); false, having launched nothing,
    /// otherwise (the caller runs gemv_t_b_act and hc_post_launch).
    #[allow(clippy::too_many_arguments)]
    fn gemv_q6k_hmma_obhc(&self, p: &[u64; 4], rows: usize, k: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize, rpg: usize, h: u64, mixes: u64, hcd: usize, reuse_act: bool) -> Result<bool> {
        if self.g.arch != 75 || rows != hcd || ldy != hcd || rpg != rows {
            return Ok(false);
        }
        let Some((bn, kn)) = self.q6k_hmma_plan(rows, k, ldx, t, rpg, 0) else { return Ok(false) };
        if bn != 16 || kn != "q6k_gemm_hmma75_m8_r16" {
            return Ok(false);
        }
        let [lo, hi, sc, d] = *p;
        let x16 = self.actq.ptr; // [t][ldx] f16 rows, then the t f32 inverse scales
        if !reuse_act {
            self.q6k_act_launch(x, x16, ldx, t)?;
        }
        self.g.launch(
            self.k["q6k_gemm_hmma75_m8_r16_obhc"],
            ((rows as u32).div_ceil(16), 1, 1),
            128,
            0,
            &[
                Arg::P(lo), Arg::P(x16), Arg::P(x16 + (t * ldx * 2) as u64), Arg::P(y), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(ldy as i32),
                Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(rpg as i32), Arg::I(0), Arg::P(h), Arg::P(mixes), Arg::I(hcd as i32),
            ],
        )?;
        Ok(true)
    }

    /// what the pair kernels need of two matrices `w0`, `w1` read over one x of `t` rows: both fused-Q6 Q6 planes of one width, `q6k_auto_bn` 16 (the rows of the pair kernel are those
    /// of `q6k_gemm_hmma75_m8_r16`, so a forced DSX_Q6K_HMMA_BN or the m16 kernels keep the two launches), up to 8 rows of x, and the f16 copy of x fits `actq`
    fn q6k_pair_ok(&self, w0: &DMat, w1: &DMat, t: usize) -> bool {
        let k = w0.cols;
        q6k_pair()
            && q6k_b8_opt()
            && self.q6k_bn.is_none()
            && t > 0
            && (self.q6k_min_m..=8).contains(&t)
            && k % 256 == 0
            && t * (2 * k + 4) <= self.actq.bytes
            && [w0, w1].iter().all(|w| w.q6.is_some() && w.ty != GType::Q5K && w.cols == k && w.rows > 0 && q6k_auto_bn(w.rows, t) == 16)
    }

    /// y0 = w0 x and y1 = w1 x for the `t` rows of a batched decode step (rows [t][w0.cols] f32 at `x`), the two fused Q6 GEMMs of `gemv_q6k_hmma` as ONE launch of
    /// `q6k_gemm_hmma75_m8_r16_pair` (`q6k_gemm_hmma75_m8_r16_pair_k512` with DSX_Q6K_K512 and k % 512 == 0, `q6k_pair_kernel`) over one f16 copy of x (q_a + kv). Every row has the bits the two separate launches write. Returns false, having launched nothing, when
    /// it does not apply (`q6k_pair_ok`): the caller runs the two GEMMs. `act`: x's f16 rows when `actq` already holds them (`ActRows`): the conversion is not launched again.
    #[allow(clippy::too_many_arguments)]
    fn gemv_q6k_pair(&self, w0: &DMat, w1: &DMat, x: u64, y0: u64, y1: u64, t: usize, act: ActRows) -> Result<bool> {
        if !self.q6k_pair_ok(w0, w1, t) {
            return Ok(false);
        }
        let k = w0.cols;
        let x16 = self.actq.ptr; // [t][k] f16 rows, then the t f32 inverse scales
        if act != Some((x, k, t)) {
            self.q6k_act_launch(x, x16, k, t)?;
        }
        let ([lo0, hi0, sc0, d0], [lo1, hi1, sc1, d1]) = (w0.planes(0).0, w1.planes(0).0);
        self.g.launch(
            self.k[q6k_pair_kernel(k, q6k_k512())],
            ((w0.rows.div_ceil(16) + w1.rows.div_ceil(16)) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(lo0), Arg::P(hi0), Arg::P(sc0), Arg::P(d0), Arg::P(y0), Arg::I(w0.rows as i32),
                Arg::P(lo1), Arg::P(hi1), Arg::P(sc1), Arg::P(d1), Arg::P(y1), Arg::I(w1.rows as i32),
                Arg::P(x16), Arg::P(x16 + (t * k * 2) as u64), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32),
            ],
        )?;
        if self.verify_t > 0 {
            VERIFY_Q6K[0].fetch_add(2, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(true)
    }

    /// the shared expert's gate and up (`gate`, `up`: one shape) of the `t` rows of x in a batched decode step or a verify pass that runs the fused Q6 GEMM: h[t][inter] =
    /// swiglu(gate x, up x) (weight 1, clamp `lim`), as `gemv_q6k_pair` into `g` / `u` and then `swiglu_act_f16` (`fused10`, with `down`'s own f16 copy of h made in the same
    /// launch) or `swiglu`, or (DSX_Q6K_SWIGLU) as the one launch `q6k_gemm_hmma75_m8_r16_swiglu`, which writes h from the accumulators and leaves `g` / `u` alone
    /// (`down` then converts h itself). `act`: x's f16 rows when `actq` already holds them (the ffn pre-norm launch of DSX_WAVE10_FUSE made them). The gate / up values are those
    /// of the separate GEMMs bit for bit and h is the arithmetic of `swiglu` (bit for bit in the host emulation; the GPU test allows one bf16 step and prints how many h differ).
    /// `gu` = [g, u, h]. Returns None, having launched nothing, when it does not apply: the caller runs them. Some(rows) when it did: the rows of h whose f16 copy `actq` holds.
    #[allow(clippy::too_many_arguments)]
    fn gemv_q6k_gate_up(&self, gate: &DMat, up: &DMat, down: &DMat, x: u64, gu: [u64; 3], t: usize, batched: bool, lim: f32, act: ActRows, fused10: bool) -> Result<Option<ActRows>> {
        let [g, u, h] = gu;
        if !(batched || self.verify_hmma()) || gate.rows != up.rows || !self.q6k_pair_ok(gate, up, t) {
            return Ok(None);
        }
        let (k, inter) = (gate.cols, gate.rows);
        if !q6k_swiglu() {
            if !self.gemv_q6k_pair(gate, up, x, g, u, t, act)? {
                return Ok(None);
            }
            if fused10 && self.q6k_fusable(down, t) && down.cols == inter && inter % 8 == 0 {
                self.swiglu_act_launch(g, u, inter, h, self.actq.ptr, t, lim)?;
                return Ok(Some(Some((h, inter, t))));
            }
            self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(g), Arg::P(u), Arg::I(inter as i32), Arg::P(0), Arg::P(h), Arg::I(inter as i32), Arg::F(lim)])?;
            return Ok(Some(None));
        }
        let x16 = self.actq.ptr;
        if act != Some((x, k, t)) {
            self.q6k_act_launch(x, x16, k, t)?;
        }
        let ([lo0, hi0, sc0, d0], [lo1, hi1, sc1, d1]) = (gate.planes(0).0, up.planes(0).0);
        self.g.launch(
            self.k["q6k_gemm_hmma75_m8_r16_swiglu"],
            (inter.div_ceil(16) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(lo0), Arg::P(hi0), Arg::P(sc0), Arg::P(d0), Arg::P(lo1), Arg::P(hi1), Arg::P(sc1), Arg::P(d1),
                Arg::P(x16), Arg::P(x16 + (t * k * 2) as u64), Arg::P(h), Arg::I(inter as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::F(lim),
            ],
        )?;
        if self.verify_t > 0 {
            VERIFY_Q6K[0].fetch_add(2, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(Some(None))
    }

    /// seconds the CPU expert worker has spent computing (0 without a worker)
    pub fn cpu_busy_s(&self) -> f64 {
        self.worker.as_ref().map_or(0.0, |w| w.busy_ns.load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9)
    }

    /// per layer (GPU publish -> CPU sees picks, CPU flag store -> GPU sees it) in microseconds, averaged; the two
    /// clocks (GPU globaltimer, CPU wall clock) may be offset, which shifts the legs in opposite directions
    pub fn handoff_legs_us(&self) -> Vec<(f64, f64)> {
        let (Some(w), Some(x)) = (self.worker.as_ref(), self.xch) else { return vec![] };
        (0..self.m.cfg.n_layers)
            .map(|l| {
                let a = &w.leg1_ns[l];
                let (s1, n1) = (a[0].load(std::sync::atomic::Ordering::Relaxed) as i64, a[1].load(std::sync::atomic::Ordering::Relaxed).max(1) as f64);
                let d = unsafe { std::slice::from_raw_parts(x.at::<u64>(crate::handoff::DIAG + 16 * l), 2) };
                (s1 as f64 / n1 / 1e3, d[0] as i64 as f64 / (d[1].max(1) as f64) / 1e3)
            })
            .collect()
    }

    /// (ordinal, free, total) bytes of the main GPU and then each aux GPU, as `cuMemGetInfo` counts them: what an allocation
    /// can still take. The engines log it once everything (experts, KV slots, scratch) is allocated, so the headroom that is
    /// really left is read off a run, not worked out from the placement's flags.
    pub fn vram_free(&self) -> Result<Vec<(i32, usize, usize)>> {
        std::iter::once(&self.g).chain(self.aux.iter().map(|a| &a.g)).map(|g| g.mem_info().map(|(free, total)| (g.ordinal, free, total))).collect()
    }

    /// routed picks so far and how many the CPU computed
    pub fn cpu_picks(&self) -> (u64, u64) {
        self.worker.as_ref().map_or((0, 0), |w| (w.picks[0].load(std::sync::atomic::Ordering::Relaxed), w.picks[1].load(std::sync::atomic::Ordering::Relaxed)))
    }

    /// the CPU worker's decode counters (zeros without a worker); `cpu_stats().since(&before)` is what the steps in between
    /// cost: picks, CPU picks, expert weight reads, CPU busy and wait time
    pub fn cpu_stats(&self) -> crate::handoff::CpuStats {
        self.worker.as_ref().map_or_else(Default::default, |w| w.stats())
    }

    /// CPU worker [idle, prep, forward] seconds
    pub fn cpu_split_s(&self) -> [f64; 3] {
        self.worker.as_ref().map_or([0.0; 3], |w| std::array::from_fn(|i| w.split_ns[i].load(std::sync::atomic::Ordering::Relaxed) as f64 * 1e-9))
    }

    fn bonus_ptr(&self, li: usize) -> u64 {
        self.bonus.as_ref().map_or(0, |b| b.ptr + (li * self.m.cfg.n_experts * 4) as u64)
    }

    fn gemv(&self, w: &DMat, x: u64, y: u64) -> Result<()> {
        self.gemv_rows(w, 0, w.rows, x, y)
    }

    /// rows [r0, r0 + n) of w
    fn gemv_rows(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64) -> Result<()> {
        self.gemv_rows_t(w, r0, n, x, y, 1)
    }

    fn gemv_rows_t(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        if w.q6.is_some() {
            return self.gemv_rows_q6(w, r0, n, x, y, t);
        }
        self.gemv_rows_ld(w, r0, n, x, w.cols, y, n, t)
    }

    /// Whether a one-row `gemv(w, x, y)` runs `gemv_q8r_sk1`: Q8_0 repacked weights (`q8r`), fewer than 1024 rows (the sk
    /// kernels below 2048; the INT8 tensor-core path starts at 1024), not FP8-activated, not an `o_a` group slice, and
    /// `DSX_SK1` on (`sk1`). Wave 18B `compb` batches exactly this kernel's arithmetic; anything else keeps `gemv`.
    fn gemv_q8r_sk1_ok(&self, w: &DMat) -> bool {
        self.sk1
            && w.ty == GType::Q8_0
            && w.q8r
            && !w.act_fp8
            && w.q6.is_none()
            && w.rows > 0
            && w.rows < 1024
            && w.cols % 32 == 0
            && self.oa_bufs.binary_search(&w.buf.ptr).is_err()
    }

    /// Grow the buffers a batched step of `rows` > MAXT streams needs on top of what `with_placement` allocates for MAXT
    /// rows: the router's result rows (`out0`), the shared expert's rows (`tmp`: 3 * rows * inter) and every GPU's expert
    /// staging (`GpuExperts::reserve_rows`). They are not sized for 32 rows up front, so an engine that never batches (B = 1,
    /// the verify passes) allocates, and therefore places its experts, exactly as before. The batch engine reserves the VRAM
    /// (`BatchScratch::reserve_bytes`); `BatchScratch::new` calls this. No work may be in flight.
    fn reserve_batch_rows(&mut self, rows: usize) -> Result<()> {
        anyhow::ensure!((1..=crate::handoff::MAX_BATCH).contains(&rows), "reserve_batch_rows: {rows} rows");
        if rows <= crate::handoff::MAXT {
            return Ok(());
        }
        let (dim, inter) = (self.m.cfg.dim, self.m.cfg.inter);
        self.g.bind();
        self.out0 = self.g.alloc_zeroed(rows * dim * 4)?;
        // the fused Q6 GEMM's f16 activation rows (`gemv_q6k_hmma`) when the widest activation row of a step of `rows` streams does not fit
        // `actq` (Maya: 32768 wide, from 16 rows); only when that GEMM can run, so DSX_Q6K_HMMA=0 allocates what it always did.
        // BatchScratch::reserve_bytes counts the growth.
        let x16 = q6k_x16_bytes(&self.m.cfg, rows);
        if self.q6k_min_m <= rows && x16 > self.actq.bytes {
            self.actq = self.g.alloc_zeroed(x16)?;
        }
        if 3 * rows * inter * 4 > self.tmp.bytes {
            self.tmp = self.g.alloc_zeroed(3 * rows * inter * 4)?;
        }
        if let Some(e) = self.exp0.as_mut() {
            e.reserve_rows(&self.g, rows)?;
        }
        for a in self.aux.iter_mut() {
            a.exp.reserve_rows(&a.g, rows)?;
        }
        self.g.bind();
        Ok(())
    }

    /// Run `f(x, y, rows)` over the `t` rows of a batched step in tiles of `MAXT`: the GEMV kernels keep `MAXT` per-token
    /// accumulators in registers, so a call takes at most that many rows (more used to run past them without an error).
    /// `x` and `y` are row-strided by `ldx` / `ldy` f32. Each row's dot is computed by the same kernel, with the same
    /// summation order, whichever tile it is in (`f` must pick its kernel from the batch as a whole, not the tile), so a
    /// row is bit-identical in a step of 9..=MAX_BATCH rows and in one of 2..=8. The tiles re-read the weights: at
    /// MAX_BATCH 4 passes, which the CPU experts' DRAM time (hundreds of ms at B = 32) hides on the main GPU.
    fn for_token_tiles(t: usize, x: u64, ldx: usize, y: u64, ldy: usize, mut f: impl FnMut(u64, u64, usize) -> Result<()>) -> Result<()> {
        anyhow::ensure!((1..=crate::handoff::MAX_BATCH).contains(&t), "batched GEMV over {t} rows (1..={})", crate::handoff::MAX_BATCH);
        for (t0, n) in crate::handoff::token_tiles(t) {
            f(x + (t0 * ldx * 4) as u64, y + (t0 * ldy * 4) as u64, n)?;
        }
        Ok(())
    }

    /// Q6/Q5: 8 lanes per row (64 rows/block) only when n >= 16384 (>=256 blocks on 68-SM Turing) and k <= 2048
    /// (e.g. q_b 32768x1280 or TP2 half q_b 16384x1280); smaller n like o_a (4096x4096) or o_b (5120x4096) get 4x
    /// higher occupancy with the 16-row/block 32-lane kernel (gemv_q5g4_1 / gemv_q6g4).
    fn q6_s8(n: usize, k: usize) -> bool {
        n >= 16384 && k <= 2048 && (k / 32) % 8 == 0
    }

    /// rows from which Q5_K / Q6_K planes use the 4-row-per-warp kernel (16 rows/block: >=32 blocks at n=512)
    const PLANES_R4_MIN: usize = 512;

    /// `t` rows of x: more than `MAXT` run in tiles (`for_token_tiles`)
    fn gemv_rows_q6(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize) -> Result<()> {
        Self::for_token_tiles(t, x, w.cols, y, n, |x, y, tile| self.gemv_rows_q6_tile(w, r0, n, x, y, tile, t > 1))
    }

    /// One tile (`t <= MAXT` rows) of `gemv_rows_q6`; `multi`: the whole call has more than one row (the single-row kernels
    /// are only for a call of one row, not for the last row of a batch)
    #[allow(clippy::too_many_arguments)]
    fn gemv_rows_q6_tile(&self, w: &DMat, r0: usize, n: usize, x: u64, y: u64, t: usize, multi: bool) -> Result<()> {
        let ([lo, hi, sc, d], kn, _) = w.planes(r0);
        let k = w.cols;
        // 4 rows per warp once there are enough rows to fill the GPU (fewer blocks hurt small matrices)
        let r4 = if kn == "gemv_q6p" { n >= 512 } else { n >= Self::PLANES_R4_MIN };
        let (kn, rpb) = if kn == "gemv_q6p" && Self::q6_s8(n, k) {
            ("gemv_q6s8", 64)
        } else if kn == "gemv_q5p" && Self::q6_s8(n, k) {
            (if !multi { "gemv_q5s8_1" } else { "gemv_q5s8" }, 64)
        } else if r4 {
            (if kn == "gemv_q6p" { "gemv_q6g4" } else if !multi { "gemv_q5g4_1" } else { "gemv_q5g4" }, 16)
        } else {
            (kn, 4)
        };
        self.g.launch(
            self.k[kn],
            ((n as u32).div_ceil(rpb), 1, 1),
            128,
            0,
            // gemv_q6g's trailing (rows per group, x group stride): one group (the others ignore extra arguments)
            &[Arg::P(lo), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(n as i32), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(n as i32), Arg::I(0)],
        )
    }

    /// y[t][ldy] (rows r0..r0+n of W) = W x[t][ldx], t <= MAX_BATCH (more than `MAXT` rows run in tiles: `for_token_tiles`)
    #[allow(clippy::too_many_arguments)]
    fn gemv_rows_ld(&self, w: &DMat, r0: usize, n: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize) -> Result<()> {
        Self::for_token_tiles(t, x, ldx, y, ldy, |x, y, tile| self.gemv_rows_ld_tile(w, r0, n, x, ldx, y, ldy, tile, t > 1))
    }

    /// One tile (`t <= MAXT` rows) of `gemv_rows_ld`; `multi`: the whole call has more than one row, which is what picks the
    /// multi-token kernels (the INT8 tensor-core GEMM, `gemv_q8r4`) over the one-token ones: a one-row tile of a batch runs
    /// what the same row runs in a batch of 8, so its bits do not depend on where the tiles fall
    #[allow(clippy::too_many_arguments)]
    fn gemv_rows_ld_tile(&self, w: &DMat, r0: usize, n: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize, multi: bool) -> Result<()> {
        debug_assert!((1..=crate::handoff::MAXT).contains(&t));
        let kname = match w.ty {
            GType::Q8_0 if w.q8r => "gemv_q8r",
            GType::Q8_0 => "gemv_q8_0",
            GType::F16 => "gemv_f16",
            GType::BF16 => "gemv_bf16",
            GType::F32 => "gemv_f32",
            // converted from an F16 copy (DSX_ENGRAM_FP8; checkpoint FP8 weights quantize activations): gemv_f16's exact
            // arithmetic, bit-identical to the F16 path
            GType::Fp8B32 if !w.act_fp8 => "gemv_fp8b32_o",
            GType::Fp8B32 => "gemv_fp8b32",
            GType::Fp4 => "gemv_fp4",
            GType::Q2_0 => "gemv_q2_0",
            GType::Ptq1_0 => "gemv_ptq1_0",
            GType::Q3K => "gemv_q3_k",
            t => bail!("no GPU gemv for {t:?}"),
        };
        let (wp, sp, _) = w.ptrs(r0);
        let x = if w.act_fp8 {
            anyhow::ensure!(ldx == w.cols, "strided GEMV input with FP8 activations");
            self.g.launch(self.k["fake_fp8_copy"], ((((t * w.cols) / 32) as u32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::P(self.actq.ptr), Arg::I((t * w.cols) as i32)])?;
            self.actq.ptr
        } else {
            x
        };
        let cols = w.cols as i32;
        // Turing sm_75: INT8 m8n8k16 tensor-core dense Q8_0 GEMM for multi-token steps (2 <= t <= 8) — up to 9.5x faster
        // than gemv_q8r on 2080 Ti (60 us flat vs 595 us at T=8). Uses actq scratch (first 512 KB for int8 xq, next for f32 xd).
        let imma_t_ok = (1..=crate::handoff::MAXT).contains(&t) && (multi || self.imma_q8_t1);
        if self.imma_q8 && w.ty == GType::Q8_0 && w.q8r && imma_t_ok && n >= 1024 && w.cols % 256 == 0 && (sp & 15) == 0 && t * w.cols <= 512 * 1024 {
            let xq_ptr = self.actq.ptr;
            let xd_ptr = self.actq.ptr + (512 * 1024) as u64;
            self.g.launch(
                self.k["quant_act_q8_75"],
                ((w.cols / 256) as u32, t as u32, 1),
                256,
                0,
                &[Arg::P(x), Arg::I(cols), Arg::I(ldx as i32), Arg::P(xq_ptr), Arg::P(xd_ptr)],
            )?;
            // Wave 17 `eng`: 128-bit weight and xq loads (bit-identical to gemv_q8_imma75, test gpu_wave17)
            let kname = if crate::cpu::wave17().eng { "gemv_q8_imma75_u4" } else { "gemv_q8_imma75" };
            return self.g.launch(
                self.k[kname],
                ((n as u32).div_ceil(16), 1, 1),
                128,
                0,
                &[Arg::P(wp), Arg::P(xq_ptr), Arg::P(xd_ptr), Arg::P(y), Arg::I(n as i32), Arg::I(cols), Arg::I(t as i32), Arg::I(ldy as i32), Arg::P(sp)],
            );
        }
        // few rows: one block per row with the warps splitting k (measured faster below ~2K rows). Not for wo_a's Q8_0 group
        // slices (`oa_bufs`): one token reads them with gemv_q8g, one warp per row, and a batched step or a short prefill
        // tail must sum each row the same way or B = 1 and B >= 2 differ in the last bit (Maya-S, dense Q8_0)
        let oa_q8 = kname == "gemv_q8r" && self.oa_bufs.binary_search(&w.buf.ptr).is_ok();
        let sk = n < 2048 && !oa_q8 && matches!(kname, "gemv_q8r" | "gemv_f16" | "gemv_bf16" | "gemv_f32");
        let kname = if sk { match kname { "gemv_q8r" => "gemv_q8r_sk", "gemv_f16" => "gemv_f16_sk", "gemv_bf16" => "gemv_bf16_sk", _ => "gemv_f32_sk" } } else { kname };
        // several tokens (verify passes, DSpark drafts): 4 rows per warp share each x load; at 1 row per warp the x reads
        // are T times the weight bytes (the 129K-row head: 3.4 ms for 5 rows). With DSpark only (`q8r4`): it changes the
        // summation order, so prefill chunks without --dspark keep main's numerics
        let kname = if kname == "gemv_q8r" && multi && n % 16 == 0 && self.q8r4 { "gemv_q8r4" } else { kname };
        // one token: gemv_q8r without the MAXT accumulators (bit-identical, more warps per SM)
        let kname = if kname == "gemv_q8r" && !multi && self.q8r1 { "gemv_q8r1" } else { kname };
        // one token, few rows: the split-k kernels without MAXT accumulators (bit-identical)
        let kname = match kname {
            "gemv_bf16_sk" if !multi && self.sk1 => "gemv_bf16_sk1",
            "gemv_f16_sk" if !multi && self.sk1 => "gemv_f16_sk1",
            "gemv_q8r_sk" if !multi && self.sk1 => "gemv_q8r_sk1",
            k => k,
        };
        let per_block = if sk { 1 } else if matches!(kname, "gemv_q8r4" | "gemv_fp8b32" | "gemv_fp4") { 16 } else { 4 };
        // Wave 17 `gate`: two rows per 256-thread block (a 128-thread group per row, the same per-row arithmetic and
        // 4-warp reduction order, so bit-identical to gemv_bf16_sk / gemv_bf16_sk1; the groups share x in L1 on the SM;
        // test gpu_wave17)
        let (kname, per_block, threads) = match (crate::cpu::wave17().gate, kname) {
            (true, "gemv_bf16_sk") => ("gemv_bf16_sk_p2", 2u32, 256u32),
            (true, "gemv_bf16_sk1") => ("gemv_bf16_sk1_p2", 2u32, 256u32),
            _ => (kname, per_block, 128u32),
        };
        self.g.launch(
            self.k[kname],
            ((n as u32).div_ceil(per_block), 1, 1),
            threads,
            0,
            &[Arg::P(wp), Arg::P(x), Arg::P(y), Arg::I(n as i32), Arg::I(cols), Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(ldy as i32), Arg::P(sp)],
        )
    }

    fn rmsnorm(&self, x: u64, w: &Buf, out: u64, n: usize, round: bool) -> Result<()> {
        let eps = self.m.cfg.eps;
        self.g.launch(
            self.k["rmsnorm"],
            (1, 1, 1),
            1024,
            0,
            &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(eps), Arg::I(round as i32)],
        )
    }

    /// One token: hc_pre with `mixes` (pre weights) into x, then rmsnorm(x, w), in one launch
    fn hc_pre_norm(&self, mixes: &Buf, w: &Buf, round: bool) -> Result<()> {
        let d = self.m.cfg.dim;
        self.g.launch(
            self.k["hc_pre_norm"],
            ((d as u32).div_ceil(1024), 1, 1),
            1024,
            0,
            &[Arg::P(self.h.ptr), Arg::P(mixes.ptr), Arg::P(self.x.ptr), Arg::P(w.ptr), Arg::I(d as i32), Arg::F(self.m.cfg.eps), Arg::I(round as i32)],
        )
    }

    fn rope(&self, x: u64, heads: usize, hd: usize, compressed: bool, pos: usize, inverse: bool) -> Result<()> {
        let c = &self.m.cfg;
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(
            self.k["rope"],
            (1, ((heads * c.rope_dim / 2) as u32).div_ceil(256), 1),
            256,
            0,
            &[Arg::P(x), Arg::P(f.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((heads * hd) as i32), Arg::I(pos as i32), Arg::I(inverse as i32)],
        )
    }

    fn fake_fp8(&self, x: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["fake_fp8"], ((n as u32 / 32).div_ceil(8), 1, 1), 256, 0, &[Arg::P(x), Arg::I(n as i32)])
    }

    fn fake_fp4(&self, x: u64, n: usize, block: usize, e4m3s: bool) -> Result<()> {
        self.g.launch(
            self.k["fake_fp4"],
            ((n as u32 / 32).div_ceil(8), 1, 1),
            256,
            0,
            &[Arg::P(x), Arg::I(n as i32), Arg::I(block as i32), Arg::I(e4m3s as i32)],
        )
    }

    fn store_bf16(&self, x: u64, dst: u64, n: usize) -> Result<()> {
        self.g.launch(self.k["store_bf16"], ((n as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(x), Arg::P(dst), Arg::I(n as i32)])
    }

    /// Gather this token's Engram rows for every engram layer into `out` ([layer][rows][dim] f32), all rows in
    /// parallel (each is a random 264-byte read from the mmapped table). Runs on a helper thread while layer 0 runs.
    fn prefetch_into(m: &Model, hist: &[i64], out: &mut [f32]) -> Result<()> {
        let c = &m.cfg;
        let Some(tabs) = m.engram.as_ref() else { return Ok(()) };
        let hd = c.engram_dim;
        let per = (c.engram_ngram - 1) * c.engram_heads;
        for eidx in 0..c.engram_layers.len() {
            let tab = tabs.layer(eidx, hd)?;
            let tab = &tab;
            let ids = m.engram_hashes_for(hist, eidx);
            let off = eidx * per * hd;
            // 8 plain threads (not rayon: its pool shares cores with the spinning CPU-expert workers); uncached rows
            // are NVMe reads, so the parallelism is what hides them behind layer 0
            let rows: Vec<(usize, &mut [f32])> = ids.iter().map(|&r| r as usize).zip(out[off..off + per * hd].chunks_mut(hd)).collect();
            let mut groups: Vec<Vec<(usize, &mut [f32])>> = (0..8).map(|_| vec![]).collect();
            for (i, r) in rows.into_iter().enumerate() {
                groups[i % 8].push(r);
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
        }
        Ok(())
    }

    /// Wave 18E's kernel choices for the aux GPU's Engram GEMV: the main GPU's `gemv_rows_ld_tile` switches
    fn engram_gemv_sel(&self) -> engram_gpu1::GemvSel {
        engram_gpu1::GemvSel {
            imma_q8: self.imma_q8,
            imma_q8_t1: self.imma_q8_t1,
            q8r1: self.q8r1,
            q8r4: self.q8r4,
            sk1: self.sk1,
            u4: crate::cpu::wave17().eng,
        }
    }

    fn engram(&mut self, li: usize, eidx: usize) -> Result<()> {
        let c = &self.m.cfg;
        let n = (c.engram_ngram - 1) * c.engram_heads * c.engram_dim;
        if self.eng_gpu1.as_ref().is_some_and(|eg| eg.has_layer(eidx)) {
            // Wave 18E: the GEMV runs on the aux GPU (its low-priority eng stream); the main stream waits for the
            // slot's write flag and copies the result into `tmp`
            let sel = self.engram_gemv_sel();
            let eg = self.eng_gpu1.as_mut().unwrap();
            let g1 = &self.aux[0].g;
            let src = unsafe { self.eng_host.host_ptr().add(eidx * n * 4) };
            let seq = eg.enqueue_decode(g1, eidx, src, 1, &sel)?;
            eg.consume_to_gpu0(&self.g, eidx, seq, self.tmp.ptr, 1)?;
        } else {
            // rows were staged by prefetch_into (joined before the first engram layer); copy in stream order
            let hb = self.eng_host.as_mut_slice::<f32>();
            let off = eidx * n;
            self.g.htod(self.tmp2.ptr, &hb[off..off + n])?;
            let l = &self.layers[li];
            self.gemv(l.engram_kv.as_ref().unwrap(), self.tmp2.ptr, self.tmp.ptr)?;
        }
        let l = &self.layers[li];
        self.g.launch(
            self.k["engram_gate"],
            (c.hc as u32, 1, 1),
            1024,
            0,
            &[Arg::P(self.h.ptr), Arg::P(self.tmp.ptr), Arg::P(l.engram_qk.as_ref().unwrap().ptr), Arg::I(c.dim as i32), Arg::F(c.eps)],
        )
    }

    /// The sublayer's hc mixes into `out` on the par stream, beside the main stream's attention or MoE: they read h as
    /// it is now and are first needed by the hc_post after that work. `hc_join_main` must run before the main stream
    /// next writes h or reads `out`.
    fn hc_mixes(&self, fnw: &(DMat, Buf, Buf), out: &Buf) -> Result<()> {
        let c = &self.m.cfg;
        // dots split 8 ways for more blocks, then the per-token reduction
        let part = self.hc_part.ptr;
        self.g.par_after_main(self.hc_fork)?;
        self.g.launch_par(self.k["hc_part"], (25, 1, 8), 256, 0, &[Arg::P(fnw.0.buf.ptr), Arg::P(self.h.ptr), Arg::P(part), Arg::I((c.hc * c.dim) as i32), Arg::I(8)])?;
        self.g.launch_par(self.k["hc_reduce_finish"], (1, 1, 1), 32, 0, &[Arg::P(part), Arg::P(out.ptr), Arg::I((c.hc * c.dim) as i32), Arg::I(8), Arg::F(c.eps), Arg::P(fnw.1.ptr), Arg::P(fnw.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32)])?;
        self.g.record_par(self.hc_join)
    }

    /// the main stream waits for the last `hc_mixes`
    fn hc_join_main(&self) -> Result<()> {
        self.g.wait(self.hc_join, false)
    }

    fn attention(&mut self, li: usize) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let (hd, nh) = (c.head_dim, c.n_heads);
        let ratio = m.layers[li].ratio;
        let compressed = ratio > 0;
        let l = &self.layers[li];
        // the loop adapter's LoRA on this visit (wq_a, wkv, wq_b, wo_a, wo_b): the fused epilogues they would sit inside
        // are skipped
        let lora = self.cur_lora;
        let d = c.dim;
        self.gemv(&l.q_a, self.x.ptr, self.qr.ptr)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.wq_a, self.x.ptr, d, false, self.qr.ptr, c.q_lora, 1, looped::Z_WQA, lo.scale)?;
        }
        self.rmsnorm(self.qr.ptr, &l.q_a_norm, self.qr.ptr, c.q_lora, true)?;
        // Hybrid Dense-TP2 (T=1): compute kv + compress + indexer first, publish inputs to GPU1,
        // then split q_b, sparse_attn, o_a, and o_b 50/50 across GPU0 and GPU1 with 1 all-reduce.
        if self.tp2_active() {
            let l = &self.layers[li];
            let w = c.window;
            self.gemv(&l.kv, self.x.ptr, self.kvv.ptr)?;
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            let win_row_ptr = l.window.ptr + ((t % w) * hd * 2) as u64;
            self.g.launch(
                self.k["kv_norm_rope_store"],
                (1, 1, 1),
                1024,
                0,
                &[Arg::P(self.kvv.ptr), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(win_row_ptr)],
            )?;
            self.ev(li, 11)?;
            let mut n_comp_rows = 0usize;
            let mut have_latent = false;
            let mut comp_row_src = 0u64;
            let is_idx_src = compressed && c.index_sources.contains(&li);
            if compressed {
                let compress_len = (t + 1) / ratio;
                let is_src = c.kv_sources.contains(&li);
                if is_src {
                    let l = &self.layers[li];
                    if ratio == 1 {
                        self.gemv(l.comp_kv.as_ref().unwrap(), self.x.ptr, self.lat.ptr)?;
                        self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                        have_latent = true;
                    } else {
                        let (ks, ss) = l.comp_state.as_ref().unwrap();
                        let slot = t % ratio;
                        self.gemv(l.comp_kv.as_ref().unwrap(), self.x.ptr, ks.ptr + (slot * hd * 4) as u64)?;
                        self.gemv(l.comp_gate.as_ref().unwrap(), self.x.ptr, ss.ptr + (slot * hd * 4) as u64)?;
                        if (t + 1) % ratio == 0 {
                            self.g.launch(self.k["compress_pool"], (1, 1, 1), 512, 0, &[Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::P(self.lat.ptr), Arg::I(ratio as i32), Arg::I(hd as i32)])?;
                            self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                            have_latent = true;
                        }
                    }
                    self.comp_src = li;
                }
                if is_idx_src {
                    if compress_len == 0 {
                        self.topk_k = 0;
                    } else {
                        self.indexer(li, have_latent)?;
                    }
                }
                if have_latent {
                    let l = &self.layers[li];
                    self.rope(self.lat.ptr, 1, hd, true, t + 1 - ratio, false)?;
                    self.fake_fp4(self.lat.ptr, hd, 16, true)?;
                    let n = l.n_comp;
                    comp_row_src = l.comp_cache.as_ref().unwrap().ptr + (n * hd * 2) as u64;
                    self.store_bf16(self.lat.ptr, comp_row_src, hd)?;
                    self.layers[li].n_comp += 1;
                }
                n_comp_rows = self.topk_k;
            }
            // Publish qr + win_row (+ optional comp_row / comp_idx) + TP2_GO in ONE fused kernel launch.
            let (nh0, ng0, ob_c0, xdev0, aseq) = {
                let tp2 = self.tp2.as_ref().unwrap();
                (tp2.nh0, tp2.ng0, tp2.ob_c0, tp2.xdev0, tp2.attn_seq + li as u32 + 1)
            };
            let (ci_src, ci_n) = if is_idx_src && n_comp_rows > 0 {
                (self.comp_idx.ptr, n_comp_rows as i32)
            } else {
                (0, 0)
            };
            self.g.launch(
                self.k["tp2_publish"],
                (1, 1, 1),
                512,
                0,
                &[
                    Arg::P(xdev0),
                    Arg::P(self.qr.ptr),
                    Arg::I(c.q_lora as i32),
                    Arg::P(win_row_ptr),
                    Arg::I(hd as i32),
                    Arg::P(if have_latent { comp_row_src } else { 0 }),
                    Arg::P(ci_src),
                    Arg::I(ci_n),
                    Arg::I(aseq as i32),
                ],
            )?;
            self.ev(li, 12)?;

            // GPU0 lower-half q_b (heads 0..nh0) + RoPE.
            let l = &self.layers[li];
            self.gemv_rows(&l.q_b, 0, nh0 * hd, self.qr.ptr, self.q.ptr)?;
            self.rope(self.q.ptr, nh0, hd, compressed, t, false)?;
            self.ev(li, 13)?;

            // GPU0 lower-half sparse attention (nh0 = 32 heads) + merged inverse RoPE + fake FP8.
            let l = &self.layers[li];
            let comp_ptr = if n_comp_rows > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
            let s = self.attn_splits(hd, w + n_comp_rows)?;
            let scale = 1.0 / (hd as f32).sqrt();
            let tile_k = if self.attn_tile75 && hd == 512 { "sparse_attn_tile75" } else { "sparse_attn_tile" };
            self.g.launch(
                self.k[tile_k],
                (1, (nh0 / 16) as u32, s as u32),
                256,
                0,
                &[Arg::P(self.q.ptr), Arg::P(l.window.ptr), Arg::P(self.tokp.ptr), Arg::I(w as i32), Arg::P(comp_ptr), Arg::P(self.comp_idx.ptr), Arg::I(n_comp_rows as i32), Arg::P(self.attn_part.ptr), Arg::I(nh0 as i32), Arg::I(hd as i32), Arg::F(scale)],
            )?;
            self.ev(li, 14)?;
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(
                self.k["sparse_attn_merge_rf"],
                (1, nh0 as u32, 1),
                (hd / 2) as u32,
                0,
                &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(self.o.ptr), Arg::I(nh0 as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32)],
            )?;

            // GPU0 lower-half o_a (groups 0..ng0) + bf16 rounding.
            let gsz = (nh0 * hd) / ng0;
            let oa_rows = ng0 * c.o_lora;
            let rounded = l.o_a.q8r && self.fuse2;
            if l.o_a.q8r {
                let (wp, sp, _) = l.o_a.ptrs(0);
                self.g.launch(
                    self.k[if rounded { "gemv_q8g_bf" } else { "gemv_q8g" }],
                    ((oa_rows as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[Arg::P(wp), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I(oa_rows as i32), Arg::I(gsz as i32), Arg::I(c.o_lora as i32), Arg::I(gsz as i32), Arg::P(sp)],
                )?;
            } else if l.o_a.q6.is_some() && c.o_lora % 16 == 0 {
                let ([lo, hi, sc, d_p], _, _) = l.o_a.planes(0);
                let (kn, rpb) = if l.o_a.ty == GType::Q5K {
                    if Self::q6_s8(oa_rows, gsz) { ("gemv_q5s8_1", 64) } else { ("gemv_q5g4_1", 16) }
                } else if Self::q6_s8(oa_rows, gsz) {
                    ("gemv_q6s8", 64)
                } else {
                    ("gemv_q6g4", 16)
                };
                self.g.launch(
                    self.k[kn],
                    ((oa_rows as u32).div_ceil(rpb), 1, 1),
                    128,
                    0,
                    &[Arg::P(lo), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I(oa_rows as i32), Arg::I(gsz as i32), Arg::I(1), Arg::I(gsz as i32), Arg::I(oa_rows as i32), Arg::P(hi), Arg::P(sc), Arg::P(d_p), Arg::I(c.o_lora as i32), Arg::I(gsz as i32)],
                )?;
            } else {
                for gi in 0..ng0 {
                    self.gemv_rows(&l.o_a, gi * c.o_lora, c.o_lora, self.o.ptr + (gi * gsz * 4) as u64, self.r.ptr + (gi * c.o_lora * 4) as u64)?;
                }
            }
            if !rounded {
                self.g.launch(self.k["round_bf16"], ((oa_rows as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.r.ptr), Arg::I(oa_rows as i32)])?;
            }

            // GPU0 lower-half o_b (cols 0..ob_c0), wait for GPU1 upper-half a1, add into self.a.
            self.gemv_col_end(&l.o_b, self.r.ptr, self.a.ptr, ob_c0)?;
            self.flag_wait(xdev0 + tp2::TP2_DONE, aseq)?;
            return self.g.launch(
                self.k["add_inplace_vol"],
                ((d as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(self.a.ptr), Arg::P(xdev0 + tp2::TP2_A1), Arg::I(d as i32)],
            );
        }
        // DSX_PAR_ATTN: the kv / compressor / indexer branch (inputs x and qr, needed first by sparse attention) runs on the
        // par stream while the main stream runs q_b; joined before sparse attention
        let par_attn = self.par_attn;
        if par_attn {
            self.g.par_after_main(self.attn_fork)?;
        }
        // q_b's RoPE in the GEMV's epilogue (gemv_q8r1_rope) when q_b is the one-row-per-warp Q8_0 one
        let qb = &l.q_b;
        // off by default (DSX_QB_ROPE=1): on sm_86 its rotation differs from rope by 1 ulp in ~700 of 4096 values
        // (bench/qb_rope.cu on the 3090; exact on the 5090), and window 35's adapt-0 KL moved 0.160876 -> 0.170395
        if lora.is_none() && self.qb_rope && self.fuse3 && self.q8r1 && qb.ty == GType::Q8_0 && qb.q8r && !qb.act_fp8 && qb.rows >= 2048 && qb.rows % 4 == 0 && hd % 4 == 0 {
            let (wp, sp, _) = qb.ptrs(0);
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["gemv_q8r1_rope"], ((qb.rows / 4) as u32, 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.qr.ptr), Arg::P(self.q.ptr), Arg::I(qb.rows as i32), Arg::I(qb.cols as i32), Arg::P(sp), Arg::P(f.ptr), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I(t as i32)])?;
        } else {
            self.gemv(&l.q_b, self.qr.ptr, self.q.ptr)?;
            if let Some(lo) = &lora {
                self.lora_add(&lo.wq_b, self.qr.ptr, c.q_lora, false, self.q.ptr, nh * hd, 1, looped::Z_WQB, lo.scale)?;
            }
            self.rope(self.q.ptr, nh, hd, compressed, t, false)?;
        }
        self.ev(li, 11)?;
        if par_attn {
            // every launch below goes to the par stream until the swap back
            std::mem::swap(&mut self.g.stream, &mut self.g.par);
        }
        let l = &self.layers[li];
        self.gemv(&l.kv, self.x.ptr, self.kvv.ptr)?;
        if let Some(lo) = &lora {
            self.lora_add(&lo.wkv, self.x.ptr, d, false, self.kvv.ptr, hd, 1, looped::Z_WKV, lo.scale)?;
        }
        let w = c.window;
        // rmsnorm + rope + fake FP8 + bf16 into the window slot, one launch
        let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
        self.g.launch(self.k["kv_norm_rope_store"], (1, 1, 1), 1024, 0, &[Arg::P(self.kvv.ptr), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(l.window.ptr + ((t % w) * hd * 2) as u64)])?;
        self.ev(li, 12)?;
        let mut n_comp_rows = 0usize;
        if compressed {
            let compress_len = (t + 1) / ratio;
            let is_src = c.kv_sources.contains(&li);
            let mut have_latent = false;
            if is_src {
                let l = &self.layers[li];
                if ratio == 1 {
                    self.gemv(l.comp_kv.as_ref().unwrap(), self.x.ptr, self.lat.ptr)?;
                    self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                    have_latent = true;
                } else {
                    let (ks, ss) = l.comp_state.as_ref().unwrap();
                    let slot = t % ratio;
                    self.gemv(l.comp_kv.as_ref().unwrap(), self.x.ptr, ks.ptr + (slot * hd * 4) as u64)?;
                    self.gemv(l.comp_gate.as_ref().unwrap(), self.x.ptr, ss.ptr + (slot * hd * 4) as u64)?;
                    if (t + 1) % ratio == 0 {
                        self.g.launch(self.k["compress_pool"], (1, 1, 1), 512, 0, &[Arg::P(ks.ptr), Arg::P(ss.ptr), Arg::P(self.lat.ptr), Arg::I(ratio as i32), Arg::I(hd as i32)])?;
                        self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                        have_latent = true;
                    }
                }
                self.comp_src = li;
            }
            if c.index_sources.contains(&li) {
                if compress_len == 0 {
                    self.topk_k = 0;
                } else {
                    self.indexer(li, have_latent)?;
                }
            }
            if have_latent {
                let l = &self.layers[li];
                self.rope(self.lat.ptr, 1, hd, true, t + 1 - ratio, false)?;
                self.fake_fp4(self.lat.ptr, hd, 16, true)?;
                let n = l.n_comp;
                self.store_bf16(self.lat.ptr, l.comp_cache.as_ref().unwrap().ptr + (n * hd * 2) as u64, hd)?;
                self.layers[li].n_comp += 1;
            }
            n_comp_rows = self.topk_k;
        }
        if par_attn {
            std::mem::swap(&mut self.g.stream, &mut self.g.par);
            self.g.record_par(self.attn_join)?;
            self.g.wait(self.attn_join, false)?;
        }
        self.ev(li, 13)?;
        let l = &self.layers[li];
        let comp_ptr = if n_comp_rows > 0 { self.layers[self.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
        // the merge, the inverse RoPE and fake FP8 in one launch (sparse_attn_merge_rf) when the shapes fit it
        let fuse3 = self.fuse3 && hd == 512 && std::env::var_os("DSX_OLD_ATTN").is_none() && lora.is_none();
        if fuse3 {
            let s = self.attn_splits(hd, w + n_comp_rows)?;
            let scale = 1.0 / (hd as f32).sqrt();
            let tile_k = if self.attn_tile75 && hd == 512 { "sparse_attn_tile75" } else { "sparse_attn_tile" };
            self.g.launch(self.k[tile_k], (1, (nh / 16) as u32, s as u32), 256, 0, &[Arg::P(self.q.ptr), Arg::P(l.window.ptr), Arg::P(self.tokp.ptr), Arg::I(w as i32), Arg::P(comp_ptr), Arg::P(self.comp_idx.ptr), Arg::I(n_comp_rows as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)])?;
            self.ev(li, 14)?;
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            self.g.launch(self.k["sparse_attn_merge_rf"], (1, nh as u32, 1), (hd / 2) as u32, 0, &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(self.o.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32)])?;
        } else {
            self.sparse_attn_small(1, self.q.ptr, l.window.ptr, self.tokp.ptr, w, comp_ptr, self.comp_idx.ptr, n_comp_rows, l.sinks.ptr, self.o.ptr)?;
            self.ev(li, 14)?;
            self.rope(self.o.ptr, nh, hd, compressed, t, true)?;
            if let Some(lo) = &lora {
                // wo_a's LoRA reads the attention output before its FP8 rounding (the adapter's grouped input)
                self.lora_down(&lo.wo_a, self.o.ptr, nh * hd, false, 1, looped::Z_WOA)?;
            }
            self.fake_fp8(self.o.ptr, nh * hd)?;
        }
        let gsz = nh * hd / c.o_groups;
        // wo_a's bf16 rounding inside the GEMV (gemv_q8g_bf) when it is the Q8_0 one
        let rounded = l.o_a.q8r && self.fuse2 && lora.is_none();
        if l.o_a.q8r {
            let (wp, sp, _) = l.o_a.ptrs(0);
            self.g.launch(self.k[if rounded { "gemv_q8g_bf" } else { "gemv_q8g" }], (((c.o_groups * c.o_lora) as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I((c.o_groups * c.o_lora) as i32), Arg::I(gsz as i32), Arg::I(c.o_lora as i32), Arg::I(gsz as i32), Arg::P(sp)])?;
        } else if l.o_a.q6.is_some() && c.o_lora % 16 == 0 {
            // 6-bit / 5-bit planes: every group in one launch (group gi's rows read o's slice gi)
            let ([lo, hi, sc, d], _, _) = l.o_a.planes(0);
            let rows = c.o_groups * c.o_lora;
            let (kn, rpb) = if l.o_a.ty == GType::Q5K {
                if Self::q6_s8(rows, gsz) { ("gemv_q5s8_1", 64) } else { ("gemv_q5g4_1", 16) }
            } else if Self::q6_s8(rows, gsz) {
                ("gemv_q6s8", 64)
            } else {
                ("gemv_q6g4", 16)
            };
            self.g.launch(
                self.k[kn],
                ((rows as u32).div_ceil(rpb), 1, 1),
                128,
                0,
                &[Arg::P(lo), Arg::P(self.o.ptr), Arg::P(self.r.ptr), Arg::I(rows as i32), Arg::I(gsz as i32), Arg::I(1), Arg::I(gsz as i32), Arg::I(rows as i32), Arg::P(hi), Arg::P(sc), Arg::P(d), Arg::I(c.o_lora as i32), Arg::I(gsz as i32)],
            )?;
        } else {
            for gi in 0..c.o_groups {
                self.gemv_rows(&l.o_a, gi * c.o_lora, c.o_lora, self.o.ptr + (gi * gsz * 4) as u64, self.r.ptr + (gi * c.o_lora * 4) as u64)?;
            }
        }
        if let Some(lo) = &lora {
            self.lora_up(&lo.wo_a, self.r.ptr, c.o_groups * c.o_lora, 1, looped::Z_WOA, lo.scale)?;
        }
        if !rounded {
            self.g.launch(self.k["round_bf16"], (((c.o_groups * c.o_lora) as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.r.ptr), Arg::I((c.o_groups * c.o_lora) as i32)])?;
        }
        // o_b with the attention half's hc_post in its epilogue (gemv_q8r1_post)
        let ob = &l.o_b;
        if let Some(lo) = &lora {
            self.gemv(&l.o_b, self.r.ptr, self.a.ptr)?;
            return self.lora_add(&lo.wo_b, self.r.ptr, c.o_groups * c.o_lora, false, self.a.ptr, d, 1, looped::Z_WOB, lo.scale);
        }
        if self.fuse4 && self.q8r1 && ob.ty == GType::Q8_0 && ob.q8r && !ob.act_fp8 && ob.rows >= 2048 && ob.rows == c.dim {
            let (wp, sp, _) = ob.ptrs(0);
            let (rows, cols) = (ob.rows, ob.cols);
            self.hc_join_main()?;
            self.g.launch(self.k["gemv_q8r1_post"], ((rows as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(wp), Arg::P(self.r.ptr), Arg::P(self.a.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::P(sp), Arg::P(self.h.ptr), Arg::P(self.mix_a.ptr)])?;
            self.post_attn_done = true;
            return Ok(());
        }
        self.gemv(&l.o_b, self.r.ptr, self.a.ptr)
    }

    fn indexer(&mut self, li: usize, have_latent: bool) -> Result<()> {
        let m = self.m;
        let c = &m.cfg;
        let t = self.pos;
        let ratio = m.layers[li].ratio;
        let (id, nh) = (c.idx_dim, c.idx_heads);
        let owns_k = c.kv_sources.contains(&li);
        if owns_k {
            if have_latent {
                let l = &self.layers[li];
                self.gemv(l.idx_k.as_ref().unwrap(), self.lat.ptr, self.tmp.ptr)?;
                self.rmsnorm(self.tmp.ptr, l.idx_k_norm.as_ref().unwrap(), self.tmp.ptr, id, false)?;
                self.rope(self.tmp.ptr, 1, id, true, t + 1 - ratio, false)?;
                self.fake_fp4(self.tmp.ptr, id, 32, false)?;
                let n = l.n_idx;
                self.store_bf16(self.tmp.ptr, l.idx_cache.as_ref().unwrap().ptr + (n * id * 2) as u64, id)?;
                self.layers[li].n_idx += 1;
            }
            self.idxk_src = li;
        }
        let l = &self.layers[li];
        self.gemv(l.idx_q_b.as_ref().unwrap(), self.qr.ptr, self.iq.ptr)?;
        self.rope(self.iq.ptr, nh, id, true, t, false)?;
        self.fake_fp4(self.iq.ptr, nh * id, 32, false)?;
        self.gemv(l.idx_proj.as_ref().unwrap(), self.x.ptr, self.iw.ptr)?;
        let wscale = (id as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (1, 1, 1), 32, 0, &[Arg::P(self.iw.ptr), Arg::I(nh as i32), Arg::F(wscale)])?;
        let end = (t + 1) / ratio;
        let nvis = self.tokp.ptr + 4 * (c.window + if ratio == 1 { 0 } else { 1 }) as u64;
        let kc = self.layers[self.idxk_src].idx_cache.as_ref().unwrap().ptr;
        self.g.launch(
            self.k["indexer_score"],
            ((end as u32).div_ceil(8), 1, 1),
            256,
            0,
            &[Arg::P(self.iq.ptr), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::I(nh as i32), Arg::I(id as i32)],
        )?;
        let rows = crate::topk::Rows { scores: self.score.ptr, lds: end, rows: 1, ns: 0, n_max: end };
        if li == c.cand_layer {
            self.topk.blocks(&self.g, &rows, c.cand_block, c.cand_blocks, self.keep.ptr, end.div_ceil(c.cand_block), self.topk_scratch.ptr)?;
        }
        let mask = if li > c.cand_layer { self.keep.ptr } else { 0 };
        self.topk.topk(&self.g, &rows, c.idx_topk, mask, end.div_ceil(c.cand_block), c.cand_block, self.comp_idx.ptr, c.idx_topk, self.topk_scratch.ptr)?;
        self.topk_k = c.idx_topk.min(end);
        Ok(())
    }

    #[allow(dead_code)]
    fn indexer_cpu_topk(&mut self, li: usize, end: usize) -> Result<()> {
        let c = &self.m.cfg;
        let mut score: Vec<f32> = self.g.download(self.score.ptr, end)?;
        // top-k on the CPU for now (the same selection as the reference)
        if li == c.cand_layer {
            let bs = c.cand_block;
            let nb = end.div_ceil(bs);
            let mut bscore: Vec<f32> = (0..nb).map(|b| score[b * bs..((b + 1) * bs).min(end)].iter().cloned().fold(f32::NEG_INFINITY, f32::max)).collect();
            bscore[(end - 1) / bs] = f32::INFINITY;
            let mut order: Vec<usize> = (0..nb).collect();
            order.sort_by(|&a, &b| bscore[b].partial_cmp(&bscore[a]).unwrap());
            let mut keep = vec![false; end];
            for &b in order.iter().take(c.cand_blocks.min(nb)) {
                if bscore[b] > f32::NEG_INFINITY {
                    for i in b * bs..((b + 1) * bs).min(end) {
                        keep[i] = true;
                    }
                }
            }
            self.candidates = keep;
        } else if li > c.cand_layer {
            for (s, v) in score.iter_mut().enumerate() {
                if !self.candidates.get(s).copied().unwrap_or(false) {
                    *v = f32::NEG_INFINITY;
                }
            }
        }
        let k = c.idx_topk.min(end);
        let mut order: Vec<usize> = (0..end).collect();
        order.sort_by(|&a, &b| score[b].partial_cmp(&score[a]).unwrap().then(a.cmp(&b)));
        let mut idx: Vec<usize> = order[..k].to_vec();
        idx.sort();
        let rows: Vec<i32> = idx.iter().map(|&i| if score[i] > f32::NEG_INFINITY { i as i32 } else { -1 }).collect();
        self.g.htod_sync(self.comp_idx.ptr, &rows)?;
        self.topk_k = rows.len();
        Ok(())
    }

    fn moe(&mut self, li: usize) -> Result<()> {
        anyhow::ensure!(!self.m.cfg.expert_rot[li], "layer {li}: rotated experts run on the handoff path only (the serial reference path doesn't rotate)");
        // router + shared expert on the GPU; routed experts on the CPU (reference matvec for now)
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        let l = &self.layers[li];
        self.gemv(&l.gate_w, self.x.ptr, self.tmp.ptr)?;
        let idx_buf = self.tmp2.ptr; // [k] i32 then [k] f32
        self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(idx_buf), Arg::P(idx_buf + 64), Arg::I(c.n_experts as i32), Arg::I(c.top_k as i32), Arg::F(c.route_scale), Arg::P(self.bonus_ptr(li))])?;
        // shared expert
        let inter = c.inter;
        let (g_ptr, u_ptr, hm) = (self.tmp.ptr, self.tmp.ptr + (inter * 4) as u64, self.tmp.ptr + (2 * inter * 4) as u64);
        self.gemv(&l.sh_gate, self.x.ptr, g_ptr)?;
        self.gemv(&l.sh_up, self.x.ptr, u_ptr)?;
        self.g.launch(self.k["swiglu"], ((inter as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(g_ptr), Arg::P(u_ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(hm), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        self.gemv(&l.sh_down, hm, self.a.ptr)?;
        // routed experts on the CPU
        let sel: Vec<i32> = self.g.download(idx_buf, c.top_k)?;
        if std::env::var_os("DSX_ROUTES").is_some() && self.pos < 4 {
            eprintln!("gpu p{} l{li} {:?}", self.pos, sel);
        }
        if let Ok(path) = std::env::var("DSX_LOG_ROUTES") {
            // one line per (position, layer): the picks, for offline expert-overlap / hotness statistics
            use std::io::Write;
            let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
            writeln!(f, "{} {} {:?}", self.pos, li, sel)?;
        }
        let wts: Vec<f32> = self.g.download(idx_buf + 64, c.top_k)?;
        let x: Vec<f32> = self.g.download(self.x.ptr, d)?;
        let ml = &m.layers[li];
        // split the picks: aux stores, main GPU store, CPU
        let (mut l0, mut l1, mut lc) = (vec![], vec![vec![]; self.aux.len()], vec![]);
        for (j, &e) in sel.iter().enumerate() {
            let e = e as usize;
            if let Some(i) = self.aux.iter().position(|a| a.exp.has(li, e)) {
                l1[i].push((e, wts[j]));
            } else if self.exp0.as_ref().is_some_and(|s| s.has(li, e)) {
                l0.push((e, wts[j]));
            } else {
                lc.push((e, wts[j]));
            }
        }
        self.n_routed[0] += l0.len();
        self.n_routed[1] += l1.iter().map(|v| v.len()).sum::<usize>();
        self.n_routed[2] += lc.len();
        let mut out1 = vec![vec![0f32; d]; self.aux.len()];
        for ((a, li1), o1) in self.aux.iter().zip(&l1).zip(out1.iter_mut()) {
            if !li1.is_empty() {
                a.g.htod(a.exp.x.ptr, &x)?;
                a.exp.run(&a.g, li, li1, a.exp.x.ptr, a.exp.out.ptr)?;
                a.g.dtoh(o1, a.exp.out.ptr)?;
            }
        }
        if !l0.is_empty() {
            self.exp0.as_ref().unwrap().run(&self.g, li, &l0, self.x.ptr, self.out0.ptr)?;
        }
        let mut y = vec![0f32; d];
        let te = std::time::Instant::now();
        if let Some(cm) = self.cpu_moe.as_mut() {
            let ex: Vec<crate::cpu::moe::ExpertW> = lc
                .iter()
                .map(|&(e, _)| {
                    let x = &ml.experts[e];
                    crate::cpu::moe::ExpertW { gu: x.gate.ty, gate: x.gate.bytes(), up: x.up.bytes(), dn: x.down.ty, down: x.down.bytes() }
                })
                .collect();
            let w: Vec<f32> = lc.iter().map(|&(_, w)| w).collect();
            cm.forward(&ex, d, &x, 1, &w, &mut y);
        } else {
            for &(e, wt) in &lc {
                let ex = &ml.experts[e];
                let mut gv = vec![0f32; inter];
                let mut uv = vec![0f32; inter];
                matvec(&ex.gate, &x, &mut gv);
                matvec(&ex.up, &x, &mut uv);
                let lim = c.swiglu_limit;
                let hmid: Vec<f32> = gv.iter().zip(&uv).map(|(&g, &u)| round_bf16(silu(g.min(lim)) * u.clamp(-lim, lim) * wt)).collect();
                let mut o = vec![0f32; d];
                matvec(&ex.down, &hmid, &mut o);
                for i in 0..d {
                    y[i] += o[i];
                }
            }
        }
        self.t_experts += te.elapsed().as_secs_f64();
        for (a, li1) in self.aux.iter().zip(&l1) {
            if !li1.is_empty() {
                a.g.sync()?;
            }
        }
        self.g.bind();
        // shared + GPU0 experts are on the device; add the host parts, then bf16 like the reference
        let sh: Vec<f32> = self.g.download(self.a.ptr, d)?;
        let o0: Vec<f32> = if l0.is_empty() { vec![0f32; d] } else { self.g.download(self.out0.ptr, d)? };
        let out: Vec<f32> = (0..d).map(|i| round_bf16(y[i] + sh[i] + o0[i] + out1.iter().map(|o| o[i]).sum::<f32>())).collect();
        self.g.htod_sync(self.a.ptr, &out)?;
        let _ = dot;
        Ok(())
    }

    fn mark(&mut self, t: &mut std::time::Instant, name: &'static str) -> Result<()> {
        if self.prof.is_some() && !self.prof_host {
            self.g.sync()?;
            let e = t.elapsed().as_secs_f64();
            *self.prof.as_mut().unwrap().entry(name).or_default() += e;
            *t = std::time::Instant::now();
        }
        Ok(())
    }

    /// DSpark: from now on every `step` (row 0) and every verify pass (row t per token) copies the residual entering
    /// each of `layers` aside ([layer][MAXT][hc][dim]); `main_hidden` and DsparkGpu::observe_row read it.
    pub fn capture_hidden(&mut self, layers: &[usize]) -> Result<()> {
        let c = &self.m.cfg;
        self.hid_buf = if layers.is_empty() { None } else { Some(self.g.alloc(layers.len() * crate::handoff::MAXT * c.hc * c.dim * 4)?) };
        self.hid_pre = if layers.is_empty() || self.pb.is_none() { None } else { Some(self.g.alloc(layers.len() * c.window * c.hc * c.dim * 4)?) };
        self.hid_pre_span = (0, 0);
        self.hid_layers = layers.to_vec();
        Ok(())
    }

    /// The last step's captured residuals as DSpark's `main_hidden`: per layer the mean over the hc streams, BF16-rounded.
    pub fn main_hidden(&self) -> Result<Vec<f32>> {
        let (c, b) = (&self.m.cfg, self.hid_buf.as_ref().context("capture_hidden not called")?);
        let (d, hc) = (c.dim, c.hc);
        let raw: Vec<f32> = self.g.download(b.ptr, self.hid_layers.len() * crate::handoff::MAXT * hc * d)?;
        Ok(raw
            .chunks(crate::handoff::MAXT * hc * d)
            .map(|c| &c[..hc * d])
            .flat_map(|h| (0..d).map(move |i| crate::numerics::round_bf16((0..hc).map(|k| h[k * d + i]).sum::<f32>() / hc as f32)))
            .collect())
    }

    /// After a speculative verify pass and `keep(k)`: the between-token work `step` does after its logits (expert
    /// exchanges, tiering moves and bookkeeping), so placement keeps adapting while most tokens come from passes.
    pub fn after_pass(&mut self, k: usize) -> Result<()> {
        self.tier_tokens += k as u64;
        if self.adapt > 0 || self.tier_swap {
            self.adapt_commit()?;
            if self.adapt > 0 {
                self.adapt_step()?;
            }
        }
        if self.tier_swap && self.tier_tokens % crate::tier::WORK_MOVE_EVERY < k as u64 {
            self.tier_step_logged(false);
        }
        self.tier_collect()?;
        if let Some(w) = self.worker.as_ref() {
            for (i, v) in self.adapt_flags.drain(..) {
                w.on_cpu[i].store(v, std::sync::atomic::Ordering::Relaxed);
            }
        }
        Ok(())
    }

    /// One decode token: the next-token logits (the whole vocabulary, downloaded). A caller that only needs the greedy
    /// token uses `step_argmax`.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.step_core(token, false, |s| {
            let l = s.g.download::<f32>(s.logits.ptr, s.m.cfg.vocab)?;
            Ok((l.iter().any(|v| !v.is_finite()), l))
        })
    }

    /// `step` for greedy decoding: the id of the highest logit (the lowest id among equal ones, as `dsp_argmax_add`)
    /// without the vocabulary download or any CPU scan. The logits stay in `self.logits`; argmax_f32 reduces them in the
    /// stream and 8 bytes reach pinned memory. The layers, adapt and tiering are `step`'s, bit for bit.
    pub fn step_argmax(&mut self, token: u32) -> Result<u32> {
        self.step_core(token, true, |s| {
            let r = s.step_host.as_slice::<u32>();
            Ok((r[1] != 0, r[0]))
        })
    }

    /// `step`'s body. `argmax` adds argmax_f32 + an 8-byte copy to the stream after the head; `read` runs once the GPU is
    /// done (adapt's early scan overlaps the wait) and returns (any non-finite logit, the result).
    fn step_core<T>(&mut self, token: u32, argmax: bool, read: impl FnOnce(&mut Self) -> Result<(bool, T)>) -> Result<T> {
        // the decode thread may not be the one that built the model (a server hands it to its engine thread): once per thread
        crate::cpu::pool::ensure_normal_priority();
        let t_step = std::time::Instant::now();
        // DSX_EVPROF: the token starts here on an idle stream (the previous step ended in a sync); the caller's time since
        // the previous step returned is a stage of its own (a pause over a second is an idle server or a prompt, not a gap)
        self.ev(0, 15)?;
        if let (Some((last, last_pos)), Some(p)) = (self.ev_last_end, self.evprof.as_mut()) {
            let gap = t_step.duration_since(last).as_secs_f64();
            if last_pos == self.pos && p.get("steps").is_some_and(|&s| s > 0.0) && gap < 1.0 {
                *p.entry(EV_GAP).or_default() += gap * 1e3;
            }
        }
        // DSX_ADAPT_EARLY=1: scan and start replacements before the sync (off: window 30 measured the same swap count but
        // CPU picks 22.9 -> 26.2% and KL 0.151 -> 0.159; cause not found yet)
        let early = adapt_early();
        // tiering: time one layer's expert kernels every SAMPLE_EVERY tokens
        self.tier_tokens += 1;
        self.tier_sample = (self.tier.is_some() && self.tier_tokens % crate::tier::SAMPLE_EVERY == 0)
            .then_some((self.tier_tokens / crate::tier::SAMPLE_EVERY) as usize % self.m.cfg.n_layers);
        let r = self.step_inner(token, argmax);
        // also after a failed walk: the aux-enqueue thread must be idle before anything below touches GPU1 (events, adapt,
        // tiering) or an error drops the model's buffers under it
        let joined = self.aux_join();
        let r = r.and(joined).and_then(|()| {
            let t = std::time::Instant::now();
            if self.adapt > 0 && early {
                self.adapt_step()?;
            }
            self.adapt_s += t.elapsed().as_secs_f64();
            // the GPU's own time is in the stage events; what follows the wait is the host's
            self.g.sync()?;
            let t = std::time::Instant::now();
            let (bad, out) = read(self)?;
            self.ev_add(EV_READBACK, t.elapsed());
            let t = std::time::Instant::now();
            if self.adapt > 0 || self.tier_swap {
                self.adapt_commit()?;
                if self.adapt > 0 && !early {
                    self.adapt_step()?;
                }
            }
            if self.tier_swap && self.tier_tokens % crate::tier::WORK_MOVE_EVERY == 0 {
                self.tier_step_logged(false);
            }
            self.tier_collect()?;
            if let Some(w) = self.worker.as_ref() {
                for (i, v) in self.adapt_flags.drain(..) {
                    w.on_cpu[i].store(v, std::sync::atomic::Ordering::Relaxed);
                }
            }
            self.adapt_s += t.elapsed().as_secs_f64();
            self.ev_add(EV_ADAPT, t.elapsed());
            Ok((bad, out))
        });
        if r.is_err() {
            // a copy out of `step_host` (or into it) may still be queued: the next step's prologue must not overwrite it
            let _ = self.g.sync();
        }
        if matches!(&r, Ok((true, _))) && !self.warned_nan {
            self.warned_nan = true;
            eprintln!("warning: non-finite logits at position {} (token {token}); the routers fall back to valid experts", self.pos);
        }
        if r.is_ok() {
            let t = std::time::Instant::now();
            self.ev_collect()?;
            self.ev_add(EV_COLLECT, t.elapsed());
            if let Some(pg) = self.pregate.as_ref() {
                let (nl, ne, k) = (self.m.cfg.n_layers, self.m.cfg.n_experts, self.m.cfg.top_k);
                let v: Vec<i32> = self.g.download(pg.ptr, nl * 16)?;
                for l in 1..nl {
                    let (pred, act) = (&v[l * 16..l * 16 + 8], &v[l * 16 + 8..l * 16 + 8 + k]);
                    for &e in act {
                        let cpu = self.worker.as_ref().is_some_and(|w| w.on_cpu[l * ne + e as usize].load(std::sync::atomic::Ordering::Relaxed));
                        let (in6, in8) = (pred[..k].contains(&e), pred.contains(&e));
                        self.pregate_stats[0] += 1;
                        self.pregate_stats[1] += in6 as u64;
                        self.pregate_stats[2] += in8 as u64;
                        self.pregate_stats[3] += cpu as u64;
                        self.pregate_stats[4] += (cpu && in8) as u64;
                    }
                }
            }
        }
        if let Some(p) = self.prof.as_mut() {
            *p.entry("step total").or_default() += t_step.elapsed().as_secs_f64();
        }
        self.ev_last_end = Some((std::time::Instant::now(), self.pos));
        r.map(|(_, v)| v)
    }

    /// DSX_EVPROF: add host time to a stage (ms)
    fn ev_add(&mut self, stage: &'static str, d: std::time::Duration) {
        if let Some(p) = self.evprof.as_mut() {
            *p.entry(stage).or_default() += d.as_secs_f64() * 1e3;
        }
    }

    /// Enqueue one token through the head; `step_core` reads the result (`argmax`: argmax_f32's 8 bytes, else the logits).
    fn step_inner(&mut self, token: u32, argmax: bool) -> Result<()> {
        let t_enq = std::time::Instant::now();
        let m = self.m;
        let c = &m.cfg;
        let d = c.dim;
        self.g.bind();
        if self.pos + 1 > self.max_ctx {
            bail!("context full");
        }
        self.engram_hist.push(c.engram_token_map[token as usize] as i64);
        {
            let t = self.pos;
            let w = c.window;
            let hp = self.tokp_host.as_mut_slice::<i32>();
            let oldest = t % w + 1;
            for (j, i) in (oldest..w).chain(0..oldest).enumerate() {
                hp[j] = if i > t { -1 } else { i as i32 };
            }
            hp[w] = ((t + 1) / 1) as i32;
            hp[w + 1] = ((t + 1) / 2) as i32;
            self.g.htod(self.tokp.ptr, &hp[..w + 2])?;
        }
        // Hybrid Dense-TP2 needs GPU1's attention work queued for every layer: hundreds of CUDA calls (2.4 ms of host time).
        // Inline, GPU0 idled through it before its layer 0 (DSX_EVPROF stage 8: 2.84 ms/token against 0.44 without TP2). The
        // aux-enqueue thread issues it instead, right here: `tokp_host` is filled (GPU1 DMAs it when its stream reaches the
        // copy) and the embedding below, and then layer 0, start on this thread at once. GPU1's work waits on device flags,
        // so when it is queued relative to GPU0's does not matter. `aux_join` follows before `pos` moves.
        let mut aux_pending = self.worker.is_some() && !self.skip_experts;
        let aux_async = aux_pending && self.aux_enq.is_some() && self.tp2_active();
        if aux_async {
            self.aux_early(&mut aux_pending)?;
        }
        {
            // the embedding in each hc stream, and the layer-0 pre_mix (a one-hot, kept in mix_f[0..4] as the "previous ffn
            // pre"), built in pinned memory and copied in stream order: no heap vectors, no driver staging copy of a pageable
            // source and no host sync (the stream is idle: the previous step ended in a sync, so the buffer is free to reuse)
            let hb = self.step_host.as_mut_slice::<f32>();
            m.embed.dequant(token as usize, &mut hb[SH_H..SH_H + d]);
            for k in 1..c.hc {
                hb.copy_within(SH_H..SH_H + d, SH_H + k * d);
            }
            hb[SH_PRE..SH_PRE + 24].fill(0.0);
            hb[SH_PRE] = 1.0;
            self.g.htod(self.h.ptr, &hb[SH_H..SH_H + c.hc * d])?;
            self.g.htod(self.mix_f.ptr, &hb[SH_PRE..SH_PRE + 24])?;
        }
        // GPU1's work for the token is enqueued after GPU0's layer-0 attention (below): it cannot start before layer 0's
        // router publishes, and enqueueing it first (~0.15 ms of host calls) kept GPU0 idle at the token's start
        // Hybrid Dense-TP2 needs GPU1's attention work queued before layer 0 (and KV synced after prefill/restore): inline
        // here when the aux-enqueue thread is off (DSX_ASYNC_AUX_ENQUEUE=0), else it was handed over above.
        if !aux_async {
            self.aux_early(&mut aux_pending)?;
        }
        // Engram rows on persistent threads (DSX_ENGRAM_PERSIST=1) or a helper thread while layer 0 (no engram) is
        // enqueued and runs
        let mut prefetch = if let Some(eg) = &self.eng_gather {
            let th = std::time::Instant::now();
            eg.publish(&self.engram_hist);
            self.hmark(th, "host: engram publish");
            None
        } else {
            let ms: &'static Model = unsafe { std::mem::transmute::<&Model, &'static Model>(m) };
            let hist = self.engram_hist.clone();
            let (ptr, len) = (self.eng_host.host_ptr() as usize, self.eng_host.bytes / 4);
            Some(std::thread::spawn(move || {
                crate::cpu::pool::pin_to_set(&crate::cpu::pool::topology().aux);
                let out = unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, len) };
                Self::prefetch_into(ms, &hist, out)
            }))
        };
        let mut tm = std::time::Instant::now();
        // the token's walk: every layer once, or with the loop adapter the core once per pass
        for vi in 0..self.n_visits() {
            let (li, pass) = self.visit(vi);
            self.cur_visit = vi;
            self.cur_pass = pass;
            self.cur_lora = self.lp.as_ref().and_then(|g| g.lora(li, pass));
            if let Some(p) = self.lp.as_ref().and_then(|g| g.enters(vi)) {
                // a later pass starts from the anchor and the previous pass's output (the workspace entry)
                self.hc_join_main()?;
                self.loop_enter(p, self.h.ptr, self.mix_f.ptr, 1, 0)?;
            }
            self.ev(li, 0)?;
            if let Some(eidx) = c.engram_layers.iter().position(|&x| x == li) {
                if let Some(j) = prefetch.take() {
                    let tpe = std::time::Instant::now();
                    j.join().map_err(|_| anyhow::anyhow!("engram prefetch thread panicked"))??;
                    if let Some(p) = self.prof.as_mut() {
                        *p.entry("host: engram join wait").or_default() += tpe.elapsed().as_secs_f64();
                    }
                }
                if let Some(eg) = &self.eng_gather {
                    let tpe = std::time::Instant::now();
                    eg.wait(eidx)?;
                    if let Some(p) = self.prof.as_mut() {
                        *p.entry("host: engram join wait").or_default() += tpe.elapsed().as_secs_f64();
                        let (cold, t) = eg.stats(eidx);
                        *p.entry(if eidx == 0 { "host: engram gather, 1st layer" } else { "host: engram gather, later" }).or_default() += t;
                        if eidx + 1 == c.engram_layers.len() {
                            // a count, printed in the ms/token column as rows per token
                            *p.entry("engram rows not cached (n)").or_default() += cold as f64 * 1e-3;
                        }
                    }
                }
                self.engram(li, eidx)?;
                self.mark(&mut tm, "engram")?;
            }
            if let (Some(k), Some(b)) = (self.hid_layers.iter().position(|&x| x == li), self.hid_buf.as_ref()) {
                // DSpark reads the residual entering this layer's attention (after Engram), as the CPU reference
                let row = c.hc * d * 4;
                self.g.dtod(b.ptr + (k * crate::handoff::MAXT * row) as u64, self.h.ptr, row)?;
            }
            self.ev(li, 8)?;
            // attention half: mixes for this sublayer; input collapsed with the previous FFN's pre
            self.hc_pre_norm(&self.mix_f, &self.layers[li].attn_norm, true)?;
            self.hc_mixes(&self.layers[li].hc_attn, &self.mix_a)?;
            self.mark(&mut tm, "hc+norm")?;
            self.ev(li, 9)?;
            let th = std::time::Instant::now();
            if let (Some(pg), true) = (self.pregate.as_ref(), std::env::var("DSX_PREGATE").is_ok_and(|v| v == "2")) {
                // this layer's own router on its attention input (before attention): what a prefetch could know
                let l = &self.layers[li];
                let scratch = pg.ptr + (c.n_layers * 64) as u64;
                self.gemv_t(&l.gate_w, self.x.ptr, self.tmp.ptr, 1)?;
                self.g.launch(self.k["router_topk"], (1, 1, 1), 32, 0, &[Arg::P(self.tmp.ptr), Arg::P(l.gate_bias.ptr), Arg::P(pg.ptr + (li * 64) as u64), Arg::P(scratch + 32), Arg::I(c.n_experts as i32), Arg::I(8), Arg::F(c.route_scale), Arg::P(0)])?;
            }
            self.loop_swap_ring(li, pass);
            let r = self.attention(li);
            self.loop_swap_ring(li, pass);
            r?;
            if aux_pending {
                aux_pending = false;
                self.enqueue_aux(1)?;
                self.g.bind();
            }
            self.ev(li, 10)?;
            self.hmark(th, if li < 20 { "host: attention enc" } else { "host: attention dec" });
            self.mark(&mut tm, "attention")?;
            if !std::mem::take(&mut self.post_attn_done) {
                self.hc_join_main()?;
                self.g.launch(self.k["hc_post_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.a.ptr), Arg::P(self.mix_a.ptr), Arg::I(d as i32)])?;
            }
            // ffn half
            self.hc_pre_norm(&self.mix_a, &self.layers[li].ffn_norm, true)?;
            self.hc_mixes(&self.layers[li].hc_ffn, &self.mix_f)?;
            self.mark(&mut tm, "hc+norm")?;
            let th = std::time::Instant::now();
            if self.worker.is_some() { self.moe_fast(li)?; } else { self.moe(li)?; }
            self.hmark(th, if li < 20 { "host: moe enc" } else { "host: moe dec" });
            self.mark(&mut tm, "moe")?;
            if !std::mem::take(&mut self.post_ffn_done) {
                self.hc_join_main()?;
                self.g.launch(self.k["hc_post_mb"], ((d as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(self.h.ptr), Arg::P(self.a.ptr), Arg::P(self.mix_f.ptr), Arg::I(d as i32)])?;
            }
            if std::env::var_os("DSX_DUMP").is_some() && self.pos < 4 && pass == 0 {
                let h: Vec<f32> = self.g.download(self.h.ptr, c.hc * d)?;
                crate::model::dump("gpu", self.pos, li, &h);
            }
            if let Some(g) = self.lp.as_ref() {
                if vi == g.anchor_visit() {
                    self.hc_join_main()?;
                    self.loop_anchor(self.h.ptr, self.mix_f.ptr, 1)?;
                }
                if g.pass_end(vi) == Some(g.lp.passes - 1) && g.lp.cd_omega != 0.0 {
                    self.hc_join_main()?;
                    self.loop_cd(self.h.ptr, 1, 0)?;
                }
            }
        }
        (self.cur_visit, self.cur_pass, self.cur_lora) = (0, 0, None);
        self.hc_pre_norm(&self.mix_f, &self.out_norm, false)?;
        self.gemv(&self.head, self.x.ptr, self.logits.ptr)?;
        if argmax {
            // greedy: reduce the logits in the stream and copy 8 bytes to pinned memory (step_host[0..2])
            self.g.launch(self.k["argmax_f32"], (1, 1, 1), 1024, 0, &[Arg::P(self.logits.ptr), Arg::I(c.vocab as i32), Arg::P(self.amax.ptr)])?;
            self.g.dtoh_ptr(self.step_host.host_ptr(), self.amax.ptr, 8)?;
        }
        // DSX_EVPROF: the head's end, in the last visit's layer (the loop adapter's last visit is not layer n - 1)
        self.ev(self.visit(self.n_visits() - 1).0, 15)?;
        // the aux-enqueue thread reads `tp2` and `aux`, and `pos`, `seq_base` and `tp2.attn_seq` move next: its ~2.4 ms ran
        // during the layer walk, so this normally returns at once (DSX_PROF: "host: aux enqueue join wait")
        self.aux_join()?;
        self.pos += 1;
        self.seq_base += self.n_visits() as u32;
        if self.tp2_active() {
            if let Some(tp2) = self.tp2.as_mut() {
                tp2.attn_seq += c.n_layers as u32;
            }
        }
        if let Some(p) = self.prof.as_mut() {
            *p.entry("host: enqueue (no-prof only)").or_default() += t_enq.elapsed().as_secs_f64();
        }
        Ok(())
    }
}

fn adapt_early() -> bool {
    std::env::var("DSX_ADAPT_EARLY").is_ok_and(|v| v == "1")
}

/// DSX_WAVE18D (read once; default `1`): adaptive-placement swap-budget ramp on batched-decode engines. The measured
/// screen (`logs/wave18d-hw/RESULTS.md`) showed divergent B = 8 with the base budget of 8 replacements a step still
/// answering 245/1920 picks on the CPU late (step 48-63 mean 61.4 ms), 196 at 16 (+7.7% tok/s) and 187 at 32
/// (+12.5%): the swap rate, not just the cold placement, bounds how far the CPUs' share can fall. The ramp raises the
/// per-step budget to `DSX_WAVE18D_RAMP` (default 32) while the CPU answers more than `DSX_WAVE18D_HI` (0.08) of the
/// picks since the previous call, decays linearly to `adapt` at `DSX_WAVE18D_LO` (0.02), and allocates that many staging
/// buffers per adaptive store. Same-routing batches (more than 4 picks per distinct CPU expert) keep the base budget.
/// `0` keeps the base budget and stage count; `DSX_ADAPT=0` still allocates no stages and starts no swaps; single-token
/// engines (not batched decode) are not affected.
fn wave18d() -> (usize, f64, f64) {
    static ON: std::sync::OnceLock<(usize, f64, f64)> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        if std::env::var("DSX_WAVE18D").is_ok_and(|v| matches!(v.trim(), "0" | "off" | "false")) {
            return (0, 0.0, 0.0);
        }
        let num = |k: &str, d: f64| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (ramp, lo, hi) = (num("DSX_WAVE18D_RAMP", 32.0) as usize, num("DSX_WAVE18D_LO", 0.02), num("DSX_WAVE18D_HI", 0.08));
        if ramp == 0 || hi <= lo { (0, 0.0, 0.0) } else { (ramp, lo, hi) }
    })
}

/// DSX_ADAPT_SELECT=0 (read once): `adapt_step` sorts every eligible candidate and every resident by score, as it did before it kept only the few
/// it can use (the A/B baseline). Default: `keep_best`.
fn adapt_select() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DSX_ADAPT_SELECT").map_or(true, |v| v != "0"))
}

/// The `k` best of a stream, kept in `v` best first (`by`: `Less` = ranks before): `x` goes after every kept element that ranks before it or ties
/// with it, then the worst past `k` drops. O(1) for an element that does not make it, O(k) for one that does; `v` ends as the first `k` of a
/// stable sort of the stream.
fn keep_best<T>(v: &mut Vec<T>, k: usize, x: T, by: impl Fn(&T, &T) -> std::cmp::Ordering) {
    if k == 0 || (v.len() == k && by(&x, &v[k - 1]) != std::cmp::Ordering::Less) {
        return;
    }
    let at = v.partition_point(|y| by(y, &x) != std::cmp::Ordering::Greater);
    v.insert(at, x);
    v.truncate(k);
}

#[cfg(test)]
mod keep_best_tests {
    use super::keep_best;

    #[test]
    fn keeps_the_first_k_of_a_stable_sort() {
        let mut s = 7u64;
        for k in [1usize, 3, 8, 32] {
            for n in [0usize, 1, 5, 40, 500] {
                let xs: Vec<(u32, usize)> = (0..n)
                    .map(|i| {
                        s ^= s << 13;
                        s ^= s >> 7;
                        s ^= s << 17;
                        ((s % 9) as u32, i)
                    })
                    .collect();
                let mut got = vec![];
                for &x in &xs {
                    keep_best(&mut got, k, x, |a, b| b.0.cmp(&a.0));
                }
                let mut want = xs.clone();
                want.sort_by(|a, b| b.0.cmp(&a.0));
                want.truncate(k);
                assert_eq!(got, want, "k {k} n {n}");
            }
        }
        let mut none: Vec<i32> = vec![];
        keep_best(&mut none, 0, 1, |a, b| a.cmp(b));
        assert!(none.is_empty());
    }
}

/// What a batched decode step (batch.rs) hands `moe_fast_rows` so DSX_DEFER can add each row's deferred CPU experts to
/// that row's own residual: `h` [t][hc * dim] f32, and `prev_mix` [t][24] f32, the previous layer's ffn mixes (post
/// weights at +4). The step alternates two mix buffers by layer, so these are still intact one layer later.
#[derive(Clone, Copy)]
pub(crate) struct RowResidual {
    pub h: u64,
    pub prev_mix: u64,
    /// this layer's ffn mixes [t][24] f32 (`mix_f(li)`): the closing hc_post's weights, which `combine_post_rows` applies in the combine launch
    pub mix: u64,
    /// the rows of `x` whose f16 copy `actq` holds already (the ffn pre-norm launch made it); the shared expert's first GEMM takes it
    pub x_act: ActRows,
    /// Wave 19B `comb`: device scratch the layer's exchange slots can be staged in (the step's `scratch.o`, dead after
    /// o_b until the next layer's attention), its bytes, and whether `deferred` holds for this step's rows
    pub stage: u64,
    pub stage_bytes: usize,
}

/// byte offset of a layer's f32 routing weights after its i32 expert ids in the router scratch (`tmp2`): the ids of a full
/// batch (MAX_BATCH tokens of MAX_PICKS picks) end here, so a step of up to MAX_BATCH tokens never overlaps the two
const ROUTE_WTS_OFF: u64 = (4 * crate::handoff::MAX_BATCH * crate::handoff::MAX_PICKS) as u64;

/// most 32-row tiles of the small-T attention (window 128 + top-512 = 20); dspark.rs and tp2.rs size their partials by it
const ATTN_SPLITS: usize = 32;

/// most splits the main GPU's partials hold per token: sparse_attn_tile75 runs 16-row splits (window 128 + top-512 = 40),
/// the same 1024-row ceiling as ATTN_SPLITS x 32 rows
const ATTN_SPLITS_MAIN: usize = 64;

/// timed events per decode layer on GPU0 (DSX_EVPROF). Slots 0-14 are the layer's stages; slot 15 of layer 0 is the
/// token's start on the stream and slot 15 of the last visited layer the end of the head (outside the layer walk)
const EV_N: usize = 16;

/// `GpuModel::step_host` layout in f32 words: [0, 2) the argmax result (u32 token, u32 non-finite flag), the layer-0
/// pre-mix (24 f32) at SH_PRE, the embedding in each of the hc streams from SH_H; 256-byte aligned
const SH_PRE: usize = 64;
const SH_H: usize = 128;

/// DSX_EVPROF stages (ms per token). The layer stages and EV_NEXT come from the events of the layer walk; EV_PROLOGUE and
/// EV_HEAD from slot 15; the host ones are timed on the CPU after the GPU is done. Together (`ev_top_stages`) they add up to
/// the token's wall time, and `main.rs gen` prints what is left over.
const EV_LAYER: [&str; 7] = ["0 layer start -> moe (attn, engram, hc)", "1 router", "2 publish + GPU0 experts", "3 shared expert", "4 wait CPU experts", "5 wait aux GPUs", "6 combine"];
const EV_NEXT: &str = "7 combine -> next layer";
const EV_PROLOGUE: &str = "8 token start -> layer 0 (embed, HtoD, engram publish)";
const EV_HEAD: &str = "9 head: last combine -> logits (+argmax, 8 B copy)";
const EV_READBACK: &str = "A host: result readback after the GPU (logits dtoh + scan | argmax 8 B)";
const EV_ADAPT: &str = "B host: adapt + tier + worker flags after readback";
const EV_COLLECT: &str = "C host: DSX_EVPROF collect (profiler cost)";
const EV_GAP: &str = "D host: caller between steps (top, sampling, copies)";

/// every DSX_EVPROF stage that partitions the time of a token (the sub-stages `0a`.. and the per-layer waits are not here)
pub fn ev_top_stages() -> Vec<&'static str> {
    EV_LAYER.iter().copied().chain([EV_NEXT, EV_PROLOGUE, EV_HEAD, EV_READBACK, EV_ADAPT, EV_COLLECT, EV_GAP]).collect()
}

/// Decode state at a prompt boundary: enough to rewind there. Compressed KV and index-key caches are append-only,
/// so their row counters suffice; the window rings and the compressor's half groups are copied.
pub struct Snapshot {
    pub pos: usize,
    rings: Buf,
    states: Buf,
    counters: Vec<(usize, usize)>,
    engram_len: usize,
}

/// Per-layer geometry of the persistent KV state, taken from the runtime `Config` (no checkpoint-specific constants):
/// the window-ring bytes of every layer, the compressor carry bytes of the layers that own compressed state, and the
/// row widths of the compressed / index-key caches.
#[derive(Debug, Clone)]
pub struct StateGeometry {
    /// per layer: window ring, bf16 [window][head_dim]
    pub ring_bytes: usize,
    /// window rings: one per layer, then the loop adapter's per-pass rings (`--loop`)
    pub n_rings: usize,
    /// per layer: 0, or the compressor's kv + score carry groups (any ratio > 1)
    pub state_bytes: Vec<usize>,
    /// per layer: 0, or one compressed-cache row (bf16 [head_dim]) for the KV source layers
    pub comp_row_bytes: Vec<usize>,
    /// per layer: 0, or one index-key row (bf16 [idx_dim]) for the index-key owners
    pub idx_row_bytes: Vec<usize>,
}

impl StateGeometry {
    pub fn layers(&self) -> usize {
        self.state_bytes.len()
    }

    /// Bytes of a lightweight rewind state (window rings + compressor carry of every layer).
    pub fn rewind_bytes(&self) -> usize {
        self.ring_bytes * self.n_rings + self.state_bytes.iter().sum::<usize>()
    }

    pub fn state_total(&self) -> usize {
        self.state_bytes.iter().sum()
    }
}

/// A lightweight rewind point held in the host arena: every layer's window ring and compressor carry, the row
/// counters and the Engram history length. Compressed KV / index rows stay append-only on the device, so the counters
/// describe them. Prompt checkpoints and prefix anchors share this layout; only prompt checkpoints carry logits, and
/// those live in the session entry (not here).
pub struct HostRewindState {
    pub pos: usize,
    pub counters: Vec<(usize, usize)>,
    pub engram_len: usize,
    rings: Extent,
    states: Option<Extent>,
    payload_bytes: usize,
}

impl HostRewindState {
    /// Arena bytes held by this rewind state (aligned extents).
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// Return the extents to the arena (branch invalidation, checkpoint trimming, session eviction).
    pub fn free(&self, arena: &mut HostCacheArena) {
        arena.free(self.rings);
        if let Some(s) = self.states {
            arena.free(s);
        }
    }
}

/// A complete backing state of an independent conversation lineage, parked in the host arena.
///
/// Persistent sequence state (copied): `pos`, every layer's window ring, the used compressed-cache rows, the used
/// index-key rows, the compressor carry/state, `n_comp`, `n_idx`, the full Engram token history and the raw
/// next-token logits of the live state.
///
/// Not persistent, audited before this type was added:
///
/// * `seq_base` — a monotonic handoff sequence number for the CPU/aux worker protocol. It is never rewound on a
///   session switch (the worker only needs it to advance).
/// * adaptive expert state — expert residency, replacement state, decayed usage/hotness, adapt flags and placement.
///   These follow the machine and the current token stream, not a conversation.
/// * transient buffers, rebuilt by the next request: `images` / `img_rows`, `dpost`, `post_attn_done`,
///   `post_ffn_done`, `verify_t` / `vpass` / `vsnap` / `vrows`, scratch buffers, CUDA events and the candidate /
///   top-k / prefill scratch.
///
/// Only rows actually used (`n_comp`, `n_idx`) are copied: a `max_ctx`-sized cache of another session never rides
/// along.
pub struct ParkedState {
    pub pos: usize,
    pub counters: Vec<(usize, usize)>,
    pub engram: Vec<i64>,
    /// raw model logits after the parked sequence (hesitation penalties are applied to a sampling copy only)
    pub logits: Vec<f32>,
    rings: Extent,
    states: Option<Extent>,
    /// per layer: used compressed-cache rows (None when the layer owns no compressed cache)
    comp: Vec<Option<Extent>>,
    /// per layer: used index-key rows (None when the layer owns no index cache)
    idx: Vec<Option<Extent>>,
    payload_bytes: usize,
}

impl ParkedState {
    pub fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }

    /// Return every extent to the arena.
    pub fn free(&self, arena: &mut HostCacheArena) {
        arena.free(self.rings);
        if let Some(s) = self.states {
            arena.free(s);
        }
        for e in self.comp.iter().chain(self.idx.iter()).flatten() {
            arena.free(*e);
        }
    }
}

fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

impl GpuModel<'_> {
    fn ring_bytes(&self) -> usize {
        self.m.cfg.window * self.m.cfg.head_dim * 2
    }

    /// Cumulative compressor-state offsets per layer (`layers + 1` entries). Ratios differ per layer, so a single
    /// per-layer size would truncate or overrun the carry buffers of a model that is not ratio-2 everywhere.
    fn state_offsets(&self) -> Vec<usize> {
        let hd = self.m.cfg.head_dim;
        let mut offs = Vec::with_capacity(self.layers.len() + 1);
        offs.push(0);
        for (i, l) in self.layers.iter().enumerate() {
            let ratio = self.m.layers[i].ratio.max(1);
            let bytes = if l.comp_state.is_some() { 2 * ratio * hd * 4 } else { 0 };
            offs.push(offs[i] + bytes);
        }
        offs
    }

    fn state_bytes(&self) -> usize {
        self.state_offsets().last().copied().unwrap_or(0)
    }

    /// Persistent-state geometry of this model instance.
    pub fn state_geometry(&self) -> StateGeometry {
        let c = &self.m.cfg;
        let mut state_bytes = Vec::with_capacity(self.layers.len());
        let mut comp_row_bytes = Vec::with_capacity(self.layers.len());
        let mut idx_row_bytes = Vec::with_capacity(self.layers.len());
        for (i, l) in self.layers.iter().enumerate() {
            let ratio = self.m.layers[i].ratio.max(1);
            state_bytes.push(if l.comp_state.is_some() { 2 * ratio * c.head_dim * 4 } else { 0 });
            comp_row_bytes.push(if l.comp_cache.is_some() { c.head_dim * 2 } else { 0 });
            idx_row_bytes.push(if l.idx_cache.is_some() { c.idx_dim * 2 } else { 0 });
        }
        StateGeometry { ring_bytes: self.ring_bytes(), n_rings: self.layers.len() + self.loop_rings().len(), state_bytes, comp_row_bytes, idx_row_bytes }
    }

    /// Bytes a parked copy of the current sequence needs right now (used rows only, extents aligned).
    pub fn parked_state_bytes(&self) -> usize {
        let geo = self.state_geometry();
        let mut bytes = align_up(geo.ring_bytes * geo.n_rings, crate::hostcache::EXTENT_ALIGN);
        if geo.state_total() > 0 {
            bytes += align_up(geo.state_total(), crate::hostcache::EXTENT_ALIGN);
        }
        for (i, l) in self.layers.iter().enumerate() {
            if geo.comp_row_bytes[i] > 0 && l.n_comp > 0 {
                bytes += align_up(l.n_comp * geo.comp_row_bytes[i], crate::hostcache::EXTENT_ALIGN);
            }
            if geo.idx_row_bytes[i] > 0 && l.n_idx > 0 {
                bytes += align_up(l.n_idx * geo.idx_row_bytes[i], crate::hostcache::EXTENT_ALIGN);
            }
        }
        bytes
    }

    /// Heap bytes a parked copy keeps outside the arena: the full Engram history and the raw next-token logits.
    pub fn parked_heap_bytes(&self) -> usize {
        self.engram_hist.len() * std::mem::size_of::<i64>() + self.m.cfg.vocab * std::mem::size_of::<f32>()
    }

    /// Bytes of a lightweight rewind state (the same layout for prompt checkpoints and prefix anchors).
    pub fn rewind_state_bytes(&self) -> usize {
        let geo = self.state_geometry();
        let mut bytes = align_up(geo.ring_bytes * geo.n_rings, crate::hostcache::EXTENT_ALIGN);
        if geo.state_total() > 0 {
            bytes += align_up(geo.state_total(), crate::hostcache::EXTENT_ALIGN);
        }
        bytes
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// whether `verify` / `verify_spec` can run: they need the CPU expert worker (the decode handoff) and prefill buffers
    /// of at least MAXT rows (a verify pass is one prefill chunk of up to MAXT tokens)
    pub fn can_verify(&self) -> bool {
        self.worker.is_some() && self.pb.as_ref().is_some_and(|b| b.tmax >= crate::handoff::MAXT)
    }

    pub fn snapshot(&self) -> Result<Snapshot> {
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        let nl = self.layers.len();
        let rings = self.g.alloc(rb * (nl + self.loop_rings().len()))?;
        let states = self.g.alloc(self.state_bytes())?;
        for (i, l) in self.layers.iter().enumerate() {
            self.g.dtod(rings.ptr + (i * rb) as u64, l.window.ptr, rb)?;
            if let Some((k, s)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(states.ptr + offs[i] as u64, k.ptr, per)?;
                self.g.dtod(states.ptr + (offs[i] + per) as u64, s.ptr, per)?;
            }
        }
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(rings.ptr + ((nl + j) * rb) as u64, r.ptr, rb)?;
        }
        self.g.sync()?;
        Ok(Snapshot { pos: self.pos, rings, states, counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(), engram_len: self.engram_hist.len() })
    }

    /// The logits left by the last decode `step`: next-token logits after the cached generated tail. Prefill writes its
    /// boundary logits into `PrefillBufs`, so callers must use a saved prompt-boundary checkpoint for that case.
    pub fn read_logits(&self) -> Result<Vec<f32>> {
        self.g.download::<f32>(self.logits.ptr, self.m.cfg.vocab)
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.dtod(l.window.ptr, s.rings.ptr + (i * rb) as u64, rb)?;
            if let Some((k, st)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(k.ptr, s.states.ptr + offs[i] as u64, per)?;
                self.g.dtod(st.ptr, s.states.ptr + (offs[i] + per) as u64, per)?;
            }
            (l.n_comp, l.n_idx) = s.counters[i];
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(r.ptr, s.rings.ptr + ((nl + j) * rb) as u64, rb)?;
        }
        self.engram_hist.truncate(s.engram_len);
        self.pos = s.pos;
        self.topk_k = 0;
        self.mark_tp2_kv_dirty();
        self.g.sync()
    }

    /// Copy the decode state into `s` (buffers reused): verify_spec's rewind point.
    fn snapshot_into(&self, s: &mut Snapshot) -> Result<()> {
        let rb = self.ring_bytes();
        let offs = self.state_offsets();
        for (i, l) in self.layers.iter().enumerate() {
            self.g.dtod(s.rings.ptr + (i * rb) as u64, l.window.ptr, rb)?;
            if let Some((k, st)) = &l.comp_state {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                self.g.dtod(s.states.ptr + offs[i] as u64, k.ptr, per)?;
                self.g.dtod(s.states.ptr + (offs[i] + per) as u64, st.ptr, per)?;
            }
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.dtod(s.rings.ptr + ((nl + j) * rb) as u64, r.ptr, rb)?;
        }
        s.counters = self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect();
        s.engram_len = self.engram_hist.len();
        s.pos = self.pos;
        Ok(())
    }

    /// Capture a lightweight rewind point into the host arena. All copies are enqueued on the engine stream and the
    /// stream is synchronized once before returning, so the arena bytes are safe to read/reuse afterwards (the
    /// park/restore boundary groups copies; there is no per-row or per-layer synchronization).
    pub fn capture_rewind(&self, arena: &mut HostCacheArena) -> Result<HostRewindState> {
        let geo = self.state_geometry();
        let ring_total = geo.ring_bytes * geo.n_rings;
        let state_total = geo.state_total();
        let rings = arena.allocate(ring_total).map_err(|e| anyhow::anyhow!("{e}"))?;
        let states = if state_total > 0 {
            match arena.allocate(state_total) {
                Ok(e) => Some(e),
                Err(e) => {
                    arena.free(rings);
                    return Err(anyhow::anyhow!("{e}"));
                }
            }
        } else {
            None
        };
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(rings);
        let state_ptr = states.map(|s| arena.extent_ptr(s));
        let copy = (|| -> Result<()> {
            for (i, l) in self.layers.iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add(i * geo.ring_bytes) }, l.window.ptr, geo.ring_bytes)?;
                if let (Some((k, s)), Some(base)) = (&l.comp_state, state_ptr) {
                    let ratio = self.m.layers[i].ratio.max(1);
                    let per = ratio * self.m.cfg.head_dim * 4;
                    unsafe {
                        self.g.dtoh_ptr(base.add(offs[i]), k.ptr, per)?;
                        self.g.dtoh_ptr(base.add(offs[i] + per), s.ptr, per)?;
                    }
                }
            }
            for (j, r) in self.loop_rings().iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add((self.layers.len() + j) * geo.ring_bytes) }, r.ptr, geo.ring_bytes)?;
            }
            self.g.sync()
        })();
        if let Err(e) = copy {
            arena.free(rings);
            if let Some(s) = states {
                arena.free(s);
            }
            return Err(e);
        }
        let mut bytes = rings.len();
        if let Some(s) = states {
            bytes += s.len();
        }
        Ok(HostRewindState {
            pos: self.pos,
            counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(),
            engram_len: self.engram_hist.len(),
            rings,
            states,
            payload_bytes: bytes,
        })
    }

    /// Rewind to a host-backed checkpoint/anchor: restore window rings and compressor carry, reset the row counters
    /// and truncate the Engram history. Compressed and index rows below the counters stay as they are (append-only),
    /// and rows above them are rewritten by the replay that follows.
    pub fn restore_rewind(&mut self, arena: &HostCacheArena, s: &HostRewindState) -> Result<()> {
        let geo = self.state_geometry();
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(s.rings) as *const u8;
        let state_ptr = s.states.map(|e| arena.extent_ptr(e) as *const u8);
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.htod_ptr(l.window.ptr, unsafe { ring_ptr.add(i * geo.ring_bytes) }, geo.ring_bytes)?;
            if let (Some((k, st)), Some(base)) = (&l.comp_state, state_ptr) {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                unsafe {
                    self.g.htod_ptr(k.ptr, base.add(offs[i]), per)?;
                    self.g.htod_ptr(st.ptr, base.add(offs[i] + per), per)?;
                }
            }
            (l.n_comp, l.n_idx) = s.counters[i];
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.htod_ptr(r.ptr, unsafe { ring_ptr.add((nl + j) * geo.ring_bytes) }, geo.ring_bytes)?;
        }
        self.engram_hist.truncate(s.engram_len);
        self.pos = s.pos;
        self.topk_k = 0;
        self.mark_tp2_kv_dirty();
        self.g.sync()
    }

    /// Park the full backing state of the current sequence into the host arena (used rows only) together with the raw
    /// next-token logits and the full Engram history. One synchronization covers every copy.
    ///
    /// `logits` is supplied by the caller instead of being read from the device: prefill writes its boundary logits
    /// into `PrefillBufs`, so a request that ends before its first `step` would otherwise park stale decode logits.
    pub fn park_state(&self, arena: &mut HostCacheArena, logits: Vec<f32>) -> Result<ParkedState> {
        let geo = self.state_geometry();
        let layers = geo.layers();
        let ring_total = geo.ring_bytes * geo.n_rings;
        let state_total = geo.state_total();
        let mut bytes = 0usize;
        let cleanup = |arena: &mut HostCacheArena, rings: Extent, states: Option<Extent>, comp: Vec<Option<Extent>>, idx: Vec<Option<Extent>>| {
            arena.free(rings);
            if let Some(s) = states {
                arena.free(s);
            }
            for e in comp.iter().chain(idx.iter()).flatten() {
                arena.free(*e);
            }
        };
        let rings = match arena.allocate(ring_total) {
            Ok(e) => e,
            Err(e) => return Err(anyhow::anyhow!("{e}")),
        };
        bytes += rings.len();
        let states = if state_total > 0 {
            match arena.allocate(state_total) {
                Ok(e) => {
                    bytes += e.len();
                    Some(e)
                }
                Err(e) => {
                    cleanup(arena, rings, None, vec![], vec![]);
                    return Err(anyhow::anyhow!("{e}"));
                }
            }
        } else {
            None
        };
        let mut comp: Vec<Option<Extent>> = Vec::with_capacity(layers);
        let mut idx: Vec<Option<Extent>> = Vec::with_capacity(layers);
        for (i, l) in self.layers.iter().enumerate() {
            let comp_row = geo.comp_row_bytes[i];
            let idx_row = geo.idx_row_bytes[i];
            let c = if comp_row > 0 && l.n_comp > 0 {
                match arena.allocate(l.n_comp * comp_row) {
                    Ok(e) => {
                        bytes += e.len();
                        Some(e)
                    }
                    Err(e) => {
                        cleanup(arena, rings, states, comp, idx);
                        return Err(anyhow::anyhow!("{e}"));
                    }
                }
            } else {
                None
            };
            let x = if idx_row > 0 && l.n_idx > 0 {
                match arena.allocate(l.n_idx * idx_row) {
                    Ok(e) => {
                        bytes += e.len();
                        Some(e)
                    }
                    Err(e) => {
                        comp.push(c);
                        cleanup(arena, rings, states, comp, idx);
                        return Err(anyhow::anyhow!("{e}"));
                    }
                }
            } else {
                None
            };
            comp.push(c);
            idx.push(x);
        }
        let offs = self.state_offsets();
        let ring_ptr = arena.extent_ptr(rings);
        let state_ptr = states.map(|e| arena.extent_ptr(e));
        let copied = (|| -> Result<(Vec<f32>, Vec<i64>)> {
            let engram = self.engram_hist.clone();
            for (i, l) in self.layers.iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add(i * geo.ring_bytes) }, l.window.ptr, geo.ring_bytes)?;
                if let (Some((k, s)), Some(base)) = (&l.comp_state, state_ptr) {
                    let ratio = self.m.layers[i].ratio.max(1);
                    let per = ratio * self.m.cfg.head_dim * 4;
                    unsafe {
                        self.g.dtoh_ptr(base.add(offs[i]), k.ptr, per)?;
                        self.g.dtoh_ptr(base.add(offs[i] + per), s.ptr, per)?;
                    }
                }
                if let Some(e) = comp[i] {
                    self.g.dtoh_ptr(arena.extent_ptr(e), l.comp_cache.as_ref().expect("comp cache").ptr, l.n_comp * geo.comp_row_bytes[i])?;
                }
                if let Some(e) = idx[i] {
                    self.g.dtoh_ptr(arena.extent_ptr(e), l.idx_cache.as_ref().expect("index cache").ptr, l.n_idx * geo.idx_row_bytes[i])?;
                }
            }
            for (j, r) in self.loop_rings().iter().enumerate() {
                self.g.dtoh_ptr(unsafe { ring_ptr.add((self.layers.len() + j) * geo.ring_bytes) }, r.ptr, geo.ring_bytes)?;
            }
            self.g.sync()?;
            Ok((logits, engram))
        })();
        let (logits, engram) = match copied {
            Ok(v) => v,
            Err(e) => {
                cleanup(arena, rings, states, comp, idx);
                return Err(e);
            }
        };
        Ok(ParkedState {
            pos: self.pos,
            counters: self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect(),
            engram,
            logits,
            rings,
            states,
            comp,
            idx,
            payload_bytes: bytes,
        })
    }

    /// Restore a parked backing state: window rings, compressor carry, every used compressed/index row, the counters,
    /// the full Engram history, the position and the raw logits come back; the next prefill or decode continues from
    /// exactly where the session was parked.
    pub fn restore_state(&mut self, arena: &HostCacheArena, s: &ParkedState) -> Result<()> {
        let geo = self.state_geometry();
        let offs = self.state_offsets();
        anyhow::ensure!(s.counters.len() == self.layers.len(), "parked state has {} layers, model has {}", s.counters.len(), self.layers.len());
        let ring_ptr = arena.extent_ptr(s.rings) as *const u8;
        let state_ptr = s.states.map(|e| arena.extent_ptr(e) as *const u8);
        for (i, l) in self.layers.iter_mut().enumerate() {
            self.g.htod_ptr(l.window.ptr, unsafe { ring_ptr.add(i * geo.ring_bytes) }, geo.ring_bytes)?;
            if let (Some((k, st)), Some(base)) = (&l.comp_state, state_ptr) {
                let ratio = self.m.layers[i].ratio.max(1);
                let per = ratio * self.m.cfg.head_dim * 4;
                unsafe {
                    self.g.htod_ptr(k.ptr, base.add(offs[i]), per)?;
                    self.g.htod_ptr(st.ptr, base.add(offs[i] + per), per)?;
                }
            }
            let (n_comp, n_idx) = s.counters[i];
            if let (Some(e), Some(cache)) = (s.comp[i], l.comp_cache.as_ref()) {
                let len = n_comp * geo.comp_row_bytes[i];
                anyhow::ensure!(len <= e.len() && len <= cache.bytes, "parked compressed rows exceed the cache");
                self.g.htod_ptr(cache.ptr, arena.extent_ptr(e) as *const u8, len)?;
            }
            if let (Some(e), Some(cache)) = (s.idx[i], l.idx_cache.as_ref()) {
                let len = n_idx * geo.idx_row_bytes[i];
                anyhow::ensure!(len <= e.len() && len <= cache.bytes, "parked index rows exceed the cache");
                self.g.htod_ptr(cache.ptr, arena.extent_ptr(e) as *const u8, len)?;
            }
            l.n_comp = n_comp;
            l.n_idx = n_idx;
        }
        let nl = self.layers.len();
        for (j, r) in self.loop_rings().iter().enumerate() {
            self.g.htod_ptr(r.ptr, unsafe { ring_ptr.add((nl + j) * geo.ring_bytes) }, geo.ring_bytes)?;
        }
        self.engram_hist.clear();
        self.engram_hist.extend_from_slice(&s.engram);
        self.pos = s.pos;
        self.topk_k = 0;
        self.mark_tp2_kv_dirty();
        self.g.sync()
    }

    /// Speculative verify: like `verify` (logits after each of up to 8 tokens), but rewindable: `keep(k)` afterwards
    /// keeps the first k tokens' effects and drops the rest without another forward pass.
    pub fn verify_spec(&mut self, pb: &PrefillBufs, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let c = &self.m.cfg;
        if self.vsnap.is_none() {
            let (rb, sb) = (self.ring_bytes(), self.state_bytes());
            let n = self.layers.len();
            self.vsnap = Some(Snapshot { pos: 0, rings: self.g.alloc(rb * n)?, states: self.g.alloc(sb * n)?, counters: vec![], engram_len: 0 });
            self.vrows = Some(self.g.alloc(n * 2 * crate::handoff::MAXT * c.head_dim * 4)?);
        }
        let mut snap = self.vsnap.take().unwrap();
        self.snapshot_into(&mut snap)?;
        self.vsnap = Some(snap);
        let p0 = self.pos;
        let r = self.verify(pb, tokens)?;
        self.vpass = Some((p0, tokens.len(), self.layers.iter().map(|l| (l.n_comp, l.n_idx)).collect()));
        Ok(r)
    }

    /// After verify_spec: keep the first `k` (1..=T) verified tokens. Rejected positions get their window slots back;
    /// compressed / index rows and the ratio-2 carry are recounted for the kept prefix.
    pub fn keep(&mut self, k: usize) -> Result<()> {
        let (p0, t, after) = self.vpass.take().expect("keep without verify_spec");
        anyhow::ensure!(k >= 1 && k <= t, "keep {k} of {t}");
        if k == t {
            return Ok(());
        }
        let c = &self.m.cfg;
        let (w, hd) = (c.window, c.head_dim);
        let snap = self.vsnap.as_ref().unwrap();
        let rows = self.vrows.as_ref().unwrap().ptr;
        let (rb, slot) = (self.ring_bytes(), hd * 2);
        // positions in [p0, p0 + k) that end a group of `ratio` (the compressed rows they add)
        let ends = |ratio: usize, n: usize| (p0..p0 + n).filter(|p| (p + 1) % ratio == 0).count();
        for (i, l) in self.layers.iter_mut().enumerate() {
            for p in p0 + k..p0 + t {
                let o = ((p % w) * slot) as u64;
                self.g.dtod(l.window.ptr + o, snap.rings.ptr + (i * rb) as u64 + o, slot)?;
            }
            let ratio = self.m.layers[i].ratio.max(1);
            let (b, a) = (snap.counters[i], after[i]);
            if a.0 > b.0 {
                l.n_comp = b.0 + ends(ratio, k);
            }
            if a.1 > b.1 {
                l.n_idx = b.1 + ends(ratio, k);
            }
            // ratio 2: the kept prefix ending on an even position leaves that position waiting in the carry
            if let Some((ks, ss)) = &l.comp_state {
                if ratio == 2 && a.0 > b.0 && (p0 + k - 1) % 2 == 0 {
                    let base = rows + (i * 2 * crate::handoff::MAXT * hd * 4) as u64;
                    let r = ((k - 1) * hd * 4) as u64;
                    self.g.dtod(ks.ptr, base + r, hd * 4)?;
                    self.g.dtod(ss.ptr, base + (crate::handoff::MAXT * hd * 4) as u64 + r, hd * 4)?;
                }
            }
        }
        self.engram_hist.truncate(snap.engram_len + k);
        self.pos = p0 + k;
        self.mark_tp2_kv_dirty();
        Ok(())
    }

    /// Forget the sequence (caches are overwritten as positions are refilled; stale window slots are masked).
    pub fn reset(&mut self) {
        for l in self.layers.iter_mut() {
            l.n_comp = 0;
            l.n_idx = 0;
        }
        self.engram_hist.clear();
        self.pos = 0;
        self.topk_k = 0;
        self.mark_tp2_kv_dirty();
    }

    /// Logits after every token of `tokens` (one pass, decoder on every row): quality evaluation.
    pub fn eval_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let pb = self.pb.take().expect("prefill buffers");
        anyhow::ensure!(tokens.len() <= pb.tmax, "eval sequence longer than the prefill chunk");
        let r = self.prefill_pass(&pb, tokens, true, true);
        self.pb = Some(pb);
        Ok(r?.unwrap())
    }

    /// Prefill `tokens` (continuing at self.pos) in chunks of at most `pb.tmax`; returns the last token's logits.
    /// Earlier chunks skip the decoder half, so the final chunk must cover the decoder cone (19 windows) unless the
    /// whole call fits in one chunk.
    pub fn prefill(&mut self, pb: &PrefillBufs, tokens: &[u32]) -> Result<Vec<f32>> {
        let cone = self.cone();
        let total = tokens.len();
        let mut s0 = 0;
        let mut logits = None;
        while s0 < total {
            // the last chunk holds the cone; a `tmax` below it is an error here, not a run of one-token chunks
            let e = crate::server::batch_sched::prefill_chunk_end(s0, total, pb.tmax, cone)?;
            logits = self.prefill_chunk(pb, &tokens[s0..e], e == total)?;
            s0 = e;
        }
        logits.ok_or_else(|| anyhow::anyhow!("empty prompt"))
    }
}

/// The model's expert bytes for the tiering thread: from the arena when it holds them (read under its lock, so an
/// arena move on the engine thread waits), else the mapped file.
struct ModelExperts(&'static Model, Option<&'static crate::experts::Arena>);

impl crate::tier::ExpertBytes for ModelExperts {
    fn parts(&self, l: usize, e: usize) -> [&[u8]; 3] {
        let x = &self.0.layers[l].experts[e];
        [x.gate.bytes(), x.up.bytes(), x.down.bytes()]
    }

    fn read(&self, l: usize, e: usize, f: &mut dyn FnMut([&[u8]; 3])) {
        if !self.1.is_some_and(|a| a.read_locked(l, e, f)) {
            f(self.parts(l, e))
        }
    }
}

#[cfg(test)]
mod verify_q6k_tests {
    use super::*;

    /// the fused Q6 GEMM kernel: DSX_Q6K_B8_OPT=0 is the old m16 / m32 table; with it on, up to 8 rows of x and r32 / r16 run the m8 kernels (r64 keeps m16)
    #[test]
    fn q6k_kernel_name_table() {
        for t in 1..=32 {
            for bn in [16, 32, 64] {
                let old = q6k_kernel_name(t, bn, false);
                assert_eq!(old, format!("q6k_gemm_hmma75_{}_r{bn}", if t <= 16 { "m16" } else { "m32" }), "{t} rows of x, r{bn}");
                let new = q6k_kernel_name(t, bn, true);
                if t <= 8 && bn != 64 {
                    assert_eq!(new, format!("q6k_gemm_hmma75_m8_r{bn}"), "{t} rows of x, r{bn}");
                } else {
                    assert_eq!(new, old, "{t} rows of x, r{bn}");
                }
            }
        }
    }

    /// the rows per block of the fused Q6 GEMM: up to 8 rows of x r16 below 8192 matrix rows and r32 from there (kv 512 ... head 129280), the older
    /// rule (64 from 8192, 32 from 2048, else 16) for 9 to 32 rows
    #[test]
    fn q6k_rows_per_block_follow_the_measured_table() {
        for t in [2, 4, 8] {
            for (rows, bn) in [(512, 16), (1280, 16), (2304, 16), (5120, 16), (8191, 16), (8192, 32), (32768, 32), (129280, 32)] {
                assert_eq!(q6k_auto_bn(rows, t), bn, "{rows} rows, {t} rows of x");
            }
        }
        for t in [9, 16, 32] {
            for (rows, bn) in [(512, 16), (2047, 16), (2048, 32), (5120, 32), (8191, 32), (8192, 64), (129280, 64)] {
                assert_eq!(q6k_auto_bn(rows, t), bn, "{rows} rows, {t} rows of x");
            }
        }
    }

    /// DSX_WAVE15A words: `0` none, unset / `1` / `all` the shipped `pub` + `y`, else the listed ones (`x`, `y`, `pub`).
    #[test]
    fn wave15a_parse_words() {
        let default = Wave15a { x: false, y: true, publish: true };
        let none = Wave15a::default();
        assert_eq!(wave15a_parse(None), default);
        assert_eq!(wave15a_parse(Some("1")), default);
        assert_eq!(wave15a_parse(Some("all")), default);
        assert_eq!(wave15a_parse(Some("0")), none);
        assert_eq!(wave15a_parse(Some("off")), none);
        assert_eq!(wave15a_parse(Some("x")), Wave15a { x: true, ..none });
        assert_eq!(wave15a_parse(Some("y")), Wave15a { y: true, ..none });
        assert_eq!(wave15a_parse(Some("pub")), Wave15a { publish: true, ..none });
        assert_eq!(wave15a_parse(Some("pub,y")), default);
        assert_eq!(wave15a_parse(Some("x,y,pub")), Wave15a { x: true, y: true, publish: true });
        assert_eq!(wave15a_parse(Some("bogus")), none);
    }

    /// DSX_WAVE16A words: `0` none, unset / `1` / `all` the measured default, `idx` and `comb` one each (and together).
    #[test]
    fn wave16a_parse_words() {
        let none = Wave16a::default();
        assert_eq!(WAVE16A_DEFAULT, Wave16a { idx: true, comb: false }, "the measured default is `idx` only");
        assert_eq!(wave16a_parse(None), WAVE16A_DEFAULT);
        assert_eq!(wave16a_parse(Some("1")), WAVE16A_DEFAULT);
        assert_eq!(wave16a_parse(Some("all")), WAVE16A_DEFAULT);
        assert_eq!(wave16a_parse(Some("0")), none);
        assert_eq!(wave16a_parse(Some("off")), none);
        assert_eq!(wave16a_parse(Some("idx")), Wave16a { idx: true, comb: false });
        assert_eq!(wave16a_parse(Some("comb")), Wave16a { idx: false, comb: true });
        assert_eq!(wave16a_parse(Some("idx,comb")), Wave16a { idx: true, comb: true });
        assert_eq!(wave16a_parse(Some("bogus")), none);
    }

    /// DSX_WAVE18B words: `0` none, unset / `1` / `all` the measured default, `grid`, `compb`, `topkb` one each (and together).
    #[test]
    fn wave18b_parse_words() {
        let none = Wave18b::default();
        assert_eq!(wave18b_parse(None), WAVE18B_DEFAULT);
        assert_eq!(wave18b_parse(Some("1")), WAVE18B_DEFAULT);
        assert_eq!(wave18b_parse(Some("all")), WAVE18B_DEFAULT);
        assert_eq!(wave18b_parse(Some("on")), WAVE18B_DEFAULT);
        assert_eq!(wave18b_parse(Some("0")), none);
        assert_eq!(wave18b_parse(Some("off")), none);
        assert_eq!(wave18b_parse(Some("grid")), Wave18b { grid: true, compb: false, topkb: false });
        assert_eq!(wave18b_parse(Some("compb")), Wave18b { grid: false, compb: true, topkb: false });
        assert_eq!(wave18b_parse(Some("topkb")), Wave18b { grid: false, compb: false, topkb: true });
        assert_eq!(wave18b_parse(Some("grid,compb,topkb")), Wave18b { grid: true, compb: true, topkb: true });
        assert_eq!(wave18b_parse(Some("bogus")), none);
    }

    /// DSX_WAVE19B words: `0` none, unset / `1` / `all` the measured default, `hc`, `comb`, `obhc` one each (and together together).
    #[test]
    fn wave19b_parse_words() {
        let none = Wave19b::default();
        assert_eq!(wave19b_parse(None), WAVE19B_DEFAULT);
        assert_eq!(wave19b_parse(Some("1")), WAVE19B_DEFAULT);
        assert_eq!(wave19b_parse(Some("all")), WAVE19B_DEFAULT);
        assert_eq!(wave19b_parse(Some("on")), WAVE19B_DEFAULT);
        assert_eq!(wave19b_parse(Some("0")), none);
        assert_eq!(wave19b_parse(Some("off")), none);
        assert_eq!(wave19b_parse(Some("hc")), Wave19b { hc: true, ..none });
        assert_eq!(wave19b_parse(Some("comb")), Wave19b { comb: true, ..none });
        assert_eq!(wave19b_parse(Some("obhc")), Wave19b { obhc: true, ..none });
        assert_eq!(wave19b_parse(Some("hc,comb,obhc")), Wave19b { hc: true, comb: true, obhc: true });
        assert_eq!(wave19b_parse(Some("bogus")), none);
    }

    /// `combine_post_rows16a` runs only with dim % 4 == 0 and every array and exchange slot 16-byte aligned
    #[test]
    fn combine_post_rows16a_alignment_gate() {
        let d = 5120;
        let base = 0x10000u64;
        let (c2, c3, inj) = (crate::handoff::y_cpu2(d), crate::handoff::y_cpu3(d), crate::handoff::y_cpu2(d) as i32);
        assert!(combine_post_rows16a_fits(d, base, base + 16, base + 4096, base + 32, 1, c2, c3, inj));
        assert!(!combine_post_rows16a_fits(d + 2, base, base, base, base, 1, c2, c3, inj), "dim % 4");
        assert!(!combine_post_rows16a_fits(d, base + 4, base, base, base, 1, c2, c3, inj), "a not 16-byte aligned");
        assert!(!combine_post_rows16a_fits(d, base, base + 8, base, base, 1, c2, c3, inj), "out0 not 16-byte aligned");
        assert!(!combine_post_rows16a_fits(d, base, base, base + 4, base, 1, c2, c3, inj), "xch not 16-byte aligned");
        assert!(!combine_post_rows16a_fits(d, base, base, base, base + 12, 1, c2, c3, inj), "h not 16-byte aligned");
        assert!(!combine_post_rows16a_fits(d, base, base, base, base, 1, c2, c3, 12), "inj not 16-byte aligned");
        assert!(combine_post_rows16a_fits(d, base, base, base, base, 1, c2, c3, -1), "no injection");
        // the exchange slots the CUDA macros index are the handoff offsets
        assert_eq!(crate::handoff::y_cpu_off(d), 4096 + crate::handoff::slot_bytes(d));
        assert_eq!(crate::handoff::aux_y(0, d), 4096 + 2 * crate::handoff::slot_bytes(d));
    }

    /// DSX_WAVE15B words: `0` none, unset / `1` / `all` the verified defaults, `balance`, `gpu0first`, `interleave`,
    /// `interleave=<w>`, `engram`.
    #[test]
    fn wave15b_parse_words() {
        let off = Wave15b { place: PlaceBalance::Off, engram: false };
        assert_eq!(wave15b_parse(None), WAVE15B_DEFAULT);
        assert_eq!(wave15b_parse(Some("1")), WAVE15B_DEFAULT);
        assert_eq!(wave15b_parse(Some("all")), WAVE15B_DEFAULT);
        assert_eq!(wave15b_parse(Some("0")), off);
        assert_eq!(wave15b_parse(Some("off")), off);
        assert_eq!(wave15b_parse(Some("balance")), Wave15b { place: WAVE15B_DEFAULT.place, ..off });
        assert_eq!(wave15b_parse(Some("gpu0first")), Wave15b { place: PlaceBalance::Gpu0First, ..off });
        assert_eq!(wave15b_parse(Some("interleave")), Wave15b { place: PlaceBalance::Interleave { w0: WAVE15B_W0 }, ..off });
        assert_eq!(wave15b_parse(Some("interleave=0.75")), Wave15b { place: PlaceBalance::Interleave { w0: 0.75 }, ..off });
        assert_eq!(wave15b_parse(Some("interleave=0")), off, "a zero weight is ignored");
        assert_eq!(wave15b_parse(Some("engram")), Wave15b { engram: true, ..off });
        assert_eq!(wave15b_parse(Some("gpu0first,engram")), Wave15b { place: PlaceBalance::Gpu0First, engram: true });
        assert_eq!(wave15b_parse(Some("bogus")), off);
        // the verified defaults are the placement rebalance and the Engram gather
        assert_eq!(WAVE15B_DEFAULT, Wave15b { place: PlaceBalance::Interleave { w0: WAVE15B_W0 }, engram: true });
    }

    /// DSX_Q6K_HEAD_OPT replaces only the m8 kernel of a head-sized matrix (65536 rows or more) whose k is a multiple of 512, by the k512 kernel and rows per block the option names
    #[test]
    fn q6k_head_kernel_picks() {
        assert_eq!(q6k_head_kernel("q6k_gemm_hmma75_m8_r32", 129280, 5120, 1), Some(("q6k_gemm_hmma75_m8_r32_k512", 32)));
        assert_eq!(q6k_head_kernel("q6k_gemm_hmma75_m8_r32", 129280, 5120, 2), Some(("q6k_gemm_hmma75_m8_r16_k512", 16)));
        assert_eq!(q6k_head_kernel("q6k_gemm_hmma75_m8_r32", 129280, 5120, 0), None, "off");
        assert_eq!(q6k_head_kernel("q6k_gemm_hmma75_m8_r32", 32768, 5120, 1), None, "q_b is not the head");
        assert_eq!(q6k_head_kernel("q6k_gemm_hmma75_m8_r32", 129280, 2304, 1), None, "k % 512 != 0");
        assert_eq!(q6k_head_kernel("q6k_gemm_hmma75_m16_r64", 129280, 5120, 1), None, "more than 8 rows of x keeps its kernel");
    }

    /// DSX_Q6K_K512 keeps the rows per block of the m8 kernel and swaps in its k512 kernel on every dense matrix of the decode step (k % 512 == 0; k % 512 == 256 only in mode 2);
    /// mode 0, the head, more than 8 rows of x and a forced m16 kernel keep what they had
    #[test]
    fn q6k_dense_k512_kernel_picks() {
        let pick = |rows: usize, k: usize, t: usize, mode: u8| {
            let bn = q6k_auto_bn(rows, t);
            q6k_dense_k512_kernel(q6k_kernel_name(t, bn, true), bn, rows, k, mode)
        };
        for t in [1, 4, 8] {
            for (name, rows, k, want) in [
                ("kv", 512, 5120, "q6k_gemm_hmma75_m8_r16_k512"),
                ("q_a", 1280, 5120, "q6k_gemm_hmma75_m8_r16_k512"),
                ("sh_gate / sh_up", 2304, 5120, "q6k_gemm_hmma75_m8_r16_k512"),
                ("o_a", 8192, 4096, "q6k_gemm_hmma75_m8_r32_k512"),
            ] {
                for mode in [1, 2] {
                    assert_eq!(pick(rows, k, t, mode), Some(want), "{name} at {t} rows of x, mode {mode}");
                }
                assert_eq!(pick(rows, k, t, 0), None, "{name}: DSX_Q6K_K512=0 keeps the m8 kernel");
            }
            // o_b (5120 x 8192): m8_r16 measured faster than k512 in situ (Wave 12B, Wave 15A), so no mode swaps it
            for mode in [0, 1, 2] {
                assert_eq!(pick(5120, 8192, t, mode), None, "o_b keeps its m8_r16 kernel (mode {mode}, {t} rows of x)");
            }
            for (name, rows, k, want) in [
                ("q_b", 32768, 1280, "q6k_gemm_hmma75_m8_r32_k512t"),
                ("idx_q_b", 8192, 1280, "q6k_gemm_hmma75_m8_r32_k512t"),
                ("sh_down", 5120, 2304, "q6k_gemm_hmma75_m8_r16_k512t"),
            ] {
                assert_eq!(pick(rows, k, t, 1), None, "{name}: k % 512 == 256 is mode 2");
                assert_eq!(pick(rows, k, t, 2), Some(want), "{name} at {t} rows of x");
                assert_eq!(pick(rows, k, t, 0), None, "{name}");
            }
            assert_eq!(pick(129280, 5120, t, 1), None, "the head is DSX_Q6K_HEAD_OPT's");
        }
        assert_eq!(pick(1280, 5120, 16, 1), None, "more than 8 rows of x keeps its m16 kernel");
        assert_eq!(q6k_dense_k512_kernel("q6k_gemm_hmma75_m8_r16", 16, 1280, 5120, 1), Some("q6k_gemm_hmma75_m8_r16_k512"));
        assert_eq!(q6k_dense_k512_kernel("q6k_gemm_hmma75_m16_r16", 16, 1280, 5120, 1), None);
        assert_eq!(q6k_pair_kernel(5120, 1), "q6k_gemm_hmma75_m8_r16_pair_k512");
        assert_eq!(q6k_pair_kernel(5120, 2), "q6k_gemm_hmma75_m8_r16_pair_k512");
        assert_eq!(q6k_pair_kernel(5120, 0), "q6k_gemm_hmma75_m8_r16_pair");
        assert_eq!(q6k_pair_kernel(1280, 1), "q6k_gemm_hmma75_m8_r16_pair", "k % 512 != 0 keeps the Wave 11B pair kernel");
    }

    /// verify passes take the fused Q6 GEMM unless DSX_VERIFY_Q6K_HMMA says no; the scratch for MAXT rows of Maya's widest activation row fits `actq`
    #[test]
    fn verify_gate_and_scratch() {
        assert!(q6k_verify_on(None) && q6k_verify_on(Some("1")) && q6k_verify_on(Some("")));
        assert!(!q6k_verify_on(Some("0")) && !q6k_verify_on(Some("off")) && !q6k_verify_on(Some("false")));
        // Maya's widest activation row is 32768 wide (`q6k_xcols`, see `reserve_batch_rows`): f16 rows plus one f32 scale per row
        let maya = 8 * (2 * 32768 + 4);
        assert_eq!(maya, 524_320);
        assert!(maya <= ACTQ_BYTES, "a verify pass's f16 rows ({maya} bytes) must fit actq ({ACTQ_BYTES})");
    }
}
