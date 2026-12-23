//! Wave 5: batched multi-stream speculative decoding on the continuous-batching engine.
//!
//! One pass ([`GpuModel::verify_batch`]) verifies `sum(L_s) <= MAX_BATCH` rows of `B` streams: stream `s` feeds its pending
//! token and `K_s` drafts (`L_s = 1 + K_s` rows at positions `p0_s ..= p0_s + K_s`). Every dense GEMM, the shared expert,
//! the router, the routed MoE (GPU0 + GPU1 + CPU) and the head run once over all rows; the weights are read once per step
//! whatever the draft lengths. [`GpuModel::commit_verify`] then keeps `keep_s` rows of each stream and rewinds the rest.
//!
//! # Causality audit: what rows of one stream share in `decode_batch_step`, and what this module does about it
//!
//! `decode_batch_step` assumes row `r` is stream `r`. With several rows per slot these buffers are shared and would break:
//!
//! * window ring `[W][hd]`: row `p+1` overwrites ring slot `(p+1) % W`, which holds position `p+1-W`, still inside row
//!   `p`'s window. Here the rows run in position order, each row storing and then attending (exactly the `step` sequence),
//!   and the slots a pass overwrites are saved first so a rewind can put them back.
//! * `KvSlot::comp_idx` (top-k rows), `KvSlot::keep` (candidate-block mask) and `KvSlot::topk_k`: written by the indexer
//!   layer and read by later layers of the SAME row; a sibling row's indexer would overwrite them. One `comp_idx` and one
//!   mask per ROW (`VerifyScratch`), the count per row on the host, written by `indexer_for_row`.
//! * compressed cache and index cache: append-only, and a later row appends beyond every row an earlier row can select
//!   (top-k indices are below `(t + 1) / ratio`), so they need no snapshot. The counters `(n_comp, n_idx)` are recorded after
//!   every row and layer, and a rewind sets them to those of the last kept row.
//! * ratio-2 compressor carry `[2][hd]` f32: each row writes slot `t % 2`, so a rejected even position clobbers a kept
//!   one. The kv and score rows of every even position are copied aside; a rewind that ends on an even position restores
//!   slot 0 from the copy (what `GpuModel::keep` does for `verify_spec`, per row here).
//! * Engram: row `j` hashes the stream's history plus drafts `0..=j`, so one tail per row is built while the drafts are
//!   pushed, and the history is truncated on a rewind.
//! * hyper-connection state `h`, the mixes, `x`, `a`, `q`, `o`: one row each of `[rows][..]` scratch, independent per row.
//! * `slot.pos`: `commit_verify` sets it to `p0 + keep` (`decode_batch_step` adds 1).
//!
//! Attention is the SINGLE-STREAM decode kernels (`kv_norm_rope_store`, `sparse_attn_tile75`, `sparse_attn_merge_rf`),
//! launched per row in position order, so a row's attention is bit-identical to the `step` of that position. (The batched
//! attention kernels need a per-row window base and are the follow-up; they would save about `rows * layers * 3` launches.)
//! Supported models: compress ratios 0, 1, 2 (the prefill path's own limit) whose first compressed layer owns an indexer;
//! both are checked at the start of a pass.
//!
//! Exactness: row `r` of a pass is bit-identical to the single-token `step` of its stream except where the batch GEMMs
//! already are not: the fused f16 Q6 GEMM (`DSX_Q6K_HMMA`, from 4 rows) rounds x. `--spec-verify-parity` therefore demands
//! `DSX_Q6K_HMMA=0` and `DSX_DEFER` unset, under which the tokens equal plain decode token for token.
//!
//! GPU behaviour is validated on the rig only. The pure parts (row packing, accept, ring runs, hybrid pick, statistics) are
//! unit tested below; run them off the GPU with the scratch-crate recipe (the lib tests do not build on arm64).

use anyhow::{Result, anyhow, bail, ensure};
use std::time::Instant;

use super::super::{GpuModel, RowResidual};
use super::{BatchScratch, KvSlot, RowGather, batch_prof, pin_issue_thread};
use crate::gguf::GType;
use crate::gpu::{Arg, Buf};
use crate::handoff::MAX_BATCH;
use crate::model::Model;
use dsx_core::suffix::SuffixDrafter;

// pure:begin (std + anyhow only; the tests at the end run on any host)

/// One row of a verify pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Row {
    /// index into the pass's streams
    pub stream: usize,
    /// the KV slot it belongs to
    pub slot: usize,
    /// offset in the stream's rows (0 = the pending token, 1.. = drafts)
    pub j: usize,
    /// absolute position `slot.pos + j`
    pub pos: usize,
    pub token: u32,
}

/// What one stream feeds a pass: its KV slot and `tokens[0]` = the pending token, `tokens[1..]` = the drafts.
#[derive(Clone, Copy, Debug)]
pub struct StreamIn<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
}

/// Row layout of a pass: rows of a stream are consecutive, streams in the order given.
#[derive(Clone, Debug, Default)]
pub struct RowPlan {
    pub rows: Vec<Row>,
    /// first row of each stream
    pub first: Vec<usize>,
    /// rows of each stream (`1 + drafts`)
    pub len: Vec<usize>,
    /// the stream's first position (`slot.pos` before the pass)
    pub p0: Vec<usize>,
}

/// Pack `streams` into one pass: `pos_of(slot)` is the slot's current length. Slots must be distinct (one stream per slot),
/// every stream feeds at least its pending token, and the pass holds at most `max_rows` rows.
pub fn plan_rows(streams: &[StreamIn<'_>], n_slots: usize, pos_of: impl Fn(usize) -> usize, max_rows: usize) -> Result<RowPlan> {
    ensure!(!streams.is_empty(), "verify: no streams");
    let mut plan = RowPlan::default();
    let mut seen = vec![false; n_slots];
    for (s, st) in streams.iter().enumerate() {
        ensure!(st.slot < n_slots, "stream {s}: slot {} of {n_slots}", st.slot);
        ensure!(!std::mem::replace(&mut seen[st.slot], true), "stream {s}: slot {} is listed twice", st.slot);
        ensure!(!st.tokens.is_empty(), "stream {s}: no pending token");
        let p0 = pos_of(st.slot);
        plan.first.push(plan.rows.len());
        plan.len.push(st.tokens.len());
        plan.p0.push(p0);
        for (j, &token) in st.tokens.iter().enumerate() {
            plan.rows.push(Row { stream: s, slot: st.slot, j, pos: p0 + j, token });
        }
    }
    ensure!(plan.rows.len() <= max_rows, "{} rows do not fit a pass of at most {max_rows}", plan.rows.len());
    Ok(plan)
}

/// Longest draft each of `streams` streams may carry so that all of them fit one pass of `max_rows` rows.
pub fn draft_cap(streams: usize, max_rows: usize, k_req: usize) -> usize {
    k_req.min((max_rows / streams.max(1)).saturating_sub(1))
}

/// Greedy verification of one stream: `argmax[j]` is the model's top token after row `j` (`drafts.len() + 1` of them).
/// Draft `i` is accepted while it equals the top token after row `i`; the top token after the last accepted row is the
/// bonus token (the correction, or the extra token when every draft hit). Always at least one token comes out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accepted {
    pub drafts_ok: usize,
    pub bonus: u32,
}

impl Accepted {
    /// rows whose KV stays: the pending token and every accepted draft
    pub fn keep(&self) -> usize {
        self.drafts_ok + 1
    }
}

pub fn greedy_accept(drafts: &[u32], argmax: &[u32]) -> Accepted {
    assert_eq!(argmax.len(), drafts.len() + 1, "one top token per row");
    let drafts_ok = drafts.iter().zip(argmax).take_while(|(d, a)| d == a).count();
    Accepted { drafts_ok, bonus: argmax[drafts_ok] }
}

/// The tokens a pass hands out for one stream: the accepted drafts, then the bonus token.
pub fn emitted(drafts: &[u32], acc: &Accepted) -> Vec<u32> {
    let mut v = drafts[..acc.drafts_ok].to_vec();
    v.push(acc.bonus);
    v
}

/// Lowest index among equal maxima (as the device `argmax_f32`); NaN never wins.
pub fn argmax(v: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] || v[best].is_nan() {
            best = i;
        }
    }
    best as u32
}

/// Runs of consecutive ring slots for rows `from..to` of a stream whose row `j` sits at position `p0 + j` in a ring of `w`
/// slots: `(first slot, first row, rows)`; a range wraps the ring at most once, so at most two runs (`to - from <= w`).
pub fn ring_runs(p0: usize, from: usize, to: usize, w: usize) -> Vec<(usize, usize, usize)> {
    let mut runs: Vec<(usize, usize, usize)> = vec![];
    for j in from..to {
        let slot = (p0 + j) % w;
        match runs.last_mut() {
            Some((s0, _, n)) if *s0 + *n == slot => *n += 1,
            _ => runs.push((slot, j, 1)),
        }
    }
    runs
}

/// Which drafter feeds the streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecKind {
    Off,
    Suffix,
    Dspark,
    /// suffix first; DSpark when the suffix finds fewer than [`HYBRID_MIN_SUFFIX`] tokens
    Hybrid,
}

impl SpecKind {
    pub fn parse(s: &str) -> Result<SpecKind> {
        Ok(match s {
            "off" | "none" => SpecKind::Off,
            "suffix" => SpecKind::Suffix,
            "dspark" => SpecKind::Dspark,
            "hybrid" => SpecKind::Hybrid,
            _ => bail!("--spec {s}: expected off, suffix, dspark or hybrid"),
        })
    }

    pub fn needs_dspark(self) -> bool {
        matches!(self, SpecKind::Dspark | SpecKind::Hybrid)
    }
}

/// a suffix draft shorter than this hands over to DSpark in `hybrid` mode
pub const HYBRID_MIN_SUFFIX: usize = 2;

/// Where a stream's draft came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Src {
    None,
    Suffix,
    Dspark,
}

fn ask(f: impl FnOnce(usize) -> Result<Vec<u32>>, k: usize) -> Result<Vec<u32>> {
    let mut d = f(k)?;
    d.truncate(k);
    Ok(d)
}

/// The draft of one stream under `kind`. `suffix` is the suffix drafter's answer; `dspark` runs lazily, only when the kind
/// needs it, and gets the draft length it may return. Both are cut to `k`.
pub fn pick_draft(kind: SpecKind, mut suffix: Vec<u32>, k: usize, dspark: impl FnOnce(usize) -> Result<Vec<u32>>) -> Result<(Vec<u32>, Src)> {
    suffix.truncate(k);
    Ok(match kind {
        SpecKind::Off => (vec![], Src::None),
        SpecKind::Suffix => {
            let src = if suffix.is_empty() { Src::None } else { Src::Suffix };
            (suffix, src)
        }
        SpecKind::Dspark => {
            let d = ask(dspark, k)?;
            let src = if d.is_empty() { Src::None } else { Src::Dspark };
            (d, src)
        }
        SpecKind::Hybrid if suffix.len() >= HYBRID_MIN_SUFFIX => (suffix, Src::Suffix),
        SpecKind::Hybrid => {
            let d = ask(dspark, k)?;
            if !d.is_empty() {
                (d, Src::Dspark)
            } else if !suffix.is_empty() {
                (suffix, Src::Suffix)
            } else {
                (vec![], Src::None)
            }
        }
    })
}

/// The prompt stream `s` of a batch sweep runs: stream 0 as given, the others with the last token moved by `17 * s` so the
/// streams diverge (`DSX_BENCH_SAME` keeps them equal). The same rule as `bench-batch`'s plain path.
pub fn stream_prompt(prompt: &[u32], s: usize, vocab: usize, same: bool) -> Vec<u32> {
    let mut p = prompt.to_vec();
    if s > 0 && p.len() > 2 && !same {
        let last = p.len() - 1;
        p[last] = ((p[last] as usize + s * 17) % vocab.min(65536)) as u32;
    }
    p
}

/// What a speculative run measured.
#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub streams: usize,
    pub steps: usize,
    /// rows verified in all passes
    pub rows: usize,
    /// per stream: tokens handed out
    pub emitted: Vec<usize>,
    /// drafted / accepted tokens by source: [suffix, dspark]
    pub drafted: [usize; 2],
    pub accepted: [usize; 2],
    pub draft_ms: f64,
    pub verify_ms: f64,
    /// accept + commit + drafter bookkeeping, host side
    pub post_ms: f64,
    pub wall_ms: f64,
}

impl SpecStats {
    pub fn new(streams: usize) -> Self {
        SpecStats { streams, emitted: vec![0; streams], ..Default::default() }
    }

    /// one stream's outcome of one pass
    pub fn note(&mut self, stream: usize, src: Src, drafts: usize, acc: &Accepted) {
        self.emitted[stream] += acc.drafts_ok + 1;
        let i = match src {
            Src::None => return,
            Src::Suffix => 0,
            Src::Dspark => 1,
        };
        self.drafted[i] += drafts;
        self.accepted[i] += acc.drafts_ok;
    }

    pub fn total_emitted(&self) -> usize {
        self.emitted.iter().sum()
    }

    /// accepted drafts per drafted token, over every source
    pub fn accept_rate(&self) -> f64 {
        let d: usize = self.drafted.iter().sum();
        if d == 0 { 0.0 } else { self.accepted.iter().sum::<usize>() as f64 / d as f64 }
    }

    /// mean tokens handed out per stream and pass (1.0 = plain decode)
    pub fn tok_per_step(&self) -> f64 {
        if self.steps == 0 || self.streams == 0 { 0.0 } else { self.total_emitted() as f64 / (self.steps * self.streams) as f64 }
    }

    /// mean draft length offered per stream and pass
    pub fn mean_k(&self) -> f64 {
        if self.steps == 0 || self.streams == 0 { 0.0 } else { self.drafted.iter().sum::<usize>() as f64 / (self.steps * self.streams) as f64 }
    }

    /// tokens per second over all streams, drafting and verifying included
    pub fn agg_tok_s(&self) -> f64 {
        if self.wall_ms <= 0.0 { 0.0 } else { self.total_emitted() as f64 / (self.wall_ms * 1e-3) }
    }

    pub fn report(&self) -> String {
        let n = self.steps.max(1) as f64;
        let per: Vec<String> = self.emitted.iter().map(|&e| format!("{:.2}", e as f64 / n)).collect();
        let by = |i: usize, name: &str| {
            if self.drafted[i] == 0 { String::new() } else { format!(", {name} {}/{} ({:.0}%)", self.accepted[i], self.drafted[i], 100.0 * self.accepted[i] as f64 / self.drafted[i] as f64) }
        };
        format!(
            "spec: {} passes x {} streams, {:.1} rows/pass, mean K {:.2}, accepted {:.1}%{}{}, tok/step/stream [{}] (mean {:.2}), \
             draft {:.1} ms/pass, verify {:.1} ms/pass, host {:.1} ms/pass, wall {:.1} ms/pass -> {:.2} tok/s aggregate ({:.2} per stream)",
            self.steps,
            self.streams,
            self.rows as f64 / n,
            self.mean_k(),
            100.0 * self.accept_rate(),
            by(0, "suffix"),
            by(1, "dspark"),
            per.join(", "),
            self.tok_per_step(),
            self.draft_ms / n,
            self.verify_ms / n,
            self.post_ms / n,
            self.wall_ms / n,
            self.agg_tok_s(),
            self.agg_tok_s() / self.streams.max(1) as f64
        )
    }
}

// pure:end

/// Device scratch and host records of the speculative passes, on top of [`BatchScratch`] (about 14 MB at 32 rows).
pub struct VerifyScratch {
    /// [rows][idx_topk] i32: each row's top-k compressed-row indices (the slot's `comp_idx`, per row)
    comp_idx: Buf,
    /// [rows][keep_len] u8: each row's candidate-block mask (the slot's `keep`, per row)
    keep: Buf,
    /// [n_layers][rows][hd] bf16: the window slots a pass overwrites, as they were
    ring_snap: Buf,
    /// [n_layers][rows][2][hd] f32: kv and score row of an even position's compressor input (ratio-2 carry)
    carry: Buf,
    /// [target layer][rows][hc][dim] f32: the residuals DSpark observes (`capture_hidden`'s layers)
    cap: Option<Buf>,
    rows: usize,
    keep_len: usize,
    /// host record of the last pass: (n_comp, n_idx) after each row and layer
    cnt: Vec<(usize, usize)>,
    eng_len0: Vec<usize>,
    plan: Option<RowPlan>,
}

impl VerifyScratch {
    /// GPU0 bytes of a scratch for passes of `rows` rows, `cap_layers` captured DSpark layers (0 = none).
    pub fn estimate_bytes(m: &Model, rows: usize, max_ctx: usize, cap_layers: usize) -> usize {
        let c = &m.cfg;
        let keep_len = max_ctx / c.cand_block + 1;
        rows * c.idx_topk * 4 + rows * keep_len + c.n_layers * rows * c.head_dim * 2 + c.n_layers * rows * 2 * c.head_dim * 4 + cap_layers * rows * c.hc * c.dim * 4 + (2 << 20)
    }

    /// Scratch for passes of up to `rows` rows (`rows <= BatchScratch::max_rows`). Call after `capture_hidden` when DSpark
    /// will read the residuals.
    pub fn new(gm: &GpuModel<'_>, rows: usize) -> Result<Self> {
        ensure!((2..=MAX_BATCH).contains(&rows), "verify scratch for {rows} rows: 2..={MAX_BATCH}");
        let c = &gm.m.cfg;
        let g = &gm.g;
        let keep_len = gm.max_ctx / c.cand_block + 1;
        let cap = if gm.hid_layers.is_empty() { None } else { Some(g.alloc_zeroed(gm.hid_layers.len() * rows * c.hc * c.dim * 4)?) };
        Ok(Self {
            comp_idx: g.alloc_zeroed(rows * c.idx_topk * 4)?,
            keep: g.alloc_zeroed(rows * keep_len)?,
            ring_snap: g.alloc_zeroed(c.n_layers * rows * c.head_dim * 2)?,
            carry: g.alloc_zeroed(c.n_layers * rows * 2 * c.head_dim * 4)?,
            cap,
            rows,
            keep_len,
            cnt: vec![],
            eng_len0: vec![],
            plan: None,
        })
    }

    /// rows a pass may hold
    pub fn rows(&self) -> usize {
        self.rows
    }
}

impl GpuModel<'_> {
    /// One verify pass over `streams` (rows of one stream in position order, `2 <= rows <= min(scratch, vs rows)`): the
    /// logits after every row, `[row][vocab]`, rows in stream order. The slots keep every row's effect until
    /// [`GpuModel::commit_verify`] rewinds the rejected ones; `slot.pos` is NOT advanced here. See the module docs for the audit.
    /// An error part-way leaves the slots half written (Engram history, counters, ring slots): a failed pass is fatal for them
    /// (CUDA errors are sticky anyway), so `reset` and re-prefill the slots rather than retry.
    pub fn verify_batch(&mut self, scratch: &BatchScratch, vs: &mut VerifyScratch, slots: &mut [KvSlot], streams: &[StreamIn<'_>]) -> Result<Vec<Vec<f32>>> {
        let r = self.verify_batch_inner(scratch, vs, slots, streams);
        // GPU1's plan is handed to the aux-enqueue thread: it is joined whichever way the pass ended, as in `decode_batch_step_read`
        let joined = self.aux_join();
        let out = r?;
        joined?;
        Ok(out)
    }

    fn verify_batch_inner(&mut self, scratch: &BatchScratch, vs: &mut VerifyScratch, slots: &mut [KvSlot], streams: &[StreamIn<'_>]) -> Result<Vec<Vec<f32>>> {
        pin_issue_thread();
        let m = self.m;
        let c = &m.cfg;
        let plan = plan_rows(streams, slots.len(), |si| slots[si].pos, scratch.rows.min(vs.rows))?;
        let b = plan.rows.len();
        ensure!(b >= 2, "verify_batch: {b} row (a single row is a plain step)");
        ensure!(self.worker.is_some() && !self.skip_experts, "verify_batch requires the CPU/aux handoff worker");
        ensure!(m.layers.iter().all(|l| l.ratio <= 2), "verify_batch supports compress ratios 0, 1 and 2 only");
        if let Some(li) = m.layers.iter().position(|l| l.ratio > 0) {
            ensure!(c.index_sources.contains(&li), "verify_batch: the first compressed layer ({li}) must own an indexer (per-row top-k state)");
        }
        for (s, st) in streams.iter().enumerate() {
            ensure!(plan.p0[s] + st.tokens.len() <= self.max_ctx, "slot {} context full ({} + {} of {})", st.slot, plan.p0[s], st.tokens.len(), self.max_ctx);
            // the ring snapshot and its rewind assume a stream's rows hit distinct ring slots
            ensure!(st.tokens.len() <= c.window, "stream {s}: {} rows exceed the {}-slot window ring", st.tokens.len(), c.window);
        }
        let (t_step, cpu0) = (Instant::now(), self.cpu_stats());
        self.adapt_flush()?;
        self.mark_tp2_kv_dirty();
        let (d, hc, hd, nh, w, nl) = (c.dim, c.hc, c.head_dim, c.n_heads, c.window, c.n_layers);
        self.g.bind();

        // 1. Embeddings, initial pre-mix, per-row Engram tails, per-row positions and window tables.
        let st = scratch.stage();
        st.pre[..b * 24].fill(0.0);
        st.tokp[..b * 256].fill(-1);
        let mut e = vec![0f32; d];
        let mut tails: Vec<Vec<i64>> = Vec::with_capacity(b);
        vs.eng_len0 = streams.iter().map(|s| slots[s.slot].engram_hist.len()).collect();
        for (r, row) in plan.rows.iter().enumerate() {
            let sl = &mut slots[row.slot];
            // row j hashes the history with drafts 0..=j pushed (the rows of a stream come in order)
            sl.engram_hist.push(c.engram_token_map[row.token as usize] as i64);
            tails.push(sl.engram_hist[sl.engram_hist.len().saturating_sub(c.engram_ngram)..].to_vec());
            m.embed.dequant(row.token as usize, &mut e);
            for k in 0..hc {
                st.h[(r * hc + k) * d..(r * hc + k + 1) * d].copy_from_slice(&e);
            }
            st.pre[r * 24] = 1.0;
            let t = row.pos;
            st.pos[r] = t as i32;
            let tp = &mut st.tokp[r * 256..r * 256 + w + 2];
            let oldest = t % w + 1;
            for (j, i) in (oldest..w).chain(0..oldest).enumerate() {
                tp[j] = if i > t { -1 } else { i as i32 };
            }
            tp[w] = (t + 1) as i32;
            tp[w + 1] = ((t + 1) / 2) as i32;
        }
        self.g.htod(scratch.h.ptr, &st.h[..b * hc * d])?;
        self.g.htod(scratch.mix_f(1), &st.pre[..b * 24])?;
        self.g.htod(scratch.pos.ptr, &st.pos[..b])?;
        self.g.htod(scratch.tokp.ptr, &st.tokp[..b * 256])?;
        vs.cnt.clear();
        vs.cnt.resize(b * nl, (0, 0));

        let gather = (m.engram.is_some() && !c.engram_layers.is_empty())
            .then(|| RowGather::spawn(m, tails, scratch.eng_host.host_ptr() as usize, scratch.eng_host.bytes / 4));
        let eng_row = (c.engram_ngram - 1) * c.engram_heads * c.engram_dim;

        // 2. GPU1's expert pass over all layers for b rows (the aux-enqueue thread when there is one, as `decode_batch_step`).
        if self.aux_enq.is_some() {
            self.aux_start_t(b)?;
        } else {
            self.enqueue_aux_batch(b)?;
        }
        self.g.bind();

        // 3. Layers.
        let gsz = nh * hd / c.o_groups;
        let oa_rows = c.o_groups * c.o_lora;
        let scale = 1.0 / (hd as f32).sqrt();
        let tile_k = if self.attn_tile75 && hd == 512 { "sparse_attn_tile75" } else { "sparse_attn_tile" };
        // M17 exactness: a plain batched decode step at B >= 2 runs the batched attention kernels of `decode_batch_step`
        // (Wave 16B's 16-bit split partials and its per-layer split gate); to keep a verify row bit-identical to plain
        // decode's row of the same stream, each row launches those same kernels as one stream with the split count plain
        // decode picks for that stream. B == 1 streams compare against `step`, which uses the single-stream kernels.
        let n_streams = streams.len();
        let batched_plain = n_streams >= 2 && super::batch_attn() && self.attn_tile75 && hd == 512 && nh % 16 == 0;
        let (bn_tile, bn_merge, bn_part16) = if batched_plain {
            match (scratch.k16b.tile16, scratch.k16b.merge16) {
                (Some(t16), Some(m16)) => (scratch.k16b.tile16_ns.unwrap_or(t16), m16, true),
                _ => (scratch.k16b.tile_ns.unwrap_or(self.k["sparse_attn_tile75_batch"]), scratch.k12c.0.unwrap_or(self.k["sparse_attn_merge_rf_batch"]), false),
            }
        } else {
            (self.k[tile_k], self.k["sparse_attn_merge_rf"], false)
        };
        let bn_part_ld = if bn_part16 { super::super::ATTN_SPLITS_MAIN * nh * (hd * 2 + 8) } else { super::super::ATTN_SPLITS_MAIN * nh * (hd + 2) };
        let attn_desc_size = std::mem::size_of::<super::AttnDesc>();
        // per-row top-k counts: the slot's `topk_k`, per row (see the module audit)
        let mut rtopk: Vec<usize> = plan.rows.iter().map(|r| slots[r.slot].topk_k).collect();

        for li in 0..nl {
            self.cur_visit = li;
            self.cur_pass = 0;
            self.cur_lora = None;
            let ratio = m.layers[li].ratio;
            let compressed = ratio > 0;
            let is_src = compressed && c.kv_sources.contains(&li);
            let is_idx_src = compressed && c.index_sources.contains(&li);
            // plain decode's Wave 16A `idx` branch (indexer-source layers of a batch of >= 2 streams) builds descriptors
            // with the two-wave split gate; the per-stream path takes Wave 16B's one-wave gate (`decode_batch_step`)
            let idx_max_end = if is_idx_src { plan.rows.iter().map(|r| (r.pos + 1) / ratio).max().unwrap_or(0) } else { 0 };
            let bidx_plain = batched_plain && is_idx_src && crate::gpumodel::wave16a().idx && idx_max_end.saturating_mul(n_streams) <= self.attn_part.bytes / 4;
            let descs_host_layer = scratch.attn_host.host_ptr() as *mut super::AttnDesc;
            let descs_dev_layer = scratch.attn.ptr + (li * scratch.rows * attn_desc_size) as u64;

            // 3a. Engram rows of every row (one tail per row), gathered by the helper thread.
            if let (Some(eidx), Some(g)) = (c.engram_layers.iter().position(|&x| x == li), gather.as_ref()) {
                g.wait()?;
                if self.eng_gpu1.as_ref().is_some_and(|eg| eg.has_layer(eidx)) {
                    // Wave 18E: the projection ran on the aux GPU; wait for its mapped-host slot and copy it into scratch.eng_kv
                    let sel = self.engram_gemv_sel();
                    let eg = self.eng_gpu1.as_mut().unwrap();
                    let g1 = &self.aux[0].g;
                    let src = unsafe { scratch.eng_host.host_ptr().add(eidx * b * eng_row * 4) };
                    let seq = eg.enqueue_decode(g1, eidx, src, b, &sel)?;
                    eg.consume_to_gpu0(&self.g, eidx, seq, scratch.eng_kv.ptr, b)?;
                } else {
                    let rows = &scratch.eng_host.as_slice::<f32>()[eidx * b * eng_row..(eidx + 1) * b * eng_row];
                    self.g.htod(scratch.eng_in.ptr, rows)?;
                    self.gemv_t(self.layers[li].engram_kv.as_ref().unwrap(), scratch.eng_in.ptr, scratch.eng_kv.ptr, b)?;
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
            // DSpark's observation: the residual entering a target layer, row for row (after the Engram gate, as prefill captures it)
            if let (Some(k), Some(cap)) = (self.hid_layers.iter().position(|&x| x == li), vs.cap.as_ref()) {
                self.g.dtod(cap.ptr + (k * vs.rows * hc * d * 4) as u64, scratch.h.ptr, b * hc * d * 4)?;
            }

            // 3b. Attention pre-norm + hyper-connection mixes (M17 fused launches, the same bits as `decode_batch_step`).
            let x_act0: super::super::ActRows = {
                let l = &self.layers[li];
                self.hc_mixes_dec(scratch, &l.hc_attn, scratch.mix_a.ptr, b)?;
                self.hc_pre_rms_rows_act(scratch, scratch.mix_f(li + 1), &l.attn_norm, true, b, &l.q_a)?
            };

            // 3c. q_a, q_a_norm, q_b, rope, kv over all rows (weights read once), then an indexer layer's idx_q_b once
            // for all rows (as `decode_batch_step`: per-row idx_q_b would run the single-row kernel).
            let fuse_b = super::batch_fuse();
            let mut qr_act: super::super::ActRows = None;
            {
                let l = &self.layers[li];
                if !(fuse_b && self.gemv_q6k_pair(&l.q_a, &l.kv, scratch.x.ptr, scratch.qr.ptr, scratch.kv.ptr, b, x_act0)?) {
                    let x_act = self.gemv_t_b_act(&l.q_a, scratch.x.ptr, scratch.qr.ptr, b, x_act0)?;
                    if fuse_b {
                        self.gemv_t_b_act(&l.kv, scratch.x.ptr, scratch.kv.ptr, b, x_act)?;
                    }
                }
                let qb_act = if fuse_b && super::super::wave10_fuse() && self.q6k_fusable(&l.q_b, b) && l.q_b.cols == c.q_lora && c.q_lora % 8 == 0 {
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
                if fuse_b {
                    qr_act = act;
                }
                self.rope_pos_rows_18b(scratch.q.ptr, nh, hd, compressed, scratch.pos.ptr, b, false)?;
                if !fuse_b {
                    self.gemv_t_b(&l.kv, scratch.x.ptr, scratch.kv.ptr, b)?;
                }
            }
            if is_idx_src && plan.rows.iter().any(|r| (r.pos + 1) / ratio > 0) {
                let l = &self.layers[li];
                let (id, ih) = (c.idx_dim, c.idx_heads);
                self.gemv_t_b_act(l.idx_q_b.as_ref().unwrap(), scratch.qr.ptr, scratch.iq.ptr, b, qr_act)?;
                self.rope_pos_rows_18b(scratch.iq.ptr, ih, id, true, scratch.pos.ptr, b, false)?;
                self.fake_fp4(scratch.iq.ptr, b * ih * id, 32, false)?;
            }

            // 3d. Per row, in position order: window store, compression, indexer, attention. The slots' ring slots this pass
            // overwrites are saved first (a rewind puts the rejected rows' back).
            let f = if compressed { &self.freqs.1 } else { &self.freqs.0 };
            for (s, sin) in streams.iter().enumerate() {
                if plan.len[s] >= 2 {
                    let win = slots[sin.slot].layers[li].window.ptr;
                    for (slot0, row0, n) in ring_runs(plan.p0[s], 0, plan.len[s], w) {
                        self.g.dtod(vs.ring_snap.ptr + ((li * vs.rows + plan.first[s] + row0) * hd * 2) as u64, win + (slot0 * hd * 2) as u64, n * hd * 2)?;
                    }
                }
            }
            for (r, row) in plan.rows.iter().enumerate() {
                let sl = &mut slots[row.slot];
                let t = row.pos;
                let x_i = scratch.x.ptr + (r * d * 4) as u64;
                let q_i = scratch.q.ptr + (r * nh * hd * 4) as u64;
                let kv_i = scratch.kv.ptr + (r * hd * 4) as u64;
                let o_i = scratch.o.ptr + (r * nh * hd * 4) as u64;
                let tokp_i = scratch.tokp.ptr + (r * 256 * 4) as u64;
                let comp_idx_r = vs.comp_idx.ptr + (r * c.idx_topk * 4) as u64;
                let keep_r = vs.keep.ptr + (r * vs.keep_len) as u64;

                let l = &self.layers[li];
                let win_ptr = sl.layers[li].window.ptr;
                self.g.launch(
                    self.k["kv_norm_rope_store"],
                    (1, 1, 1),
                    1024,
                    0,
                    &[Arg::P(kv_i), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32), Arg::P(win_ptr + ((t % w) * hd * 2) as u64)],
                )?;

                let mut n_comp_rows = 0usize;
                if compressed {
                    let compress_len = (t + 1) / ratio;
                    let mut have_latent = false;
                    if is_src {
                        if ratio == 1 {
                            self.gemv(l.comp_kv.as_ref().unwrap(), x_i, self.lat.ptr)?;
                            self.rmsnorm(self.lat.ptr, l.comp_norm.as_ref().unwrap(), self.lat.ptr, hd, false)?;
                            have_latent = true;
                        } else {
                            let (ks, ss) = sl.layers[li].comp_state.as_ref().unwrap();
                            let slot = t % ratio;
                            self.gemv(l.comp_kv.as_ref().unwrap(), x_i, ks.ptr + (slot * hd * 4) as u64)?;
                            self.gemv(l.comp_gate.as_ref().unwrap(), x_i, ss.ptr + (slot * hd * 4) as u64)?;
                            if t % 2 == 0 {
                                // an even position waits in the carry: keep its rows, a rewind that ends on it needs them back
                                let base = vs.carry.ptr + (((li * vs.rows + r) * 2) * hd * 4) as u64;
                                self.g.dtod(base, ks.ptr, hd * 4)?;
                                self.g.dtod(base + (hd * 4) as u64, ss.ptr, hd * 4)?;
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
                            rtopk[r] = 0;
                        } else {
                            let iq_i = scratch.iq.ptr + (r * c.idx_heads * c.idx_dim * 4) as u64;
                            rtopk[r] = self.indexer_for_row(li, sl, t, have_latent, x_i, iq_i, tokp_i, comp_idx_r, keep_r)?;
                        }
                    }
                    if have_latent {
                        self.rope(self.lat.ptr, 1, hd, true, t + 1 - ratio, false)?;
                        self.fake_fp4(self.lat.ptr, hd, 16, true)?;
                        let n = sl.layers[li].n_comp;
                        self.store_bf16(self.lat.ptr, sl.layers[li].comp_cache.as_ref().unwrap().ptr + (n * hd * 2) as u64, hd)?;
                        sl.layers[li].n_comp += 1;
                    }
                    n_comp_rows = rtopk[r];
                }
                vs.cnt[r * nl + li] = (sl.layers[li].n_comp, sl.layers[li].n_idx);

                let l = &self.layers[li];
                let comp_ptr = if n_comp_rows > 0 { sl.layers[sl.comp_src].comp_cache.as_ref().unwrap().ptr } else { 0 };
                let rows_attn = w + n_comp_rows;
                let s16 = self.attn_splits(hd, rows_attn)?;
                let s = if batched_plain && super::wave14a().0 {
                    let chunk_start = (row.stream / crate::handoff::MAXT) * crate::handoff::MAXT;
                    let n_chunk = crate::handoff::MAXT.min(n_streams - chunk_start);
                    if bidx_plain {
                        super::batch_attn_splits(rows_attn, s16, n_chunk, nh / 16, self.g.sms)
                    } else if super::wave16b().1 {
                        super::batch_attn_splits_gate(rows_attn, s16, n_chunk, nh / 16, super::wave16b_split_gate(self.g.sms))
                    } else {
                        super::batch_attn_splits(rows_attn, s16, n_chunk, nh / 16, self.g.sms)
                    }
                } else {
                    s16
                };
                if batched_plain {
                    let desc = super::AttnDesc { win: win_ptr, comp: comp_ptr, comp_idx: comp_idx_r, k: n_comp_rows as i32, s: s as i32, pos: t as i32, pad: 0 };
                    let hp = unsafe { descs_host_layer.add(li * scratch.rows + r) };
                    unsafe { *hp = desc };
                    let dp = descs_dev_layer + (r * attn_desc_size) as u64;
                    self.g.htod_ptr(dp, hp as *const u8, attn_desc_size)?;
                    self.g.launch(
                        bn_tile,
                        (1, (nh / 16) as u32, s as u32),
                        256,
                        0,
                        &[Arg::P(q_i), Arg::P(tokp_i), Arg::I(256), Arg::I(w as i32), Arg::P(self.attn_part.ptr), Arg::I(bn_part_ld as i32), Arg::P(dp), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)],
                    )?;
                    self.g.launch(
                        bn_merge,
                        (1, nh as u32, 1),
                        (hd / 2) as u32,
                        0,
                        &[Arg::P(self.attn_part.ptr), Arg::I(bn_part_ld as i32), Arg::P(l.sinks.ptr), Arg::P(o_i), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::P(dp)],
                    )?;
                } else {
                    self.g.launch(
                        self.k[tile_k],
                        (1, (nh / 16) as u32, s as u32),
                        256,
                        0,
                        &[Arg::P(q_i), Arg::P(win_ptr), Arg::P(tokp_i), Arg::I(w as i32), Arg::P(comp_ptr), Arg::P(comp_idx_r), Arg::I(n_comp_rows as i32), Arg::P(self.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)],
                    )?;
                    self.g.launch(
                        self.k["sparse_attn_merge_rf"],
                        (1, nh as u32, 1),
                        (hd / 2) as u32,
                        0,
                        &[Arg::P(self.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(o_i), Arg::I(nh as i32), Arg::I(hd as i32), Arg::P(f.ptr), Arg::I(c.rope_dim as i32), Arg::I(t as i32)],
                    )?;
                }
            }

            // 3e. Grouped o_a, bf16 rounding, o_b and the attention hc_post over all rows (lockstep with `decode_batch_step`).
            {
                let l = &self.layers[li];
                if l.o_a.q6.is_some() && c.o_lora % 16 == 0 {
                    let (planes, _, _) = l.o_a.planes(0);
                    let [lo, hi, sc, d_p] = planes;
                    let (kn, rpb) = if l.o_a.ty == GType::Q5K { ("gemv_q5g4", 16) } else { ("gemv_q6g4", 16) };
                    let fused = l.o_a.ty != GType::Q5K && self.gemv_q6k_hmma(&planes, oa_rows, gsz, scratch.o.ptr, nh * hd, scratch.r.ptr, oa_rows, b, c.o_lora, gsz)?;
                    if !fused {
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
                        self.gemv_rows_ld(&l.o_a, gi * c.o_lora, c.o_lora, scratch.o.ptr + (gi * gsz * 4) as u64, nh * hd, scratch.r.ptr + (gi * c.o_lora * 4) as u64, oa_rows, b)?;
                    }
                }
                let nr = b * oa_rows;
                if super::super::wave10_fuse() && self.q6k_fusable(&l.o_b, b) && l.o_b.cols == oa_rows && oa_rows % 8 == 0 {
                    self.round_act_launch(scratch.r.ptr, self.actq.ptr, oa_rows, b)?;
                    self.gemv_t_b_act(&l.o_b, scratch.r.ptr, scratch.a.ptr, b, Some((scratch.r.ptr, oa_rows, b)))?;
                } else {
                    self.g.launch(self.k["round_bf16"], ((nr as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(scratch.r.ptr), Arg::I(nr as i32)])?;
                    self.gemv_t_b(&l.o_b, scratch.r.ptr, scratch.a.ptr, b)?;
                }
                self.hc_post_launch(scratch.h.ptr, scratch.a.ptr, scratch.mix_a.ptr, d, b)?;
            }

            // 3f. FFN pre-norm, mixes, MoE over all rows (GPU0 + GPU1 + CPU), hc_post.
            let ffn_act: super::super::ActRows = {
                let l = &self.layers[li];
                self.hc_mixes_dec(scratch, &l.hc_ffn, scratch.mix_f(li), b)?;
                self.hc_pre_rms_rows_act(scratch, scratch.mix_a.ptr, &l.ffn_norm, true, b, &l.sh_gate)?
            };
            self.moe_fast_rows(li, scratch.x.ptr, scratch.a.ptr, b, Some(RowResidual { h: scratch.h.ptr, prev_mix: scratch.mix_f(li + 1), mix: scratch.mix_f(li), x_act: ffn_act, stage: scratch.o.ptr, stage_bytes: scratch.o.bytes }))?;
            // DSX_WAVE10_FUSE: the closing hc_post ran inside the combine launch (`combine_post_rows`)
            if !std::mem::take(&mut self.post_ffn_done) {
                self.hc_post_launch(scratch.h.ptr, scratch.a.ptr, scratch.mix_f(li), d, b)?;
            }
        }
        (self.cur_visit, self.cur_pass, self.cur_lora) = (0, 0, None);

        // 4. out_norm + head over all rows; the pass's only host sync.
        self.g.launch(self.k["hc_pre"], (b as u32, 1, 1), 256, 0, &[Arg::P(scratch.h.ptr), Arg::P(scratch.mix_f(nl - 1)), Arg::I(0), Arg::P(scratch.x.ptr), Arg::I(d as i32)])?;
        self.rms_rows(scratch.x.ptr, &self.out_norm, scratch.x.ptr, d, b, false)?;
        self.gemv_t_b(&self.head, scratch.x.ptr, scratch.logits.ptr, b)?;
        let all: Vec<f32> = self.g.download(scratch.logits.ptr, b * c.vocab)?;
        drop(gather);
        if batch_prof() {
            let (ms, cs) = (t_step.elapsed().as_secs_f64() * 1e3, self.cpu_stats().since(&cpu0));
            eprintln!("verify pass B={} rows={b}: {ms:.1} ms, CPU busy {:.1} ms, picks {} (CPU {})", streams.len(), cs.busy_ns as f64 * 1e-6, cs.picks, cs.cpu_picks);
        }
        self.seq_base += self.n_visits() as u32;
        vs.plan = Some(plan);
        Ok(all.chunks(c.vocab).map(|r| r.to_vec()).collect())
    }

    /// After [`GpuModel::verify_batch`]: keep the first `keeps[s]` rows (`1..=rows`) of stream `s` and rewind the rest, so the
    /// slots equal what `keeps[s]` single-token decode steps would have left: window ring slots, compressed / index row
    /// counters, the ratio-2 compressor carry, the Engram history and `slot.pos` (`p0 + keep`).
    pub fn commit_verify(&mut self, vs: &mut VerifyScratch, slots: &mut [KvSlot], keeps: &[usize]) -> Result<()> {
        let plan = vs.plan.take().ok_or_else(|| anyhow!("commit_verify without a verify_batch pass"))?;
        ensure!(keeps.len() == plan.first.len(), "commit_verify: {} keeps for {} streams", keeps.len(), plan.first.len());
        let c = &self.m.cfg;
        let (w, hd, nl) = (c.window, c.head_dim, c.n_layers);
        for (s, &k) in keeps.iter().enumerate() {
            let (len, p0, r0) = (plan.len[s], plan.p0[s], plan.first[s]);
            ensure!((1..=len).contains(&k), "commit_verify: stream {s} keeps {k} of {len} rows");
            let sl = &mut slots[plan.rows[r0].slot];
            if k < len {
                let last = r0 + k - 1;
                for li in 0..nl {
                    let ring = sl.layers[li].window.ptr;
                    for (slot0, row0, n) in ring_runs(p0, k, len, w) {
                        self.g.dtod(ring + (slot0 * hd * 2) as u64, vs.ring_snap.ptr + ((li * vs.rows + r0 + row0) * hd * 2) as u64, n * hd * 2)?;
                    }
                    (sl.layers[li].n_comp, sl.layers[li].n_idx) = vs.cnt[last * nl + li];
                    // a kept prefix ending on an even position leaves it waiting in the carry; later even rows overwrote slot 0
                    if self.m.layers[li].ratio == 2 && (p0 + k - 1) % 2 == 0 {
                        if let Some((ks, ss)) = &sl.layers[li].comp_state {
                            let base = vs.carry.ptr + (((li * vs.rows + last) * 2) * hd * 4) as u64;
                            self.g.dtod(ks.ptr, base, hd * 4)?;
                            self.g.dtod(ss.ptr, base + (hd * 4) as u64, hd * 4)?;
                        }
                    }
                }
            }
            sl.engram_hist.truncate(vs.eng_len0[s] + k);
            sl.pos = p0 + k;
            sl.topk_k = 0;
        }
        self.mark_tp2_kv_dirty();
        // the between-pass work (adaptive placement, tiering) counts the tokens kept, as `after_pass` documents
        self.after_pass(keeps.iter().sum())
    }

    /// `indexer_for_slot` for one ROW of a multi-row stream: the same kernels, but the top-k indices and the candidate mask
    /// go to the row's own buffers (`comp_idx`, `keep`), and the top-k count is returned instead of stored in the slot.
    #[allow(clippy::too_many_arguments)]
    fn indexer_for_row(&self, li: usize, sl: &mut KvSlot, t: usize, have_latent: bool, x_i: u64, iq_i: u64, tokp_i: u64, comp_idx: u64, keep: u64) -> Result<usize> {
        let m = self.m;
        let c = &m.cfg;
        let ratio = m.layers[li].ratio;
        let (id, nh) = (c.idx_dim, c.idx_heads);
        let l = &self.layers[li];
        if c.kv_sources.contains(&li) {
            if have_latent {
                self.gemv(l.idx_k.as_ref().unwrap(), self.lat.ptr, self.tmp.ptr)?;
                self.rmsnorm(self.tmp.ptr, l.idx_k_norm.as_ref().unwrap(), self.tmp.ptr, id, false)?;
                self.rope(self.tmp.ptr, 1, id, true, t + 1 - ratio, false)?;
                self.fake_fp4(self.tmp.ptr, id, 32, false)?;
                let n = sl.layers[li].n_idx;
                self.store_bf16(self.tmp.ptr, sl.layers[li].idx_cache.as_ref().unwrap().ptr + (n * id * 2) as u64, id)?;
                sl.layers[li].n_idx += 1;
            }
            sl.idxk_src = li;
        }
        self.gemv(l.idx_proj.as_ref().unwrap(), x_i, self.iw.ptr)?;
        let wscale = (id as f32).powf(-0.5) * (nh as f32).powf(-0.5);
        self.g.launch(self.k["scale_bf16"], (1, 1, 1), 32, 0, &[Arg::P(self.iw.ptr), Arg::I(nh as i32), Arg::F(wscale)])?;
        let end = (t + 1) / ratio;
        let nvis = tokp_i + 4 * (c.window + if ratio == 1 { 0 } else { 1 }) as u64;
        let kc = sl.layers[sl.idxk_src].idx_cache.as_ref().unwrap().ptr;
        self.g.launch(
            self.k["indexer_score"],
            ((end as u32).div_ceil(8), 1, 1),
            256,
            0,
            &[Arg::P(iq_i), Arg::P(kc), Arg::P(self.iw.ptr), Arg::P(self.score.ptr), Arg::P(nvis), Arg::I(end as i32), Arg::I(nh as i32), Arg::I(id as i32)],
        )?;
        let rows = crate::topk::Rows { scores: self.score.ptr, lds: end, rows: 1, ns: 0, n_max: end };
        if li == c.cand_layer {
            self.topk.blocks(&self.g, &rows, c.cand_block, c.cand_blocks, keep, end.div_ceil(c.cand_block), self.topk_scratch.ptr)?;
        }
        let mask = if li > c.cand_layer { keep } else { 0 };
        self.topk.topk(&self.g, &rows, c.idx_topk, mask, end.div_ceil(c.cand_block), c.cand_block, comp_idx, c.idx_topk, self.topk_scratch.ptr)?;
        Ok(c.idx_topk.min(end))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// drafters and the speculative decode loop
// ---------------------------------------------------------------------------------------------------------------------

type DsparkRef<'d> = (&'d mut crate::gpumodel::DsparkGpu, &'d mut Vec<crate::gpumodel::DsparkStream>);

/// Per-stream drafters. The suffix drafters hold no VRAM; DSpark is one stack with a state per stream swapped in around its
/// observes and drafts (about 7 MB a stream on top of the stack's own weights).
pub struct Drafters<'d> {
    pub suffix: Vec<SuffixDrafter>,
    pub dspark: Option<DsparkRef<'d>>,
}

/// What a speculative decode produced: the tokens each stream was handed (after its first token, as `bench-batch`'s plain
/// path records them) and the statistics.
pub struct SpecRun {
    pub out: Vec<Vec<u32>>,
    pub stats: SpecStats,
    /// DSX_SPEC_DIAG: the verify (or plain-step) logits row that produced each emitted token, per stream (grows only with
    /// `out`; empty when the variable is unset)
    pub logits: Vec<Vec<Vec<f32>>>,
    /// DSX_SPEC_DIAG: rows the pass that produced each emitted token verified
    pub diag_rows: Vec<Vec<usize>>,
}

/// DSpark must observe every kept row before it drafts: rows `[first, first + keep)` of the capture buffer, positions
/// `p0 ..`. The capture's row stride is `VerifyScratch::rows`.
fn dspark_observe(gm: &GpuModel<'_>, ds: &mut crate::gpumodel::DsparkGpu, st: &mut crate::gpumodel::DsparkStream, vs: &VerifyScratch, first: usize, p0: usize, keep: usize) -> Result<()> {
    let cap = vs.cap.as_ref().ok_or_else(|| anyhow!("DSpark needs capture_hidden before the verify scratch"))?;
    let items: Vec<(usize, usize)> = (0..keep).map(|j| (p0 + j, first + j)).collect();
    ds.swap_stream(st);
    let r = ds.observe_captured(gm, cap.ptr, vs.rows, &items);
    ds.swap_stream(st);
    r
}

/// Speculative decode of `first.len()` streams (slots `0..B`, prefilled; `first[s]` = each stream's first generated token,
/// not yet fed) until every stream has handed out `n` tokens. Per pass: draft per stream, one `verify_batch`, greedy accept,
/// `commit_verify`, drafter bookkeeping. `scratch` / `vs` must hold `B` streams of `1 + k` rows.
#[allow(clippy::too_many_arguments)]
pub fn spec_decode(
    gm: &mut GpuModel<'_>,
    scratch: &BatchScratch,
    vs: &mut VerifyScratch,
    slots: &mut [KvSlot],
    first: &[u32],
    dr: &mut Drafters<'_>,
    kind: SpecKind,
    k_req: usize,
    n: usize,
) -> Result<SpecRun> {
    let b = first.len();
    ensure!(b >= 1 && b <= slots.len() && kind != SpecKind::Off, "spec_decode: {b} streams, kind {kind:?}");
    ensure!(dr.suffix.len() >= b && (!kind.needs_dspark() || dr.dspark.is_some()), "spec_decode: drafters for {kind:?}");
    let rows_cap = scratch.rows.min(vs.rows).min(MAX_BATCH);
    let mut k_cap = draft_cap(b, rows_cap, k_req);
    if let (SpecKind::Dspark, Some((ds, _))) = (kind, &dr.dspark) {
        // a DSpark block of `block` tokens yields `block - 1` drafts (its first token guesses the pending one and is dropped)
        k_cap = k_cap.min(ds.block.saturating_sub(1));
    }
    let active: Vec<usize> = (0..b).collect();
    let mut pending: Vec<u32> = first.to_vec();
    let mut out: Vec<Vec<u32>> = vec![Vec::with_capacity(n + 8); b];
    let diag = std::env::var_os("DSX_SPEC_DIAG").is_some();
    let mut dlog: Vec<Vec<Vec<f32>>> = if diag { (0..b).map(|_| Vec::new()).collect() } else { vec![] };
    let mut drows: Vec<Vec<usize>> = if diag { (0..b).map(|_| Vec::new()).collect() } else { vec![] };
    let mut stats = SpecStats::new(b);
    for (s, t) in pending.iter().enumerate() {
        dr.suffix[s].commit(&[*t]);
    }
    let t_all = Instant::now();
    while out.iter().any(|o| o.len() < n) {
        // ---- draft
        let t_d = Instant::now();
        let mut drafts: Vec<Vec<u32>> = Vec::with_capacity(b);
        let mut srcs: Vec<Src> = Vec::with_capacity(b);
        for s in 0..b {
            // a stream that has handed out its `n` tokens keeps its row in the pass (the batch shape stays) but stops drafting
            let k = if out[s].len() >= n { 0 } else { k_cap.min(gm.max_ctx().saturating_sub(slots[s].pos + 1)) };
            let suffix = if kind == SpecKind::Dspark || k == 0 { vec![] } else { dr.suffix[s].draft(k).map(|d| d.toks).unwrap_or_default() };
            let last = slots[s].pos.checked_sub(1);
            let dspark = &mut dr.dspark;
            let (d, src) = pick_draft(if k == 0 { SpecKind::Off } else { kind }, suffix, k, |kk| {
                let (Some((ds, sts)), Some(pos)) = (dspark.as_mut(), last) else { return Ok(vec![]) };
                ds.swap_stream(&mut sts[s]);
                // `draft` catches the rings up itself and returns `block - 1` guesses for positions `pos + 2 ..` (the pending
                // token, at `pos + 1`, is known): exactly the drafts that follow it
                let r = ds.draft(&*gm, pos, pending[s]).map(|(toks, _conf)| toks.into_iter().take(kk).collect::<Vec<u32>>());
                ds.swap_stream(&mut sts[s]);
                r
            })?;
            drafts.push(d);
            srcs.push(src);
        }
        stats.draft_ms += t_d.elapsed().as_secs_f64() * 1e3;

        // ---- verify, accept, commit
        let t_v = Instant::now();
        let tokens: Vec<Vec<u32>> = (0..b).map(|s| std::iter::once(pending[s]).chain(drafts[s].iter().copied()).collect()).collect();
        let nrows: usize = tokens.iter().map(|t| t.len()).sum();
        let mut accs: Vec<Accepted> = Vec::with_capacity(b);
        let mut pass_logits: Vec<Vec<Vec<f32>>> = vec![Vec::new(); b];
        let mut pass_rows: Vec<Vec<usize>> = vec![Vec::new(); b];
        let mut pass_keeps: Vec<usize> = Vec::new();
        if nrows == 1 || (nrows == b && dr.dspark.is_none()) {
            // nothing drafted: the validated plain step (a single stream takes the one-token path with its dense TP2;
            // DSpark sees that step's captured row 0)
            let lg = gm.decode_batch_step(scratch, slots, &active[..b], &pending)?;
            if diag {
                for s in 0..b { pass_logits[s].push(lg[s].clone()); pass_rows[s].push(b); }
            }
            if let (1, Some((ds, sts))) = (b, dr.dspark.as_mut()) {
                let pos = slots[0].pos - 1;
                ds.swap_stream(&mut sts[0]);
                let r = ds.observe_row(&*gm, pos, 0);
                ds.swap_stream(&mut sts[0]);
                r?;
            }
            accs.extend(lg.iter().map(|l| Accepted { drafts_ok: 0, bonus: argmax(l) }));
            stats.verify_ms += t_v.elapsed().as_secs_f64() * 1e3;
        } else {
            let sin: Vec<StreamIn<'_>> = (0..b).map(|s| StreamIn { slot: s, tokens: &tokens[s] }).collect();
            let lg = gm.verify_batch(scratch, vs, slots, &sin)?;
            stats.verify_ms += t_v.elapsed().as_secs_f64() * 1e3;
            let t_p = Instant::now();
            let am: Vec<u32> = lg.iter().map(|r| argmax(r)).collect();
            let mut r0 = 0;
            for s in 0..b {
                let l = tokens[s].len();
                let acc = greedy_accept(&drafts[s], &am[r0..r0 + l]);
                if diag {
                    for j in 0..=acc.drafts_ok { pass_logits[s].push(lg[r0 + j].clone()); pass_rows[s].push(nrows); }
                }
                accs.push(acc);
                r0 += l;
            }
            let keeps: Vec<usize> = accs.iter().map(|a| a.keep()).collect();
            pass_keeps = keeps.clone();
            let p0s: Vec<usize> = slots.iter().take(b).map(|s| s.pos).collect();
            gm.commit_verify(vs, slots, &keeps)?;
            if let Some((ds, sts)) = dr.dspark.as_mut() {
                let mut r0 = 0;
                for s in 0..b {
                    dspark_observe(&*gm, ds, &mut sts[s], vs, r0, p0s[s], keeps[s])?;
                    r0 += tokens[s].len();
                }
            }
            stats.post_ms += t_p.elapsed().as_secs_f64() * 1e3;
        }

        // DSpark's expert cache folds its pick counters in between passes (as the server and `spec-draft` do after every pass)
        if let Some((ds, _)) = dr.dspark.as_mut() {
            ds.maintain(&*gm)?;
        }

        // ---- hand out, learn
        let t_h = Instant::now();
        if diag {
            eprintln!(
                "specdiag pass {}: nrows={} keeps={:?} drafts_ok={:?} lens={:?} srcs={:?}",
                stats.steps + 1,
                nrows,
                pass_keeps,
                accs.iter().map(|a| a.drafts_ok).collect::<Vec<_>>(),
                tokens.iter().map(|t| t.len()).collect::<Vec<_>>(),
                srcs
            );
        }
        for s in 0..b {
            let toks = emitted(&drafts[s], &accs[s]);
            stats.note(s, srcs[s], drafts[s].len(), &accs[s]);
            dr.suffix[s].commit(&toks);
            out[s].extend_from_slice(&toks);
            if diag { dlog[s].extend(pass_logits[s].drain(..)); drows[s].extend(pass_rows[s].drain(..)); }
            pending[s] = accs[s].bonus;
        }
        stats.rows += nrows;
        stats.steps += 1;
        stats.post_ms += t_h.elapsed().as_secs_f64() * 1e3;
    }
    stats.wall_ms = t_all.elapsed().as_secs_f64() * 1e3;
    Ok(SpecRun { out, stats, logits: dlog, diag_rows: drows })
}

/// `--spec-verify-parity` needs the exact configuration: no fused f16 Q6 GEMM (it rounds x, so rows of different batch sizes
/// differ from `step` in the last bits and a near-tie can flip) and no expert deferral (it changes outputs by design).
pub fn parity_env_ok() -> Result<()> {
    ensure!(
        super::super::q6k_hmma_min_m() == usize::MAX,
        "--spec-verify-parity needs DSX_Q6K_HMMA=0: the fused f16 Q6 GEMM rounds x, so rows of different batch sizes differ in the last bits"
    );
    ensure!(crate::handoff::defer().is_none(), "--spec-verify-parity needs DSX_DEFER unset: expert deferral changes outputs by design");
    ensure!(
        std::env::var("DSX_ADAPT").ok().and_then(|v| v.parse::<usize>().ok()) == Some(0),
        "--spec-verify-parity needs DSX_ADAPT=0: adaptive residency moves experts between passes, so the plain run would see another placement"
    );
    Ok(())
}

/// One batch size of the speculative `bench-batch`: prefill `b` streams, decode `n` tokens each speculatively, print the
/// statistics; with `parity`, decode the same prompts plainly and compare token for token.
#[allow(clippy::too_many_arguments)]
pub fn bench_streams(
    gm: &mut GpuModel<'_>,
    m: &Model,
    scratch: &BatchScratch,
    vs: &mut VerifyScratch,
    slots: &mut [KvSlot],
    mut dspark: Option<DsparkRef<'_>>,
    prompt: &[u32],
    b: usize,
    n: usize,
    chunk: usize,
    kind: SpecKind,
    k_req: usize,
    parity: bool,
) -> Result<SpecStats> {
    ensure!(b >= 1 && b <= slots.len(), "bench_streams: {b} streams");
    if parity {
        parity_env_ok()?;
        // tiering moves experts between passes as well; it is on whenever the placement can swap sets
        ensure!(!gm.tier_swap && gm.adapt == 0, "--spec-verify-parity: this placement tiers experts between passes; run with DSX_ADAPT=0 and a placement that does not swap (e.g. no --rank)");
    }
    let same = std::env::var_os("DSX_BENCH_SAME").is_some();
    let prompts: Vec<Vec<u32>> = (0..b).map(|s| stream_prompt(prompt, s, m.cfg.vocab, same)).collect();
    // prefill every stream; DSpark observes each prompt's captured tail right away (the next prefill overwrites it)
    let prefill = |gm: &mut GpuModel<'_>, slots: &mut [KvSlot], ds: &mut Option<DsparkRef<'_>>| -> Result<Vec<u32>> {
        let mut first = Vec::with_capacity(b);
        for (s, p) in prompts.iter().enumerate() {
            slots[s].reset();
            let (mut off, mut last) = (0, None);
            while off < p.len() {
                let end = (off + chunk).min(p.len());
                last = gm.prefill_slot_chunk(&mut slots[s], &p[off..end], end == p.len())?;
                off = end;
            }
            first.push(argmax(&last.ok_or_else(|| anyhow!("empty prompt"))?));
            if let Some((d, sts)) = ds.as_mut() {
                d.swap_stream(&mut sts[s]);
                d.invalidate();
                let r = d.observe_prefill(&*gm);
                d.swap_stream(&mut sts[s]);
                r?;
            }
        }
        Ok(first)
    };

    let first = prefill(gm, slots, &mut dspark)?;
    let mut dr = Drafters { suffix: (0..b).map(|_| SuffixDrafter::new()).collect(), dspark };
    for (s, p) in prompts.iter().enumerate() {
        dr.suffix[s].index_prompt(p);
    }
    let run = spec_decode(gm, scratch, vs, slots, &first, &mut dr, kind, k_req, n)?;
    println!("batch B={b} {}", run.stats.report());
    println!("  s0 = {:?}", &run.out[0][..run.out[0].len().min(n)]);

    if parity {
        let first = prefill(gm, slots, &mut None)?;
        let active: Vec<usize> = (0..b).collect();
        let mut cur = first;
        let mut plain: Vec<Vec<u32>> = vec![Vec::with_capacity(n); b];
        let diag = std::env::var_os("DSX_SPEC_DIAG").is_some();
        let mut plog: Vec<Vec<Vec<f32>>> = if diag { (0..b).map(|_| Vec::with_capacity(n)).collect() } else { vec![] };
        for _ in 0..n {
            let lg = gm.decode_batch_step(scratch, slots, &active, &cur)?;
            for (s, l) in lg.iter().enumerate() {
                let t = argmax(l);
                plain[s].push(t);
                if diag { plog[s].push(l.clone()); }
                cur[s] = t;
            }
        }
        let top2 = |v: &[f32]| {
            let mut a = (0usize, f32::NEG_INFINITY);
            let mut b2 = (0usize, f32::NEG_INFINITY);
            for (i, &x) in v.iter().enumerate() {
                if x > a.1 { b2 = a; a = (i, x); } else if x > b2.1 { b2 = (i, x); }
            }
            (a, b2)
        };
        let mut worst_diff = 0f32;
        let mut bad = 0;
        for s in 0..b {
            let spec = &run.out[s][..n.min(run.out[s].len())];
            match spec.iter().zip(&plain[s]).position(|(a, p)| a != p) {
                Some(i) => {
                    bad += 1;
                    println!("  parity stream {s}: FIRST DIVERGENCE at token {i}: spec {} plain {}", spec[i], plain[s][i]);
                    if diag && i < plog[s].len() && i < run.logits[s].len() {
                        let (p1, p2) = top2(&plog[s][i]);
                        let (s1, s2) = top2(&run.logits[s][i]);
                        let (mut mx, mut se, mut n2) = (0f32, 0f32, 0f32);
                        let mut same_len = plog[s][i].len() == run.logits[s][i].len();
                        if same_len {
                            for (x, y) in plog[s][i].iter().zip(&run.logits[s][i]) {
                                let d = (x - y).abs();
                                if d > mx { mx = d; }
                                se += d * d; n2 += x * x;
                            }
                        } else { same_len = false; }
                        println!("    diag: plain top2 {} ({:.5}) {} ({:.5}) gap {:.5}; spec top2 {} ({:.5}) {} ({:.5}) gap {:.5}; logits maxabs diff {:.6}, nrms {:.3e}, same_len {same_len}",
                            p1.0, p1.1, p2.0, p2.1, p1.1 - p2.1, s1.0, s1.1, s2.0, s2.1, s1.1 - s2.1, mx, (se / n2.max(1e-30)).sqrt());
                    }
                }
                None if spec.len() < n => {
                    bad += 1;
                    println!("  parity stream {s}: spec produced only {} of {n} tokens", spec.len());
                }
                None => println!("  parity stream {s}: {n} tokens identical"),
            }
            if diag {
                let mut nd = 0usize;
                let mut rows: Vec<(usize, f32, bool, f32, f32, usize)> = Vec::new();
                for (i, (pl, sl)) in plog[s].iter().zip(&run.logits[s]).enumerate() {
                    if pl.len() != sl.len() { continue; }
                    let mut mx = 0f32;
                    for (x, y) in pl.iter().zip(sl) {
                        let d = (x - y).abs();
                        if d > mx { mx = d; }
                    }
                    if mx > worst_diff { worst_diff = mx; }
                    if mx > 1e-3 { nd += 1; }
                    let (p1, p2) = top2(pl);
                    let (q1, q2) = top2(sl);
                    let pr = run.diag_rows[s].get(i).copied().unwrap_or(0);
                    rows.push((i, mx, p1.0 == q1.0, p1.1 - p2.1, q1.1 - q2.1, pr));
                }
                let mut bads: Vec<String> = rows.iter().filter(|r| r.1 > 1e-3).map(|r| format!("i{} rows={} d={:.3} same={}", r.0, r.5, r.1, r.2)).collect();
                bads.sort();
                rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let top: Vec<String> = rows.iter().take(4).map(|r| format!("i{} d={:.4} same={} pgap={:.4} sgap={:.4} rows={}", r.0, r.1, r.2, r.3, r.4, r.5)).collect();
                println!("  diag stream {s}: {} rendered tokens, {} with |diff|>1e-3; worst: {}", rows.len(), nd, top.join("; "));
                if !bads.is_empty() { println!("    diag stream {s} bad: {}", bads.join("; ")); }
            }
        }
        if diag { println!("  diag: worst |spec-plain| logit diff over all compared rows: {worst_diff:.6}"); }
        ensure!(bad == 0, "spec-verify-parity: {bad} of {b} streams differ from plain decode");
        println!("  parity B={b}: PASS ({n} tokens x {b} streams identical to plain decode)");
    }
    Ok(run.stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan(lens: &[usize], pos: &[usize]) -> RowPlan {
        let toks: Vec<Vec<u32>> = lens.iter().enumerate().map(|(s, &l)| (0..l as u32).map(|j| 100 * s as u32 + j).collect()).collect();
        let st: Vec<StreamIn<'_>> = toks.iter().enumerate().map(|(s, t)| StreamIn { slot: s, tokens: t }).collect();
        plan_rows(&st, lens.len(), |si| pos[si], MAX_BATCH).unwrap()
    }

    #[test]
    fn rows_map_to_slot_and_increasing_positions() {
        let p = plan(&[8, 8, 8, 8], &[10, 200, 3, 0]);
        assert_eq!(p.rows.len(), 32);
        assert_eq!(p.first, vec![0, 8, 16, 24]);
        for (r, row) in p.rows.iter().enumerate() {
            let s = r / 8;
            assert_eq!((row.stream, row.slot, row.j), (s, s, r % 8));
            assert_eq!(row.pos, p.p0[s] + row.j, "row {r}: position = slot.pos + offset");
            assert_eq!(row.token, 100 * s as u32 + row.j as u32);
        }
        for s in 0..4 {
            let rs = &p.rows[p.first[s]..p.first[s] + p.len[s]];
            assert!(rs.windows(2).all(|w| w[1].pos == w[0].pos + 1), "positions of a stream strictly increase by one");
        }
    }

    #[test]
    fn uneven_streams_pack_and_the_limit_is_max_batch() {
        let p = plan(&[1, 8, 3, 20], &[0, 0, 0, 0]);
        assert_eq!((p.first.clone(), p.len.clone()), (vec![0, 1, 9, 12], vec![1, 8, 3, 20]));
        assert_eq!(p.rows.len(), 32);
        let toks = [vec![1u32; 17], vec![2u32; 16]];
        let st: Vec<StreamIn<'_>> = toks.iter().enumerate().map(|(s, t)| StreamIn { slot: s, tokens: t }).collect();
        assert!(plan_rows(&st, 2, |_| 0, MAX_BATCH).is_err(), "33 rows do not fit");
        assert!(plan_rows(&st, 2, |_| 0, 33).is_ok());
    }

    #[test]
    fn plan_rejects_duplicate_slots_empty_streams_and_bad_slots() {
        let t = [1u32, 2];
        let dup = [StreamIn { slot: 0, tokens: &t }, StreamIn { slot: 0, tokens: &t }];
        assert!(plan_rows(&dup, 2, |_| 0, 32).is_err());
        let empty = [StreamIn { slot: 0, tokens: &[] }];
        assert!(plan_rows(&empty, 1, |_| 0, 32).is_err());
        let oob = [StreamIn { slot: 3, tokens: &t }];
        assert!(plan_rows(&oob, 2, |_| 0, 32).is_err());
        assert!(plan_rows(&[], 2, |_| 0, 32).is_err());
    }

    #[test]
    fn draft_cap_fills_the_pass() {
        assert_eq!(draft_cap(4, 32, 7), 7, "4 streams x 8 rows = 32");
        assert_eq!(draft_cap(4, 32, 12), 7);
        assert_eq!(draft_cap(8, 32, 7), 3, "8 streams x 4 rows");
        assert_eq!(draft_cap(32, 32, 7), 0, "32 streams: plain decode");
        assert_eq!(draft_cap(1, 32, 7), 7);
        assert_eq!(draft_cap(3, 32, 7), 7, "10 rows each would fit, K stays at the request");
    }

    #[test]
    fn greedy_accept_all_none_and_partial() {
        // all 3 drafts hit: the bonus is the extra token after the last row
        let a = greedy_accept(&[5, 6, 7], &[5, 6, 7, 9]);
        assert_eq!(a, Accepted { drafts_ok: 3, bonus: 9 });
        assert_eq!(a.keep(), 4);
        assert_eq!(emitted(&[5, 6, 7], &a), vec![5, 6, 7, 9]);
        // the first draft misses: only the pending token's row stays, the bonus is the correction
        let a = greedy_accept(&[5, 6, 7], &[4, 6, 7, 9]);
        assert_eq!(a, Accepted { drafts_ok: 0, bonus: 4 });
        assert_eq!(a.keep(), 1);
        assert_eq!(emitted(&[5, 6, 7], &a), vec![4]);
        // a later hit after a miss does not count
        let a = greedy_accept(&[5, 6, 7], &[5, 0, 7, 9]);
        assert_eq!((a.drafts_ok, a.bonus, a.keep()), (1, 0, 2));
        assert_eq!(emitted(&[5, 6, 7], &a), vec![5, 0]);
        // no drafts: a plain step
        let a = greedy_accept(&[], &[3]);
        assert_eq!((a.drafts_ok, a.bonus, a.keep()), (0, 3, 1));
    }

    #[test]
    fn argmax_takes_the_lowest_of_equal_maxima_and_skips_nan() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, 1.0, 0.5]), 1);
        assert_eq!(argmax(&[-2.0, -1.0, -3.0]), 1);
        assert_eq!(argmax(&[7.0]), 0);
    }

    #[test]
    fn ring_runs_cover_the_rows_once_and_wrap_at_most_once() {
        let w = 128;
        assert_eq!(ring_runs(10, 0, 8, w), vec![(10, 0, 8)]);
        assert_eq!(ring_runs(10, 3, 8, w), vec![(13, 3, 5)]);
        // wraps the ring: position 126 is slot 126, 128 is slot 0
        assert_eq!(ring_runs(126, 0, 5, w), vec![(126, 0, 2), (0, 2, 3)]);
        assert_eq!(ring_runs(126, 3, 5, w), vec![(1, 3, 2)]);
        assert!(ring_runs(5, 4, 4, w).is_empty());
        // every row appears once, in order, with the right slot
        for p0 in [0usize, 1, 127, 128, 255, 1000] {
            for len in 1..=32usize {
                for from in 0..len {
                    let runs = ring_runs(p0, from, len, w);
                    assert!(runs.len() <= 2);
                    let mut j = from;
                    for (s0, r0, n) in runs {
                        assert_eq!(r0, j);
                        for q in 0..n {
                            assert_eq!((p0 + j + q) % w, s0 + q, "p0 {p0} row {}", j + q);
                        }
                        j += n;
                    }
                    assert_eq!(j, len);
                }
            }
        }
    }

    /// The rollback arithmetic of `commit_verify`: after keeping `k` of `len` rows the ring must hold, for every slot, what `k`
    /// sequential single-token steps leave. Simulated on a small ring whose slots hold the position written there.
    #[test]
    fn rewind_restores_exactly_the_ring_of_k_single_steps() {
        let w = 8;
        for p0 in [0usize, 3, 7, 8, 13] {
            for len in 1..=6usize {
                for k in 1..=len {
                    let before: Vec<Option<usize>> = (0..w).map(|s| (0..p0).rev().find(|p| p % w == s)).collect();
                    // the snapshot of the slots the pass overwrites, taken first; then the pass writes every row
                    let snap: Vec<Option<usize>> = (0..len).map(|j| before[(p0 + j) % w]).collect();
                    let mut ring = before.clone();
                    for j in 0..len {
                        ring[(p0 + j) % w] = Some(p0 + j);
                    }
                    // rewind rows k..len from the snapshot, run by run
                    for (s0, r0, n) in ring_runs(p0, k, len, w) {
                        for q in 0..n {
                            ring[s0 + q] = snap[r0 + q];
                        }
                    }
                    let mut want = before.clone();
                    for j in 0..k {
                        want[(p0 + j) % w] = Some(p0 + j);
                    }
                    assert_eq!(ring, want, "p0 {p0} len {len} keep {k}");
                }
            }
        }
    }

    #[test]
    fn hybrid_uses_suffix_when_it_has_two_tokens_else_dspark() {
        let ds = |_k: usize| -> Result<Vec<u32>> { Ok(vec![9, 9, 9, 9]) };
        let (d, s) = pick_draft(SpecKind::Hybrid, vec![1, 2, 3], 7, ds).unwrap();
        assert_eq!((d, s), (vec![1, 2, 3], Src::Suffix));
        let (d, s) = pick_draft(SpecKind::Hybrid, vec![1], 7, ds).unwrap();
        assert_eq!((d, s), (vec![9, 9, 9, 9], Src::Dspark));
        let (d, s) = pick_draft(SpecKind::Hybrid, vec![], 3, ds).unwrap();
        assert_eq!((d, s), (vec![9, 9, 9], Src::Dspark), "DSpark's draft is cut to K");
        // DSpark has nothing: the short suffix draft is better than none
        let none = |_k: usize| -> Result<Vec<u32>> { Ok(vec![]) };
        let (d, s) = pick_draft(SpecKind::Hybrid, vec![4], 7, none).unwrap();
        assert_eq!((d, s), (vec![4], Src::Suffix));
        let (d, s) = pick_draft(SpecKind::Hybrid, vec![], 7, none).unwrap();
        assert_eq!((d, s), (vec![], Src::None));
    }

    #[test]
    fn suffix_and_dspark_kinds_do_not_cross_over_and_off_drafts_nothing() {
        let boom = |_k: usize| -> Result<Vec<u32>> { Err(anyhow!("DSpark must not run")) };
        let (d, s) = pick_draft(SpecKind::Suffix, vec![1, 2, 3, 4], 2, boom).unwrap();
        assert_eq!((d, s), (vec![1, 2], Src::Suffix), "cut to K, DSpark never asked");
        let (d, s) = pick_draft(SpecKind::Suffix, vec![], 2, boom).unwrap();
        assert_eq!((d, s), (vec![], Src::None));
        let (d, s) = pick_draft(SpecKind::Off, vec![1, 2], 2, boom).unwrap();
        assert_eq!((d, s), (vec![], Src::None));
        let (d, s) = pick_draft(SpecKind::Dspark, vec![1, 2, 3], 3, |k| Ok(vec![5; k + 2])).unwrap();
        assert_eq!((d, s), (vec![5, 5, 5], Src::Dspark), "suffix text is ignored");
        assert!(pick_draft(SpecKind::Dspark, vec![], 3, boom).is_err(), "a DSpark failure surfaces");
        // hybrid with a good suffix never calls DSpark
        let (d, s) = pick_draft(SpecKind::Hybrid, vec![1, 2], 7, boom).unwrap();
        assert_eq!((d, s), (vec![1, 2], Src::Suffix));
    }

    #[test]
    fn spec_kind_parses_and_flags_dspark() {
        assert_eq!(SpecKind::parse("off").unwrap(), SpecKind::Off);
        assert_eq!(SpecKind::parse("suffix").unwrap(), SpecKind::Suffix);
        assert!(SpecKind::parse("hybrid").unwrap().needs_dspark());
        assert!(SpecKind::parse("dspark").unwrap().needs_dspark());
        assert!(!SpecKind::Suffix.needs_dspark());
        assert!(SpecKind::parse("medusa").is_err());
    }

    #[test]
    fn stream_prompt_matches_the_plain_bench_rule() {
        let p = [1u32, 2, 3, 4, 5];
        assert_eq!(stream_prompt(&p, 0, 129_280, false), p.to_vec());
        assert_eq!(stream_prompt(&p, 2, 129_280, false), vec![1, 2, 3, 4, 5 + 34]);
        assert_eq!(stream_prompt(&p, 2, 129_280, true), p.to_vec());
        assert_eq!(stream_prompt(&[1, 2], 3, 100, false), vec![1, 2], "prompts of 2 tokens stay");
        assert_eq!(stream_prompt(&[1, 2, 65_530], 1, 129_280, false), vec![1, 2, (65_530 + 17) % 65_536]);
    }

    #[test]
    fn stats_report_acceptance_and_throughput() {
        let mut st = SpecStats::new(2);
        // pass 1: stream 0 drafted 4 from the suffix, 3 accepted; stream 1 drafted 2 from DSpark, none accepted
        st.note(0, Src::Suffix, 4, &Accepted { drafts_ok: 3, bonus: 1 });
        st.note(1, Src::Dspark, 2, &Accepted { drafts_ok: 0, bonus: 1 });
        st.steps = 1;
        st.rows = 8;
        st.wall_ms = 100.0;
        assert_eq!(st.emitted, vec![4, 1]);
        assert_eq!((st.drafted, st.accepted), ([4, 2], [3, 0]));
        assert!((st.accept_rate() - 0.5).abs() < 1e-9);
        assert!((st.tok_per_step() - 2.5).abs() < 1e-9);
        assert!((st.mean_k() - 3.0).abs() < 1e-9);
        assert!((st.agg_tok_s() - 50.0).abs() < 1e-9, "5 tokens in 100 ms");
        let r = st.report();
        assert!(r.contains("accepted 50.0%") && r.contains("suffix 3/4 (75%)") && r.contains("dspark 0/2 (0%)") && r.contains("50.00 tok/s aggregate"), "{r}");
        // nothing drafted: plain decode, 1 token a step
        let mut plain = SpecStats::new(1);
        plain.note(0, Src::None, 0, &Accepted { drafts_ok: 0, bonus: 2 });
        plain.steps = 1;
        assert_eq!((plain.accept_rate(), plain.tok_per_step(), plain.mean_k()), (0.0, 1.0, 0.0));
    }
}
