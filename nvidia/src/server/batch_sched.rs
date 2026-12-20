//! Continuous-batching scheduler primitives for CPU-offloaded MoE (2x RTX 2080 Ti + Broadwell DDR4).
//!
//! Two hard constraints govern multi-stream serving on a DDR4 host:
//! 1. **DRAM-byte decode budget (`DramBudgetAdmission`)**: dense weights are read once per step regardless of batch
//!    size, so a token budget (e.g. 4096) makes sense for prefill, NOT for CPU-offloaded decode. Every active stream
//!    adds CPU-resident routed expert reads; beyond ~60% of host DDR4 bandwidth, per-step latency climbs past the
//!    interactive SLO and 4-8 streams collapse. `DramBudgetAdmission` tracks an EMA of per-token CPU picks and expert
//!    reuse across active slots, admitting a new slot only when the predicted step DRAM bytes fit inside
//!    `slo_ms * bw_frac * dram_gbs`.
//! 2. **Strict D/P non-overlap (`DpTimeSlicer`)**: a prefill chunk (`P-step`) streams 18-24 GB/s of experts over PCIe
//!    and a decode step (`D-step`) pulls 25-36 GB/s of CPU experts from DRAM. Overlapping them collapses both; instead
//!    `DpTimeSlicer` alternates non-overlapping D and P quanta with a configurable duty cycle (default 50%: after a
//!    P-step of `t_p` ms, run D-steps for at least `t_p` ms before the next P-step) and orders active slots by
//!    `prefix_family_id` to maximize cross-stream expert reuse `rho`.

/// Most concurrent decode slots (`--parallel`): the exchange, the batch scratch and the KV pool are sized for this many
/// (`handoff::MAX_BATCH`, which a test compares this with).
pub const MAX_PARALLEL: usize = 32;
/// Default interactive decode SLO per step (ms), the floor of the SLO `DramBudgetConfig::for_slots` derives
/// (`DSX_ADMISSION_SLO_MS` replaces the derived value outright).
///
/// A measured B=8 step on Maya-S takes ~116 ms (68.7 tok/s aggregate), so a 120 ms floor left B=8 no margin: at the
/// predictor's prior it capped admission at B=5 (B=6 predicts 3.70 GB against a 3.60 GB budget) and `--parallel 8` queued
/// two of eight requests for seconds (48.9 tok/s live vs 68.7 in `bench-batch`). 220 ms admits B=8 at the prior with 27%
/// headroom (4.80 of 6.60 GB), while the cold-miss regime (5 CPU picks/tok/layer, no overlap) is still rejected from B=4.
/// Measured live at `--parallel 8`: max queue wait 7270 -> 385 ms, throughput +11.6%.
pub const DEFAULT_SLO_MS: f64 = 220.0;
/// Measured Broadwell 4-channel DDR4 streaming ceiling (GB/s, `Q8_0` 16T measured 47.8 GB/s; peak ~55 GB/s).
pub const DEFAULT_DRAM_GBS: f64 = 50.0;
/// Fraction of host DRAM bandwidth reserved for CPU expert reads during a D-step (rest = adaptive swaps + OS + Engram).
pub const DEFAULT_DRAM_FRAC: f64 = 0.60;

/// Broadwell AVX2 multi-token CPU kernel cost multiplier `cost(nt)` relative to `nt = 1`,
/// measured via `cpubench t16` on Xeon E5-2698 v4 (16 physical cores):
/// nt=1: 1.00, nt=2: 1.14, nt=4: 1.54, nt=8: 2.24, nt=16: 4.44.
pub fn broadwell_nt_cost(nt: f64) -> f64 {
    const XS: [f64; 5] = [1.0, 2.0, 4.0, 8.0, 16.0];
    const YS: [f64; 5] = [1.0, 1.14, 1.54, 2.24, 4.44];
    if nt <= 1.0 {
        return 1.0;
    }
    for i in 0..XS.len() - 1 {
        if nt <= XS[i + 1] {
            let t = (nt - XS[i]) / (XS[i + 1] - XS[i]);
            return YS[i] + t * (YS[i + 1] - YS[i]);
        }
    }
    YS[4] * (nt / XS[4])
}

/// Configuration for the DRAM-budget admission controller.
#[derive(Clone, Debug)]
pub struct DramBudgetConfig {
    /// Maximum active decode slots (`<= MAX_PARALLEL`, the engine's `handoff::MAX_BATCH`).
    pub max_slots: usize,
    /// Target per-D-step latency budget in milliseconds.
    pub slo_ms: f64,
    /// Effective host DRAM streaming bandwidth in GB/s.
    pub dram_gbs: f64,
    /// Fraction of DRAM bandwidth budget usable for CPU experts in a single D-step.
    pub bw_frac: f64,
    /// Mean serialized bytes of one routed expert (gate+up+down), e.g. ~8.8 MB for T16, ~7.6 MB for Maya-XS, ~11.4 MB for IQ2_XS.
    pub expert_bytes: f64,
    /// Number of MoE layers (40 on DeepSeek-V4.1-Flash).
    pub n_layers: usize,
    /// EMA smoothing factor for observed CPU picks per token and cross-stream reuse.
    pub ema_alpha: f64,
}

/// `DSX_ADMISSION_SLO_MS`: the per-step latency budget (ms) the admission holds the predicted DRAM bytes to, in place of
/// the one `DramBudgetConfig::for_slots` derives from `--parallel`. Unset, empty, not a positive number: `None`.
pub fn slo_ms_from_env() -> Option<f64> {
    std::env::var("DSX_ADMISSION_SLO_MS").ok().and_then(|v| parse_slo_ms(&v))
}

fn parse_slo_ms(v: &str) -> Option<f64> {
    v.trim().parse::<f64>().ok().filter(|ms| ms.is_finite() && *ms > 0.0)
}

impl DramBudgetConfig {
    /// The config of an engine with `max_slots` decode slots of `expert_bytes` routed experts over `n_layers` layers.
    ///
    /// `slo_ms` (`slo_ms_from_env()`) is used as given. Without it the SLO is `DEFAULT_SLO_MS`, or more when the cold-start
    /// prediction for all `max_slots` streams needs more (+10%): the bytes a step reads grow with the batch, so a fixed
    /// 220 ms would stop `--parallel 16` or `32` well short of N on the priors alone (before a single step measured the
    /// overlap between streams). Up to 8 slots the prior fits under `DEFAULT_SLO_MS` (B=8 predicts 176 ms), so those
    /// run at the floor. This only sets where the start is: `observe_step` still moves the prediction, and a
    /// real DDR4 overload (low overlap, many cold picks) throttles admission below `max_slots` as before.
    pub fn for_slots(max_slots: usize, expert_bytes: f64, n_layers: usize, slo_ms: Option<f64>) -> Self {
        let mut cfg = Self { max_slots, expert_bytes, n_layers, ..Self::default() };
        cfg.slo_ms = slo_ms.unwrap_or_else(|| {
            let cold = DramBudgetAdmission::new(cfg.clone()).predict_step_bytes(max_slots);
            (1.1 * cold / (cfg.dram_gbs * cfg.bw_frac * 1e6)).max(DEFAULT_SLO_MS)
        });
        cfg
    }
}

impl Default for DramBudgetConfig {
    fn default() -> Self {
        Self {
            max_slots: MAX_PARALLEL,
            slo_ms: DEFAULT_SLO_MS,
            dram_gbs: DEFAULT_DRAM_GBS,
            bw_frac: DEFAULT_DRAM_FRAC,
            expert_bytes: 9_200_000.0,
            n_layers: 40,
            ema_alpha: 0.15,
        }
    }
}

/// Online DRAM-byte admission controller for `BatchEngine::has_room()`.
#[derive(Clone, Debug)]
pub struct DramBudgetAdmission {
    cfg: DramBudgetConfig,
    /// EMA of CPU-executed expert picks per token per layer (range 0..=6; initial prior ~1.5).
    ema_cpu_picks_per_tok_layer: f64,
    /// EMA of cross-stream expert overlap `rho` in `[0.0, 0.95]` (initial prior 0.10).
    ema_rho: f64,
    /// EMA of cache dilution exponent `gamma` (`p_cpu(B)` scales as `B^gamma`, prior 0.25).
    ema_gamma: f64,
    /// Total D-step observations recorded.
    observations: u64,
}

impl DramBudgetAdmission {
    pub fn new(cfg: DramBudgetConfig) -> Self {
        Self {
            cfg,
            ema_cpu_picks_per_tok_layer: 1.5,
            ema_rho: 0.10,
            ema_gamma: 0.25,
            observations: 0,
        }
    }

    /// Maximum effective CPU bytes allowed in one D-step under the configured SLO and DRAM ceiling.
    /// `slo_ms * 1e-3 * (dram_gbs * 1e9) * bw_frac = slo_ms * dram_gbs * bw_frac * 1e6`.
    pub fn step_byte_budget(&self) -> f64 {
        (self.cfg.slo_ms * self.cfg.dram_gbs * self.cfg.bw_frac * 1e6).max(1.0)
    }

    /// Predict effective CPU DRAM bytes for a D-step of `b` concurrent decode streams.
    ///
    /// Uses the Audit-2 multi-token model:
    /// - `nbar = 1 + (b - 1) * rho` = average tokens sharing each unique CPU expert;
    /// - `u_per_layer = (b * picks_per_tok_layer * dilution) / nbar`;
    /// - effective bytes scale by `broadwell_nt_cost(nbar)` per unique expert read.
    pub fn predict_step_bytes(&self, b: usize) -> f64 {
        if b == 0 {
            return 0.0;
        }
        let bf = b as f64;
        let nbar = (1.0 + (bf - 1.0) * self.ema_rho.clamp(0.0, 0.95)).max(1.0);
        // Mild hit-rate dilution as more unrelated streams share the adaptive GPU cache.
        let dilution = bf.powf(self.ema_gamma.clamp(0.0, 0.5)).min(2.0);
        let picks = (self.ema_cpu_picks_per_tok_layer * dilution).min(6.0);
        let unique_per_layer = (bf * picks) / nbar;
        let cost_mult = broadwell_nt_cost(nbar);
        unique_per_layer * (self.cfg.n_layers as f64) * self.cfg.expert_bytes * cost_mult
    }

    /// Whether a new stream can be admitted given `active_slots` currently running streams.
    /// Always admits `b == 1` (so the engine can never deadlock with 0 active streams) when `max_slots >= 1`.
    pub fn can_admit(&self, active_slots: usize) -> bool {
        if active_slots >= self.cfg.max_slots {
            return false;
        }
        if active_slots == 0 {
            return true;
        }
        self.predict_step_bytes(active_slots + 1) <= self.step_byte_budget()
    }

    /// Highest batch size `B <= max_slots` that fits inside the current DRAM byte budget (always >= 1 if `max_slots >= 1`).
    pub fn max_admissible_batch(&self) -> usize {
        if self.cfg.max_slots == 0 {
            return 0;
        }
        let mut best = 1;
        for b in 2..=self.cfg.max_slots {
            if self.predict_step_bytes(b) <= self.step_byte_budget() {
                best = b;
            } else {
                break;
            }
        }
        best
    }

    /// Update the predictor after observing a real D-step of `b` tokens across all layers:
    /// - `total_cpu_picks`: total `(token, expert)` pairs sent to CPU across all layers in the step.
    /// - `unique_cpu_experts`: sum across layers of distinct CPU experts executed in the step (`handoff::CpuStats::unique`).
    ///   Not the picks count: equal arguments read as zero cross-stream overlap (`nbar = 1`, `rho = 0`) and throttle
    ///   `--parallel 8` admission to about B <= 5.
    pub fn observe_step(&mut self, b: usize, total_cpu_picks: usize, unique_cpu_experts: usize) {
        if b == 0 || self.cfg.n_layers == 0 {
            return;
        }
        let a = if self.observations == 0 { 1.0 } else { self.cfg.ema_alpha };
        let picks_per_tok_layer = (total_cpu_picks as f64) / ((b * self.cfg.n_layers) as f64);
        self.ema_cpu_picks_per_tok_layer = (1.0 - a) * self.ema_cpu_picks_per_tok_layer + a * picks_per_tok_layer.clamp(0.0, 6.0);
        if b > 1 && unique_cpu_experts > 0 && total_cpu_picks >= unique_cpu_experts {
            let nbar_obs = (total_cpu_picks as f64) / (unique_cpu_experts as f64);
            let rho_obs = ((nbar_obs - 1.0) / ((b - 1) as f64)).clamp(0.0, 0.95);
            self.ema_rho = (1.0 - a) * self.ema_rho + a * rho_obs;
        }
        self.observations += 1;
    }

    pub fn ema_cpu_picks_per_tok_layer(&self) -> f64 {
        self.ema_cpu_picks_per_tok_layer
    }

    pub fn ema_rho(&self) -> f64 {
        self.ema_rho
    }
}

/// End of the next prefill chunk of a `total`-token prompt that has `start` tokens done, for prefill buffers of `tmax`
/// rows and a decoder cone of `cone` tokens.
///
/// Earlier chunks skip the decoder half, so the last one must hold the whole cone (unless the prompt fits one chunk). When
/// fewer than `cone` tokens would be left after a full chunk, this chunk ends `cone` tokens before the prompt's end, so the
/// last one is exactly the cone. That needs `cone <= tmax`; with a smaller `--chunk` the old `.max(start + 1)` fallback
/// turned a long prompt into one-token chunks (one prefill step each, thousands of them), so it is an error instead.
pub fn prefill_chunk_end(start: usize, total: usize, tmax: usize, cone: usize) -> anyhow::Result<usize> {
    anyhow::ensure!(start < total, "prefill position {start} is past the prompt ({total} tokens)");
    let end = (start + tmax).min(total);
    if end == total || total - end >= cone {
        return Ok(end);
    }
    let end = total - cone.min(total);
    anyhow::ensure!(
        cone <= tmax && end > start,
        "a {total}-token prompt cannot be prefilled in chunks of {tmax} tokens: the last chunk must hold the {cone}-token decoder cone (start the server with --chunk >= {cone})"
    );
    Ok(end)
}

/// Which of the requests still prefilling share one packed prefill pass (`GpuModel::prefill_packed`): a burst of short prompts
/// otherwise prefills one request per pass, and every pass streams the experts no GPU holds again.
///
/// `cands`: the requests in arrival order, each as (rows of its next chunk, that chunk ends its prompt); a chunk that
/// `prefill_chunk_end` rejects is `(0, false)` and never joins. Returns the indices into `cands` that share the pass: the
/// first request always leads (a lone result is a plain single-sequence chunk), and each later one joins while the pass stays
/// within `budget` rows and, when its chunk ends its prompt, within `fin_max` rows (the decoder window: such a chunk runs
/// every decoder layer on all its rows, as a single sequence's pass does).
pub fn pack_plan(cands: &[(usize, bool)], budget: usize, fin_max: usize) -> Vec<usize> {
    let ok = |&(len, last): &(usize, bool)| len > 0 && len <= budget && (!last || len <= fin_max);
    let Some(first) = cands.first() else { return vec![] };
    if !ok(first) {
        return vec![0];
    }
    let (mut picked, mut rows) = (vec![0], first.0);
    for (i, c) in cands.iter().enumerate().skip(1) {
        if ok(c) && rows + c.0 <= budget {
            picked.push(i);
            rows += c.0;
        }
    }
    picked
}

/// DSX_PACKED_PREFILL_FIN_MAX: the most rows a chunk that ends its prompt may have to join a packed pass. Default `window` (128):
/// every decoder layer then works on all of the chunk's rows, exactly the rows a single sequence's pass gives it. A larger
/// value packs longer final chunks too; their decoder layers then compute rows a single pass's cone would skip (results for
/// the rows that matter are the same, the extra rows are wasted work): only validated against the single pass up to `window`.
pub fn pack_fin_max(window: usize) -> usize {
    std::env::var("DSX_PACKED_PREFILL_FIN_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(window)
}

/// Decision returned by [`DpTimeSlicer::next_action`]: never overlaps D and P.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepKind {
    Idle,
    Decode,
    Prefill,
}

/// Strictly non-overlapping D-step / P-step time-slicer with duty-cycle accounting.
///
/// After a P-step takes `t_p` ms, `decode_debt_ms` grows by `t_p * (1 - p_duty) / p_duty`.
/// While `decode_debt_ms > 0` and at least one decode slot is ready, the slicer forces D-steps so long
/// prompt prefills cannot starve active interactive streams.
#[derive(Clone, Debug)]
pub struct DpTimeSlicer {
    /// Target fraction of wall time allowed for P-steps when decode work is also queued (default 0.50).
    p_duty: f64,
    /// Remaining decode time debt (ms) owed before the next P-step may run when decode slots are ready.
    decode_debt_ms: f64,
    /// Maximum debt cap (ms) so one huge prefill doesn't starve new arrivals forever.
    max_debt_ms: f64,
    /// Whether a step is currently in flight (debug invariant for strict non-overlap).
    in_flight: Option<StepKind>,
    pub d_steps: u64,
    pub p_steps: u64,
    pub d_total_ms: f64,
    pub p_total_ms: f64,
}

impl DpTimeSlicer {
    /// `p_duty` in `(0.05, 0.95]` (default `0.50`: equal wall-time budget for D and P under contention).
    pub fn new(p_duty: f64, max_debt_ms: f64) -> Self {
        Self {
            p_duty: p_duty.clamp(0.05, 0.95),
            decode_debt_ms: 0.0,
            max_debt_ms: max_debt_ms.max(1.0),
            in_flight: None,
            d_steps: 0,
            p_steps: 0,
            d_total_ms: 0.0,
            p_total_ms: 0.0,
        }
    }

    /// Choose the next strictly non-overlapping step.
    /// Returns `StepKind::Idle` if another step is still marked in-flight (safety guard) or neither queue has work.
    pub fn next_action(&mut self, has_decode: bool, has_prefill: bool) -> StepKind {
        if self.in_flight.is_some() {
            return StepKind::Idle;
        }
        let kind = match (has_decode, has_prefill) {
            (false, false) => StepKind::Idle,
            (true, false) => StepKind::Decode,
            (false, true) => StepKind::Prefill,
            (true, true) => {
                if self.decode_debt_ms > 0.0 {
                    StepKind::Decode
                } else {
                    StepKind::Prefill
                }
            }
        };
        if kind != StepKind::Idle {
            self.in_flight = Some(kind);
        }
        kind
    }

    /// Mark the active D-step finished with wall duration `ms`.
    pub fn finish_decode(&mut self, ms: f64) {
        debug_assert_eq!(self.in_flight, Some(StepKind::Decode));
        self.in_flight = None;
        let ms = ms.max(0.0);
        self.d_steps += 1;
        self.d_total_ms += ms;
        self.decode_debt_ms = (self.decode_debt_ms - ms).max(0.0);
    }

    /// Mark the active P-step finished with wall duration `ms`.
    pub fn finish_prefill(&mut self, ms: f64) {
        debug_assert_eq!(self.in_flight, Some(StepKind::Prefill));
        self.in_flight = None;
        let ms = ms.max(0.0);
        self.p_steps += 1;
        self.p_total_ms += ms;
        let debt_add = ms * ((1.0 - self.p_duty) / self.p_duty);
        self.decode_debt_ms = (self.decode_debt_ms + debt_add).min(self.max_debt_ms);
    }

    pub fn decode_debt_ms(&self) -> f64 {
        self.decode_debt_ms
    }

    pub fn is_busy(&self) -> bool {
        self.in_flight.is_some()
    }
}

/// Candidate slot descriptor for prefix-family cohort ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CohortCandidate {
    pub slot: usize,
    pub prefix_family_id: u64,
    /// Age (steps waited since last decode) to prevent starvation.
    pub wait_age: u32,
}

/// Select up to `cap` slots to step together in one D-step, grouping slots with the same `prefix_family_id`
/// together so their CPU-resident expert picks overlap (`rho` rises), while honoring starvation protection
/// (`max_wait_age`: any slot waiting >= `max_wait_age` steps is always selected first).
pub fn select_cohort(candidates: &[CohortCandidate], cap: usize, max_wait_age: u32) -> Vec<usize> {
    if candidates.is_empty() || cap == 0 {
        return Vec::new();
    }
    if candidates.len() <= cap {
        let mut out: Vec<CohortCandidate> = candidates.to_vec();
        out.sort_by_key(|c| (c.prefix_family_id, c.slot));
        return out.into_iter().map(|c| c.slot).collect();
    }
    // Count family sizes so larger shared-prefix cohorts are preferred.
    let mut fam_counts: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    for c in candidates {
        *fam_counts.entry(c.prefix_family_id).or_insert(0) += 1;
    }
    let mut ranked: Vec<CohortCandidate> = candidates.to_vec();
    ranked.sort_by(|a, b| {
        let a_starved = a.wait_age >= max_wait_age;
        let b_starved = b.wait_age >= max_wait_age;
        b_starved
            .cmp(&a_starved)
            .then_with(|| fam_counts[&b.prefix_family_id].cmp(&fam_counts[&a.prefix_family_id]))
            .then_with(|| a.prefix_family_id.cmp(&b.prefix_family_id))
            .then_with(|| b.wait_age.cmp(&a.wait_age))
            .then_with(|| a.slot.cmp(&b.slot))
    });
    ranked.into_iter().take(cap).map(|c| c.slot).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn broadwell_cost_curve_is_monotone_and_sublinear_per_token() {
        let c1 = broadwell_nt_cost(1.0);
        let c2 = broadwell_nt_cost(2.0);
        let c4 = broadwell_nt_cost(4.0);
        let c8 = broadwell_nt_cost(8.0);
        assert!((c1 - 1.0).abs() < 1e-9);
        assert!(c1 < c2 && c2 < c4 && c4 < c8);
        assert!(c8 / 8.0 < c4 / 4.0 && c4 / 4.0 < c2 / 2.0 && c2 / 2.0 < c1);
    }

    #[test]
    fn dram_budget_admits_within_slo_and_rejects_saturation() {
        let cfg = DramBudgetConfig {
            max_slots: 8,
            slo_ms: 120.0,
            dram_gbs: 55.0,
            bw_frac: 0.60,
            expert_bytes: 9_200_000.0,
            n_layers: 40,
            ema_alpha: 0.25,
        };
        let mut adm = DramBudgetAdmission::new(cfg);
        // Budget = 120 * 55 * 0.60 * 1e6 = 3.96 GB/step.
        assert!((adm.step_byte_budget() - 3.96e9).abs() < 1e3);
        // At 1.5 CPU picks/tok/layer, B=1..4 must be admissible.
        for active in 0..4 {
            assert!(adm.can_admit(active), "should admit active={active}");
        }
        // Now push CPU picks up to heavy cold-miss regime (4.5 picks/tok/layer, rho=0.02):
        // B=1 is still admitted (no deadlock), but large batches must be rejected before DDR4 saturates.
        for _ in 0..20 {
            adm.observe_step(4, 4 * 40 * 5, 4 * 40 * 5); // zero overlap, 5 CPU picks/tok/layer
        }
        assert!(adm.can_admit(0), "B=1 must always be admitted");
        assert!(!adm.can_admit(3), "B=4 under 5 cold CPU picks/layer must be rejected");
        assert!(adm.max_admissible_batch() < 4);
    }

    #[test]
    fn default_slo_admits_all_eight_streams_where_the_old_one_capped_at_five() {
        // eight slots through `for_slots`, the way `--parallel 8` builds its config; `Some(..)` pins the SLO so that
        // DSX_ADMISSION_SLO_MS (read by the caller, not here) cannot change what this test means
        let at = |slo_ms: Option<f64>| DramBudgetAdmission::new(DramBudgetConfig::for_slots(8, 9_200_000.0, 40, slo_ms));
        // the old 120 ms floor: B=6 predicts 3.70 GB against a 3.60 GB budget, so `--parallel 8` ran five streams
        assert_eq!(at(Some(120.0)).max_admissible_batch(), 5);
        assert!(!at(Some(120.0)).can_admit(5));
        // the derived SLO of eight slots is the 220 ms floor (the 176 ms prior sits under it): all eight, with headroom
        assert_eq!(DramBudgetConfig::for_slots(8, 9_200_000.0, 40, None).slo_ms, DEFAULT_SLO_MS);
        let adm = at(None);
        assert_eq!(adm.max_admissible_batch(), 8);
        assert!((0..8).all(|active| adm.can_admit(active)));
        assert!(adm.predict_step_bytes(8) < 0.8 * adm.step_byte_budget());
        // a measured-looking regime (2 CPU picks/tok/layer, rho 0.15) still fits eight
        let mut adm = at(None);
        adm.observe_step(8, 8 * 40 * 2, ((8 * 40 * 2) as f64 / 2.05) as usize);
        assert_eq!(adm.max_admissible_batch(), 8, "{} B predicted", adm.predict_step_bytes(8));
        // DDR4 saturation is still refused: 5 cold CPU picks/tok/layer with no overlap
        let mut adm = at(None);
        for _ in 0..20 {
            adm.observe_step(4, 4 * 40 * 5, 4 * 40 * 5);
        }
        assert!(adm.can_admit(0), "B=1 must always be admitted");
        assert!(adm.max_admissible_batch() < 4);
    }

    #[test]
    fn dp_time_slicer_enforces_non_overlap_and_duty_cycle() {
        let mut s = DpTimeSlicer::new(0.50, 30_000.0);
        // With both decode and prefill ready and zero debt, P-step starts.
        assert_eq!(s.next_action(true, true), StepKind::Prefill);
        assert!(s.is_busy());
        // Calling next_action while in flight must return Idle (strict non-overlap).
        assert_eq!(s.next_action(true, true), StepKind::Idle);
        // P-step takes 8000 ms -> owes 8000 ms of D-steps at 50% duty.
        s.finish_prefill(8000.0);
        assert!((s.decode_debt_ms() - 8000.0).abs() < 1e-6);

        // Must run D-steps until 8000 ms of decode has elapsed.
        for _ in 0..80 {
            assert_eq!(s.next_action(true, true), StepKind::Decode);
            s.finish_decode(100.0);
        }
        assert!(s.decode_debt_ms() <= 1e-6);
        // Debt repaid -> next P-step is permitted again.
        assert_eq!(s.next_action(true, true), StepKind::Prefill);
        s.finish_prefill(1000.0);
        // If no decode streams are active, P-step may continue immediately even with debt.
        assert_eq!(s.next_action(false, true), StepKind::Prefill);
        s.finish_prefill(1000.0);
    }

    /// chunk bounds of a whole prompt, or the planner's error
    fn plan(total: usize, tmax: usize, cone: usize) -> anyhow::Result<Vec<(usize, usize)>> {
        let (mut s, mut out) = (0, vec![]);
        while s < total {
            let e = prefill_chunk_end(s, total, tmax, cone)?;
            out.push((s, e));
            s = e;
        }
        Ok(out)
    }

    #[test]
    fn prefill_plan_ends_on_the_cone_and_never_exceeds_the_buffers() {
        let cone = 19 * 128;
        for tmax in [cone, cone + 1, 3000, 4096] {
            for total in 1..(3 * tmax + 50) {
                let p = plan(total, tmax, cone).unwrap();
                assert!(p.iter().all(|&(a, b)| b > a && b - a <= tmax), "total {total} tmax {tmax}: {p:?}");
                assert_eq!(p.last().unwrap().1, total);
                if p.len() > 1 {
                    let (a, b) = *p.last().unwrap();
                    assert!(b - a >= cone, "last chunk {} < cone {cone} for total {total} tmax {tmax}", b - a);
                }
                assert!(p.len() <= total.div_ceil(tmax) + 1, "total {total} tmax {tmax}: {} chunks", p.len());
            }
        }
    }

    #[test]
    fn chunk_below_the_cone_is_an_error_not_one_token_chunks() {
        // --chunk 1024 with a 2432-token cone and a 2176-token prompt: used to plan 2176 one-token chunks
        let e = plan(2176, 1024, 2432).unwrap_err().to_string();
        assert!(e.contains("--chunk >= 2432"), "{e}");
        // a prompt that fits one chunk never needs the cone split
        assert_eq!(plan(1000, 1024, 2432).unwrap(), vec![(0, 1000)]);
        assert_eq!(plan(1024, 1024, 2432).unwrap(), vec![(0, 1024)]);
        // one token over the chunk is the first prompt that cannot be planned
        assert!(plan(1025, 1024, 2432).is_err());
        // a long prompt plans cleanly until its tail, where the last chunk would have to hold the cone: still an error
        assert!(plan(10_000, 1024, 2432).is_err());
    }

    #[test]
    fn cohort_selection_groups_shared_prefix_and_prevents_starvation() {
        let cands = vec![
            CohortCandidate { slot: 0, prefix_family_id: 1, wait_age: 0 },
            CohortCandidate { slot: 1, prefix_family_id: 2, wait_age: 0 },
            CohortCandidate { slot: 2, prefix_family_id: 1, wait_age: 0 },
            CohortCandidate { slot: 3, prefix_family_id: 1, wait_age: 0 },
            CohortCandidate { slot: 4, prefix_family_id: 3, wait_age: 10 }, // starved!
        ];
        let picked = select_cohort(&cands, 4, 8);
        assert_eq!(picked.len(), 4);
        // Starved slot 4 MUST be picked, plus all three members of family 1 (slots 0, 2, 3).
        assert!(picked.contains(&4));
        assert!(picked.contains(&0) && picked.contains(&2) && picked.contains(&3));
        assert!(!picked.contains(&1));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn max_parallel_is_the_engines_max_batch() {
        assert_eq!(MAX_PARALLEL, crate::handoff::MAX_BATCH);
    }

    /// The priors alone must not stop `--parallel N` below N (a fixed 220 ms caps N = 16 / 32 well short of N), for every N
    /// up to the engine's limit; one slot over is refused.
    #[test]
    fn for_slots_admits_every_slot_on_the_priors() {
        for n in [1usize, 2, 4, 8, 16, 24, MAX_PARALLEL] {
            let adm = DramBudgetAdmission::new(DramBudgetConfig::for_slots(n, 9_200_000.0, 40, None));
            for active in 0..n {
                assert!(adm.can_admit(active), "--parallel {n}: slot {} refused on the priors", active + 1);
            }
            assert!(!adm.can_admit(n), "--parallel {n}: admitted a slot past max_slots");
            assert_eq!(adm.max_admissible_batch(), n, "--parallel {n}");
        }
    }

    #[test]
    fn derived_slo_grows_with_slots_and_never_drops_below_the_default() {
        let slo = |n| DramBudgetConfig::for_slots(n, 9_200_000.0, 40, None).slo_ms;
        assert_eq!(slo(1), DEFAULT_SLO_MS);
        let all: Vec<f64> = [1usize, 2, 4, 8, 16, 32].iter().map(|&n| slo(n)).collect();
        assert!(all.windows(2).all(|w| w[1] >= w[0]), "{all:?}");
        // up to 8 slots the prior (176 ms at 8) sits under the 220 ms floor, which the measured B=8 step needs
        assert_eq!(slo(8), DEFAULT_SLO_MS, "{all:?}");
        // a 32-stream step reads far more than an 8-stream one, so its step-time budget is several times larger
        assert!(slo(32) > 2.0 * slo(8) && slo(16) > DEFAULT_SLO_MS, "{all:?}");
        // a smaller expert (Maya-XS) or fewer layers needs less
        assert!(DramBudgetConfig::for_slots(32, 7_600_000.0, 40, None).slo_ms < slo(32));
    }

    /// DSX_ADMISSION_SLO_MS is used as given (a tight one throttles 32 slots, a loose one admits them), and the
    /// derived start does not hide real overload: cold misses with no overlap still cut admission below 32.
    #[test]
    fn slo_override_wins_and_overload_still_throttles() {
        let tight_ms = 120.0;
        let tight = DramBudgetAdmission::new(DramBudgetConfig::for_slots(MAX_PARALLEL, 9_200_000.0, 40, Some(tight_ms)));
        assert_eq!(tight.step_byte_budget(), tight_ms * DEFAULT_DRAM_GBS * DEFAULT_DRAM_FRAC * 1e6);
        assert!(tight.max_admissible_batch() < 8, "120 ms at 32 slots admitted {}", tight.max_admissible_batch());
        let loose = DramBudgetAdmission::new(DramBudgetConfig::for_slots(MAX_PARALLEL, 9_200_000.0, 40, Some(2000.0)));
        assert_eq!(loose.max_admissible_batch(), MAX_PARALLEL);

        let mut adm = DramBudgetAdmission::new(DramBudgetConfig::for_slots(MAX_PARALLEL, 9_200_000.0, 40, None));
        assert!(adm.can_admit(MAX_PARALLEL - 1));
        for _ in 0..30 {
            // 32 streams, 5 CPU picks per token per layer, every pick a distinct expert (no overlap between streams)
            adm.observe_step(32, 32 * 40 * 5, 32 * 40 * 5);
        }
        assert!(!adm.can_admit(MAX_PARALLEL - 1), "overload at 32 streams was not throttled");
        assert!(adm.can_admit(0));
    }

    #[test]
    fn slo_env_parses_only_positive_numbers() {
        assert_eq!(parse_slo_ms(" 400 "), Some(400.0));
        assert_eq!(parse_slo_ms("90.5"), Some(90.5));
        assert_eq!(parse_slo_ms(""), None);
        assert_eq!(parse_slo_ms("0"), None);
        assert_eq!(parse_slo_ms("-5"), None);
        assert_eq!(parse_slo_ms("nan"), None);
        assert_eq!(parse_slo_ms("inf"), None);
        assert_eq!(parse_slo_ms("fast"), None);
    }

    #[test]
    fn a_burst_of_short_prompts_packs_into_one_pass_within_the_budget() {
        // 8 prompts of 32 tokens, each ending its prompt: all 8 fit 256 rows
        let burst = [(32, true); 8];
        assert_eq!(pack_plan(&burst, 512, 128), (0..8).collect::<Vec<_>>());
        // a 100-row budget takes the first three (96 rows); the rest wait for the next pass, in order
        assert_eq!(pack_plan(&burst, 100, 128), vec![0, 1, 2]);
        // nothing waiting: nothing to run
        assert!(pack_plan(&[], 512, 128).is_empty());
    }

    #[test]
    fn the_first_request_always_leads_and_an_unpackable_one_goes_alone() {
        // the first chunk ends a 300-row prompt (past the decoder window): a plain single pass, nobody joins it
        assert_eq!(pack_plan(&[(300, true), (32, true), (32, true)], 512, 128), vec![0]);
        // a chunk the budget cannot hold, and a rejected one (0 rows), go alone too
        assert_eq!(pack_plan(&[(600, false), (32, true)], 512, 128), vec![0]);
        assert_eq!(pack_plan(&[(0, false), (32, true)], 512, 128), vec![0]);
    }

    #[test]
    fn a_later_request_that_does_not_fit_is_skipped_not_a_barrier() {
        // the middle one ends a 300-row prompt: it waits, the ones after it still join
        assert_eq!(pack_plan(&[(32, true), (300, true), (40, true)], 512, 128), vec![0, 2]);
        // a non-final chunk may be long (it skips the decoder half); only the budget limits it
        assert_eq!(pack_plan(&[(32, true), (400, false), (90, false)], 512, 128), vec![0, 1]);
        // a skipped one is not lost: with it out of the way the plan of the rest is the same
        assert_eq!(pack_plan(&[(400, false), (32, true), (32, true)], 512, 128), vec![0, 1, 2]);
        // the final-chunk cap is the knob: 512 packs the 300-row chunk
        assert_eq!(pack_plan(&[(32, true), (300, true), (40, true)], 512, 512), vec![0, 1, 2]);
    }

    #[test]
    fn a_plan_never_exceeds_the_budget_and_keeps_arrival_order() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..2000 {
            let n = 1 + (next() % 12) as usize;
            let cands: Vec<(usize, bool)> = (0..n).map(|_| ((next() % 700) as usize, next() % 2 == 0)).collect();
            let (budget, fin_max) = (1 + (next() % 600) as usize, 1 + (next() % 200) as usize);
            let plan = pack_plan(&cands, budget, fin_max);
            assert!(!plan.is_empty() && plan[0] == 0, "the first request leads: {plan:?}");
            assert!(plan.windows(2).all(|w| w[0] < w[1]), "arrival order: {plan:?}");
            if plan.len() > 1 {
                let rows: usize = plan.iter().map(|&i| cands[i].0).sum();
                assert!(rows <= budget, "{rows} rows over a {budget} budget: {plan:?} of {cands:?}");
                assert!(plan.iter().all(|&i| cands[i].0 > 0 && (!cands[i].1 || cands[i].0 <= fin_max)));
            }
        }
    }
}
