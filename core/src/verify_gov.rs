//! Online expected-tokens-per-millisecond governor for speculative verify length. Pure Rust, no CUDA, no I/O: it builds and
//! tests anywhere, and the runner crates delegate their controller to it.
//!
//! On a CPU-offloaded MoE a verify pass of T rows reads the union of the experts those rows route to, so its cost grows
//! almost linearly with rows and the break-even acceptance is high (0.55 to 0.85 per position). The governor therefore
//! measures what a verify pass of every size costs on THIS machine ([`CostTable`]), how often each draft position of each
//! source is accepted in each context ([`AcceptModel`]), and picks, before drafting (Stage A, [`VerifyGovernor::plan`]) and
//! after drafting (Stage B, [`VerifyGovernor::cut`]), the length with the most expected tokens per millisecond. A length of
//! zero (decode plainly) is always on the table. [`VerifyGovernor::plan_batch`] is the same rule for several requests that
//! share one verify pass. [`prune_route`] is the pure-Rust reference of the opt-in verify-consensus singleton-tail pruning
//! that the GPU kernel must match bit for bit.

use serde::{Deserialize, Serialize};

use crate::draft::DraftOut;

/// verify rows, the engine's `MAXT` (anchor + 7 drafts)
pub const MAXR: usize = 8;
/// confidence-logit bins, one per unit from -BINS/2 to BINS/2
pub const BINS: usize = 12;
pub const NSRC: usize = 5;
/// acceptance contexts, see [`ctx_bin`]
pub const NCTX: usize = 64;
/// weight of the raw sigmoid(logit) prior in a calibration bin's estimate, in drafts
pub const CONF_PRIOR: f64 = 8.0;
/// every this many passes one draft row longer is tried when it is predicted to be nearly as good
pub const EXPLORE_EVERY: u64 = 24;
pub const DEFAULT_STEP_MS: f64 = 33.0;

/// leave the plain path only for a predicted gain of this much
const MARGIN: f64 = 0.03;
/// within this fraction of the best rate a longer draft with a MEASURED cost is preferred
const TIE: f64 = 0.985;
const EXPLORE_FLOOR: f64 = 0.9;
/// weight of the global per-position acceptance in a context's estimate, in drafts
const CTX_PRIOR: f64 = 4.0;
const CTX_N_CAP: u32 = 16;
const HIT_ALPHA: f64 = 0.15;
const GLOB_ALPHA: f64 = 0.05;
const CALIB_HALVE: u32 = 4000;
/// the RLS regressor `u_cpu` is divided by this so it is of the order of `rows`
const U_SCALE: f64 = 128.0;
const RLS_MIN_OBS: u32 = 24;
const RLS_LAMBDA: f64 = 0.98;
const RLS_P0: f64 = 1e3;
const RLS_P_MAX: f64 = 1e7;
const MIN_MARGINAL_MS: f64 = 1e-3;
const DINKELBACH_ITERS: usize = 8;
/// acceptance priors per source until data replaces them
const HIT_PRIOR: [f64; NSRC] = [0.5, 0.6, 0.7, 0.7, 0.7];
/// draft cost priors per source (ms): plain, suffix automaton (host work), DSpark, DFly2, dense hyper drafter
const DRAFT_MS_PRIOR: [f64; NSRC] = [0.0, 0.05, 10.0, 9.0, 4.0];

/// Where a draft comes from.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Src {
    Plain = 0,
    Sam = 1,
    Dspark = 2,
    Dfly2 = 3,
    Hyper = 4,
}

impl Src {
    pub const ALL: [Src; NSRC] = [Src::Plain, Src::Sam, Src::Dspark, Src::Dfly2, Src::Hyper];

    pub fn idx(self) -> usize {
        self as usize
    }
}

/// Acceptance context (below [`NCTX`]): copy signal (1 bit), main-model top probability (2 bits: <0.5, <0.8, <0.95, more),
/// match-length bucket 0..=3 (2 bits, `suffix::drafter::len_bucket`) and whether a cursor is locked (1 bit). The copy signal
/// is a FEATURE of the estimate, not a gate on drafting.
pub fn ctx_bin(copy: bool, top_prob: f32, len_bucket: u8, locked: bool) -> u8 {
    let tp: u8 = if top_prob.is_nan() || top_prob < 0.5 {
        0
    } else if top_prob < 0.8 {
        1
    } else if top_prob < 0.95 {
        2
    } else {
        3
    };
    (copy as u8) | (tp << 1) | (len_bucket.min(3) << 3) | ((locked as u8) << 5)
}

/// FNV-1a of the parts, as 16 hex digits. Stable across runs and Rust versions (unlike `DefaultHasher`).
pub fn fingerprint(parts: &[&str]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in parts {
        for b in p.bytes().chain(std::iter::once(0xff)) {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

// ---------------------------------------------------------------- recursive least squares

/// Recursive least squares for `ms ~ a + b * rows + c * u`, forgetting factor 0.98.
#[derive(Clone, Debug)]
struct Rls3 {
    theta: [f64; 3],
    p: [[f64; 3]; 3],
    n: u32,
    u_lo: f64,
    u_hi: f64,
    /// bit r set: a pass of r rows was seen
    rows: u32,
}

impl Rls3 {
    fn new() -> Rls3 {
        let mut p = [[0.0; 3]; 3];
        for (i, row) in p.iter_mut().enumerate() {
            row[i] = RLS_P0;
        }
        Rls3 { theta: [0.0; 3], p, n: 0, u_lo: 0.0, u_hi: 0.0, rows: 0 }
    }

    fn predict(&self, x: [f64; 3]) -> f64 {
        self.theta[0] * x[0] + self.theta[1] * x[1] + self.theta[2] * x[2]
    }

    fn update(&mut self, x: [f64; 3], y: f64) {
        let mut px = [0.0; 3];
        for (i, v) in px.iter_mut().enumerate() {
            *v = self.p[i][0] * x[0] + self.p[i][1] * x[1] + self.p[i][2] * x[2];
        }
        let denom = RLS_LAMBDA + x[0] * px[0] + x[1] * px[1] + x[2] * px[2];
        if !denom.is_finite() || denom <= 1e-12 {
            return;
        }
        let err = y - self.predict(x);
        let k = [px[0] / denom, px[1] / denom, px[2] / denom];
        let mut theta = self.theta;
        let mut np = [[0.0; 3]; 3];
        for (i, row) in np.iter_mut().enumerate() {
            theta[i] += k[i] * err;
            for (j, v) in row.iter_mut().enumerate() {
                *v = (self.p[i][j] - k[i] * px[j]) / RLS_LAMBDA;
            }
        }
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let m = 0.5 * (np[i][j] + np[j][i]);
            np[i][j] = m;
            np[j][i] = m;
        }
        let tr = np[0][0] + np[1][1] + np[2][2];
        if !tr.is_finite() || theta.iter().any(|v| !v.is_finite()) {
            *self = Rls3::new();
            return;
        }
        if tr > RLS_P_MAX {
            // covariance windup: forgetting inflates P in directions the data does not excite
            let s = RLS_P_MAX / tr;
            for row in np.iter_mut() {
                for v in row.iter_mut() {
                    *v *= s;
                }
            }
        }
        self.theta = theta;
        self.p = np;
        let u = x[2];
        if self.n == 0 {
            self.u_lo = u;
            self.u_hi = u;
        } else {
            self.u_lo = self.u_lo.min(u);
            self.u_hi = self.u_hi.max(u);
        }
        self.n = self.n.saturating_add(1);
        self.rows |= 1u32 << (x[1] as u32).min(31);
    }

    /// enough observations, at least two distinct row counts and a real spread in the union term
    fn ready(&self) -> bool {
        self.n >= RLS_MIN_OBS && self.rows.count_ones() >= 2 && (self.u_hi - self.u_lo) > 0.05 * self.u_hi.max(0.01)
    }

    /// theta, then the upper triangle of P: `[t0, t1, t2, p00, p01, p02, p11, p12, p22]`
    fn pack(&self) -> [f64; 9] {
        let p = &self.p;
        [self.theta[0], self.theta[1], self.theta[2], p[0][0], p[0][1], p[0][2], p[1][1], p[1][2], p[2][2]]
    }

    fn unpack(a: &[f64; 9], n: u32, u: [f64; 2], rows: u32) -> Rls3 {
        let p = [[a[3], a[4], a[5]], [a[4], a[6], a[7]], [a[5], a[7], a[8]]];
        Rls3 { theta: [a[0], a[1], a[2]], p, n, u_lo: u[0], u_hi: u[1], rows }
    }
}

// ---------------------------------------------------------------- cost table

/// ms of a verify pass by total rows (rows == 1 is the plain step), monotone non-decreasing by construction.
#[derive(Clone, Debug)]
pub struct CostTable {
    /// index = rows, entry 0 unused; only entries with `n > 0` are measurements
    ema: [f64; MAXR + 1],
    /// observations per row count; the EMA weight is `max(1/n, 0.2)`
    n: [u32; MAXR + 1],
    /// EMA of the CPU-unique experts (summed over layers) row `i` adds, -1 = never observed
    u_inc: [f64; MAXR + 1],
    rls: Rls3,
    prior_step: f64,
}

impl CostTable {
    pub fn new(prior_step_ms: f64) -> CostTable {
        let prior_step = if prior_step_ms.is_finite() && prior_step_ms > 0.0 { prior_step_ms } else { DEFAULT_STEP_MS };
        CostTable { ema: [0.0; MAXR + 1], n: [0; MAXR + 1], u_inc: [-1.0; MAXR + 1], rls: Rls3::new(), prior_step }
    }

    /// whether a verify pass of `rows` rows has been timed (otherwise [`CostTable::predict`] extrapolates)
    pub fn measured(&self, rows: usize) -> bool {
        (1..=MAXR).contains(&rows) && self.n[rows] > 0
    }

    /// Fold in one timed pass of `rows` rows, then repair monotonicity around the entry just written. `u_cpu` is the number
    /// of CPU-resident unique experts of the whole pass summed over layers (the device reports it), when known.
    pub fn observe(&mut self, rows: usize, ms: f64, u_cpu: Option<f64>) {
        if !(1..=MAXR).contains(&rows) || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        let a = (1.0 / (self.n[rows] + 1) as f64).max(0.2);
        self.ema[rows] = if self.n[rows] == 0 { ms } else { (1.0 - a) * self.ema[rows] + a * ms };
        self.n[rows] = self.n[rows].saturating_add(1);
        self.repair(rows);
        if let Some(u) = u_cpu.filter(|u| u.is_finite() && *u >= 0.0) {
            self.rls.update([1.0, rows as f64, u / U_SCALE], ms);
        }
    }

    /// Monotone non-decreasing in rows around the entry `m` just written, the plain step is the floor. Only measured entries
    /// take part: an unmeasured row is never stored, [`CostTable::curve`] extrapolates it between its measured neighbours.
    fn repair(&mut self, m: usize) {
        let mut prev = self.ema[m];
        for j in m + 1..=MAXR {
            if self.n[j] > 0 {
                if self.ema[j] < prev {
                    self.ema[j] = prev;
                }
                prev = self.ema[j];
            }
        }
        let mut next = self.ema[m];
        for j in (2..m).rev() {
            if self.n[j] > 0 {
                if self.ema[j] > next {
                    self.ema[j] = next;
                }
                next = self.ema[j];
            }
        }
        if self.n[1] > 0 {
            let floor = self.ema[1];
            for j in 2..=MAXR {
                if self.n[j] > 0 && self.ema[j] < floor {
                    self.ema[j] = floor;
                }
            }
        }
    }

    /// The device reports, per verify pass, the CPU-unique expert count of every row prefix (`u_prefix[i]` = rows `[0, i)`),
    /// so one full-width pass measures the whole union curve. Folds the per-row increments into their EMAs.
    pub fn observe_union(&mut self, u_prefix: &[f64]) {
        for i in 1..u_prefix.len().min(MAXR + 1) {
            let inc = u_prefix[i] - u_prefix[i - 1];
            if !inc.is_finite() || inc < 0.0 {
                continue;
            }
            self.u_inc[i] = if self.u_inc[i] < 0.0 { inc } else { 0.8 * self.u_inc[i] + 0.2 * inc };
        }
    }

    /// whether the 3-parameter fit has enough data to be used
    pub fn rls_ready(&self) -> bool {
        self.rls.ready()
    }

    /// `[a, b, c]` of `ms ~ a + b * rows + c * u_cpu` (`c` per expert)
    pub fn rls_coefs(&self) -> [f64; 3] {
        [self.rls.theta[0], self.rls.theta[1], self.rls.theta[2] / U_SCALE]
    }

    /// The plain step cost used as the floor: measured, else the prior, never above any measured verify row.
    fn floor1(&self) -> f64 {
        if self.n[1] > 0 {
            return self.ema[1];
        }
        let mut m = self.prior_step;
        for r in 2..=MAXR {
            if self.n[r] > 0 {
                m = m.min(self.ema[r]);
            }
        }
        m
    }

    /// Least-squares line through the measured rows (plus the plain-step floor as a pseudo-point while row 1 is unmeasured):
    /// `(slope >= 0, mean_rows, mean_ms)`. With one point the slope is the prior's, half a step per extra row.
    fn line_fit(&self, p1: f64) -> (f64, f64, f64) {
        let (mut n, mut sx, mut sy, mut sxx, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
        let mut add = |x: f64, y: f64| {
            n += 1.0;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        };
        if self.n[1] == 0 {
            add(1.0, p1);
        }
        for r in 1..=MAXR {
            if self.n[r] > 0 {
                add(r as f64, self.ema[r]);
            }
        }
        let (mx, my) = (sx / n, sy / n);
        let var = sxx / n - mx * mx;
        let slope = if n >= 2.0 && var > 1e-12 { ((sxy / n - mx * my) / var).max(0.0) } else { 0.5 * p1 };
        (slope, mx, my)
    }

    /// The fitted cost of `r` rows from the 3-parameter model, when it is usable: the union term needs every row increment
    /// up to `r` observed. Clamped to `[plain step, 3 * line estimate]` so a bad fit cannot run the system.
    fn rls_extrapolate(&self, r: usize, p1: f64, line: f64) -> Option<f64> {
        if !self.rls.ready() {
            return None;
        }
        let mut u = 0.0;
        for j in 1..=r {
            if self.u_inc[j] < 0.0 {
                return None;
            }
            u += self.u_inc[j];
        }
        let v = self.rls.predict([1.0, r as f64, u / U_SCALE]);
        if !v.is_finite() {
            return None;
        }
        Some(v.max(p1).min((3.0 * line).max(p1)))
    }

    /// The whole predicted cost curve, index = rows (entry 0 is 0). Measured rows are their EMA. An unmeasured row is
    /// extrapolated (the 3-parameter fit when ready, else the line), then clamped to be at least its measured left neighbour
    /// and at most its measured right neighbour, so a late update at row 4 can never make an unvisited row 5 look cheaper.
    pub fn curve(&self) -> [f64; MAXR + 1] {
        let p1 = self.floor1();
        let (slope, mx, my) = self.line_fit(p1);
        // nearest measured entry to the right of each row
        let mut hi = [f64::INFINITY; MAXR + 1];
        let mut nxt = f64::INFINITY;
        for r in (1..=MAXR).rev() {
            hi[r] = nxt;
            if self.n[r] > 0 {
                nxt = self.ema[r];
            }
        }
        let mut c = [0.0; MAXR + 1];
        let mut lo = p1;
        for r in 1..=MAXR {
            let v = if self.n[r] > 0 {
                self.ema[r].max(lo)
            } else if r == 1 {
                p1
            } else {
                let line = (my + slope * (r as f64 - mx)).max(p1);
                let est = self.rls_extrapolate(r, p1, line).unwrap_or(line);
                est.max(lo).min(hi[r].max(lo))
            };
            c[r] = v;
            lo = v;
        }
        c
    }

    /// predicted ms of a verify pass of `rows` rows (beyond [`MAXR`] it continues at the last increment)
    pub fn predict(&self, rows: usize) -> f64 {
        curve_at(&self.curve(), rows)
    }

    /// ms of `n` requests that each verify one row (the cost of a batch before any draft rows)
    pub fn fixed(&self, n: usize) -> f64 {
        self.predict(n.max(1))
    }

    /// ms the `m`-th row of a verify pass adds
    pub fn marginal_row(&self, m: usize) -> f64 {
        let c = self.curve();
        (curve_at(&c, m) - curve_at(&c, m.saturating_sub(1))).max(MIN_MARGINAL_MS)
    }
}

/// `curve[rows]`, continued past [`MAXR`] at the last increment (at least 1 % of a step per row)
fn curve_at(c: &[f64; MAXR + 1], rows: usize) -> f64 {
    if rows == 0 {
        return 0.0;
    }
    if rows <= MAXR {
        return c[rows];
    }
    let tail = (c[MAXR] - c[MAXR - 1]).max(0.01 * c[1]);
    c[MAXR] + (rows - MAXR) as f64 * tail
}

// ---------------------------------------------------------------- acceptance model

/// P(draft position i accepted | the earlier ones were) for one source: an EMA per (context, position) shrunk toward a global
/// per-position EMA, and calibrated confidence bins (the draft head's logit -> acceptance), as `spec::SpecControl::calib`.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AcceptModel {
    /// `[ctx][pos]`, flat
    hit: Vec<f64>,
    /// observations behind `hit`
    hn: Vec<u32>,
    /// `[pos]`: acceptance over all contexts
    glob: Vec<f64>,
    gn: Vec<u32>,
    /// `[pos][bin]` = `[reached, accepted]`, flat
    calib: Vec<[u32; 2]>,
}

impl Default for AcceptModel {
    fn default() -> Self {
        AcceptModel::new(0.6)
    }
}

impl AcceptModel {
    pub fn new(p0: f64) -> AcceptModel {
        let p0 = p0.clamp(0.01, 0.99);
        AcceptModel {
            hit: vec![p0; NCTX * MAXR],
            hn: vec![0; NCTX * MAXR],
            glob: vec![p0; MAXR],
            gn: vec![0; MAXR],
            calib: vec![[0, 0]; MAXR * BINS],
        }
    }

    /// right shapes and sane numbers (a state file from another build must never index out of range)
    fn valid(&self) -> bool {
        self.hit.len() == NCTX * MAXR
            && self.hn.len() == NCTX * MAXR
            && self.glob.len() == MAXR
            && self.gn.len() == MAXR
            && self.calib.len() == MAXR * BINS
            && self.hit.iter().chain(&self.glob).all(|p| p.is_finite() && (0.0..=1.0).contains(p))
    }

    /// every context and position acceptance is `p`, with full weight (priors for tests and warm starts)
    pub fn seed(&mut self, p: f64) {
        let p = p.clamp(0.0, 1.0);
        self.hit.iter_mut().for_each(|v| *v = p);
        self.hn.iter_mut().for_each(|v| *v = CTX_N_CAP);
        self.glob.iter_mut().for_each(|v| *v = p);
        self.gn.iter_mut().for_each(|v| *v = 1000);
    }

    /// one context's acceptance is `p` at every position
    pub fn seed_ctx(&mut self, ctx: u8, p: f64) {
        let c = (ctx as usize).min(NCTX - 1);
        for i in 0..MAXR {
            self.hit[c * MAXR + i] = p.clamp(0.0, 1.0);
            self.hn[c * MAXR + i] = CTX_N_CAP;
        }
    }

    fn bin(c: f32) -> usize {
        ((c.floor() as i64) + BINS as i64 / 2).clamp(0, BINS as i64 - 1) as usize
    }

    /// estimated probability that draft position `i` with confidence logit `c` is accepted, given the ones before it were
    pub fn accept_p(&self, i: usize, c: f32) -> f64 {
        let i = i.min(MAXR - 1);
        let prior = 1.0 / (1.0 + (-(c as f64)).exp());
        let [n, h] = self.calib[i * BINS + Self::bin(c)];
        (h as f64 + CONF_PRIOR * prior) / (n as f64 + CONF_PRIOR)
    }

    /// Acceptance of draft position `i`: the calibrated bin when the drafter gave a confidence logit, else the context
    /// estimate (the context's EMA shrunk toward the global one while the context is young).
    pub fn p(&self, i: usize, ctx: u8, conf: Option<f32>) -> f64 {
        if let Some(c) = conf.filter(|c| !c.is_nan()) {
            return self.accept_p(i, c);
        }
        let i = i.min(MAXR - 1);
        let j = (ctx as usize).min(NCTX - 1) * MAXR + i;
        let m = self.hn[j].min(CTX_N_CAP) as f64;
        ((m * self.hit[j] + CTX_PRIOR * self.glob[i]) / (m + CTX_PRIOR)).clamp(0.0, 1.0)
    }

    /// A verified pass drafted `k` tokens and accepted `accepted` of them: positions before `accepted` hit, position
    /// `accepted` (if it was verified) missed. `conf` are the logits the drafter gave, when it had them.
    pub fn note(&mut self, ctx: u8, k: usize, accepted: usize, conf: Option<&[f32]>) {
        let c = (ctx as usize).min(NCTX - 1);
        for i in 0..k.min(accepted + 1).min(MAXR) {
            let hit = if i < accepted { 1.0 } else { 0.0 };
            let j = c * MAXR + i;
            let a = (1.0 / (self.hn[j] + 1) as f64).max(HIT_ALPHA);
            self.hit[j] += a * (hit - self.hit[j]);
            self.hn[j] = self.hn[j].saturating_add(1);
            let g = (1.0 / (self.gn[i] + 1) as f64).max(GLOB_ALPHA);
            self.glob[i] += g * (hit - self.glob[i]);
            self.gn[i] = self.gn[i].saturating_add(1);
            if let Some(&l) = conf.and_then(|v| v.get(i)) {
                let cell = &mut self.calib[i * BINS + Self::bin(l)];
                cell[0] += 1;
                cell[1] += (i < accepted) as u32;
                if cell[0] > CALIB_HALVE {
                    cell[0] /= 2;
                    cell[1] /= 2;
                }
            }
        }
    }
}

// ---------------------------------------------------------------- plans

/// One source's draft as the governor sees it. Stage A: `conf` is `None` and `draft_ms` the source's expected cost.
/// Stage B: the real per-position confidence logits and `draft_ms` is ignored (it is already spent).
#[derive(Clone, Debug)]
pub struct Offer {
    pub src: Src,
    pub max_k: usize,
    pub draft_ms: f64,
    pub conf: Option<Vec<f32>>,
    pub ctx: u8,
}

impl Offer {
    pub fn new(src: Src, max_k: usize, draft_ms: f64) -> Offer {
        Offer { src, max_k, draft_ms, conf: None, ctx: 0 }
    }

    pub fn with_ctx(mut self, ctx: u8) -> Offer {
        self.ctx = ctx;
        self
    }

    /// the Stage B offer of a finished draft: its length, its confidence logits (when it has any), no draft cost left
    pub fn from_out(src: Src, out: &DraftOut, ctx: u8) -> Offer {
        let conf = if out.conf.is_empty() { None } else { Some(out.conf.clone()) };
        Offer { src, max_k: out.len(), draft_ms: 0.0, conf, ctx }
    }
}

/// What to do this step: draft `k` tokens from `src` (`k == 0` is a plain step), at a predicted `rate` tokens per ms.
/// `explore` marks a deliberate probe one row longer (or a first draft) that the model predicts to be nearly as good.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plan {
    pub src: Src,
    pub k: usize,
    pub rate: f64,
    pub explore: bool,
}

/// One timed pass for [`VerifyGovernor::note_pass`]. `k = 0` is a plain step (after a draft that was cut to nothing the
/// draft cost is still charged to its source).
#[derive(Clone, Copy, Debug)]
pub struct PassObs<'a> {
    pub src: Src,
    pub ctx: u8,
    /// draft tokens that were verified
    pub k: usize,
    /// how many of them were accepted
    pub accepted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    /// accept loop, observe and maintain
    pub host_ms: f64,
    pub u_cpu: Option<f64>,
    pub conf: Option<&'a [f32]>,
}

impl<'a> PassObs<'a> {
    pub fn new(src: Src, k: usize, accepted: usize, draft_ms: f64, verify_ms: f64) -> PassObs<'a> {
        PassObs { src, ctx: 0, k, accepted, draft_ms, verify_ms, host_ms: 0.0, u_cpu: None, conf: None }
    }
}

/// One request of a batched verify pass: `reach[i]` = P(draft prefix of length i+1 is accepted).
#[derive(Clone, Debug)]
pub struct ReqView<'a> {
    pub id: u32,
    pub reach: &'a [f64],
    pub src: Src,
}

/// The governor.
#[derive(Clone, Debug)]
pub struct VerifyGovernor {
    pub cost: CostTable,
    /// by [`Src`]
    pub acc: [AcceptModel; NSRC],
    draft_ms: [f64; NSRC],
    draft_n: [u32; NSRC],
    host_ms: f64,
    passes: u64,
}

impl Default for VerifyGovernor {
    fn default() -> Self {
        VerifyGovernor::new(DEFAULT_STEP_MS)
    }
}

impl VerifyGovernor {
    /// `prior_step_ms`: what a plain step is assumed to cost until the first one is timed
    pub fn new(prior_step_ms: f64) -> VerifyGovernor {
        VerifyGovernor {
            cost: CostTable::new(prior_step_ms),
            acc: Src::ALL.map(|s| AcceptModel::new(HIT_PRIOR[s.idx()])),
            draft_ms: DRAFT_MS_PRIOR,
            draft_n: [0; NSRC],
            host_ms: 0.0,
            passes: 0,
        }
    }

    /// expected ms of one draft from `src` (its EMA, else the prior)
    pub fn draft_ms(&self, src: Src) -> f64 {
        self.draft_ms[src.idx()]
    }

    pub fn host_ms(&self) -> f64 {
        self.host_ms
    }

    /// timed passes so far
    pub fn passes(&self) -> u64 {
        self.passes
    }

    /// a Stage A offer for `src` with its expected draft cost
    pub fn offer(&self, src: Src, max_k: usize, ctx: u8) -> Offer {
        Offer { src, max_k, draft_ms: self.draft_ms(src), conf: None, ctx }
    }

    /// whether this pass is one of the periodic exploration passes
    pub fn explore_due(&self) -> bool {
        self.passes % EXPLORE_EVERY == EXPLORE_EVERY - 1
    }

    fn rate0(&self, curve: &[f64; MAXR + 1]) -> f64 {
        1.0 / (curve[1] + self.host_ms)
    }

    /// Expected tokens per ms of drafting `k` tokens from `o`: `(1 + p1 + p1 p2 + ...) / (draft + verify(k + 1) + host)`.
    /// `charge_draft` is false at Stage B, where the draft cost is sunk.
    fn rate_with(&self, curve: &[f64; MAXR + 1], o: &Offer, k: usize, charge_draft: bool) -> f64 {
        if k == 0 {
            return self.rate0(curve);
        }
        let acc = &self.acc[o.src.idx()];
        let (mut reach, mut exp) = (1.0, 1.0);
        for i in 0..k {
            let c = o.conf.as_ref().and_then(|v| v.get(i)).copied();
            reach *= acc.p(i, o.ctx, c);
            exp += reach;
        }
        let draft = if charge_draft { o.draft_ms.max(0.0) } else { 0.0 };
        exp / (draft + curve[k + 1] + self.host_ms)
    }

    /// The best draft length for one offer: `(k, rate at k, top rate)`. Within 1.5 % of the top rate the longest length whose
    /// verify cost is MEASURED wins (its estimate rests on a measurement, not an extrapolation).
    fn best_k(&self, curve: &[f64; MAXR + 1], o: &Offer, kmax: usize, charge_draft: bool) -> Option<(usize, f64, f64)> {
        if kmax == 0 {
            return None;
        }
        let mut rates = [0.0; MAXR];
        let (mut top, mut top_k) = (0.0, 0);
        for (k, slot) in rates.iter_mut().enumerate().take(kmax + 1).skip(1) {
            let r = self.rate_with(curve, o, k, charge_draft);
            *slot = r;
            if r > top {
                top = r;
                top_k = k;
            }
        }
        if top_k == 0 {
            return None;
        }
        let mut k = top_k;
        for j in (top_k + 1..=kmax).rev() {
            if rates[j] >= TIE * top && self.cost.measured(j + 1) {
                k = j;
                break;
            }
        }
        Some((k, rates[k], top))
    }

    fn plan_core(&self, curve: &[f64; MAXR + 1], offers: &[Offer], room: usize, charge_draft: bool) -> Plan {
        let plain = Plan { src: Src::Plain, k: 0, rate: self.rate0(curve), explore: false };
        let mut best = plain;
        // leave the plain path only for a predicted gain of MARGIN
        let mut best_top = plain.rate * (1.0 + MARGIN);
        for o in offers {
            if o.src == Src::Plain {
                continue;
            }
            let kmax = o.max_k.min(room).min(MAXR - 1);
            if let Some((k, rate, top)) = self.best_k(curve, o, kmax, charge_draft).filter(|&(_, _, top)| top > best_top) {
                best = Plan { src: o.src, k, rate, explore: false };
                best_top = top;
            }
        }
        best
    }

    /// One draft row longer than `base` (or a first draft when plain won), when it is predicted to be within 10 % of `base`.
    fn explore(&self, curve: &[f64; MAXR + 1], offers: &[Offer], room: usize, base: &Plan) -> Option<Plan> {
        let mut out: Option<Plan> = None;
        for o in offers {
            if o.src == Src::Plain || (base.src != Src::Plain && o.src != base.src) {
                continue;
            }
            let k = base.k + 1;
            if k > o.max_k.min(room).min(MAXR - 1) {
                continue;
            }
            let r = self.rate_with(curve, o, k, true);
            if r >= EXPLORE_FLOOR * base.rate && out.is_none_or(|x| r > x.rate) {
                out = Some(Plan { src: o.src, k, rate: r, explore: true });
            }
        }
        out
    }

    /// Stage A, before drafting: which source (if any) to call and for how many tokens, `k = 0` meaning decode plainly. One
    /// offer per source with `conf = None` and `draft_ms` the source's expected cost; `room` caps the draft length. Every
    /// 24th pass it probes one row longer if that is predicted nearly as good, so an unmeasured cost gets measured.
    pub fn plan(&self, offers: &[Offer], room: usize) -> Plan {
        let curve = self.cost.curve();
        let p = self.plan_core(&curve, offers, room, true);
        match self.explore_due().then(|| self.explore(&curve, offers, room, &p)).flatten() {
            Some(e) => e,
            None => p,
        }
    }

    /// Stage B, after drafting: how many of the drafted tokens to verify, by the real confidences (`offer.conf`). The draft
    /// cost is sunk, so it is not charged. `k = 0` is legal: the draft is dropped and a plain step runs. `probe` (pass the
    /// Stage A plan's `explore`) forces at least one verified row, so a calibration bin learned bad can be learned good again.
    pub fn cut(&self, offer: &Offer, room: usize, probe: bool) -> Plan {
        let curve = self.cost.curve();
        let mut p = self.plan_core(&curve, std::slice::from_ref(offer), room, false);
        if probe && p.k == 0 && offer.src != Src::Plain && offer.max_k.min(room) >= 1 {
            p = Plan { src: offer.src, k: 1, rate: self.rate_with(&curve, offer, 1, false), explore: true };
        }
        p
    }

    /// tokens per ms of `n` requests that each verify one row
    pub fn batch_plain_rate(&self, n: usize) -> f64 {
        if n == 0 {
            return 0.0;
        }
        n as f64 / (self.cost.fixed(n) + self.host_ms)
    }

    /// Several requests share one verify pass, so the cost is of the pass (`T(total rows)`), not per request, and the right
    /// rule is one global threshold: draft rows are taken highest reach first while `reach / marginal_ms >= lambda`, where
    /// lambda is the tokens per ms of the selection (Dinkelbach iteration on `E[tokens] / ms`). Returns the draft tokens to
    /// verify per request (a prefix of each `reach`), at most `row_cap - reqs.len()` in all: `row_cap` counts the anchor
    /// rows. With large marginal costs the lowest-reach rows of the least confident requests go first.
    pub fn plan_batch(&self, reqs: &[ReqView], row_cap: usize) -> Vec<usize> {
        let n = reqs.len();
        if n == 0 {
            return vec![];
        }
        let curve = self.cost.curve();
        let room = row_cap.saturating_sub(n);
        // candidate rows by reach, highest first (ties: earlier position, earlier request)
        let mut cand: Vec<(usize, usize, f64)> = reqs
            .iter()
            .enumerate()
            .flat_map(|(r, q)| q.reach.iter().enumerate().map(move |(i, &p)| (r, i, p.clamp(0.0, 1.0))))
            .collect();
        cand.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.1.cmp(&b.1)).then(a.0.cmp(&b.0)));
        let ms = |rows: usize| curve_at(&curve, rows) + self.host_ms;
        let mut lambda = n as f64 / ms(n);
        let mut best = (lambda, vec![0usize; n]);
        for _ in 0..DINKELBACH_ITERS {
            let mut take = vec![0usize; n];
            let (mut rows, mut e) = (n, n as f64);
            for &(r, i, p) in &cand {
                if rows - n >= room {
                    break;
                }
                // a row is only usable after the row before it in the same request
                if take[r] != i {
                    continue;
                }
                let d = (curve_at(&curve, rows + 1) - curve_at(&curve, rows)).max(MIN_MARGINAL_MS);
                if p / d < lambda {
                    continue;
                }
                take[r] = i + 1;
                rows += 1;
                e += p;
            }
            let ratio = e / ms(rows);
            if ratio > best.0 {
                best = (ratio, take);
            }
            if ratio <= lambda * (1.0 + 1e-9) {
                break;
            }
            lambda = ratio;
        }
        best.1
    }

    fn note_host(&mut self, ms: f64) {
        if ms.is_finite() && ms >= 0.0 {
            self.host_ms = if self.host_ms == 0.0 { ms } else { 0.9 * self.host_ms + 0.1 * ms };
        }
    }

    /// A plain one-row step took `ms` (replaces the old `note_step`).
    pub fn note_step(&mut self, ms: f64, u_cpu: Option<f64>, host_ms: f64) {
        self.cost.observe(1, ms, u_cpu);
        self.note_host(host_ms);
        self.passes += 1;
    }

    /// A timed verify pass: updates the cost table, the source's draft cost and acceptance.
    pub fn note_pass(&mut self, o: &PassObs) {
        self.cost.observe(o.k + 1, o.verify_ms, o.u_cpu);
        if o.src != Src::Plain {
            let i = o.src.idx();
            if o.draft_ms.is_finite() && o.draft_ms >= 0.0 {
                let a = (1.0 / (self.draft_n[i] + 1) as f64).max(0.2);
                self.draft_ms[i] = if self.draft_n[i] == 0 { o.draft_ms } else { (1.0 - a) * self.draft_ms[i] + a * o.draft_ms };
                self.draft_n[i] = self.draft_n[i].saturating_add(1);
            }
            if o.k > 0 {
                self.acc[i].note(o.ctx, o.k, o.accepted.min(o.k), o.conf);
            }
        }
        self.note_host(o.host_ms);
        self.passes += 1;
    }

    /// Everything worth keeping across restarts, tagged with the machine / model fingerprint it was learned on.
    pub fn export(&self, fingerprint: &str) -> GovState {
        GovState {
            fingerprint: fingerprint.to_string(),
            cost_ema: self.cost.ema.to_vec(),
            cost_n: self.cost.n.to_vec(),
            u_inc: self.cost.u_inc.to_vec(),
            rls: self.cost.rls.pack(),
            rls_n: self.cost.rls.n,
            rls_u: [self.cost.rls.u_lo, self.cost.rls.u_hi],
            rls_rows: self.cost.rls.rows,
            draft_ms: self.draft_ms.to_vec(),
            draft_n: self.draft_n.to_vec(),
            host_ms: self.host_ms,
            passes: self.passes,
            acc: self.acc.to_vec(),
        }
    }
}

// ---------------------------------------------------------------- persistence

/// The governor's persisted state. Embed it in the controller's state file as `#[serde(default)] pub gov: GovState`: every
/// field has a default, so a file written before this existed (or by another build) loads, and anything that does not match
/// the current shape or fingerprint is discarded as a whole by [`GovState::restore`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct GovState {
    /// hash of GPU names, CPU brand, checkpoint id, target quantization, drafter id and the `DSX_VERIFY_TAIL*` settings
    #[serde(default)]
    pub fingerprint: String,
    #[serde(default)]
    pub cost_ema: Vec<f64>,
    #[serde(default)]
    pub cost_n: Vec<u32>,
    #[serde(default)]
    pub u_inc: Vec<f64>,
    /// RLS theta, then the upper triangle of its covariance
    #[serde(default)]
    pub rls: [f64; 9],
    #[serde(default)]
    pub rls_n: u32,
    #[serde(default)]
    pub rls_u: [f64; 2],
    #[serde(default)]
    pub rls_rows: u32,
    #[serde(default)]
    pub draft_ms: Vec<f64>,
    #[serde(default)]
    pub draft_n: Vec<u32>,
    #[serde(default)]
    pub host_ms: f64,
    #[serde(default)]
    pub passes: u64,
    #[serde(default)]
    pub acc: Vec<AcceptModel>,
}

impl GovState {
    fn valid(&self) -> bool {
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite() && *x >= 0.0);
        let monotone = {
            let mut prev = 0.0;
            let mut ok = true;
            for r in 1..=MAXR {
                if self.cost_n.get(r).is_some_and(|&n| n > 0) {
                    let e = self.cost_ema.get(r).copied().unwrap_or(f64::NAN);
                    ok &= e >= prev;
                    prev = e;
                }
            }
            ok
        };
        self.cost_ema.len() == MAXR + 1
            && self.cost_n.len() == MAXR + 1
            && self.u_inc.len() == MAXR + 1
            && self.draft_ms.len() == NSRC
            && self.draft_n.len() == NSRC
            && self.acc.len() == NSRC
            && finite(&self.cost_ema)
            && finite(&self.draft_ms)
            && self.u_inc.iter().all(|x| x.is_finite() && *x >= -1.0)
            && self.rls.iter().all(|x| x.is_finite())
            && self.rls_u.iter().all(|x| x.is_finite())
            && self.host_ms.is_finite()
            && self.host_ms >= 0.0
            && monotone
            && self.acc.iter().all(AcceptModel::valid)
    }

    /// The governor this state describes. A fingerprint that differs from `fingerprint` (another GPU, CPU, checkpoint,
    /// quantization, drafter or pruning mode: costs and acceptance both depend on all of them), or a state of another shape
    /// or with bad numbers, gives a fresh governor: it keeps nothing, so a table learned before a kernel change, or on another
    /// rig, can never steer the new one.
    pub fn restore(&self, fingerprint: &str, prior_step_ms: f64) -> VerifyGovernor {
        let mut g = VerifyGovernor::new(prior_step_ms);
        if self.fingerprint != fingerprint || !self.valid() {
            return g;
        }
        g.cost.ema.copy_from_slice(&self.cost_ema);
        g.cost.n.copy_from_slice(&self.cost_n);
        g.cost.u_inc.copy_from_slice(&self.u_inc);
        g.cost.rls = Rls3::unpack(&self.rls, self.rls_n, self.rls_u, self.rls_rows);
        g.draft_ms.copy_from_slice(&self.draft_ms);
        g.draft_n.copy_from_slice(&self.draft_n);
        g.host_ms = self.host_ms;
        g.passes = self.passes;
        for (slot, a) in g.acc.iter_mut().zip(&self.acc) {
            *slot = a.clone();
        }
        g
    }
}

// ---------------------------------------------------------------- verify-consensus singleton-tail pruning (reference)

/// Settings of the opt-in pruning (`DSX_VERIFY_TAIL`, `_THR`, `_MINRK`, `_CPU_ONLY`). Part of the numeric fingerprint of the
/// session cache and of [`GovState`]: state from one mode must never be reused in another.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PruneCfg {
    /// off: nothing is dropped (the union is still measured)
    pub enabled: bool,
    /// drop a slot only if its score is below `thr * top0_score` (default 0.90)
    pub thr: f32,
    /// lowest rank that may be dropped (default 3; clamped to at least 1 so the rank-0 pick is never dropped)
    pub min_rk: usize,
    /// rows before this stay exact: 1 = `rows1` (row 0 exact), 0 = `all`
    pub first_row: usize,
    /// drop only CPU-resident singletons: a GPU-resident one costs almost nothing, pruning it buys no time and costs fidelity
    pub cpu_only: bool,
}

impl Default for PruneCfg {
    fn default() -> Self {
        PruneCfg { enabled: false, thr: 0.90, min_rk: 3, first_row: 1, cpu_only: true }
    }
}

/// Result of [`prune_route`]: how many slots were dropped and the CPU-unique expert count of every row prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PruneOut {
    pub dropped: usize,
    /// `[t + 1]`: CPU-unique experts in rows `[0, i)` of the final routes (what the cost model regresses on)
    pub union_prefix: Vec<u32>,
}

/// Pure-Rust reference of the verify route mask, applied after top-k and before dispatch. `idx` / `wts` are `[t][k]` expert
/// ids and weights as the router wrote them (`w_r = s_r / S * route_scale`, rank 0 first), edited in place.
///
/// For the `L` kept rows (`len`, default all `t`), per layer: count `u_cnt[e]`, the kept rows that picked expert `e`. A slot
/// is dropped only if ALL hold: `u_cnt == 1` (an expert two rows share is read once for both, so it is never dropped), rank
/// `>= min_rk`, row `>= first_row`, weight `< thr * top0` and, with `cpu_only`, the expert is not GPU-resident (`res[e]`).
/// A row that lost slots is renormalized over its kept slots to `route_scale` (the model's own rule); a row that lost none
/// is not touched (bit-identical). Dropped slots become `idx = -1`, `wts = 0`. Cut rows `L..t` copy the FINAL state of row
/// `L - 1`, so they add no expert visit. Arithmetic is f32 in the kernel's order so a GPU kernel can be compared bit for bit.
// the parameter list mirrors the CUDA kernel's (`verify_route_mask`), so the two can be compared one to one
#[allow(clippy::too_many_arguments)]
pub fn prune_route(
    idx: &mut [i32],
    wts: &mut [f32],
    t: usize,
    k: usize,
    n_experts: usize,
    route_scale: f32,
    len: Option<usize>,
    res: Option<&[bool]>,
    cfg: &PruneCfg,
) -> PruneOut {
    assert!(t > 0 && k > 0, "empty route");
    assert!(idx.len() >= t * k && wts.len() >= t * k, "route buffers smaller than t * k");
    if let Some(r) = res {
        assert!(r.len() >= n_experts, "residency mask smaller than the expert count");
    }
    for &e in &idx[..t * k] {
        assert!(e < n_experts as i32, "expert id {e} out of range 0..{n_experts}");
    }
    let l = len.map_or(t, |x| x.clamp(1, t));
    let is_res = |e: usize| res.is_some_and(|r| r[e]);

    // 1. how many kept rows use each expert
    let mut cnt = vec![0u32; n_experts];
    for &e in &idx[..l * k] {
        if e >= 0 {
            cnt[e as usize] += 1;
        }
    }

    // 2. singleton CPU tail slots below thr * top0 are dropped; shared experts (cnt >= 2) never
    let min_rk = cfg.min_rk.max(1);
    let mut drop = vec![false; l * k];
    let mut dropped = 0;
    if cfg.enabled {
        for m in cfg.first_row..l {
            let top0 = wts[m * k];
            for r in min_rk..k {
                let s = m * k + r;
                let e = idx[s];
                if e < 0 {
                    continue;
                }
                let e = e as usize;
                if cnt[e] == 1 && !(cfg.cpu_only && is_res(e)) && wts[s] < cfg.thr * top0 {
                    drop[s] = true;
                    dropped += 1;
                }
            }
        }
    }

    // 3. renormalize only rows that lost a slot
    for m in 0..l {
        let (mut sum, mut any) = (0.0f32, false);
        for r in 0..k {
            let s = m * k + r;
            if drop[s] {
                any = true;
            } else {
                sum += wts[s];
            }
        }
        if any {
            let f = route_scale / sum.max(1e-20);
            for r in 0..k {
                let s = m * k + r;
                if drop[s] {
                    idx[s] = -1;
                    wts[s] = 0.0;
                } else {
                    wts[s] *= f;
                }
            }
        }
    }

    // 4. cut rows copy the final state of row L - 1
    for m in l..t {
        for r in 0..k {
            idx[m * k + r] = idx[(l - 1) * k + r];
            wts[m * k + r] = wts[(l - 1) * k + r];
        }
    }

    // 5. CPU-unique experts per row prefix, for the cost model
    let mut seen = vec![false; n_experts];
    let mut u = 0u32;
    let mut union_prefix = Vec::with_capacity(t + 1);
    union_prefix.push(0);
    for m in 0..t {
        for r in 0..k {
            let e = idx[m * k + r];
            if e >= 0 {
                let e = e as usize;
                if !is_res(e) && !seen[e] {
                    seen[e] = true;
                    u += 1;
                }
            }
        }
        union_prefix.push(u);
    }
    PruneOut { dropped, union_prefix }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next_u64() % n
        }
        /// uniform in (0, 1]
        fn unit(&mut self) -> f64 {
            (self.below(1_000_000) + 1) as f64 / 1_000_000.0
        }
    }

    fn approx(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * a.abs().max(b.abs()).max(1e-12)
    }

    /// a governor whose cost table has `costs[i]` measured for `i + 1` rows
    fn gov(costs: &[f64]) -> VerifyGovernor {
        let mut g = VerifyGovernor::new(33.0);
        for (i, &c) in costs.iter().enumerate() {
            g.cost.observe(i + 1, c, None);
        }
        g
    }

    const TABLE: [f64; 4] = [33.0, 51.0, 69.0, 77.0];

    // ---- cost table

    #[test]
    fn monotone_repair() {
        let mut rng = Rng(1);
        for case in 0..300 {
            let mut c = CostTable::new(33.0);
            for _ in 0..40 {
                let rows = 1 + rng.below(MAXR as u64) as usize;
                c.observe(rows, 5.0 + rng.below(200) as f64, None);
                let mut prev = 0.0;
                for r in 1..=MAXR {
                    if c.measured(r) {
                        assert!(c.ema[r] >= prev - 1e-9, "case {case}: measured entries must not decrease");
                        prev = c.ema[r];
                    }
                }
                if c.measured(1) {
                    for r in 2..=MAXR {
                        assert!(!c.measured(r) || c.ema[r] >= c.ema[1] - 1e-9, "the plain step is the floor");
                    }
                }
                let cur = c.curve();
                assert!(cur[1] > 0.0);
                for r in 2..=MAXR {
                    assert!(cur[r] >= cur[r - 1] - 1e-9, "case {case}: predicted curve must not decrease: {cur:?}");
                }
            }
        }
    }

    #[test]
    fn unvisited_cannot_undercut() {
        let mut c = CostTable::new(33.0);
        for (r, ms) in [(1, 33.0), (2, 40.0), (3, 50.0), (4, 200.0)] {
            c.observe(r, ms, None);
        }
        assert!(c.predict(5) >= c.predict(4));
        assert!(c.predict(5) >= 200.0);
        for r in 6..=MAXR + 3 {
            assert!(c.predict(r) >= c.predict(r - 1), "row {r}");
        }
        // an unmeasured row between two measured ones stays between them
        let mut d = CostTable::new(33.0);
        d.observe(2, 60.0, None);
        d.observe(5, 70.0, None);
        for r in 3..=4 {
            let v = d.predict(r);
            assert!((60.0..=70.0).contains(&v), "row {r}: {v}");
        }
        // a late upward update next to a stale low entry: the stale one is repaired, not left under its neighbour
        let mut e = CostTable::new(33.0);
        e.observe(5, 60.0, None);
        e.observe(4, 90.0, None);
        assert!(e.predict(5) >= e.predict(4));
        // the plain step never exceeds a measured verify
        let mut f = CostTable::new(33.0);
        f.observe(3, 20.0, None);
        assert!(f.predict(1) <= 20.0);
        // invalid observations are ignored
        let before = f.curve();
        f.observe(0, 5.0, None);
        f.observe(MAXR + 1, 5.0, None);
        f.observe(2, f64::NAN, None);
        f.observe(2, -1.0, None);
        assert_eq!(before, f.curve());
    }

    #[test]
    fn rls_recovers_a_linear_model_and_improves_unmeasured_rows() {
        let mut rng = Rng(3);
        let (a, b, c) = (10.0, 7.0, 0.04);
        let mut t = CostTable::new(33.0);
        let mut plain = CostTable::new(33.0);
        let prefix: Vec<f64> = (0..=MAXR).map(|i| 20.0 * (i * (i + 1) / 2) as f64).collect();
        t.observe_union(&prefix);
        for i in 0..200 {
            let rows = 1 + rng.below(4) as usize;
            // the union grows with rows, with spread
            let u: f64 = (0..rows).map(|r| 20.0 * (r as f64 + 1.0) * (0.8 + 0.4 * rng.below(100) as f64 / 100.0)).sum();
            let ms = a + b * rows as f64 + c * u;
            t.observe(rows, ms, Some(u));
            plain.observe(rows, ms, None);
            if i == 10 {
                assert!(!t.rls_ready(), "fewer than 24 observations");
            }
        }
        assert!(t.rls_ready());
        let [fa, fb, fc] = t.rls_coefs();
        assert!(approx(fa, a, 0.02) && approx(fb, b, 0.02) && approx(fc, c, 0.02), "{fa} {fb} {fc}");
        // row 6 was never measured: truth is a + 6b + c * U(6) with U(6) = 20 * 21
        let truth = a + b * 6.0 + c * 20.0 * 21.0;
        assert!(approx(t.predict(6), truth, 0.02), "rls {} vs {truth}", t.predict(6));
        assert!(!approx(plain.predict(6), truth, 0.02), "the line extrapolation is off by more, got {}", plain.predict(6));
        // never above 3x the line, never below the plain step
        assert!(t.predict(6) >= t.predict(1));
    }

    #[test]
    fn rls_needs_spread_in_the_union_term() {
        let mut t = CostTable::new(33.0);
        for i in 0..100 {
            // the same union every time: the fit is not identified, so it must not be used
            t.observe(1 + (i % 3), 30.0 + 10.0 * (i % 3) as f64, Some(300.0));
        }
        assert!(!t.rls_ready());
        let mut one_row = CostTable::new(33.0);
        for i in 0..100 {
            one_row.observe(2, 50.0, Some(100.0 + i as f64 * 7.0));
        }
        assert!(!one_row.rls_ready(), "one row count cannot separate a from b");
        // garbage union values are ignored
        let mut g = CostTable::new(33.0);
        g.observe(2, 50.0, Some(f64::NAN));
        g.observe(2, 50.0, Some(-5.0));
        assert_eq!(g.rls.n, 0);
    }

    // ---- planning

    #[test]
    fn break_even_table() {
        // the 12700K cost curve of the audit: rows 1..4 = 33, 51, 69, 77 ms
        let mut g = gov(&TABLE);
        let sam = |g: &mut VerifyGovernor, p: f64, draft_ms: f64| {
            g.acc[Src::Dspark.idx()].seed(p);
            Offer::new(Src::Dspark, 7, draft_ms)
        };
        let o = sam(&mut g, 0.5, 0.0);
        let plan = g.plan(&[o], 7);
        assert_eq!((plan.src, plan.k), (Src::Plain, 0), "p = 0.5 is below every break-even");
        let o = sam(&mut g, 0.8, 0.0);
        let plan = g.plan(&[o], 7);
        assert_eq!(plan.src, Src::Dspark);
        assert!(plan.k >= 3, "free draft at p = 0.8: {plan:?}");
        let o = sam(&mut g, 0.8, 10.0);
        let plan = g.plan(&[o], 7);
        assert!(plan.k == 3 || plan.k == 4, "10 ms draft at p = 0.8: {plan:?}");
        // +12 % tokens per second over the plain step
        assert!(plan.rate > 1.0 / 33.0 * 1.10, "{}", plan.rate / (1.0 / 33.0));
        // a draft that costs more than it can save is not made
        let o = sam(&mut g, 0.8, 60.0);
        assert_eq!(g.plan(&[o], 7).k, 0);
        // room caps the length
        let o = sam(&mut g, 0.95, 0.0);
        assert_eq!(g.plan(&[o], 1).k, 1);
        assert_eq!(g.plan(&[], 7).k, 0);
    }

    #[test]
    fn the_cheapest_good_source_wins_and_plain_offers_are_ignored() {
        let mut g = gov(&TABLE);
        g.acc[Src::Sam.idx()].seed(0.8);
        g.acc[Src::Dspark.idx()].seed(0.8);
        let sam = Offer::new(Src::Sam, 7, 0.05);
        let model = Offer::new(Src::Dspark, 7, 10.0);
        let plain = Offer::new(Src::Plain, 7, 0.0);
        let p = g.plan(&[model.clone(), plain, sam.clone()], 7);
        assert_eq!(p.src, Src::Sam);
        assert_eq!(g.plan(&[sam, model], 7).src, Src::Sam);
    }

    #[test]
    fn copy_is_a_feature_not_a_gate() {
        let mut g = gov(&TABLE);
        let novel = ctx_bin(false, 0.5, 0, false);
        let copy = ctx_bin(true, 0.9, 2, true);
        assert_ne!(novel, copy);
        g.acc[Src::Sam.idx()].seed(0.2);
        g.acc[Src::Sam.idx()].seed_ctx(novel, 0.9);
        // high learned acceptance in the NON-copy context: drafts on novel text
        let p = g.plan(&[Offer::new(Src::Sam, 7, 0.0).with_ctx(novel)], 7);
        assert_eq!(p.src, Src::Sam);
        assert!(p.k >= 1, "{p:?}");
        // the context that learned nothing keeps the pessimistic global estimate
        assert_eq!(g.plan(&[Offer::new(Src::Sam, 7, 0.0).with_ctx(copy)], 7).k, 0);
        // and learning moves a context: a run of full acceptances in `copy` makes it draft
        for _ in 0..30 {
            g.acc[Src::Sam.idx()].note(copy, 3, 3, None);
        }
        assert!(g.plan(&[Offer::new(Src::Sam, 7, 0.0).with_ctx(copy)], 7).k >= 1);
    }

    #[test]
    fn stage_b_may_cut_to_zero_and_probe_keeps_one_row() {
        let g = gov(&TABLE);
        let low = Offer { conf: Some(vec![-4.0; 3]), ..Offer::new(Src::Dspark, 3, 0.0) };
        let p = g.cut(&low, 3, false);
        assert_eq!((p.src, p.k), (Src::Plain, 0), "k = 0 is legal after drafting");
        let probe = g.cut(&low, 3, true);
        assert_eq!((probe.src, probe.k, probe.explore), (Src::Dspark, 1, true));
        let high = Offer { conf: Some(vec![4.0; 3]), ..Offer::new(Src::Dspark, 3, 0.0) };
        assert!(g.cut(&high, 3, false).k >= 2);
        // the draft cost is sunk at Stage B: an offer that would not pay at Stage A still verifies
        let mut g2 = gov(&TABLE);
        g2.acc[Src::Dspark.idx()].seed(0.8);
        let costly = Offer::new(Src::Dspark, 3, 60.0);
        assert_eq!(g2.plan(std::slice::from_ref(&costly), 3).k, 0);
        assert!(g2.cut(&costly, 3, false).k >= 1);
        // a draft output becomes a Stage B offer
        let out = DraftOut { toks: vec![1, 2, 3], conf: vec![3.0, 3.0, 3.0], ms: 5.0 };
        let o = Offer::from_out(Src::Dspark, &out, 7);
        assert_eq!((o.max_k, o.draft_ms, o.ctx), (3, 0.0, 7));
        assert!(o.conf.is_some());
        assert!(Offer::from_out(Src::Sam, &DraftOut { toks: vec![1], conf: vec![], ms: 0.0 }, 0).conf.is_none());
    }

    #[test]
    fn explore_tries_one_row_longer_every_24th_pass() {
        let mut g = gov(&TABLE);
        g.acc[Src::Sam.idx()].seed(0.8);
        let o = Offer::new(Src::Sam, 7, 0.0);
        assert!(!g.explore_due());
        let base = g.plan(std::slice::from_ref(&o), 7);
        assert!(!base.explore);
        assert_eq!(base.k, 3);
        for _ in 0..22 {
            g.note_step(33.0, None, 0.0);
        }
        assert!(!g.explore_due());
        assert!(!g.plan(std::slice::from_ref(&o), 7).explore);
        g.note_step(33.0, None, 0.0);
        assert!(g.explore_due());
        let p = g.plan(std::slice::from_ref(&o), 7);
        assert!(p.explore, "{p:?}");
        assert_eq!(p.k, base.k + 1, "predicted within 10 % of the best");
        // no room: no exploration
        assert!(!g.plan(std::slice::from_ref(&o), 3).explore);
        // a very bad row 5 is not explored
        g.cost.observe(5, 400.0, None);
        assert!(!g.plan(&[o], 7).explore);
        g.note_step(33.0, None, 0.0);
        assert!(!g.explore_due());
    }

    #[test]
    fn explore_can_start_a_draft_when_plain_wins_narrowly() {
        let mut g = gov(&TABLE);
        // p = 0.55: slightly worse than plain, within the 10 % exploration band
        g.acc[Src::Sam.idx()].seed(0.55);
        let o = Offer::new(Src::Sam, 7, 0.0);
        assert_eq!(g.plan(std::slice::from_ref(&o), 7).k, 0);
        for _ in 0..23 {
            g.note_step(33.0, None, 0.0);
        }
        let p = g.plan(&[o], 7);
        assert!(p.explore && p.k == 1 && p.src == Src::Sam, "{p:?}");
    }

    #[test]
    fn note_pass_updates_cost_draft_and_acceptance() {
        let mut g = VerifyGovernor::new(33.0);
        assert_eq!(g.draft_ms(Src::Dspark), 10.0);
        let conf = [2.0f32, 2.0, 2.0];
        let mut o = PassObs::new(Src::Dspark, 3, 2, 8.0, 70.0);
        o.host_ms = 0.4;
        o.conf = Some(&conf);
        o.ctx = 5;
        g.note_pass(&o);
        assert_eq!(g.passes(), 1);
        assert!(g.cost.measured(4));
        assert_eq!(g.draft_ms(Src::Dspark), 8.0, "the first observation replaces the prior");
        assert!((g.host_ms() - 0.4).abs() < 1e-12);
        // positions 0 and 1 accepted, position 2 rejected: calibration saw all three
        let bin = AcceptModel::bin(2.0);
        for (i, want) in [[1, 1], [1, 1], [1, 0]].iter().enumerate() {
            assert_eq!(g.acc[Src::Dspark.idx()].calib[i * BINS + bin], *want, "position {i}");
        }
        // a plain pass (k = 0) only times row 1 and draws no acceptance
        g.note_pass(&PassObs::new(Src::Plain, 0, 0, 0.0, 33.0));
        assert!(g.cost.measured(1));
        assert_eq!(g.passes(), 2);
        // a dropped draft (k = 0) still charges its draft cost to the source
        g.note_pass(&PassObs::new(Src::Dspark, 0, 0, 12.0, 34.0));
        assert!(g.draft_ms(Src::Dspark) > 8.0);
    }

    #[test]
    fn calibration_converges_and_halves() {
        let mut m = AcceptModel::new(0.6);
        let c = [3.0f32];
        // the raw sigmoid prior says ~0.95; observed acceptance is 20 %
        let prior = m.accept_p(0, 3.0);
        assert!(prior > 0.9);
        for i in 0..400 {
            m.note(0, 1, if i % 5 == 0 { 1 } else { 0 }, Some(&c));
        }
        let learned = m.accept_p(0, 3.0);
        assert!((learned - 0.2).abs() < 0.05, "{learned}");
        // counts are halved past 4000 so it keeps adapting
        for _ in 0..9000 {
            m.note(0, 1, 0, Some(&c));
        }
        let cell = m.calib[AcceptModel::bin(3.0)];
        assert!(cell[0] <= CALIB_HALVE);
        assert!(m.accept_p(0, 3.0) < 0.05);
        // bins clamp: absurd logits do not index out of range
        let _ = m.accept_p(99, 1e9);
        let _ = m.accept_p(0, -1e9);
        let _ = m.accept_p(0, f32::NAN);
        assert!(m.p(0, 255, Some(f32::NAN)).is_finite());
    }

    #[test]
    fn context_estimate_shrinks_toward_the_global_one() {
        let mut m = AcceptModel::new(0.6);
        // an unseen context follows the global estimate
        assert!((m.p(0, 9, None) - 0.6).abs() < 1e-12);
        // one context always accepts, another always rejects at position 0
        for _ in 0..200 {
            m.note(3, 2, 2, None);
            m.note(4, 2, 0, None);
        }
        let (hi, lo, unseen) = (m.p(0, 3, None), m.p(0, 4, None), m.p(0, 9, None));
        assert!(hi > 0.8 && lo < 0.2, "each context learned its own rate: {hi} {lo}");
        assert!(lo < unseen && unseen < hi, "a context with no data sits on the global estimate: {lo} {unseen} {hi}");
        // ctx_bin stays inside the table
        for copy in [false, true] {
            for tp in [-1.0f32, 0.0, 0.5, 0.8, 0.95, 1.0, f32::NAN] {
                for lb in 0..8u8 {
                    for locked in [false, true] {
                        assert!((ctx_bin(copy, tp, lb, locked) as usize) < NCTX);
                    }
                }
            }
        }
    }

    // ---- batch planner

    #[test]
    fn batch_threshold() {
        // identical requests but one: A is confident, B is not. The marginal cost of a row grows scenario by scenario.
        let a = [0.9, 0.8, 0.7];
        let b = [0.4, 0.2, 0.1];
        let reqs = [ReqView { id: 1, reach: &a, src: Src::Sam }, ReqView { id: 2, reach: &b, src: Src::Sam }];
        let mut totals = vec![];
        for marginal in [5.0, 12.0, 25.0, 60.0] {
            let costs: Vec<f64> = (0..MAXR).map(|r| 33.0 + marginal * r as f64).collect();
            let g = gov(&costs);
            let take = g.plan_batch(&reqs, MAXR);
            assert!(take[0] <= 3 && take[1] <= 3);
            if take[1] > 0 {
                assert_eq!(take[0], 3, "B's first row is only worth it once all of A's are taken ({take:?} at {marginal} ms/row)");
            }
            assert!(take[1] <= take[0], "least confident request drops first: {take:?}");
            totals.push(take[0] + take[1]);
        }
        assert!(totals.windows(2).all(|w| w[1] <= w[0]), "dearer rows, fewer rows: {totals:?}");
        assert!(totals[0] > 0, "cheap rows are taken");
        assert_eq!(totals[3], 0, "very dear rows are not");
        // the row cap counts the anchors, and per request the draft is a prefix of what it offered
        let g = gov(&(0..MAXR).map(|r| 33.0 + 2.0 * r as f64).collect::<Vec<_>>());
        let take = g.plan_batch(&reqs, 4);
        assert!(take.iter().sum::<usize>() <= 2, "{take:?}");
        assert_eq!(take[0].max(take[1]).min(3), take[0].max(take[1]));
        assert!(g.plan_batch(&reqs, 2).iter().all(|&t| t == 0));
        assert!(g.plan_batch(&[], 8).is_empty());
        assert!(g.batch_plain_rate(0) == 0.0 && g.batch_plain_rate(2) > 0.0);
    }

    #[test]
    fn batch_plan_is_optimal_against_brute_force_on_convex_costs() {
        let mut rng = Rng(11);
        for case in 0..400 {
            // convex cost curve over all 8 rows
            let mut costs = vec![20.0 + rng.below(40) as f64];
            let mut d = 3.0 + rng.below(25) as f64;
            for _ in 1..MAXR {
                let last = *costs.last().unwrap();
                costs.push(last + d);
                d += rng.below(10) as f64;
            }
            let g = gov(&costs);
            let n = 1 + rng.below(3) as usize;
            let reach: Vec<Vec<f64>> = (0..n)
                .map(|_| {
                    let len = rng.below(4) as usize;
                    let mut p = 1.0;
                    (0..len)
                        .map(|_| {
                            p *= 0.3 + 0.7 * rng.unit();
                            p
                        })
                        .collect()
                })
                .collect();
            let reqs: Vec<ReqView> = reach.iter().enumerate().map(|(i, r)| ReqView { id: i as u32, reach: r, src: Src::Sam }).collect();
            let cap = n + rng.below(6) as usize;
            let take = g.plan_batch(&reqs, cap);
            let ratio = |take: &[usize]| {
                let rows = n + take.iter().sum::<usize>();
                let e = n as f64 + take.iter().enumerate().map(|(r, &t)| reach[r][..t].iter().sum::<f64>()).sum::<f64>();
                e / g.cost.predict(rows)
            };
            assert_eq!(take.len(), n);
            assert!(take.iter().zip(&reach).all(|(&t, r)| t <= r.len()), "case {case}");
            assert!(take.iter().sum::<usize>() <= cap - n, "case {case}: cap");
            // brute force over every prefix combination within the cap
            let mut best = 0.0f64;
            let mut stack = vec![vec![]];
            while let Some(v) = stack.pop() {
                if v.len() == n {
                    if v.iter().sum::<usize>() <= cap - n {
                        best = best.max(ratio(&v));
                    }
                    continue;
                }
                for t in 0..=reach[v.len()].len() {
                    let mut w = v.clone();
                    w.push(t);
                    stack.push(w);
                }
            }
            assert!(ratio(&take) >= best * (1.0 - 1e-9), "case {case}: plan {take:?} {} < brute force {best}", ratio(&take));
        }
    }

    // ---- persistence

    #[test]
    fn persist_roundtrip_and_fingerprint_mismatch() {
        let mut g = gov(&TABLE);
        g.acc[Src::Sam.idx()].seed(0.8);
        let conf = [1.0f32, 2.0];
        for i in 0..40 {
            let mut o = PassObs::new(Src::Dspark, 2, i % 3, 9.0, 60.0 + (i % 5) as f64);
            o.conf = Some(&conf);
            o.u_cpu = Some(200.0 + (i * 13 % 90) as f64);
            o.ctx = (i % 7) as u8;
            o.host_ms = 0.3;
            g.note_pass(&o);
        }
        let fp = fingerprint(&["RTX 2080 Ti", "E5-2698 v4", "1214", "q4", "dspark", "tail=off"]);
        let json = serde_json::to_string(&g.export(&fp)).unwrap();
        let back: GovState = serde_json::from_str(&json).unwrap();
        let r = back.restore(&fp, 33.0);
        for (x, y) in g.cost.curve().iter().zip(r.cost.curve().iter()) {
            assert!(approx(*x, *y, 1e-9), "{x} vs {y}");
        }
        assert_eq!(r.passes(), g.passes());
        assert!(approx(r.draft_ms(Src::Dspark), g.draft_ms(Src::Dspark), 1e-9));
        assert!(approx(r.host_ms(), g.host_ms(), 1e-9));
        assert_eq!(r.cost.rls_ready(), g.cost.rls_ready());
        for src in Src::ALL {
            for ctx in 0..8u8 {
                for pos in 0..3 {
                    assert!(approx(r.acc[src.idx()].p(pos, ctx, None), g.acc[src.idx()].p(pos, ctx, None), 1e-9));
                    assert!(approx(r.acc[src.idx()].p(pos, ctx, Some(1.0)), g.acc[src.idx()].p(pos, ctx, Some(1.0)), 1e-9));
                }
            }
        }
        // the same plan comes out
        let offers = [Offer::new(Src::Sam, 7, 0.05)];
        let (pa, pb) = (g.plan(&offers, 7), r.plan(&offers, 7));
        assert_eq!((pa.src, pa.k), (pb.src, pb.k));

        // another rig / checkpoint / pruning mode: nothing is kept
        let fresh = VerifyGovernor::new(33.0);
        let other = back.restore(&fingerprint(&["RTX 3090", "E5-2698 v4", "1214", "q4", "dspark", "tail=off"]), 33.0);
        assert_eq!(other.cost.curve(), fresh.cost.curve());
        assert!(!other.cost.measured(2));
        assert_eq!(other.passes(), 0);
        assert_eq!(other.draft_ms(Src::Dspark), fresh.draft_ms(Src::Dspark));
        assert_eq!(other.acc[Src::Sam.idx()].p(0, 0, None), fresh.acc[Src::Sam.idx()].p(0, 0, None));
        assert_ne!(fingerprint(&["a", "bc"]), fingerprint(&["ab", "c"]), "parts are delimited");
        assert_eq!(fingerprint(&["x"]), fingerprint(&["x"]));
        assert_eq!(fingerprint(&[]).len(), 16);
    }

    #[test]
    fn old_and_corrupt_state_files_load_and_reset() {
        let fresh = VerifyGovernor::new(33.0);
        // a state file written before the governor existed has none of its fields
        let none: GovState = serde_json::from_str("{}").unwrap();
        assert_eq!(none.restore("anything", 33.0).cost.curve(), fresh.cost.curve());
        assert_eq!(none.restore("", 33.0).cost.curve(), fresh.cost.curve());
        // unknown fields (the controller's own) are ignored
        let extra: GovState = serde_json::from_str(r#"{"probe_gap":16,"hit":[0.8],"fingerprint":"f","new_future_field":1}"#).unwrap();
        assert_eq!(extra.fingerprint, "f");
        assert_eq!(extra.restore("f", 33.0).passes(), 0, "right fingerprint but no data: a fresh governor");
        // wrong shapes reset
        let short: GovState = serde_json::from_str(r#"{"fingerprint":"f","cost_ema":[0,1],"cost_n":[0,1]}"#).unwrap();
        assert_eq!(short.restore("f", 33.0).cost.curve(), fresh.cost.curve());
        // a corrupt table (not monotone) resets instead of steering the system
        let mut g = gov(&TABLE);
        let mut st = g.export("f");
        st.cost_ema[3] = 1.0;
        assert_eq!(st.restore("f", 33.0).cost.curve(), fresh.cost.curve());
        // non-finite numbers reset
        let mut st = g.export("f");
        st.host_ms = f64::NAN;
        assert_eq!(st.restore("f", 33.0).cost.curve(), fresh.cost.curve());
        let mut st = g.export("f");
        st.acc[0].hit[0] = 7.0;
        assert_eq!(st.restore("f", 33.0).cost.curve(), fresh.cost.curve());
        // a good one restores
        let st = g.export("f");
        assert!(st.restore("f", 33.0).cost.measured(4));
        g.note_step(40.0, None, 0.0);
        assert_eq!(g.passes(), 1);
    }

    // ---- prune_route

    struct MaskCase {
        idx: Vec<i32>,
        wts: Vec<f32>,
        t: usize,
        k: usize,
        e: usize,
        scale: f32,
        len: Option<usize>,
        res: Option<Vec<bool>>,
        cfg: PruneCfg,
    }

    fn mask_case(rng: &mut Rng) -> MaskCase {
        let t = 1 + rng.below(8) as usize;
        let k = 2 + rng.below(7) as usize;
        let e = k.max(8) + rng.below(40) as usize;
        let scale = 2.5f32;
        let mut idx = vec![0i32; t * k];
        let mut wts = vec![0f32; t * k];
        // few distinct experts so rows overlap
        let pool = (k + rng.below(8) as usize).min(e);
        for m in 0..t {
            let mut ids: Vec<i32> = (0..pool as i32).collect();
            for i in 0..k {
                let j = i + rng.below((pool - i) as u64) as usize;
                ids.swap(i, j);
            }
            let mut s: Vec<f64> = (0..k).map(|_| 0.05 + rng.unit()).collect();
            s.sort_by(|a, b| b.total_cmp(a));
            let sum: f64 = s.iter().sum();
            for r in 0..k {
                idx[m * k + r] = ids[r];
                wts[m * k + r] = (s[r] / sum * scale as f64) as f32;
            }
        }
        let len = if rng.below(3) == 0 { Some(rng.below(t as u64 + 2) as usize) } else { None };
        let res = if rng.below(2) == 0 { Some((0..e).map(|_| rng.below(3) == 0).collect()) } else { None };
        let cfg = PruneCfg {
            enabled: rng.below(8) != 0,
            thr: (0.3 + 0.7 * rng.unit()) as f32,
            min_rk: rng.below(6) as usize,
            first_row: rng.below(3) as usize,
            cpu_only: rng.below(4) != 0,
        };
        MaskCase { idx, wts, t, k, e, scale, len, res, cfg }
    }

    #[test]
    fn prune_route_properties_hold_on_random_routes() {
        let mut rng = Rng(21);
        let (mut total_dropped, mut total_cases_with_drop) = (0, 0);
        for case in 0..4000 {
            let MaskCase { idx: idx0, wts: wts0, t, k, e, scale, len, res, cfg } = mask_case(&mut rng);
            let l = len.map_or(t, |x| x.clamp(1, t));
            let (mut idx, mut wts) = (idx0.clone(), wts0.clone());
            let out = prune_route(&mut idx, &mut wts, t, k, e, scale, len, res.as_deref(), &cfg);
            let min_rk = cfg.min_rk.max(1);
            let is_res = |x: i32| x >= 0 && res.as_ref().is_some_and(|r| r[x as usize]);

            let mut cnt = vec![0u32; e];
            for &x in &idx0[..l * k] {
                cnt[x as usize] += 1;
            }
            let mut dropped = 0;
            for m in 0..l {
                let mut row_dropped = false;
                let mut kept = 0;
                for r in 0..k {
                    let s = m * k + r;
                    // what the rule says about this slot, computed independently of the implementation
                    let should_drop = cfg.enabled
                        && m >= cfg.first_row
                        && r >= min_rk
                        && cnt[idx0[s] as usize] == 1
                        && !(cfg.cpu_only && is_res(idx0[s]))
                        && wts0[s] < cfg.thr * wts0[m * k];
                    let was_dropped = idx[s] == -1;
                    assert_eq!(was_dropped, should_drop, "case {case} row {m} rank {r}");
                    if cnt[idx0[s] as usize] >= 2 {
                        assert_eq!(idx[s], idx0[s], "case {case}: an expert shared by two rows is never dropped");
                    }
                    if was_dropped {
                        assert_eq!(wts[s], 0.0);
                        row_dropped = true;
                        dropped += 1;
                    } else {
                        assert_eq!(idx[s], idx0[s]);
                        kept += 1;
                    }
                }
                assert!(kept >= 1 && idx[m * k] == idx0[m * k], "case {case}: rank 0 is never dropped, no row loses all slots");
                if row_dropped {
                    let sum: f64 = (0..k).filter(|&r| idx[m * k + r] >= 0).map(|r| wts[m * k + r] as f64).sum();
                    assert!((sum - scale as f64).abs() <= 1e-6 * scale as f64, "case {case}: row {m} sums to {sum}");
                    // weights of kept slots keep their ratios
                    let (a, b) = (0, (1..k).find(|&r| idx[m * k + r] >= 0));
                    if let Some(b) = b {
                        let before = wts0[m * k + a] as f64 / wts0[m * k + b] as f64;
                        let after = wts[m * k + a] as f64 / wts[m * k + b] as f64;
                        assert!((before - after).abs() <= 1e-5 * before, "case {case}: renormalization keeps ratios");
                    }
                } else {
                    for r in 0..k {
                        let s = m * k + r;
                        assert_eq!((idx[s], wts[s].to_bits()), (idx0[s], wts0[s].to_bits()), "case {case}: untouched rows are bit-identical");
                    }
                }
                if m < cfg.first_row {
                    assert!(!row_dropped, "case {case}: rows before first_row stay exact");
                }
            }
            assert_eq!(out.dropped, dropped, "case {case}");
            total_dropped += dropped;
            total_cases_with_drop += (dropped > 0) as usize;
            // cut rows copy the final state of row L - 1
            for m in l..t {
                for r in 0..k {
                    assert_eq!((idx[m * k + r], wts[m * k + r].to_bits()), (idx[(l - 1) * k + r], wts[(l - 1) * k + r].to_bits()), "case {case}");
                }
            }
            // per-prefix CPU-unique counts from the final routes
            assert_eq!(out.union_prefix.len(), t + 1);
            assert_eq!(out.union_prefix[0], 0);
            for m in 0..=t {
                let mut set: Vec<i32> = idx[..m * k].iter().copied().filter(|&x| x >= 0 && !is_res(x)).collect();
                set.sort_unstable();
                set.dedup();
                assert_eq!(out.union_prefix[m] as usize, set.len(), "case {case} prefix {m}");
            }
        }
        // the generator really exercises dropping
        assert!(total_cases_with_drop > 300 && total_dropped > 500, "{total_cases_with_drop} {total_dropped}");
    }

    #[test]
    fn prune_route_off_changes_nothing_but_the_cut_rows() {
        let mut rng = Rng(5);
        for _ in 0..300 {
            let MaskCase { idx: idx0, wts: wts0, t, k, e, scale, len, res, mut cfg } = mask_case(&mut rng);
            cfg.enabled = false;
            let (mut idx, mut wts) = (idx0.clone(), wts0.clone());
            let out = prune_route(&mut idx, &mut wts, t, k, e, scale, len, res.as_deref(), &cfg);
            assert_eq!(out.dropped, 0);
            let l = len.map_or(t, |x| x.clamp(1, t));
            assert_eq!(&idx[..l * k], &idx0[..l * k]);
            assert_eq!(wts[..l * k].iter().map(|w| w.to_bits()).collect::<Vec<_>>(), wts0[..l * k].iter().map(|w| w.to_bits()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn prune_route_hand_example() {
        // t = 2 rows of k = 4; row 1 shares expert 2 with row 0 at rank 2
        let mut idx = vec![0, 1, 2, 3, 4, 5, 2, 6];
        let mut wts = vec![0.4f32, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1];
        let cfg = PruneCfg { enabled: true, thr: 0.9, min_rk: 2, first_row: 0, cpu_only: true };
        let out = prune_route(&mut idx, &mut wts, 2, 4, 8, 1.0, None, None, &cfg);
        // expert 2 is read once for both rows: kept; the singleton tails 3 and 6 are dropped; ranks 0 and 1 are not eligible
        assert_eq!(idx, vec![0, 1, 2, -1, 4, 5, 2, -1]);
        let f = 1.0f32 / 0.9;
        for (got, want) in wts.iter().zip([0.4 * f, 0.3 * f, 0.2 * f, 0.0, 0.4 * f, 0.3 * f, 0.2 * f, 0.0]) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }
        assert_eq!(out.dropped, 2);
        assert_eq!(out.union_prefix, vec![0, 3, 5]);

        // rows1: row 0 stays exact; a resident expert is never a candidate with cpu_only
        let mut idx = vec![0, 1, 2, 3, 4, 5, 7, 6];
        let mut wts = vec![0.4f32, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1];
        let res: Vec<bool> = (0..8).map(|e| e == 7).collect();
        let cfg = PruneCfg { enabled: true, thr: 0.9, min_rk: 2, first_row: 1, cpu_only: true };
        let out = prune_route(&mut idx, &mut wts, 2, 4, 8, 1.0, None, Some(&res), &cfg);
        assert_eq!(idx, vec![0, 1, 2, 3, 4, 5, 7, -1], "row 0 exact, the GPU-resident expert 7 kept, the CPU singleton 6 dropped");
        assert_eq!(out.dropped, 1);
        // without cpu_only the resident singleton goes too
        let mut idx = vec![0, 1, 2, 3, 4, 5, 7, 6];
        let mut wts = vec![0.4f32, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1];
        let cfg = PruneCfg { cpu_only: false, ..cfg };
        prune_route(&mut idx, &mut wts, 2, 4, 8, 1.0, None, Some(&res), &cfg);
        assert_eq!(idx, vec![0, 1, 2, 3, 4, 5, -1, -1]);
        // a cut length: row 1 becomes a copy of row 0 and adds no expert visit
        let mut idx = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let mut wts = vec![0.4f32, 0.3, 0.2, 0.1, 0.4, 0.3, 0.2, 0.1];
        let out = prune_route(&mut idx, &mut wts, 2, 4, 8, 1.0, Some(1), None, &PruneCfg::default());
        assert_eq!(idx, vec![0, 1, 2, 3, 0, 1, 2, 3]);
        assert_eq!(out.union_prefix, vec![0, 4, 4]);
        // the default is off and conservative
        let d = PruneCfg::default();
        assert!(!d.enabled && d.min_rk == 3 && d.first_row == 1 && d.cpu_only && (d.thr - 0.9).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn prune_route_rejects_an_expert_id_past_the_table() {
        let (mut idx, mut wts) = (vec![0, 9], vec![0.5f32, 0.5]);
        prune_route(&mut idx, &mut wts, 1, 2, 8, 1.0, None, None, &PruneCfg::default());
    }
}
