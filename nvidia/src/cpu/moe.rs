//! Routed experts on the CPU: out[t] += down(silu(min(gate x, L)) * clamp(up x, -L, L) * weight), L = swiglu_limit.
//! The routing weight scales the SwiGLU output before down (model.py Expert.forward); h is re-quantized
//! to 256-blocks for the down projection.

use crate::numerics::fwht_blocks;
use super::pool::{Ctx, Pool};
use super::iq1s_shadow;
use super::qdot::{QAct, QActRaw, QK, dot_rows, dot_rows_sel, dot_rows_sel_r2, iq1s_kernel_is_auto, iq1s_r2_row_bytes};
use crate::gguf::GType;
use crate::handoff::MAX_PICKS;
use crate::numerics::silu;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering::*};

pub const SWIGLU_LIMIT: f32 = 10.0;
/// tokens per `CpuMoe::forward` call: a batched decode step (`handoff::MAX_BATCH`). The row kernels take `qdot::MAX_T` tokens at
/// a time and `dot_rows_sel` tiles a larger call, so an expert that more tokens picked is still one pass over its weights
/// (the tiles reread the row slab from L2, not DRAM) and every token's dot is the same as in a call of one.
pub const MAX_TOKENS: usize = 32;
/// tokens per prefill window (`prefill_moe`) and per T16 call (the t16k kernels' limit); a T16 `forward` takes at most this
pub const PREFILL_WINDOW: usize = 16;
const RU: usize = 64; // gate/up rows per work unit (4 units per 256-block of h)
// down rows per work unit: dim / RD units go to the pool's workers (dim 5120: 160 units of 32 rows). With 64 rows there
// were 80 units, which 18 workers share in 5 rounds, the last with 8 of them busy (an 11% tail); 160 units are 9 rounds,
// the last 16 of 18 busy (1.2%). Smaller units cost only a `dot_rows_sel` call and one atomic each.
const RD: usize = 32;
/// the smallest units the default (`DSX_CPU_W10=0` turns it off) cuts to (gate/up rows, down rows); both keep the kernels' 2-row blocks whole
const RU_MIN: usize = 16;
const RD_MIN: usize = 8;
/// units per worker a phase is cut to by default (`DSX_CPU_UNIT_ROUNDS` overrides, `DSX_CPU_W10=0` keeps the fixed units)
const UNIT_ROUNDS: usize = 8;
/// units per worker a phase is cut to under `DSX_WAVE17=cpu` (the finer units: gate/up 16 rows and down 8 rows at 18 to 37
/// workers, all but the smallest expert counts; screened with `cpubench r2pf`, see TURING.md)
const UNIT_ROUNDS_W17: usize = 32;

/// Gate/up rows and down rows per work unit for a call of `ne` experts on `threads` workers (default on, `DSX_CPU_W10=0` keeps `RU` / `RD`).
///
/// Workers take units from a shared counter, so a phase lasts `ceil(units / threads)` unit-times and the workers idle for
/// the rounding: with `RD` = 32 and dim 5120 the down phase is 160 units, 4.44 rounds on 36 workers (5 unit-times, 11% of
/// the phase idle; the comment on `RD` works out the same 11% for 80 units on 18). Each phase's units are halved (down to
/// `RU_MIN` / `RD_MIN`) until it has `rounds` units per worker, which leaves at most `1 / (rounds + 1)` of it idle. Where
/// `RU` / `RD` already do (18 workers, dim 5120, 6 experts) the sizes are unchanged. A row's dot does not depend on which
/// unit holds it, and the down phase adds the experts to `out` in the same order, so every size gives the same bits.
fn unit_rows(ne: usize, inter: usize, dim: usize, threads: usize, rounds: usize) -> (usize, usize) {
    let want = rounds.saturating_mul(threads);
    let mut ru = RU;
    while ru > RU_MIN && ne * (inter / ru) < want {
        ru /= 2;
    }
    let mut rd = RD;
    while rd > RD_MIN && dim / rd < want {
        rd /= 2;
    }
    (ru, rd)
}

/// One expert's weights: gate/up [inter][dim] in `gu`, down [dim][inter] in `dn`, rows contiguous.
#[derive(Clone, Copy)]
pub struct ExpertW<'a> {
    pub gu: GType,
    pub gate: &'a [u8],
    pub up: &'a [u8],
    pub dn: GType,
    pub down: &'a [u8],
}

impl ExpertW<'_> {
    pub fn inter(&self, dim: usize) -> usize {
        if let Some(k2) = crate::t16::k2(self.gu) {
            // trellis | suh | svh: dim * inter * k2 / 16 + 2 dim + 2 inter bytes
            return (self.gate.len() - 2 * dim) / (dim * k2 / 16 + 2);
        }
        self.gate.len() / self.gu.row_bytes(dim)
    }
    pub fn bytes(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }
}

#[inline]
pub fn swiglu(g: f32, u: f32, w: f32) -> f32 {
    silu(g.min(SWIGLU_LIMIT)) * u.clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT) * w
}

/// Single-threaded: x [t][dim], w [t], out [t][dim] +=.
pub fn expert_forward(e: &ExpertW, dim: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32]) {
    let inter = e.inter(dim);
    let xa = QAct::new(x, t, dim, &[e.gu]);
    let (mut g, mut u) = (vec![0f32; t * inter], vec![0f32; t * inter]);
    dot_rows(e.gu, e.gate, dim, &xa, &mut g);
    dot_rows(e.gu, e.up, dim, &xa, &mut u);
    let h: Vec<f32> = (0..t * inter).map(|i| swiglu(g[i], u[i], w[i / inter])).collect();
    let ha = QAct::new(&h, t, inter, &[e.dn]);
    let mut y = vec![0f32; t * dim];
    dot_rows(e.dn, e.down, inter, &ha, &mut y);
    for (o, y) in out.iter_mut().zip(&y) {
        *o += y;
    }
}

/// One layer's CPU experts on a pool: x quantized across workers, barrier, gate+up rows split across workers
/// (h quantized per 256-block by whoever finishes its last rows), barrier, then down rows (each worker owns
/// its output rows). The caller spins until done, so it should not sit on one of the pool's CPUs.
pub struct CpuMoe {
    pub pool: Pool,
    xa: QAct,
    ha: Vec<QAct>,
    h: Vec<Vec<f32>>,
    toks: Vec<Vec<usize>>,
    cnt: Vec<AtomicU32>,
    /// work counters: `forward` uses `[0]` gate/up and `[1]` down; `forward_sets` uses `[0]` gate/up of the union's now
    /// experts, `[1]` gate/up of its late-only experts, `[2]` now down units, `[3]` late down units, `[4]` now units left
    next: [Padded; 5],
    /// the experts of this call are stored in the Hadamard-rotated basis: rotate x and h before quantizing them
    pub rot: bool,
    t16: T16Scratch,
    /// forward_t16's schedule (T16Sched::from_env at new)
    pub t16_sched: T16Sched,
    /// per expert of the current call: the 2-bit shadows of its gate, up and down matrices (`iq1s_shadow`), None where the
    /// matrix has none and `dot_rows_sel` reads the weights as given
    sh: Vec<[Option<&'static [u8]>; 3]>,
    /// units per worker each phase of `forward` is cut to (`unit_rows`; default on, `DSX_CPU_W10=0` sets 0); 0 keeps the fixed `RU` / `RD`
    pub w10_rounds: usize,
}

/// forward_t16's work schedule (bit-exact outputs whichever it is): each expert's last gate / up columns as a guided
/// tail of `tw`-column units, about `tper` per worker (0: none, every unit 4 columns), and down without a barrier
/// (`pipe`: each down unit takes an expert's h blocks as they become ready). Default 2 tail units of 1 column per
/// worker and pipe: on the i7-13700 at 14 threads, 6-7% faster for 1-expert decode calls, 4-5% for 2, 2.4% for 3,
/// 1-2% for 6-expert calls of 1-16 tokens. From DSX_T16_TAIL=TPER[,TW] (0 = none) and DSX_T16_PIPE=0|1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T16Sched {
    pub tper: usize,
    pub tw: usize,
    pub pipe: bool,
}

impl T16Sched {
    pub const BARRIER: T16Sched = T16Sched { tper: 0, tw: 1, pipe: false };
    pub fn from_env() -> T16Sched {
        let t: Vec<usize> = std::env::var("DSX_T16_TAIL").unwrap_or_default().split(',').filter_map(|v| v.trim().parse().ok()).collect();
        T16Sched {
            tper: t.first().copied().unwrap_or(2),
            tw: t.get(1).copied().unwrap_or(1).clamp(1, 2),
            pipe: std::env::var("DSX_T16_PIPE").map_or(true, |v| v != "0"),
        }
    }
}

/// DSX_T16_PROF=1 (read once): forward_t16's phase boundaries per worker and around the pool run, in ns since the
/// first mark, for cpubench's small-call breakdown. Marks per worker: 0 job start, 1 phase 1 (x prep) done, 2 barrier
/// passed, 3 phase 2 (gate / up) done, 4 barrier passed, 5 phase 3 (down) done; CALL: 0 forward_t16 entry, 1 pool.run
/// called, 2 pool.run returned.
pub mod t16prof {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use std::time::Instant;
    pub const MARKS: usize = 6;
    pub static T: [[AtomicU64; MARKS]; 64] = [const { [const { AtomicU64::new(0) }; MARKS] }; 64];
    pub static CALL: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    pub fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("DSX_T16_PROF").is_ok_and(|v| v == "1"))
    }
    pub fn now() -> u64 {
        static BASE: OnceLock<Instant> = OnceLock::new();
        BASE.get_or_init(Instant::now).elapsed().as_nanos() as u64
    }
    #[inline]
    pub fn mark(id: usize, k: usize) {
        if on() {
            T[id][k].store(now(), Relaxed);
        }
    }
    #[inline]
    pub fn call(k: usize) {
        if on() {
            CALL[k].store(now(), Relaxed);
        }
    }
}

/// T16 calls (t16k): per (expert, token) the int8 activations of gate, up and down, the raw gate / up outputs and h
#[derive(Default)]
struct T16Scratch {
    ag: Vec<super::t16k::Act>,
    au: Vec<super::t16k::Act>,
    ad: Vec<super::t16k::Act>,
    g: Vec<Vec<f32>>,
    u: Vec<Vec<f32>>,
    h: Vec<Vec<f32>>,
    cnt: Vec<AtomicU32>,
    /// per (expert, 256-block of h): 1 once the block's down input is prepared (phase 3 waits on it)
    ready: Vec<AtomicU32>,
    next: [Padded; 3],
}

#[repr(align(128))]
#[derive(Default)]
struct Padded(AtomicUsize);

/// Wave 19A `midflag`: the immediate set's ready signal, raised by `forward_sets` from the pool worker that finishes the
/// last immediate down unit, while the workers continue into the deferred set inside the same pool pass. `flag` is
/// stored with `seq` (Release) after `*stamp` is written with `now()` when not null. Every immediate output store of
/// every worker happens-before the raise: each unit ends with an AcqRel decrement of the remaining-unit counter and the
/// last one sees 0. The buffers behind `flag` and `stamp` must outlive the `forward_sets` call.
#[derive(Clone, Copy)]
pub struct MidSignal {
    flag: *const AtomicU32,
    stamp: *mut u64,
    seq: u32,
    now: fn() -> u64,
}

unsafe impl Send for MidSignal {}
unsafe impl Sync for MidSignal {}

impl MidSignal {
    pub fn new(flag: &AtomicU32, stamp: *mut u64, seq: u32, now: fn() -> u64) -> MidSignal {
        MidSignal { flag, stamp, seq, now }
    }
    #[inline]
    fn raise(&self) {
        if !self.stamp.is_null() {
            unsafe { std::ptr::write_volatile(self.stamp, (self.now)()) };
        }
        unsafe { (*self.flag).store(self.seq, Release) };
    }
}

struct Job<'a> {
    ex: &'a [ExpertW<'a>],
    dim: usize,
    inter: usize,
    x: &'a [f32],
    xa: *const QAct,
    xa_raw: QActRaw,
    ha: *const QAct,
    ha_raw: Vec<QActRaw>,
    h: Vec<*mut f32>,
    toks: &'a [Vec<usize>],
    /// routing weights [expert][token] (0 = not routed there; off the token lists)
    w: &'a [f32],
    /// router rank of every [expert][token] slot (255 = not routed), indexed by the job's experts (`ex`; for
    /// `forward_sets` the union's experts, mapped from each set's own rank table): when set, the down phase of a
    /// `ranked` set adds each token's experts in its own router-rank order, not the shared set order, so a row's sum is
    /// the same bits whatever other tokens the batch holds
    rank: Option<&'a [u8]>,
    /// per output set: accumulate its down sums in router-rank order (`rank`); `forward_ranked` sets `[rank.is_some(),
    /// false]`, `forward_sets_ranked` one per set from `rank_a` / `rank_b`
    ranked: [bool; 2],
    t: usize,
    cnt: &'a [AtomicU32],
    next: &'a [Padded; 5],
    /// Wave 19A `midflag`: the split schedule and its ready signal (`None` keeps the classic schedule)
    mid: Option<MidSignal>,
    /// union experts `0..now_ne` serve the immediate set, `now_ne..` only the deferred set (`now_ne = ex.len()` in `forward`)
    now_ne: usize,
    split: bool,
    out: *mut f32,
    /// Wave 18A `merge1`: the second output (the deferred set); `sets[1]` is empty for a single-set call
    out2: *mut f32,
    /// down phase: per output set, the `(expert, first token position, token count)` tasks in output order; `sets[0]`
    /// adds to `out`, `sets[1]` (when `nsets == 2`) to `out2`; positions index `toks[expert]`
    sets: [&'a [(usize, usize, usize)]; 2],
    nsets: usize,
    rot: bool,
    sh: &'a [[Option<&'static [u8]>; 3]],
    /// gate/up rows and down rows per work unit (`unit_rows`)
    ru: usize,
    rd: usize,
}
unsafe impl Sync for Job<'_> {}

/// `dot_rows_sel` on rows `r0..r0 + nr` of one matrix: `raw` is those rows as stored, `r2` the matrix's whole 2-bit shadow when
/// it has one (the same bits either way; the shadow is the faster read).
#[allow(clippy::too_many_arguments)]
fn dot_rows_or_r2(ty: GType, raw: &[u8], r2: Option<&[u8]>, r0: usize, nr: usize, cols: usize, act: &QAct, toks: &[usize], out: &mut [f32], ostride: usize) {
    match r2 {
        Some(s) => {
            let rb = iq1s_r2_row_bytes(cols);
            dot_rows_sel_r2(&s[r0 * rb..(r0 + nr) * rb], cols, act, toks, out, ostride)
        }
        None => dot_rows_sel(ty, raw, cols, act, toks, out, ostride),
    }
}

impl CpuMoe {
    pub fn new(pool: Pool) -> CpuMoe {
        let default_rounds = if crate::cpu::wave17().cpu { UNIT_ROUNDS_W17 } else { UNIT_ROUNDS };
        let w10_rounds = if std::env::var("DSX_CPU_W10").map_or(true, |v| v != "0") {
            std::env::var("DSX_CPU_UNIT_ROUNDS").ok().and_then(|v| v.trim().parse().ok()).filter(|&r| r > 0).unwrap_or(default_rounds)
        } else {
            0
        };
        if w10_rounds > 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| eprintln!("cpu moe: DSX_CPU_W10 (default on; =0 keeps the fixed units), each phase cut to {w10_rounds} work units per worker (or the smallest unit)"));
        }
        CpuMoe {
            pool,
            xa: QAct::default(),
            ha: vec![],
            h: vec![],
            toks: vec![],
            cnt: vec![],
            next: Default::default(),
            rot: false,
            t16: T16Scratch::default(),
            t16_sched: T16Sched::from_env(),
            sh: vec![],
            w10_rounds,
        }
    }

    /// x [t][dim]; w [expert][t] routing weights (0 = token not routed there); out [t][dim] +=.
    pub fn forward(&mut self, ex: &[ExpertW], dim: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32]) {
        self.forward_ranked(ex, dim, x, t, w, None, out)
    }

    /// `forward` with `rank` = [expert][token] router rank (255 = not routed; `rank.len() == ex.len() * t`): the down
    /// phase then adds every token's experts in its own router-rank order, so each row's float sum is independent of the
    /// other tokens in the call (and equals a one-token call's bits). `None` keeps the shared set order.
    pub fn forward_ranked(&mut self, ex: &[ExpertW], dim: usize, x: &[f32], t: usize, w: &[f32], rank: Option<&[u8]>, out: &mut [f32]) {
        assert!(t <= MAX_TOKENS && x.len() == t * dim && w.len() == ex.len() * t && out.len() == t * dim);
        assert!(rank.is_none_or(|r| r.len() == ex.len() * t), "rank shape");
        assert!(rank.is_none() || rank.unwrap().iter().all(|&r| r == 255 || (r as usize) < MAX_PICKS), "rank value");
        if ex.is_empty() {
            return;
        }
        assert!(t <= PREFILL_WINDOW || crate::t16::k2(ex[0].gu).is_none(), "T16 experts take at most {PREFILL_WINDOW} tokens per call, got {t}");
        let inter = ex[0].inter(dim);
        assert!(inter % QK == 0 && dim % RD == 0);
        let ne = ex.len();
        if crate::t16::k2(ex[0].gu).is_some() {
            return self.forward_t16(ex, dim, inter, x, t, w, out);
        }
        let gu: Vec<GType> = ex.iter().map(|e| e.gu).collect();
        // the experts that have a 2-bit shadow (`iq1s_shadow`; none while an IQ1_S kernel is pinned): their activations also carry the
        // sums its kernel starts from
        let shadow = iq1s_shadow::active().filter(|_| iq1s_kernel_is_auto());
        self.sh.clear();
        self.sh.extend(ex.iter().map(|e| shadow.and_then(|s| s.get(e.gate, e.up, e.down)).unwrap_or([None; 3])));
        self.xa.reset_r2(t, dim, &gu, self.sh.iter().any(|s| s[0].is_some() || s[1].is_some()));
        self.toks.resize_with(ne, Vec::new);
        self.ha.resize_with(ne, QAct::default);
        self.h.resize_with(ne, Vec::new);
        for (e, xe) in ex.iter().enumerate() {
            assert_eq!(xe.inter(dim), inter);
            let tk = &mut self.toks[e];
            tk.clear();
            tk.extend((0..t).filter(|&j| w[e * t + j] != 0.0));
            self.ha[e].reset_r2(tk.len(), inter, &[xe.dn], self.sh[e][2].is_some());
            if self.h[e].len() < tk.len() * inter {
                self.h[e].resize(tk.len() * inter, 0.0);
            }
        }
        let nb = inter / QK;
        self.cnt.resize_with(ne * nb, || AtomicU32::new(0));
        for c in &self.cnt[..ne * nb] {
            c.store(0, Relaxed);
        }
        for n in &self.next {
            n.0.store(0, Relaxed);
        }
        let (ru, rd) = if self.w10_rounds > 0 { unit_rows(ne, inter, dim, self.pool.threads(), self.w10_rounds) } else { (RU, RD) };
        let tasks: Vec<(usize, usize, usize)> = (0..ne).map(|e| (e, 0, self.toks[e].len())).collect();
        let job = Job {
            ex,
            dim,
            inter,
            x,
            xa_raw: self.xa.raw(),
            xa: &self.xa,
            ha: self.ha.as_ptr(),
            ha_raw: self.ha.iter_mut().map(|a| a.raw()).collect(),
            h: self.h.iter_mut().map(|v| v.as_mut_ptr()).collect(),
            toks: &self.toks,
            w,
            rank,
            ranked: [rank.is_some(), false],
            t,
            cnt: &self.cnt,
            next: &self.next,
            mid: None,
            now_ne: ne,
            split: false,
            out: out.as_mut_ptr(),
            out2: std::ptr::null_mut(),
            sets: [&tasks, &[]],
            nsets: 1,
            rot: self.rot,
            sh: &self.sh,
            ru,
            rd,
        };
        self.pool.run(&|c: &Ctx| job.work(c));
    }

    /// Two expert sets over the same x and t tokens in one pool pass (Wave 18A `merge1`): `exa`/`ida`/`wa` add into
    /// `outa` (the immediate set) and `exb`/`idb`/`wb` into `outb` (the deferred set); each `ex*` has one `ExpertW` per
    /// id in `id*` order and `w*` is `[ex*.len()][t]`. Bit-identical to `forward(exa, .., outa)` followed by
    /// `forward(exb, .., outb)` when no token routes to the same expert in both sets; an expert of both sets whose tokens
    /// are disjoint (the `DSX_DEFER` case) has its gate and up matrices read once. One x quantization and one pair of pool
    /// barriers instead of two. Returns the number of distinct experts read (T16 experts take the two-call path).
    /// Opt-in (`DSX_WAVE18A=merge1`): on the rig it cuts the CPU worker's busy time 7-15% but holds the immediate result
    /// until the deferred set is done too, which removes the overlap with the next GPU layer `DSX_DEFER` is for; measured
    /// A-B-B-A it costs +10 to +20% ms/step (see `cpu::Wave18a`).
    ///
    /// With `mid` (Wave 19A `midflag`): split schedule inside this one pool pass: set a's experts' gate/up, barrier, set
    /// a's down units (each ends with an AcqRel decrement of the remaining-unit counter; the last raises `mid`), then
    /// the late-only experts' gate/up and the deferred down units. Workers that finish their immediate units move on to
    /// the late gate/up without waiting for the raise, and no output of `outb` is written before the raise. Without
    /// `mid` the classic interleaved schedule of Wave 18A runs. Both are bit-identical to two `forward` calls.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sets(
        &mut self,
        dim: usize,
        x: &[f32],
        t: usize,
        exa: &[ExpertW],
        ida: &[usize],
        wa: &[f32],
        outa: &mut [f32],
        exb: &[ExpertW],
        idb: &[usize],
        wb: &[f32],
        outb: &mut [f32],
        mid: Option<MidSignal>,
    ) -> usize {
        self.forward_sets_ranked(dim, x, t, exa, ida, wa, None, outa, exb, idb, wb, None, outb, mid)
    }

    /// Wave 19S `rank` for [`CpuMoe::forward_sets`]: `rank_a` / `rank_b` are each set's `[expert][token]` router ranks
    /// (255 = not routed, `len == ids.len() * t`, as `handoff::ExpertSet::rank`); the down phase then adds each token's
    /// experts in its own router-rank order per set, bit-identical to one-token calls. `None` for a set keeps the shared
    /// set order for it. Both schedules (the Wave 18A classic and the Wave 19A `midflag` split) honor the ranks.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_sets_ranked(
        &mut self,
        dim: usize,
        x: &[f32],
        t: usize,
        exa: &[ExpertW],
        ida: &[usize],
        wa: &[f32],
        rank_a: Option<&[u8]>,
        outa: &mut [f32],
        exb: &[ExpertW],
        idb: &[usize],
        wb: &[f32],
        rank_b: Option<&[u8]>,
        outb: &mut [f32],
        mid: Option<MidSignal>,
    ) -> usize {
        let (na, nbs) = (exa.len(), exb.len());
        assert!(t <= MAX_TOKENS && x.len() == t * dim && outa.len() == t * dim && outb.len() == t * dim);
        assert_eq!((ida.len(), wa.len(), exa.len()), (na, na * t, na), "set a shapes");
        assert_eq!((idb.len(), wb.len(), exb.len()), (nbs, nbs * t, nbs), "set b shapes");
        assert!(rank_a.is_none_or(|r| r.len() == na * t), "set a rank shape");
        assert!(rank_b.is_none_or(|r| r.len() == nbs * t), "set b rank shape");
        assert!(rank_a.is_none_or(|r| r.iter().all(|&v| v == 255 || (v as usize) < MAX_PICKS)), "set a rank value");
        assert!(rank_b.is_none_or(|r| r.iter().all(|&v| v == 255 || (v as usize) < MAX_PICKS)), "set b rank value");
        if na == 0 && nbs == 0 {
            return 0;
        }
        let any_t16 = exa.iter().chain(exb.iter()).any(|e| crate::t16::k2(e.gu).is_some());
        if any_t16 {
            let distinct = ida.len() + idb.iter().filter(|e| !ida.contains(e)).count();
            if !exa.is_empty() {
                self.forward_ranked(exa, dim, x, t, wa, rank_a, outa);
            }
            if !exb.is_empty() {
                self.forward_ranked(exb, dim, x, t, wb, rank_b, outb);
            }
            return distinct;
        }
        // the union experts: set a's entries in order, then set b's, fused onto a's entry on the same id when their token
        // sets are disjoint (then gate/up run once; the down matrix still runs per set, so each output's addition order
        // stays exactly its own set's)
        let mut union: Vec<ExpertW> = Vec::with_capacity(na + nbs);
        let mut uid: Vec<usize> = Vec::with_capacity(na + nbs);
        let mut tok0: Vec<Vec<usize>> = Vec::with_capacity(na + nbs);
        let mut tok1: Vec<Vec<usize>> = Vec::with_capacity(na + nbs);
        let mut srcs: Vec<Vec<(bool, usize)>> = Vec::with_capacity(na + nbs);
        let mut tasks_a: Vec<(usize, usize, usize)> = Vec::with_capacity(na);
        let mut tasks_b: Vec<(usize, usize, usize)> = Vec::with_capacity(nbs);
        let toks_of = |w: &[f32], i: usize| -> Vec<usize> { (0..t).filter(|&j| w[i * t + j] != 0.0).collect() };
        for i in 0..na {
            let tk = toks_of(wa, i);
            union.push(exa[i]);
            uid.push(ida[i]);
            tasks_a.push((union.len() - 1, 0, tk.len()));
            tok0.push(tk);
            tok1.push(Vec::new());
            srcs.push(vec![(false, i)]);
        }
        for i in 0..nbs {
            let tk = toks_of(wb, i);
            let fuse = (0..na).find(|&u| {
                uid[u] == idb[i] && !tk.is_empty() && tk.iter().all(|j| !tok0[u].contains(j) && !tok1[u].contains(j))
            });
            match fuse {
                Some(u) => {
                    let first = tok0[u].len() + tok1[u].len();
                    tok1[u].extend_from_slice(&tk);
                    srcs[u].push((true, i));
                    tasks_b.push((u, first, tk.len()));
                }
                None => {
                    let u = union.len();
                    union.push(exb[i]);
                    uid.push(idb[i]);
                    tasks_b.push((u, 0, tk.len()));
                    tok0.push(Vec::new());
                    tok1.push(tk);
                    srcs.push(vec![(true, i)]);
                }
            }
        }
        let nu = union.len();
        let inter = union[0].inter(dim);
        assert!(inter % QK == 0 && dim % RD == 0);
        for e in &union {
            assert_eq!(e.inter(dim), inter);
        }
        let gu: Vec<GType> = union.iter().map(|e| e.gu).collect();
        let shadow = iq1s_shadow::active().filter(|_| iq1s_kernel_is_auto());
        self.sh.clear();
        self.sh.extend(union.iter().map(|e| shadow.and_then(|s| s.get(e.gate, e.up, e.down)).unwrap_or([None; 3])));
        self.xa.reset_r2(t, dim, &gu, self.sh.iter().any(|s| s[0].is_some() || s[1].is_some()));
        self.toks.resize_with(nu, Vec::new);
        self.ha.resize_with(nu, QAct::default);
        self.h.resize_with(nu, Vec::new);
        let mut w_eff = vec![0f32; nu * t];
        for u in 0..nu {
            let tk = &mut self.toks[u];
            tk.clear();
            tk.extend_from_slice(&tok0[u]);
            tk.extend_from_slice(&tok1[u]);
            for &(is_b, i) in &srcs[u] {
                let src = if is_b { wb } else { wa };
                for j in 0..t {
                    let v = src[i * t + j];
                    if v != 0.0 {
                        w_eff[u * t + j] = v;
                    }
                }
            }
            self.ha[u].reset_r2(tk.len(), inter, &[union[u].dn], self.sh[u][2].is_some());
            if self.h[u].len() < tk.len() * inter {
                self.h[u].resize(tk.len() * inter, 0.0);
            }
        }
        let nb = inter / QK;
        self.cnt.resize_with(nu * nb, || AtomicU32::new(0));
        for c in &self.cnt[..nu * nb] {
            c.store(0, Relaxed);
        }
        for n in &self.next {
            n.0.store(0, Relaxed);
        }
        let (ru, rd) = if self.w10_rounds > 0 { unit_rows(nu, inter, dim, self.pool.threads(), self.w10_rounds) } else { (RU, RD) };
        // the immediate down units of a `midflag` pass (each decrements this; the last raises `mid`)
        self.next[4].0.store(dim / rd, Relaxed);
        // Wave 19S `rank`: each set's ranks mapped onto the union's experts `[u][t]` (255 where a set has none). Every
        // (union expert, token) belongs to at most one set (fusion needs disjoint token sets), so one table serves both
        // sets' ranked down accumulation.
        let mut rank_eff: Option<Vec<u8>> = if rank_a.is_some() || rank_b.is_some() { Some(vec![255u8; nu * t]) } else { None };
        if let Some(re) = rank_eff.as_mut() {
            for u in 0..nu {
                for &(is_b, i) in &srcs[u] {
                    if let Some(r) = if is_b { rank_b } else { rank_a } {
                        let tk = if is_b { &tok1[u] } else { &tok0[u] };
                        for &tok in tk {
                            re[u * t + tok] = r[i * t + tok];
                        }
                    }
                }
            }
        }
        let job = Job {
            ex: &union,
            dim,
            inter,
            x,
            xa_raw: self.xa.raw(),
            xa: &self.xa,
            ha: self.ha.as_ptr(),
            ha_raw: self.ha.iter_mut().map(|a| a.raw()).collect(),
            h: self.h.iter_mut().map(|v| v.as_mut_ptr()).collect(),
            toks: &self.toks,
            w: &w_eff,
            rank: rank_eff.as_deref(),
            ranked: [rank_a.is_some(), rank_b.is_some()],
            t,
            cnt: &self.cnt,
            next: &self.next,
            mid,
            now_ne: na,
            split: mid.is_some(),
            out: outa.as_mut_ptr(),
            out2: outb.as_mut_ptr(),
            sets: [&tasks_a, &tasks_b],
            nsets: 2,
            rot: self.rot,
            sh: &self.sh,
            ru,
            rd,
        };
        self.pool.run(&|c: &Ctx| job.work(c));
        nu
    }
}

impl CpuMoe {
    /// T16 experts (t16k): workers prepare x per (expert, token, 256-group) for gate and up; barrier; gate / up in
    /// units of 4 tile columns and a finer tail (T16Sched), and whoever finishes a 256-block of an
    /// expert's outputs applies the output Hadamard, svh and SwiGLU and prepares that block of h for down; barrier
    /// (none with T16Sched::pipe); down in units of 128 outputs (8 tile columns), each worker owning its outputs.
    #[allow(clippy::too_many_arguments)]
    fn forward_t16(&mut self, ex: &[ExpertW], dim: usize, inter: usize, x: &[f32], t: usize, w: &[f32], out: &mut [f32]) {
        t16prof::call(0);
        let ne = ex.len();
        for e in ex {
            assert_eq!(e.inter(dim), inter);
            assert!(crate::t16::k2(e.gu).is_some() && crate::t16::k2(e.dn).is_some(), "T16 mixed with other expert types");
        }
        let toks: Vec<Vec<usize>> = (0..ne).map(|e| (0..t).filter(|&j| w[e * t + j] != 0.0).collect()).collect();
        let s = &mut self.t16;
        let slots = ne * PREFILL_WINDOW;
        for v in [&mut s.ag, &mut s.au, &mut s.ad] {
            v.resize_with(slots, Default::default);
        }
        for (e, tk) in toks.iter().enumerate() {
            for j in 0..tk.len() {
                let i = e * PREFILL_WINDOW + j;
                for (a, k) in [(&mut s.ag[i], dim), (&mut s.au[i], dim), (&mut s.ad[i], inter)] {
                    a.x4.resize(k / 2, 0);
                    a.x8.resize(k / 2, 0);
                    if super::t16k::mul1() {
                        a.x1.resize(k, 0);
                        a.xm1.resize(k, 0);
                    }
                    a.d.resize(k / 256, 0.0);
                    a.s.resize(k / 256, 0);
                }
            }
        }
        for v in [&mut s.g, &mut s.u, &mut s.h] {
            v.resize_with(slots, Vec::new);
            for b in v.iter_mut() {
                b.resize(inter, 0.0);
            }
        }
        let nb = inter / 256;
        s.cnt.resize_with(ne * nb, || AtomicU32::new(0));
        s.ready.resize_with(ne * nb, || AtomicU32::new(0));
        for c in s.cnt[..ne * nb].iter().chain(&s.ready[..ne * nb]) {
            c.store(0, Relaxed);
        }
        for n in &s.next {
            n.0.store(0, Relaxed);
        }
        struct P<T>(*mut T);
        unsafe impl<T> Sync for P<T> {}
        unsafe impl<T> Send for P<T> {}
        let (ag, au, ad) = (P(s.ag.as_mut_ptr()), P(s.au.as_mut_ptr()), P(s.ad.as_mut_ptr()));
        let (gb, ub, hb) = (P(s.g.as_mut_ptr()), P(s.u.as_mut_ptr()), P(s.h.as_mut_ptr()));
        let outp = P(out.as_mut_ptr());
        let (cnt, ready, next) = (&s.cnt, &s.ready, &s.next);
        let groups = dim / 256;
        // gate / up units: 4 tile columns (64 outputs), then (T16Sched) each expert's last columns in units of `tw`, about
        // `tper` per worker: workers finish within one unit of each other, ~20 us a call with 4-column units throughout
        let th = self.pool.threads();
        let cols = inter / 16;
        let T16Sched { tw, tper, pipe } = self.t16_sched;
        let tail = if tper == 0 { 0 } else { ((tper * th * tw).div_ceil(ne).div_ceil(4) * 4).clamp(4, cols) };
        let (big, nbig) = ((cols - tail) / 4, ne * (cols - tail) / 4);
        let ntail = tail / tw;
        let work = |c: &Ctx| unsafe {
            use super::t16k::{gemv_multi, gemv_multi_groups, mul1, post_block, prep_group, scales};
            let (ag, au, ad, gb, ub, hb, outp) = (&ag, &au, &ad, &gb, &ub, &hb, &outp);
            t16prof::mark(c.id, 0);
            // 1. x for gate and up
            let units: Vec<(usize, usize)> = toks.iter().enumerate().flat_map(|(e, tk)| (0..tk.len()).map(move |j| (e, j))).collect();
            loop {
                let i = next[0].0.fetch_add(1, Relaxed);
                if i >= units.len() * groups {
                    break;
                }
                let ((e, j), gr) = (units[i / groups], i % groups);
                let (k2, xr) = (crate::t16::k2(ex[e].gu).unwrap(), &x[toks[e][j] * dim..(toks[e][j] + 1) * dim]);
                let si = e * PREFILL_WINDOW + j;
                prep_group(xr, scales(ex[e].gate, k2, dim, inter).0, gr, &mut *ag.0.add(si));
                prep_group(xr, scales(ex[e].up, k2, dim, inter).0, gr, &mut *au.0.add(si));
            }
            t16prof::mark(c.id, 1);
            c.barrier();
            t16prof::mark(c.id, 2);
            // 2. gate / up: units 0..nbig of 4 tile columns, then ne * tail of 1 (column c0 .. c0 + wc)
            loop {
                let i = next[1].0.fetch_add(1, Relaxed);
                if i >= nbig + ne * ntail {
                    break;
                }
                let (e, c0, wc) = if i < nbig { (i / big, 4 * (i % big), 4) } else { ((i - nbig) / ntail, cols - tail + tw * ((i - nbig) % ntail), tw) };
                let tk = &toks[e];
                if tk.is_empty() {
                    continue;
                }
                let (k2, k2d) = (crate::t16::k2(ex[e].gu).unwrap(), crate::t16::k2(ex[e].dn).unwrap());
                // all of the expert's tokens per call: each tile decoded once per up to 8 tokens
                let nt = tk.len();
                let si = |j: usize| e * PREFILL_WINDOW + j.min(nt - 1);
                for (acts, outs, mat) in [(ag, gb, ex[e].gate), (au, ub, ex[e].up)] {
                    let a: [&super::t16k::Act; PREFILL_WINDOW] = std::array::from_fn(|j| &*acts.0.add(si(j)));
                    let mut o: [&mut [f32]; PREFILL_WINDOW] =
                        std::array::from_fn(|j| if j < nt { &mut (&mut *outs.0.add(si(j)))[16 * c0..] } else { Default::default() });
                    gemv_multi(mat, k2, dim, inter, &a[..nt], c0, c0 + wc, &mut o[..nt]);
                }
                // the worker completing a 256-output block's 16 columns finishes it
                let b = c0 / 16;
                if cnt[e * nb + b].fetch_add(wc as u32, AcqRel) == 16 - wc as u32 {
                    let (svg, svu) = (scales(ex[e].gate, k2, dim, inter).1, scales(ex[e].up, k2, dim, inter).1);
                    for (j, &tok) in tk.iter().enumerate() {
                        let si = e * PREFILL_WINDOW + j;
                        let (g, u, h) = (&mut *gb.0.add(si), &mut *ub.0.add(si), &mut *hb.0.add(si));
                        for o in [256 * b, 256 * b + 128] {
                            post_block(&mut g[o..], svg, o);
                            post_block(&mut u[o..], svu, o);
                        }
                        let wt = w[e * t + tok];
                        for r in 256 * b..256 * b + 256 {
                            h[r] = crate::numerics::round_bf16(swiglu(g[r], u[r], wt));
                        }
                        prep_group(h, scales(ex[e].down, k2d, inter, dim).0, b, &mut *ad.0.add(si));
                    }
                    ready[e * nb + b].store(1, Release);
                }
            }
            t16prof::mark(c.id, 3);
            if !pipe {
                c.barrier();
            }
            t16prof::mark(c.id, 4);
            // 3. down, 128 outputs per unit. With T16Sched::pipe there is no barrier before it: a unit takes each expert's
            // input groups (h blocks) in order as they become ready, so it overlaps the end of gate / up; every gate / up
            // unit is claimed before any down unit, so a down unit only waits on blocks in progress
            let rdy = |e: usize, b: usize| ready[e * nb + b].load(Acquire) == 1;
            let mut ys = [[0f32; 128]; PREFILL_WINDOW];
            loop {
                let i = next[2].0.fetch_add(1, Relaxed);
                if i >= dim / 128 {
                    break;
                }
                for (e, tk) in toks.iter().enumerate() {
                    let k2d = crate::t16::k2(ex[e].dn).unwrap();
                    let svd = scales(ex[e].down, k2d, inter, dim).1;
                    let nt = tk.len();
                    if nt == 0 {
                        continue;
                    }
                    let a: [&super::t16k::Act; PREFILL_WINDOW] = std::array::from_fn(|j| &*ad.0.add(e * PREFILL_WINDOW + j.min(nt - 1)));
                    {
                        let mut o: [&mut [f32]; PREFILL_WINDOW] = std::array::from_fn(|_| Default::default());
                        for (oj, y) in o.iter_mut().zip(ys.iter_mut()).take(nt) {
                            *oj = &mut y[..];
                        }
                        if mul1() {
                            (0..nb).for_each(|b| while !rdy(e, b) { std::hint::spin_loop() });
                            gemv_multi(ex[e].down, k2d, inter, dim, &a[..nt], 8 * i, 8 * i + 8, &mut o[..nt]);
                        } else {
                            let mut g0 = 0;
                            while g0 < nb {
                                while !rdy(e, g0) {
                                    std::hint::spin_loop();
                                }
                                let mut g1 = g0 + 1;
                                while g1 < nb && rdy(e, g1) {
                                    g1 += 1;
                                }
                                gemv_multi_groups(ex[e].down, k2d, inter, dim, &a[..nt], 8 * i, 8 * i + 8, &mut o[..nt], g0, g1);
                                g0 = g1;
                            }
                        }
                    }
                    for (j, &tok) in tk.iter().enumerate() {
                        let y = &mut ys[j];
                        post_block(y, svd, 128 * i);
                        for (r, v) in y.iter().enumerate() {
                            *outp.0.add(tok * dim + 128 * i + r) += v;
                        }
                    }
                }
            }
            t16prof::mark(c.id, 5);
        };
        t16prof::call(1);
        self.pool.run(&work);
        t16prof::call(2);
    }
}

impl Job<'_> {
    /// Gate/up units of union experts `e0..e1`, taken from `ctr`: the same unit body for `forward` and for both ranges
    /// of a `midflag` `forward_sets` pass.
    fn gate_up_range(&self, e0: usize, e1: usize, ctr: &AtomicUsize, xa: &QAct, g: &mut [f32], u: &mut [f32]) {
        let (dim, inter, ru) = (self.dim, self.inter, self.ru);
        let upe = inter / ru;
        let n = (e1 - e0) * upe;
        loop {
            let i = ctr.fetch_add(1, Relaxed);
            if i >= n {
                break;
            }
            let (e, r0) = (e0 + i / upe, i % upe * ru);
            let (ex, tk) = (&self.ex[e], &self.toks[e]);
            if tk.is_empty() {
                continue;
            }
            let rb = ex.gu.row_bytes(dim);
            let rows = r0 * rb..(r0 + ru) * rb;
            let sh = &self.sh[e];
            dot_rows_or_r2(ex.gu, &ex.gate[rows.clone()], sh[0], r0, ru, dim, xa, tk, g, ru);
            dot_rows_or_r2(ex.gu, &ex.up[rows], sh[1], r0, ru, dim, xa, tk, u, ru);
            let h = self.h[e];
            for (j, &tok) in tk.iter().enumerate() {
                let wt = self.w[e * self.t + tok];
                for k in 0..ru {
                    unsafe { *h.add(j * inter + r0 + k) = swiglu(g[j * ru + k], u[j * ru + k], wt) };
                }
            }
            let b = r0 / QK;
            if self.cnt[e * (inter / QK) + b].fetch_add(1, AcqRel) as usize == QK / ru - 1 {
                for j in 0..tk.len() {
                    unsafe {
                        let hb = std::slice::from_raw_parts_mut(h.add(j * inter + b * QK), QK);
                        if self.rot {
                            fwht_blocks(hb);
                        }
                        self.ha_raw[e].quantize_block(j, b, hb);
                    }
                }
            }
        }
    }

    /// Down rows `r0..r0 + rd` of output set `s`: all its tasks in order, into `out` (s 0) / `out2` (s 1). With
    /// `self.ranked[s]` (Wave 19S), each token's task sums are collected per router rank (`self.rank`, indexed by the
    /// job's experts) and added in rank order, so every row's bits are those of a one-token call whatever other tokens
    /// the batch holds; `part` (t * MAX_PICKS * rd) and `have` (MAX_TOKENS * MAX_PICKS) are the worker's scratch.
    #[allow(clippy::too_many_arguments)]
    fn down_set_rows(&self, r0: usize, s: usize, ha: &[QAct], y: &mut [f32], all: &[usize; MAX_TOKENS], part: &mut [f32], have: &mut [u8]) {
        let (dim, inter, rd) = (self.dim, self.inter, self.rd);
        let out = if s == 0 { self.out } else { self.out2 };
        if !self.ranked[s] {
            for &(e, first, n) in self.sets[s] {
                if n == 0 {
                    continue;
                }
                let ex = &self.ex[e];
                let rb = ex.dn.row_bytes(inter);
                dot_rows_or_r2(ex.dn, &ex.down[r0 * rb..(r0 + rd) * rb], self.sh[e][2], r0, rd, inter, &ha[e], &all[first..first + n], y, rd);
                let tk = &self.toks[e][first..first + n];
                for (j, &tok) in tk.iter().enumerate() {
                    for k in 0..rd {
                        unsafe { *out.add(tok * dim + r0 + k) += y[j * rd + k] };
                    }
                }
            }
            return;
        }
        let (t, rk) = (self.t, self.rank.expect("ranked down set without router ranks"));
        have[..t * MAX_PICKS].fill(0);
        for &(e, first, n) in self.sets[s] {
            if n == 0 {
                continue;
            }
            let ex = &self.ex[e];
            let rb = ex.dn.row_bytes(inter);
            dot_rows_or_r2(ex.dn, &ex.down[r0 * rb..(r0 + rd) * rb], self.sh[e][2], r0, rd, inter, &ha[e], &all[first..first + n], y, rd);
            let tk = &self.toks[e][first..first + n];
            for (j, &tok) in tk.iter().enumerate() {
                let rank = rk[e * t + tok] as usize;
                debug_assert!(rank < MAX_PICKS, "ranked CPU MoE row without a router rank");
                if rank < MAX_PICKS {
                    let dst = (tok * MAX_PICKS + rank) * rd;
                    part[dst..dst + rd].copy_from_slice(&y[j * rd..(j + 1) * rd]);
                    have[tok * MAX_PICKS + rank] = 1;
                }
            }
        }
        for tok in 0..t {
            let base = tok * MAX_PICKS;
            if !have[base..base + MAX_PICKS].iter().any(|&x| x != 0) {
                continue;
            }
            for k in 0..rd {
                let mut v = unsafe { *out.add(tok * dim + r0 + k) };
                for r in 0..MAX_PICKS {
                    if have[base + r] != 0 {
                        v += part[(base + r) * rd + k];
                    }
                }
                unsafe { *out.add(tok * dim + r0 + k) = v };
            }
        }
    }

    fn work(&self, c: &Ctx) {
        let (dim, rd) = (self.dim, self.rd);
        let ne = self.ex.len();
        let mut g = [0f32; MAX_TOKENS * RU];
        let mut u = [0f32; MAX_TOKENS * RU];
        // x quantized in parallel, block i by worker i % n
        let xb = dim / QK;
        let mut rb = [0f32; QK];
        for i in (c.id..self.t * xb).step_by(c.n) {
            let blk = &self.x[i * QK..(i + 1) * QK];
            let src: &[f32] = if self.rot {
                rb.copy_from_slice(blk);
                fwht_blocks(&mut rb);
                &rb
            } else {
                blk
            };
            unsafe { self.xa_raw.quantize_block(i / xb, i % xb, src) };
        }
        c.barrier();
        let xa = unsafe { &*self.xa };
        let all: [usize; MAX_TOKENS] = std::array::from_fn(|j| j);
        // Wave 19S scratch for router-rank-ordered down sums (only when a set of this call is ranked)
        let mut part: Vec<f32> = if self.ranked[0] || self.ranked[1] { vec![0f32; self.t * MAX_PICKS * rd] } else { Vec::new() };
        let mut have = [0u8; MAX_TOKENS * MAX_PICKS];
        if self.split {
            // Wave 19A `midflag`: immediate experts' gate/up, barrier, immediate down units (each done unit decrements
            // `next[4]`; the last raises `mid`), then the late-only experts' gate/up (workers continue straight from
            // their immediate units) and the deferred down units. Late down starts only after the late gate/up barrier,
            // which every worker reaches after its immediate units, so no `out2` write precedes the raise.
            self.gate_up_range(0, self.now_ne, &self.next[0].0, xa, &mut g, &mut u);
            c.barrier();
            {
                // only the immediate experts' QActs: the late gate/up below may still be writing the others on other
                // workers while a worker here is still in its immediate down units
                let ha = unsafe { std::slice::from_raw_parts(self.ha, self.now_ne) };
                let y = &mut g;
                let nd = dim / rd;
                loop {
                    let i = self.next[2].0.fetch_add(1, Relaxed);
                    if i >= nd {
                        break;
                    }
                    self.down_set_rows(i * rd, 0, ha, y, &all, &mut part, &mut have);
                    if let Some(mid) = &self.mid {
                        if self.next[4].0.fetch_sub(1, AcqRel) == 1 {
                            mid.raise();
                        }
                    }
                }
            }
            if self.now_ne < ne {
                self.gate_up_range(self.now_ne, ne, &self.next[1].0, xa, &mut g, &mut u);
                c.barrier();
            }
            if self.nsets > 1 && self.sets[1].iter().any(|&(_, _, n)| n > 0) {
                let ha = unsafe { std::slice::from_raw_parts(self.ha, ne) };
                let y = &mut g;
                let nd = dim / rd;
                loop {
                    let i = self.next[3].0.fetch_add(1, Relaxed);
                    if i >= nd {
                        break;
                    }
                    self.down_set_rows(i * rd, 1, ha, y, &all, &mut part, &mut have);
                }
            }
            return;
        }
        self.gate_up_range(0, ne, &self.next[0].0, xa, &mut g, &mut u);
        c.barrier();
        let ha = unsafe { std::slice::from_raw_parts(self.ha, ne) };
        let y = &mut g;
        loop {
            let i = self.next[1].0.fetch_add(1, Relaxed);
            if i >= dim / rd {
                break;
            }
            let r0 = i * rd;
            for s in 0..self.nsets {
                self.down_set_rows(r0, s, ha, y, &all, &mut part, &mut have);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::pool::Pool;
    use super::super::qdot::tests::{Rng, rand_rows};
    use super::*;
    use crate::formats::dequant_row;
    use std::time::Duration;

    fn f32_matvec(ty: GType, rows: &[u8], cols: usize, x: &[f32]) -> Vec<f32> {
        let mut w = vec![0f32; cols];
        rows.chunks_exact(ty.row_bytes(cols))
            .map(|r| {
                dequant_row(ty, r, &mut w);
                w.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>() as f32
            })
            .collect()
    }

    fn f32_expert(e: &ExpertW, dim: usize, x: &[f32], w: f32) -> Vec<f32> {
        let g = f32_matvec(e.gu, e.gate, dim, x);
        let u = f32_matvec(e.gu, e.up, dim, x);
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu(g, u, w)).collect();
        f32_matvec(e.dn, e.down, e.inter(dim), &h)
    }

    /// T16 experts over a 16-token window with sparse routing (prefill's CPU share): equal to running each token
    /// alone, and bit-identical on 40 reruns with 14 threads while other threads compete for the cores
    #[test]
    fn t16_window_reproducible_under_load() {
        let (dim, inter, ne, t) = (2048usize, 1024usize, 64usize, 16usize);
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut mat = |ty: GType, k: usize, n: usize| -> Vec<u8> {
            let tb = crate::t16::trellis_bytes(crate::t16::k2(ty).unwrap(), k, n);
            let mut v: Vec<u8> = (0..crate::t16::matrix_bytes(ty, k, n)).map(|_| rnd() as u8).collect();
            for c in v[tb..].chunks_exact_mut(2) {
                c.copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
            }
            v
        };
        let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..ne).map(|_| (mat(GType::T16K15, dim, inter), mat(GType::T16K15, dim, inter), mat(GType::T16K2, inter, dim))).collect();
        let ex: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu: GType::T16K15, gate: &m.0, up: &m.1, dn: GType::T16K2, down: &m.2 }).collect();
        let mut r = 0x9e37_79b9u64;
        let mut rnd2 = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        let x: Vec<f32> = (0..t * dim).map(|_| (rnd2() % 2001) as f32 / 1000.0 - 1.0).collect();
        // each expert gets 1-3 of the tokens
        let mut w = vec![0f32; ne * t];
        for e in 0..ne {
            for _ in 0..1 + rnd2() % 3 {
                w[e * t + (rnd2() % t as u64) as usize] = 0.1 + (rnd2() % 100) as f32 / 200.0;
            }
        }
        let mut cm = CpuMoe::new(Pool::new(&(0..14).collect::<Vec<_>>(), Duration::from_millis(5)));
        let mut win = vec![0f32; t * dim];
        cm.forward(&ex, dim, &x, t, &w, &mut win);
        // competing load on the same cores (prefill's host thread and rayon helpers), so pool threads get preempted
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let hogs: Vec<_> = (0..20)
            .map(|_| {
                let st = stop.clone();
                std::thread::spawn(move || {
                    let mut v = 0u64;
                    while !st.load(Relaxed) {
                        v = v.wrapping_mul(6364136223846793005).wrapping_add(1);
                        std::hint::black_box(v);
                    }
                })
            })
            .collect();
        let _guard = scopeguard_stop(stop.clone());
        for rep in 0..40 {
            let mut win2 = vec![0f32; t * dim];
            cm.forward(&ex, dim, &x, t, &w, &mut win2);
            let diff = win.iter().zip(&win2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(diff, 0, "window forward not reproducible: rerun {rep}, {diff} outputs differ");
        }
        stop.store(true, Relaxed);
        for h in hogs {
            h.join().unwrap();
        }
        let mut single = vec![0f32; t * dim];
        for j in 0..t {
            let wj: Vec<f32> = (0..ne).map(|e| w[e * t + j]).collect();
            cm.forward(&ex, dim, &x[j * dim..(j + 1) * dim], 1, &wj, &mut single[j * dim..(j + 1) * dim]);
        }
        let e = rel(&win, &single);
        println!("window vs single tokens: rel {e:.2e}");
        assert!(e < 1e-5, "window vs single tokens: rel {e}");
    }

    /// stops the hog threads if an assertion unwinds
    fn scopeguard_stop(s: std::sync::Arc<std::sync::atomic::AtomicBool>) -> impl Drop {
        struct G(std::sync::Arc<std::sync::atomic::AtomicBool>);
        impl Drop for G {
            fn drop(&mut self) {
                self.0.store(true, Relaxed);
            }
        }
        G(s)
    }

    fn rel(a: &[f32], b: &[f32]) -> f64 {
        let num: f64 = a.iter().zip(b).map(|(&x, &y)| ((x - y) as f64).powi(2)).sum();
        let den: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum();
        (num / den).sqrt()
    }

    struct Ex {
        gu: GType,
        dn: GType,
        gate: Vec<u8>,
        up: Vec<u8>,
        down: Vec<u8>,
    }
    impl Ex {
        fn w(&self) -> ExpertW<'_> {
            ExpertW {
                gu: self.gu,
                gate: &self.gate,
                up: &self.up,
                dn: self.dn,
                down: &self.down,
            }
        }
    }

    // reduced inter keeps the f32 reference quick; dim is the model's
    const DIM: usize = 5120;
    const INTER: usize = 768;

    fn experts(rng: &mut Rng) -> Vec<Ex> {
        use GType::*;
        [
            (Q2_0, Q3K),
            (Iq1S, Q2K),
            (Iq2S, Iq3Xxs),
            (Ptq1_0, Q2_0),
            (Q3K, Ptq1_0),
            (Q2_0, Q2_0),
            (Ptq1_0, Ptq1_0),
            (Q8_0, Q8_0),
            (Iq1S, Iq2Xxs),
            (Iq2Xxs, Iq2Xs),
            (Iq2S, Iq1S),
            (Iq2Xs, Iq2S),
        ]
        .iter()
        .map(|&(gu, dn)| Ex {
            gu,
            dn,
            gate: rand_rows(gu, INTER, DIM, rng),
            up: rand_rows(gu, INTER, DIM, rng),
            down: rand_rows(dn, DIM, INTER, rng),
        })
        .collect()
    }

    /// f32 weights, activations rounded through the same int8 quantization at both stages
    fn mirrored_expert(e: &ExpertW, dim: usize, x: &[f32], w: f32, qx: bool, qh: bool) -> Vec<f32> {
        let xq = if qx {
            QAct::new(x, 1, dim, &[e.gu]).dequant(0)
        } else {
            x.to_vec()
        };
        let g = f32_matvec(e.gu, e.gate, dim, &xq);
        let u = f32_matvec(e.gu, e.up, dim, &xq);
        let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu(g, u, w)).collect();
        let hq = if qh {
            QAct::new(&h, 1, h.len(), &[e.dn]).dequant(0)
        } else {
            h
        };
        f32_matvec(e.dn, e.down, e.inter(dim), &hq)
    }

    #[test]
    fn expert_vs_f32() {
        let mut rng = Rng(42);
        let exs = experts(&mut rng);
        let t = 3;
        // |gate x| ~ 1-2 with these random weights, like the model's
        let x: Vec<f32> = (0..t * DIM).map(|_| 0.3 * rng.normal()).collect();
        let w = [0.7f32, 1.3, 0.2];
        for ex in &exs {
            let e = ex.w();
            let mut out = vec![0f32; t * DIM];
            expert_forward(&e, DIM, &x, t, &w, &mut out);
            for j in 0..t {
                let xj = &x[j * DIM..(j + 1) * DIM];
                let o = &out[j * DIM..(j + 1) * DIM];
                let r = f32_expert(&e, DIM, xj, w[j]);
                let (em, ef) = (rel(o, &mirrored_expert(&e, DIM, xj, w[j], true, true)), rel(o, &r));
                if j == 0 {
                    let ex = rel(&mirrored_expert(&e, DIM, xj, w[j], true, false), &r);
                    let eh = rel(&mirrored_expert(&e, DIM, xj, w[j], false, true), &r);
                    println!(
                        "expert {:?}/{:?}: vs int8-mirrored f32 {em:.2e}, vs pure f32 {ef:.2e} (x quant alone {ex:.2e}, h quant alone {eh:.2e})",
                        e.gu, e.dn
                    );
                }
                assert!(em < 2e-3, "{:?}/{:?} token {j}: mirrored {em}", e.gu, e.dn);
                assert!(ef < 5e-2, "{:?}/{:?} token {j}: f32 {ef}", e.gu, e.dn);
            }
        }
    }

    #[test]
    fn pooled_matches_single() {
        let mut rng = Rng(5);
        let exs = experts(&mut rng);
        let ew: Vec<ExpertW> = exs.iter().map(|e| e.w()).collect();
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        for t in [1usize, 4, 11, MAX_TOKENS] {
            let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
            // sparse routing: some tokens skip some experts
            let w: Vec<f32> = (0..ew.len() * t)
                .map(|i| if i % 3 == 1 { 0.0 } else { 0.1 + rng.f32() })
                .collect();
            let mut want = vec![0.5f32; t * DIM];
            for (e, ex) in ew.iter().enumerate() {
                for j in 0..t {
                    let wt = w[e * t + j];
                    if wt != 0.0 {
                        expert_forward(
                            ex,
                            DIM,
                            &x[j * DIM..(j + 1) * DIM],
                            1,
                            &[wt],
                            &mut want[j * DIM..(j + 1) * DIM],
                        );
                    }
                }
            }
            for _ in 0..3 {
                let mut got = vec![0.5f32; t * DIM];
                moe.forward(&ew, DIM, &x, t, &w, &mut got);
                let err = rel(&got, &want);
                assert!(err < 1e-5, "T {t}: pooled vs single {err}");
            }
        }
    }

    /// `forward_ranked`: each row's down sum is in its own router-rank order, bit-identical to one-token calls even when
    /// the shared expert set order (first occurrence over rows) disagrees with a row's rank order.
    #[test]
    fn ranked_forward_matches_single_token_bits() {
        let mut rng = Rng(0x19_5a17_c0de);
        let all = experts(&mut rng);
        let exs = &all[..3];
        let mut moe = CpuMoe::new(Pool::new(&[0, 1], Duration::from_millis(1)));
        let t = 4usize;
        let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
        // token 0 ranks [0, 1, 2]; token 1 ranks [2, 1, 0] (its rank order is not the shared set's [0, 1, 2]);
        // tokens 2 and 3 route to subsets in their own orders
        let sel: Vec<i32> = vec![0, 1, 2, 2, 1, 0, 1, 2, 0, 2, 0, 1];
        let wts: Vec<f32> = (0..t * 3).map(|i| 0.1 + 0.03 * i as f32).collect();
        let (set, _) = crate::handoff::split_picks(&sel, &wts, t, 3, 3, None, |_| true);
        assert_eq!(set.ids, vec![0, 1, 2], "first-occurrence set order");
        let mut want = vec![0f32; t * DIM];
        for tok in 0..t {
            let mut row: Vec<(u8, usize)> = (0..set.ids.len()).filter_map(|i| {
                let r = set.rank[i * t + tok];
                (r != 255).then_some((r, i))
            }).collect();
            row.sort();
            let order: Vec<usize> = row.iter().map(|&(_, i)| i).collect();
            let ex_t: Vec<ExpertW> = order.iter().map(|&i| exs[set.ids[i]].w()).collect();
            let w_t: Vec<f32> = order.iter().map(|&i| set.w[i * t + tok]).collect();
            moe.forward(&ex_t, DIM, &x[tok * DIM..(tok + 1) * DIM], 1, &w_t, &mut want[tok * DIM..(tok + 1) * DIM]);
        }
        let ew: Vec<ExpertW> = set.ids.iter().map(|&e| exs[e].w()).collect();
        let mut got = vec![0f32; t * DIM];
        moe.forward_ranked(&ew, DIM, &x, t, &set.w, Some(&set.rank), &mut got);
        for tok in 0..t {
            let r = tok * DIM..(tok + 1) * DIM;
            assert!(got[r.clone()].iter().zip(&want[r]).all(|(a, b)| a.to_bits() == b.to_bits()), "token {tok}: ranked sum differs from its one-token call");
        }
    }

    /// Wave 19S `rank` through Wave 19A's `forward_sets`: each row's down sums follow its own router-rank order in both
    /// sets (including an expert both sets share on disjoint tokens), bit-identical to one-token `forward` calls, with
    /// the classic schedule and with the `midflag` split schedule.
    #[test]
    fn forward_sets_ranked_matches_single_token_bits() {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        static MID_CALLS: AtomicU32 = AtomicU32::new(0);
        fn mid_now() -> u64 {
            MID_CALLS.fetch_add(1, Relaxed);
            0x19a5_0002
        }
        let mut rng = Rng(0x19_5e75_4a11);
        let exs = experts(&mut rng);
        let mut moe = CpuMoe::new(Pool::new(&[0, 1], Duration::from_millis(1)));
        let t = 4usize;
        let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
        // set a ids [0, 1, 2]; set b ids [2, 3] (expert 2 is in both sets: set a's tokens 0,1, set b's tokens 2,3)
        let (ida, idb) = (vec![0usize, 1, 2], vec![2usize, 3]);
        let mut ra = vec![255u8; ida.len() * t];
        let mut wa = vec![0f32; ida.len() * t];
        // token 0: rank order [2, 0, 1]; token 1: [1, 2, 0]; token 2: [0, 1]; token 3: none in set a
        for (tok, row) in [(0usize, &[2usize, 0, 1][..]), (1, &[1, 2, 0][..]), (2, &[0, 1][..])] {
            for (rank, &i) in row.iter().enumerate() {
                ra[i * t + tok] = rank as u8;
                wa[i * t + tok] = 0.1 + 0.02 * (i * 4 + tok) as f32;
            }
        }
        let mut rb = vec![255u8; idb.len() * t];
        let mut wb = vec![0f32; idb.len() * t];
        // token 0: none in set b; token 1: only expert 3; token 2: [3, 2] (expert 2 at rank 1); token 3: [2, 3]
        for (tok, row) in [(1usize, &[1usize][..]), (2, &[1, 0][..]), (3, &[0, 1][..])] {
            for (rank, &i) in row.iter().enumerate() {
                rb[i * t + tok] = rank as u8;
                wb[i * t + tok] = 0.15 + 0.02 * (i * 4 + tok) as f32;
            }
        }
        let (mut want_a, mut want_b) = (vec![0f32; t * DIM], vec![0f32; t * DIM]);
        for tok in 0..t {
            for set in 0..2 {
                let (ids, w, r, want): (&[usize], &[f32], &[u8], &mut Vec<f32>) =
                    if set == 0 { (&ida, &wa, &ra, &mut want_a) } else { (&idb, &wb, &rb, &mut want_b) };
                let mut row: Vec<(u8, usize)> = (0..ids.len()).filter_map(|i| (r[i * t + tok] != 255).then_some((r[i * t + tok], i))).collect();
                row.sort();
                let ex_t: Vec<ExpertW> = row.iter().map(|&(_, i)| exs[ids[i]].w()).collect();
                let w_t: Vec<f32> = row.iter().map(|&(_, i)| w[i * t + tok]).collect();
                if !ex_t.is_empty() {
                    moe.forward(&ex_t, DIM, &x[tok * DIM..(tok + 1) * DIM], 1, &w_t, &mut want[tok * DIM..(tok + 1) * DIM]);
                }
            }
        }
        let exa: Vec<ExpertW> = ida.iter().map(|&e| exs[e].w()).collect();
        let exb: Vec<ExpertW> = idb.iter().map(|&e| exs[e].w()).collect();
        for mid_on in [false, true] {
            let (mut ma, mut mb) = (vec![0f32; t * DIM], vec![0f32; t * DIM]);
            let flag = AtomicU32::new(0);
            let mut stamp = 0u64;
            let sig = MidSignal::new(&flag, &mut stamp as *mut u64, 5, mid_now);
            let nu = moe.forward_sets_ranked(DIM, &x, t, &exa, &ida, &wa, Some(&ra), &mut ma, &exb, &idb, &wb, Some(&rb), &mut mb, if mid_on { Some(sig) } else { None });
            assert_eq!(nu, 4, "union: ids 0, 1, 2, 3");
            if mid_on {
                assert_eq!((flag.load(Relaxed), stamp), (5, 0x19a5_0002));
            }
            for i in 0..t * DIM {
                assert_eq!(want_a[i].to_bits(), ma[i].to_bits(), "set a mid {mid_on} i {i}: {} vs {}", want_a[i], ma[i]);
                assert_eq!(want_b[i].to_bits(), mb[i].to_bits(), "set b mid {mid_on} i {i}: {} vs {}", want_b[i], mb[i]);
            }
        }
    }

    /// Wave 18A `merge1` / Wave 19A `midflag`: `forward_sets` of an immediate and a deferred expert set is bit-identical
    /// to two `forward` calls (disjoint token sets, sets sharing experts on disjoint tokens, and a token routed to the same
    /// expert in both sets), for single and batched token counts, with the classic schedule and with the midflag split
    /// schedule, whose ready signal fires once and writes its stamp and flag; an empty immediate set still raises it.
    #[test]
    fn forward_sets_matches_two_forwards() {
        use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
        static MID_CALLS: AtomicU32 = AtomicU32::new(0);
        fn mid_now() -> u64 {
            MID_CALLS.fetch_add(1, Relaxed);
            0x19a5_0001
        }
        let mut rng = Rng(0x18a_5e75);
        let exs = experts(&mut rng);
        let ew: Vec<ExpertW> = exs.iter().map(|e| e.w()).collect();
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        let (ida, idb) = (vec![0usize, 1, 2, 3, 7], vec![1usize, 2, 4, 7, 5]);
        for t in [1usize, 2, 5, 11] {
            let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
            for pat in 0..3 {
                let mk = |ids: &[usize], salt: usize| -> Vec<f32> {
                    (0..ids.len() * t)
                        .map(|i| {
                            let (e, j) = (i / t, i % t);
                            // pat 0: disjoint tokens; pat 1: experts in both sets share disjoint tokens; pat 2: token 0
                            // routes to expert 1 in both sets (a conflict: not fused, read twice)
                            let on = match pat {
                                0 => (j + e + salt) % 2 == 0,
                                1 => (j % 2) == salt,
                                _ => (ids[e] == 1 && j <= 1) || (ids[e] != 1 && j != 0),
                            };
                            if on && (ids[e] != 0 || salt == 0) {
                                0.1 + 0.01 * ((i + salt) % 7) as f32
                            } else {
                                0.0
                            }
                        })
                        .collect()
                };
                let (wa, wb) = (mk(&ida, 0), mk(&idb, 1));
                // expert 1 and 7 in both sets: keep a token in both only in pattern 2
                let (exa, exb): (Vec<ExpertW>, Vec<ExpertW>) = (ida.iter().map(|&i| ew[i]).collect(), idb.iter().map(|&i| ew[i]).collect());
                let (mut za, mut zb) = (vec![0.25f32; t * DIM], vec![-0.5f32; t * DIM]);
                moe.forward(&exa, DIM, &x, t, &wa, &mut za);
                moe.forward(&exb, DIM, &x, t, &wb, &mut zb);
                for mid_on in [false, true] {
                    let (mut ma, mut mb) = (vec![0.25f32; t * DIM], vec![-0.5f32; t * DIM]);
                    let flag = AtomicU32::new(0);
                    let mut stamp = 0u64;
                    let sig = MidSignal::new(&flag, &mut stamp as *mut u64, 7, mid_now);
                    let before = MID_CALLS.load(Relaxed);
                    let nu = moe.forward_sets(DIM, &x, t, &exa, &ida, &wa, &mut ma, &exb, &idb, &wb, &mut mb, if mid_on { Some(sig) } else { None });
                    assert!(nu <= ida.len() + idb.len());
                    if mid_on {
                        assert_eq!(flag.load(Relaxed), 7, "midflag not raised, t {t} pat {pat}");
                        assert_eq!(stamp, 0x19a5_0001, "midflag stamp, t {t} pat {pat}");
                        assert_eq!(MID_CALLS.load(Relaxed) - before, 1, "midflag raised more than once, t {t} pat {pat}");
                    } else {
                        assert_eq!(flag.load(Relaxed), 0, "stamp written without mid");
                        assert_eq!(MID_CALLS.load(Relaxed) - before, 0);
                    }
                    for i in 0..t * DIM {
                        assert_eq!(za[i].to_bits(), ma[i].to_bits(), "set a, t {t} pat {pat} mid {mid_on} i {i}: {} vs {}", za[i], ma[i]);
                        assert_eq!(zb[i].to_bits(), mb[i].to_bits(), "set b, t {t} pat {pat} mid {mid_on} i {i}: {} vs {}", zb[i], mb[i]);
                    }
                }
            }
        }
        // empty immediate set: the deferred set alone still raises the midflag (early: the immediate buffer stays as prefilled)
        let t = 3usize;
        let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
        let idb = vec![2usize, 4, 5];
        let exb: Vec<ExpertW> = idb.iter().map(|&i| ew[i]).collect();
        let wb: Vec<f32> = (0..idb.len() * t).map(|i| if i % 3 == 1 { 0.0 } else { 0.1 + 0.01 * (i % 5) as f32 }).collect();
        let (mut za, mut zb) = (vec![0.25f32; t * DIM], vec![-0.5f32; t * DIM]);
        moe.forward(&exb, DIM, &x, t, &wb, &mut zb);
        let (mut ma, mut mb) = (vec![0.25f32; t * DIM], vec![-0.5f32; t * DIM]);
        let flag = AtomicU32::new(0);
        let mut stamp = 0u64;
        let sig = MidSignal::new(&flag, &mut stamp as *mut u64, 9, mid_now);
        let before = MID_CALLS.load(Relaxed);
        moe.forward_sets(DIM, &x, t, &[], &[], &[], &mut ma, &exb, &idb, &wb, &mut mb, Some(sig));
        assert!(ma.iter().zip(&za).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(mb.iter().zip(&zb).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(flag.load(Relaxed), 9);
        assert_eq!(stamp, 0x19a5_0001);
        assert_eq!(MID_CALLS.load(Relaxed) - before, 1);
    }

    /// A batched decode step's call (up to `MAX_TOKENS` rows, which `dot_rows_sel` runs in tiles of `qdot::MAX_T` per expert):
    /// row j is bit-identical to token j alone, with an expert every token picked (4 tiles at 32 rows), experts a few
    /// tokens picked, and tile edges at 8, 9, 16 and 17 rows.
    #[test]
    fn batch_rows_are_bit_identical_to_single_token_calls() {
        let mut rng = Rng(11);
        let exs = experts(&mut rng);
        let ew: Vec<ExpertW> = exs.iter().map(|e| e.w()).collect();
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        for t in [8usize, 9, 16, 17, MAX_TOKENS] {
            let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
            // expert 0: every token; expert e > 0: the tokens j with (j + e) % 3 == 0, a third of them
            let w: Vec<f32> = (0..ew.len() * t)
                .map(|i| {
                    let (e, j) = (i / t, i % t);
                    if e == 0 || (j + e) % 3 == 0 { 0.1 + rng.f32() } else { 0.0 }
                })
                .collect();
            let mut got = vec![0f32; t * DIM];
            moe.forward(&ew, DIM, &x, t, &w, &mut got);
            for j in 0..t {
                let wj: Vec<f32> = (0..ew.len()).map(|e| w[e * t + j]).collect();
                let mut one = vec![0f32; DIM];
                moe.forward(&ew, DIM, &x[j * DIM..(j + 1) * DIM], 1, &wj, &mut one);
                assert!(one.iter().zip(&got[j * DIM..(j + 1) * DIM]).all(|(a, b)| a.to_bits() == b.to_bits()), "t {t}: row {j} differs from its one-token call");
            }
        }
    }

    /// `unit_rows`: the fixed `RU` / `RD` where a phase already has `rounds` units per worker (18 workers, 6 experts, dim 5120:
    /// what runs today), halved on 36 workers, never below the floors, and always a size the call's shapes divide into.
    #[test]
    fn unit_rows_cuts_each_phase_to_the_rounds_asked() {
        assert_eq!(unit_rows(6, 2304, 5120, 18, 8), (RU, RD));
        assert_eq!(unit_rows(6, 2304, 5120, 36, 8), (32, 16));
        assert_eq!(unit_rows(1, 2304, 5120, 36, 8), (RU_MIN, 16));
        assert_eq!(unit_rows(1, 2304, 5120, 6, 8), (32, RD));
        assert_eq!(unit_rows(12, 768, 5120, 1, 8), (RU, RD));
        assert_eq!(unit_rows(1, 256, 256, 64, 64), (RU_MIN, RD_MIN));
        for (ne, inter, dim, th, rounds) in [(1, 768, 5120, 6, 32), (12, 768, 5120, 6, 64), (6, 2304, 5120, 40, 8), (3, 1024, 2048, 17, 5)] {
            let (ru, rd) = unit_rows(ne, inter, dim, th, rounds);
            assert!(ru % 2 == 0 && QK % ru == 0 && inter % ru == 0 && (RU_MIN..=RU).contains(&ru), "{ru} gate/up rows for inter {inter}");
            assert!(rd % 2 == 0 && dim % rd == 0 && (RD_MIN..=RD).contains(&rd), "{rd} down rows for dim {dim}");
        }
    }

    /// `DSX_WAVE17=cpu` cuts each phase to `UNIT_ROUNDS_W17` units per worker: the fine units (gate/up 16 rows, down 8 rows)
    /// at 18..37 workers (the Xeon's pool with and without SMT, with and without the joining caller) and 1..12 experts,
    /// while the default (`UNIT_ROUNDS`) stays the d8e921f sizes. The units change no bit (`w10_units_are_bit_identical_to_the_fixed_ones`).
    #[test]
    fn wave17_cpu_rounds_are_the_finer_units() {
        assert_eq!(UNIT_ROUNDS_W17, 32);
        for th in [18usize, 19, 36, 37] {
            for ne in [1usize, 2, 3, 6, 12] {
                let (ru, rd) = unit_rows(ne, 2304, 5120, th, UNIT_ROUNDS_W17);
                assert!(ru == RU_MIN || (ru == 32 && ne == 12 && th < 36), "ne {ne} th {th}: gate/up unit {ru}");
                assert_eq!(rd, RD_MIN, "ne {ne} th {th}: down unit {rd}");
            }
        }
        assert_eq!(unit_rows(6, 2304, 5120, 18, UNIT_ROUNDS), (RU, RD));
        assert_eq!(unit_rows(6, 2304, 5120, 36, UNIT_ROUNDS), (32, 16));
    }

    /// `DSX_CPU_W10`'s finer work units change no bit: one call with the fixed units against the same call with each phase cut to
    /// 32 and to 64 units per worker (32 / 16 and 16 / 8 rows on 6 workers), over every expert type, sparse routing and
    /// token counts either side of the tile of 8.
    #[test]
    fn w10_units_are_bit_identical_to_the_fixed_ones() {
        let mut rng = Rng(0x10b);
        let exs = experts(&mut rng);
        let ew: Vec<ExpertW> = exs.iter().map(|e| e.w()).collect();
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        for t in [1usize, 3, 9, MAX_TOKENS] {
            let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
            let w: Vec<f32> = (0..ew.len() * t).map(|i| if i % 3 == 1 { 0.0 } else { 0.1 + rng.f32() }).collect();
            let mut run = |rounds: usize| {
                moe.w10_rounds = rounds;
                let mut out = vec![0.5f32; t * DIM];
                moe.forward(&ew, DIM, &x, t, &w, &mut out);
                out
            };
            let want = run(0);
            for rounds in [32usize, 64] {
                let got = run(rounds);
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "t {t}, {rounds} units per worker: output differs from the fixed units");
            }
        }
    }

    /// The 2-bit shadow of IQ1_S matrices (`iq1s_shadow`) changes no bit: experts the shadow was built from against copies of
    /// the same bytes it does not know, through the pool, for token counts 1..32 (tiles beyond 8), sparse routing, and a call
    /// that mixes experts with gate+up shadowed, only down shadowed, all three, one IQ1_S expert left out of the shadow, and
    /// one with no IQ1_S matrix at all.
    #[test]
    fn iq1s_shadow_is_bit_identical_to_the_raw_experts() {
        use super::super::iq1s_shadow::{Iq1sShadow, Src, active, install};
        use GType::*;
        let mut rng = Rng(0x5ad0_7357);
        let types = [(Iq1S, Q2K), (Iq2Xxs, Iq1S), (Iq1S, Iq1S), (Q2_0, Q3K), (Iq1S, Iq1S)];
        let plain: Vec<Ex> = types
            .iter()
            .map(|&(gu, dn)| Ex { gu, dn, gate: rand_rows(gu, INTER, DIM, &mut rng), up: rand_rows(gu, INTER, DIM, &mut rng), down: rand_rows(dn, DIM, INTER, &mut rng) })
            .collect();
        let leak = |v: &Vec<u8>| -> &'static [u8] { Box::leak(v.clone().into_boxed_slice()) };
        let srcs: Vec<Src> = plain.iter().map(|e| Src { gu: e.gu, dn: e.dn, w: [leak(&e.gate), leak(&e.up), leak(&e.down)] }).collect();
        let known = &srcs[..4]; // the last IQ1_S expert stays out of the shadow
        install(Iq1sShadow::build(known, usize::MAX).unwrap());
        let sh = active().unwrap();
        let shadowed: Vec<ExpertW> = srcs.iter().map(|s| ExpertW { gu: s.gu, gate: s.w[0], up: s.w[1], dn: s.dn, down: s.w[2] }).collect();
        let found: Vec<[bool; 3]> = shadowed.iter().map(|e| sh.get(e.gate, e.up, e.down).map_or([false; 3], |g| g.map(|m| m.is_some()))).collect();
        assert_eq!(found, [[true, true, false], [false, false, true], [true, true, true], [false; 3], [false; 3]]);
        let raw: Vec<ExpertW> = plain.iter().map(|e| e.w()).collect();
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3], Duration::from_millis(1)));
        for t in [1usize, 2, 7, 8, 9, 17, MAX_TOKENS] {
            let x: Vec<f32> = (0..t * DIM).map(|_| rng.normal()).collect();
            let w: Vec<f32> = (0..raw.len() * t).map(|i| if i % 3 == 1 { 0.0 } else { 0.1 + rng.f32() }).collect();
            let (mut a, mut b) = (vec![0f32; t * DIM], vec![0f32; t * DIM]);
            moe.forward(&raw, DIM, &x, t, &w, &mut a);
            moe.forward(&shadowed, DIM, &x, t, &w, &mut b);
            for i in 0..a.len() {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "t {t} i {i}: {} vs {}", a[i], b[i]);
            }
            // DSX_CPU_W10's finer units on the shadowed experts (the r2 kernel's slices): the same bits again
            moe.w10_rounds = 64;
            let mut c = vec![0f32; t * DIM];
            moe.forward(&shadowed, DIM, &x, t, &w, &mut c);
            moe.w10_rounds = 0;
            for i in 0..a.len() {
                assert_eq!(a[i].to_bits(), c[i].to_bits(), "t {t} i {i}, W10 units: {} vs {}", a[i], c[i]);
            }
        }
    }

    /// T16 experts on the pool against core's f32 reference (t16::forward), sparse routing, several token counts
    #[test]
    fn t16_pooled_matches_reference() {
        use crate::t16;
        let (dim, inter) = (1024usize, 512usize);
        let mut seed = 0x1357_9bdf_2468_ace0u64;
        let mut r = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut mat = |ty: GType, k: usize, n: usize| -> Vec<u8> {
            let k2 = t16::k2(ty).unwrap();
            let tb = t16::trellis_bytes(k2, k, n);
            let mut m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| r() as u8).collect();
            for c in m[tb..].chunks_exact_mut(2) {
                let v = 0.02 * (0.5 + (r() % 1000) as f32 / 1000.0) * if r() % 2 == 0 { 1.0 } else { -1.0 };
                c.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            m
        };
        let (gu, dn) = (GType::T16K15, GType::T16K25);
        let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..4).map(|_| (mat(gu, dim, inter), mat(gu, dim, inter), mat(dn, inter, dim))).collect();
        let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m.0, up: &m.1, dn, down: &m.2 }).collect();
        assert_eq!(ew[0].inter(dim), inter);
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        let mut seed2 = 7u64;
        let mut f = || {
            seed2 = seed2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed2 >> 33) % 2001) as f32 / 1000.0 - 1.0
        };
        for t in [1usize, 3] {
            let x: Vec<f32> = (0..t * dim).map(|_| f()).collect();
            let w: Vec<f32> = (0..ew.len() * t).map(|i| if i % 3 == 1 { 0.0 } else { 0.2 + 0.1 * (i % 5) as f32 }).collect();
            // outputs are ~1e-7 here: start from 0, an offset would drown them in f32 rounding
            let mut want = vec![0f32; t * dim];
            for (e, m) in mats.iter().enumerate() {
                for j in 0..t {
                    let wt = w[e * t + j];
                    if wt == 0.0 {
                        continue;
                    }
                    let xr = &x[j * dim..(j + 1) * dim];
                    let (g, u) = (t16::forward(&m.0, gu, dim, inter, xr), t16::forward(&m.1, gu, dim, inter, xr));
                    let h: Vec<f32> = g.iter().zip(&u).map(|(&g, &u)| swiglu(g, u, wt)).collect();
                    let y = t16::forward(&m.2, dn, inter, dim, &h);
                    for (o, v) in want[j * dim..].iter_mut().zip(&y) {
                        *o += v;
                    }
                }
            }
            let mut got = vec![0f32; t * dim];
            moe.forward(&ew, dim, &x, t, &w, &mut got);
            let err = rel(&got, &want);
            println!("T16 pooled T {t}: rel err {err:.2e} (int8 activations)");
            assert!(err < 0.03, "T {t}: T16 pooled vs reference {err}");
        }
    }

    #[test]
    fn t16_window_matches_single_tokens() {
        use crate::t16;
        let (dim, inter) = (1024usize, 512usize);
        let mut seed = 0x1357_9bdf_2468_ace0u64;
        let mut r = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut mat = |ty: GType, k: usize, n: usize| -> Vec<u8> {
            let k2 = t16::k2(ty).unwrap();
            let tb = t16::trellis_bytes(k2, k, n);
            let mut m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| r() as u8).collect();
            for c in m[tb..].chunks_exact_mut(2) {
                let v = 0.02 * (0.5 + (r() % 1000) as f32 / 1000.0) * if r() % 2 == 0 { 1.0 } else { -1.0 };
                c.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            m
        };
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        let mut seed2 = 7u64;
        let mut f = || {
            seed2 = seed2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed2 >> 33) % 2001) as f32 / 1000.0 - 1.0
        };
        // a window of t tokens (experts with 1..=t of them, so every chunk size of gemv_multi) equals t one-token calls
        for (t, gu, dn) in [(16usize, GType::T16K15, GType::T16K25), (7, GType::T16K2, GType::T16K2), (5, GType::T16K25, GType::T16K15)] {
            let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..4).map(|_| (mat(gu, dim, inter), mat(gu, dim, inter), mat(dn, inter, dim))).collect();
            let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m.0, up: &m.1, dn, down: &m.2 }).collect();
            let x: Vec<f32> = (0..t * dim).map(|_| f()).collect();
            // expert e takes every (e + 1)-th token from token e % 2: 16, 8, 6 and 4 tokens at t = 16
            let w: Vec<f32> = (0..ew.len() * t).map(|i| {
                let (e, j) = (i / t, i % t);
                if j >= e % 2 && (j - e % 2) % (e + 1) == 0 { 0.2 + 0.1 * (i % 5) as f32 } else { 0.0 }
            }).collect();
            let mut got = vec![0f32; t * dim];
            moe.forward(&ew, dim, &x, t, &w, &mut got);
            for j in 0..t {
                let wj: Vec<f32> = (0..ew.len()).map(|e| w[e * t + j]).collect();
                let mut one = vec![0f32; dim];
                moe.forward(&ew, dim, &x[j * dim..(j + 1) * dim], 1, &wj, &mut one);
                assert!(one.iter().zip(&got[j * dim..(j + 1) * dim]).all(|(a, b)| a.to_bits() == b.to_bits()), "t {t} {gu:?}/{dn:?}: token {j} differs from its one-token call");
            }
        }
    }

    #[test]
    fn t16_schedules_match() {
        use crate::t16;
        let (dim, inter) = (1024usize, 512usize);
        let mut seed = 0x1357_9bdf_2468_ace0u64;
        let mut r = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut mat = |ty: GType, k: usize, n: usize| -> Vec<u8> {
            let k2 = t16::k2(ty).unwrap();
            let tb = t16::trellis_bytes(k2, k, n);
            let mut m: Vec<u8> = (0..t16::matrix_bytes(ty, k, n)).map(|_| r() as u8).collect();
            for c in m[tb..].chunks_exact_mut(2) {
                let v = 0.02 * (0.5 + (r() % 1000) as f32 / 1000.0) * if r() % 2 == 0 { 1.0 } else { -1.0 };
                c.copy_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            m
        };
        let mut moe = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        let mut seed2 = 7u64;
        let mut f = || {
            seed2 = seed2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed2 >> 33) % 2001) as f32 / 1000.0 - 1.0
        };
        // every schedule gives the barrier schedule's outputs bit for bit (1-6 experts of 1 token, and windows)
        let mut base = CpuMoe::new(Pool::new(&[0, 1, 2, 3, 4, 5], Duration::from_millis(1)));
        base.t16_sched = T16Sched::BARRIER;
        for (t, ne, gu, dn) in [(1usize, 1usize, GType::T16K15, GType::T16K2), (1, 3, GType::T16K2, GType::T16K25), (1, 6, GType::T16K15, GType::T16K25), (5, 4, GType::T16K25, GType::T16K15)] {
            let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..ne).map(|_| (mat(gu, dim, inter), mat(gu, dim, inter), mat(dn, inter, dim))).collect();
            let ew: Vec<ExpertW> = mats.iter().map(|m| ExpertW { gu, gate: &m.0, up: &m.1, dn, down: &m.2 }).collect();
            let x: Vec<f32> = (0..t * dim).map(|_| f()).collect();
            let w: Vec<f32> = (0..ne * t).map(|i| if i % 4 == 3 && t > 1 { 0.0 } else { 0.2 + 0.1 * (i % 5) as f32 }).collect();
            let mut want = vec![0f32; t * dim];
            base.forward(&ew, dim, &x, t, &w, &mut want);
            for sched in [T16Sched { tper: 2, tw: 1, pipe: true }, T16Sched { tper: 1, tw: 2, pipe: false }, T16Sched { tper: 0, tw: 1, pipe: true }, T16Sched { tper: 3, tw: 1, pipe: true }] {
                moe.t16_sched = sched;
                let mut got = vec![0f32; t * dim];
                moe.forward(&ew, dim, &x, t, &w, &mut got);
                assert!(got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "{sched:?}, t {t} ne {ne}: differs from the barrier schedule");
            }
        }
    }
}
