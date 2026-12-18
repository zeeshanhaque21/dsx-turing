//! Planning for dual-GPU PCIe expert streaming (`pcie_offload.rs`): the configuration, which of a handoff's CPU experts to
//! stream through a GPU instead, how a streamed expert's picks are renamed for the repacked kernels, and the layout of a
//! lane's host mailbox. Pure arithmetic over slices (std only, no CUDA calls), so the tests below run anywhere.
//!
//! The idea. During a batched decode step the Broadwell pool reads the RAM-resident experts of every layer, DRAM-bound
//! (about 26 GB/s), while both GPUs sit mostly idle with a PCIe link each that moves 11 GB/s from the same pinned arena
//! without slowing the pool (measured: 25.9 GB/s alone, 25.4 + 11.0 + 11.0 with both links streaming). So a share of each
//! layer's CPU experts is streamed through a GPU and computed there, in parallel with the CPU doing the rest.

pub const ENV_MODE: &str = "DSX_PCIE_OFFLOAD";
pub const ENV_FRAC: &str = "DSX_PCIE_FRAC";
pub const ENV_MIN_EXPERTS: &str = "DSX_PCIE_MIN_EXPERTS";
pub const ENV_MIN_TOKENS: &str = "DSX_PCIE_MIN_TOKENS";
pub const ENV_MAX_PER_GPU: &str = "DSX_PCIE_MAX_PER_GPU";

/// share of a layer's CPU experts streamed when one GPU does it. The lane moves an expert in about twice the time the pool
/// reads it (measured 7.3-7.5 GB/s end to end against 11.7 GB/s for the link alone), so a third overshoots: on hardware 0.30
/// lost 4 to 35% against streaming off, and 0.15 was the one share that won (+15% at B=8, +7.5% at B=32 on Maya-XS)
pub const DEFAULT_FRAC_GPU1: f32 = 0.15;
/// ... and two links at about 45%
pub const DEFAULT_FRAC_BOTH: f32 = 0.45;
/// fewer CPU experts than this in a layer (or half of it) are left alone: the handoff costs more than it saves
pub const DEFAULT_MIN_EXPERTS: usize = 3;
/// a single-token step stays on the CPU: one token reads few experts per layer, and its latency is what B=1 users see
pub const DEFAULT_MIN_TOKENS: usize = 2;
/// most experts one GPU streams for one layer (bounds the mailbox's pick staging; at 11 GB/s it is already ~7 ms of copies)
pub const DEFAULT_MAX_PER_GPU: usize = 12;

/// staging slots a lane's DMA writes raw GGUF bytes into, and repacked slots the kernels read: two of each keep the copy
/// engine busy back to back (repacking an expert takes about a ninth of copying it)
pub const RAW_SLOTS: usize = 2;
pub const STORE_SLOTS: usize = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// no allocation, no thread, no change to the CPU worker
    Off,
    /// the first aux GPU streams
    Gpu1,
    /// the first aux GPU and the main GPU stream
    Both,
}

impl Mode {
    /// streaming GPUs (lanes)
    pub fn lanes(self) -> usize {
        match self {
            Mode::Off => 0,
            Mode::Gpu1 => 1,
            Mode::Both => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub mode: Mode,
    pub frac: f32,
    pub min_experts: usize,
    pub min_tokens: usize,
    pub max_per_gpu: usize,
}

impl Config {
    /// From the raw values of `DSX_PCIE_OFFLOAD`, `DSX_PCIE_FRAC`, `DSX_PCIE_MIN_EXPERTS`, `DSX_PCIE_MIN_TOKENS` and
    /// `DSX_PCIE_MAX_PER_GPU` (None or empty = default). A malformed value is an error, not a silent default.
    pub fn parse(mode: Option<&str>, frac: Option<&str>, min_experts: Option<&str>, min_tokens: Option<&str>, max_per_gpu: Option<&str>) -> Result<Config, String> {
        fn set(v: Option<&str>) -> Option<&str> {
            v.map(str::trim).filter(|s| !s.is_empty())
        }
        let mode = match set(mode) {
            None => Mode::Gpu1,
            Some("0") | Some("off") => Mode::Off,
            Some("gpu1") | Some("1") => Mode::Gpu1,
            Some("both") | Some("2") => Mode::Both,
            Some(v) => return Err(format!("{ENV_MODE}={v:?}: expected 0, gpu1 or both")),
        };
        if mode == Mode::Off {
            // off: the other knobs are not read, so a stale or malformed one cannot stop an engine that does not use them
            return Ok(Config { mode, frac: DEFAULT_FRAC_GPU1, min_experts: DEFAULT_MIN_EXPERTS, min_tokens: DEFAULT_MIN_TOKENS, max_per_gpu: DEFAULT_MAX_PER_GPU });
        }
        let num =|name: &str, v: Option<&str>, default: usize, min: usize| -> Result<usize, String> {
            match set(v) {
                None => Ok(default),
                Some(s) => match s.parse::<usize>() {
                    Ok(n) if n >= min => Ok(n),
                    _ => Err(format!("{name}={s:?}: expected a whole number of at least {min}")),
                },
            }
        };
        let frac = match set(frac) {
            None => {
                if mode == Mode::Both {
                    DEFAULT_FRAC_BOTH
                } else {
                    DEFAULT_FRAC_GPU1
                }
            }
            Some(s) => match s.parse::<f32>() {
                Ok(f) if f > 0.0 && f <= 1.0 => f,
                _ => return Err(format!("{ENV_FRAC}={s:?}: expected a share above 0 and at most 1")),
            },
        };
        Ok(Config {
            mode,
            frac,
            min_experts: num(ENV_MIN_EXPERTS, min_experts, DEFAULT_MIN_EXPERTS, 1)?,
            min_tokens: num(ENV_MIN_TOKENS, min_tokens, DEFAULT_MIN_TOKENS, 1)?,
            max_per_gpu: num(ENV_MAX_PER_GPU, max_per_gpu, DEFAULT_MAX_PER_GPU, 1)?,
        })
    }

    pub fn from_env() -> Result<Config, String> {
        let get = |n: &str| std::env::var(n).ok();
        Config::parse(get(ENV_MODE).as_deref(), get(ENV_FRAC).as_deref(), get(ENV_MIN_EXPERTS).as_deref(), get(ENV_MIN_TOKENS).as_deref(), get(ENV_MAX_PER_GPU).as_deref())
    }

    pub fn active(&self) -> bool {
        self.mode != Mode::Off
    }
}

/// Which entries of one expert set (`n` experts, `w` = [expert][token] routing weights) go where.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Split {
    /// entries the CPU keeps, in the set's order
    pub keep: Vec<usize>,
    /// entries each lane streams, heaviest first (the order its DMA runs in)
    pub gpu: [Vec<usize>; 2],
}

/// Choose the entries of a set to stream. `ok[i]`: entry `i` can be streamed (its bytes are in the pinned arena and its
/// types match the lane's store). Nothing is chosen unless the set has `min_experts` entries and the step `min_tokens`
/// tokens. The target is `frac` of the whole set (rounded), taken from the entries routed to the most tokens: a streamed
/// expert costs the same PCIe time whatever its token count, a CPU one costs more, so the heavy ones gain most from leaving.
/// Ties go to the earlier entry, so the choice is a pure function of the picks. Lanes alternate down the ranking (lane 0
/// first), and a lane at `max_per_gpu` hands its turn to the other.
pub fn split_set(cfg: &Config, nt: usize, w: &[f32], ok: &[bool]) -> Split {
    let n = ok.len();
    debug_assert_eq!(w.len(), n * nt);
    let mut sp = Split { keep: (0..n).collect(), gpu: Default::default() };
    let lanes = cfg.mode.lanes();
    if lanes == 0 || nt < cfg.min_tokens || n < cfg.min_experts {
        return sp;
    }
    let target = ((cfg.frac * n as f32).round() as usize).min(n);
    let mut cand: Vec<(usize, usize)> = (0..n).filter(|&i| ok[i]).map(|i| (w[i * nt..(i + 1) * nt].iter().filter(|&&x| x != 0.0).count(), i)).collect();
    cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut taken = vec![false; n];
    for (rank, &(_, i)) in cand.iter().take(target).enumerate() {
        if let Some(g) = (0..lanes).map(|o| (rank + o) % lanes).find(|&g| sp.gpu[g].len() < cfg.max_per_gpu) {
            sp.gpu[g].push(i);
            taken[i] = true;
        }
    }
    sp.keep = (0..n).filter(|&i| !taken[i]).collect();
    sp
}

/// The set's entries `rows` as ids and [entry][token] weights.
pub fn take_rows(ids: &[usize], w: &[f32], nt: usize, rows: &[usize]) -> (Vec<usize>, Vec<f32>) {
    let mut oi = Vec::with_capacity(rows.len());
    let mut ow = Vec::with_capacity(rows.len() * nt);
    for &i in rows {
        oi.push(ids[i]);
        ow.extend_from_slice(&w[i * nt..(i + 1) * nt]);
    }
    (oi, ow)
}

/// The picks array a streamed expert runs on: `out` ([nt][top_k], like `sel`) holds `slot` at every pick of `expert` that
/// this half of the handoff owns and -1 (a dropped slot, which the kernels skip while still counting it) everywhere else.
/// The repacked kernels read the expert from table entry `slot` of the layer, which the lane points at the DMA'd copy, and
/// the weight of pick (t, j) from the unchanged `wts[t * top_k + j]`.
///
/// A handoff has two halves under DSX_DEFER=R: picks ranked below R (`late` = false) are added now, the others one layer
/// late (`late` = true); without DEFER every pick is in the first half. An expert can have picks in both halves (different
/// tokens ranked it differently), and each half streams it separately, so a pick is computed exactly once. Returns the
/// number of picks set.
#[allow(clippy::too_many_arguments)]
pub fn pick_slots(sel: &[i32], nt: usize, top_k: usize, expert: usize, slot: i32, defer_rank: Option<usize>, late: bool, out: &mut [i32]) -> usize {
    debug_assert!(sel.len() >= nt * top_k && out.len() >= nt * top_k);
    let mut n = 0;
    for t in 0..nt {
        for j in 0..top_k {
            let i = t * top_k + j;
            let mine = sel[i] >= 0 && sel[i] as usize == expert && defer_rank.is_some_and(|r| j >= r) == late;
            out[i] = if mine {
                n += 1;
                slot
            } else {
                -1
            };
        }
    }
    n
}

/// raw staging slot and repacked slot expert number `j` of a layer uses
pub fn ring_slots(j: usize) -> (usize, usize) {
    (j % RAW_SLOTS, j % STORE_SLOTS)
}

/// whether the DMA of expert `j` must wait for the repack of the expert that used its raw slot before (`j - RAW_SLOTS`)
pub fn copy_waits_for_repack(j: usize) -> bool {
    j >= RAW_SLOTS
}

const PAGE: usize = 4096;

/// Offsets inside one lane's host mailbox (pinned, mapped into the lane's GPU): the two completion flags (one per half of a
/// handoff), the two result slots the GPU copies its sums into, the staged inputs the GPU copies from, and one picks row
/// per streamed expert.
#[derive(Clone, Copy, Debug)]
pub struct Layout {
    pub dim: usize,
    /// tokens a handoff can have (`MAX_BATCH`)
    pub rows: usize,
    /// picks per token the picks arrays are laid out for (`MAXK`)
    pub top_k: usize,
    pub max_experts: usize,
}

impl Layout {
    /// the completion flag of half `kind` (0 = now, 1 = late), one cache line each; the GPU writes the handoff's sequence
    /// number (`FAIL` on the host side when the lane gave up)
    pub fn flag(&self, kind: usize) -> usize {
        assert!(kind < 2);
        64 * kind
    }
    fn res_bytes(&self) -> usize {
        (self.rows * self.dim * 4).next_multiple_of(PAGE)
    }
    /// result slot of half `kind`: [rows][dim] f32
    pub fn result(&self, kind: usize) -> usize {
        assert!(kind < 2);
        PAGE + kind * self.res_bytes()
    }
    /// the step's input rows [rows][dim] f32
    pub fn x(&self) -> usize {
        PAGE + 2 * self.res_bytes()
    }
    /// the step's routing weights [rows][top_k] f32
    pub fn wts(&self) -> usize {
        self.x() + self.res_bytes()
    }
    fn pick_bytes(&self) -> usize {
        (self.rows * self.top_k * 4).next_multiple_of(PAGE)
    }
    /// picks row of streamed expert `j` of the handoff: [rows][top_k] i32
    pub fn sel(&self, j: usize) -> usize {
        assert!(j < self.max_experts);
        self.wts() + self.pick_bytes() + j * self.pick_bytes()
    }
    pub fn total(&self) -> usize {
        self.sel(0) + self.max_experts * self.pick_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    fn cfg(mode: Mode) -> Config {
        Config { mode, frac: if mode == Mode::Both { DEFAULT_FRAC_BOTH } else { DEFAULT_FRAC_GPU1 }, min_experts: 3, min_tokens: 2, max_per_gpu: 12 }
    }

    /// a random set of `n` experts over `nt` tokens: each entry routed to 1..=nt tokens with a distinct weight
    fn random_set(r: &mut Rng, n: usize, nt: usize) -> (Vec<usize>, Vec<f32>) {
        let ids: Vec<usize> = (0..n).map(|i| 3 * i + 1).collect();
        let mut w = vec![0f32; n * nt];
        for i in 0..n {
            let hits = 1 + r.below(nt);
            for _ in 0..hits {
                let t = r.below(nt);
                w[i * nt + t] = 0.01 + (r.below(1000) as f32) / 1000.0;
            }
        }
        (ids, w)
    }

    /// every (token, expert, weight) triple of a set, as bits so floats compare exactly
    fn triples(ids: &[usize], w: &[f32], nt: usize, into: &mut BTreeMap<(usize, usize, u32), usize>) {
        for (i, &e) in ids.iter().enumerate() {
            for t in 0..nt {
                if w[i * nt + t] != 0.0 {
                    *into.entry((t, e, w[i * nt + t].to_bits())).or_default() += 1;
                }
            }
        }
    }

    #[test]
    fn defaults_follow_the_mode() {
        let c = Config::parse(None, None, None, None, None).unwrap();
        assert_eq!(c, Config { mode: Mode::Gpu1, frac: 0.15, min_experts: 3, min_tokens: 2, max_per_gpu: 12 });
        let c = Config::parse(Some("both"), None, None, None, None).unwrap();
        assert_eq!((c.mode, c.frac), (Mode::Both, 0.45));
        let c = Config::parse(Some("gpu1"), Some("0.6"), Some("4"), Some("1"), Some("5")).unwrap();
        assert_eq!((c.mode, c.frac, c.min_experts, c.min_tokens, c.max_per_gpu), (Mode::Gpu1, 0.6, 4, 1, 5));
        // off ignores the other knobs, even malformed ones
        let c = Config::parse(Some(" 0 "), Some("banana"), Some("0"), Some("x"), Some("-3")).unwrap();
        assert!(!c.active());
        assert_eq!(c.mode, Mode::Off);
        // empty = unset
        assert_eq!(Config::parse(Some(""), Some(""), Some(""), Some(""), Some("")).unwrap(), Config::parse(None, None, None, None, None).unwrap());
    }

    #[test]
    fn malformed_values_are_errors_not_defaults() {
        for (m, f, e, t, g) in [
            (Some("gpu2"), None, None, None, None),
            (None, Some("0"), None, None, None),
            (None, Some("1.5"), None, None, None),
            (None, Some("nan"), None, None, None),
            (None, None, Some("0"), None, None),
            (None, None, Some("x"), None, None),
            (None, None, None, Some("0"), None),
            (None, None, None, None, Some("-1")),
        ] {
            assert!(Config::parse(m, f, e, t, g).is_err(), "{m:?} {f:?} {e:?} {t:?} {g:?}");
        }
    }

    #[test]
    fn off_and_small_sets_are_left_alone() {
        let mut r = Rng(1);
        let (_, w) = random_set(&mut r, 10, 8);
        let all = vec![true; 10];
        let untouched = |s: &Split| s.keep == (0..s.keep.len()).collect::<Vec<_>>() && s.gpu[0].is_empty() && s.gpu[1].is_empty();
        assert!(untouched(&split_set(&cfg(Mode::Off), 8, &w, &all)));
        // one token: below min_tokens
        assert!(untouched(&split_set(&cfg(Mode::Both), 1, &w[..10], &all)));
        // two experts: below min_experts
        assert!(untouched(&split_set(&cfg(Mode::Both), 8, &w[..16], &all[..2])));
        // 3 experts and 2 tokens pass min_experts, but the default share rounds to nothing: round(0.15 * 3) = 0
        let (_, w3) = random_set(&mut r, 3, 2);
        assert!(untouched(&split_set(&cfg(Mode::Gpu1), 2, &w3, &[true; 3])));
        // 4 experts and 2 tokens is the smallest set that engages: round(0.15 * 4) = 1
        let (_, w4) = random_set(&mut r, 4, 2);
        let s = split_set(&cfg(Mode::Gpu1), 2, &w4, &[true; 4]);
        assert_eq!(s.gpu[0].len(), 1, "round(0.15 * 4) = 1");
    }

    /// no pick is lost or duplicated, whatever the mode, token count, set size or which experts can stream
    #[test]
    fn split_keeps_every_triple_exactly_once() {
        let mut r = Rng(7);
        for mode in [Mode::Off, Mode::Gpu1, Mode::Both] {
            for nt in [1, 2, 3, 8, 9, 31, 32] {
                for n in [0, 1, 2, 3, 5, 12, 37, 100] {
                    let (ids, w) = random_set(&mut r, n, nt);
                    let ok: Vec<bool> = (0..n).map(|_| r.below(4) != 0).collect();
                    let sp = split_set(&cfg(mode), nt, &w, &ok);
                    let mut before = BTreeMap::new();
                    triples(&ids, &w, nt, &mut before);
                    let mut after = BTreeMap::new();
                    for part in [&sp.keep, &sp.gpu[0], &sp.gpu[1]] {
                        let (pi, pw) = take_rows(&ids, &w, nt, part);
                        triples(&pi, &pw, nt, &mut after);
                    }
                    assert_eq!(before, after, "{mode:?} nt {nt} n {n}");
                    // disjoint, and only streamable entries leave the CPU
                    let mut seen = vec![0u8; n];
                    for &i in sp.keep.iter().chain(&sp.gpu[0]).chain(&sp.gpu[1]) {
                        seen[i] += 1;
                    }
                    assert!(seen.iter().all(|&c| c == 1), "{mode:?} nt {nt} n {n}: {seen:?}");
                    assert!(sp.gpu.iter().flatten().all(|&i| ok[i]));
                    if mode == Mode::Gpu1 {
                        assert!(sp.gpu[1].is_empty());
                    }
                }
            }
        }
    }

    #[test]
    fn heaviest_experts_stream_first_and_ties_keep_set_order() {
        // 6 experts over 4 tokens, routed to 1, 4, 2, 4, 3, 1 tokens
        let counts = [1usize, 4, 2, 4, 3, 1];
        let nt = 4;
        let mut w = vec![0f32; 6 * nt];
        for (i, &c) in counts.iter().enumerate() {
            for t in 0..c {
                w[i * nt + t] = 0.5;
            }
        }
        let c = Config { frac: 0.5, ..cfg(Mode::Both) };
        let sp = split_set(&c, nt, &w, &[true; 6]);
        // target 3: experts 1, 3 (4 tokens each, set order) then 4 (3 tokens); lanes alternate 0, 1, 0
        assert_eq!(sp.gpu[0], vec![1, 4]);
        assert_eq!(sp.gpu[1], vec![3]);
        assert_eq!(sp.keep, vec![0, 2, 5]);
        // the same picks give the same split
        assert_eq!(sp, split_set(&c, nt, &w, &[true; 6]));
        // an expert that cannot stream is skipped and the next heaviest takes its place
        let mut ok = [true; 6];
        ok[1] = false;
        let sp = split_set(&c, nt, &w, &ok);
        assert_eq!((sp.gpu[0].clone(), sp.gpu[1].clone()), (vec![3, 2], vec![4]));
    }

    #[test]
    fn a_full_lane_hands_its_turn_to_the_other_and_extras_stay_on_the_cpu() {
        let nt = 2;
        let w = vec![0.5f32; 20 * nt];
        let c = Config { frac: 1.0, max_per_gpu: 3, ..cfg(Mode::Both) };
        let sp = split_set(&c, nt, &w, &[true; 20]);
        assert_eq!((sp.gpu[0].len(), sp.gpu[1].len(), sp.keep.len()), (3, 3, 14));
        let c = Config { frac: 1.0, max_per_gpu: 3, ..cfg(Mode::Gpu1) };
        let sp = split_set(&c, nt, &w, &[true; 20]);
        assert_eq!((sp.gpu[0].len(), sp.keep.len()), (3, 17));
    }

    #[test]
    fn target_is_a_rounded_share_of_the_whole_set() {
        let nt = 4;
        for (n, frac, want) in [(3usize, 0.3f32, 1usize), (4, 0.3, 1), (6, 0.3, 2), (10, 0.3, 3), (10, 0.45, 5), (35, 0.45, 16)] {
            let w = vec![0.5f32; n * nt];
            let c = Config { frac, max_per_gpu: 100, ..cfg(Mode::Both) };
            let sp = split_set(&c, nt, &w, &vec![true; n]);
            assert_eq!(sp.gpu[0].len() + sp.gpu[1].len(), want, "n {n} frac {frac}");
        }
    }

    #[test]
    fn take_rows_copies_the_chosen_entries_in_order() {
        let ids = [10, 20, 30];
        let w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(take_rows(&ids, &w, 2, &[2, 0]), (vec![30, 10], vec![5.0, 6.0, 1.0, 2.0]));
        assert_eq!(take_rows(&ids, &w, 2, &[]), (vec![], vec![]));
    }

    /// a [nt][top_k] picks array for the tests: row t has top_k distinct experts
    fn random_sel(r: &mut Rng, nt: usize, k: usize, n_experts: usize, drops: bool) -> Vec<i32> {
        let mut sel = vec![-1i32; nt * k];
        for t in 0..nt {
            let mut row: Vec<i32> = vec![];
            while row.len() < k {
                let e = r.below(n_experts) as i32;
                if !row.contains(&e) {
                    row.push(e);
                }
            }
            for j in 0..k {
                sel[t * k + j] = if drops && r.below(10) == 0 { -1 } else { row[j] };
            }
        }
        sel
    }

    /// With and without DSX_DEFER, the two halves of an expert's picks are disjoint and together are exactly its picks.
    #[test]
    fn pick_slots_halves_cover_each_pick_once() {
        let mut r = Rng(11);
        for defer in [None, Some(0), Some(2), Some(5), Some(6)] {
            for (nt, k) in [(1, 6), (2, 6), (8, 6), (32, 6), (5, 8)] {
                let sel = random_sel(&mut r, nt, k, 20, true);
                for e in 0..20 {
                    let (mut now, mut late) = (vec![0i32; nt * k], vec![0i32; nt * k]);
                    let (nn, nl) = (pick_slots(&sel, nt, k, e, 1, defer, false, &mut now), pick_slots(&sel, nt, k, e, 1, defer, true, &mut late));
                    let total = sel.iter().filter(|&&s| s == e as i32).count();
                    assert_eq!(nn + nl, total, "defer {defer:?} expert {e}");
                    for i in 0..nt * k {
                        let owned = (now[i] == 1) as usize + (late[i] == 1) as usize;
                        assert_eq!(owned, (sel[i] == e as i32) as usize, "pick {i}");
                        // everything else is a dropped slot, never another expert's id or a stale slot
                        assert!(now[i] == 1 || now[i] == -1);
                        assert!(late[i] == 1 || late[i] == -1);
                    }
                    if defer.is_none() {
                        assert_eq!(nl, 0, "without DEFER every pick is in the first half");
                    }
                }
            }
        }
    }

    #[test]
    fn deferred_picks_are_those_ranked_at_or_below_the_defer_rank() {
        // one token, picks [5, 9, 2, 7]; DEFER=2 -> ranks 2 and 3 are late
        let sel = [5, 9, 2, 7];
        let mut out = [0i32; 4];
        assert_eq!(pick_slots(&sel, 1, 4, 2, 0, Some(2), true, &mut out), 1);
        assert_eq!(out, [-1, -1, 0, -1]);
        assert_eq!(pick_slots(&sel, 1, 4, 2, 0, Some(2), false, &mut out), 0);
        assert_eq!(out, [-1; 4]);
        assert_eq!(pick_slots(&sel, 1, 4, 9, 1, Some(2), false, &mut out), 1);
        assert_eq!(out, [-1, 1, -1, -1]);
    }

    #[test]
    fn ring_alternates_and_waits_only_once_the_slots_are_reused() {
        assert_eq!((0..5).map(ring_slots).collect::<Vec<_>>(), vec![(0, 0), (1, 1), (0, 0), (1, 1), (0, 0)]);
        assert_eq!((0..4).map(copy_waits_for_repack).collect::<Vec<_>>(), vec![false, false, true, true]);
        // the expert whose repack a copy waits for is the previous user of its raw slot
        for j in RAW_SLOTS..20 {
            assert_eq!(ring_slots(j - RAW_SLOTS).0, ring_slots(j).0);
        }
    }

    #[test]
    fn mailbox_regions_are_page_aligned_and_disjoint() {
        for (dim, rows) in [(256, 8), (4096, 32), (5120, 32), (7168, 32)] {
            let l = Layout { dim, rows, top_k: 8, max_experts: 12 };
            let mut regions: Vec<(usize, usize)> = vec![(l.flag(0), 4), (l.flag(1), 4), (l.result(0), rows * dim * 4), (l.result(1), rows * dim * 4), (l.x(), rows * dim * 4), (l.wts(), rows * 8 * 4)];
            regions.extend((0..12).map(|j| (l.sel(j), rows * 8 * 4)));
            regions.sort();
            for w in regions.windows(2) {
                assert!(w[0].0 + w[0].1 <= w[1].0, "{w:?} dim {dim}");
            }
            let (last, len) = *regions.last().unwrap();
            assert!(last + len <= l.total());
            for off in [l.result(0), l.result(1), l.x(), l.wts(), l.sel(0), l.sel(11)] {
                assert_eq!(off % 4096, 0);
            }
            assert_eq!(l.flag(1) - l.flag(0), 64);
            assert!(l.flag(1) + 4 <= l.result(0));
        }
    }
}
