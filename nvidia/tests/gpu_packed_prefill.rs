#![cfg(feature = "cuda")]
//! Packed multi-sequence prefill (`GpuModel::prefill_packed`) against one `prefill_slot_chunk` per sequence: the logits of
//! every sequence that ends its prompt and the KV state every sequence leaves in its slot (positions, Engram history,
//! compressed / indexer row counts, window ring, compressed and indexer caches) must agree, for 2, 4 and 8 sequences of
//! different lengths, with chunked prompts (a later chunk starts at a non-zero position, odd and even), chunks that wrap the
//! window ring, and passes that mix sequences ending their prompt with ones that do not.
//!
//! Needs a model: DSX_TEST_GGUF=<model.gguf> (DSX_TEST_ENGRAM=<dir> for the Engram tables); without it every test returns
//! at once. Packing changes the shape of the token-independent GEMMs (and so cuBLAS's tiling) and the grouping of the
//! experts' rows, so the two paths agree to rounding, not bit for bit: DSX_TEST_TOL (default 0.08) bounds the relative L2
//! difference (nrms) of logits and caches, and the top-1 token must match wherever the serial top-2 margin exceeds 0.5.
//! Each scenario prints its nrms and both wall times (run with `--nocapture`); run with DSX_PACKED_PREFILL unset or 1. One
//! `#[test]`: the model is loaded once, and two tests running side by side would not fit the GPUs.
use dsx::gpumodel::{GpuModel, KvSlot, PackedSeq, Placement};
use dsx::model::Model;
use std::path::PathBuf;
use std::time::Instant;

const CTX: usize = 2048;
const CHUNK: usize = 512;
/// slots 0..SEQS hold the packed run, SEQS..2 * SEQS the serial reference
const SEQS: usize = 8;

fn bf16(v: &[u8]) -> Vec<f32> {
    v.chunks_exact(2).map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16)).collect()
}

fn nrms(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
}

/// (index of the largest logit, its lead over the second largest)
fn top(v: &[f32]) -> (usize, f32) {
    let (mut best, mut second) = ((0usize, f32::MIN), f32::MIN);
    for (i, &x) in v.iter().enumerate() {
        if x > best.1 {
            second = best.1;
            best = (i, x);
        } else if x > second {
            second = x;
        }
    }
    (best.0, best.1 - second)
}

/// deterministic token ids of one sequence
fn prompt(seed: u64, len: usize, vocab: usize) -> Vec<u32> {
    let mut s = (seed + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let span = vocab.min(60000) as u64 - 1000;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (1000 + s % span) as u32
        })
        .collect()
}

struct Rig<'m> {
    m: &'m Model,
    gm: GpuModel<'m>,
    slots: Vec<KvSlot>,
    tol: f64,
}

/// the placement `bench-batch` and the batch engine use, with room for 2 * SEQS slots
fn make_rig(m: &Model) -> anyhow::Result<Rig<'_>> {
    let slot_bytes = KvSlot::estimate_bytes(m, CTX);
    let extra_gb = ((2 * SEQS * slot_bytes + dsx::gpumodel::BatchScratch::reserve_bytes(m, 2 * SEQS)) as f64) / 1e9;
    let (gpu0_gb, aux_gb) = dsx::gpumodel::batch_headroom(-0.85, -0.45)?;
    let gpu0_gb = if gpu0_gb < 0.0 { gpu0_gb - extra_gb } else { (gpu0_gb - extra_gb).max(0.0) };
    let pl = Placement { gpu0_gb, aux_gb, arena_gb: 0.0, prefill_chunk: CHUNK, rank: None };
    let gm = GpuModel::with_placement(m, -1, CTX, pl)?;
    let slots = (0..2 * SEQS).map(|_| KvSlot::new(&gm, CTX)).collect::<anyhow::Result<Vec<_>>>()?;
    let tol = std::env::var("DSX_TEST_TOL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.08);
    Ok(Rig { m, gm, slots, tol })
}

fn load() -> Option<Model> {
    let gguf = PathBuf::from(std::env::var_os("DSX_TEST_GGUF")?);
    let engram = std::env::var_os("DSX_TEST_ENGRAM").map(PathBuf::from);
    Some(Model::load(&gguf, engram.as_deref(), None).expect("DSX_TEST_GGUF does not load"))
}

impl Rig<'_> {
    /// Prefill `plans` (per sequence: the lengths of its chunks, the last one ends its prompt) twice: packed, step j taking
    /// chunk j of every sequence that has one, into slots 0.., and one chunk at a time into slots SEQS.. . Asserts the logits
    /// and the KV state agree; returns (worst logits nrms, worst KV nrms, packed seconds, serial seconds).
    fn scenario(&mut self, name: &str, plans: &[Vec<usize>]) -> (f64, f64, f64, f64) {
        let vocab = self.m.cfg.vocab;
        let prompts: Vec<Vec<u32>> = plans.iter().enumerate().map(|(i, p)| prompt(i as u64, p.iter().sum(), vocab)).collect();
        // counters back to 0 and the window rings cleared: a decoder layer of a later chunk reads the ring rows of positions an
        // earlier chunk never ran it for, and those must not be a previous scenario's
        for s in &mut self.slots {
            s.reset();
            for l in &s.layers {
                self.gm.g.memset(l.window.ptr, l.window.bytes).expect("clear a window ring");
            }
        }
        let steps = plans.iter().map(Vec::len).max().unwrap();
        let (mut worst_logits, mut t_packed, mut t_serial) = (0f64, 0f64, 0f64);
        for step in 0..steps {
            // (sequence, first token, end, ends its prompt) of this step's chunks
            let jobs: Vec<(usize, usize, usize, bool)> = plans
                .iter()
                .enumerate()
                .filter(|(_, p)| step < p.len())
                .map(|(i, p)| {
                    let start: usize = p[..step].iter().sum();
                    (i, start, start + p[step], step == p.len() - 1)
                })
                .collect();
            let seqs: Vec<PackedSeq<'_>> = jobs.iter().map(|&(i, s, e, last)| PackedSeq { slot: i, tokens: &prompts[i][s..e], last }).collect();
            let t0 = Instant::now();
            let packed = self.gm.prefill_packed(&mut self.slots, &seqs).expect("packed prefill");
            t_packed += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let mut serial: Vec<Option<Vec<f32>>> = Vec::with_capacity(jobs.len());
            for &(i, s, e, last) in &jobs {
                serial.push(self.gm.prefill_slot_chunk(&mut self.slots[SEQS + i], &prompts[i][s..e], last).expect("serial prefill"));
            }
            t_serial += t0.elapsed().as_secs_f64();
            for ((&(i, _, _, last), p), s) in jobs.iter().zip(&packed).zip(&serial) {
                assert_eq!(p.is_some(), last, "{name}: sequence {i} returns logits exactly when its chunk ends its prompt");
                assert_eq!(s.is_some(), last);
                if let (Some(p), Some(s)) = (p, s) {
                    assert!(p.iter().all(|v| v.is_finite()), "{name}: sequence {i}: non-finite packed logits");
                    let d = nrms(p, s);
                    worst_logits = worst_logits.max(d);
                    assert!(d <= self.tol, "{name}: sequence {i}: logits nrms {d:.4} over {}", self.tol);
                    let ((ps, _), (ss, margin)) = (top(p), top(s));
                    if margin > 0.5 {
                        assert_eq!(ps, ss, "{name}: sequence {i}: top-1 token differs (serial margin {margin:.2})");
                    }
                }
            }
        }
        let mut worst_kv = 0f64;
        for (i, p) in plans.iter().enumerate() {
            worst_kv = worst_kv.max(self.kv_nrms(name, i, *p.last().unwrap()));
        }
        eprintln!("{name}: {} sequences, {steps} passes: logits nrms {worst_logits:.2e}, KV nrms {worst_kv:.2e}, packed {t_packed:.2} s vs serial {t_serial:.2} s", plans.len());
        (worst_logits, worst_kv, t_packed, t_serial)
    }

    /// worst relative difference between slot `i` (packed) and slot `SEQS + i` (serial) after prompt `i` ended with a chunk of
    /// `last_len` tokens; the counters must be equal exactly
    fn kv_nrms(&self, name: &str, i: usize, last_len: usize) -> f64 {
        let c = &self.m.cfg;
        let (a, b) = (&self.slots[i], &self.slots[SEQS + i]);
        assert_eq!(a.pos, b.pos, "{name}: sequence {i}: position");
        assert_eq!(a.engram_hist, b.engram_hist, "{name}: sequence {i}: Engram history (each sequence's own tokens, none of a neighbour's)");
        let (w, hd, idim) = (c.window, c.head_dim, c.idx_dim);
        let g = &self.gm.g;
        let tol = self.tol;
        let mut worst = 0f64;
        let mut cmp = |what: String, x: Vec<f32>, y: Vec<f32>| {
            let d = nrms(&x, &y);
            worst = worst.max(d);
            assert!(d <= tol, "{name}: sequence {i}: {what}: nrms {d:.4} over {tol}");
        };
        for li in 0..c.n_layers {
            let (la, lb) = (&a.layers[li], &b.layers[li]);
            assert_eq!((la.n_comp, la.n_idx), (lb.n_comp, lb.n_idx), "{name}: sequence {i}: layer {li}: compressed / indexer rows");
            // the ring rows of the positions this layer computed: every position of the newest window in the encoder half,
            // those of the last chunk in the decoder half (an earlier chunk never ran the decoder)
            let n = if li <= c.cand_layer { a.pos.min(w) } else { last_len.min(w) };
            let ring = |buf: &dsx::gpu::Buf| bf16(&g.download::<u8>(buf.ptr, w * hd * 2).unwrap());
            let pick = |r: &[f32]| (a.pos - n..a.pos).flat_map(|q| r[(q % w) * hd..(q % w + 1) * hd].to_vec()).collect::<Vec<f32>>();
            cmp(format!("layer {li}: window ring"), pick(&ring(&la.window)), pick(&ring(&lb.window)));
            if let (Some(ca), Some(cb)) = (&la.comp_cache, &lb.comp_cache) {
                let bytes = la.n_comp * hd * 2;
                if bytes > 0 {
                    cmp(format!("layer {li}: compressed cache"), bf16(&g.download::<u8>(ca.ptr, bytes).unwrap()), bf16(&g.download::<u8>(cb.ptr, bytes).unwrap()));
                }
            }
            if let (Some(ia), Some(ib)) = (&la.idx_cache, &lb.idx_cache) {
                let bytes = la.n_idx * idim * 2;
                if bytes > 0 {
                    cmp(format!("layer {li}: indexer cache"), bf16(&g.download::<u8>(ia.ptr, bytes).unwrap()), bf16(&g.download::<u8>(ib.ptr, bytes).unwrap()));
                }
            }
            if let (Some((ka, sa)), Some((kb, sb))) = (&la.comp_state, &lb.comp_state) {
                // an odd prompt length leaves its last token's row waiting in the carry state's first slot
                if a.pos % 2 == 1 {
                    let f = |buf: &dsx::gpu::Buf| g.download::<f32>(buf.ptr, hd).unwrap();
                    cmp(format!("layer {li}: compressor carry (keys)"), f(ka), f(kb));
                    cmp(format!("layer {li}: compressor carry (scores)"), f(sa), f(sb));
                }
            }
        }
        worst
    }
}

#[test]
fn packed_prefill_matches_serial_prefill() {
    let Some(m) = load() else {
        eprintln!("gpu_packed_prefill: DSX_TEST_GGUF not set, skipped");
        return;
    };
    let mut rig = make_rig(&m).expect("engine setup");
    // the passes below must really pack (else `prefill_packed` serves them one by one and the comparison is empty): the
    // largest takes 280 rows
    assert!(dsx::gpumodel::packed_prefill_enabled(), "run with DSX_PACKED_PREFILL unset or 1");
    assert!(rig.gm.cone().min(CHUNK) >= 280, "the prefill chunk or the decoder cone is below the 280 rows of the 8-sequence pass");
    // 2, 4 and 8 sequences of different lengths, each ending its prompt in this one pass (a lone chunk of 5 rows takes the
    // GEMV path in the serial run and the GEMM path packed)
    rig.scenario("2 sequences", &[vec![32], vec![40]]);
    rig.scenario("4 sequences", &[vec![17], vec![33], vec![64], vec![5]]);
    rig.scenario("8 sequences", &(0..8).map(|i| vec![28 + 2 * i]).collect::<Vec<_>>());
    // later chunks start at non-zero positions (odd and even, one past a wrapped window ring): step 0 packs chunks that do
    // not end their prompt (no decoder half), step 1 the ones that do
    rig.scenario("chunked prompts", &[vec![40, 30], vec![21, 30], vec![60, 30], vec![11, 31], vec![100, 100]]);
    // one pass with sequences that end their prompt next to sequences that do not (they run the encoder half only)
    rig.scenario("mixed finishing and continuing", &[vec![20], vec![33, 47], vec![15, 30], vec![9], vec![64, 8]]);
    a_sequence_does_not_depend_on_its_neighbours(&mut rig);
}

/// A sequence's rows must not depend on which sequences share its pass: the same prompt packed with different neighbours
/// (and at a different flat offset) gives the same logits, to the same tolerance as against the serial run.
fn a_sequence_does_not_depend_on_its_neighbours(rig: &mut Rig<'_>) {
    let vocab = rig.m.cfg.vocab;
    let target = prompt(7, 36, vocab);
    let tol = rig.tol;
    let mut run = |others: &[Vec<u32>], front: bool| -> Vec<f32> {
        for s in &mut rig.slots {
            s.reset();
        }
        let mut seqs: Vec<PackedSeq<'_>> = others.iter().enumerate().map(|(k, t)| PackedSeq { slot: 1 + k, tokens: t, last: true }).collect();
        let me = PackedSeq { slot: 0, tokens: &target, last: true };
        let k = if front { 0 } else { seqs.len() };
        seqs.insert(k, me);
        let mut out = rig.gm.prefill_packed(&mut rig.slots, &seqs).expect("packed prefill");
        out.swap_remove(k).expect("logits")
    };
    let a = run(&[prompt(1, 20, vocab)], true);
    let b = run(&[prompt(2, 31, vocab), prompt(3, 12, vocab), prompt(4, 50, vocab)], false);
    let d = nrms(&a, &b);
    eprintln!("neighbours: logits nrms {d:.2e} between a 2-sequence and a 4-sequence pass");
    assert!(d <= tol, "logits depend on the neighbours: nrms {d:.4} over {tol}");
}
