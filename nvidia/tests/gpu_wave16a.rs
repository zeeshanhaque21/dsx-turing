#![cfg(feature = "cuda")]
//! Wave 16A on the device: the two kernels behind `DSX_WAVE16A`, each checked bit for bit against the kernel it replaces
//! and timed isolated.
//!
//! * `indexer_score_batch_is_indexer_score`: `indexer_score_batch` (dsx.cu; every stream of one indexer layer in one launch,
//!   grid (ceil(max_end / 8), streams), per-stream descriptors by value) against one `indexer_score` launch a stream: B = 1, 4,
//!   8 streams, mixed ends (including 0, 1 and positions past a stream's end), n_vis equal to, below, above and zero against
//!   n, plain and edge values (zeros, huge, inf, NaN); every score word of every stream bit-identical, positions past `end`
//!   and past the last stream untouched.
//! * `indexer_score_batch_cost` (ignored: `-- --ignored --nocapture`): the per-stream launches against the one batched
//!   launch at B = 1, 4, 8, mixed and uniform ends.
//! * `combine_post_rows16a_is_combine_post_rows`: `combine_post_rows16a` (wave10a_kernels.cuh; four elements a thread,
//!   float4 loads and volatile float4 loads of the exchange slots) against `combine_post_rows` at B = 1, 4, 8 (and 32),
//!   every cpu_mask 0..7, n_aux 0..2, injection on and off, dim 5120 / 516 / 100, plain and edge values (zeros,
//!   subnormals, +-2^80, inf, NaN): every word of `a` and `h` identical.
//! * `combine_post_rows16a_cost` (ignored): `combine_post_rows` (block 256) against `combine_post_rows16a` (blocks
//!   64 / 128 / 256) at B = 1, 4, 8, dim 5120, the model's cpu_mask 1 + n_aux 1 (the 327 KB of mapped host per call) and
//!   the worst case cpu_mask 7 + n_aux 2, and GB/s of the exchange reads.
//! * `combine_post_rows16a_unaligned_fallback`: the host's selection predicate takes aligned dim-5120 arrays and rejects
//!   dim % 4 != 0 or any array / exchange slot off 16-byte alignment (the host then runs `combine_post_rows`).
//!
//! `cargo test --release --features cuda --test gpu_wave16a -- --include-ignored --nocapture --test-threads=1` on the rig
//! (one GPU, one thread: the cost tests must not share the card).
use dsx::gpu::*;
use dsx::handoff;

const IH: usize = 32;       // idx_heads
const ID: usize = 128;      // idx_dim
const IDX_PACK: usize = 32; // MAX_BATCH, IDX_BATCH_PACK in dsx.cu
const DIM: usize = 5120;    // model dim
const HC: usize = 4;
const XCH_X: usize = 4096;
const XCH_MAX_BATCH: usize = 32;

fn gpu0() -> (std::sync::MutexGuard<'static, ()>, Gpu) {
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let lock = ONE_AT_A_TIME.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    (lock, Gpu::new(0).unwrap())
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unif(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn normal(&mut self, scale: f32) -> f32 {
        ((0..12).map(|_| self.unif()).sum::<f32>() - 6.0) * scale
    }
    /// kind 0: plain; 1: with zeros, subnormals, huge values; 2: also inf and NaN
    fn val(&mut self, scale: f32, kind: u32) -> f32 {
        if kind > 0 {
            let p = self.unif();
            let sgn = if self.unif() < 0.5 { 1.0f32 } else { -1.0 };
            if p < 0.03 {
                return 0.0;
            } else if p < 0.04 {
                return -0.0;
            } else if p < 0.07 {
                return sgn * 1e-40 * self.unif();
            } else if p < 0.10 {
                return sgn * 2f32.powi(80 + (self.unif() * 46.0) as i32);
            } else if p < 0.12 {
                return sgn * scale * 1e4;
            } else if kind > 1 && p < 0.13 {
                return sgn * f32::INFINITY;
            } else if kind > 1 && p < 0.14 {
                return f32::NAN;
            }
        }
        self.normal(scale)
    }
    fn vec(&mut self, n: usize, scale: f32, kind: u32) -> Vec<f32> {
        (0..n).map(|_| self.val(scale, kind)).collect()
    }
}

fn words(g: &Gpu, b: &Buf, n: usize) -> Vec<u32> {
    g.download::<u32>(b.ptr, n).unwrap()
}

fn same(what: &str, want: &[u32], got: &[u32]) {
    assert_eq!(want.len(), got.len(), "{what}: lengths");
    if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
        panic!("{what}: word {i} of {}: old {:#010x}, 16a {:#010x}", want.len(), want[i], got[i]);
    }
}

fn median_us(g: &Gpu, n: usize, reps: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..10 {
        f();
    }
    g.sync().unwrap();
    let mut v = vec![];
    for _ in 0..n {
        let (e0, e1) = (g.timed_event().unwrap(), g.timed_event().unwrap());
        g.record(e0, false).unwrap();
        for _ in 0..reps {
            f();
        }
        g.record(e1, false).unwrap();
        g.sync().unwrap();
        v.push(g.elapsed_ms(e0, e1).unwrap() as f64 * 1e3 / reps as f64);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

// ---------------------------------------------------------------- indexer_score_batch

/// `IdxDesc` of dsx.cu (mirrored by `IdxDesc` in gpumodel/batch.rs), 48 bytes
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IdxDescR {
    q: u64,
    k: u64,
    w: u64,
    score: u64,
    n_vis: u64,
    n: i32,
    pad: i32,
}
const _: () = assert!(std::mem::size_of::<IdxDescR>() == 48);

struct IdxFix {
    b: usize,
    nmax: usize,
    ih: usize,
    id: usize,
    nvis_off: usize,
    q: Buf,
    k: Buf,
    w: Buf,
    nvis: Buf,
    old: Buf,
    new: Buf,
    ends: Vec<usize>,
}

impl IdxFix {
    fn new(g: &Gpu, b: usize, ih: usize, id: usize, ends: &[usize], nvis: &[i32], kind: u32, seed: u64) -> IdxFix {
        let mut rng = Rng(seed);
        let nmax = ends.iter().copied().max().unwrap_or(0).max(1);
        assert_eq!(ends.len(), b);
        assert_eq!(nvis.len(), b);
        assert!(b <= IDX_PACK);
        let qv = rng.vec(b * ih * id, 1.0, kind);
        let mut kv = vec![0u16; b * nmax * id];
        for v in kv.iter_mut() {
            let x = rng.val(1.0, kind);
            *v = half::bf16::from_f32(x).to_bits();
        }
        let wv = rng.vec(b * ih, 0.5, kind);
        // tokp-like rows: the n_vis value at a nonzero offset (as the model's [window + ...] entry), junk around it
        let nvis_off = 128 + 1;
        let mut nvv = vec![-777i32; b * 256];
        for bi in 0..b {
            nvv[bi * 256 + nvis_off] = nvis[bi];
        }
        let sentinel: Vec<u32> = (0..b * nmax).map(|i| 0x7fc0_0001u32 ^ (i as u32)).collect();
        let (q, k, w, nvis) = (g.upload(&qv).unwrap(), g.upload(&kv).unwrap(), g.upload(&wv).unwrap(), g.upload(&nvv).unwrap());
        let old = g.alloc_zeroed(b * nmax * 4).unwrap();
        let new = g.alloc_zeroed(b * nmax * 4).unwrap();
        g.htod_sync(old.ptr, &sentinel).unwrap();
        g.htod_sync(new.ptr, &sentinel).unwrap();
        IdxFix { b, nmax, ih, id, nvis_off, q, k, w, nvis, old, new, ends: ends.to_vec() }
    }

    fn descs(&self) -> Vec<IdxDescR> {
        (0..self.b)
            .map(|bi| IdxDescR {
                q: self.q.ptr + (bi * self.ih * self.id * 4) as u64,
                k: self.k.ptr + (bi * self.nmax * self.id * 2) as u64,
                w: self.w.ptr + (bi * self.ih * 4) as u64,
                score: self.new.ptr + (bi * self.nmax * 4) as u64,
                n_vis: self.nvis.ptr + ((bi * 256 + self.nvis_off) * 4) as u64,
                n: self.ends[bi] as i32,
                pad: 0,
            })
            .collect()
    }

    /// the per-stream launches of `indexer_for_slot`, one `indexer_score` a stream
    fn run_old(&self, g: &Gpu) {
        let k = g.kernel("indexer_score").unwrap();
        for bi in 0..self.b {
            let n = self.ends[bi];
            if n == 0 {
                continue;
            }
            g.launch(
                k,
                ((n as u32).div_ceil(8), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.q.ptr + (bi * self.ih * self.id * 4) as u64),
                    Arg::P(self.k.ptr + (bi * self.nmax * self.id * 2) as u64),
                    Arg::P(self.w.ptr + (bi * self.ih * 4) as u64),
                    Arg::P(self.old.ptr + (bi * self.nmax * 4) as u64),
                    Arg::P(self.nvis.ptr + ((bi * 256 + self.nvis_off) * 4) as u64),
                    Arg::I(n as i32),
                    Arg::I(self.ih as i32),
                    Arg::I(self.id as i32),
                ],
            )
            .unwrap();
        }
    }

    /// the one `indexer_score_batch` launch of the layer
    fn run_new(&self, g: &Gpu) {
        let max_end = self.ends.iter().copied().max().unwrap_or(0);
        if max_end == 0 {
            return;
        }
        let k = g.kernel("indexer_score_batch").unwrap();
        let mut pk = [IdxDescR::default(); IDX_PACK];
        pk[..self.b].copy_from_slice(&self.descs());
        g.launch(k, ((max_end as u32).div_ceil(8), self.b as u32, 1), 256, 0, &[Arg::Raw(pk.as_ptr() as usize), Arg::I(self.ih as i32), Arg::I(self.id as i32)]).unwrap();
    }

    fn check(&self, g: &Gpu, what: &str) {
        let n = self.b * self.nmax;
        same(what, &words(g, &self.old, n), &words(g, &self.new, n));
    }
}

/// mixed ends and visible-row counts: each stream's n_vis is equal to, below, above or zero against its end
fn idx_cases() -> Vec<(Vec<usize>, Vec<i32>)> {
    vec![
        // B = 1
        (vec![187], vec![187]),
        (vec![96], vec![50]),
        // B = 4
        (vec![13, 64, 150, 200], vec![13, 0, 200, 150]),
        (vec![1, 7, 8, 9], vec![1, 3, 7, 0]),
        // B = 8: mixed ends (a stream without indexer rows, one with a single position, grid boundaries, a long one)
        (vec![0, 1, 7, 8, 9, 96, 127, 202], vec![0, 1, 3, 8, 4, 96, 200, 0]),
        (vec![96, 97, 100, 104, 128, 129, 187, 188], vec![96, 60, 100, 0, 128, 100, 187, 1000]),
        // every stream the same length (B = 8)
        (vec![160; 8], vec![160, 80, 0, 161, 1, 159, 160, 10]),
        // a single stream with rows and the rest empty (the launch still runs with grid.x for the long one)
        (vec![0, 0, 0, 0, 0, 0, 0, 300], vec![0, 0, 0, 0, 0, 0, 0, 300]),
    ]
}

#[test]
fn indexer_score_batch_is_indexer_score() {
    let (_lock, g) = gpu0();
    let mut cases = 0;
    for (ci, (ends, nvis)) in idx_cases().into_iter().enumerate() {
        let b = ends.len();
        for kind in [0u32, 1, 2] {
            let seed = 0x16a0_0000_0000_0001u64 ^ ((ci as u64) << 8) ^ (kind as u64);
            let f = IdxFix::new(&g, b, IH, ID, &ends, &nvis, kind, seed);
            f.run_old(&g);
            f.run_new(&g);
            g.sync().unwrap();
            f.check(&g, &format!("indexer_score_batch case {ci} B {b} kind {kind} ends {ends:?} n_vis {nvis:?}"));
            cases += 1;
        }
    }
    // another head count and dim (the kernel is generic in IH and ID; ID = 128 is fixed by the 4 dims a lane body)
    for (ih, id) in [(16usize, 128usize), (64, 128)] {
        let ends = [37, 96, 0, 151];
        let nvis = [37, 50, 0, 151];
        let f = IdxFix::new(&g, 4, ih, id, &ends, &nvis, 0, 0x16a0_0000_0000_0f00 ^ ((ih as u64) << 4));
        f.run_old(&g);
        f.run_new(&g);
        g.sync().unwrap();
        f.check(&g, &format!("indexer_score_batch IH {ih} ID {id}"));
        cases += 1;
    }
    eprintln!("indexer_score_batch: {cases} cases, every score word bit-identical to the per-stream indexer_score");
}

#[test]
#[ignore]
fn indexer_score_batch_cost() {
    let (_lock, g) = gpu0();
    // first a 12 s warm-up so the card leaves its idle P-state before either kernel is timed
    let warm = IdxFix::new(&g, 8, IH, ID, &[200; 8], &[200; 8], 0, 0x57a2);
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < 12.0 {
        warm.run_new(&g);
        warm.run_old(&g);
    }
    g.sync().unwrap();
    eprintln!("indexer_score_batch: per-stream launches (old) vs one batched launch (new), block 256");
    for (what, ends) in [
        ("mixed ends (model-like)", vec![96, 97, 100, 104, 128, 129, 187, 188]),
        ("uniform 160", vec![160; 8]),
        ("uniform 512", vec![512; 8]),
        ("uniform 2048", vec![2048; 8]),
    ] {
        for b in [1usize, 4, 8] {
            let e = &ends[..b];
            let nv: Vec<i32> = e.iter().map(|&x| x as i32).collect();
            let f = IdxFix::new(&g, b, IH, ID, e, &nv, 0, 0x57a2 ^ b as u64);
            let old = median_us(&g, 25, 10, || f.run_old(&g));
            let new = median_us(&g, 25, 10, || f.run_new(&g));
            eprintln!("  {what} B={b}: old {old:7.2} us ({:.2} us a stream) | batch {new:7.2} us | {:.2}x", old / b as f64, old / new);
        }
    }
}

// ---------------------------------------------------------------- combine_post_rows16a

fn slot(dim: usize) -> usize {
    XCH_MAX_BATCH * 4 * dim
}

struct CombFix {
    b: usize,
    dim: usize,
    a: Buf,
    out0: Buf,
    xch: Buf,
    h: Buf,
    prev: Buf,
    mix: Buf,
}

impl CombFix {
    fn new(g: &Gpu, b: usize, dim: usize, kind: u32, seed: u64) -> CombFix {
        let mut rng = Rng(seed);
        let up = |v: &[f32]| g.upload(v).unwrap();
        // covers the input rows, y_cpu, aux slots 0..2 and the two deferred CPU slots (y_cpu2, y_cpu3)
        let xch_bytes = XCH_X + 9 * slot(dim);
        let xch = g.alloc(xch_bytes).unwrap();
        g.htod_sync(xch.ptr, &rng.vec(xch_bytes / 4, 2.0, kind.min(1))).unwrap();
        CombFix {
            b,
            dim,
            a: up(&rng.vec(b * dim, 1.0, kind)),
            out0: up(&rng.vec(b * dim, 1.0, kind)),
            xch,
            h: up(&rng.vec(b * HC * dim, 1.0, kind)),
            prev: up(&rng.vec(b * 24, 0.5, 0)),
            mix: up(&rng.vec(b * 24, 0.5, 0)),
        }
    }

    fn args(&self, cpu_mask: i32, n_aux: i32, inj_off: i32) -> Vec<Arg> {
        let d = self.dim;
        vec![
            Arg::P(self.a.ptr),
            Arg::P(self.out0.ptr),
            Arg::P(self.xch.ptr),
            Arg::I(d as i32),
            Arg::I(cpu_mask),
            Arg::I(n_aux),
            Arg::I(handoff::y_cpu2(d) as i32),
            Arg::I(handoff::y_cpu3(d) as i32),
            Arg::P(self.h.ptr),
            Arg::I(inj_off),
            Arg::P(self.prev.ptr + 16),
            Arg::P(self.mix.ptr),
        ]
    }

    fn run_old(&self, g: &Gpu, cpu_mask: i32, n_aux: i32, inj_off: i32, k: Kernel) {
        let d = self.dim;
        g.launch(k, ((d as u32).div_ceil(256), self.b as u32, 1), 256, 0, &self.args(cpu_mask, n_aux, inj_off)).unwrap();
    }

    fn run_new(&self, g: &Gpu, cpu_mask: i32, n_aux: i32, inj_off: i32, k: Kernel, block: u32) {
        let d = self.dim;
        let n4 = (d / 4) as u32;
        g.launch(k, (n4.div_ceil(block), self.b as u32, 1), block, 0, &self.args(cpu_mask, n_aux, inj_off)).unwrap();
    }

    fn copy_to(&self, g: &Gpu, dst: &CombFix) {
        let n = self.dim;
        g.htod_sync(dst.a.ptr, &g.download::<f32>(self.a.ptr, self.b * n).unwrap()).unwrap();
        g.htod_sync(dst.h.ptr, &g.download::<f32>(self.h.ptr, self.b * HC * n).unwrap()).unwrap();
    }
}

#[test]
fn combine_post_rows16a_is_combine_post_rows() {
    let (_lock, g) = gpu0();
    let old = g.kernel("combine_post_rows").unwrap();
    let new = g.kernel("combine_post_rows16a").unwrap();
    let mut cases = 0;
    // (cpu_mask, n_aux, inj_slot): inj_slot 0 = no injection, else 2 = y_cpu2, 3 = y_cpu3
    let combos = [
        (0i32, 0i32, 0i32),
        (1, 0, 0),
        (1, 1, 0),
        (1, 1, 2),
        (2, 0, 3),
        (4, 1, 2),
        (5, 0, 0),
        (6, 1, 2),
        (7, 2, 0),
        (7, 2, 2),
        (7, 2, 3),
    ];
    for b in [1usize, 4, 8, 32] {
        for kind in [0u32, 1, 2] {
            let seed = 0xc0f1_0000_0000_0001u64 ^ ((b as u64) << 8) ^ kind as u64;
            let u = CombFix::new(&g, b, DIM, kind, seed);
            let f = CombFix::new(&g, b, DIM, kind, seed);
            for &(cpu_mask, n_aux, inj_slot) in &combos {
                let inj_off = match inj_slot {
                    0 => -1,
                    2 => handoff::y_cpu2(DIM) as i32,
                    _ => handoff::y_cpu3(DIM) as i32,
                };
                let n = b * DIM;
                for block in [64u32, 256] {
                    u.copy_to(&g, &f);
                    u.run_old(&g, cpu_mask, n_aux, inj_off, old);
                    f.run_new(&g, cpu_mask, n_aux, inj_off, new, block);
                    g.sync().unwrap();
                    same(&format!("combine16a B {b} kind {kind} mask {cpu_mask} n_aux {n_aux} inj {inj_slot} (block {block}): a"), &words(&g, &u.a, n), &words(&g, &f.a, n));
                    same(&format!("combine16a B {b} kind {kind} mask {cpu_mask} n_aux {n_aux} inj {inj_slot} (block {block}): h"), &words(&g, &u.h, n * HC), &words(&g, &f.h, n * HC));
                    cases += 1;
                }
            }
        }
    }
    // dims that are not a multiple of the block's 4 elements a thread count (blocks with tails / fewer threads than a block)
    for dim in [516usize, 100usize, 4096] {
        for kind in [0u32, 1, 2] {
            let seed = 0xc0f1_0000_d1_0000u64 ^ ((dim as u64) << 4) ^ kind as u64;
            let u = CombFix::new(&g, 4, dim, kind, seed);
            let f = CombFix::new(&g, 4, dim, kind, seed);
            for &(cpu_mask, n_aux, inj_slot) in &[(7i32, 2i32, 2i32), (1, 1, 0)] {
                let inj_off = if inj_slot == 0 { -1 } else { handoff::y_cpu2(dim) as i32 };
                u.copy_to(&g, &f);
                u.run_old(&g, cpu_mask, n_aux, inj_off, old);
                f.run_new(&g, cpu_mask, n_aux, inj_off, new, 64);
                g.sync().unwrap();
                let n = 4 * dim;
                same(&format!("combine16a dim {dim} kind {kind} mask {cpu_mask} n_aux {n_aux} inj {inj_slot}: a"), &words(&g, &u.a, n), &words(&g, &f.a, n));
                same(&format!("combine16a dim {dim} kind {kind} mask {cpu_mask} n_aux {n_aux} inj {inj_slot}: h"), &words(&g, &u.h, n * HC), &words(&g, &f.h, n * HC));
                cases += 1;
            }
        }
    }
    eprintln!("combine_post_rows16a: {cases} cases, every a and h word bit-identical to combine_post_rows");
}

#[test]
fn combine_post_rows16a_unaligned_fallback() {
    // the host's gate (gpumodel::combine_post_rows16a_fits): aligned model shape takes 16a; dim % 4 != 0, any array or
    // exchange slot off 16 bytes keeps combine_post_rows
    let d = DIM;
    let base = 0x10_0000u64;
    let (c2, c3) = (handoff::y_cpu2(d), handoff::y_cpu3(d));
    let inj = handoff::y_cpu2(d) as i32;
    assert!(dsx::gpumodel::combine_post_rows16a_fits(d, base, base + 1024, base + 4096, base + 2048, 1, c2, c3, inj));
    assert!(dsx::gpumodel::combine_post_rows16a_fits(d, base, base, base, base, 0, c2, c3, -1), "no aux, no injection");
    assert!(!dsx::gpumodel::combine_post_rows16a_fits(d + 2, base, base, base, base, 1, c2, c3, inj), "dim % 4 != 0");
    assert!(!dsx::gpumodel::combine_post_rows16a_fits(d + 1, base, base, base, base, 1, c2, c3, inj), "dim % 4 != 0");
    assert!(!dsx::gpumodel::combine_post_rows16a_fits(d, base + 4, base, base, base, 1, c2, c3, inj), "a off 16 bytes");
    assert!(!dsx::gpumodel::combine_post_rows16a_fits(d, base, base + 8, base, base, 1, c2, c3, inj), "out0 off 16 bytes");
    assert!(!dsx::gpumodel::combine_post_rows16a_fits(d, base, base, base + 4, base, 1, c2, c3, inj), "xch off 16 bytes");
    assert!(!dsx::gpumodel::combine_post_rows16a_fits(d, base, base, base, base + 12, 1, c2, c3, inj), "h off 16 bytes");
    assert!(!dsx::gpumodel::combine_post_rows16a_fits(d, base, base, base, base, 1, c2, c3, 12), "inj part off 16 bytes");
    assert!(!dsx::gpumodel::combine_post_rows16a_fits(d, base, base, base, base, 1, c2 + 4, c3, inj), "cpu2_off off 16 bytes");
    eprintln!("combine_post_rows16a gate: aligned accepted; dim % 4 != 0 and misaligned arrays/slots rejected (combine_post_rows runs)");
}

#[test]
#[ignore]
fn combine_post_rows16a_cost() {
    let (_lock, g) = gpu0();
    let old = g.kernel("combine_post_rows").unwrap();
    let new = g.kernel("combine_post_rows16a").unwrap();
    let f = CombFix::new(&g, 8, DIM, 0, 0xc0f1_57a2);
    // warm-up: back-to-back launches for 12 s so the card is out of its idle P-state
    let t0 = std::time::Instant::now();
    while t0.elapsed().as_secs_f64() < 12.0 {
        for b in [8u32, 4, 1] {
            g.launch(old, ((DIM as u32).div_ceil(256), b, 1), 256, 0, &f.args(1, 1, -1)).unwrap();
            g.launch(new, (((DIM / 4) as u32).div_ceil(64), b, 1), 64, 0, &f.args(1, 1, -1)).unwrap();
        }
    }
    g.sync().unwrap();
    eprintln!("combine_post_rows16a: dim {DIM}, block 256 (old) vs 64 / 128 / 256 (16a)");
    for (what, cpu_mask, n_aux, inj) in [("model (cpu_mask 1 + 1 aux = 327 KB PHB)", 1i32, 1i32, -1i32), ("worst (cpu_mask 7 + 2 aux + inj)", 7, 2, handoff::y_cpu2(DIM) as i32)] {
        for b in [1usize, 4, 8] {
            let t = CombFix::new(&g, b, DIM, 0, 0xc0f1_57a2);
            t.copy_to(&g, &f);
            let args = t.args(cpu_mask, n_aux, inj);
            let old_us = median_us(&g, 25, 10, || {
                g.launch(old, ((DIM as u32).div_ceil(256), b as u32, 1), 256, 0, &args).unwrap();
            });
            let phb_kb = (b * DIM * 4) as f64 / 1024.0 * (cpu_mask.count_ones() as f64 + n_aux as f64 + if inj >= 0 { 1.0 } else { 0.0 });
            eprint!("  {what} B={b}: old {old_us:6.2} us ({:.1} GB/s PHB)", phb_kb * 1e3 / 1024.0 / old_us);
            for blk in [64u32, 128, 256] {
                let gx = ((DIM / 4) as u32).div_ceil(blk);
                let us = median_us(&g, 25, 10, || {
                    g.launch(new, (gx, b as u32, 1), blk, 0, &args).unwrap();
                });
                eprint!(" | 16a b{blk} {us:6.2} us ({:.1} GB/s, {:.2}x)", phb_kb * 1e3 / 1024.0 / us, old_us / us);
            }
            eprintln!();
        }
    }
}
