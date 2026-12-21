#![cfg(feature = "cuda")]
//! Wave 14A on the device: the batched attention's 32-row split partition (the split partials halved, kernels unchanged) and the grouped
//! `hc_part_fin14a` kernel (`nvidia/src/kernels/wave10a_kernels.cuh`), against the originals they stand beside.
//!
//! * `hc_part_fin14a_is_the_original`: `hc_part_fin14a` (4 groups of 8 dots, grid x 4) against `hc_part_fin` (grid x 25) at B = 1..32,
//!   dim 256 / 1024 / 5120 and S = 8 (plus S = 4 and 16 at dim 1024), plain and edge values, two launches in a row so the arrival counter
//!   is reused: every partial and mix word identical, the counters back at zero after each launch.
//! * `batched_attention_split_partition_parity`: `sparse_attn_tile75_batch` + `sparse_attn_merge_rf_batch12c` at 640 / 320 / 256 / 128
//!   rows with the 32-row split count (`ceil(rows / 32)`: 20, 10, 8, 4) against the 16-row count (40, 20, 16, 8): the online-softmax
//!   partitions differ only in the last bits (nrms asserted below 2e-3 after the fake-FP8 round, printed).
//! * `batched_attention_s20_matches_single_stream`: the batched kernel at mixed split counts (S = 20 with two 16-row passes a split,
//!   S = 16 and 12 with one) writes the single-stream `sparse_attn_tile75`'s partials bit for bit.
//! * `attention_split_cost` (ignored: `-- --ignored --nocapture`): tile + merge microseconds a layer at B = 1, 4, 8 and S = 8, 16, 20, 40,
//!   and over 40 layers.
//! * `hc_part_fin_cost` (ignored): `hc_part_fin` against `hc_part_fin14a` at B = 1, 4, 8, dim 5120, S = 8, and over 80 calls a step.
//!
//! `cargo test --release --features cuda --test gpu_wave14a -- --include-ignored --nocapture --test-threads=1` on the rig (one thread: the
//! cost tests must not share the GPU with the others).
use dsx::gpu::*;
use half::bf16;

const HD: usize = 512;
const RD: usize = 64;
const W: usize = 128;
/// splits a stream's partial slot holds (ATTN_SPLITS_MAIN)
const SLOTS: usize = 64;

/// The tests of this file share one GPU and the cost tests time kernels: each takes this lock first.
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
    /// uniform in [0, 1)
    fn unif(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// uniform in (-scale, scale)
    fn sym(&mut self, scale: f32) -> f32 {
        (self.unif() * 2.0 - 1.0) * scale
    }
}

/// `BatchAttn` of batch32_kernels.cuh (`AttnDesc` of gpumodel/batch.rs): three pointers, four ints, 40 bytes
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct BatchAttn {
    win: u64,
    comp: u64,
    comp_idx: u64,
    k: i32,
    s: i32,
    pos: i32,
    pad: i32,
}
const _: () = assert!(std::mem::size_of::<BatchAttn>() == 40);

fn freqs() -> Vec<f32> {
    (0..RD / 2).map(|p| 1.0f32 / 10000f32.powf(p as f32 / (RD / 2) as f32)).collect()
}

fn bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// relative L2 difference ||a - b|| / ||b||
fn nrms(a: &[f32], b: &[f32]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num / den.max(1e-30)).sqrt() as f32
}

#[test]
fn hc_part_fin14a_is_the_original() {
    let (_one_at_a_time, g) = gpu0();
    let (old, new) = (g.kernel("hc_part_fin").unwrap(), g.kernel("hc_part_fin14a").unwrap());
    let mut rng = Rng(0x14a0_5e11_7a11_0001);
    // (dim, S, batches)
    let cfgs: &[(usize, usize, &[usize])] = &[(256, 8, &[1, 2, 3, 8, 32]), (1024, 8, &[1, 4, 16]), (1024, 4, &[2, 9]), (1024, 16, &[2]), (5120, 8, &[1, 4, 8, 32])];
    let mut cases = 0;
    for &(dim, s, bs) in cfgs {
        let hcd = 4 * dim;
        for &b in bs {
            for kind in 0..2 {
                let mut v = |n: usize, scale: f32| -> Vec<f32> {
                    (0..n)
                        .map(|_| {
                            if kind == 1 && rng.unif() < 0.05 {
                                match rng.next() % 4 {
                                    0 => 0.0,
                                    1 => -0.0,
                                    2 => rng.sym(1e-40),
                                    _ => rng.sym(1e4),
                                }
                            } else {
                                rng.sym(scale)
                            }
                        })
                        .collect()
                };
                let fnv = v(24 * hcd, 0.05);
                let h = v(b * hcd, 1.0);
                let (scale, base) = (v(3, 0.5), v(24, 0.5));
                let (fd, hdev, sd, bd) = (g.upload(&fnv).unwrap(), g.upload(&h).unwrap(), g.upload(&scale).unwrap(), g.upload(&base).unwrap());
                let (pa, pb) = (g.alloc_zeroed(b * 25 * s * 4).unwrap(), g.alloc_zeroed(b * 25 * s * 4).unwrap());
                let (ma, mb) = (g.alloc_zeroed(b * 24 * 4).unwrap(), g.alloc_zeroed(b * 24 * 4).unwrap());
                let (ca, cb) = (g.alloc_zeroed(b * 4).unwrap(), g.alloc_zeroed(b * 4).unwrap());
                for rep in 0..2 {
                    for (k, grid_x, part, mixes, cnt) in [(old, 25u32, &pa, &ma, &ca), (new, 4u32, &pb, &mb, &cb)] {
                        g.launch(
                            k,
                            (grid_x, b as u32, s as u32),
                            256,
                            0,
                            &[
                                Arg::P(fd.ptr),
                                Arg::P(hdev.ptr),
                                Arg::P(part.ptr),
                                Arg::I(hcd as i32),
                                Arg::I(s as i32),
                                Arg::F(1e-6),
                                Arg::P(sd.ptr),
                                Arg::P(bd.ptr),
                                Arg::F(1e-6),
                                Arg::I(20),
                                Arg::P(mixes.ptr),
                                Arg::P(cnt.ptr),
                            ],
                        )
                        .unwrap();
                    }
                    g.sync().unwrap();
                    let (wa, wb): (Vec<f32>, Vec<f32>) = (g.download(ma.ptr, b * 24).unwrap(), g.download(mb.ptr, b * 24).unwrap());
                    assert!(bits(&wa, &wb), "dim {dim} S {s} B {b} kind {kind} rep {rep}: mixes differ");
                    let (qa, qb): (Vec<f32>, Vec<f32>) = (g.download(pa.ptr, b * 25 * s).unwrap(), g.download(pb.ptr, b * 25 * s).unwrap());
                    assert!(bits(&qa, &qb), "dim {dim} S {s} B {b} kind {kind} rep {rep}: partials differ");
                    let ca_v: Vec<u32> = g.download(ca.ptr, b).unwrap();
                    let cb_v: Vec<u32> = g.download(cb.ptr, b).unwrap();
                    assert!(ca_v.iter().all(|&x| x == 0) && cb_v.iter().all(|&x| x == 0), "dim {dim} B {b} rep {rep}: counters not back at zero");
                    cases += 1;
                }
            }
        }
    }
    eprintln!("hc_part_fin14a: {cases} launches of both kernels, every partial and mix word identical, counters back at zero");
}

/// Attention inputs for one launch: per stream a window ring, a compressed cache of `ks[t]` rows, window and compressed row indices,
/// queries and sinks.
struct AttnFixture {
    q: Buf,
    wi: Buf,
    win: Vec<Buf>,
    comp: Vec<Buf>,
    ci: Vec<Buf>,
    sinks: Buf,
    freqs: Buf,
}

impl AttnFixture {
    fn new(g: &Gpu, rng: &mut Rng, b: usize, h: usize, ks: &[usize]) -> Self {
        let q: Vec<f32> = (0..b * h * HD).map(|_| rng.sym(2.0)).collect();
        let q = g.upload(&q).unwrap();
        let mut wi = vec![-1i32; b * 256];
        let (mut win, mut comp, mut ci) = (vec![], vec![], vec![]);
        for t in 0..b {
            for i in 0..W {
                // a permuted ring order, with a few invalid slots
                wi[t * 256 + i] = if (i * 7 + t) % 23 == 0 { -1 } else { ((i * 7 + t) % W) as i32 };
            }
            let wv: Vec<bf16> = (0..W * HD).map(|_| bf16::from_f32(rng.sym(2.0))).collect();
            win.push(g.upload(&wv).unwrap());
            if ks[t] > 0 {
                let cv: Vec<bf16> = (0..ks[t] * HD).map(|_| bf16::from_f32(rng.sym(2.0))).collect();
                let civ: Vec<i32> = (0..ks[t]).map(|i| if i % 29 == 0 { -1 } else { i as i32 }).collect();
                comp.push(g.upload(&cv).unwrap());
                ci.push(g.upload(&civ).unwrap());
            } else {
                comp.push(g.alloc_zeroed(4).unwrap());
                ci.push(g.alloc_zeroed(4).unwrap());
            }
        }
        let wi = g.upload(&wi).unwrap();
        let sinks = g.upload(&(0..h).map(|_| rng.sym(2.0)).collect::<Vec<f32>>()).unwrap();
        let freqs = g.upload(&freqs()).unwrap();
        AttnFixture { q, wi, win, comp, ci, sinks, freqs }
    }

    fn descs(&self, b: usize, ks: &[usize], ss: &[usize], pos0: i32) -> Vec<BatchAttn> {
        (0..b)
            .map(|t| BatchAttn {
                win: self.win[t].ptr,
                comp: if ks[t] > 0 { self.comp[t].ptr } else { 0 },
                comp_idx: if ks[t] > 0 { self.ci[t].ptr } else { 0 },
                k: ks[t] as i32,
                s: ss[t] as i32,
                pos: pos0 + t as i32,
                pad: 0,
            })
            .collect()
    }
}

/// Run `sparse_attn_tile75_batch` + `sparse_attn_merge_rf_batch12c` for `s` splits and return the merged output `o` [b][h][hd]
fn run_tile_merge(g: &Gpu, f: &AttnFixture, b: usize, h: usize, ks: &[usize], s: usize) -> Vec<f32> {
    let (tile, merge) = (g.kernel("sparse_attn_tile75_batch").unwrap(), g.kernel("sparse_attn_merge_rf_batch12c").unwrap());
    let _ = g.set_smem_carveout(tile, 100);
    let descs = g.upload(&f.descs(b, ks, &vec![s; b], 37)).unwrap();
    let part_ld = SLOTS * h * (HD + 2);
    let part = g.alloc_zeroed(b * part_ld * 4).unwrap();
    let o = g.alloc_zeroed(b * h * HD * 4).unwrap();
    let scale = 1.0f32 / (HD as f32).sqrt();
    g.launch(
        tile,
        (b as u32, (h / 16) as u32, s as u32),
        256,
        0,
        &[
            Arg::P(f.q.ptr),
            Arg::P(f.wi.ptr),
            Arg::I(256),
            Arg::I(W as i32),
            Arg::P(part.ptr),
            Arg::I(part_ld as i32),
            Arg::P(descs.ptr),
            Arg::I(h as i32),
            Arg::I(HD as i32),
            Arg::F(scale),
        ],
    )
    .unwrap();
    g.launch(
        merge,
        (b as u32, h as u32, 1),
        (HD / 2) as u32,
        0,
        &[
            Arg::P(part.ptr),
            Arg::I(part_ld as i32),
            Arg::P(f.sinks.ptr),
            Arg::P(o.ptr),
            Arg::I(h as i32),
            Arg::I(HD as i32),
            Arg::P(f.freqs.ptr),
            Arg::I(RD as i32),
            Arg::P(descs.ptr),
        ],
    )
    .unwrap();
    g.sync().unwrap();
    g.download(o.ptr, b * h * HD).unwrap()
}

#[test]
fn batched_attention_split_partition_parity() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping batched attention parity on sm_{}", g.arch);
        return;
    }
    let mut rng = Rng(0x14a0_5e11_7a11_0002);
    let (h, b) = (64usize, 4usize);
    // rows = W + K and the partition split counts: 16-row (attn_splits) against 32-row (Wave 14A)
    for (k, s16, s32) in [(512usize, 40usize, 20usize), (192, 20, 10), (128, 16, 8), (0, 8, 4)] {
        let ks = [k; 4];
        let f = AttnFixture::new(&g, &mut rng, b, h, &ks);
        let o16 = run_tile_merge(&g, &f, b, h, &ks, s16);
        let o32 = run_tile_merge(&g, &f, b, h, &ks, s32);
        let err = nrms(&o32, &o16);
        let fin = o16.iter().chain(o32.iter()).all(|x| x.is_finite());
        eprintln!("rows {} (K {k}): 32-row splits S={s32} against 16-row S={s16}: nrms {err:.3e}, finite {fin}", W + k);
        assert!(fin, "K {k}: non-finite attention output");
        assert!(err < 2e-3, "K {k}: 32-row partition output deviates from the 16-row partition: nrms {err:.3e}");
    }
}

#[test]
fn batched_attention_s20_matches_single_stream() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping single-stream attention parity on sm_{}", g.arch);
        return;
    }
    let (one, bat) = (g.kernel("sparse_attn_tile75").unwrap(), g.kernel("sparse_attn_tile75_batch").unwrap());
    g.bind();
    let _ = g.set_smem_carveout(one, 100);
    let _ = g.set_smem_carveout(bat, 100);
    let mut rng = Rng(0x14a0_5e11_7a11_0003);
    let (h, b) = (64usize, 3usize);
    // rows = 640 / 256 / 180: S = 20 / 16 / 12 (S = 20 is the two-pass split of Wave 14A; 16 and 12 are the one-pass 16-row partitions)
    let ks = [512usize, 128, 52];
    let ss = [20usize, 16, 12];
    let f = AttnFixture::new(&g, &mut rng, b, h, &ks);
    let descs = f.descs(b, &ks, &ss, 0);
    let descs_d = g.upload(&descs).unwrap();
    let part_ld = SLOTS * h * (HD + 2);
    let part_bat = g.alloc_zeroed(b * part_ld * 4).unwrap();
    let part_one = g.alloc_zeroed(b * part_ld * 4).unwrap();
    let scale = 1.0f32 / (HD as f32).sqrt();
    g.launch(
        bat,
        (b as u32, (h / 16) as u32, 20),
        256,
        0,
        &[
            Arg::P(f.q.ptr),
            Arg::P(f.wi.ptr),
            Arg::I(256),
            Arg::I(W as i32),
            Arg::P(part_bat.ptr),
            Arg::I(part_ld as i32),
            Arg::P(descs_d.ptr),
            Arg::I(h as i32),
            Arg::I(HD as i32),
            Arg::F(scale),
        ],
    )
    .unwrap();
    for t in 0..b {
        let d = descs[t];
        g.launch(
            one,
            (1, (h / 16) as u32, d.s as u32),
            256,
            0,
            &[
                Arg::P(f.q.ptr + (t * h * HD * 4) as u64),
                Arg::P(d.win),
                Arg::P(f.wi.ptr + (t * 256 * 4) as u64),
                Arg::I(W as i32),
                Arg::P(d.comp),
                Arg::P(d.comp_idx),
                Arg::I(d.k),
                Arg::P(part_one.ptr + (t * part_ld * 4) as u64),
                Arg::I(h as i32),
                Arg::I(HD as i32),
                Arg::F(scale),
            ],
        )
        .unwrap();
    }
    g.sync().unwrap();
    let (a, bb): (Vec<f32>, Vec<f32>) = (g.download(part_one.ptr, b * part_ld).unwrap(), g.download(part_bat.ptr, b * part_ld).unwrap());
    assert!(bits(&a, &bb), "S=20/16/12: the batched attention's partials differ from the single-stream launches");
    eprintln!("batched attention S=20/16/12: batched partials bit-identical to the single-stream launches");
}

/// Microseconds a call of `f` takes on the stream: the median over `n` runs of `reps` back to back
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

#[test]
#[ignore]
fn attention_split_cost() {
    let (_one_at_a_time, g) = gpu0();
    let mut rng = Rng(0x14a0_5e11_7a11_0004);
    let (h, w) = (64usize, W);
    let ks = [512usize; 8];
    let f = AttnFixture::new(&g, &mut rng, 8, h, &ks);
    let part_ld = SLOTS * h * (HD + 2);
    let scale = 1.0f32 / (HD as f32).sqrt();
    let (tile, merge) = (g.kernel("sparse_attn_tile75_batch").unwrap(), g.kernel("sparse_attn_merge_rf_batch12c").unwrap());
    let _ = g.set_smem_carveout(tile, 100);
    let part = g.alloc_zeroed(8 * part_ld * 4).unwrap();
    let o = g.alloc_zeroed(8 * h * HD * 4).unwrap();
    for b in [1usize, 4, 8] {
        for s in [8usize, 16, 20, 40] {
            let descs = g.upload(&f.descs(b, &ks, &vec![s; b], 37)).unwrap();
            let tile_f = || {
                g.launch(
                    tile,
                    (b as u32, (h / 16) as u32, s as u32),
                    256,
                    0,
                    &[
                        Arg::P(f.q.ptr),
                        Arg::P(f.wi.ptr),
                        Arg::I(256),
                        Arg::I(w as i32),
                        Arg::P(part.ptr),
                        Arg::I(part_ld as i32),
                        Arg::P(descs.ptr),
                        Arg::I(h as i32),
                        Arg::I(HD as i32),
                        Arg::F(scale),
                    ],
                )
                .unwrap()
            };
            let merge_f = || {
                g.launch(
                    merge,
                    (b as u32, h as u32, 1),
                    (HD / 2) as u32,
                    0,
                    &[
                        Arg::P(part.ptr),
                        Arg::I(part_ld as i32),
                        Arg::P(f.sinks.ptr),
                        Arg::P(o.ptr),
                        Arg::I(h as i32),
                        Arg::I(HD as i32),
                        Arg::P(f.freqs.ptr),
                        Arg::I(RD as i32),
                        Arg::P(descs.ptr),
                    ],
                )
                .unwrap()
            };
            let tt = median_us(&g, 30, 20, || tile_f());
            let tm = median_us(&g, 30, 20, || merge_f());
            let both = median_us(&g, 30, 20, || {
                tile_f();
                merge_f();
            });
            let part_mb = b as f64 * s as f64 * h as f64 * (HD + 2) as f64 * 4.0 / 1e6;
            eprintln!(
                "B {b} S {s}: tile {tt:.1} us + merge {tm:.1} us = {both:.1} us a layer ({part_mb:.1} MB of partials); over 40 layers {:.2} ms",
                both * 40.0 / 1e3
            );
        }
    }
}

#[test]
#[ignore]
fn hc_part_fin_cost() {
    let (_one_at_a_time, g) = gpu0();
    let (old, new) = (g.kernel("hc_part_fin").unwrap(), g.kernel("hc_part_fin14a").unwrap());
    let mut rng = Rng(0x14a0_5e11_7a11_0005);
    let (dim, s) = (5120usize, 8usize);
    let hcd = 4 * dim;
    let fnv: Vec<f32> = (0..24 * hcd).map(|_| rng.sym(0.05)).collect();
    let fd = g.upload(&fnv).unwrap();
    let scale = g.upload(&(0..3).map(|_| rng.sym(0.5)).collect::<Vec<f32>>()).unwrap();
    let base = g.upload(&(0..24).map(|_| rng.sym(0.5)).collect::<Vec<f32>>()).unwrap();
    for b in [1usize, 4, 8] {
        let h: Vec<f32> = (0..b * hcd).map(|_| rng.sym(1.0)).collect();
        let hdev = g.upload(&h).unwrap();
        let (part, mixes, cnt) = (g.alloc_zeroed(b * 25 * s * 4).unwrap(), g.alloc_zeroed(b * 24 * 4).unwrap(), g.alloc_zeroed(b * 4).unwrap());
        for (name, k, gx) in [("hc_part_fin", old, 25u32), ("hc_part_fin14a", new, 4u32)] {
            let t = median_us(&g, 50, 20, || {
                g.launch(
                    k,
                    (gx, b as u32, s as u32),
                    256,
                    0,
                    &[
                        Arg::P(fd.ptr),
                        Arg::P(hdev.ptr),
                        Arg::P(part.ptr),
                        Arg::I(hcd as i32),
                        Arg::I(s as i32),
                        Arg::F(1e-6),
                        Arg::P(scale.ptr),
                        Arg::P(base.ptr),
                        Arg::F(1e-6),
                        Arg::I(20),
                        Arg::P(mixes.ptr),
                        Arg::P(cnt.ptr),
                    ],
                )
                .unwrap()
            });
            eprintln!("B {b} dim {dim}: {name} {t:.1} us a call; over 80 calls a step {:.2} ms", t * 80.0 / 1e3);
        }
    }
}
