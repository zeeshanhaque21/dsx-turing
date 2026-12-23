#![cfg(feature = "cuda")]
//! Wave 18B on the device: every kernel behind `DSX_WAVE18B` (`grid`, `compb`, `topkb`) checked bit for bit against the
//! kernel it replaces, and timed isolated.
//!
//! * `hc_post_grid_is_hc_post`: `hc_post_grid` (grid (ceil(d / 256), B), block 256) against `hc_post` (grid (B, 1)) at
//!   B = 1, 3, 4, 8, d = 5120 / 4096 / 516 / 100 / 1, plain and edge values (zeros, subnormals, huge, inf, NaN).
//! * `round_act_f16_wide_is_round_act_f16`: `round_act_f16_b512` / `_b1024` (float4 rounding, block 512 / 1024) against
//!   `round_act_f16` (block 256): x, the f16 rows and the inverse scales bit-identical.
//! * `swiglu_act_f16_wide_is_swiglu_act_f16`: `swiglu_act_f16_b512` / `_b1024` against `swiglu_act_f16`: h, the f16 rows
//!   and scales bit-identical.
//! * `q6k_act_f16_75_wide_is_q6k_act_f16_75`: `q6k_act_f16_75_b512` / `_b1024` against `q6k_act_f16_75`: f16 rows and
//!   scales bit-identical (row sizes 32768 .. 64, edge values).
//! * `rope_pos_grid_is_rope_pos`: `rope_pos_grid` (grid (rows, splits), block 256 / 128) against `rope_pos` (grid (rows, 1)) at
//!   the q (64 heads, hd 512) and indexer (32 heads, id 128) shapes, inverse on and off.
//! * `gemv_q8r_sk1_batch_is_gemv_q8r_sk1`: `gemv_q8r_sk1_batch` (up to 8 streams a launch) against one `gemv_q8r_sk1` a
//!   stream at several (rows, k) shapes (incl. k not a multiple of the 512-wide segment), 1..8 streams, edge inputs.
//! * `topk_level_batch_is_topk_level`: `TopK::batch` (`topk_level_batch`) against `TopK::topk` / `TopK::blocks` per stream,
//!   mixed row lengths, masks, ties, all -inf, padded outputs, plus the `batch_ok` gate.
//! * `wave18b_cost` (ignored: `-- --ignored --nocapture`): isolated microseconds of each original kernel against its Wave
//!   18B replacement at the Maya-XS batched shapes (and the tiny grid-1 kernels' launch floor).
//!
//! `cargo test --release --features cuda --test gpu_wave18b -- --include-ignored --nocapture --test-threads=1` on the rig.
use dsx::gpu::*;
use dsx::topk::{batch_ok, BatchRow, Rows, TopK, BATCH_PACK, CHUNK};
use half::f16;

/// The tests of this file share one GPU and time kernels: each takes this lock first.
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
                return sgn * 2f32.powi(70 + (self.unif() * 50.0) as i32);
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

/// compare device buffer words (bit patterns) and report the first difference
fn same(what: &str, want: &[u32], got: &[u32]) {
    assert_eq!(want.len(), got.len(), "{what}: lengths");
    if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
        panic!("{what}: word {i} of {}: old {:#010x}, new {:#010x}", want.len(), want[i], got[i]);
    }
}

fn words(g: &Gpu, ptr: u64, n: usize) -> Vec<u32> {
    g.download::<u32>(ptr, n).unwrap()
}

/// median microseconds of one bounded launch group (wave16a's harness): 10 warm-up calls, then `n` timed groups of `reps`
fn median_us(g: &Gpu, n: usize, reps: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..10 {
        f();
    }
    g.sync().unwrap();
    let mut v = Vec::with_capacity(n);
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

// ---------------------------------------------------------------- hc_post_grid

#[test]
fn hc_post_grid_is_hc_post() {
    let (_one_at_a_time, g) = gpu0();
    let kb = g.kernel("hc_post").unwrap();
    let kg = g.kernel("hc_post_grid").unwrap();
    let mut rng = Rng(0x18b0_0001);
    for &(b, d) in &[(1usize, 5120usize), (3, 5120), (8, 5120), (8, 4096), (4, 516), (2, 100), (8, 1)] {
        for kind in 0..3u32 {
            let mixes = rng.vec(b * 24, 0.5, kind);
            let x = rng.vec(b * d, 1.0, kind);
            let h0 = rng.vec(b * 4 * d, 1.0, kind);
            let (dm, dx) = (g.upload(&mixes).unwrap(), g.upload(&x).unwrap());
            let (hb, hg) = (g.upload(&h0).unwrap(), g.upload(&h0).unwrap());
            g.launch(kb, (b as u32, 1, 1), 256, 0, &[Arg::P(hb.ptr), Arg::P(dx.ptr), Arg::P(dm.ptr), Arg::I(d as i32)]).unwrap();
            g.launch(
                kg,
                ((d as u32).div_ceil(256), b as u32, 1),
                256,
                0,
                &[Arg::P(hg.ptr), Arg::P(dx.ptr), Arg::P(dm.ptr), Arg::I(d as i32)],
            )
            .unwrap();
            let want = words(&g, hb.ptr, b * 4 * d);
            let got = words(&g, hg.ptr, b * 4 * d);
            same(&format!("hc_post_grid b={b} d={d} kind={kind}"), &want, &got);
        }
    }
}

// ---------------------------------------------------------------- round_act_f16 (block 512 / 1024, float4)

#[test]
fn round_act_f16_wide_is_round_act_f16() {
    let (_one_at_a_time, g) = gpu0();
    let kb = g.kernel("round_act_f16").unwrap();
    let mut rng = Rng(0x18b0_0002);
    for &(t, ldx) in &[(8usize, 8192usize), (8, 5120), (4, 1280), (1, 256), (8, 8)] {
        for kind in 0..3u32 {
            let x0 = rng.vec(t * ldx, 1.0, kind);
            let ybytes = t * ldx * 2 + t * 4;
            for (kn, block) in [("round_act_f16_b512", 512u32), ("round_act_f16_b1024", 1024u32)] {
                let kw = g.kernel(kn).unwrap();
                let (xb, xw) = (g.upload(&x0).unwrap(), g.upload(&x0).unwrap());
                let (yb, yw) = (g.alloc_zeroed(ybytes + 64).unwrap(), g.alloc_zeroed(ybytes + 64).unwrap());
                let args = |x: u64, y: u64| vec![Arg::P(x), Arg::P(y), Arg::I(ldx as i32)];
                g.launch(kb, (t as u32, 1, 1), 256, 0, &args(xb.ptr, yb.ptr)).unwrap();
                g.launch(kw, (t as u32, 1, 1), block, 0, &args(xw.ptr, yw.ptr)).unwrap();
                same(&format!("{kn} x t={t} ldx={ldx} kind={kind}"), &words(&g, xb.ptr, t * ldx), &words(&g, xw.ptr, t * ldx));
                let n = (ybytes + 64) / 4;
                same(&format!("{kn} y t={t} ldx={ldx} kind={kind}"), &words(&g, yb.ptr, n), &words(&g, yw.ptr, n));
            }
        }
    }
}

// ---------------------------------------------------------------- swiglu_act_f16 (block 512 / 1024, float4)

#[test]
fn swiglu_act_f16_wide_is_swiglu_act_f16() {
    let (_one_at_a_time, g) = gpu0();
    let kb = g.kernel("swiglu_act_f16").unwrap();
    let mut rng = Rng(0x18b0_0003);
    for &(t, inter) in &[(8usize, 2304usize), (4, 512), (1, 64), (8, 16)] {
        for &lim in &[7.0f32, 0.5] {
            for kind in 0..3u32 {
                let g0 = rng.vec(t * inter, 1.0, kind);
                let u0 = rng.vec(t * inter, 1.0, kind);
                let ybytes = t * inter * 2 + t * 4;
                for (kn, block) in [("swiglu_act_f16_b512", 512u32), ("swiglu_act_f16_b1024", 1024u32)] {
                    let kw = g.kernel(kn).unwrap();
                    let (dgb, dgw) = (g.upload(&g0).unwrap(), g.upload(&g0).unwrap());
                    let (dub, duw) = (g.upload(&u0).unwrap(), g.upload(&u0).unwrap());
                    let (hb, hw) = (g.alloc_zeroed(t * inter * 4 + 64).unwrap(), g.alloc_zeroed(t * inter * 4 + 64).unwrap());
                    let (yb, yw) = (g.alloc_zeroed(ybytes + 64).unwrap(), g.alloc_zeroed(ybytes + 64).unwrap());
                    let args = |gg: u64, uu: u64, hh: u64, yy: u64| {
                        vec![Arg::P(gg), Arg::P(uu), Arg::I(inter as i32), Arg::P(hh), Arg::P(yy), Arg::I(inter as i32), Arg::F(lim)]
                    };
                    g.launch(kb, (t as u32, 1, 1), 256, 0, &args(dgb.ptr, dub.ptr, hb.ptr, yb.ptr)).unwrap();
                    g.launch(kw, (t as u32, 1, 1), block, 0, &args(dgw.ptr, duw.ptr, hw.ptr, yw.ptr)).unwrap();
                    let nh = (t * inter * 4 + 64) / 4;
                    same(&format!("{kn} h t={t} inter={inter} lim={lim} kind={kind}"), &words(&g, hb.ptr, nh), &words(&g, hw.ptr, nh));
                    let ny = (ybytes + 64) / 4;
                    same(&format!("{kn} y t={t} inter={inter} lim={lim} kind={kind}"), &words(&g, yb.ptr, ny), &words(&g, yw.ptr, ny));
                }
            }
        }
    }
}

// ---------------------------------------------------------------- q6k_act_f16_75 (block 512 / 1024)

#[test]
fn q6k_act_f16_75_wide_is_q6k_act_f16_75() {
    let (_one_at_a_time, g) = gpu0();
    let kb = g.kernel("q6k_act_f16_75").unwrap();
    let mut rng = Rng(0x18b0_0004);
    for &(t, ldx) in &[(8usize, 32768usize), (8, 5120), (4, 1280), (1, 1024), (2, 64)] {
        for kind in 0..3u32 {
            let x0 = rng.vec(t * ldx, 1.0, kind);
            let ybytes = t * ldx * 2 + t * 4;
            for (kn, block) in [("q6k_act_f16_75_b512", 512u32), ("q6k_act_f16_75_b1024", 1024u32)] {
                let kw = g.kernel(kn).unwrap();
                let (xb, xw) = (g.upload(&x0).unwrap(), g.upload(&x0).unwrap());
                let (yb, yw) = (g.alloc_zeroed(ybytes + 64).unwrap(), g.alloc_zeroed(ybytes + 64).unwrap());
                let args = |x: u64, y: u64| vec![Arg::P(x), Arg::P(y), Arg::I(ldx as i32)];
                g.launch(kb, (t as u32, 1, 1), 256, 0, &args(xb.ptr, yb.ptr)).unwrap();
                g.launch(kw, (t as u32, 1, 1), block, 0, &args(xw.ptr, yw.ptr)).unwrap();
                let n = (ybytes + 64) / 4;
                same(&format!("{kn} y t={t} ldx={ldx} kind={kind}"), &words(&g, yb.ptr, n), &words(&g, yw.ptr, n));
            }
        }
    }
}

// ---------------------------------------------------------------- rope_pos_grid

#[test]
fn rope_pos_grid_is_rope_pos() {
    let (_one_at_a_time, g) = gpu0();
    let kb = g.kernel("rope_pos").unwrap();
    let kg = g.kernel("rope_pos_grid").unwrap();
    let mut rng = Rng(0x18b0_0005);
    for &(rows, heads, hd, rd) in &[(8usize, 64usize, 512usize, 64usize), (8, 32, 128, 64), (3, 5, 32, 8), (1, 1, 64, 4)] {
        let ld = heads * hd;
        let half = rd / 2;
        let freqs: Vec<f32> = (0..half).map(|p| 1.0f32 / 10000f32.powf(p as f32 / half as f32)).collect();
        let pos: Vec<i32> = (0..rows).map(|r| [0i32, 1, 17, 256, 1023, 6553, 15999, 42][r % 8]).collect();
        for kind in [0u32, 2] {
            for inverse in [0i32, 1] {
                let x0 = rng.vec(rows * ld, 1.0, kind);
                let (df, dp) = (g.upload(&freqs).unwrap(), g.upload(&pos).unwrap());
                let (xb, xw) = (g.upload(&x0).unwrap(), g.upload(&x0).unwrap());
                let args = |x: u64| {
                    vec![
                        Arg::P(x),
                        Arg::P(df.ptr),
                        Arg::I(heads as i32),
                        Arg::I(hd as i32),
                        Arg::I(rd as i32),
                        Arg::I(ld as i32),
                        Arg::P(dp.ptr),
                        Arg::I(inverse),
                    ]
                };
                g.launch(kb, (rows as u32, 1, 1), 256, 0, &args(xb.ptr)).unwrap();
                for (block, splits) in [(256u32, ((heads * half) as u32).div_ceil(256)), (128, ((heads * half) as u32).div_ceil(128))] {
                    g.launch(kg, (rows as u32, splits, 1), block, 0, &args(xw.ptr)).unwrap();
                    same(
                        &format!("rope_pos_grid rows={rows} heads={heads} hd={hd} rd={rd} block={block} splits={splits} inv={inverse} kind={kind}"),
                        &words(&g, xb.ptr, rows * ld),
                        &words(&g, xw.ptr, rows * ld),
                    );
                    // reset the candidate buffer for the next block size
                    g.htod_sync(xw.ptr, &x0).unwrap();
                }
            }
        }
    }
}

// ---------------------------------------------------------------- gemv_q8r_sk1_batch

/// the eight (x, y) pointer pairs a `gemv_q8r_sk1_batch` launch takes as scalar arguments
fn batch_args(dqs: u64, k: usize, rows: usize, dsc: u64, ns: usize, xy: &[(u64, u64); 8]) -> Vec<Arg> {
    let mut a = vec![Arg::I(ns as i32), Arg::P(dqs), Arg::I(rows as i32), Arg::I(k as i32), Arg::P(dsc)];
    for &(x, y) in xy {
        a.push(Arg::P(x));
        a.push(Arg::P(y));
    }
    a
}

#[test]
fn gemv_q8r_sk1_batch_is_gemv_q8r_sk1() {
    let (_one_at_a_time, g) = gpu0();
    let kb = g.kernel("gemv_q8r_sk1").unwrap();
    let kg = g.kernel("gemv_q8r_sk1_batch").unwrap();
    let mut rng = Rng(0x18b0_0006);
    for &(rows, k) in &[(1usize, 512usize), (4, 544), (7, 1280), (33, 1024), (512, 5120)] {
        let qs: Vec<u8> = (0..rows * k).map(|_| (rng.next() & 0xff) as u8).collect();
        let sc: Vec<u16> = (0..rows * (k / 32))
            .map(|i| {
                let v = if i % 11 == 0 { 0.0 } else { rng.normal(0.05) };
                f16::from_f32(v).to_bits()
            })
            .collect();
        let (dqs, dsc) = (g.upload(&qs).unwrap(), g.upload(&sc).unwrap());
        let stride = (rows + 3) / 4 * 4 + 4; // words a stream's y buffer holds, with a 4-word sentinel gap
        let sentinel = 0x5a5a_5a5au32;
        for &ns in &[1usize, 2, 5, 8] {
            for kind in [0u32, 2] {
                let xv: Vec<f32> = (0..ns * k).map(|_| rng.val(0.5, kind)).collect();
                let dx = g.upload(&xv).unwrap();
                let (yb, yw) = (g.upload(&vec![sentinel; ns * stride]).unwrap(), g.upload(&vec![sentinel; ns * stride]).unwrap());
                for t in 0..ns {
                    let xt = dx.ptr + (t * k * 4) as u64;
                    let yt = yb.ptr + (t * stride * 4) as u64;
                    g.launch(
                        kb,
                        (rows as u32, 1, 1),
                        128,
                        0,
                        &[Arg::P(dqs.ptr), Arg::P(xt), Arg::P(yt), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dsc.ptr)],
                    )
                    .unwrap();
                }
                let mut xy = [(0u64, 0u64); 8];
                for t in 0..ns {
                    xy[t] = (dx.ptr + (t * k * 4) as u64, yw.ptr + (t * stride * 4) as u64);
                }
                g.launch(kg, (rows as u32, ns as u32, 1), 128, 0, &batch_args(dqs.ptr, k, rows, dsc.ptr, ns, &xy)).unwrap();
                same(
                    &format!("gemv_q8r_sk1_batch rows={rows} k={k} ns={ns} kind={kind}"),
                    &words(&g, yb.ptr, ns * stride),
                    &words(&g, yw.ptr, ns * stride),
                );
            }
        }
    }
}

// ---------------------------------------------------------------- topk_level_batch

fn score_row(rng: &mut Rng, n: usize, flavor: usize) -> Vec<f32> {
    match flavor {
        0 => (0..n).map(|_| rng.normal(1.0)).collect(),
        1 => (0..n).map(|i| ((i * 37) % 13) as f32 * 0.25).collect(), // many ties
        2 => (0..n).map(|i| if i % 5 == 0 { f32::NEG_INFINITY } else { rng.normal(0.5) }).collect(),
        3 => vec![f32::NEG_INFINITY; n],
        _ => (0..n).map(|i| if i % 3 == 0 { -3.0 } else { 2.0 }).collect(),
    }
}

#[test]
fn topk_level_batch_is_topk_level() {
    let (_one_at_a_time, g) = gpu0();
    let tk = TopK::new(&g).unwrap();
    let scratch = g.alloc_zeroed(64 * 1024).unwrap();
    let mut rng = Rng(0x18b0_0007);
    let sentinel = 0x5a5a_5a5au32;

    // topk (in_mode 0, out_mode 1): mixed ends, ties, -inf, masks, kcap above and below n
    for &(ns, kcap) in &[(2usize, 8usize), (4, 64), (8, 512)] {
        let ends: Vec<usize> = match ns {
            2 => vec![1, 8],
            4 => vec![3, 33, 512, 2048],
            _ => vec![7, 8, 129, 1024, 4096, 8192, 16384, 333],
        };
        let flavors = [0usize, 1, 2, 3, 4];
        let rows_top = ends.len();
        let mut s_bufs = vec![];
        let mut m_bufs = vec![];
        let mut ob = vec![];
        let mut ow = vec![];
        let mut rows = vec![BatchRow::default(); rows_top];
        for r in 0..rows_top {
            let n = ends[r];
            let nb = n.div_ceil(8);
            let s = score_row(&mut rng, n, flavors[r % flavors.len()]);
            let ds = g.upload(&s).unwrap();
            let mask_buf = (r % 2 == 0).then(|| {
                let m: Vec<u8> = (0..nb).map(|b| if (b * 7 + r) % 5 == 0 { 0 } else { 1 }).collect();
                g.upload(&m).unwrap()
            });
            let (mask_ptr, ldm) = match &mask_buf {
                Some(mb) => (mb.ptr, nb),
                None => (0, 0),
            };
            let want = g.upload(&vec![sentinel; kcap + 4]).unwrap();
            let got = g.upload(&vec![sentinel; kcap + 4]).unwrap();
            let r1 = Rows { scores: ds.ptr, lds: n, rows: 1, ns: 0, n_max: n };
            tk.topk(&g, &r1, kcap, mask_ptr, ldm, 8, want.ptr, kcap, scratch.ptr).unwrap();
            rows[r] = BatchRow {
                scores: ds.ptr,
                mask: mask_ptr,
                pos: got.ptr,
                lds: n as i32,
                ldm: ldm as i32,
                ldin: n as i32,
                n: n as i32,
                ..Default::default()
            };
            s_bufs.push(ds);
            if let Some(mb) = mask_buf {
                m_bufs.push(mb);
            }
            ob.push(want);
            ow.push(got);
        }
        assert!(batch_ok(&rows, kcap, 8, 0), "topk batch_ok ns={ns}");
        tk.batch(&g, &rows, kcap, 8, 0).unwrap();
        for r in 0..rows_top {
            same(&format!("topk_level_batch topk ns={ns} r={r} n={} kcap={kcap}", ends[r]), &words(&g, ob[r].ptr, kcap + 4), &words(&g, ow[r].ptr, kcap + 4));
        }
        drop(s_bufs);
        drop(m_bufs);
    }

    // blocks (in_mode 1, out_mode 2): bs 8 and 16, nblocks above and below the block count
    for &(ns, bs, nblocks) in &[(2usize, 8usize, 17usize), (4, 8, 64), (8, 8, 2048), (3, 16, 16)] {
        let ends: Vec<usize> = match ns {
            2 => vec![1, 8],
            3 => vec![33, 512, 2049],
            4 => vec![8, 129, 1024, 4096],
            _ => vec![8, 16, 33, 256, 1024, 4096, 8192, 16384],
        };
        let rows_n = ends.len();
        let mut s_bufs = vec![];
        let mut kb_bufs = vec![];
        let mut kw_bufs = vec![];
        let mut rows = vec![BatchRow::default(); rows_n];
        for r in 0..rows_n {
            let n = ends[r];
            let nb = n.div_ceil(bs);
            let s = if r % 4 == 3 { vec![f32::NEG_INFINITY; n] } else { score_row(&mut rng, n, r % 3) };
            let ds = g.upload(&s).unwrap();
            let nw = (nb + 16).div_ceil(4);
            let want = g.upload(&vec![0xABAB_ABABu32; nw]).unwrap();
            let got = g.upload(&vec![0xABAB_ABABu32; nw]).unwrap();
            let rr = Rows { scores: ds.ptr, lds: n, rows: 1, ns: 0, n_max: n };
            tk.blocks(&g, &rr, bs, nblocks, want.ptr, nb, scratch.ptr).unwrap();
            rows[r] = BatchRow { scores: ds.ptr, keep: got.ptr, lds: n as i32, ldin: nb as i32, n: n as i32, ldk: nb as i32, ..Default::default() };
            s_bufs.push(ds);
            kb_bufs.push(want);
            kw_bufs.push(got);
        }
        assert!(batch_ok(&rows, nblocks, bs, 1), "blocks batch_ok ns={ns} bs={bs}");
        tk.batch(&g, &rows, nblocks, bs, 1).unwrap();
        for r in 0..rows_n {
            let nb = ends[r].div_ceil(bs);
            let nw = (nb + 16).div_ceil(4);
            let want = words(&g, kb_bufs[r].ptr, nw);
            let got = words(&g, kw_bufs[r].ptr, nw);
            same(&format!("topk_level_batch blocks ns={ns} bs={bs} r={r} n={}", ends[r]), &want, &got);
        }
        drop(s_bufs);
        drop(kb_bufs);
        drop(kw_bufs);
    }

    // the gate: multi-level rows, >BATCH_PACK rows, impossible kcap / bs are refused
    let good = BatchRow { n: 128, lds: 128, ldin: 16, ldk: 16, ..Default::default() };
    assert!(batch_ok(&[good], 8, 8, 0));
    assert!(batch_ok(&[good], 8, 8, 1));
    assert!(!batch_ok(&[good], 0, 8, 0), "kcap 0");
    assert!(!batch_ok(&[good], CHUNK / 2 + 1, 8, 0), "kcap > CHUNK/2");
    assert!(!batch_ok(&[good], 8, 0, 0), "bs 0");
    assert!(!batch_ok(&[], 8, 8, 0), "no rows");
    assert!(!batch_ok(&vec![good; BATCH_PACK + 1], 8, 8, 0), "> BATCH_PACK rows");
    let long = BatchRow { n: CHUNK as i32 + 1, lds: CHUNK as i32 + 1, ..good };
    assert!(!batch_ok(&[long], 8, 8, 0), "multi-level topk");
    let wide = BatchRow { n: (4096 * 8 + 8) as i32, lds: (4096 * 8 + 8) as i32, ldin: 4097, ldk: 4097, ..good };
    assert!(!batch_ok(&[wide], 8, 8, 1), "grid-wide block max");
    assert!(!batch_ok(&[BatchRow { ldk: 15, ..good }], 8, 8, 1), "ldk < nb");
    assert!(!batch_ok(&[good], 8, 8, 2), "in_mode 2");
}

// ---------------------------------------------------------------- isolated costs

#[test]
#[ignore]
fn wave18b_cost() {
    let (_one_at_a_time, g) = gpu0();
    let n = 25usize;
    let reps = 8usize;
    let line = |what: &str, a: f64, b: f64| println!("{what:<46} {a:8.2} us -> {b:8.2} us  ({:+.1}%)", 100.0 * (b / a - 1.0));

    // hc_post: B = 8, d = 5120
    {
        let (b, d) = (8usize, 5120usize);
        let kb = g.kernel("hc_post").unwrap();
        let kg = g.kernel("hc_post_grid").unwrap();
        let (dh, dx, dm) = (g.alloc_zeroed(b * 4 * d * 4).unwrap(), g.alloc_zeroed(b * d * 4).unwrap(), g.alloc_zeroed(b * 24 * 4).unwrap());
        let args = |h: u64, x: u64, m: u64| vec![Arg::P(h), Arg::P(x), Arg::P(m), Arg::I(d as i32)];
        let a = median_us(&g, n, reps, || g.launch(kb, (b as u32, 1, 1), 256, 0, &args(dh.ptr, dx.ptr, dm.ptr)).unwrap());
        let b2 = median_us(&g, n, reps, || {
            g.launch(kg, ((d as u32).div_ceil(256), b as u32, 1), 256, 0, &args(dh.ptr, dx.ptr, dm.ptr)).unwrap()
        });
        line("hc_post B=8 d=5120 (grid (8,1) -> (20,8))", a, b2);
    }
    // round_act_f16: T = 8, ldx = 8192
    {
        let (t, ldx) = (8usize, 8192usize);
        let kb = g.kernel("round_act_f16").unwrap();
        let (dx, dy) = (g.alloc_zeroed(t * ldx * 4).unwrap(), g.alloc_zeroed(t * ldx * 2 + t * 4 + 64).unwrap());
        let args = |x: u64, y: u64| vec![Arg::P(x), Arg::P(y), Arg::I(ldx as i32)];
        let a = median_us(&g, n, reps, || g.launch(kb, (t as u32, 1, 1), 256, 0, &args(dx.ptr, dy.ptr)).unwrap());
        for (kn, block) in [("round_act_f16_b512", 512u32), ("round_act_f16_b1024", 1024)] {
            let kw = g.kernel(kn).unwrap();
            let b2 = median_us(&g, n, reps, || g.launch(kw, (t as u32, 1, 1), block, 0, &args(dx.ptr, dy.ptr)).unwrap());
            line(&format!("round_act_f16 T=8 ldx=8192 ({kn})"), a, b2);
        }
    }
    // swiglu_act_f16: T = 8, inter = 2304
    {
        let (t, inter) = (8usize, 2304usize);
        let kb = g.kernel("swiglu_act_f16").unwrap();
        let dg = g.alloc_zeroed(t * inter * 4).unwrap();
        let du = g.alloc_zeroed(t * inter * 4).unwrap();
        let dh = g.alloc_zeroed(t * inter * 4).unwrap();
        let dy = g.alloc_zeroed(t * inter * 2 + t * 4 + 64).unwrap();
        let args = || vec![Arg::P(dg.ptr), Arg::P(du.ptr), Arg::I(inter as i32), Arg::P(dh.ptr), Arg::P(dy.ptr), Arg::I(inter as i32), Arg::F(7.0)];
        let a = median_us(&g, n, reps, || g.launch(kb, (t as u32, 1, 1), 256, 0, &args()).unwrap());
        for (kn, block) in [("swiglu_act_f16_b512", 512u32), ("swiglu_act_f16_b1024", 1024)] {
            let kw = g.kernel(kn).unwrap();
            let b2 = median_us(&g, n, reps, || g.launch(kw, (t as u32, 1, 1), block, 0, &args()).unwrap());
            line(&format!("swiglu_act_f16 T=8 inter=2304 ({kn})"), a, b2);
        }
    }
    // q6k_act_f16_75: T = 8, ldx = 32768 (o_a) and 5120
    for ldx in [32768usize, 5120] {
        let t = if ldx > 8192 { 8usize } else { 8 };
        let kb = g.kernel("q6k_act_f16_75").unwrap();
        let dx = g.alloc_zeroed(t * ldx * 4).unwrap();
        let dy = g.alloc_zeroed(t * ldx * 2 + t * 4 + 64).unwrap();
        let args = || vec![Arg::P(dx.ptr), Arg::P(dy.ptr), Arg::I(ldx as i32)];
        let a = median_us(&g, n, reps, || g.launch(kb, (t as u32, 1, 1), 256, 0, &args()).unwrap());
        for (kn, block) in [("q6k_act_f16_75_b512", 512u32), ("q6k_act_f16_75_b1024", 1024)] {
            let kw = g.kernel(kn).unwrap();
            let b2 = median_us(&g, n, reps, || g.launch(kw, (t as u32, 1, 1), block, 0, &args()).unwrap());
            line(&format!("q6k_act_f16_75 T={t} ldx={ldx} ({kn})"), a, b2);
        }
    }
    // rope_pos: q (rows 8, 64 heads, hd 512) and indexer (rows 8, 32 heads, hd 128)
    for (tag, rows, heads, hd, rd) in [("q", 8usize, 64usize, 512usize, 64usize), ("iq", 8, 32, 128, 64)] {
        let ld = heads * hd;
        let kb = g.kernel("rope_pos").unwrap();
        let kg = g.kernel("rope_pos_grid").unwrap();
        let dx = g.alloc_zeroed(rows * ld * 4).unwrap();
        let df = g.upload(&vec![0.5f32; rd / 2]).unwrap();
        let dp = g.upload(&vec![7i32; rows]).unwrap();
        let args = || vec![Arg::P(dx.ptr), Arg::P(df.ptr), Arg::I(heads as i32), Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(ld as i32), Arg::P(dp.ptr), Arg::I(0)];
        let a = median_us(&g, n, reps, || g.launch(kb, (rows as u32, 1, 1), 256, 0, &args()).unwrap());
        for (block, splits) in [(256u32, ((heads * rd / 2) as u32).div_ceil(256)), (128, ((heads * rd / 2) as u32).div_ceil(128))] {
            let b2 = median_us(&g, n, reps, || g.launch(kg, (rows as u32, splits, 1), block, 0, &args()).unwrap());
            line(&format!("rope_pos {tag} rows={rows} grid (rows,1) -> ({rows},{splits}) block {block}"), a, b2);
        }
    }
    // gemv_q8r_sk1: 8 streams vs one gemv_q8r_sk1_batch (rows 512, k 5120)
    {
        let (rows, k, ns) = (512usize, 5120usize, 8usize);
        let kb = g.kernel("gemv_q8r_sk1").unwrap();
        let kg = g.kernel("gemv_q8r_sk1_batch").unwrap();
        let dqs = g.alloc_zeroed(rows * k).unwrap();
        let dsc = g.alloc_zeroed(rows * (k / 32) * 2).unwrap();
        let dx = g.alloc_zeroed(ns * k * 4).unwrap();
        let dy = g.alloc_zeroed(ns * rows * 4).unwrap();
        let a = median_us(&g, n, reps, || {
            for t in 0..ns {
                g.launch(
                    kb,
                    (rows as u32, 1, 1),
                    128,
                    0,
                    &[Arg::P(dqs.ptr), Arg::P(dx.ptr + (t * k * 4) as u64), Arg::P(dy.ptr + (t * rows * 4) as u64), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dsc.ptr)],
                )
                .unwrap();
            }
        });
        let mut xy = [(0u64, 0u64); 8];
        for t in 0..ns {
            xy[t] = (dx.ptr + (t * k * 4) as u64, dy.ptr + (t * rows * 4) as u64);
        }
        let b2 = median_us(&g, n, reps, || {
            g.launch(kg, (rows as u32, ns as u32, 1), 128, 0, &batch_args(dqs.ptr, k, rows, dsc.ptr, ns, &xy)).unwrap();
        });
        line("gemv_q8r_sk1 8 x (512x5120) -> 1 batch", a, b2);
        let a1 = median_us(&g, n, reps, || {
            g.launch(
                kb,
                (rows as u32, 1, 1),
                128,
                0,
                &[Arg::P(dqs.ptr), Arg::P(dx.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dsc.ptr)],
            )
            .unwrap();
        });
        let b1 = median_us(&g, n, reps, || {
            g.launch(kg, (rows as u32, 1, 1), 128, 0, &batch_args(dqs.ptr, k, rows, dsc.ptr, 1, &xy)).unwrap();
        });
        line("gemv_q8r_sk1 1 x (512x5120) -> batch ns=1", a1, b1);
    }
    // topk_level: 8 streams vs one topk_level_batch (n = 8192 topk, and blocks with n = 8192)
    {
        let tk = TopK::new(&g).unwrap();
        let scratch = g.alloc_zeroed(64 * 1024).unwrap();
        let ns = 8usize;
        let n = 8192usize;
        let kcap = 512usize;
        let s = g.alloc_zeroed(ns * n * 4).unwrap();
        let out = g.alloc_zeroed(ns * kcap * 4).unwrap();
        let mut rows = vec![BatchRow::default(); ns];
        for r in 0..ns {
            rows[r] = BatchRow { scores: s.ptr + (r * n * 4) as u64, pos: out.ptr + (r * kcap * 4) as u64, lds: n as i32, ldm: 0, ldin: n as i32, n: n as i32, ..Default::default() };
        }
        let a = median_us(&g, n, 4, || {
            for r in 0..ns {
                let rr = Rows { scores: rows[r].scores, lds: n, rows: 1, ns: 0, n_max: n };
                tk.topk(&g, &rr, kcap, 0, 0, 8, rows[r].pos, kcap, scratch.ptr).unwrap();
            }
        });
        let b2 = median_us(&g, n, 4, || tk.batch(&g, &rows, kcap, 8, 0).unwrap());
        line("topk_level 8 x n=8192 k=512 -> 1 batch", a, b2);
        let nb = n / 8;
        let keep = g.alloc_zeroed(ns * nb).unwrap();
        for r in 0..ns {
            rows[r] = BatchRow { scores: s.ptr + (r * n * 4) as u64, keep: keep.ptr + (r * nb) as u64, lds: n as i32, ldin: nb as i32, n: n as i32, ldk: nb as i32, ..Default::default() };
        }
        let a = median_us(&g, n, 4, || {
            for r in 0..ns {
                let rr = Rows { scores: rows[r].scores, lds: n, rows: 1, ns: 0, n_max: n };
                tk.blocks(&g, &rr, 8, 2048, rows[r].keep, nb, scratch.ptr).unwrap();
            }
        });
        let b2 = median_us(&g, n, 4, || tk.batch(&g, &rows, 2048, 8, 1).unwrap());
        line("topk_level blocks 8 x n=8192 nb=1024 -> 1 batch", a, b2);
    }
    // tiny grid-1 kernels: isolated launch floor at their model shapes
    {
        let (d, hd, inter, n) = (5120usize, 512usize, 2304usize, 1024usize);
        let dbuf = g.alloc_zeroed((n * 4 + d * 4 + inter * 4 + 512 * 4).max(64 * 1024)).unwrap();
        let dp = |off: usize| dbuf.ptr + off as u64;
        let rms = g.kernel("rmsnorm").unwrap();
        let t = median_us(&g, n, reps, || {
            g.launch(rms, (1, 1, 1), 1024, 0, &[Arg::P(dp(0)), Arg::P(dp(4096)), Arg::P(dp(8192)), Arg::I(512), Arg::I(512), Arg::I(512), Arg::F(1e-5), Arg::I(0)]).unwrap()
        });
        println!("rmsnorm n=512 grid 1 block 1024          {t:8.2} us (launch floor)");
        let sc = g.kernel("scale_bf16").unwrap();
        let t = median_us(&g, n, reps, || g.launch(sc, (1, 1, 1), 32, 0, &[Arg::P(dp(0)), Arg::I(32), Arg::F(0.1)]).unwrap());
        println!("scale_bf16 n=32 grid 1 block 32          {t:8.2} us (launch floor)");
        let rp = g.kernel("rope").unwrap();
        let t = median_us(&g, n, reps, || {
            g.launch(rp, (1, 1, 1), 256, 0, &[Arg::P(dp(0)), Arg::P(dp(4096)), Arg::I(1), Arg::I(hd as i32), Arg::I(64), Arg::I(hd as i32), Arg::I(7), Arg::I(0)]).unwrap()
        });
        println!("rope heads=1 hd=512 grid (1,1) block 256  {t:8.2} us (launch floor)");
        let fp4 = g.kernel("fake_fp4").unwrap();
        let t = median_us(&g, n, reps, || g.launch(fp4, (2, 1, 1), 256, 0, &[Arg::P(dp(0)), Arg::I(512), Arg::I(16), Arg::I(1)]).unwrap());
        println!("fake_fp4 n=512 grid 2 block 256          {t:8.2} us (launch floor)");
        let sb = g.kernel("store_bf16").unwrap();
        let t = median_us(&g, n, reps, || g.launch(sb, (2, 1, 1), 256, 0, &[Arg::P(dp(0)), Arg::P(dp(8192)), Arg::I(512)]).unwrap());
        println!("store_bf16 n=512 grid 2 block 256        {t:8.2} us (launch floor)");
        let cp = g.kernel("compress_pool").unwrap();
        let t = median_us(&g, n, reps, || g.launch(cp, (1, 1, 1), 512, 0, &[Arg::P(dp(0)), Arg::P(dp(8192)), Arg::P(dp(16384)), Arg::I(2), Arg::I(hd as i32)]).unwrap());
        println!("compress_pool ratio=2 hd=512 grid 1      {t:8.2} us (launch floor)");
        let _ = d;
    }
}
