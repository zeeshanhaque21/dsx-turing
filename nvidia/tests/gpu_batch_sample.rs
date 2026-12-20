#![cfg(feature = "cuda")]
//! `sample_f32_batch` (sample.cuh) on the device against the CPU's argmax and `Sampler` (dsx-core server/sample.rs), and the step-end readback it replaces.
//!
//! * `batch_argmax_is_the_cpus`: bit-identical tokens and non-finite flags over B = 1, 4, 8, 32 rows of the real vocabulary, with ties across the
//!   thread slices, NaN, +-inf and an all -inf row.
//! * `batch_draw_is_the_cpu_samplers`: for the same uniform, the device's draw is `Sampler::sample`'s token (f32 weights against its f64: equal except within
//!   ~1e-5 of a boundary between two tokens' mass), at several temperatures; every token is a candidate (within 30 T of the maximum).
//! * `readback_latency` (ignored: `-- --ignored --nocapture`): per step at B = 1, 4, 8, the host path (download the B x vocab logits, clone them per row, scan
//!   them) against the device reduction plus its 8 bytes a stream.
use dsx::gpu::*;
use dsx::server::sample::{argmax, Sampler};
use std::time::Instant;

const VOCAB: usize = 129_280;

/// `SampleDraw` in sample.cuh
#[repr(C)]
#[derive(Clone, Copy)]
struct SampleDraw {
    temperature: f32,
    active: i32,
    uniform: f64,
}

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

fn unif(s: &mut u64) -> f64 {
    (rng(s) >> 11) as f64 / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f32 {
    ((0..12).map(|_| unif(s)).sum::<f64>() - 6.0) as f32
}

/// `rows` rows of head-like logits (mean 1, spread 2, a few heavy tokens)
fn logits(rows: usize, s: &mut u64) -> Vec<f32> {
    let mut v: Vec<f32> = (0..rows * VOCAB).map(|_| normal(s) * 2.0 + 1.0).collect();
    for r in 0..rows {
        for k in 0..6 {
            let i = (rng(s) as usize) % VOCAB;
            v[r * VOCAB + i] += 8.0 + k as f32;
        }
    }
    v
}

/// Run the kernel over `rows` rows (draws = None: all greedy); (tokens, flags)
fn run(g: &Gpu, lg: &Buf, rows: usize, draws: Option<&[SampleDraw]>) -> (Vec<u32>, Vec<u32>) {
    let out = g.alloc(rows * 8).unwrap();
    let d = draws.map(|d| g.upload(d).unwrap());
    let k = g.kernel("sample_f32_batch").unwrap();
    g.launch(k, (rows as u32, 1, 1), 1024, 0, &[Arg::P(lg.ptr), Arg::I(VOCAB as i32), Arg::I(VOCAB as i32), Arg::P(d.as_ref().map_or(0, |b| b.ptr)), Arg::P(out.ptr)]).unwrap();
    let r: Vec<u32> = g.download(out.ptr, rows * 2).unwrap();
    (r.iter().step_by(2).copied().collect(), r.iter().skip(1).step_by(2).copied().collect())
}

#[test]
fn batch_argmax_is_the_cpus() {
    let g = Gpu::new(0).unwrap();
    let mut s = 0x1234_5678_9abc_def0u64;
    for rows in [1usize, 4, 8, 32] {
        let mut v = logits(rows, &mut s);
        for r in 0..rows {
            let row = &mut v[r * VOCAB..(r + 1) * VOCAB];
            match r % 8 {
                1 => {
                    // the maximum tied at both ends and across the 1024-thread slices (a lowest id must win)
                    for i in [0usize, 31, 1023, 1024, 1025, VOCAB / 2, VOCAB - 1] {
                        row[i] = 50.0;
                    }
                }
                2 => {
                    for i in (0..VOCAB).step_by(7) {
                        row[i] = f32::NAN;
                    }
                }
                3 => row[VOCAB - 3] = f32::INFINITY,
                4 => row.fill(f32::NEG_INFINITY),
                5 => {
                    row.fill(-3.0);
                    row[VOCAB - 1] = -2.0;
                    row[5] = -2.0;
                }
                _ => {}
            }
        }
        let lg = g.upload(&v).unwrap();
        let (tok, flag) = run(&g, &lg, rows, None);
        for r in 0..rows {
            let row = &v[r * VOCAB..(r + 1) * VOCAB];
            assert_eq!(tok[r], argmax(row), "B {rows} row {r}");
            assert_eq!(flag[r] != 0, row.iter().any(|x| !x.is_finite()), "B {rows} row {r}: the non-finite flag");
        }
    }
}

#[test]
fn batch_draw_is_the_cpu_samplers() {
    let g = Gpu::new(0).unwrap();
    let mut s = 0x0fed_cba9_8765_4321u64;
    let rows = 8;
    let v = logits(rows, &mut s);
    let lg = g.upload(&v).unwrap();
    let (mut exact, mut total) = (0, 0);
    for (t, temperature) in [0.4f32, 0.7, 1.0, 1.0, 1.6].into_iter().enumerate() {
        for seed in 0..12u64 {
            // the CPU sampler and a copy of it: `uniform_draw` is the draw `sample` takes next
            let mut cpu: Vec<Sampler> = (0..rows).map(|r| Sampler::new(temperature, 1.0, Some(1000 * t as u64 + 10 * seed + r as u64))).collect();
            let mut twin = cpu.clone();
            let draws: Vec<SampleDraw> = twin.iter_mut().map(|sm| SampleDraw { temperature, active: 1, uniform: sm.uniform_draw() }).collect();
            let (tok, _) = run(&g, &lg, rows, Some(&draws));
            for r in 0..rows {
                let row = &v[r * VOCAB..(r + 1) * VOCAB];
                let want = cpu[r].sample(row);
                let mx = row.iter().copied().filter(|x| !x.is_nan()).fold(f32::NEG_INFINITY, f32::max);
                assert!(row[tok[r] as usize] >= mx - 30.0 * temperature, "T {temperature} row {r}: token {} is under the 30 T cutoff", tok[r]);
                total += 1;
                exact += (tok[r] == want) as usize;
            }
        }
    }
    eprintln!("device draws equal the CPU sampler's token on {exact} of {total}");
    assert!(exact * 100 >= total * 97, "only {exact} of {total} draws equal the CPU sampler's");
}

/// The step-end readback at B streams: the host path (what `decode_batch_step` did) against the device reduction.
#[test]
#[ignore]
fn readback_latency() {
    let g = Gpu::new(0).unwrap();
    let mut s = 0x5555_aaaa_5555_aaaau64;
    for rows in [1usize, 4, 8] {
        let v = logits(rows, &mut s);
        let lg = g.upload(&v).unwrap();
        let out = g.alloc(rows * 8).unwrap();
        let draws: Vec<SampleDraw> = (0..rows).map(|_| SampleDraw { temperature: 1.0, active: 1, uniform: unif(&mut s) }).collect();
        let d = g.upload(&draws).unwrap();
        let k = g.kernel("sample_f32_batch").unwrap();
        let n = 50;
        let mut host = vec![];
        let mut dev_greedy = vec![];
        let mut dev_sample = vec![];
        for _ in 0..n {
            // the old step end: one download of every row, a clone per row, the host argmax
            let t = Instant::now();
            let all: Vec<f32> = g.download(lg.ptr, rows * VOCAB).unwrap();
            let rows_v: Vec<Vec<f32>> = all.chunks(VOCAB).map(|r| r.to_vec()).collect();
            let toks: Vec<u32> = rows_v.iter().map(|r| argmax(r)).collect();
            std::hint::black_box(toks);
            host.push(t.elapsed().as_secs_f64() * 1e6);
            for (dp, sink) in [(0u64, &mut dev_greedy), (d.ptr, &mut dev_sample)] {
                let t = Instant::now();
                g.launch(k, (rows as u32, 1, 1), 1024, 0, &[Arg::P(lg.ptr), Arg::I(VOCAB as i32), Arg::I(VOCAB as i32), Arg::P(dp), Arg::P(out.ptr)]).unwrap();
                let r: Vec<u32> = g.download(out.ptr, rows * 2).unwrap();
                std::hint::black_box(r);
                sink.push(t.elapsed().as_secs_f64() * 1e6);
            }
        }
        let med = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let (h, dg, ds) = (med(&mut host), med(&mut dev_greedy), med(&mut dev_sample));
        eprintln!(
            "B {rows}: host download+clone+scan {h:.0} us ({} KB), device argmax + {} B {dg:.0} us, device draw {ds:.0} us (the host sample of a row costs ~1 ms more)",
            rows * VOCAB * 4 / 1024,
            rows * 8
        );
    }
}
