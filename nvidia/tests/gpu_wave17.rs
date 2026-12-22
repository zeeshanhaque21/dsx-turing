#![cfg(feature = "cuda")]
//! Wave 17: the `gate` and `eng` kernels, parity against the kernel each one replaces (bit for bit) and isolated timing.
//!  - `gate` (`gemv_bf16_sk_r2` / `gemv_bf16_sk1_r2`, and the screened `gemv_bf16_sk_r4` / `gemv_bf16_sk_p2` /
//!    `gemv_bf16_sk_p4` / `gemv_bf16_sk1_p2`): two (or four) rows per block sharing each x load, same per-row arithmetic
//!    and 4-warp reduction order as `gemv_bf16_sk` / `gemv_bf16_sk1`.
//!  - `eng` (`gemv_q8_imma75_u4`, `gemv_q8_imma75_u4cs`): 128-bit weight and xq loads, each 32-weight group's exact int32
//!    dot scaled in the same order as `gemv_q8_imma75`.
//!
//! Run on a Turing (sm_75) GPU, e.g. the second GPU of a 2x RTX 2080 Ti box:
//!   CUDA_VISIBLE_DEVICES=1 cargo test --release -p dsx --features cuda --test gpu_wave17 -- --nocapture

use dsx::gpu::*;
use half::{bf16, f16};

/// The tests share one GPU and time kernels: each takes this lock first (`_one_at_a_time`, dropped after its `Gpu`).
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
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

fn read_vec<T: Copy + Default>(g: &Gpu, ptr: u64, n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    g.dtoh(&mut v, ptr).unwrap();
    v
}

fn time_ms(g: &Gpu, iters: usize, mut f: impl FnMut() -> anyhow::Result<()>) -> f64 {
    let (e0, e1) = (g.timed_event().unwrap(), g.timed_event().unwrap());
    for _ in 0..5 {
        f().unwrap();
    }
    g.sync().unwrap();
    g.record(e0, false).unwrap();
    for _ in 0..iters {
        f().unwrap();
    }
    g.record(e1, false).unwrap();
    g.sync().unwrap();
    g.elapsed_ms(e0, e1).unwrap() as f64 / iters as f64
}

fn bits_eq(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

/// `gemv_bf16_sk` (one row per block) against the multi-row variants: bit for bit, on the router gate_w shape
/// (384 x 5120) and odd row counts, for T = 1 (the sk1 kernels) and T = 2..8; then the per-call time on gate_w, T = 8.
#[test]
fn gate_bf16_sk_parity_and_speed() {
    let (_one_at_a_time, g) = gpu0();
    let k_plain = g.kernel("gemv_bf16_sk").unwrap();
    let k_plain1 = g.kernel("gemv_bf16_sk1").unwrap();
    let k_r2 = g.kernel("gemv_bf16_sk_r2").unwrap();
    let k_r2_1 = g.kernel("gemv_bf16_sk1_r2").unwrap();
    let k_r4 = g.kernel("gemv_bf16_sk_r4").unwrap();
    let k_p2 = g.kernel("gemv_bf16_sk_p2").unwrap();
    let k_p2_1 = g.kernel("gemv_bf16_sk1_p2").unwrap();
    let k_p4 = g.kernel("gemv_bf16_sk_p4").unwrap();

    let mut rng = Rng(0x7717_5eed_0000_0001);
    for &(rows, k, t) in &[(384usize, 5120usize, 8usize), (384, 5120, 1), (384, 5120, 3), (37, 4096, 5), (5, 5120, 8), (1, 5120, 2), (129, 768, 7)] {
        let w: Vec<u16> = (0..rows * k).map(|_| bf16::from_f32(rng.unif() * 0.05).to_bits()).collect();
        let x: Vec<f32> = (0..t * k).map(|_| rng.unif() * 2.0).collect();
        let (dw, dx) = (g.upload(&w).unwrap(), g.upload(&x).unwrap());
        let out = g.alloc_zeroed(t * rows * 4).unwrap();
        let args = |y: u64, tt: usize| vec![Arg::P(dw.ptr), Arg::P(dx.ptr), Arg::P(y), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(tt as i32), Arg::I(k as i32), Arg::I(rows as i32)];
        g.launch(if t == 1 { k_plain1 } else { k_plain }, (rows as u32, 1, 1), 128, 0, &args(out.ptr, t)).unwrap();
        let mut ys = vec![out.ptr];
        let mut bufs = vec![out];
        for (kern, pb, threads) in if t == 1 {
            vec![(k_r2_1, 2, 128), (k_p2_1, 2, 256)]
        } else {
            vec![(k_r2, 2, 128), (k_r4, 4, 128), (k_p2, 2, 256), (k_p4, 4, 512)]
        } {
            let b = g.alloc_zeroed(t * rows * 4).unwrap();
            g.launch(kern, ((rows as u32).div_ceil(pb as u32), 1, 1), threads, 0, &args(b.ptr, t)).unwrap();
            ys.push(b.ptr);
            bufs.push(b);
        }
        g.sync().unwrap();
        assert_eq!(bufs.len(), ys.len());
        let base: Vec<f32> = read_vec(&g, ys[0], t * rows);
        assert!(base.iter().any(|&v| v != 0.0), "{rows}x{k} T={t}: the reference run produced only zeros");
        for (i, &y) in ys.iter().enumerate().skip(1) {
            let got: Vec<f32> = read_vec(&g, y, t * rows);
            let d = bits_eq(&base, &got);
            assert_eq!(d, 0, "{rows}x{k} T={t}: variant {i} differs from gemv_bf16_sk in {d} of {} outputs", base.len());
        }
        println!("gate {rows:>4}x{k} T={t}: {} variants bit-identical to gemv_bf16_sk", ys.len() - 1);
    }

    // isolated timing on gate_w: 384 x 5120, T = 8
    let (rows, k, t) = (384usize, 5120usize, 8usize);
    let w: Vec<u16> = (0..rows * k).map(|_| bf16::from_f32(rng.unif() * 0.05).to_bits()).collect();
    let x: Vec<f32> = (0..t * k).map(|_| rng.unif() * 2.0).collect();
    let (dw, dx) = (g.upload(&w).unwrap(), g.upload(&x).unwrap());
    let dy = g.alloc_zeroed(t * rows * 4).unwrap();
    let args = vec![Arg::P(dw.ptr), Arg::P(dx.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(rows as i32)];
    let mb = (rows * k * 2) as f64 / 1e6;
    let mut res = vec![];
    for (name, kern, pb, threads) in [
        ("gemv_bf16_sk", k_plain, 1, 128u32),
        ("gemv_bf16_sk_r2", k_r2, 2, 128),
        ("gemv_bf16_sk_r4", k_r4, 4, 128),
        ("gemv_bf16_sk_p2", k_p2, 2, 256),
        ("gemv_bf16_sk_p4", k_p4, 4, 512),
    ] {
        let grid = ((rows as u32).div_ceil(pb as u32), 1, 1);
        let ms = time_ms(&g, 200, || g.launch(kern, grid, threads, 0, &args));
        res.push((name, ms));
        println!("gate 384x5120 T=8 {name:<18}: {:.2} us/call, {:.0} GB/s (w {mb:.2} MB)", ms * 1e3, mb / ms);
    }
    let base = res[0].1;
    for (name, ms) in &res[1..] {
        println!("  {name:<18} {:.2}x of gemv_bf16_sk", base / ms);
    }
    // T = 1 (the sk1 kernels), same shape
    let x1: Vec<f32> = (0..k).map(|_| rng.unif() * 2.0).collect();
    let dx1 = g.upload(&x1).unwrap();
    let dy1 = g.alloc_zeroed(rows * 4).unwrap();
    let args1 = vec![Arg::P(dw.ptr), Arg::P(dx1.ptr), Arg::P(dy1.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(rows as i32)];
    for (name, kern, pb, threads) in [("gemv_bf16_sk1", k_plain1, 1, 128u32), ("gemv_bf16_sk1_r2", k_r2_1, 2, 128), ("gemv_bf16_sk1_p2", k_p2_1, 2, 256)] {
        let grid = ((rows as u32).div_ceil(pb as u32), 1, 1);
        let ms = time_ms(&g, 200, || g.launch(kern, grid, threads, 0, &args1));
        println!("gate 384x5120 T=1 {name:<18}: {:.2} us/call, {:.0} GB/s", ms * 1e3, mb / ms);
    }
}

/// `gemv_q8_imma75` against `gemv_q8_imma75_u4` / `gemv_q8_imma75_u4cs`: bit for bit, on the Engram kv shape
/// (25600 x 6144) and 5120 x 5120, T = 1, 3, 4, 6, 8; then the per-call time on Engram kv, T = 8.
#[test]
fn eng_q8_imma75_parity_and_speed() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping gemv_q8_imma75 variants on sm_{}", g.arch);
        return;
    }
    let k_q = g.kernel("quant_act_q8_75").unwrap();
    let k_ref = g.kernel("gemv_q8_imma75").unwrap();
    let k_u4 = g.kernel("gemv_q8_imma75_u4").unwrap();
    let k_cs = g.kernel("gemv_q8_imma75_u4cs").unwrap();
    let mut rng = Rng(0x7717_5eed_0000_0002);

    for &(rows, k) in &[(25600usize, 6144usize), (5120, 5120)] {
        let nb = k / 32;
        let qs: Vec<i8> = (0..rows * k).map(|_| ((rng.next() % 251) as i32 - 125) as i8).collect();
        let d: Vec<f16> = (0..rows * nb).map(|_| f16::from_f32(rng.unif().abs() * 0.05 + 0.005)).collect();
        let (dqs, dd) = (g.upload(&qs).unwrap(), g.upload(&d).unwrap());
        for &t in &[1usize, 3, 4, 6, 8] {
            let x: Vec<f32> = (0..t * k).map(|_| rng.unif() * 2.0).collect();
            let dx = g.upload(&x).unwrap();
            let dxq = g.alloc_zeroed(t * k).unwrap();
            let dxd = g.alloc_zeroed(t * (k / 256) * 4).unwrap();
            let argv = |y: u64| vec![Arg::P(dqs.ptr), Arg::P(dxq.ptr), Arg::P(dxd.ptr), Arg::P(y), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(rows as i32), Arg::P(dd.ptr)];
            let run = |kern: Kernel, y: u64| {
                g.launch(k_q, ((k / 256) as u32, t as u32, 1), 256, 0, &[Arg::P(dx.ptr), Arg::I(k as i32), Arg::I(k as i32), Arg::P(dxq.ptr), Arg::P(dxd.ptr)]).unwrap();
                g.launch(kern, ((rows as u32).div_ceil(16), 1, 1), 128, 0, &argv(y)).unwrap();
            };
            let y_ref = g.alloc_zeroed(t * rows * 4).unwrap();
            let y_u4 = g.alloc_zeroed(t * rows * 4).unwrap();
            let y_cs = g.alloc_zeroed(t * rows * 4).unwrap();
            run(k_ref, y_ref.ptr);
            run(k_u4, y_u4.ptr);
            run(k_cs, y_cs.ptr);
            g.sync().unwrap();
            let a: Vec<f32> = read_vec(&g, y_ref.ptr, t * rows);
            let b: Vec<f32> = read_vec(&g, y_u4.ptr, t * rows);
            let c: Vec<f32> = read_vec(&g, y_cs.ptr, t * rows);
            assert!(a.iter().any(|&v| v != 0.0), "{rows}x{k} T={t}: the reference run produced only zeros");
            assert_eq!(bits_eq(&a, &b), 0, "{rows}x{k} T={t}: gemv_q8_imma75_u4 differs from gemv_q8_imma75");
            assert_eq!(bits_eq(&a, &c), 0, "{rows}x{k} T={t}: gemv_q8_imma75_u4cs differs from gemv_q8_imma75");
        }
        println!("eng {rows:>5}x{k}: gemv_q8_imma75_u4 and _u4cs bit-identical to gemv_q8_imma75 for T = 1, 3, 4, 6, 8");
    }

    // isolated timing on Engram kv: 25600 x 6144, T = 8 (q8_imma75's in-situ shape)
    let (rows, k, t) = (25600usize, 6144usize, 8usize);
    let nb = k / 32;
    let qs: Vec<i8> = (0..rows * k).map(|_| ((rng.next() % 251) as i32 - 125) as i8).collect();
    let d: Vec<f16> = (0..rows * nb).map(|_| f16::from_f32(rng.unif().abs() * 0.05 + 0.005)).collect();
    let x: Vec<f32> = (0..t * k).map(|_| rng.unif() * 2.0).collect();
    let (dqs, dd, dx) = (g.upload(&qs).unwrap(), g.upload(&d).unwrap(), g.upload(&x).unwrap());
    let dxq = g.alloc_zeroed(t * k).unwrap();
    let dxd = g.alloc_zeroed(t * (k / 256) * 4).unwrap();
    let dy = g.alloc_zeroed(t * rows * 4).unwrap();
    let argv = vec![Arg::P(dqs.ptr), Arg::P(dxq.ptr), Arg::P(dxd.ptr), Arg::P(dy.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(rows as i32), Arg::P(dd.ptr)];
    let xargs = vec![Arg::P(dx.ptr), Arg::I(k as i32), Arg::I(k as i32), Arg::P(dxq.ptr), Arg::P(dxd.ptr)];
    let mb = (rows * k + rows * nb * 2) as f64 / 1e6;
    let mut res = vec![];
    for (name, kern) in [("gemv_q8_imma75", k_ref), ("gemv_q8_imma75_u4", k_u4), ("gemv_q8_imma75_u4cs", k_cs)] {
        let ms = time_ms(&g, 40, || {
            g.launch(k_q, ((k / 256) as u32, t as u32, 1), 256, 0, &xargs)?;
            g.launch(kern, ((rows as u32).div_ceil(16), 1, 1), 128, 0, &argv)
        });
        res.push((name, ms));
        println!("eng 25600x6144 T=8 {name:<20}: {:.1} us/call, {:.0} GB/s (w {mb:.1} MB)", ms * 1e3, mb / ms);
    }
    let base = res[0].1;
    for (name, ms) in &res[1..] {
        println!("  {name:<20} {:.2}x of gemv_q8_imma75", base / ms);
    }
}
