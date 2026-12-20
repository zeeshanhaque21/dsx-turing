#![cfg(feature = "cuda")]
//! Fast expert kernels (expert_fast.cuh): repacked GEMV vs the CPU block decoders, and moe_*_fast vs moe_gu / moe_down.
use dsx::experts::{KS, ExpCfg, GpuExperts, RawExpert, repack, repacked_id};
use dsx::formats::dequant_row;
use dsx::gguf::GType;
use dsx::gpu::*;
use std::time::Instant;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// random blocks with sane fp16 scales
fn random_rows(ty: GType, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let (w, b) = ty.block();
    let nb = rows * cols / w;
    let mut v: Vec<u8> = (0..nb * b).map(|_| rng(seed) as u8).collect();
    let at = match ty {
        GType::Q8_0 | GType::Q2_0 | GType::Iq2Xxs | GType::Iq1S | GType::Iq2Xs | GType::Iq2S => 0,
        GType::Ptq1_0 => 26,
        GType::Q3K => 108,
        GType::Q2K => 80,
        GType::Iq3Xxs => 0,
        _ => unreachable!(),
    };
    let scale = if ty == GType::Q8_0 { 1e-3 } else { 0.01 };
    for blk in 0..nb {
        let s = half::f16::from_f32(scale * (1.0 + (rng(seed) % 100) as f32 * 0.01)).to_le_bytes();
        v[blk * b + at..blk * b + at + 2].copy_from_slice(&s);
        if ty == GType::Q2K { v[blk*b+82..blk*b+84].copy_from_slice(&half::f16::from_f32(0.003).to_le_bytes()); }
    }
    v
}

fn random_x(n: usize, outlier: f32, seed: &mut u64) -> Vec<f32> {
    // in [-1, 1], every 97th value scaled by `outlier`
    (0..n).map(|i| ((rng(seed) % 2001) as f32 / 1000.0 - 1.0) * if i % 97 == 0 { outlier } else { 1.0 }).collect()
}

/// quant_act on the CPU: per 256 d = amax / 127, q = round(x / d); returns q * d
fn quantized(x: &[f32]) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    for (xb, ob) in x.chunks(256).zip(o.chunks_mut(256)) {
        let d = xb.iter().fold(0f32, |a, &v| a.max(v.abs())) / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (o, &v) in ob.iter_mut().zip(xb) {
            *o = (v * id).round_ties_even() * d;
        }
    }
    o
}

fn rms(v: &[f32]) -> f32 {
    (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() as f32
}

/// max |a - b| / rms(a)
fn err(want: &[f32], got: &[f32]) -> f32 {
    want.iter().zip(got).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / rms(want)
}

/// rms(a - b) / rms(a)
fn err_rms(want: &[f32], got: &[f32]) -> f32 {
    rms(&want.iter().zip(got).map(|(a, b)| a - b).collect::<Vec<_>>()) / rms(want)
}

struct QBufs {
    q: Buf,
    d: Buf,
    s: Buf,
}

fn quant(g: &Gpu, x: u64, k: usize, nvec: usize) -> QBufs {
    let b = QBufs { q: g.alloc(nvec * k).unwrap(), d: g.alloc(nvec * k / 64).unwrap(), s: g.alloc(nvec * k / 32).unwrap() };
    g.launch(g.kernel("quant_act").unwrap(), ((k / 256) as u32, nvec as u32, 1), 256, 0,
        &[Arg::P(x), Arg::I(k as i32), Arg::P(b.q.ptr), Arg::P(b.d.ptr), Arg::P(b.s.ptr), Arg::P(0), Arg::P(0), Arg::I(0), Arg::I(0), Arg::I(0), Arg::I(0), Arg::P(0), Arg::I(0)]).unwrap();
    b
}

#[test]
fn fast_gemv_matches_cpu() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x1234_5678_9abc_def0u64;
    for ty in [GType::Q2K, GType::Iq3Xxs, GType::Q8_0, GType::Q2_0, GType::Ptq1_0, GType::Q3K, GType::Iq2Xxs, GType::Iq1S, GType::Iq2Xs, GType::Iq2S] {
        for (rows, k) in [(200usize, 5120usize), (136, 2304)] {
            let w = random_rows(ty, rows, k, &mut seed);
            let rb = ty.row_bytes(k);
            let mut wf = vec![0f32; rows * k];
            for r in 0..rows {
                dequant_row(ty, &w[r * rb..(r + 1) * rb], &mut wf[r * k..(r + 1) * k]);
            }
            let src = g.upload(&w).unwrap();
            let dst = g.alloc(w.len()).unwrap();
            repack(&g, ty, src.ptr, dst.ptr, rows, k).unwrap();
            let id = repacked_id(ty).unwrap();
            // the prefill path reads the repacked store through dequant_f16
            let w16 = g.alloc(rows * k * 2).unwrap();
            g.launch(g.kernel("dequant_f16").unwrap(), ((k as u32).div_ceil(256), rows as u32, 1), 256, 0,
                &[Arg::I(id), Arg::P(dst.ptr), Arg::P(0), Arg::P(w16.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
            let got16: Vec<half::f16> = g.download(w16.ptr, rows * k).unwrap();
            let bad = wf.iter().zip(&got16).filter(|(a, b)| (**a - b.to_f32()).abs() > 1e-3 * a.abs() + 1e-7).count();
            assert_eq!(bad, 0, "{ty:?} dequant_f16 of the repacked layout");
            // and of the raw GGUF blocks (experts streamed from RAM in prefill)
            g.launch(g.kernel("dequant_f16").unwrap(), ((k as u32).div_ceil(256), rows as u32, 1), 256, 0,
                &[Arg::I(ty as u32 as i32), Arg::P(src.ptr), Arg::P(0), Arg::P(w16.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
            let got16: Vec<half::f16> = g.download(w16.ptr, rows * k).unwrap();
            let bad = wf.iter().zip(&got16).filter(|(a, b)| (**a - b.to_f32()).abs() > 1e-3 * a.abs() + 1e-7).count();
            assert_eq!(bad, 0, "{ty:?} dequant_f16 of the raw blocks");
            for t in [1usize, 3, 6] {
                let x = random_x(t * k, 1.0, &mut seed);
                let xq = quantized(&x);
                let dot = |xs: &[f32]| -> Vec<f32> {
                    let mut y = vec![0f32; t * rows];
                    for tt in 0..t {
                        for r in 0..rows {
                            y[tt * rows + r] = wf[r * k..(r + 1) * k].iter().zip(&xs[tt * k..(tt + 1) * k]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
                        }
                    }
                    y
                };
                let (want, want_q) = (dot(&x), dot(&xq));
                let dx = g.upload(&x).unwrap();
                let qb = quant(&g, dx.ptr, k, t);
                let dy = g.alloc(t * rows * 4).unwrap();
                g.launch(g.kernel("xgemv").unwrap(), ((rows as u32).div_ceil(16 * dsx::experts::ROWT), 1, 1), 32 * KS, dsx::experts::tile_smem(ty),
                    &[Arg::I(id), Arg::P(dst.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::P(qb.q.ptr), Arg::P(qb.d.ptr), Arg::P(qb.s.ptr), Arg::P(dy.ptr)]).unwrap();
                let got: Vec<f32> = g.download(dy.ptr, t * rows).unwrap();
                let (eq, ef) = (err(&want_q, &got), err(&want, &got));
                eprintln!("{ty:?} {rows}x{k} T={t}: vs int8-x reference {eq:.1e}, vs f32 reference: max {ef:.2e}, rms {:.2e} (of rms)", err_rms(&want, &got));
                assert!(eq < 1e-5, "{ty:?} {rows}x{k} T={t}: kernel differs from its exact reference");
                assert!(ef < 2e-2, "{ty:?} {rows}x{k} T={t}: int8 activation error");
            }
        }
    }
}

fn bf16r(x: f32) -> f32 {
    half::bf16::from_f32(x).to_f32()
}

/// rows of a matrix (raw GGUF) dotted with each of `xs` (f64 accumulation)
fn mat_dots(ty: GType, raw: &[u8], rows: usize, k: usize, xs: &[&[f32]]) -> Vec<Vec<f32>> {
    let rb = ty.row_bytes(k);
    let mut w = vec![0f32; k];
    let mut out = vec![vec![0f32; rows]; xs.len()];
    for r in 0..rows {
        dequant_row(ty, &raw[r * rb..(r + 1) * rb], &mut w);
        for (o, x) in out.iter_mut().zip(xs) {
            o[r] = w.iter().zip(*x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
        }
    }
    out
}

#[test]
fn moe_fast_matches_moe_gu_down() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let c = ExpCfg { n_layers: 2, n_experts: 14, inter: 2304, dim: 5120, lim: 10.0, rot: 0 };
    let kinds = [(GType::Q2_0, GType::Q2_0), (GType::Ptq1_0, GType::Q2_0), (GType::Q3K, GType::Q3K), (GType::Q2_0, GType::Q3K), (GType::Ptq1_0, GType::Ptq1_0), (GType::Q8_0, GType::Q8_0)];
    // layer 1: experts 0..10 resident, 10..14 not
    let mats: Vec<(GType, GType, Vec<u8>, Vec<u8>, Vec<u8>)> = (0..10)
        .map(|e| {
            let (gu, dn) = kinds[e % kinds.len()];
            (gu, dn, random_rows(gu, c.inter, c.dim, &mut seed), random_rows(gu, c.inter, c.dim, &mut seed), random_rows(dn, c.dim, c.inter, &mut seed))
        })
        .collect();
    let items: Vec<((usize, usize), RawExpert)> =
        mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 })).collect();
    let old = GpuExperts::build(&g, c, &items, false).unwrap();
    let new = GpuExperts::build(&g, c, &items, true).unwrap();
    assert!(new.is_fast() && !old.is_fast());
    let k = 6;
    for t in [1usize, 3, 6] {
        // picks from 14 experts: tokens share some, a few are not resident
        let mut sel = vec![0i32; t * k];
        for tt in 0..t {
            let mut picked = vec![];
            while picked.len() < k {
                let e = (rng(&mut seed) % 14) as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
        }
        let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
        let x: Vec<f32> = random_x(t * c.dim, 1.0, &mut seed);
        let mut want = vec![0f32; t * c.dim];
        for tt in 0..t {
            g.htod_sync(old.sel.ptr, &sel[tt * k..(tt + 1) * k]).unwrap();
            g.htod_sync(old.wts.ptr, &wts[tt * k..(tt + 1) * k]).unwrap();
            g.htod_sync(old.x.ptr, &x[tt * c.dim..(tt + 1) * c.dim]).unwrap();
            old.run_device(&g, 1, old.sel.ptr, old.wts.ptr, k, old.x.ptr, old.out.ptr).unwrap();
            let o: Vec<f32> = g.download(old.out.ptr, c.dim).unwrap();
            want[tt * c.dim..(tt + 1) * c.dim].copy_from_slice(&o);
        }
        g.htod_sync(new.sel.ptr, &sel).unwrap();
        g.htod_sync(new.wts.ptr, &wts).unwrap();
        g.htod_sync(new.x.ptr, &x).unwrap();
        new.run_device_fast(&g, 1, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr).unwrap();
        let got: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        for tt in 0..t {
            let r = tt * c.dim..(tt + 1) * c.dim;
            let e = err(&want[r.clone()], &got[r.clone()]);
            let res = sel[tt * k..(tt + 1) * k].iter().filter(|&&e| e < 10).count();
            eprintln!("moe T={t} token {tt} ({res} resident picks) vs moe_gu + moe_down: max err {e:.2e}, rms err {:.2e} (of rms)", err_rms(&want[r.clone()], &got[r.clone()]));
            assert!(e < 0.1 && err_rms(&want[r.clone()], &got[r.clone()]) < 2.5e-2, "token {tt}");
        }
        // exact semantics: the same computation on the CPU with x and h quantized like quant_act
        let mut emu = vec![0f32; t * c.dim];
        let xq: Vec<Vec<f32>> = (0..t).map(|tt| quantized(&x[tt * c.dim..(tt + 1) * c.dim])).collect();
        for (e, m) in mats.iter().enumerate() {
            let users: Vec<(usize, usize)> = (0..t).filter_map(|tt| sel[tt * k..(tt + 1) * k].iter().position(|&s| s == e as i32).map(|j| (tt, j))).collect();
            if users.is_empty() {
                continue;
            }
            let xs: Vec<&[f32]> = users.iter().map(|&(tt, _)| xq[tt].as_slice()).collect();
            let (gt, ut) = (mat_dots(m.0, &m.2, c.inter, c.dim, &xs), mat_dots(m.0, &m.3, c.inter, c.dim, &xs));
            let hs: Vec<Vec<f32>> = users
                .iter()
                .enumerate()
                .map(|(n, &(tt, j))| {
                    let h: Vec<f32> = (0..c.inter)
                        .map(|r| {
                            let (gv, uv) = (gt[n][r].min(c.lim), ut[n][r].clamp(-c.lim, c.lim));
                            bf16r(gv / (1.0 + (-gv).exp()) * uv * wts[tt * k + j])
                        })
                        .collect();
                    quantized(&h)
                })
                .collect();
            let hr: Vec<&[f32]> = hs.iter().map(|v| v.as_slice()).collect();
            let o = mat_dots(m.1, &m.4, c.dim, c.inter, &hr);
            for (n, &(tt, _)) in users.iter().enumerate() {
                for r in 0..c.dim {
                    emu[tt * c.dim + r] += o[n][r];
                }
            }
        }
        let ee = err(&emu, &got);
        eprintln!("moe T={t}: vs the CPU emulation of quant_act + moe_*_fast: max err {ee:.1e} (of rms)");
        assert!(ee < 1e-3, "moe_*_fast semantics");
        // a layer with nothing resident gives zeros
        new.run_device_fast(&g, 0, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr).unwrap();
        let z: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        assert!(z.iter().all(|&v| v == 0.0));
    }
}

/// moe_*_fast over a store that mixes the codebook formats with scalar ones (codebook tables in dynamic shared memory)
/// against the CPU emulation of quant_act + moe_*_fast; the old moe_gu / moe_down have no IQ kernels.
#[test]
fn moe_fast_iq_matches_cpu() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x51ed_270b_27b9_d1a3u64;
    let c = ExpCfg { n_layers: 2, n_experts: 14, inter: 2304, dim: 5120, lim: 10.0, rot: 0 };
    let kinds = [(GType::Iq1S, GType::Q2K), (GType::Iq2S, GType::Iq3Xxs), (GType::Iq3Xxs, GType::Q2K), (GType::Iq1S, GType::Iq2Xxs), (GType::Iq2Xxs, GType::Iq2S), (GType::Iq2Xs, GType::Iq2Xs), (GType::Iq1S, GType::Q2_0), (GType::Ptq1_0, GType::Iq2S)];
    let mats: Vec<(GType, GType, Vec<u8>, Vec<u8>, Vec<u8>)> = (0..10)
        .map(|e| {
            let (gu, dn) = kinds[e % kinds.len()];
            (gu, dn, random_rows(gu, c.inter, c.dim, &mut seed), random_rows(gu, c.inter, c.dim, &mut seed), random_rows(dn, c.dim, c.inter, &mut seed))
        })
        .collect();
    let items: Vec<((usize, usize), RawExpert)> =
        mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 })).collect();
    let new = GpuExperts::build(&g, c, &items, true).unwrap();
    let k = 6;
    for t in [1usize, 3, 6] {
        let mut sel = vec![0i32; t * k];
        for tt in 0..t {
            let mut picked = vec![];
            while picked.len() < k {
                let e = (rng(&mut seed) % 14) as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
        }
        let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
        let x: Vec<f32> = random_x(t * c.dim, 1.0, &mut seed);
        g.htod_sync(new.sel.ptr, &sel).unwrap();
        g.htod_sync(new.wts.ptr, &wts).unwrap();
        g.htod_sync(new.x.ptr, &x).unwrap();
        new.run_device_fast(&g, 1, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr).unwrap();
        let got: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        let mut emu = vec![0f32; t * c.dim];
        let xq: Vec<Vec<f32>> = (0..t).map(|tt| quantized(&x[tt * c.dim..(tt + 1) * c.dim])).collect();
        for (e, m) in mats.iter().enumerate() {
            let users: Vec<(usize, usize)> = (0..t).filter_map(|tt| sel[tt * k..(tt + 1) * k].iter().position(|&s| s == e as i32).map(|j| (tt, j))).collect();
            if users.is_empty() {
                continue;
            }
            let xs: Vec<&[f32]> = users.iter().map(|&(tt, _)| xq[tt].as_slice()).collect();
            let (gt, ut) = (mat_dots(m.0, &m.2, c.inter, c.dim, &xs), mat_dots(m.0, &m.3, c.inter, c.dim, &xs));
            let hs: Vec<Vec<f32>> = users
                .iter()
                .enumerate()
                .map(|(n, &(tt, j))| {
                    let h: Vec<f32> = (0..c.inter)
                        .map(|r| {
                            let (gv, uv) = (gt[n][r].min(c.lim), ut[n][r].clamp(-c.lim, c.lim));
                            bf16r(gv / (1.0 + (-gv).exp()) * uv * wts[tt * k + j])
                        })
                        .collect();
                    quantized(&h)
                })
                .collect();
            let hr: Vec<&[f32]> = hs.iter().map(|v| v.as_slice()).collect();
            let o = mat_dots(m.1, &m.4, c.dim, c.inter, &hr);
            for (n, &(tt, _)) in users.iter().enumerate() {
                for r in 0..c.dim {
                    emu[tt * c.dim + r] += o[n][r];
                }
            }
        }
        let ee = err(&emu, &got);
        eprintln!("moe IQ T={t}: vs the CPU emulation of quant_act + moe_*_fast: max err {ee:.1e} (of rms)");
        assert!(ee < 1e-3, "moe_*_fast semantics with IQ types");
    }
}

/// A batched decode step's tokens (up to `MAX_BATCH`) go through `run_device_fast` in tiles of 8: row j is the same bits as
/// token j run alone, with an expert every token picked (it is in every tile) and the tile edges at 8, 9, 16, 17 and 32 tokens.
#[test]
fn moe_fast_batch_rows_are_bit_identical_to_single_token() {
    let max_batch = dsx::handoff::MAX_BATCH;
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x7b3d_91c5_0e24_a6f1u64;
    let c = ExpCfg { n_layers: 2, n_experts: 14, inter: 2304, dim: 5120, lim: 10.0, rot: 0 };
    let kinds = [(GType::Iq1S, GType::Q2K), (GType::Iq2S, GType::Iq3Xxs), (GType::Iq2Xxs, GType::Iq2S), (GType::Iq2Xs, GType::Iq2Xs), (GType::Q2_0, GType::Q3K)];
    let mats: Vec<(GType, GType, Vec<u8>, Vec<u8>, Vec<u8>)> = (0..14)
        .map(|e| {
            let (gu, dn) = kinds[e % kinds.len()];
            (gu, dn, random_rows(gu, c.inter, c.dim, &mut seed), random_rows(gu, c.inter, c.dim, &mut seed), random_rows(dn, c.dim, c.inter, &mut seed))
        })
        .collect();
    let items: Vec<((usize, usize), RawExpert)> =
        mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 })).collect();
    let mut store = GpuExperts::build(&g, c, &items, true).unwrap();
    // the staging buffers start at 8 rows (a single-stream engine never needs more); the batch engine grows them
    store.reserve_rows(&g, max_batch).unwrap();
    let k = 6;
    for t in [8usize, 9, 16, 17, max_batch] {
        // expert 0 is every token's first pick; the others differ per token
        let mut sel = vec![0i32; t * k];
        for tt in 0..t {
            let mut picked = vec![0i32];
            while picked.len() < k {
                let e = 1 + (rng(&mut seed) % 13) as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
        }
        let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
        let x: Vec<f32> = random_x(t * c.dim, 1.0, &mut seed);
        g.htod_sync(store.sel.ptr, &sel).unwrap();
        g.htod_sync(store.wts.ptr, &wts).unwrap();
        g.htod_sync(store.x.ptr, &x).unwrap();
        store.run_device_fast(&g, 1, store.sel.ptr, store.wts.ptr, k, t, store.x.ptr, store.out.ptr).unwrap();
        let batch: Vec<f32> = g.download(store.out.ptr, t * c.dim).unwrap();
        for tt in 0..t {
            g.htod_sync(store.sel.ptr, &sel[tt * k..(tt + 1) * k]).unwrap();
            g.htod_sync(store.wts.ptr, &wts[tt * k..(tt + 1) * k]).unwrap();
            g.htod_sync(store.x.ptr, &x[tt * c.dim..(tt + 1) * c.dim]).unwrap();
            store.run_device_fast(&g, 1, store.sel.ptr, store.wts.ptr, k, 1, store.x.ptr, store.out.ptr).unwrap();
            let one: Vec<f32> = g.download(store.out.ptr, c.dim).unwrap();
            let same = one.iter().zip(&batch[tt * c.dim..(tt + 1) * c.dim]).all(|(a, b)| a.to_bits() == b.to_bits());
            assert!(same, "T={t}: row {tt} differs from the same token run alone");
        }
    }
}

/// `run_device_fast`'s one pass over 9..=MAX_BATCH tokens (`moe_plan32` + `moe_gu_fast32` + `moe_down_fast32`) against the
/// same tokens in tiles of 8: every output bit is the same (the one pass runs the tiles' own `tile_dot` per group of 8
/// tokens and adds each token's picks in the same order), also when no pick is resident, when every token picks the same
/// hot experts and when a layer has non-resident experts in the picks. Prints the one pass' speedup at B = 8, 16, 32.
#[test]
fn moe_fast_one_pass_matches_tiles_bit_for_bit() {
    let max_batch = dsx::handoff::MAX_BATCH;
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x3c6e_f372_fe94_f82bu64;
    let c = ExpCfg { n_layers: 3, n_experts: 24, inter: 2304, dim: 5120, lim: 10.0, rot: 0 };
    let kinds = [(GType::Iq1S, GType::Q2K), (GType::Iq2S, GType::Iq3Xxs), (GType::Iq2Xxs, GType::Iq2S), (GType::Iq2Xs, GType::Iq2Xs), (GType::Q2_0, GType::Q3K), (GType::Q8_0, GType::Q8_0)];
    // layer 1: experts 0..20 resident, 20..24 not; layer 0 holds none, layer 2 only the hot experts 0 and 1
    let resident = 20;
    let mats: Vec<(GType, GType, Vec<u8>, Vec<u8>, Vec<u8>)> = (0..resident)
        .map(|e| {
            let (gu, dn) = kinds[e % kinds.len()];
            (gu, dn, random_rows(gu, c.inter, c.dim, &mut seed), random_rows(gu, c.inter, c.dim, &mut seed), random_rows(dn, c.dim, c.inter, &mut seed))
        })
        .collect();
    let mut items: Vec<((usize, usize), RawExpert)> =
        mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 })).collect();
    for e in 0..2 {
        let m = &mats[e];
        items.push(((2, e), RawExpert { gate: &m.2, up: &m.3, down: &m.4, gu: m.0, dn: m.1 }));
    }
    let mut store = GpuExperts::build(&g, c, &items, true).unwrap();
    store.reserve_rows(&g, max_batch).unwrap();
    // the comparison below is vacuous if the one pass quietly falls back to tiles (DSX_MOE_BATCH32=0, no VRAM for the scratch)
    for l in 0..3 {
        assert!(store.one_pass_ready(l, max_batch) && store.one_pass_ready(l, 9), "layer {l}: the one-pass kernels are not in use (unset DSX_MOE_BATCH32?)");
    }
    let run = |store: &GpuExperts, k: usize, l: usize, t: usize, one_pass: bool| -> Vec<f32> {
        store.run_device_fast_mode(&g, l, store.sel.ptr, store.wts.ptr, k, t, store.x.ptr, store.out.ptr, one_pass).unwrap();
        g.download(store.out.ptr, t * c.dim).unwrap()
    };
    // 6 picks as the model routes, and 8 (the most a token may pick): at T = 32 that fills all 256 slots of moe_plan32
    for k in [6usize, 8] {
        for t in [9usize, 13, 16, 17, 24, max_batch] {
            // (layer, how the picks are drawn): spread over all 24 experts, all tokens on the same hot ones, partly hot
            for (l, mode) in [(1usize, "spread"), (1, "hot"), (1, "mixed"), (0, "spread"), (2, "spread")] {
                let mut sel = vec![0i32; t * k];
                for tt in 0..t {
                    let mut picked = vec![];
                    while picked.len() < k {
                        let e = match mode {
                            "hot" => (picked.len() + tt % 2) as i32, // k = 8: experts 0..8 or 1..9
                            "mixed" if picked.len() < 2 => picked.len() as i32,
                            _ => (rng(&mut seed) % c.n_experts as u64) as i32,
                        };
                        if !picked.contains(&e) {
                            picked.push(e);
                        }
                    }
                    sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
                }
                let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
                let x: Vec<f32> = random_x(t * c.dim, 1.0, &mut seed);
                g.htod_sync(store.sel.ptr, &sel).unwrap();
                g.htod_sync(store.wts.ptr, &wts).unwrap();
                g.htod_sync(store.x.ptr, &x).unwrap();
                let tiled = run(&store, k, l, t, false);
                let once = run(&store, k, l, t, true);
                let again = run(&store, k, l, t, true);
                for tt in 0..t {
                    let r = tt * c.dim..(tt + 1) * c.dim;
                    assert!(tiled[r.clone()].iter().zip(&once[r.clone()]).all(|(a, b)| a.to_bits() == b.to_bits()), "K={k} T={t} layer {l} {mode}: row {tt} of the one pass differs from the tiles");
                }
                assert!(once.iter().zip(&again).all(|(a, b)| a.to_bits() == b.to_bits()), "K={k} T={t} layer {l} {mode}: the one pass is not deterministic");
                if l == 0 {
                    assert!(once.iter().all(|&v| v == 0.0), "nothing resident gives zeros");
                }
            }
        }
    }
    // speed: tiles vs one pass on spread picks, 3 warm-up and 20 timed calls each
    let k = 6;
    let mut report = vec![];
    for t in [8usize, 16, max_batch] {
        let mut sel = vec![0i32; t * k];
        for tt in 0..t {
            let mut picked = vec![];
            while picked.len() < k {
                let e = (rng(&mut seed) % resident as u64) as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
        }
        g.htod_sync(store.sel.ptr, &sel).unwrap();
        g.htod_sync(store.wts.ptr, &vec![0.1f32; t * k]).unwrap();
        g.htod_sync(store.x.ptr, &random_x(t * c.dim, 1.0, &mut seed)).unwrap();
        let mut ms = [0f64; 2];
        for (i, one_pass) in [false, true].into_iter().enumerate() {
            let go = |n: usize| {
                for _ in 0..n {
                    store.run_device_fast_mode(&g, 1, store.sel.ptr, store.wts.ptr, k, t, store.x.ptr, store.out.ptr, one_pass).unwrap();
                }
                g.sync().unwrap();
            };
            go(3);
            let t0 = std::time::Instant::now();
            go(20);
            ms[i] = t0.elapsed().as_secs_f64() * 1e3 / 20.0;
        }
        report.push(format!("B={t}: tiles {:.3} ms, one pass {:.3} ms ({:.2}x)", ms[0], ms[1], ms[0] / ms[1]));
        if t > 8 && std::env::var("DSX_BATCH32_STRICT_SPEEDUP").is_ok_and(|v| v == "1") {
            assert!(ms[1] <= ms[0] * 1.05, "B={t}: the one pass ({:.3} ms) is slower than the tiles ({:.3} ms)", ms[1], ms[0]);
        }
    }
    eprintln!("moe one pass vs tiles of 8, layer 1, 6 picks of 20 resident experts: {}", report.join("; "));
}

/// Host-side `AttnDesc` of gpumodel/batch.rs: `BatchAttn` in batch32_kernels.cuh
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

/// The decode step's per-stream attention launches (`kv_norm_rope_store`, `sparse_attn_tile75`, `sparse_attn_merge_rf`, one set
/// per stream) against the batched kernels (one launch for every window row, one per chunk of 8 streams for the attention
/// and the merge): window rows, split partials and outputs agree bit for bit. Streams differ in position (window partly
/// filled, ring wrapped), compressed rows (0, 7, 100, 512) and split count (16- and 32-row splits).
#[test]
fn batch_attention_matches_single_stream_launches() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x243f_6a88_85a3_08d3u64;
    let (h, hd, w, rd, cmax) = (64usize, 512usize, 128usize, 64usize, 700usize);
    let scale = 1.0 / (hd as f32).sqrt();
    let bf16s = |n: usize, seed: &mut u64| -> Vec<u16> { (0..n).map(|_| half::bf16::from_f32(((rng(seed) % 2001) as f32 / 1000.0 - 1.0) * 2.0).to_bits()).collect() };
    let f32s = |n: usize, seed: &mut u64, lo: f32, hi: f32| -> Vec<f32> { (0..n).map(|_| lo + (hi - lo) * (rng(seed) % 10_000) as f32 / 10_000.0).collect() };
    let freqs = g.upload(&(0..rd / 2).map(|p| 1.0f32 / 10000f32.powf(p as f32 / (rd / 2) as f32)).collect::<Vec<_>>()).unwrap();
    let sinks = g.upload(&f32s(h, &mut seed, -1.0, 1.0)).unwrap();
    let kvw = g.upload(&f32s(hd, &mut seed, 0.5, 1.5)).unwrap();
    let (k_tp, k_kv, k_mg) = (g.kernel("sparse_attn_tile75").unwrap(), g.kernel("kv_norm_rope_store").unwrap(), g.kernel("sparse_attn_merge_rf").unwrap());
    let (b_tp, b_kv, b_mg) = (g.kernel("sparse_attn_tile75_batch").unwrap(), g.kernel("kv_norm_rope_store_batch").unwrap(), g.kernel("sparse_attn_merge_rf_batch").unwrap());
    for b in [1usize, 5, 8, 11, 32] {
        let pos_of = |s: usize| [3usize, 100, 127, 128, 500, 1000, 40, 2047][s % 8];
        let k_of = |s: usize| [0usize, 7, 100, 512, 512, 0, 100, 7][(s * 3) % 8];
        let tile_of = |s: usize| if s % 2 == 0 { 16 } else { 32 };
        let splits = |s: usize| (w + k_of(s)).div_ceil(tile_of(s));
        let q = g.upload(&f32s(b * h * hd, &mut seed, -1.0, 1.0)).unwrap();
        let kv_in = f32s(b * hd, &mut seed, -1.0, 1.0);
        let kv_ref = g.upload(&kv_in).unwrap();
        // per stream: window rings (reference and batch copy), compressed cache, indices, valid-row table of 256 ints
        let mut wins = vec![];
        let mut comps = vec![];
        let mut cidx = vec![];
        let mut tokp = vec![-1i32; b * 256];
        for s in 0..b {
            let wh = bf16s(w * hd, &mut seed);
            wins.push((g.upload(&wh).unwrap(), g.upload(&wh).unwrap()));
            comps.push(g.upload(&bf16s(cmax * hd, &mut seed)).unwrap());
            let mut idx: Vec<i32> = vec![];
            while idx.len() < k_of(s).max(1) {
                let r = (rng(&mut seed) % cmax as u64) as i32;
                if !idx.contains(&r) {
                    idx.push(r);
                }
            }
            cidx.push(g.upload(&idx).unwrap());
            let t = pos_of(s);
            let oldest = t % w + 1;
            let tp = &mut tokp[s * 256..(s + 1) * 256];
            for (j, i) in (oldest..w).chain(0..oldest).enumerate() {
                tp[j] = if i > t { -1 } else { i as i32 };
            }
            tp[w] = (t + 1) as i32;
            tp[w + 1] = ((t + 1) / 2) as i32;
        }
        let tokp_d = g.upload(&tokp).unwrap();
        // reference: per stream kv store, tile, merge
        let o_ref = g.alloc_zeroed(b * h * hd * 4).unwrap();
        let mut parts_ref = vec![];
        for s in 0..b {
            let (t, ks, ss) = (pos_of(s), k_of(s), splits(s));
            let part = g.alloc_zeroed(ss * h * (hd + 2) * 4).unwrap();
            let (win, comp_p) = (wins[s].0.ptr, if ks > 0 { comps[s].ptr } else { 0 });
            g.launch(k_kv, (1, 1, 1), 1024, 0, &[Arg::P(kv_ref.ptr + (s * hd * 4) as u64), Arg::P(kvw.ptr), Arg::I(hd as i32), Arg::F(1e-6), Arg::P(freqs.ptr), Arg::I(rd as i32), Arg::I(t as i32), Arg::P(win + ((t % w) * hd * 2) as u64)]).unwrap();
            g.launch(k_tp, (1, (h / 16) as u32, ss as u32), 256, 0, &[Arg::P(q.ptr + (s * h * hd * 4) as u64), Arg::P(win), Arg::P(tokp_d.ptr + (s * 256 * 4) as u64), Arg::I(w as i32), Arg::P(comp_p), Arg::P(cidx[s].ptr), Arg::I(ks as i32), Arg::P(part.ptr), Arg::I(h as i32), Arg::I(hd as i32), Arg::F(scale)]).unwrap();
            g.launch(k_mg, (1, h as u32, 1), (hd / 2) as u32, 0, &[Arg::P(part.ptr), Arg::I(ss as i32), Arg::P(sinks.ptr), Arg::P(o_ref.ptr + (s * h * hd * 4) as u64), Arg::I(h as i32), Arg::I(hd as i32), Arg::P(freqs.ptr), Arg::I(rd as i32), Arg::I(t as i32)]).unwrap();
            parts_ref.push(part);
        }
        // batched, with a looser and a tight stride between the streams' partial buffers
        let max_splits = (0..b).map(splits).max().unwrap();
        for part_ld in [64 * h * (hd + 2), max_splits * h * (hd + 2)] {
            let kv_run = g.upload(&kv_in).unwrap();
            let wins_run: Vec<Buf> = (0..b).map(|s| g.upload(&g.download::<u16>(wins[s].1.ptr, w * hd).unwrap()).unwrap()).collect();
            let descs: Vec<BatchAttn> = (0..b)
                .map(|s| BatchAttn { win: wins_run[s].ptr, comp: if k_of(s) > 0 { comps[s].ptr } else { 0 }, comp_idx: cidx[s].ptr, k: k_of(s) as i32, s: splits(s) as i32, pos: pos_of(s) as i32, pad: 0 })
                .collect();
            let dd = g.upload(&descs).unwrap();
            let (part, o) = (g.alloc_zeroed(8 * part_ld * 4).unwrap(), g.alloc_zeroed(b * h * hd * 4).unwrap());
            g.launch(b_kv, (b as u32, 1, 1), 1024, 0, &[Arg::P(kv_run.ptr), Arg::P(kvw.ptr), Arg::I(hd as i32), Arg::F(1e-6), Arg::P(freqs.ptr), Arg::I(rd as i32), Arg::P(dd.ptr), Arg::I(w as i32)]).unwrap();
            let mut got_parts: Vec<Vec<f32>> = vec![vec![]; b];
            for c0 in (0..b).step_by(8) {
                let n = (b - c0).min(8);
                let dc = dd.ptr + (c0 * std::mem::size_of::<BatchAttn>()) as u64;
                let s_max = (c0..c0 + n).map(splits).max().unwrap() as u32;
                g.launch(b_tp, (n as u32, (h / 16) as u32, s_max), 256, 0, &[Arg::P(q.ptr + (c0 * h * hd * 4) as u64), Arg::P(tokp_d.ptr + (c0 * 256 * 4) as u64), Arg::I(256), Arg::I(w as i32), Arg::P(part.ptr), Arg::I(part_ld as i32), Arg::P(dc), Arg::I(h as i32), Arg::I(hd as i32), Arg::F(scale)]).unwrap();
                // the chunk's partials are read back before the next chunk reuses the slots
                g.sync().unwrap();
                for i in 0..n {
                    got_parts[c0 + i] = g.download(part.ptr + (i * part_ld * 4) as u64, splits(c0 + i) * h * (hd + 2)).unwrap();
                }
                g.launch(b_mg, (n as u32, h as u32, 1), (hd / 2) as u32, 0, &[Arg::P(part.ptr), Arg::I(part_ld as i32), Arg::P(sinks.ptr), Arg::P(o.ptr + (c0 * h * hd * 4) as u64), Arg::I(h as i32), Arg::I(hd as i32), Arg::P(freqs.ptr), Arg::I(rd as i32), Arg::P(dc)]).unwrap();
            }
            g.sync().unwrap();
            let bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
            let (want_o, got_o): (Vec<f32>, Vec<f32>) = (g.download(o_ref.ptr, b * h * hd).unwrap(), g.download(o.ptr, b * h * hd).unwrap());
            assert!(bits(&want_o, &got_o), "B={b} part_ld={part_ld}: merged attention output differs");
            assert!(bits(&g.download::<f32>(kv_ref.ptr, b * hd).unwrap(), &g.download::<f32>(kv_run.ptr, b * hd).unwrap()), "B={b}: normalized kv rows differ");
            for s in 0..b {
                let want: Vec<f32> = g.download(parts_ref[s].ptr, splits(s) * h * (hd + 2)).unwrap();
                assert!(bits(&want, &got_parts[s]), "B={b} part_ld={part_ld}: stream {s} split partials differ");
                let (wr, wb): (Vec<u16>, Vec<u16>) = (g.download(wins[s].0.ptr, w * hd).unwrap(), g.download(wins_run[s].ptr, w * hd).unwrap());
                assert!(wr == wb, "B={b}: stream {s} window ring differs");
            }
        }
    }
}

/// IQ1_S decode (`tile_iq1s`, grid in shared memory): `run_device_fast` over a store of IQ1_S experts at B = 1, 4, 8 against the CPU
/// emulation of quant_act + moe_*_fast (negative scales, every qh scale / delta-sign pattern from random blocks), every token of a batch
/// bit-identical to the same token alone, the one-pass 32-token kernels (same tile) bit-identical to tiles of 8 at B = 16 and 32, then the
/// weight bandwidth of the call. ncu measured 117-147 GB/s of the 616 GB/s for the previous kernels (grid gather through L1); run this on
/// the same rig for the new figure and A/B it against a build of 9cb6494:
/// `cargo test --release --features cuda --test gpu_expert_fast test_iq1s_moe_fast_speed_and_parity -- --nocapture`.
/// The timed call includes its two quant_act launches (not subtracted); GB/s counts each distinct expert's gate + up + down bytes once.
/// Wave 12A: at B = 1, 4, 8 the same call also runs through the merged `moe_gu_fast` / `moe_down_fast` (DSX_IQ1S_TILE_V2=0, `set_iq1s_v2(false)`) and
/// through the IQ1_S-only kernels (=1): outputs bit for bit, then the two timed side by side (merged, only, merged, only: the legs alternate).
#[test]
fn test_iq1s_moe_fast_speed_and_parity() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x1b5e_7a11_c0de_f00du64;
    let c = ExpCfg { n_layers: 2, n_experts: 16, inter: 2304, dim: 5120, lim: 10.0, rot: 0 };
    let mut mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..c.n_experts)
        .map(|_| {
            (
                random_rows(GType::Iq1S, c.inter, c.dim, &mut seed),
                random_rows(GType::Iq1S, c.inter, c.dim, &mut seed),
                random_rows(GType::Iq1S, c.dim, c.inter, &mut seed),
            )
        })
        .collect();
    for m in mats.iter_mut() {
        for raw in [&mut m.0, &mut m.1, &mut m.2] {
            for blk in (0..raw.len() / 50).step_by(5) {
                raw[blk * 50 + 1] |= 0x80; // negative d (f16 sign bit)
            }
        }
    }
    let items: Vec<((usize, usize), RawExpert)> =
        mats.iter().enumerate().map(|(e, m)| ((1, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu: GType::Iq1S, dn: GType::Iq1S })).collect();
    let mut new = GpuExperts::build(&g, c, &items, true).unwrap();
    assert!(new.is_fast());
    let k = 6;
    let expert_bytes = (3 * c.inter * c.dim / 256 * 50) as f64;
    // t tokens' picks (k distinct of the 16 experts each), weights and activations, uploaded
    let draw = |t: usize, seed: &mut u64, new: &GpuExperts| -> (Vec<i32>, Vec<f32>, Vec<f32>) {
        let mut sel = vec![0i32; t * k];
        for tt in 0..t {
            let mut picked = vec![];
            while picked.len() < k {
                let e = (rng(seed) % c.n_experts as u64) as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
        }
        let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(seed) % 100) as f32 * 0.003).collect();
        let x: Vec<f32> = random_x(t * c.dim, 1.0, seed);
        g.htod_sync(new.sel.ptr, &sel).unwrap();
        g.htod_sync(new.wts.ptr, &wts).unwrap();
        g.htod_sync(new.x.ptr, &x).unwrap();
        (sel, wts, x)
    };
    // the timed loop: the whole call, warm
    let bench = |new: &GpuExperts, sel: &[i32], t: usize, one_pass: bool, what: &str| {
        let mut d = sel.to_vec();
        d.sort();
        d.dedup();
        for _ in 0..5 {
            new.run_device_fast_mode(&g, 1, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr, one_pass).unwrap();
        }
        g.sync().unwrap();
        let n = 100;
        let t0 = Instant::now();
        for _ in 0..n {
            new.run_device_fast_mode(&g, 1, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr, one_pass).unwrap();
        }
        g.sync().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
        let gbs = d.len() as f64 * expert_bytes / (us * 1e-6) / 1e9;
        eprintln!("iq1s moe {what} B={t}: {us:.1} us/call, {} distinct experts ({:.1} MB of weights), {gbs:.1} GB/s of weights (previous kernels, ncu: 117-147)", d.len(), d.len() as f64 * expert_bytes / 1e6);
        assert!(us > 0.0 && gbs.is_finite());
    };
    for t in [1usize, 4, 8] {
        let (sel, wts, x) = draw(t, &mut seed, &new);
        new.run_device_fast(&g, 1, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr).unwrap();
        let got: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        // the CPU emulation of quant_act + moe_gu_fast + quant_act + moe_down_fast
        let mut emu = vec![0f32; t * c.dim];
        let xq: Vec<Vec<f32>> = (0..t).map(|tt| quantized(&x[tt * c.dim..(tt + 1) * c.dim])).collect();
        for (e, m) in mats.iter().enumerate() {
            let users: Vec<(usize, usize)> = (0..t).filter_map(|tt| sel[tt * k..(tt + 1) * k].iter().position(|&s| s == e as i32).map(|j| (tt, j))).collect();
            if users.is_empty() {
                continue;
            }
            let xs: Vec<&[f32]> = users.iter().map(|&(tt, _)| xq[tt].as_slice()).collect();
            let (gt, ut) = (mat_dots(GType::Iq1S, &m.0, c.inter, c.dim, &xs), mat_dots(GType::Iq1S, &m.1, c.inter, c.dim, &xs));
            let hs: Vec<Vec<f32>> = users
                .iter()
                .enumerate()
                .map(|(n, &(tt, j))| {
                    let h: Vec<f32> = (0..c.inter)
                        .map(|r| {
                            let (gv, uv) = (gt[n][r].min(c.lim), ut[n][r].clamp(-c.lim, c.lim));
                            bf16r(gv / (1.0 + (-gv).exp()) * uv * wts[tt * k + j])
                        })
                        .collect();
                    quantized(&h)
                })
                .collect();
            let hr: Vec<&[f32]> = hs.iter().map(|v| v.as_slice()).collect();
            let o = mat_dots(GType::Iq1S, &m.2, c.dim, c.inter, &hr);
            for (n, &(tt, _)) in users.iter().enumerate() {
                for r in 0..c.dim {
                    emu[tt * c.dim + r] += o[n][r];
                }
            }
        }
        let ee = err(&emu, &got);
        eprintln!("iq1s moe B={t}: vs the CPU emulation of quant_act + moe_*_fast: max err {ee:.1e} (of rms)");
        assert!(ee < 1e-3, "IQ1_S moe_*_fast semantics at B={t}");
        // every token of the batch is bit-identical to the same token alone
        if t > 1 {
            for tt in 0..t {
                g.htod_sync(new.sel.ptr, &sel[tt * k..(tt + 1) * k]).unwrap();
                g.htod_sync(new.wts.ptr, &wts[tt * k..(tt + 1) * k]).unwrap();
                g.htod_sync(new.x.ptr, &x[tt * c.dim..(tt + 1) * c.dim]).unwrap();
                new.run_device_fast(&g, 1, new.sel.ptr, new.wts.ptr, k, 1, new.x.ptr, new.out.ptr).unwrap();
                let one: Vec<f32> = g.download(new.out.ptr, c.dim).unwrap();
                assert!(one.iter().zip(&got[tt * c.dim..(tt + 1) * c.dim]).all(|(a, b)| a.to_bits() == b.to_bits()), "B={t}: token {tt} differs from the same token alone");
            }
            g.htod_sync(new.sel.ptr, &sel).unwrap();
            g.htod_sync(new.wts.ptr, &wts).unwrap();
            g.htod_sync(new.x.ptr, &x).unwrap();
        }
        bench(&new, &sel, t, true, "");
        // the merged kernels (DSX_IQ1S_TILE_V2=0) against the IQ1_S-only kernels (=1): the same bits, then the same call timed both ways
        let call = |e: &GpuExperts| {
            let (sel, wts, x, out) = (e.sel.ptr, e.wts.ptr, e.x.ptr, e.out.ptr);
            e.run_device_fast(&g, 1, sel, wts, k, t, x, out).unwrap();
        };
        let was = new.iq1s_v2();
        new.set_iq1s_v2(false);
        assert_eq!(new.iq1s_kernels_in_use(1), (false, false), "the merged kernels run with DSX_IQ1S_TILE_V2=0");
        call(&new);
        let merged: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        new.set_iq1s_v2(true);
        assert_eq!(new.iq1s_kernels_in_use(1), (true, true), "layer 1 is all IQ1_S: the IQ1_S-only kernels run");
        call(&new);
        let only: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let msg = format!("B={t}: the IQ1_S-only kernels differ from the merged ones");
        assert!(bits(&merged) == bits(&only), "{msg}");
        eprintln!("iq1s moe B={t}: the IQ1_S-only kernels are bit-identical to the merged ones");
        for on in [false, true, false, true] {
            new.set_iq1s_v2(on);
            let what = if on { "V2=1 (IQ1_S-only kernels)" } else { "V2=0 (merged kernels)" };
            bench(&new, &sel, t, true, what);
        }
        new.set_iq1s_v2(was);
    }
    // B > 8: moe_gu_fast32 / moe_down_fast32 (the same tile, the table filled once per block for all groups of 8 tokens) against tiles of 8
    let max_batch = dsx::handoff::MAX_BATCH;
    new.reserve_rows(&g, max_batch).unwrap();
    assert!(new.one_pass_ready(1, max_batch), "the one-pass kernels are not in use (unset DSX_MOE_BATCH32?)");
    for t in [16usize, max_batch] {
        let (sel, _, _) = draw(t, &mut seed, &new);
        new.run_device_fast_mode(&g, 1, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr, false).unwrap();
        let tiles: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        new.run_device_fast_mode(&g, 1, new.sel.ptr, new.wts.ptr, k, t, new.x.ptr, new.out.ptr, true).unwrap();
        let one: Vec<f32> = g.download(new.out.ptr, t * c.dim).unwrap();
        assert!(tiles.iter().zip(&one).all(|(a, b)| a.to_bits() == b.to_bits()), "B={t}: the one-pass kernels differ from tiles of 8");
        eprintln!("iq1s moe B={t}: one pass bit-identical to tiles of 8");
        bench(&new, &sel, t, true, "one-pass");
    }
}
