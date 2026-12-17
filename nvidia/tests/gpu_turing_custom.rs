#![cfg(feature = "cuda")]
//! Rigorous on-hardware parity + microbenchmark verification of our custom Turing (sm_75) kernels:
//!   1. indexer_score_tc75 vs indexer_score (FP16 m16n8k8 prefill sparse indexer)
//!   2. sparse_attn_tile75 vs sparse_attn_tile (AP_R=16, 3 blocks/SM split-K decode/verify attention)
//!   3. gemv_q8_imma75 + quant_act_q8_75 vs gemv_q8r (INT8 m8n8k16 multi-token dense Q8_0 GEMM)
//!   4. verify_route_mask vs exact CPU reference (singleton-tail pruning, bit-identical untouched rows, union counts)
//!   5. iq2xxs_gemm_hmma75_{t16,t32,t64} (fused IQ2_XXS prefill GEMM on f16 tensor cores) vs an exact CPU decode and vs
//!      dequant_f16_iq8 + cuBLAS: both weight layouts, misaligned weights, M and N tails, padded ldy, determinism, speed
//!   6. iq1s_gemm_hmma75_{t16,t32,t64}: the same checks for the fused IQ1_S GEMM (the same test body, a different format)
//!
//! Run on a Turing (sm_75) GPU, e.g. the second GPU of a 2x RTX 2080 Ti box:
//!   CUDA_VISIBLE_DEVICES=1 cargo test --release -p dsx --features cuda --test gpu_turing_custom -- --nocapture

use dsx::gpu::*;
use half::{bf16, f16};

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

#[test]
fn test_indexer_score_tc75_parity_and_speed() {
    let g = Gpu::new(0).unwrap();
    if g.arch != 75 {
        println!("skipping indexer_score_tc75 on sm_{}", g.arch);
        return;
    }
    let k_ref = g.kernel("indexer_score").unwrap();
    let k_tc = g.kernel("indexer_score_tc75").unwrap();
    g.bind();
    let _ = g.set_smem_carveout(k_tc, 100);

    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let ih = 32usize;
    let id = 128usize;

    // 1. Parity test across odd T and N with varying n_vis masks (including partial tiles and n_vis == 0).
    for &(t, n) in &[(1usize, 77usize), (5, 257), (17, 1029), (64, 4096)] {
        let q: Vec<f32> = (0..t * ih * id).map(|_| bf16::from_f32(rng.unif() * 2.0).to_f32()).collect();
        let k: Vec<bf16> = (0..n * id).map(|_| bf16::from_f32(rng.unif() * 2.0)).collect();
        let w: Vec<f32> = (0..t * ih).map(|_| bf16::from_f32((rng.unif() + 1.0) * 0.5).to_f32()).collect();
        let n_vis: Vec<i32> = (0..t)
            .map(|i| {
                if i == 0 {
                    0
                } else if i == t - 1 {
                    n as i32
                } else {
                    ((i * 137) % (n + 1)) as i32
                }
            })
            .collect();

        let dq = g.upload(&q).unwrap();
        let dk = g.upload(&k).unwrap();
        let dw = g.upload(&w).unwrap();
        let dn = g.upload(&n_vis).unwrap();
        let s_ref = g.alloc_zeroed(t * n * 4).unwrap();
        let s_tc = g.alloc_zeroed(t * n * 4).unwrap();

        g.launch(
            k_ref,
            ((n as u32).div_ceil(8), t as u32, 1),
            256,
            0,
            &[
                Arg::P(dq.ptr),
                Arg::P(dk.ptr),
                Arg::P(dw.ptr),
                Arg::P(s_ref.ptr),
                Arg::P(dn.ptr),
                Arg::I(n as i32),
                Arg::I(ih as i32),
                Arg::I(id as i32),
            ],
        )
        .unwrap();

        let qb = t.div_ceil(4);
        let seg = (g.sms * 6).div_ceil(qb).clamp(1, n.div_ceil(64));
        g.launch(
            k_tc,
            (qb as u32, seg as u32, 1),
            128,
            0,
            &[
                Arg::P(dq.ptr),
                Arg::P(dk.ptr),
                Arg::P(dw.ptr),
                Arg::P(s_tc.ptr),
                Arg::P(dn.ptr),
                Arg::I(n as i32),
                Arg::I(ih as i32),
                Arg::I(id as i32),
                Arg::I(t as i32),
            ],
        )
        .unwrap();
        g.sync().unwrap();

        let h_ref: Vec<f32> = read_vec(&g, s_ref.ptr, t * n);
        let h_tc: Vec<f32> = read_vec(&g, s_tc.ptr, t * n);

        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;
        let mut rms_ref = 0.0f64;
        let mut rms_err = 0.0f64;
        for i in 0..t * n {
            let r = h_ref[i];
            let c = h_tc[i];
            if r.is_infinite() && r.is_sign_negative() {
                assert!(
                    c.is_infinite() && c.is_sign_negative(),
                    "T={t} N={n} idx={i}: expected -inf, got {c}"
                );
                continue;
            }
            assert!(c.is_finite(), "T={t} N={n} idx={i}: non-finite {c} vs ref {r}");
            let e = (r - c).abs();
            max_abs = max_abs.max(e);
            if r.abs() > 1e-2 {
                max_rel = max_rel.max(e / r.abs());
            }
            rms_ref += (r as f64) * (r as f64);
            rms_err += (e as f64) * (e as f64);
        }
        let nrms = if rms_ref > 0.0 { (rms_err / rms_ref).sqrt() } else { 0.0 };
        println!("indexer_score_tc75 T={t:3} N={n:4}: max_abs={max_abs:.3e} max_rel={max_rel:.3e} nrms={nrms:.3e}");
        assert!(nrms < 2e-3, "nrms too high: {nrms}");
    }

    // 2. Real prefill-scale speed benchmark: SUB=256 queries x N=16384 positions
    let (t, n) = (256usize, 16384usize);
    let q: Vec<f32> = (0..t * ih * id).map(|_| bf16::from_f32(rng.unif()).to_f32()).collect();
    let k: Vec<bf16> = (0..n * id).map(|_| bf16::from_f32(rng.unif())).collect();
    let w: Vec<f32> = vec![0.125f32; t * ih];
    let n_vis: Vec<i32> = vec![n as i32; t];
    let dq = g.upload(&q).unwrap();
    let dk = g.upload(&k).unwrap();
    let dw = g.upload(&w).unwrap();
    let dn = g.upload(&n_vis).unwrap();
    let sc = g.alloc_zeroed(t * n * 4).unwrap();

    let ms_ref = time_ms(&g, 15, || {
        g.launch(
            k_ref,
            ((n as u32).div_ceil(8), t as u32, 1),
            256,
            0,
            &[
                Arg::P(dq.ptr),
                Arg::P(dk.ptr),
                Arg::P(dw.ptr),
                Arg::P(sc.ptr),
                Arg::P(dn.ptr),
                Arg::I(n as i32),
                Arg::I(ih as i32),
                Arg::I(id as i32),
            ],
        )
    });
    let qb = t.div_ceil(4);
    let seg = (g.sms * 6).div_ceil(qb).clamp(1, n.div_ceil(64));
    let ms_tc = time_ms(&g, 15, || {
        g.launch(
            k_tc,
            (qb as u32, seg as u32, 1),
            128,
            0,
            &[
                Arg::P(dq.ptr),
                Arg::P(dk.ptr),
                Arg::P(dw.ptr),
                Arg::P(sc.ptr),
                Arg::P(dn.ptr),
                Arg::I(n as i32),
                Arg::I(ih as i32),
                Arg::I(id as i32),
                Arg::I(t as i32),
            ],
        )
    });
    let flops = 2.0 * (t as f64) * (n as f64) * (ih as f64) * (id as f64);
    println!(
        "indexer_score BENCH T={t} N={n}: ref={ms_ref:.3} ms ({:.1} TF/s) | tc75={ms_tc:.3} ms ({:.1} TF/s) -> {:.2}x speedup!",
        flops / (ms_ref * 1e-3) / 1e12,
        flops / (ms_tc * 1e-3) / 1e12,
        ms_ref / ms_tc
    );
    assert!(ms_tc < ms_ref, "expected tc75 ({ms_tc:.3} ms) < ref ({ms_ref:.3} ms)");
}

#[test]
fn test_sparse_attn_tile75_parity_and_speed() {
    let g = Gpu::new(0).unwrap();
    let k_ref = g.kernel("sparse_attn_tile").unwrap();
    let k_75 = g.kernel("sparse_attn_tile75").unwrap();
    let k_merge = g.kernel("sparse_attn_merge").unwrap();
    g.bind();
    let _ = g.set_smem_carveout(k_75, 100);

    let (h, hd, w, k) = (64usize, 512usize, 128usize, 512usize);
    let scale = 1.0f32 / (hd as f32).sqrt();
    let mut rng = Rng(0xCAFE_BABE_1337_0001);

    for &t in &[1usize, 4, 8] {
        let q: Vec<f32> = (0..t * h * hd).map(|_| rng.unif() * 3.0).collect();
        let win: Vec<bf16> = (0..w * hd).map(|_| bf16::from_f32(rng.unif() * 3.0)).collect();
        let comp: Vec<bf16> = (0..k * hd).map(|_| bf16::from_f32(rng.unif() * 3.0)).collect();
        let win_idx: Vec<i32> = (0..t * w).map(|i| if i % 19 == 0 { -1 } else { (i % w) as i32 }).collect();
        let comp_idx: Vec<i32> = (0..t * k).map(|i| if i % 23 == 0 { -1 } else { (i % k) as i32 }).collect();
        let sinks: Vec<f32> = (0..h).map(|_| rng.unif() * 0.5).collect();

        let dq = g.upload(&q).unwrap();
        let dwin = g.upload(&win).unwrap();
        let dcomp = g.upload(&comp).unwrap();
        let dwi = g.upload(&win_idx).unwrap();
        let dci = g.upload(&comp_idx).unwrap();
        let dsinks = g.upload(&sinks).unwrap();

        let s_ref = (w + k).div_ceil(32); // 20 splits
        let s_75 = (w + k).div_ceil(16);  // 40 splits (16-row tiles, 3 blocks/SM)
        let part_ref = g.alloc_zeroed(t * s_ref * h * (hd + 2) * 4).unwrap();
        let part_75 = g.alloc_zeroed(t * s_75 * h * (hd + 2) * 4).unwrap();
        let out_ref = g.alloc_zeroed(t * h * hd * 4).unwrap();
        let out_75 = g.alloc_zeroed(t * h * hd * 4).unwrap();

        let run_ref = || -> anyhow::Result<()> {
            g.launch(
                k_ref,
                (t as u32, (h / 16) as u32, s_ref as u32),
                256,
                0,
                &[
                    Arg::P(dq.ptr), Arg::P(dwin.ptr), Arg::P(dwi.ptr), Arg::I(w as i32),
                    Arg::P(dcomp.ptr), Arg::P(dci.ptr), Arg::I(k as i32),
                    Arg::P(part_ref.ptr), Arg::I(h as i32), Arg::I(hd as i32), Arg::F(scale),
                ],
            )?;
            g.launch(
                k_merge,
                (t as u32, h as u32, 1),
                256,
                0,
                &[
                    Arg::P(part_ref.ptr), Arg::I(s_ref as i32), Arg::P(dsinks.ptr), Arg::P(out_ref.ptr),
                    Arg::I(h as i32), Arg::I(hd as i32),
                ],
            )
        };

        let run_75 = |s: usize| -> anyhow::Result<()> {
            g.launch(
                k_75,
                (t as u32, (h / 16) as u32, s as u32),
                256,
                0,
                &[
                    Arg::P(dq.ptr), Arg::P(dwin.ptr), Arg::P(dwi.ptr), Arg::I(w as i32),
                    Arg::P(dcomp.ptr), Arg::P(dci.ptr), Arg::I(k as i32),
                    Arg::P(part_75.ptr), Arg::I(h as i32), Arg::I(hd as i32), Arg::F(scale),
                ],
            )?;
            g.launch(
                k_merge,
                (t as u32, h as u32, 1),
                256,
                0,
                &[
                    Arg::P(part_75.ptr), Arg::I(s as i32), Arg::P(dsinks.ptr), Arg::P(out_75.ptr),
                    Arg::I(h as i32), Arg::I(hd as i32),
                ],
            )
        };

        run_ref().unwrap();
        run_75(s_75).unwrap();
        g.sync().unwrap();

        let h_ref: Vec<f32> = read_vec(&g, out_ref.ptr, t * h * hd);
        let h_75: Vec<f32> = read_vec(&g, out_75.ptr, t * h * hd);
        let mut max_abs = 0.0f32;
        for i in 0..h_ref.len() {
            max_abs = max_abs.max((h_ref[i] - h_75[i]).abs());
        }
        assert!(max_abs < 2e-2, "T={t}: sparse_attn_tile75 max_abs={max_abs}");

        let ms_ref = time_ms(&g, 40, run_ref);
        let ms_75_40 = time_ms(&g, 40, || run_75(s_75));
        let ms_75_20 = time_ms(&g, 40, || run_75(s_ref));
        println!(
            "sparse_attn_tile75 T={t}: max_abs={max_abs:.2e} | tile(S=20)={:.1} us | tile75(S=40)={:.1} us ({:.2}x) | tile75(S=20)={:.1} us ({:.2}x)",
            ms_ref * 1e3,
            ms_75_40 * 1e3,
            ms_ref / ms_75_40,
            ms_75_20 * 1e3,
            ms_ref / ms_75_20,
        );
    }
}

#[test]
fn test_gemv_q8_imma75_parity_and_speed() {
    let g = Gpu::new(0).unwrap();
    if g.arch != 75 {
        println!("skipping gemv_q8_imma75 on sm_{}", g.arch);
        return;
    }
    let k_ref = g.kernel("gemv_q8r").unwrap();
    let k_q = g.kernel("quant_act_q8_75").unwrap();
    let k_imma = g.kernel("gemv_q8_imma75").unwrap();

    // Realistic DeepSeek-V4.1 dense projection shape: o_b / gate / up ~ 5120 x 5120
    let (rows, k) = (5120usize, 5120usize);
    let nb = k / 32;
    let mut rng = Rng(0xFEED_FACE_9999_0007);
    let qs: Vec<i8> = (0..rows * k).map(|_| ((rng.next() % 251) as i32 - 125) as i8).collect();
    let d: Vec<f16> = (0..rows * nb).map(|_| f16::from_f32(rng.unif().abs() * 0.05 + 0.005)).collect();
    let dqs = g.upload(&qs).unwrap();
    let dd = g.upload(&d).unwrap();

    for &t in &[1usize, 3, 4, 6, 8] {
        let x: Vec<f32> = (0..t * k).map(|_| rng.unif() * 2.0).collect();
        let dx = g.upload(&x).unwrap();
        let dy_ref = g.alloc_zeroed(t * rows * 4).unwrap();
        let dy_imma = g.alloc_zeroed(t * rows * 4).unwrap();
        let dxq = g.alloc_zeroed(t * k).unwrap();
        let dxd = g.alloc_zeroed(t * (k / 256) * 4).unwrap();

        let run_ref = || -> anyhow::Result<()> {
            g.launch(
                k_ref,
                ((rows as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(dqs.ptr), Arg::P(dx.ptr), Arg::P(dy_ref.ptr),
                    Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32),
                    Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dd.ptr),
                ],
            )
        };
        let run_imma = || -> anyhow::Result<()> {
            g.launch(
                k_q,
                ((k / 256) as u32, t as u32, 1),
                256,
                0,
                &[Arg::P(dx.ptr), Arg::I(k as i32), Arg::I(k as i32), Arg::P(dxq.ptr), Arg::P(dxd.ptr)],
            )?;
            g.launch(
                k_imma,
                ((rows as u32).div_ceil(16), 1, 1),
                128,
                0,
                &[
                    Arg::P(dqs.ptr), Arg::P(dxq.ptr), Arg::P(dxd.ptr), Arg::P(dy_imma.ptr),
                    Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(rows as i32), Arg::P(dd.ptr),
                ],
            )
        };

        run_ref().unwrap();
        run_imma().unwrap();
        g.sync().unwrap();

        let h_ref: Vec<f32> = read_vec(&g, dy_ref.ptr, t * rows);
        let h_imma: Vec<f32> = read_vec(&g, dy_imma.ptr, t * rows);
        let (mut rms_r, mut rms_e) = (0.0f64, 0.0f64);
        for i in 0..h_ref.len() {
            let r = h_ref[i] as f64;
            let e = (h_ref[i] - h_imma[i]) as f64;
            rms_r += r * r;
            rms_e += e * e;
        }
        let nrms = (rms_e / rms_r).sqrt();
        assert!(nrms < 1.5e-2, "T={t}: gemv_q8_imma75 nrms={nrms} too high");

        let ms_ref = time_ms(&g, 40, run_ref);
        let ms_imma = time_ms(&g, 40, run_imma);
        println!(
            "gemv_q8_imma75 {rows}x{k} T={t}: nrms={nrms:.3e} | gemv_q8r={:.1} us | imma75={:.1} us ({:.2}x)",
            ms_ref * 1e3,
            ms_imma * 1e3,
            ms_ref / ms_imma
        );
    }
}

#[test]
fn test_verify_route_mask_exact_parity() {
    let g = Gpu::new(0).unwrap();
    let k_mask = g.kernel("verify_route_mask").unwrap();

    // 4 verify rows, k=6 experts/row, E=384, route_scale=2.5.
    // Row 0: untouched (first_row=1)
    // Row 1: expert 10 is shared with row 2 (cnt>=2 -> MUST KEEP even if low score!),
    //        expert 99 is GPU-resident (res[99]=1 -> MUST KEEP!),
    //        expert 200 is CPU singleton at rank 4 with score 0.1 < 0.9*0.8 -> MUST DROP & RENORM!
    // Row 2: no dropped slots -> MUST BE BIT-IDENTICAL!
    // Row 3: cut by len_ptr = 3 -> MUST COPY FINAL ROW 2!
    let (t, k, e) = (4usize, 6usize, 384usize);
    let route_scale = 2.5f32;
    let idx_in: Vec<i32> = vec![
        1, 2, 3, 4, 5, 6,           // row 0 (first_row=1 -> never pruned)
        11, 12, 13, 10, 200, 99,    // row 1 (10 shared, 200 CPU singleton drop, 99 GPU resident keep)
        21, 22, 23, 24, 10, 26,     // row 2 (all scores >= thr*top0 -> untouched!)
        301, 302, 303, 304, 305, 306, // row 3 (cut since L=3)
    ];
    let wts_in: Vec<f32> = vec![
        0.9, 0.5, 0.4, 0.3, 0.2, 0.2,
        0.8, 0.6, 0.5, 0.1, 0.1, 0.1,
        0.5, 0.45, 0.45, 0.45, 0.45, 0.45,
        0.9, 0.5, 0.4, 0.3, 0.2, 0.2,
    ];
    let mut res = vec![0u8; e];
    res[99] = 1;
    let len_val = vec![3i32];

    let didx = g.upload(&idx_in).unwrap();
    let dwts = g.upload(&wts_in).unwrap();
    let dlen = g.upload(&len_val).unwrap();
    let dres = g.upload(&res).unwrap();
    let dunion = g.alloc_zeroed((t + 1) * 4).unwrap();

    g.launch(
        k_mask,
        (1, 1, 1),
        128,
        0,
        &[
            Arg::P(didx.ptr),
            Arg::P(dwts.ptr),
            Arg::I(t as i32),
            Arg::I(k as i32),
            Arg::I(e as i32),
            Arg::F(route_scale),
            Arg::P(dlen.ptr),
            Arg::P(dres.ptr),
            Arg::F(0.90f32),
            Arg::I(3),
            Arg::I(1),
            Arg::I(1),
            Arg::P(dunion.ptr),
        ],
    )
    .unwrap();
    g.sync().unwrap();

    let idx_out: Vec<i32> = read_vec(&g, didx.ptr, t * k);
    let wts_out: Vec<f32> = read_vec(&g, dwts.ptr, t * k);
    let union_out: Vec<i32> = read_vec(&g, dunion.ptr, t + 1);

    // Row 0 bit-identical
    assert_eq!(&idx_out[0..6], &idx_in[0..6]);
    for i in 0..6 {
        assert_eq!(wts_out[i].to_bits(), wts_in[i].to_bits());
    }
    // Row 1: slot 4 (expert 200) dropped -> -1 / 0.0; slot 3 (shared 10) & slot 5 (GPU-resident 99) KEPT; sum == route_scale
    assert_eq!(idx_out[6 + 3], 10);
    assert_eq!(idx_out[6 + 4], -1);
    assert_eq!(wts_out[6 + 4], 0.0);
    assert_eq!(idx_out[6 + 5], 99);
    let r1_sum: f32 = wts_out[6..12].iter().sum();
    assert!((r1_sum - route_scale).abs() < 1e-5, "row 1 renorm sum={r1_sum}");
    // Row 2 bit-identical
    assert_eq!(&idx_out[12..18], &idx_in[12..18]);
    for i in 12..18 {
        assert_eq!(wts_out[i].to_bits(), wts_in[i].to_bits());
    }
    // Row 3 copied from row 2
    assert_eq!(&idx_out[18..24], &idx_out[12..18]);
    // Per-prefix CPU-unique union:
    // prefix 0: 0
    // prefix 1 (row 0): 6 CPU experts {1..6}
    // prefix 2 (+row 1): +4 CPU experts {11,12,13,10} (200 dropped, 99 GPU) = 10
    // prefix 3 (+row 2): +5 CPU experts {21,22,23,24,26} (10 already seen) = 15
    // prefix 4 (+row 3=copy of row 2): +0 = 15
    assert_eq!(union_out, vec![0, 6, 10, 15, 15]);
    println!("verify_route_mask exact parity PASSED: union_out={union_out:?}");
}

// ---------------------------------------------------------------------------------------------------------------------
// Repacked Q8_0 GEMV family (gemv_q8r / _q8r1 / _col / _post / _rope / _gu / _q8g(_bf) / _sk(1)): on sm_75 they share one
// coalesced-x dot (q8a_dot): 455 -> 486 GB/s on 5120 x 5120 at steady clocks, cold L2 (a GPU still in its idle P-state measured the old kernel at 326).
// What the engine relies on, checked on any arch: every kernel is within fp32 noise of an f64 dot, gemv_q8r at T tokens is bit-identical to
// gemv_q8r1 on each token (batch invariance), the fused kernels equal their unfused launches, split-K equals itself at T = 1.
// ---------------------------------------------------------------------------------------------------------------------
fn q8_dot_ref(qs: &[i8], d: &[f16], k: usize, kend: usize, r: usize, x: &[f32]) -> f64 {
    (0..kend).map(|i| qs[r * k + i] as f64 * d[r * (k / 32) + i / 32].to_f64() * x[i] as f64).sum()
}

fn nrms_f32(y: &[f32], r: &[f64]) -> f64 {
    let (mut e, mut s) = (0.0f64, 0.0f64);
    for (a, b) in y.iter().zip(r) {
        e += (*a as f64 - b).powi(2);
        s += b * b;
    }
    (e / s).sqrt()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn test_q8_gemv_family_exactness_and_speed() {
    let g = Gpu::new(0).unwrap();
    let kern = |n: &str| g.kernel(n).unwrap();
    let (q8r, q8r1, col, post, rope) = (kern("gemv_q8r"), kern("gemv_q8r1"), kern("gemv_q8r1_col"), kern("gemv_q8r1_post"), kern("gemv_q8r1_rope"));
    let (gu, q8g, q8g_bf, sk, sk1, swiglu) = (kern("gemv_q8r_gu"), kern("gemv_q8g"), kern("gemv_q8g_bf"), kern("gemv_q8r_sk"), kern("gemv_q8r_sk1"), kern("swiglu_s"));
    let mut rng = Rng(0x51CA_77E5_0000_0001);
    // rows % 4 != 0, k % 128 != 0 and k % 512 != 0 stress the tails; the last two are Maya-S dense shapes
    for &(rows, k) in &[(37usize, 2592usize), (2051, 1280), (130, 96), (4096, 5120), (5120, 5120)] {
        let nb = k / 32;
        let qs: Vec<i8> = (0..rows * k).map(|_| ((rng.next() % 255) as i32 - 127) as i8).collect();
        let d: Vec<f16> = (0..rows * nb).map(|_| f16::from_f32(0.002 + rng.unif().abs() * 0.01)).collect();
        let x: Vec<f32> = (0..8 * k).map(|_| rng.unif() * 2.0).collect();
        let (dqs, dd, dx) = (g.upload(&qs).unwrap(), g.upload(&d).unwrap(), g.upload(&x).unwrap());
        let blocks = (rows as u32).div_ceil(4);
        let args = |xp: u64, yp: u64, t: usize| [Arg::P(dqs.ptr), Arg::P(xp), Arg::P(yp), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(k as i32), Arg::I(rows as i32), Arg::P(dd.ptr)];
        let run1 = |kk, grid: u32, tok: usize| -> Vec<f32> {
            let y = g.alloc_zeroed(rows * 4).unwrap();
            g.launch(kk, (grid, 1, 1), 128, 0, &args(dx.ptr + (tok * k * 4) as u64, y.ptr, 1)).unwrap();
            g.sync().unwrap();
            read_vec(&g, y.ptr, rows)
        };

        // gemv_q8r1 against an f64 dot (the old 16-per-lane kernel measured nrms 1.1e-7 here)
        let y1 = run1(q8r1, blocks, 0);
        let ref0: Vec<f64> = (0..rows).map(|r| q8_dot_ref(&qs, &d, k, k, r, &x[..k])).collect();
        let n1 = nrms_f32(&y1, &ref0);
        assert!(n1 < 1e-6, "gemv_q8r1 {rows}x{k}: nrms {n1:.3e}");

        // gemv_q8r at T tokens: each token bit-identical to gemv_q8r1 on it (batch invariance)
        for &t in &[2usize, 3, 5, 8] {
            let yt = g.alloc_zeroed(t * rows * 4).unwrap();
            g.launch(q8r, (blocks, 1, 1), 128, 0, &args(dx.ptr, yt.ptr, t)).unwrap();
            g.sync().unwrap();
            let ht: Vec<f32> = read_vec(&g, yt.ptr, t * rows);
            for tok in 0..t {
                assert!(same_bits(&ht[tok * rows..(tok + 1) * rows], &run1(q8r1, blocks, tok)), "gemv_q8r {rows}x{k} T={t} token {tok} differs from gemv_q8r1");
            }
        }

        // column range [0, col_end) with the full row stride (TP2's GPU0 half of o_b / sh_down)
        let col_end = (k / 2) & !31;
        let yc = g.alloc_zeroed(rows * 4).unwrap();
        g.launch(col, (blocks, 1, 1), 128, 0, &[Arg::P(dqs.ptr), Arg::P(dx.ptr), Arg::P(yc.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(col_end as i32), Arg::P(dd.ptr)]).unwrap();
        g.sync().unwrap();
        let refc: Vec<f64> = (0..rows).map(|r| q8_dot_ref(&qs, &d, k, col_end, r, &x[..k])).collect();
        let nc = nrms_f32(&read_vec::<f32>(&g, yc.ptr, rows), &refc);
        assert!(nc < 1e-6, "gemv_q8r1_col {rows}x{k} [0,{col_end}): nrms {nc:.3e}");

        // split-K: gemv_q8r_sk1 == gemv_q8r_sk at T = 1, accurate
        let ys1 = run1(sk1, rows as u32, 0);
        assert!(same_bits(&ys1, &run1(sk, rows as u32, 0)), "gemv_q8r_sk1 {rows}x{k} differs from gemv_q8r_sk");
        let ns = nrms_f32(&ys1, &ref0);
        assert!(ns < 1e-6, "gemv_q8r_sk1 {rows}x{k}: nrms {ns:.3e}");

        // grouped (o_a): row r reads x + (r / rpg) * xgs; the bf16 variant is exactly the f32 one rounded to bf16
        let (rpg, xgs) = if rows % 2 == 0 { (rows / 2, k) } else { (rows, 0) };
        let run_g = |kk| -> Vec<f32> {
            let y = g.alloc_zeroed(rows * 4).unwrap();
            let a = [Arg::P(dqs.ptr), Arg::P(dx.ptr), Arg::P(y.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(rpg as i32), Arg::I(xgs as i32), Arg::P(dd.ptr)];
            g.launch(kk, (blocks, 1, 1), 128, 0, &a).unwrap();
            g.sync().unwrap();
            read_vec(&g, y.ptr, rows)
        };
        let (yg, ygb) = (run_g(q8g), run_g(q8g_bf));
        let refg: Vec<f64> = (0..rows).map(|r| q8_dot_ref(&qs, &d, k, k, r, &x[(r / rpg) * xgs..])).collect();
        let ng = nrms_f32(&yg, &refg);
        assert!(ng < 1e-6, "gemv_q8g {rows}x{k}: nrms {ng:.3e}");
        let rounded: Vec<f32> = yg.iter().map(|v| bf16::from_f32(*v).to_f32()).collect();
        assert!(same_bits(&ygb, &rounded), "gemv_q8g_bf {rows}x{k} is not bf16(gemv_q8g)");

        // gate + up + swiglu in one launch == gemv_q8r1 x 2 + swiglu_s (gate = first half of the rows, up = second half)
        let inter = rows / 2;
        let lim = 10.0f32;
        let (gq, gd) = (dqs.ptr, dd.ptr);
        let (uq, ud) = (dqs.ptr + (inter * k) as u64, dd.ptr + (inter * nb * 2) as u64);
        let hf = g.alloc_zeroed(inter * 4).unwrap();
        g.launch(gu, ((inter as u32).div_ceil(4), 1, 1), 128, 0, &[Arg::P(gq), Arg::P(gd), Arg::P(uq), Arg::P(ud), Arg::P(dx.ptr), Arg::P(hf.ptr), Arg::I(inter as i32), Arg::I(k as i32), Arg::F(lim)]).unwrap();
        let (yg1, yu1, hm) = (g.alloc_zeroed(inter * 4).unwrap(), g.alloc_zeroed(inter * 4).unwrap(), g.alloc_zeroed(inter * 4).unwrap());
        let one = |w: u64, s: u64, y: u64| [Arg::P(w), Arg::P(dx.ptr), Arg::P(y), Arg::I(inter as i32), Arg::I(k as i32), Arg::I(1), Arg::I(k as i32), Arg::I(inter as i32), Arg::P(s)];
        g.launch(q8r1, ((inter as u32).div_ceil(4), 1, 1), 128, 0, &one(gq, gd, yg1.ptr)).unwrap();
        g.launch(q8r1, ((inter as u32).div_ceil(4), 1, 1), 128, 0, &one(uq, ud, yu1.ptr)).unwrap();
        g.launch(swiglu, ((inter as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(yg1.ptr), Arg::P(yu1.ptr), Arg::P(hm.ptr), Arg::I(inter as i32), Arg::F(lim), Arg::F(1.0)]).unwrap();
        g.sync().unwrap();
        assert!(same_bits(&read_vec::<f32>(&g, hf.ptr, inter), &read_vec::<f32>(&g, hm.ptr, inter)), "gemv_q8r_gu {inter}x{k} differs from gemv_q8r1 x 2 + swiglu_s");

        // gemv_q8r1_post: y is gemv_q8r1's (the hc_post update goes to h, whose mixes are zero here)
        if rows >= 4 {
            let (h, mixes, yp) = (g.alloc_zeroed(4 * rows * 4).unwrap(), g.alloc_zeroed(24 * 4).unwrap(), g.alloc_zeroed(rows * 4).unwrap());
            g.launch(post, (blocks, 1, 1), 128, 0, &[Arg::P(dqs.ptr), Arg::P(dx.ptr), Arg::P(yp.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::P(dd.ptr), Arg::P(h.ptr), Arg::P(mixes.ptr)]).unwrap();
            g.sync().unwrap();
            assert!(same_bits(&read_vec::<f32>(&g, yp.ptr, rows), &y1), "gemv_q8r1_post {rows}x{k}: y differs from gemv_q8r1");
        }
        // gemv_q8r1_rope (rows % 4 == 0, head width hd): rows outside each head's last rd are gemv_q8r1's, the rotated ones are finite
        if rows % 512 == 0 {
            let (hd, rd) = (512usize, 64usize);
            let fr = g.upload(&vec![0.01f32; rd / 2]).unwrap();
            let yr = g.alloc_zeroed(rows * 4).unwrap();
            g.launch(rope, (blocks, 1, 1), 128, 0, &[Arg::P(dqs.ptr), Arg::P(dx.ptr), Arg::P(yr.ptr), Arg::I(rows as i32), Arg::I(k as i32), Arg::P(dd.ptr), Arg::P(fr.ptr), Arg::I(hd as i32), Arg::I(rd as i32), Arg::I(3)]).unwrap();
            g.sync().unwrap();
            let hr: Vec<f32> = read_vec(&g, yr.ptr, rows);
            for r in 0..rows {
                assert!(hr[r].is_finite(), "gemv_q8r1_rope {rows}x{k} row {r} not finite");
                if r % hd < hd - rd {
                    assert_eq!(hr[r].to_bits(), y1[r].to_bits(), "gemv_q8r1_rope {rows}x{k} row {r} differs from gemv_q8r1");
                }
            }
        }

        if rows >= 4096 {
            let yt = g.alloc_zeroed(rows * 4).unwrap();
            let ms = time_ms(&g, 40, || g.launch(q8r1, (blocks, 1, 1), 128, 0, &args(dx.ptr, yt.ptr, 1)));
            println!("gemv_q8r1 {rows}x{k}: nrms={n1:.2e} {:.1} us (warm L2, {:.0} GB/s)", ms * 1e3, rows as f64 * k as f64 * 17.0 / 16.0 / ms / 1e6);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. iq2xxs_gemm_hmma75_{t16,t32,t64}: the fused IQ2_XXS prefill GEMM (f16 tensor cores, weights decoded in registers) vs an
//    exact CPU decode and vs dequant_f16_iq8 + cuBLAS, the path it replaces
// ---------------------------------------------------------------------------------------------------------------------

/// random IQ2_XXS matrix as GGUF blocks: 66 B per 256 weights = f16 d, then per 32 weights a u32 of four 8-weight grid indices and a
/// u32 of four 7-bit sign patterns + a 4-bit scale
fn gen_iq2xxs(rng: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut w = vec![0u8; rows * (k / 256) * 66];
    for blk in w.chunks_exact_mut(66) {
        blk[..2].copy_from_slice(&f16::from_f32(0.0006 + 0.0003 * (rng.unif() + 1.0)).to_le_bytes());
        for ib in 0..8 {
            let g = rng.next() as u32;
            let s = (rng.next() as u32 & 0x0fff_ffff) | ((rng.next() as u32 & 15) << 28);
            blk[2 + 8 * ib..6 + 8 * ib].copy_from_slice(&g.to_le_bytes());
            blk[6 + 8 * ib..10 + 8 * ib].copy_from_slice(&s.to_le_bytes());
        }
    }
    w
}

/// repack_expert's IQ2_XXS layout (ty 2016): every block's 64 code bytes, then every block's f16 d
fn repack_iq2xxs(w: &[u8]) -> Vec<u8> {
    let nb = w.len() / 66;
    let mut o = vec![0u8; w.len()];
    for b in 0..nb {
        o[b * 64..b * 64 + 64].copy_from_slice(&w[b * 66 + 2..b * 66 + 66]);
        o[nb * 64 + b * 2..nb * 64 + b * 2 + 2].copy_from_slice(&w[b * 66..b * 66 + 2]);
    }
    o
}

/// random IQ1_S matrix as GGUF blocks: 50 B per 256 weights = f16 d, qs[32] (the low byte of each 8-weight group's 11-bit grid index),
/// qh u16[8] (per 32 weights: three high index bits for each of the 4 groups, a 3-bit scale s, the sign of the +-1/8 shift); every bit
/// pattern of qs / qh is a valid code, so they are plain random bytes. d is sized so the weights are ~0.02 (d (2 s + 1) ~ 8 d).
fn gen_iq1s(rng: &mut Rng, rows: usize, k: usize) -> Vec<u8> {
    let mut w = vec![0u8; rows * (k / 256) * 50];
    for blk in w.chunks_exact_mut(50) {
        blk[..2].copy_from_slice(&f16::from_f32(0.003 + 0.0015 * (rng.unif() + 1.0)).to_le_bytes());
        for b in &mut blk[2..] {
            *b = (rng.next() >> 32) as u8;
        }
    }
    w
}

/// repack_expert's IQ1_S layout (ty 2019): every block's 48 body bytes (qs[32], qh u16[8]), then every block's f16 d
fn repack_iq1s(w: &[u8]) -> Vec<u8> {
    let nb = w.len() / 50;
    let mut o = vec![0u8; w.len()];
    for b in 0..nb {
        o[b * 48..b * 48 + 48].copy_from_slice(&w[b * 50 + 2..b * 50 + 50]);
        o[nb * 48 + b * 2..nb * 48 + b * 2 + 2].copy_from_slice(&w[b * 50..b * 50 + 2]);
    }
    o
}

/// a format the fused HMMA GEMM reads: its three tiles (kernel, weight rows per block, tokens per block), type ids as GGUF blocks and
/// as repack_expert's layout, bytes per 256-weight block, and the CPU side (random matrix, repack, exact decode type)
struct HmmaFmt {
    name: &'static str,
    tiles: [(&'static str, usize, usize); 3],
    ty: i32,
    ty_repack: i32,
    block_bytes: usize,
    gt: dsx::gguf::GType,
    /// the host asks for the 64 KB shared-memory carve-out for this format's kernels
    carveout: bool,
    rand_matrix: fn(&mut Rng, usize, usize) -> Vec<u8>,
    repack: fn(&[u8]) -> Vec<u8>,
}
const IQ2XXS: HmmaFmt = HmmaFmt {
    name: "iq2xxs_gemm_hmma75",
    tiles: [("iq2xxs_gemm_hmma75_t16", 32, 16), ("iq2xxs_gemm_hmma75_t32", 64, 32), ("iq2xxs_gemm_hmma75_t64", 64, 64)],
    ty: 16,
    ty_repack: 2016,
    block_bytes: 66,
    gt: dsx::gguf::GType::Iq2Xxs,
    carveout: false,
    rand_matrix: gen_iq2xxs,
    repack: repack_iq2xxs,
};
const IQ1S: HmmaFmt = HmmaFmt {
    name: "iq1s_gemm_hmma75",
    tiles: [("iq1s_gemm_hmma75_t16", 32, 16), ("iq1s_gemm_hmma75_t32", 64, 32), ("iq1s_gemm_hmma75_t64", 64, 64)],
    ty: 19,
    ty_repack: 2019,
    block_bytes: 50,
    gt: dsx::gguf::GType::Iq1S,
    carveout: true,
    rand_matrix: gen_iq1s,
    repack: repack_iq1s,
};

/// y[t][n] = sum_k x[t][k] W[n][k] with W decoded by the crate's own CPU dequantizer (f32 per 256, f64 across blocks)
fn hmma_ref(f: &HmmaFmt, raw: &[u8], x: &[f16], m: usize, n: usize, k: usize) -> Vec<f64> {
    let rb = k / 256 * f.block_bytes;
    let mut wf = vec![0f32; n * k];
    for r in 0..n {
        dsx::formats::dequant_row(f.gt, &raw[r * rb..(r + 1) * rb], &mut wf[r * k..(r + 1) * k]);
    }
    let xf: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
    let mut y = vec![0f64; m * n];
    let threads = std::thread::available_parallelism().map_or(4, |v| v.get());
    let tp = m.div_ceil(threads).max(1);
    let (wf, xf) = (&wf, &xf);
    std::thread::scope(|s| {
        for (ci, ych) in y.chunks_mut(tp * n).enumerate() {
            s.spawn(move || {
                for (tl, yt) in ych.chunks_mut(n).enumerate() {
                    let xt = &xf[(ci * tp + tl) * k..][..k];
                    for (r, out) in yt.iter_mut().enumerate() {
                        let wr = &wf[r * k..][..k];
                        let mut acc = 0f64;
                        for b in 0..k / 256 {
                            let (mut a0, mut a1, mut a2, mut a3) = (0f32, 0f32, 0f32, 0f32);
                            for i in (0..256).step_by(4) {
                                let o = b * 256 + i;
                                a0 += wr[o] * xt[o];
                                a1 += wr[o + 1] * xt[o + 1];
                                a2 += wr[o + 2] * xt[o + 2];
                                a3 += wr[o + 3] * xt[o + 3];
                            }
                            acc += ((a0 + a1) + (a2 + a3)) as f64;
                        }
                        *out = acc;
                    }
                }
            });
        }
    });
    y
}

/// the kernel and its tile (rows, tokens) for `m` tokens, as the kernel header's rule: _t16 for m <= 16, _t32 up to 64, _t64 above
fn hmma_tile(f: &HmmaFmt, m: usize) -> (&'static str, usize, usize) {
    f.tiles[if m <= 16 { 0 } else if m <= 64 { 1 } else { 2 }]
}

#[allow(clippy::too_many_arguments)]
fn launch_hmma(g: &Gpu, kern: Kernel, tile: (&str, usize, usize), w: u64, ty: i32, x: u64, y: u64, m: usize, n: usize, k: usize, ldy: usize) -> anyhow::Result<()> {
    g.launch(
        kern,
        (n.div_ceil(tile.1) as u32, m.div_ceil(tile.2) as u32, 1),
        128,
        0,
        &[Arg::P(w), Arg::I(ty), Arg::P(x), Arg::I(k as i32), Arg::P(y), Arg::I(m as i32), Arg::I(n as i32), Arg::I(k as i32), Arg::I(ldy as i32)],
    )
}

/// the path the fused kernel replaces: dequant_f16_iq8 into `w16`, then cuBLAS (f16 in, f32 accumulate, f32 out)
#[allow(clippy::too_many_arguments)]
fn hmma_baseline(g: &Gpu, dq: Kernel, w: u64, ty: i32, w16: u64, x16: u64, y: u64, m: usize, n: usize, k: usize) -> anyhow::Result<()> {
    g.launch(dq, ((k / 8).div_ceil(256) as u32, n as u32, 1), 256, 0, &[Arg::I(ty), Arg::P(w), Arg::P(0), Arg::P(w16), Arg::I(n as i32), Arg::I(k as i32)])?;
    g.gemm_f16(x16, w16, y, m, k, n, n)
}

/// (nrms, max abs error, rms of the reference) of `y` against `r`
fn nrms_f64(y: &[f32], r: &[f64]) -> (f64, f64, f64) {
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in y.iter().zip(r) {
        let e = *a as f64 - b;
        num += e * e;
        den += b * b;
        mx = mx.max(e.abs());
    }
    ((num / den).sqrt(), mx, (den / r.len() as f64).sqrt())
}

#[test]
fn test_iq2xxs_gemm_hmma75_accuracy_edges_and_speed() {
    hmma_accuracy_edges_and_speed(&IQ2XXS);
}

#[test]
fn test_iq1s_gemm_hmma75_accuracy_edges_and_speed() {
    hmma_accuracy_edges_and_speed(&IQ1S);
}

fn hmma_accuracy_edges_and_speed(f: &HmmaFmt) {
    let g = Gpu::new(0).unwrap();
    if g.arch != 75 {
        println!("skipping {} on sm_{}", f.name, g.arch);
        return;
    }
    // the kernels as the host loads them (prefill.rs load_optional_kernels): the IQ1_S ones with the 64 KB shared-memory carve-out
    let get_kernel = |name: &str| {
        let kern = g.kernel(name).unwrap();
        if f.carveout {
            g.bind();
            let _ = g.set_smem_carveout(kern, 100);
        }
        kern
    };
    let dq = g.kernel("dequant_f16_iq8").unwrap();
    let mut rng = Rng(0x1F2E_3D4C_5B6A_7988);
    // (tokens, rows, k, layout): 0 = GGUF blocks, 1 = repack_expert layout (ty_repack), 2 = GGUF blocks 2 bytes into the allocation
    // (the word alignment of every block flips). Maya-S expert shapes gate / up 2304 x 5120 and down 5120 x 2304 at the typical
    // and the largest per-expert token counts, plus every tail: tokens 1 / 7 / 9 / 17 / 33 / 65 / 100 / 127 / 200 (not a multiple of
    // 8 or of any tile), rows 16 / 32 / 77 / 130 / 328 / 1000 / 2008 (not a multiple of 16 or 64), k = 256 (one block) and 2304 / 768
    // (odd block counts: the word alignment alternates by row).
    let cases: [(usize, usize, usize, u8); 17] = [
        (64, 2304, 5120, 0),
        (32, 2304, 5120, 1),
        (16, 2304, 5120, 2),
        (127, 2304, 5120, 0),
        (256, 2304, 5120, 0),
        (64, 5120, 2304, 0),
        (127, 5120, 2304, 2),
        (65, 5120, 2304, 1),
        (1, 2304, 2304, 0),
        (7, 640, 256, 1),
        (17, 2008, 2304, 0),
        (33, 1000, 2304, 2),
        (100, 77, 512, 0),
        (48, 328, 768, 0),
        (16, 32, 256, 2),
        (9, 16, 256, 0),
        (200, 130, 1280, 1),
    ];
    let mut worst = 0f64;
    for &(m, n, k, layout) in &cases {
        let raw = (f.rand_matrix)(&mut rng, n, k);
        let (ty, bytes): (i32, Vec<u8>) = match layout {
            1 => (f.ty_repack, (f.repack)(&raw)),
            2 => (f.ty, [vec![0xA5u8; 2], raw.clone()].concat()),
            _ => (f.ty, raw.clone()),
        };
        let dw = g.upload(&bytes).unwrap();
        let wp = dw.ptr + if layout == 2 { 2 } else { 0 };
        // the baseline kernel reads the same weights from an aligned allocation in the same layout
        let dw_base = if layout == 2 { g.upload(&raw).unwrap() } else { g.upload(&bytes).unwrap() };
        let w16 = g.alloc_zeroed(n * k * 2).unwrap();
        let (kname, bn, bm) = hmma_tile(f, m);
        let kern = get_kernel(kname);

        for outlier in [false, true] {
            if outlier && !(m == 64 || m == 127) {
                continue;
            }
            let mut xf: Vec<f32> = (0..m * k).map(|_| rng.unif() * 2.0).collect();
            if outlier {
                // a few fixed channels 25x larger on every token, like post-norm LLM hidden states
                for _ in 0..12 {
                    let c = (rng.next() % k as u64) as usize;
                    for t in 0..m {
                        xf[t * k + c] *= 25.0;
                    }
                }
            }
            let x: Vec<f16> = xf.iter().map(|&v| f16::from_f32(v)).collect();
            let dx = g.upload(&x).unwrap();
            let refy = hmma_ref(f, &raw, &x, m, n, k);

            // y with row stride n + 8 inside a buffer of m + 3 rows, pre-filled with a sentinel: nothing outside [m][n] may be written
            let ldy = n + 8;
            let sentinel = 1234.5f32;
            let dy = g.upload(&vec![sentinel; (m + 3) * ldy]).unwrap();
            launch_hmma(&g, kern, (kname, bn, bm), wp, ty, dx.ptr, dy.ptr, m, n, k, ldy).unwrap();
            g.sync().unwrap();
            let all: Vec<f32> = read_vec(&g, dy.ptr, (m + 3) * ldy);
            for (i, v) in all.iter().enumerate() {
                let (t, c) = (i / ldy, i % ldy);
                if t >= m || c >= n {
                    assert_eq!(v.to_bits(), sentinel.to_bits(), "{kname} m={m} n={n} k={k}: wrote outside the [m][n] output at row {t} col {c}");
                }
            }
            let y: Vec<f32> = (0..m * n).map(|i| all[(i / n) * ldy + i % n]).collect();
            let (nrms, maxe, rms_ref) = nrms_f64(&y, &refy);
            assert!(y.iter().all(|v| v.is_finite()), "{kname} m={m} n={n} k={k}: non-finite output");
            assert!(nrms < 1e-3, "{kname} m={m} n={n} k={k} layout={layout} outlier={outlier}: nrms {nrms:.3e} vs the exact decode");
            assert!(maxe < 0.02 * rms_ref, "{kname} m={m} n={n} k={k} layout={layout} outlier={outlier}: max abs error {maxe:.3e} (rms of y {rms_ref:.3e})");
            worst = worst.max(nrms);

            // the path it replaces, on the same weights: the two agree to the f16 rounding of the weights
            let dyb = g.alloc_zeroed(m * n * 4).unwrap();
            hmma_baseline(&g, dq, dw_base.ptr, if layout == 1 { f.ty_repack } else { f.ty }, w16.ptr, dx.ptr, dyb.ptr, m, n, k).unwrap();
            g.sync().unwrap();
            let yb: Vec<f32> = read_vec(&g, dyb.ptr, m * n);
            let (nb, _, _) = nrms_f64(&y, &yb.iter().map(|&v| v as f64).collect::<Vec<_>>());
            assert!(nb < 1e-3, "{kname} m={m} n={n} k={k}: nrms {nb:.3e} vs dequant_f16_iq8 + cuBLAS");

            // deterministic: the K-split partial sums are added in a fixed order
            let dy2 = g.upload(&vec![sentinel; (m + 3) * ldy]).unwrap();
            launch_hmma(&g, kern, (kname, bn, bm), wp, ty, dx.ptr, dy2.ptr, m, n, k, ldy).unwrap();
            g.sync().unwrap();
            let all2: Vec<f32> = read_vec(&g, dy2.ptr, (m + 3) * ldy);
            assert!(all.iter().zip(&all2).all(|(a, b)| a.to_bits() == b.to_bits()), "{kname} m={m} n={n} k={k}: two runs differ");

            // every tile is right at every token count (the host picks by m, but the tails must hold for all three)
            if !outlier {
                for (alt, abn, abm) in f.tiles {
                    let ka = get_kernel(alt);
                    let dya = g.alloc_zeroed(m * n * 4).unwrap();
                    launch_hmma(&g, ka, (alt, abn, abm), wp, ty, dx.ptr, dya.ptr, m, n, k, n).unwrap();
                    g.sync().unwrap();
                    let ya: Vec<f32> = read_vec(&g, dya.ptr, m * n);
                    let (na, _, _) = nrms_f64(&ya, &refy);
                    assert!(na < 1e-3, "{alt} m={m} n={n} k={k}: nrms {na:.3e}");
                }
            }
            println!(
                "{kname} m={m:3} n={n:4} k={k:4} layout={layout} outlier={}: nrms {nrms:.2e} (cuBLAS path vs exact {:.2e}, vs fused {nb:.2e}) max err {maxe:.1e} / rms {rms_ref:.1}",
                outlier as u8,
                nrms_f64(&yb, &refy).0
            );
        }
    }
    println!("{}: worst nrms over {} cases {worst:.2e}", f.name, cases.len());

    // speed: the expert shapes at the token counts that matter (warm clocks, the weights come from a 16-deep rotation, so cold in L2)
    let mut fused_wins = true;
    for &(m, n, k) in &[(16usize, 2304usize, 5120usize), (32, 2304, 5120), (64, 2304, 5120), (128, 2304, 5120), (32, 5120, 2304), (64, 5120, 2304), (128, 5120, 2304)] {
        let raw = (f.rand_matrix)(&mut rng, n, k);
        let bufs: Vec<Buf> = (0..16).map(|_| g.upload(&raw).unwrap()).collect();
        let x: Vec<f16> = (0..m * k).map(|_| f16::from_f32(rng.unif() * 2.0)).collect();
        let dx = g.upload(&x).unwrap();
        let w16 = g.alloc_zeroed(n * k * 2).unwrap();
        let dy = g.alloc_zeroed(m * n * 4).unwrap();
        let (kname, bn, bm) = hmma_tile(f, m);
        let kern = get_kernel(kname);
        let mut i = 0usize;
        for _ in 0..40 {
            hmma_baseline(&g, dq, bufs[i % 16].ptr, f.ty, w16.ptr, dx.ptr, dy.ptr, m, n, k).unwrap();
            i += 1;
        }
        let ms_base = time_ms(&g, 30, || {
            i += 1;
            hmma_baseline(&g, dq, bufs[i % 16].ptr, f.ty, w16.ptr, dx.ptr, dy.ptr, m, n, k)
        });
        let ms_fused = time_ms(&g, 30, || {
            i += 1;
            launch_hmma(&g, kern, (kname, bn, bm), bufs[i % 16].ptr, f.ty, dx.ptr, dy.ptr, m, n, k, n)
        });
        println!(
            "{} {n}x{k} m={m}: dequant_f16_iq8 + cuBLAS {:.1} us | fused {:.1} us ({:.2}x)  {:.1} TFLOPS {:.0} GB/s of weights",
            f.name,
            ms_base * 1e3,
            ms_fused * 1e3,
            ms_base / ms_fused,
            2.0 * m as f64 * n as f64 * k as f64 / ms_fused / 1e9,
            raw.len() as f64 / ms_fused / 1e6
        );
        if m <= 64 && ms_fused >= ms_base {
            fused_wins = false;
        }
    }
    assert!(fused_wins, "{} is slower than dequant_f16_iq8 + cuBLAS at a token count <= 64", f.name);
}
