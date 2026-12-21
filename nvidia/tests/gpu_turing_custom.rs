#![cfg(feature = "cuda")]
//! Rigorous on-hardware parity + microbenchmark verification of our custom Turing (sm_75) kernels:
//!   1. indexer_score_tc75 vs indexer_score (FP16 m16n8k8 prefill sparse indexer)
//!   2. sparse_attn_tile75 vs sparse_attn_tile (AP_R=16, 3 blocks/SM split-K decode/verify attention)
//!   3. gemv_q8_imma75 + quant_act_q8_75 vs gemv_q8r (INT8 m8n8k16 multi-token dense Q8_0 GEMM)
//!   4. verify_route_mask vs exact CPU reference (singleton-tail pruning, bit-identical untouched rows, union counts)
//!   5. iq2xxs_gemm_hmma75_{t16,t32,t64} (fused IQ2_XXS prefill GEMM on f16 tensor cores) vs an exact CPU decode and vs
//!      dequant_f16_iq8 + cuBLAS: both weight layouts, misaligned weights, M and N tails, padded ldy, determinism, speed
//!   6. iq1s_gemm_hmma75_{t16,t32,t64}: the same checks for the fused IQ1_S GEMM (the same test body, a different format)
//!   7. q6k_gemm_hmma75_{m16,m32}_{r64,r32,r16} + q6k_act_f16_75 (fused Q6-plane GEMM of the batched decode step) vs an exact CPU decode and vs
//!      gemv_q6g4 / gemv_q6s8 in tiles of 8 tokens: the model's matrix shapes, M = 1 .. 32, outlier / huge / tiny activations, odd N, speed
//!   8. q6k_gemm_hmma75_m8_{r32,r16} (DSX_Q6K_B8_OPT, the B = 4 .. 8 decode step): bit for bit the m16 kernels on every shape and token count 1 .. 8,
//!      against the exact decode, and the per-call and per-step time of old (m16) against new (m8) with the weights cycled out of the L2
//!   9. Wave 11B: q6k_gemm_hmma75_m8_r16_pair (q_a + kv, sh_gate + sh_up in one launch), q6k_gemm_hmma75_m8_r16_swiglu (gate + up + SwiGLU in one launch) and
//!      q6k_gemm_hmma75_m8_{r32,r16}_k512 (the head): bit for bit the single-matrix m8 kernels (the swiglu: within 1 bf16 ulp of the `swiglu` kernel), and the
//!      per-call and per-step time of the separate launches against the new ones (test_q6k_b8_suite_pair_swiglu_head)
//!  10. Wave 12B: DSX_Q6K_K512, the k512 kernels on every dense Q6 matrix of the step: q6k_gemm_hmma75_m8_r16_pair_k512, q6k_gemm_hmma75_m8_{r32,r16}_k512 and
//!      the k tail kernels q6k_gemm_hmma75_m8_{r32,r16}_k512t, bit for bit the m8 kernels of the same rows per block on every real shape at 1 .. 8 tokens, and
//!      the per-call and per-step time of the Milestone 11 launches against them (test_q6k_k512_all_shapes)
//!
//! Run on a Turing (sm_75) GPU, e.g. the second GPU of a 2x RTX 2080 Ti box:
//!   CUDA_VISIBLE_DEVICES=1 cargo test --release -p dsx --features cuda --test gpu_turing_custom -- --nocapture

use dsx::gpu::*;
use half::{bf16, f16};

/// The tests of this file share one GPU and time kernels with a 2% margin: each takes this lock first (`_one_at_a_time`, dropped after its `Gpu`), so none runs
/// beside another (cargo runs them on parallel threads, and a neighbour's launches skewed the per-step timing of `test_q6k_b8_suite_pair_swiglu_head`).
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

#[test]
fn test_indexer_score_tc75_parity_and_speed() {
    let (_one_at_a_time, g) = gpu0();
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
    let (_one_at_a_time, g) = gpu0();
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
    let (_one_at_a_time, g) = gpu0();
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
    let (_one_at_a_time, g) = gpu0();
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
    let (_one_at_a_time, g) = gpu0();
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
    let (_one_at_a_time, g) = gpu0();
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

// ---------------------------------------------------------------------------------------------------------------------------------
// 7. q6k_gemm_hmma75_{m16,m32}_{r64,r32,r16} + q6k_act_f16_75: the fused Q6-plane GEMM of the batched decode step (turing_custom.cuh) on the real
//    model's matrix shapes, against an exact CPU decode (f64) and against gemv_q6g4 / gemv_q6s8 in tiles of 8 tokens (the kernels it replaces)
// ---------------------------------------------------------------------------------------------------------------------------------

/// random Q6 planes: every byte pattern is a valid code stream (lo nibbles k / 2 bytes, hi 2-bit codes k / 4, int8 sub-scales k / 16, f16 d k / 256)
struct Q6Host {
    lo: Vec<u8>,
    hi: Vec<u8>,
    sc: Vec<i8>,
    d: Vec<u16>,
}
struct Q6Dev {
    lo: Buf,
    hi: Buf,
    sc: Buf,
    d: Buf,
}

fn rand_bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 8);
    while v.len() < n {
        v.extend_from_slice(&rng.next().to_le_bytes());
    }
    v.truncate(n);
    v
}

fn q6_planes(rng: &mut Rng, rows: usize, k: usize) -> Q6Host {
    Q6Host {
        lo: rand_bytes(rng, rows * k / 2),
        hi: rand_bytes(rng, rows * k / 4),
        sc: rand_bytes(rng, rows * k / 16).into_iter().map(|b| b as i8).collect(), // the full int8 range, -128 included
        // either sign: llama.cpp's Q6_K d is usually negative (its scales are chosen as -128 / max)
        d: (0..rows * k / 256)
            .map(|_| {
                let v = 1e-3 * (1.0 + rng.unif().abs() * 9.0);
                f16::from_f32(if rng.next() & 1 == 1 { -v } else { v }).to_bits()
            })
            .collect(),
    }
}

/// the rows per block `GpuModel::gemv_q6k_hmma` picks for `t` rows of x (`dsx::gpumodel::q6k_auto_bn`); the next smaller one that divides a group of a grouped matrix
fn q6k_host_bn(rows: usize, rpg: usize, t: usize) -> usize {
    let auto = dsx::gpumodel::q6k_auto_bn(rows, t);
    [auto, 32, 16].into_iter().find(|&b| rpg >= rows || rpg % b == 0).unwrap()
}

/// x [t][ldx] f32. mode 0 gaussian-like, 1 outlier channels (1.5e4 on four columns of every token), 2 magnitude spread over tokens (1e-3 .. 1e3),
/// 3 token 1 scaled by 1e30 and token 2 by 1e-30 (what a plain f16 conversion would overflow / flush)
fn q6_x(rng: &mut Rng, t: usize, ldx: usize, mode: u32) -> Vec<f32> {
    let mut x: Vec<f32> = (0..t * ldx).map(|_| (rng.unif() + rng.unif() + rng.unif()) * 0.6).collect();
    for tt in 0..t {
        let row = &mut x[tt * ldx..(tt + 1) * ldx];
        match mode {
            1 => {
                for c in [3usize, 77, 130, ldx / 2] {
                    row[c] *= 1.5e4;
                }
            }
            2 => {
                let s = 10f32.powi((tt % 7) as i32 - 3);
                row.iter_mut().for_each(|v| *v *= s);
            }
            3 if tt == 1 => row.iter_mut().for_each(|v| *v *= 1e30),
            3 if tt == 2 => row.iter_mut().for_each(|v| *v *= 1e-30),
            _ => {}
        }
    }
    x
}

/// first and last rows and a stride through the rest: the rows whose exact dots the CPU computes
fn sample_rows(rows: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..4.min(rows)).chain(rows.saturating_sub(4)..rows).chain((0..rows).step_by((rows / 64).max(1))).collect();
    v.sort();
    v.dedup();
    v
}

/// exact dots (f64, weights decoded by the crate's own q6::dequant) of the sampled rows: [t][sel]
#[allow(clippy::too_many_arguments)]
fn q6_ref(p: &Q6Host, k: usize, sel: &[usize], x: &[f32], t: usize, ldx: usize, rpg: usize, xgs: usize) -> Vec<f64> {
    let mut out = vec![0f64; t * sel.len()];
    for (ri, &r) in sel.iter().enumerate() {
        let w: Vec<f64> = (0..k).map(|c| dsx::q6::dequant(&p.lo, &p.hi, &p.sc, &p.d, r * k + c) as f64).collect();
        let xo = (r / rpg) * xgs;
        for tt in 0..t {
            out[tt * sel.len() + ri] = (0..k).map(|c| w[c] * x[tt * ldx + xo + c] as f64).sum();
        }
    }
    out
}

/// worst token's nrms of `got` ([t][rows]) against `rf` ([t][sel]) over the sampled rows, and the largest |error| in units of that token's rms
fn q6_err(got: &[f32], rows: usize, sel: &[usize], rf: &[f64], t: usize) -> (f64, f64) {
    let (mut wn, mut wm) = (0f64, 0f64);
    for tt in 0..t {
        let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
        for (ri, &r) in sel.iter().enumerate() {
            let e = got[tt * rows + r] as f64 - rf[tt * sel.len() + ri];
            num += e * e;
            den += rf[tt * sel.len() + ri].powi(2);
            mx = mx.max(e.abs());
        }
        let rms = (den / sel.len() as f64).sqrt();
        wn = wn.max((num / den.max(1e-300)).sqrt());
        wm = wm.max(mx / rms.max(1e-300));
    }
    (wn, wm)
}

/// worst token's nrms of `a` against `b` over every row (both [t][rows])
fn q6_diff(a: &[f32], b: &[f32], rows: usize, t: usize) -> f64 {
    (0..t)
        .map(|tt| {
            let (mut num, mut den) = (0f64, 0f64);
            for r in 0..rows {
                num += (a[tt * rows + r] as f64 - b[tt * rows + r] as f64).powi(2);
                den += (b[tt * rows + r] as f64).powi(2);
            }
            (num / den.max(1e-300)).sqrt()
        })
        .fold(0f64, f64::max)
}

/// the kernels, resolved once (Gpu::kernel is a driver lookup): the activation pre-pass, the fused GEMM variants by name, and the two old ones
struct Q6K {
    act: Kernel,
    gemm: Vec<(&'static str, Kernel)>,
    g4: Kernel,
    s8: Kernel,
}
impl Q6K {
    fn new(g: &Gpu) -> Self {
        g.bind();
        let mut gemm = Vec::new();
        for name in [
            "q6k_gemm_hmma75_m8_r32", "q6k_gemm_hmma75_m8_r16", "q6k_gemm_hmma75_m16_r64", "q6k_gemm_hmma75_m16_r32", "q6k_gemm_hmma75_m16_r16",
            "q6k_gemm_hmma75_m32_r64", "q6k_gemm_hmma75_m32_r32", "q6k_gemm_hmma75_m32_r16",
        ] {
            let kern = g.kernel(name).unwrap();
            let _ = g.set_smem_carveout(kern, 100); // as the host loads them (gpumodel.rs)
            gemm.push((name, kern));
        }
        Q6K { act: g.kernel("q6k_act_f16_75").unwrap(), gemm, g4: g.kernel("gemv_q6g4").unwrap(), s8: g.kernel("gemv_q6s8").unwrap() }
    }

    /// the activation pre-pass and the GEMM for `t` tokens (x [t][ldx] f32 at `x`, y [t][rows] at `y`, `x16` scratch of t * (2 ldx + 4) bytes); the m16 / m32
    /// kernels, what the host runs with DSX_Q6K_B8_OPT=0
    #[allow(clippy::too_many_arguments)]
    fn hmma(&self, g: &Gpu, p: &Q6Dev, x: u64, x16: u64, y: u64, rows: usize, k: usize, t: usize, ldx: usize, rpg: usize, xgs: usize, bn: usize) -> anyhow::Result<()> {
        self.hmma_x(g, p, x, x16, y, rows, k, t, ldx, rpg, xgs, bn, false)
    }

    /// `hmma` with the host's kernel choice (`dsx::gpumodel::q6k_kernel_name`): `b8_opt` = DSX_Q6K_B8_OPT, up to 8 tokens on the m8 kernels
    #[allow(clippy::too_many_arguments)]
    fn hmma_x(&self, g: &Gpu, p: &Q6Dev, x: u64, x16: u64, y: u64, rows: usize, k: usize, t: usize, ldx: usize, rpg: usize, xgs: usize, bn: usize, b8_opt: bool) -> anyhow::Result<()> {
        g.launch(self.act, (t as u32, 1, 1), 256, 0, &[Arg::P(x), Arg::P(x16), Arg::I(ldx as i32)])?;
        self.gemm_x(g, p, x16, y, rows, k, t, ldx, rpg, xgs, bn, b8_opt)
    }

    /// the GEMM alone, on the f16 copy `q6k_act_f16_75` left in `x16`
    #[allow(clippy::too_many_arguments)]
    fn gemm_x(&self, g: &Gpu, p: &Q6Dev, x16: u64, y: u64, rows: usize, k: usize, t: usize, ldx: usize, rpg: usize, xgs: usize, bn: usize, b8_opt: bool) -> anyhow::Result<()> {
        let name = dsx::gpumodel::q6k_kernel_name(t, bn, b8_opt);
        let kern = self.gemm.iter().find(|e| e.0 == name).unwrap().1;
        g.launch(
            kern,
            (rows.div_ceil(bn) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(p.lo.ptr), Arg::P(x16), Arg::P(x16 + (t * ldx * 2) as u64), Arg::P(y), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(t as i32), Arg::I(ldx as i32), Arg::I(rows as i32),
                Arg::P(p.hi.ptr), Arg::P(p.sc.ptr), Arg::P(p.d.ptr), Arg::I(rpg as i32), Arg::I(xgs as i32),
            ],
        )
    }

    /// what gemv_rows_q6_tile / the batch's o_a launch run today: gemv_q6s8 (n >= 16384, k <= 2048) or gemv_q6g4, one launch per tile of 8 tokens
    #[allow(clippy::too_many_arguments)]
    fn old(&self, g: &Gpu, p: &Q6Dev, x: u64, y: u64, rows: usize, k: usize, t: usize, ldx: usize, rpg: usize, xgs: usize) -> anyhow::Result<()> {
        // gemv_rows_q6_tile's rule (GpuModel::q6_s8): n >= 16384, k <= 2048, (k / 32) % 8 == 0
        let (kern, rpb) = if rpg >= rows && rows >= 16384 && k <= 2048 && (k / 32) % 8 == 0 { (self.s8, 64) } else { (self.g4, 16) };
        for t0 in (0..t).step_by(8) {
            let n = (t - t0).min(8);
            g.launch(
                kern,
                (rows.div_ceil(rpb) as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(p.lo.ptr), Arg::P(x + (t0 * ldx * 4) as u64), Arg::P(y + (t0 * rows * 4) as u64), Arg::I(rows as i32), Arg::I(k as i32), Arg::I(n as i32), Arg::I(ldx as i32), Arg::I(rows as i32),
                    Arg::P(p.hi.ptr), Arg::P(p.sc.ptr), Arg::P(p.d.ptr), Arg::I(rpg as i32), Arg::I(xgs as i32),
                ],
            )?;
        }
        Ok(())
    }
}

/// a matrix of the model: `groups` groups of `rpg` rows, each reading its own k-wide slice of x (o_a: 8 x 1024 rows x k 4096); a plain GEMV is groups = 1
struct Q6Shape {
    name: &'static str,
    groups: usize,
    rpg: usize,
    k: usize,
}
impl Q6Shape {
    fn rows(&self) -> usize {
        self.groups * self.rpg
    }
    fn ldx(&self) -> usize {
        self.groups * self.k
    }
    fn xgs(&self) -> usize {
        if self.groups > 1 { self.k } else { 0 }
    }
}
/// the dense Q6 matrices of a decode step (Maya): per layer kv, q_a, q_b (gemv_q6s8), o_a, o_b, the shared expert's gate / up / down; the head once
const Q6_SHAPES: [Q6Shape; 8] = [
    Q6Shape { name: "kv", groups: 1, rpg: 512, k: 5120 },
    Q6Shape { name: "q_a", groups: 1, rpg: 1280, k: 5120 },
    Q6Shape { name: "q_b (s8)", groups: 1, rpg: 32768, k: 1280 },
    Q6Shape { name: "o_a (8 groups)", groups: 8, rpg: 1024, k: 4096 },
    Q6Shape { name: "o_b", groups: 1, rpg: 5120, k: 8192 },
    Q6Shape { name: "sh_gate / sh_up", groups: 1, rpg: 2304, k: 5120 },
    Q6Shape { name: "sh_down", groups: 1, rpg: 5120, k: 2304 },
    Q6Shape { name: "odd rows (1000)", groups: 1, rpg: 1000, k: 1280 },
];

#[test]
fn test_q6k_gemm_hmma75_accuracy_and_edges() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping q6k_gemm_hmma75 on sm_{}", g.arch);
        return;
    }
    let kn = Q6K::new(&g);
    let mut rng = Rng(0x51ED_C0DE_6A09_E667);
    let mut worst = (0f64, 0f64, 0f64);
    for sh in &Q6_SHAPES {
        let (rows, k, ldx, xgs, rpg) = (sh.rows(), sh.k, sh.ldx(), sh.xgs(), sh.rpg);
        let hp = q6_planes(&mut rng, rows, k);
        let dp = Q6Dev { lo: g.upload(&hp.lo).unwrap(), hi: g.upload(&hp.hi).unwrap(), sc: g.upload(&hp.sc).unwrap(), d: g.upload(&hp.d).unwrap() };
        let sel = sample_rows(rows);
        let x16 = g.alloc(32 * (2 * ldx + 4)).unwrap();
        // block sizes the host may pick for this shape: the group must be a whole number of blocks (or the one group of a plain GEMV)
        let bns: Vec<usize> = [64usize, 32, 16].into_iter().filter(|b| sh.groups == 1 || rpg % b == 0).collect();
        for mode in 0..4u32 {
            let hx = q6_x(&mut rng, 32, ldx, mode);
            let dx = g.upload(&hx).unwrap();
            let rf = q6_ref(&hp, k, &sel, &hx, 32, ldx, rpg, xgs);
            let dy_old = g.alloc_zeroed(32 * rows * 4).unwrap();
            kn.old(&g, &dp, dx.ptr, dy_old.ptr, rows, k, 32, ldx, rpg, xgs).unwrap();
            let y_old: Vec<f32> = g.download(dy_old.ptr, 32 * rows).unwrap();
            let (on, _) = q6_err(&y_old, rows, &sel, &rf, 32);
            assert!(on < 1e-4, "{} mode {mode}: the old kernel itself is {on:.2e} from the exact decode", sh.name);
            for &bn in &bns {
                let mut y16: Vec<f32> = Vec::new();
                for &m in &[1usize, 2, 4, 8, 9, 16, 17, 31, 32] {
                    // y is padded with a sentinel after the t * rows outputs: nothing may be written past them, and every output is overwritten
                    let dy = g.alloc(((m * rows + 1024) * 4).max(4)).unwrap();
                    g.htod(dy.ptr, &vec![f32::from_bits(0x7fc0_0001); m * rows + 1024]).unwrap();
                    kn.hmma(&g, &dp, dx.ptr, x16.ptr, dy.ptr, rows, k, m, ldx, rpg, xgs, bn).unwrap();
                    let all: Vec<f32> = g.download(dy.ptr, m * rows + 1024).unwrap();
                    let y = &all[..m * rows];
                    assert!(y.iter().all(|v| v.is_finite()), "{} mode {mode} m {m} r{bn}: an output was not written", sh.name);
                    assert!(all[m * rows..].iter().all(|v| v.to_bits() == 0x7fc0_0001), "{} mode {mode} m {m} r{bn}: wrote past the last token", sh.name);
                    // the exact dots of the first m tokens (the CPU reference holds 32; token t's dot does not depend on the others)
                    let rfm: Vec<f64> = rf[..m * sel.len()].to_vec();
                    let (nr, mx) = q6_err(y, rows, &sel, &rfm, m);
                    let nold = q6_diff(y, &y_old[..m * rows], rows, m);
                    println!("q6k {:16} mode {mode} m {m:2} r{bn:2}: nrms vs exact {nr:.2e}, worst {mx:.2e} rms, vs old kernel {nold:.2e}", sh.name);
                    assert!(nr < 1e-3 && mx < 8e-3, "{} mode {mode} m {m} r{bn}: nrms {nr:.2e} worst {mx:.2e} vs the exact decode", sh.name);
                    assert!(nold < 1.2e-3, "{} mode {mode} m {m} r{bn}: nrms {nold:.2e} vs gemv_q6g4 / gemv_q6s8", sh.name);
                    worst = (worst.0.max(nr), worst.1.max(mx), worst.2.max(nold));
                    if m == 16 {
                        y16 = y.to_vec();
                    }
                    if m == 32 {
                        // deterministic, and a token's row is the same bits in a step of 16 (the m16 kernel) as in one of 32 (m32)
                        // (this and the same-token check below are what DSX_BENCH_SAME relies on)
                        kn.hmma(&g, &dp, dx.ptr, x16.ptr, dy.ptr, rows, k, m, ldx, rpg, xgs, bn).unwrap();
                        let again: Vec<f32> = g.download(dy.ptr, m * rows).unwrap();
                        assert!(again.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()), "{} mode {mode} r{bn}: two runs differ", sh.name);
                        assert!(y16.iter().zip(&y[..16 * rows]).all(|(a, b)| a.to_bits() == b.to_bits()), "{} mode {mode} r{bn}: m16 and m32 differ for the same tokens", sh.name);
                    }
                }
            }
        }
    }
    println!("q6k_gemm_hmma75: worst nrms vs exact {:.2e}, worst error {:.2e} of the token rms, worst nrms vs the old kernels {:.2e}", worst.0, worst.1, worst.2);
}

/// DSX_BENCH_SAME: one token in every column of the step gives the same bits in every column, in every token tile and kernel variant, and the
/// same bits whatever the number of streams (from 2: the kernel itself has no minimum; the host's minimum is 4)
#[test]
fn test_q6k_gemm_hmma75_identical_tokens_identical_bits() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping q6k_gemm_hmma75 same-token check on sm_{}", g.arch);
        return;
    }
    let kn = Q6K::new(&g);
    let mut rng = Rng(0xB5AD_4ECE_DA1C_E2A9);
    for sh in &Q6_SHAPES {
        let (rows, k, ldx, xgs, rpg) = (sh.rows(), sh.k, sh.ldx(), sh.xgs(), sh.rpg);
        let hp = q6_planes(&mut rng, rows, k);
        let dp = Q6Dev { lo: g.upload(&hp.lo).unwrap(), hi: g.upload(&hp.hi).unwrap(), sc: g.upload(&hp.sc).unwrap(), d: g.upload(&hp.d).unwrap() };
        let one = q6_x(&mut rng, 1, ldx, 1);
        let dx = g.upload(&(0..32).flat_map(|_| one.iter().copied()).collect::<Vec<f32>>()).unwrap();
        let x16 = g.alloc(32 * (2 * ldx + 4)).unwrap();
        let dy = g.alloc_zeroed(32 * rows * 4).unwrap();
        for bn in [64usize, 32, 16].into_iter().filter(|b| sh.groups == 1 || rpg % b == 0) {
            let mut first: Option<Vec<f32>> = None;
            for m in [2usize, 4, 9, 16, 17, 32] {
                kn.hmma(&g, &dp, dx.ptr, x16.ptr, dy.ptr, rows, k, m, ldx, rpg, xgs, bn).unwrap();
                let y: Vec<f32> = g.download(dy.ptr, m * rows).unwrap();
                for t in 1..m {
                    assert!(y[t * rows..(t + 1) * rows].iter().zip(&y[..rows]).all(|(a, b)| a.to_bits() == b.to_bits()), "{} r{bn} m {m}: token {t} differs from token 0", sh.name);
                }
                match &first {
                    None => first = Some(y[..rows].to_vec()),
                    Some(f) => assert!(f.iter().zip(&y[..rows]).all(|(a, b)| a.to_bits() == b.to_bits()), "{} r{bn}: the row differs between {} and {m} streams", sh.name, 2),
                }
            }
        }
    }
}

/// the dense Q6 GEMVs of a decode step as the batch engine runs them today (tiles of 8 tokens) against the fused GEMM with the rows per block the
/// host picks: per shape at 4 / 8 / 16 / 32 streams, and the sum over a step (43 layers of kv, q_a, q_b, o_a, o_b, sh_gate, sh_up, sh_down, plus the head).
/// Every rows-per-block variant is timed and printed (the tuning table for DSX_Q6K_HMMA_BN). Asserts that the fused GEMM beats the tiles from 8 streams
/// up on every matrix of 8 MB or more and on the per-step totals; B = 4 is only printed.
#[test]
fn test_q6k_gemm_hmma75_speed_vs_gemv_tiles() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping q6k_gemm_hmma75 speed on sm_{}", g.arch);
        return;
    }
    let kn = Q6K::new(&g);
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);
    let head = Q6Shape { name: "head (once)", groups: 1, rpg: 129280, k: 5120 };
    let mut shapes: Vec<(&Q6Shape, f64)> = Q6_SHAPES.iter().take(7).map(|s| (s, if s.name.starts_with("sh_gate") { 2.0 } else { 1.0 })).collect();
    shapes.push((&head, 1.0 / 43.0));
    let bs = [4usize, 8, 16, 32];
    let mut tot = [[0f64; 4]; 2]; // [old tiles, fused with the host's rows per block][B = 4, 8, 16, 32] ms per step
    println!("{:16} {:>7} {:>9} {:>9} {:>8} {:>22}  (per call; GB/s of weights; fused = the rows per block the host picks)", "shape", "streams", "tiles", "fused", "speedup", "best rows per block");
    for (sh, per_layer) in shapes {
        let (rows, k, ldx, xgs, rpg) = (sh.rows(), sh.k, sh.ldx(), sh.xgs(), sh.rpg);
        let hp = q6_planes(&mut rng, rows, k);
        let dp = Q6Dev { lo: g.upload(&hp.lo).unwrap(), hi: g.upload(&hp.hi).unwrap(), sc: g.upload(&hp.sc).unwrap(), d: g.upload(&hp.d).unwrap() };
        let bytes = rows as f64 * k as f64 * 0.8203;
        let dx = g.upload(&q6_x(&mut rng, 32, ldx, 0)).unwrap();
        let x16 = g.alloc(32 * (2 * ldx + 4)).unwrap();
        let dy = g.alloc_zeroed(32 * rows * 4).unwrap();
        for (bi, &b) in bs.iter().enumerate() {
            let host_bn = q6k_host_bn(rows, rpg, b);
            let ms_old = time_ms(&g, 10, || kn.old(&g, &dp, dx.ptr, dy.ptr, rows, k, b, ldx, rpg, xgs));
            let (mut best, mut host) = ((f64::MAX, 0usize), f64::MAX);
            for bn in [64usize, 32, 16].into_iter().filter(|bn| sh.groups == 1 || rpg % bn == 0) {
                let ms = time_ms(&g, 10, || kn.hmma(&g, &dp, dx.ptr, x16.ptr, dy.ptr, rows, k, b, ldx, rpg, xgs, bn));
                println!("    {:16} B {b:2} r{bn:2}: {:8.1} us ({:4.0} GB/s)", sh.name, ms * 1e3, bytes / ms / 1e6);
                if ms < best.0 {
                    best = (ms, bn);
                }
                if bn == host_bn {
                    host = ms;
                }
            }
            println!("{:16} {b:7} {:7.1}us {:7.1}us {:7.2}x   r{} ({:.0} GB/s vs {:.0}; host picks r{host_bn})", sh.name, ms_old * 1e3, host * 1e3, ms_old / host, best.1, bytes / host / 1e6, bytes / ms_old / 1e6);
            tot[0][bi] += ms_old * per_layer * 43.0;
            tot[1][bi] += host * per_layer * 43.0;
            // B = 4 is printed, not asserted: the old kernel reads the matrix once there too, so whether the fused GEMM wins is what this run measures.
            // Small matrices (a launch or two of latency) are printed only; the per-step totals below are asserted.
            if b >= 8 && bytes >= 8e6 {
                assert!(host < ms_old, "{} at {b} streams: the fused GEMM ({:.1} us, r{host_bn}) is not faster than the tiles of gemv_q6g4 / gemv_q6s8 ({:.1} us)", sh.name, host * 1e3, ms_old * 1e3);
            }
        }
    }
    for (bi, b) in bs.iter().enumerate() {
        println!("dense Q6 GEMVs per decode step at {b:2} streams: tiles of gemv_q6g4 / s8 {:7.1} ms, fused HMMA {:6.1} ms (saves {:.1} ms)", tot[0][bi], tot[1][bi], tot[0][bi] - tot[1][bi]);
        if *b >= 8 {
            assert!(tot[1][bi] < tot[0][bi], "at {b} streams the fused GEMMs of a step ({:.1} ms) are not faster than the tiles ({:.1} ms)", tot[1][bi], tot[0][bi]);
        }
    }
}

// =============================================================================================================
// Wave 8B: q6k_gemm_hmma75_m8_{r32,r16}, the fused Q6 GEMM of a decode step at B = 4 .. 8 (DSX_Q6K_B8_OPT, default on)
// =============================================================================================================

/// bytes of a Q6 plane set (lo k / 2, hi k / 4, sc k / 16, d 2 k / 256 per row: 0.8203 B per weight)
fn q6_bytes(rows: usize, k: usize) -> f64 {
    rows as f64 * k as f64 * 0.8203125
}

/// `DSX_Q6K_B8_OPT=0` (the m16 kernels) against `=1` (the m8 kernels the host now picks up to 8 rows of x) on every dense Q6 matrix of a decode step:
///  - parity: for every shape, token count 1 .. 8, rows per block the host can pick and four activation modes the two are BIT IDENTICAL (the m8 kernels add the same
///    groups in the same order; only the token tile and the pass width differ), nothing is written past the last token, two runs agree, and the new rows are within
///    the m16 accuracy (nrms < 1e-3) of the exact f64 decode on sampled rows;
///  - speed: per call at B = 1, 4, 8 with the host's rows per block, old and new, the weights cycled through up to 40 copies (about 64 MB of weights, far more than the
///    5.5 MB L2, between two reads of one copy; the head alone is 543 MB), us per call and GB/s of weights, then the per-step sum (43 layers of kv, q_a, q_b, o_a, o_b, 2 x sh_gate/up,
///    sh_down, 8 indexer layers of idx_q_b, the head once) old against new. Asserts that the new step total is at most 2% slower at B = 4 and 8; B = 1 is only printed
///    (the host runs the old GEMVs below DSX_Q6K_HMMA_MIN_M = 4 rows).
/// The shapes are Maya's (this file's Q6_SHAPES) plus the 576 x 5120 / 1536 x 5120 kv / q_a of a 1536-wide q_lora and the indexer's 8192 x 1280.
/// Run on the RTX 2080 Ti: CUDA_VISIBLE_DEVICES=1 cargo test --release -p dsx --features cuda --test gpu_turing_custom test_q6k_b8_suite -- --nocapture
#[test]
fn test_q6k_b8_suite_speed_and_parity() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping q6k_gemm_hmma75 m8 suite on sm_{}", g.arch);
        return;
    }
    let kn = Q6K::new(&g);
    let mut rng = Rng(0x8B8B_0001_C0DE_5EED);
    let head = Q6Shape { name: "head (once)", groups: 1, rpg: 129280, k: 5120 };
    let kv576 = Q6Shape { name: "kv 576", groups: 1, rpg: 576, k: 5120 };
    let qa1536 = Q6Shape { name: "q_a 1536", groups: 1, rpg: 1536, k: 5120 };
    let idx = Q6Shape { name: "idx_q_b", groups: 1, rpg: 8192, k: 1280 };
    // (shape, calls per layer): the step sum is 43 x per layer + the head once; the two 1536 / 576 shapes are printed, not summed (Maya's kv / q_a are in)
    let maya: &[Q6Shape] = &Q6_SHAPES;
    let mut suite: Vec<(&Q6Shape, f64)> = maya.iter().take(7).map(|s| (s, if s.name.starts_with("sh_gate") { 2.0 } else { 1.0 })).collect();
    suite.push((&idx, 8.0 / 43.0));
    suite.push((&head, 1.0 / 43.0));
    suite.push((&kv576, 0.0));
    suite.push((&qa1536, 0.0));
    suite.push((&maya[7], 0.0)); // odd rows (1000): the half-empty last block
    let bs = [1usize, 4, 8];
    let mut tot = [[0f64; 3]; 2]; // [old, new][B = 1, 4, 8] ms per step
    println!(
        "{:16} {:>2} {:>3} {:>9} {:>6} {:>9} {:>6} {:>8}   (per call, weights cycled out of the L2; GB/s of weights; old = m16 kernels, new = m8)",
        "shape", "B", "bn", "old us", "GB/s", "new us", "GB/s", "speedup"
    );
    let mut worst_nrms = 0f64;
    for (sh, per_layer) in suite {
        let (rows, k, ldx, xgs, rpg) = (sh.rows(), sh.k, sh.ldx(), sh.xgs(), sh.rpg);
        let hp = q6_planes(&mut rng, rows, k);
        let up = |g: &Gpu| Q6Dev { lo: g.upload(&hp.lo).unwrap(), hi: g.upload(&hp.hi).unwrap(), sc: g.upload(&hp.sc).unwrap(), d: g.upload(&hp.d).unwrap() };
        let sel = sample_rows(rows);
        let x16 = g.alloc(8 * (2 * ldx + 4)).unwrap();
        let bns: Vec<usize> = [32usize, 16].into_iter().filter(|b| sh.groups == 1 || rpg % b == 0).collect();
        // ---- parity: old against new, bit for bit, on one copy of the matrix
        let dp = up(&g);
        for mode in 0..4u32 {
            let hx = q6_x(&mut rng, 8, ldx, mode);
            let dx = g.upload(&hx).unwrap();
            let rf = if mode < 2 { q6_ref(&hp, k, &sel, &hx, 8, ldx, rpg, xgs) } else { Vec::new() };
            for &bn in &bns {
                for m in 1..=8usize {
                    let n = m * rows;
                    let dy_old = g.alloc_zeroed(n * 4).unwrap();
                    kn.hmma_x(&g, &dp, dx.ptr, x16.ptr, dy_old.ptr, rows, k, m, ldx, rpg, xgs, bn, false).unwrap();
                    // y is padded with a sentinel after the m * rows outputs: nothing may be written past them, and every output is overwritten
                    let dy = g.alloc((n + 1024) * 4).unwrap();
                    g.htod(dy.ptr, &vec![f32::from_bits(0x7fc0_0001); n + 1024]).unwrap();
                    kn.hmma_x(&g, &dp, dx.ptr, x16.ptr, dy.ptr, rows, k, m, ldx, rpg, xgs, bn, true).unwrap();
                    let all: Vec<f32> = g.download(dy.ptr, n + 1024).unwrap();
                    let (y_new, y_old): (&[f32], Vec<f32>) = (&all[..n], g.download(dy_old.ptr, n).unwrap());
                    assert!(all[n..].iter().all(|v| v.to_bits() == 0x7fc0_0001), "{} mode {mode} m {m} r{bn}: the m8 kernel wrote past the last token", sh.name);
                    let bad = y_new.iter().zip(&y_old).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(bad, 0, "{} mode {mode} m {m} r{bn}: {bad} of {n} outputs differ bitwise between the m8 and the m16 kernel", sh.name);
                    if m == 8 {
                        kn.hmma_x(&g, &dp, dx.ptr, x16.ptr, dy.ptr, rows, k, m, ldx, rpg, xgs, bn, true).unwrap();
                        let again: Vec<f32> = g.download(dy.ptr, n).unwrap();
                        assert!(again.iter().zip(y_new).all(|(a, b)| a.to_bits() == b.to_bits()), "{} mode {mode} r{bn}: two m8 runs differ", sh.name);
                    }
                    if mode < 2 && matches!(m, 1 | 4 | 8) {
                        let (nr, mx) = q6_err(y_new, rows, &sel, &rf[..m * sel.len()], m);
                        assert!(nr < 1e-3 && mx < 8e-3, "{} mode {mode} m {m} r{bn}: m8 nrms {nr:.2e} worst {mx:.2e} against the exact decode", sh.name);
                        worst_nrms = worst_nrms.max(nr);
                    }
                }
            }
        }
        drop(dp);
        // ---- speed: copies of the matrix cycled so the weights come from DRAM, as in the model (about 64 MB between two reads of one copy, at most 40 copies)
        let bytes = q6_bytes(rows, k);
        let ncopy = ((64e6 / bytes).ceil() as usize).clamp(1, 40);
        let copies: Vec<Q6Dev> = (0..ncopy).map(|_| up(&g)).collect();
        let dx = g.upload(&q6_x(&mut rng, 8, ldx, 0)).unwrap();
        let dy = g.alloc_zeroed(8 * rows * 4).unwrap();
        let iters = if bytes > 2e8 { 8 } else { 40 };
        for (bi, &b) in bs.iter().enumerate() {
            let host_bn = q6k_host_bn(rows, rpg, b); // r32 from 8192 rows, else r16, for up to 8 rows of x
            g.launch(kn.act, (b as u32, 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(x16.ptr), Arg::I(ldx as i32)]).unwrap();
            let mut times = [0f64; 2];
            for (ti, opt) in [false, true].into_iter().enumerate() {
                let mut i = 0usize;
                times[ti] = time_ms(&g, iters, || {
                    i += 1;
                    kn.gemm_x(&g, &copies[i % copies.len()], x16.ptr, dy.ptr, rows, k, b, ldx, rpg, xgs, host_bn, opt)
                });
            }
            let (old, new) = (times[0], times[1]);
            println!(
                "{:16} {b:2} r{host_bn:<2} {:9.1} {:6.0} {:9.1} {:6.0} {:7.2}x{}",
                sh.name,
                old * 1e3,
                bytes / old / 1e6,
                new * 1e3,
                bytes / new / 1e6,
                old / new,
                if new > old * 1.03 { "   <-- slower" } else { "" }
            );
            tot[0][bi] += old * per_layer * 43.0;
            tot[1][bi] += new * per_layer * 43.0;
            if b == 8 {
                // every rows-per-block variant of both kernels at B = 8: the tuning table for q6k_auto_bn
                for &bn in &[64usize, 32, 16] {
                    if sh.groups > 1 && rpg % bn != 0 {
                        continue;
                    }
                    let mut i = 0usize;
                    let o = time_ms(&g, iters, || {
                        i += 1;
                        kn.gemm_x(&g, &copies[i % copies.len()], x16.ptr, dy.ptr, rows, k, b, ldx, rpg, xgs, bn, false)
                    });
                    let nw = (bn != 64).then(|| {
                        time_ms(&g, iters, || {
                            i += 1;
                            kn.gemm_x(&g, &copies[i % copies.len()], x16.ptr, dy.ptr, rows, k, b, ldx, rpg, xgs, bn, true)
                        })
                    });
                    println!("    {:16} B 8 r{bn:<2}: old {:8.1} us, new {}", sh.name, o * 1e3, nw.map_or("n/a (no m8_r64)".to_string(), |v| format!("{:8.1} us", v * 1e3)));
                }
            }
        }
    }
    println!("worst nrms of the m8 kernels against the exact decode (sampled rows, B = 1, 4, 8, activation modes 0 and 1): {worst_nrms:.2e}");
    for (bi, b) in bs.iter().enumerate() {
        println!(
            "dense Q6 GEMMs per decode step at B = {b}: old (m16) {:6.2} ms, new (m8) {:6.2} ms, saves {:5.2} ms ({:.1}%)",
            tot[0][bi],
            tot[1][bi],
            tot[0][bi] - tot[1][bi],
            100.0 * (tot[0][bi] - tot[1][bi]) / tot[0][bi]
        );
        if *b >= 4 {
            assert!(tot[1][bi] <= tot[0][bi] * 1.02, "at B = {b} the step of m8 GEMMs ({:.2} ms) is slower than the m16 ones ({:.2} ms)", tot[1][bi], tot[0][bi]);
        }
    }
}

// =============================================================================================================
// Wave 11B: q6k_gemm_hmma75_m8_r16_pair, q6k_gemm_hmma75_m8_r16_swiglu, q6k_gemm_hmma75_m8_{r32,r16}_k512
// =============================================================================================================

/// a matrix's planes on the device
fn q6_upload(g: &Gpu, hp: &Q6Host) -> Q6Dev {
    Q6Dev { lo: g.upload(&hp.lo).unwrap(), hi: g.upload(&hp.hi).unwrap(), sc: g.upload(&hp.sc).unwrap(), d: g.upload(&hp.d).unwrap() }
}

/// the Wave 11B kernels, resolved once, and dsx.cu's `swiglu` (the separate launch the fused kernel replaces)
struct Q6W {
    pair: Kernel,
    pair_k512: Kernel,
    fused: Kernel,
    /// the m8 family by name (m8, k512 and k512t, r32 and r16): `dense` launches one of them as the host's `gemv_q6k_hmma_launch` does
    named: Vec<(&'static str, Kernel)>,
    swiglu: Kernel,
}
impl Q6W {
    fn new(g: &Gpu) -> Self {
        g.bind();
        let k = |n: &str| {
            let kern = g.kernel(n).unwrap();
            let _ = g.set_smem_carveout(kern, 100); // as the host loads them (gpumodel.rs)
            kern
        };
        let named = [
            "q6k_gemm_hmma75_m8_r32",
            "q6k_gemm_hmma75_m8_r16",
            "q6k_gemm_hmma75_m8_r32_k512",
            "q6k_gemm_hmma75_m8_r16_k512",
            "q6k_gemm_hmma75_m8_r32_k512t",
            "q6k_gemm_hmma75_m8_r16_k512t",
        ]
        .into_iter()
        .map(|n| (n, k(n)))
        .collect();
        Q6W { pair: k("q6k_gemm_hmma75_m8_r16_pair"), pair_k512: k("q6k_gemm_hmma75_m8_r16_pair_k512"), fused: k("q6k_gemm_hmma75_m8_r16_swiglu"), named, swiglu: g.kernel("swiglu").unwrap() }
    }

    /// y0 = p0 x, y1 = p1 x (plain GEMVs, ldx = k) on the f16 copy of x in `x16`: ONE launch, what `GpuModel::gemv_q6k_pair` runs
    #[allow(clippy::too_many_arguments)]
    fn pair(&self, g: &Gpu, p0: &Q6Dev, p1: &Q6Dev, x16: u64, y0: u64, y1: u64, rows0: usize, rows1: usize, k: usize, t: usize) -> anyhow::Result<()> {
        self.pair_with(self.pair, g, p0, p1, x16, y0, y1, rows0, rows1, k, t)
    }

    /// `pair` with two 256-weight chunks per pass (k % 512 == 0): what `GpuModel::gemv_q6k_pair` runs with DSX_Q6K_K512
    #[allow(clippy::too_many_arguments)]
    fn pair_k512(&self, g: &Gpu, p0: &Q6Dev, p1: &Q6Dev, x16: u64, y0: u64, y1: u64, rows0: usize, rows1: usize, k: usize, t: usize) -> anyhow::Result<()> {
        self.pair_with(self.pair_k512, g, p0, p1, x16, y0, y1, rows0, rows1, k, t)
    }

    #[allow(clippy::too_many_arguments)]
    fn pair_with(&self, kern: Kernel, g: &Gpu, p0: &Q6Dev, p1: &Q6Dev, x16: u64, y0: u64, y1: u64, rows0: usize, rows1: usize, k: usize, t: usize) -> anyhow::Result<()> {
        g.launch(
            kern,
            ((rows0.div_ceil(16) + rows1.div_ceil(16)) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(p0.lo.ptr),
                Arg::P(p0.hi.ptr),
                Arg::P(p0.sc.ptr),
                Arg::P(p0.d.ptr),
                Arg::P(y0),
                Arg::I(rows0 as i32),
                Arg::P(p1.lo.ptr),
                Arg::P(p1.hi.ptr),
                Arg::P(p1.sc.ptr),
                Arg::P(p1.d.ptr),
                Arg::P(y1),
                Arg::I(rows1 as i32),
                Arg::P(x16),
                Arg::P(x16 + (t * k * 2) as u64),
                Arg::I(k as i32),
                Arg::I(t as i32),
                Arg::I(k as i32),
            ],
        )
    }

    /// h [t][rows] = swiglu(gate x, up x) with the clamp `lim`: ONE launch, what `GpuModel::gemv_q6k_gate_up` runs with DSX_Q6K_SWIGLU
    #[allow(clippy::too_many_arguments)]
    fn fused(&self, g: &Gpu, pg: &Q6Dev, pu: &Q6Dev, x16: u64, h: u64, rows: usize, k: usize, t: usize, lim: f32) -> anyhow::Result<()> {
        g.launch(
            self.fused,
            (rows.div_ceil(16) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(pg.lo.ptr),
                Arg::P(pg.hi.ptr),
                Arg::P(pg.sc.ptr),
                Arg::P(pg.d.ptr),
                Arg::P(pu.lo.ptr),
                Arg::P(pu.hi.ptr),
                Arg::P(pu.sc.ptr),
                Arg::P(pu.d.ptr),
                Arg::P(x16),
                Arg::P(x16 + (t * k * 2) as u64),
                Arg::P(h),
                Arg::I(rows as i32),
                Arg::I(k as i32),
                Arg::I(t as i32),
                Arg::I(k as i32),
                Arg::F(lim),
            ],
        )
    }

    /// dsx.cu's `swiglu` over the gate / up rows [t][inter] f32 (the separate launch of the host's old path)
    #[allow(clippy::too_many_arguments)]
    fn swiglu(&self, g: &Gpu, gate: u64, up: u64, h: u64, inter: usize, t: usize, lim: f32) -> anyhow::Result<()> {
        g.launch(self.swiglu, ((inter as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(gate), Arg::P(up), Arg::I(inter as i32), Arg::P(0), Arg::P(h), Arg::I(inter as i32), Arg::F(lim)])
    }

    /// the GEMM alone with the k512 kernel of `bn` rows per block (32 / 16), on the f16 copy `q6k_act_f16_75` left in `x16` (k % 512 == 0)
    #[allow(clippy::too_many_arguments)]
    fn k512(&self, g: &Gpu, p: &Q6Dev, x16: u64, y: u64, rows: usize, k: usize, t: usize, ldx: usize, rpg: usize, xgs: usize, bn: usize) -> anyhow::Result<()> {
        self.dense(g, if bn == 32 { "q6k_gemm_hmma75_m8_r32_k512" } else { "q6k_gemm_hmma75_m8_r16_k512" }, p, x16, y, rows, k, t, ldx, rpg, xgs, bn)
    }

    /// the GEMM alone with the m8-family kernel `name` of `bn` rows per block (what `dsx::gpumodel` picks: `q6k_kernel_name`, `q6k_head_kernel`, `q6k_dense_k512_kernel`), on the f16 copy in `x16`
    #[allow(clippy::too_many_arguments)]
    fn dense(&self, g: &Gpu, name: &str, p: &Q6Dev, x16: u64, y: u64, rows: usize, k: usize, t: usize, ldx: usize, rpg: usize, xgs: usize, bn: usize) -> anyhow::Result<()> {
        g.launch(
            self.named.iter().find(|e| e.0 == name).unwrap_or_else(|| panic!("no kernel {name}")).1,
            (rows.div_ceil(bn) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(p.lo.ptr),
                Arg::P(x16),
                Arg::P(x16 + (t * ldx * 2) as u64),
                Arg::P(y),
                Arg::I(rows as i32),
                Arg::I(k as i32),
                Arg::I(t as i32),
                Arg::I(ldx as i32),
                Arg::I(rows as i32),
                Arg::P(p.hi.ptr),
                Arg::P(p.sc.ptr),
                Arg::P(p.d.ptr),
                Arg::I(rpg as i32),
                Arg::I(xgs as i32),
            ],
        )
    }
}

/// bf16 steps between two bf16-rounded f32 (equal bits: 0)
fn bf16_steps(a: f32, b: f32) -> u32 {
    if a.to_bits() == b.to_bits() {
        0
    } else if a.is_finite() && b.is_finite() {
        ((a.to_bits() >> 16) as i32 - (b.to_bits() >> 16) as i32).unsigned_abs()
    } else {
        u32::MAX
    }
}

/// `time_ms` over a set of `copies` copies of the weights: `f(c)` runs one call on copy c, the copies taking turns so the weights come from DRAM, not the L2
fn time_cycled(g: &Gpu, copies: usize, iters: usize, mut f: impl FnMut(usize) -> anyhow::Result<()>) -> f64 {
    let mut i = 0usize;
    time_ms(g, iters, || {
        i += 1;
        f(i % copies)
    })
}

/// copies of a matrix set of `bytes` that put about 64 MB between two reads of one copy (at most 40; the head alone is 543 MB: one)
fn q6_copies(bytes: f64) -> usize {
    ((64e6 / bytes).ceil() as usize).clamp(1, 40)
}

/// Wave 11B on the real shapes, against the launches they replace:
///  - parity, bit for bit: the pair kernel against two m8_r16 launches (q_a + kv, a 1536 + 576 pair, sh_gate + sh_up, odd rows 1000 + 37), tokens 1 .. 8, four activation modes, nothing
///    written past either output; the k512 kernels against the m8 kernel of the same rows per block (head-like rows, o_a's 8 groups) the same way; the fused gate + up + SwiGLU against two
///    m8_r16 launches and `swiglu` (clamps 10, 0.7 and none, saturated and unsaturated gate / up, odd rows too): within one bf16 step (the host emulation is exact; the printed count says how many of the h differ at all);
///  - speed, B = 1, 4, 8, weights cycled out of the L2: q_a + kv (activation conversion + two GEMMs against conversion + pair), sh_gate + sh_up + swiglu as the host runs them today (two conversions,
///    two GEMMs, swiglu) against the pair + swiglu and the fused kernel, the head's m8_r32 against both k512 kernels (and the k512 kernels on o_a, o_b, sh_gate), us per call and GB/s of weights, and the
///    per-step ms saved (43 layers of each pair; the head once). Asserts that the default configuration (the pair for q_a + kv and for gate + up, then `swiglu`) is at most 2% slower than the separate launches at B = 4
///    and 8; the k512 head is printed, not asserted. The table decided the defaults: the pair for q_a + kv stays on, the fused gate + up + SwiGLU is slower than the pair plus swiglu (DSX_Q6K_SWIGLU is opt-in), the k512 head is faster (DSX_Q6K_HEAD_OPT defaults to 1).
/// Run on the RTX 2080 Ti: CUDA_VISIBLE_DEVICES=1 cargo test --release -p dsx --features cuda --test gpu_turing_custom test_q6k_b8_suite_pair_swiglu_head -- --nocapture
#[test]
fn test_q6k_b8_suite_pair_swiglu_head() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping q6k_gemm_hmma75 pair / swiglu / k512 suite on sm_{}", g.arch);
        return;
    }
    let kn = Q6K::new(&g);
    let w = Q6W::new(&g);
    let mut rng = Rng(0x11B0_C0DE_5EED_0001);
    let sentinel = f32::from_bits(0x7fc0_0001);
    let x16 = g.alloc(8 * (2 * 32768 + 4)).unwrap();
    let act = |g: &Gpu, dx: u64, t: usize, ldx: usize| g.launch(kn.act, (t as u32, 1, 1), 256, 0, &[Arg::P(dx), Arg::P(x16.ptr), Arg::I(ldx as i32)]);

    // ---- parity 1: the pair is two m8_r16 launches
    for (name, r0, r1, k) in [("q_a + kv", 1280usize, 512usize, 5120usize), ("q_a 1536 + kv 576", 1536, 576, 5120), ("sh_gate + sh_up", 2304, 2304, 5120), ("odd rows 1000 + 37", 1000, 37, 1280)] {
        let (p0, p1) = (q6_upload(&g, &q6_planes(&mut rng, r0, k)), q6_upload(&g, &q6_planes(&mut rng, r1, k)));
        for mode in 0..4u32 {
            let dx = g.upload(&q6_x(&mut rng, 8, k, mode)).unwrap();
            for m in 1..=8usize {
                act(&g, dx.ptr, m, k).unwrap();
                let (y0, y1) = (g.alloc_zeroed(m * r0 * 4).unwrap(), g.alloc_zeroed(m * r1 * 4).unwrap());
                kn.gemm_x(&g, &p0, x16.ptr, y0.ptr, r0, k, m, k, r0, 0, 16, true).unwrap();
                kn.gemm_x(&g, &p1, x16.ptr, y1.ptr, r1, k, m, k, r1, 0, 16, true).unwrap();
                let (z0, z1) = (g.alloc((m * r0 + 1024) * 4).unwrap(), g.alloc((m * r1 + 1024) * 4).unwrap());
                g.htod(z0.ptr, &vec![sentinel; m * r0 + 1024]).unwrap();
                g.htod(z1.ptr, &vec![sentinel; m * r1 + 1024]).unwrap();
                w.pair(&g, &p0, &p1, x16.ptr, z0.ptr, z1.ptr, r0, r1, k, m).unwrap();
                for (zi, yi, rows, which) in [(&z0, &y0, r0, 0), (&z1, &y1, r1, 1)] {
                    let all: Vec<f32> = g.download(zi.ptr, m * rows + 1024).unwrap();
                    let want: Vec<f32> = g.download(yi.ptr, m * rows).unwrap();
                    assert!(all[m * rows..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{name} mode {mode} m {m}: the pair kernel wrote past output {which}");
                    let bad = all[..m * rows].iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(bad, 0, "{name} mode {mode} m {m}: {bad} of {} outputs of matrix {which} differ bitwise between the pair and the single m8_r16 kernel", m * rows);
                }
            }
        }
    }
    println!("pair: bit for bit two m8_r16 launches on q_a + kv, 1536 + 576, sh_gate + sh_up, odd rows; tokens 1 .. 8, four activation modes, no write past either output");

    // ---- parity 2: the k512 kernels are the m8 kernel of the same rows per block
    for sh in [
        Q6Shape { name: "head-like 2000 rows", groups: 1, rpg: 2000, k: 5120 },
        Q6Shape { name: "o_a (8 groups)", groups: 8, rpg: 1024, k: 4096 },
        Q6Shape { name: "o_b", groups: 1, rpg: 5120, k: 8192 },
    ] {
        let (rows, k, ldx, xgs, rpg) = (sh.rows(), sh.k, sh.ldx(), sh.xgs(), sh.rpg);
        let dp = q6_upload(&g, &q6_planes(&mut rng, rows, k));
        let x16s = g.alloc(8 * (2 * ldx + 4)).unwrap();
        for mode in 0..3u32 {
            let dx = g.upload(&q6_x(&mut rng, 8, ldx, mode)).unwrap();
            for &bn in &[32usize, 16] {
                for m in 1..=8usize {
                    g.launch(kn.act, (m as u32, 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(x16s.ptr), Arg::I(ldx as i32)]).unwrap();
                    let (ya, yb) = (g.alloc_zeroed(m * rows * 4).unwrap(), g.alloc_zeroed((m * rows + 1024) * 4).unwrap());
                    g.htod(yb.ptr, &vec![sentinel; m * rows + 1024]).unwrap();
                    kn.gemm_x(&g, &dp, x16s.ptr, ya.ptr, rows, k, m, ldx, rpg, xgs, bn, true).unwrap();
                    w.k512(&g, &dp, x16s.ptr, yb.ptr, rows, k, m, ldx, rpg, xgs, bn).unwrap();
                    let all: Vec<f32> = g.download(yb.ptr, m * rows + 1024).unwrap();
                    let want: Vec<f32> = g.download(ya.ptr, m * rows).unwrap();
                    assert!(all[m * rows..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{} r{bn} m {m}: the k512 kernel wrote past its output", sh.name);
                    let bad = all[..m * rows].iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(bad, 0, "{} mode {mode} r{bn} m {m}: {bad} outputs differ bitwise between the k512 and the m8 kernel", sh.name);
                }
            }
        }
    }
    println!("k512: bit for bit the m8 kernels (r32 and r16) on head-like rows, o_a (8 groups) and o_b; tokens 1 .. 8");

    // ---- parity 3: the fused gate + up + SwiGLU
    for (name, rows, k) in [("sh_gate / sh_up", 2304usize, 5120usize), ("odd rows 1000", 1000, 1280)] {
        let (pg, pu) = (q6_upload(&g, &q6_planes(&mut rng, rows, k)), q6_upload(&g, &q6_planes(&mut rng, rows, k)));
        // modes 0 and 1 put gate and up far beyond the clamps (rms ~350 at k 5120: h is mostly silu(lim) * lim or 0); mode 4 scales x so that they are O(1) and every accumulator
        // bit moves h; the clamp 1e30 never clamps
        for lim in [10.0f32, 0.7, 1e30] {
            for (mode, xscale) in [(0u32, 1.0f32), (1, 1.0), (4, 1.5 / (4.9 * (k as f32).sqrt()))] {
                let mut hx = q6_x(&mut rng, 8, k, mode);
                hx.iter_mut().for_each(|v| *v *= xscale);
                let dx = g.upload(&hx).unwrap();
                for m in 1..=8usize {
                    act(&g, dx.ptr, m, k).unwrap();
                    let (yg, yu, hw) = (g.alloc_zeroed(m * rows * 4).unwrap(), g.alloc_zeroed(m * rows * 4).unwrap(), g.alloc_zeroed(m * rows * 4).unwrap());
                    kn.gemm_x(&g, &pg, x16.ptr, yg.ptr, rows, k, m, k, rows, 0, 16, true).unwrap();
                    kn.gemm_x(&g, &pu, x16.ptr, yu.ptr, rows, k, m, k, rows, 0, 16, true).unwrap();
                    w.swiglu(&g, yg.ptr, yu.ptr, hw.ptr, rows, m, lim).unwrap();
                    let hf = g.alloc((m * rows + 1024) * 4).unwrap();
                    g.htod(hf.ptr, &vec![sentinel; m * rows + 1024]).unwrap();
                    w.fused(&g, &pg, &pu, x16.ptr, hf.ptr, rows, k, m, lim).unwrap();
                    let got: Vec<f32> = g.download(hf.ptr, m * rows + 1024).unwrap();
                    let want: Vec<f32> = g.download(hw.ptr, m * rows).unwrap();
                    assert!(got[m * rows..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{name} lim {lim} m {m}: the fused kernel wrote past h");
                    let (mut diff, mut worst) = (0usize, 0u32);
                    for (a, b) in got[..m * rows].iter().zip(&want) {
                        let s = bf16_steps(*a, *b);
                        diff += (s != 0) as usize;
                        worst = worst.max(s);
                    }
                    assert!(worst <= 1, "{name} lim {lim} mode {mode} m {m}: the fused h is {worst} bf16 steps from gate + up + swiglu");
                    if m == 8 {
                        println!("swiglu {name:16} lim {lim:4} mode {mode}: {diff} of {} h differ bitwise from gate + up + swiglu (worst {worst} bf16 steps)", m * rows);
                    }
                }
            }
        }
    }

    // ---- speed
    let bs = [1usize, 4, 8];
    // per layer ms, [B = 1, 4, 8]: q_a + kv (old, pair), sh_gate + sh_up + swiglu (old, pair + swiglu, fused), head (m8, k512 r32, k512 r16)
    let (mut qa_kv, mut gu, mut head) = ([[0f64; 2]; 3], [[0f64; 3]; 3], [[0f64; 3]; 3]);
    println!("{:34} {:>2} {:>9} {:>6} {:>9} {:>6} {:>8}   (per call, weights cycled out of the L2; GB/s of weights)", "what", "B", "old us", "GB/s", "new us", "GB/s", "speedup");
    {
        let (qa_rows, kv_rows, k) = (1280usize, 512usize, 5120usize);
        let bytes = q6_bytes(qa_rows, k) + q6_bytes(kv_rows, k);
        let copies: Vec<(Q6Dev, Q6Dev)> = (0..q6_copies(bytes)).map(|_| (q6_upload(&g, &q6_planes(&mut rng, qa_rows, k)), q6_upload(&g, &q6_planes(&mut rng, kv_rows, k)))).collect();
        let dx = g.upload(&q6_x(&mut rng, 8, k, 0)).unwrap();
        let (ya, yb) = (g.alloc_zeroed(8 * qa_rows * 4).unwrap(), g.alloc_zeroed(8 * kv_rows * 4).unwrap());
        for (bi, &b) in bs.iter().enumerate() {
            let old = time_cycled(&g, copies.len(), 40, |c| {
                act(&g, dx.ptr, b, k)?;
                kn.gemm_x(&g, &copies[c].0, x16.ptr, ya.ptr, qa_rows, k, b, k, qa_rows, 0, 16, true)?;
                kn.gemm_x(&g, &copies[c].1, x16.ptr, yb.ptr, kv_rows, k, b, k, kv_rows, 0, 16, true)
            });
            let new = time_cycled(&g, copies.len(), 40, |c| {
                act(&g, dx.ptr, b, k)?;
                w.pair(&g, &copies[c].0, &copies[c].1, x16.ptr, ya.ptr, yb.ptr, qa_rows, kv_rows, k, b)
            });
            println!(
                "{:34} {b:2} {:9.1} {:6.0} {:9.1} {:6.0} {:7.2}x{}",
                "q_a + kv: conv + 2 GEMMs vs conv + pair",
                old * 1e3,
                bytes / old / 1e6,
                new * 1e3,
                bytes / new / 1e6,
                old / new,
                if new > old * 1.03 { "   <-- slower" } else { "" }
            );
            qa_kv[bi] = [old, new];
        }
    }
    {
        let (rows, k, lim) = (2304usize, 5120usize, 10.0f32);
        let bytes = 2.0 * q6_bytes(rows, k);
        let copies: Vec<(Q6Dev, Q6Dev)> = (0..q6_copies(bytes)).map(|_| (q6_upload(&g, &q6_planes(&mut rng, rows, k)), q6_upload(&g, &q6_planes(&mut rng, rows, k)))).collect();
        let dx = g.upload(&q6_x(&mut rng, 8, k, 0)).unwrap();
        let (yg, yu, hh) = (g.alloc_zeroed(8 * rows * 4).unwrap(), g.alloc_zeroed(8 * rows * 4).unwrap(), g.alloc_zeroed(8 * rows * 4).unwrap());
        for (bi, &b) in bs.iter().enumerate() {
            let old = time_cycled(&g, copies.len(), 40, |c| {
                act(&g, dx.ptr, b, k)?;
                kn.gemm_x(&g, &copies[c].0, x16.ptr, yg.ptr, rows, k, b, k, rows, 0, 16, true)?;
                act(&g, dx.ptr, b, k)?; // the host converts x again for sh_up (gemv_t_step: no reuse)
                kn.gemm_x(&g, &copies[c].1, x16.ptr, yu.ptr, rows, k, b, k, rows, 0, 16, true)?;
                w.swiglu(&g, yg.ptr, yu.ptr, hh.ptr, rows, b, lim)
            });
            let pair = time_cycled(&g, copies.len(), 40, |c| {
                act(&g, dx.ptr, b, k)?;
                w.pair(&g, &copies[c].0, &copies[c].1, x16.ptr, yg.ptr, yu.ptr, rows, rows, k, b)?;
                w.swiglu(&g, yg.ptr, yu.ptr, hh.ptr, rows, b, lim)
            });
            let fused = time_cycled(&g, copies.len(), 40, |c| {
                act(&g, dx.ptr, b, k)?;
                w.fused(&g, &copies[c].0, &copies[c].1, x16.ptr, hh.ptr, rows, k, b, lim)
            });
            println!(
                "{:34} {b:2} {:9.1} {:6.0} {:9.1} {:6.0} {:7.2}x{}",
                "sh_gate/up: 2 conv + 2 GEMM + swiglu vs pair",
                old * 1e3,
                bytes / old / 1e6,
                pair * 1e3,
                bytes / pair / 1e6,
                old / pair,
                if pair > old * 1.03 { "   <-- slower" } else { "" }
            );
            println!(
                "{:34} {b:2} {:9.1} {:6.0} {:9.1} {:6.0} {:7.2}x{}",
                "   ... vs fused gate + up + swiglu",
                old * 1e3,
                bytes / old / 1e6,
                fused * 1e3,
                bytes / fused / 1e6,
                old / fused,
                if fused > old * 1.03 { "   <-- slower" } else { "" }
            );
            gu[bi] = [old, pair, fused];
        }
    }
    {
        // the head and the other K % 512 == 0 matrices: the m8 kernel of the host's rows per block against both k512 kernels
        let head_shape = Q6Shape { name: "head (once)", groups: 1, rpg: 129280, k: 5120 };
        let others =
            [Q6Shape { name: "o_a (8 groups)", groups: 8, rpg: 1024, k: 4096 }, Q6Shape { name: "o_b", groups: 1, rpg: 5120, k: 8192 }, Q6Shape { name: "sh_gate", groups: 1, rpg: 2304, k: 5120 }];
        for (si, sh) in std::iter::once(&head_shape).chain(others.iter()).enumerate() {
            let (rows, k, ldx, xgs, rpg) = (sh.rows(), sh.k, sh.ldx(), sh.xgs(), sh.rpg);
            let bytes = q6_bytes(rows, k);
            let copies: Vec<Q6Dev> = (0..q6_copies(bytes)).map(|_| q6_upload(&g, &q6_planes(&mut rng, rows, k))).collect();
            let dx = g.upload(&q6_x(&mut rng, 8, ldx, 0)).unwrap();
            let dy = g.alloc_zeroed(8 * rows * 4).unwrap();
            let iters = if bytes > 2e8 { 8 } else { 40 };
            for (bi, &b) in bs.iter().enumerate() {
                let host_bn = q6k_host_bn(rows, rpg, b);
                g.launch(kn.act, (b as u32, 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(x16.ptr), Arg::I(ldx as i32)]).unwrap();
                let old = time_cycled(&g, copies.len(), iters, |c| kn.gemm_x(&g, &copies[c], x16.ptr, dy.ptr, rows, k, b, ldx, rpg, xgs, host_bn, true));
                let mut new = [0f64; 2];
                for (ni, bn) in [32usize, 16].into_iter().enumerate() {
                    new[ni] = if sh.groups > 1 && rpg % bn != 0 { f64::NAN } else { time_cycled(&g, copies.len(), iters, |c| w.k512(&g, &copies[c], x16.ptr, dy.ptr, rows, k, b, ldx, rpg, xgs, bn)) };
                }
                println!(
                    "{:34} {b:2} {:9.1} {:6.0}   k512 r32 {:9.1} {:6.0} {:6.2}x   k512 r16 {:9.1} {:6.0} {:6.2}x   (old = m8 r{host_bn})",
                    sh.name,
                    old * 1e3,
                    bytes / old / 1e6,
                    new[0] * 1e3,
                    bytes / new[0] / 1e6,
                    old / new[0],
                    new[1] * 1e3,
                    bytes / new[1] / 1e6,
                    old / new[1]
                );
                if si == 0 {
                    head[bi] = [old, new[0], new[1]];
                }
            }
        }
    }
    for (bi, b) in bs.iter().enumerate() {
        let (qk, g3, h3) = (qa_kv[bi], gu[bi], head[bi]);
        let layers = 43.0;
        let default_old = layers * (qk[0] + g3[0]);
        let default_new = layers * (qk[1] + g3[1]);
        println!(
            "per decode step at B = {b}: q_a + kv {:5.2} -> {:5.2} ms (saves {:5.2}); sh_gate + sh_up + swiglu {:5.2} -> pair {:5.2} / fused {:5.2} ms (saves {:5.2} / {:5.2}); head {:5.2} -> k512 r32 {:5.2} / r16 {:5.2} ms (saves {:5.2} / {:5.2});\n  default (pair + swiglu) saves {:5.2} ms of {:5.2} ms ({:.1}%), and with the better k512 head {:5.2} ms",
            layers * qk[0],
            layers * qk[1],
            layers * (qk[0] - qk[1]),
            layers * g3[0],
            layers * g3[1],
            layers * g3[2],
            layers * (g3[0] - g3[1]),
            layers * (g3[0] - g3[2]),
            h3[0],
            h3[1],
            h3[2],
            h3[0] - h3[1],
            h3[0] - h3[2],
            default_old - default_new,
            default_old,
            100.0 * (default_old - default_new) / default_old,
            default_old - default_new + (h3[0] - h3[1].min(h3[2]).min(h3[0]))
        );
        if *b >= 4 {
            assert!(default_new <= default_old * 1.02, "at B = {b} the default pair launches ({default_new:.2} ms) are slower than the separate ones ({default_old:.2} ms)");
        }
    }
}

// =============================================================================================================
// Wave 12B: DSX_Q6K_K512, the k512 kernels on every dense Q6 matrix of the decode step
// =============================================================================================================

/// the kernel and rows per block `GpuModel::q6k_hmma_plan` runs for a matrix of `rows` x `k` (`rpg` rows per x group) read by `t` rows of x at DSX_Q6K_K512 = `mode`, with DSX_Q6K_HEAD_OPT at its default 1
fn q6k_plan(rows: usize, rpg: usize, k: usize, t: usize, mode: u8) -> (&'static str, usize) {
    let bn = q6k_host_bn(rows, rpg, t);
    let kn = dsx::gpumodel::q6k_kernel_name(t, bn, true);
    if let Some(head) = dsx::gpumodel::q6k_head_kernel(kn, rows, k, 1) {
        return head;
    }
    (dsx::gpumodel::q6k_dense_k512_kernel(kn, bn, rows, k, mode).unwrap_or(kn), bn)
}

/// a kernel's name without its prefix, for the table
fn q6k_short(name: &str) -> &str {
    name.strip_prefix("q6k_gemm_hmma75_").unwrap_or(name)
}

/// Wave 12B, DSX_Q6K_K512 (`dsx::gpumodel::q6k_dense_k512_kernel`, `q6k_pair_kernel`) on every dense Q6 matrix of the decode step, with the Milestone 11 launches (`mode` 0: m8, the pair, the k512 head) as the baseline:
///  - parity, bit for bit: for every real shape (kv, q_a, q_b, idx_q_b, o_a with its 8 groups, o_b, sh_gate / sh_up, sh_down and the head at the real row counts), token counts 1 .. 8 and four activation modes, the kernel the host
///    would pick at DSX_Q6K_K512 = 1 and = 2 against the m8 kernel of the same rows per block, nothing written past the last token; the dispatch itself is asserted (k % 512 == 0 -> `k512`, k % 512 == 256 -> m8 at 1 and
///    `k512t` at 2, the head its own); `q6k_gemm_hmma75_m8_r16_pair_k512` against two m8_r16 launches (q_a + kv, a 1536 + 576 pair, sh_gate + sh_up, odd rows 1000 + 37), nothing written past either output;
///  - o_b (5120 rows x k 8192, r16) keeps its m8_r16 kernel in every mode (Wave 15A in-situ revert: 75.4 us against 76.9 us a call for k512);
///  - speed, B = 1, 4, 8, weights cycled out of the L2 (about 64 MB between two reads of one copy): per call the Milestone 11 kernel against the DSX_Q6K_K512 = 1 and = 2 picks and, on every shape the picks change, the
///    other rows per block (to check the r16 / r32 rule), us and GB/s of weights; the pair against `pair_k512`; then the modeled ms per step (43 layers of q_a + kv, q_b, o_a, o_b, gate + up and sh_down, 8 indexer layers of idx_q_b, the
///    head once) at DSX_Q6K_K512 = 0, 1 and 2. Asserts that the DSX_Q6K_K512 = 1 step is at most 2% slower than the baseline at B = 4 and 8 (B = 1 is printed only: the host runs the old GEMVs below 4 rows of x).
/// Run on the RTX 2080 Ti: CUDA_VISIBLE_DEVICES=1 cargo test --release -p dsx --features cuda --test gpu_turing_custom test_q6k_k512_all_shapes -- --nocapture
#[test]
fn test_q6k_k512_all_shapes() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping q6k_gemm_hmma75 k512 suite on sm_{}", g.arch);
        return;
    }
    let kn = Q6K::new(&g);
    let w = Q6W::new(&g);
    let mut rng = Rng(0x12B0_C0DE_5EED_0001);
    let sentinel = f32::from_bits(0x7fc0_0001);
    let bs = [1usize, 4, 8];
    // (shape, calls per layer of 43; the pair rows below carry kv + q_a and sh_gate + sh_up). idx_q_b: 64 heads x 128 on 8 layers
    let shapes = [
        (Q6Shape { name: "kv", groups: 1, rpg: 512, k: 5120 }, 0.0),
        (Q6Shape { name: "q_a", groups: 1, rpg: 1280, k: 5120 }, 0.0),
        (Q6Shape { name: "q_b", groups: 1, rpg: 32768, k: 1280 }, 1.0),
        (Q6Shape { name: "idx_q_b", groups: 1, rpg: 8192, k: 1280 }, 8.0 / 43.0),
        (Q6Shape { name: "o_a (8 groups)", groups: 8, rpg: 1024, k: 4096 }, 1.0),
        (Q6Shape { name: "o_b", groups: 1, rpg: 5120, k: 8192 }, 1.0),
        (Q6Shape { name: "sh_gate / sh_up", groups: 1, rpg: 2304, k: 5120 }, 0.0),
        (Q6Shape { name: "sh_down", groups: 1, rpg: 5120, k: 2304 }, 1.0),
        (Q6Shape { name: "head (once)", groups: 1, rpg: 129280, k: 5120 }, 1.0 / 43.0),
        // not model matrices (calls per layer 0): rows that are not a multiple of 16 / 32 on the k tail, and a 3-chunk k
        (Q6Shape { name: "odd rows 1000 k1280", groups: 1, rpg: 1000, k: 1280 }, 0.0),
        (Q6Shape { name: "odd rows 777 k768", groups: 1, rpg: 777, k: 768 }, 0.0),
    ];
    let mut tot = [[0f64; 3]; 3]; // [DSX_Q6K_K512 = 0, 1, 2][B = 1, 4, 8]: ms per step

    // ---- the pair: bit for bit two m8_r16 launches
    let x16 = g.alloc(8 * (2 * 32768 + 4)).unwrap();
    for (name, r0, r1, k) in [("q_a + kv", 1280usize, 512usize, 5120usize), ("q_a 1536 + kv 576", 1536, 576, 5120), ("sh_gate + sh_up", 2304, 2304, 5120), ("odd rows 1000 + 37", 1000, 37, 1024)] {
        let (p0, p1) = (q6_upload(&g, &q6_planes(&mut rng, r0, k)), q6_upload(&g, &q6_planes(&mut rng, r1, k)));
        for mode in 0..4u32 {
            let dx = g.upload(&q6_x(&mut rng, 8, k, mode)).unwrap();
            for m in 1..=8usize {
                g.launch(kn.act, (m as u32, 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(x16.ptr), Arg::I(k as i32)]).unwrap();
                let (y0, y1) = (g.alloc_zeroed(m * r0 * 4).unwrap(), g.alloc_zeroed(m * r1 * 4).unwrap());
                kn.gemm_x(&g, &p0, x16.ptr, y0.ptr, r0, k, m, k, r0, 0, 16, true).unwrap();
                kn.gemm_x(&g, &p1, x16.ptr, y1.ptr, r1, k, m, k, r1, 0, 16, true).unwrap();
                let (z0, z1) = (g.alloc((m * r0 + 1024) * 4).unwrap(), g.alloc((m * r1 + 1024) * 4).unwrap());
                g.htod(z0.ptr, &vec![sentinel; m * r0 + 1024]).unwrap();
                g.htod(z1.ptr, &vec![sentinel; m * r1 + 1024]).unwrap();
                w.pair_k512(&g, &p0, &p1, x16.ptr, z0.ptr, z1.ptr, r0, r1, k, m).unwrap();
                for (zi, yi, rows, which) in [(&z0, &y0, r0, 0), (&z1, &y1, r1, 1)] {
                    let all: Vec<f32> = g.download(zi.ptr, m * rows + 1024).unwrap();
                    let want: Vec<f32> = g.download(yi.ptr, m * rows).unwrap();
                    assert!(all[m * rows..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{name} mode {mode} m {m}: pair_k512 wrote past output {which}");
                    let bad = all[..m * rows].iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(bad, 0, "{name} mode {mode} m {m}: {bad} of {} outputs of matrix {which} differ bitwise between pair_k512 and the single m8_r16 kernel", m * rows);
                }
            }
        }
    }
    println!("pair_k512: bit for bit two m8_r16 launches on q_a + kv, 1536 + 576, sh_gate + sh_up, odd rows 1000 + 37; tokens 1 .. 8, four activation modes, no write past either output");

    println!(
        "{:16} {:>2} | {:<16} {:>8} {:>5} | {:<16} {:>8} {:>5} {:>6} {:>9} | {:<16} {:>8} {:>5} {:>6} {:>9}   (per call, weights cycled out of the L2; GB/s of weights; other = the other rows per block)",
        "shape", "B", "Milestone 11", "us", "GB/s", "K512=1", "us", "GB/s", "speed", "other", "K512=2", "us", "GB/s", "speed", "other"
    );
    for (sh, per_layer) in &shapes {
        let (rows, k, ldx, xgs, rpg) = (sh.rows(), sh.k, sh.ldx(), sh.xgs(), sh.rpg);
        let bytes = q6_bytes(rows, k);
        let copies: Vec<Q6Dev> = (0..q6_copies(bytes)).map(|_| q6_upload(&g, &q6_planes(&mut rng, rows, k))).collect();
        let x16s = g.alloc(8 * (2 * ldx + 4)).unwrap();
        let dy = g.alloc_zeroed(8 * rows * 4).unwrap();
        let iters = if bytes > 2e8 { 8 } else { 40 };

        // ---- parity: the host's pick at DSX_Q6K_K512 = 1 and 2 against the m8 kernel of the same rows per block
        for mode in 0..4u32 {
            let dx = g.upload(&q6_x(&mut rng, 8, ldx, mode)).unwrap();
            for m in 1..=8usize {
                g.launch(kn.act, (m as u32, 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(x16s.ptr), Arg::I(ldx as i32)]).unwrap();
                let host_bn = q6k_host_bn(rows, rpg, m);
                let ya = g.alloc_zeroed(m * rows * 4).unwrap();
                kn.gemm_x(&g, &copies[0], x16s.ptr, ya.ptr, rows, k, m, ldx, rpg, xgs, host_bn, true).unwrap();
                let want: Vec<f32> = g.download(ya.ptr, m * rows).unwrap();
                for kmode in [1u8, 2] {
                    let (name, bn) = q6k_plan(rows, rpg, k, m, kmode);
                    assert_eq!(bn, host_bn, "{}: DSX_Q6K_K512 keeps the rows per block", sh.name);
                    let is_head = rows >= dsx::gpumodel::Q6K_HEAD_ROWS;
                    // o_b (5120 rows x k 8192, r16): m8_r16 measured faster than k512 in situ (Wave 12B, Wave 15A), so no mode swaps it
                    let keeps_m8 = !is_head && bn == 16 && k >= 8192;
                    let expect_k512 = !keeps_m8 && (is_head || k % 512 == 0 || kmode == 2);
                    assert_eq!(name.contains("k512"), expect_k512, "{} mode {kmode}: {name}", sh.name);
                    assert_eq!(name.ends_with("k512t"), !keeps_m8 && !is_head && k % 512 != 0 && kmode == 2, "{} mode {kmode}: {name}", sh.name);
                    let yb = g.alloc((m * rows + 1024) * 4).unwrap();
                    g.htod(yb.ptr, &vec![sentinel; m * rows + 1024]).unwrap();
                    w.dense(&g, name, &copies[0], x16s.ptr, yb.ptr, rows, k, m, ldx, rpg, xgs, bn).unwrap();
                    let all: Vec<f32> = g.download(yb.ptr, m * rows + 1024).unwrap();
                    assert!(all[m * rows..].iter().all(|v| v.to_bits() == sentinel.to_bits()), "{} {name} m {m}: wrote past its output", sh.name);
                    let bad = all[..m * rows].iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
                    assert_eq!(bad, 0, "{} mode {mode} m {m} {name}: {bad} of {} outputs differ bitwise from the m8 kernel", sh.name, m * rows);
                }
            }
        }

        // ---- speed: the Milestone 11 kernel, the two picks, and the other rows per block of each pick
        let dx = g.upload(&q6_x(&mut rng, 8, ldx, 0)).unwrap();
        let time = |name: &str, bn: usize, b: usize| time_cycled(&g, copies.len(), iters, |c| w.dense(&g, name, &copies[c], x16s.ptr, dy.ptr, rows, k, b, ldx, rpg, xgs, bn));
        for (bi, &b) in bs.iter().enumerate() {
            g.launch(kn.act, (b as u32, 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(x16s.ptr), Arg::I(ldx as i32)]).unwrap();
            let (n0, bn0) = q6k_plan(rows, rpg, k, b, 0);
            let t0 = time(n0, bn0, b);
            let mut cols = Vec::new(); // per DSX_Q6K_K512 = 1, 2: (kernel, time, other rows per block's time)
            for kmode in [1u8, 2] {
                let (n, bn) = q6k_plan(rows, rpg, k, b, kmode);
                if n == n0 {
                    cols.push((n, t0, f64::NAN));
                    continue;
                }
                if kmode == 2 && n == cols[0].0 {
                    cols.push(cols[0]); // the same kernel as at DSX_Q6K_K512 = 1: not timed twice
                    continue;
                }
                let alt = if bn == 32 { 16 } else { 32 };
                let kn_alt = dsx::gpumodel::q6k_dense_k512_kernel(dsx::gpumodel::q6k_kernel_name(b, alt, true), alt, rows, k, kmode);
                let t_alt = match kn_alt {
                    Some(a) if sh.groups == 1 || rpg % alt == 0 => time(a, alt, b),
                    _ => f64::NAN,
                };
                cols.push((n, time(n, bn, b), t_alt));
            }
            let cell = |c: &(&str, f64, f64)| {
                if c.1 == t0 {
                    format!("| {:<16} {:>8} {:>5} {:>6} {:>9}", q6k_short(c.0), "same", "", "", "")
                } else {
                    format!("| {:<16} {:8.1} {:5.0} {:5.2}x {:>9}", q6k_short(c.0), c.1 * 1e3, bytes / c.1 / 1e6, t0 / c.1, if c.2.is_nan() { "n/a".to_string() } else { format!("{:.1}us", c.2 * 1e3) })
                }
            };
            println!("{:16} {b:2} | {:<16} {:8.1} {:5.0} {} {}{}", sh.name, q6k_short(n0), t0 * 1e3, bytes / t0 / 1e6, cell(&cols[0]), cell(&cols[1]), if cols.iter().any(|c| c.1 > t0 * 1.03) { "   <-- slower" } else { "" });
            tot[0][bi] += t0 * per_layer * 43.0;
            tot[1][bi] += cols[0].1 * per_layer * 43.0;
            tot[2][bi] += cols[1].1 * per_layer * 43.0;
        }
    }

    // ---- the pairs (q_a + kv, sh_gate + sh_up): Wave 11B's pair kernel against its k512 form, the activation conversion left out (the same in both)
    for (label, r0, r1, k) in [("q_a + kv (pair)", 1280usize, 512usize, 5120usize), ("sh_gate + sh_up (pair)", 2304, 2304, 5120)] {
        let bytes = q6_bytes(r0, k) + q6_bytes(r1, k);
        let copies: Vec<(Q6Dev, Q6Dev)> = (0..q6_copies(bytes)).map(|_| (q6_upload(&g, &q6_planes(&mut rng, r0, k)), q6_upload(&g, &q6_planes(&mut rng, r1, k)))).collect();
        let dx = g.upload(&q6_x(&mut rng, 8, k, 0)).unwrap();
        let (ya, yb) = (g.alloc_zeroed(8 * r0 * 4).unwrap(), g.alloc_zeroed(8 * r1 * 4).unwrap());
        for (bi, &b) in bs.iter().enumerate() {
            g.launch(kn.act, (b as u32, 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(x16.ptr), Arg::I(k as i32)]).unwrap();
            let old = time_cycled(&g, copies.len(), 40, |c| w.pair(&g, &copies[c].0, &copies[c].1, x16.ptr, ya.ptr, yb.ptr, r0, r1, k, b));
            let new = time_cycled(&g, copies.len(), 40, |c| w.pair_k512(&g, &copies[c].0, &copies[c].1, x16.ptr, ya.ptr, yb.ptr, r0, r1, k, b));
            println!(
                "{:16} {b:2} | {:<16} {:8.1} {:5.0} | {:<16} {:8.1} {:5.0} {:5.2}x{}",
                label,
                "m8_r16_pair",
                old * 1e3,
                bytes / old / 1e6,
                "m8_r16_pair_k512",
                new * 1e3,
                bytes / new / 1e6,
                old / new,
                if new > old * 1.03 { "   <-- slower" } else { "" }
            );
            tot[0][bi] += old * 43.0;
            tot[1][bi] += new * 43.0;
            tot[2][bi] += new * 43.0;
        }
    }
    for (bi, b) in bs.iter().enumerate() {
        println!(
            "dense Q6 GEMMs per decode step at B = {b}: Milestone 11 {:6.2} ms, DSX_Q6K_K512=1 {:6.2} ms (saves {:5.2}, {:.1}%), DSX_Q6K_K512=2 {:6.2} ms (saves {:5.2}, {:.1}%)",
            tot[0][bi],
            tot[1][bi],
            tot[0][bi] - tot[1][bi],
            100.0 * (tot[0][bi] - tot[1][bi]) / tot[0][bi],
            tot[2][bi],
            tot[0][bi] - tot[2][bi],
            100.0 * (tot[0][bi] - tot[2][bi]) / tot[0][bi]
        );
        if *b >= 4 {
            assert!(tot[1][bi] <= tot[0][bi] * 1.02, "at B = {b} the DSX_Q6K_K512=1 step ({:.2} ms) is slower than Milestone 11's ({:.2} ms)", tot[1][bi], tot[0][bi]);
        }
    }
}

// =============================================================================================================
// Wave 7B: the launches the batched decode step merges, and its zero-spill batched attention
// =============================================================================================================

/// `hc_pre_norm_rows` (batch32_kernels.cuh) is `hc_pre` then `rmsnorm` with 1024 threads, bit for bit: every row count the batched step runs,
/// three widths (grid.x = 4 / 5 / 7 blocks per row), and both roundings (attention / FFN pre-norm round, the head's out_norm does not).
#[test]
fn test_hc_pre_norm_rows_bit_identical_to_hc_pre_then_rmsnorm() {
    let (_one_at_a_time, g) = gpu0();
    let (k_pre, k_rms, k_fused) = (g.kernel("hc_pre").unwrap(), g.kernel("rmsnorm").unwrap(), g.kernel("hc_pre_norm_rows").unwrap());
    g.bind();
    let mut rng = Rng(0x07B0_C0DE_5EED_0001);
    let eps = 1e-6f32;
    for &d in &[4096usize, 5120, 7168] {
        for &rows in &[1usize, 3, 4, 8, 17, 32] {
            let h: Vec<f32> = (0..rows * 4 * d).map(|_| rng.unif() * 4.0).collect();
            let mixes: Vec<f32> = (0..rows * 24).map(|_| rng.unif()).collect();
            let w: Vec<f32> = (0..d).map(|_| 0.5 + rng.unif().abs()).collect();
            let (dh, dm, dw) = (g.upload(&h).unwrap(), g.upload(&mixes).unwrap(), g.upload(&w).unwrap());
            for round in [1i32, 0] {
                let want = g.alloc_zeroed(rows * d * 4).unwrap();
                g.launch(k_pre, (rows as u32, 1, 1), 256, 0, &[Arg::P(dh.ptr), Arg::P(dm.ptr), Arg::I(0), Arg::P(want.ptr), Arg::I(d as i32)]).unwrap();
                g.launch(
                    k_rms,
                    (rows as u32, 1, 1),
                    1024,
                    0,
                    &[Arg::P(want.ptr), Arg::P(dw.ptr), Arg::P(want.ptr), Arg::I(d as i32), Arg::I(d as i32), Arg::I(d as i32), Arg::F(eps), Arg::I(round)],
                )
                .unwrap();
                let got = g.alloc_zeroed(rows * d * 4).unwrap();
                g.launch(
                    k_fused,
                    ((d as u32).div_ceil(1024), rows as u32, 1),
                    1024,
                    0,
                    &[Arg::P(dh.ptr), Arg::P(dm.ptr), Arg::P(got.ptr), Arg::P(dw.ptr), Arg::I(d as i32), Arg::F(eps), Arg::I(round)],
                )
                .unwrap();
                g.sync().unwrap();
                let (a, b) = (read_vec::<f32>(&g, want.ptr, rows * d), read_vec::<f32>(&g, got.ptr, rows * d));
                assert!(same_bits(&a, &b), "d {d}, {rows} rows, round {round}: hc_pre_norm_rows differs from hc_pre + rmsnorm");
            }
        }
    }
    println!("hc_pre_norm_rows: bit-identical to hc_pre + rmsnorm for d 4096 / 5120 / 7168, 1..32 rows, both roundings");
}

/// `BatchAttn` of batch32_kernels.cuh, what one stream of a batched step needs of its KV slot for a layer (40 bytes, `AttnDesc` of gpumodel/batch.rs)
#[repr(C)]
#[derive(Clone, Copy)]
struct BatchAttn {
    win: u64,
    comp: u64,
    comp_idx: u64,
    k: i32,
    s: i32,
    pos: i32,
    pad: i32,
}

/// `sparse_attn_tile75_batch` (one launch for 8 streams) writes the split partials of the single-stream `sparse_attn_tile75`, bit for bit, for
/// streams with different compressed rows and split counts (a stream with fewer splits than the grid's z extent must leave its slots alone);
/// then times it with the KV of 16 layers cycled (8 streams x up to 640 rows x 1 KB = 5 MB a layer against a 5.5 MB L2), as the decode step
/// finds it, next to the 8 single-stream launches it replaces. The timing is printed, not asserted: run this test on two builds to A/B a kernel edit.
#[test]
fn test_sparse_attn_tile75_batch_bits_and_speed() {
    let (_one_at_a_time, g) = gpu0();
    let (k_one, k_bat) = (g.kernel("sparse_attn_tile75").unwrap(), g.kernel("sparse_attn_tile75_batch").unwrap());
    g.bind();
    let _ = g.set_smem_carveout(k_one, 100);
    let _ = g.set_smem_carveout(k_bat, 100);
    let (h, hd, w, nb, nl) = (64usize, 512usize, 128usize, 8usize, 16usize);
    let ks = [512usize, 512, 384, 256, 128, 0, 512, 64]; // compressed rows each stream attends (0: an uncompressed layer)
    let ss = [8usize, 8, 8, 6, 4, 2, 8, 3]; // its splits, at most ATTN_SPLITS_MAIN = 8
    let scale = 1.0f32 / (hd as f32).sqrt();
    let part_one_ld = 8 * h * (hd + 2);
    let part_ld = part_one_ld;
    let mut rng = Rng(0x007B_A77E_0000_0042);
    let q: Vec<f32> = (0..nb * h * hd).map(|_| rng.unif() * 3.0).collect();
    let wi: Vec<i32> = (0..nb * 256).map(|i| if i % 256 >= w || i % 19 == 0 { -1 } else { (i % 256) as i32 }).collect();
    let (dq, dwi) = (g.upload(&q).unwrap(), g.upload(&wi).unwrap());
    let (mut keep, mut host_desc, mut descs) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..nl {
        let mut d = Vec::new();
        for s in 0..nb {
            let win: Vec<bf16> = (0..w * hd).map(|_| bf16::from_f32(rng.unif() * 3.0)).collect();
            let comp: Vec<bf16> = (0..ks[s].max(1) * hd).map(|_| bf16::from_f32(rng.unif() * 3.0)).collect();
            let ci: Vec<i32> = (0..ks[s].max(1)).map(|i| if i % 23 == 0 { -1 } else { i as i32 }).collect();
            let (dw, dc, di) = (g.upload(&win).unwrap(), g.upload(&comp).unwrap(), g.upload(&ci).unwrap());
            let on = ks[s] > 0;
            d.push(BatchAttn { win: dw.ptr, comp: if on { dc.ptr } else { 0 }, comp_idx: if on { di.ptr } else { 0 }, k: ks[s] as i32, s: ss[s] as i32, pos: 0, pad: 0 });
            keep.push((dw, dc, di));
        }
        descs.push(g.upload(&d).unwrap());
        host_desc.push(d);
    }
    let part_one = g.alloc_zeroed(nb * part_one_ld * 4).unwrap();
    let part_bat = g.alloc_zeroed(nb * part_ld * 4).unwrap();
    let one = |li: usize| -> anyhow::Result<()> {
        for s in 0..nb {
            let d = &host_desc[li][s];
            g.launch(
                k_one,
                (1, (h / 16) as u32, ss[s] as u32),
                256,
                0,
                &[
                    Arg::P(dq.ptr + (s * h * hd * 4) as u64), Arg::P(d.win), Arg::P(dwi.ptr + (s * 256 * 4) as u64), Arg::I(w as i32),
                    Arg::P(d.comp), Arg::P(d.comp_idx), Arg::I(d.k), Arg::P(part_one.ptr + (s * part_one_ld * 4) as u64), Arg::I(h as i32), Arg::I(hd as i32), Arg::F(scale),
                ],
            )?;
        }
        Ok(())
    };
    let bat = |li: usize| -> anyhow::Result<()> {
        g.launch(
            k_bat,
            (nb as u32, (h / 16) as u32, 8),
            256,
            0,
            &[
                Arg::P(dq.ptr), Arg::P(dwi.ptr), Arg::I(256), Arg::I(w as i32), Arg::P(part_bat.ptr), Arg::I(part_ld as i32), Arg::P(descs[li].ptr),
                Arg::I(h as i32), Arg::I(hd as i32), Arg::F(scale),
            ],
        )
    };
    one(0).unwrap();
    bat(0).unwrap();
    g.sync().unwrap();
    let (a, b) = (read_vec::<f32>(&g, part_one.ptr, nb * part_one_ld), read_vec::<f32>(&g, part_bat.ptr, nb * part_ld));
    for s in 0..nb {
        let r = s * part_one_ld..(s + 1) * part_one_ld;
        assert!(same_bits(&a[r.clone()], &b[r]), "stream {s} (K {}, {} splits): the batched partials differ from the single-stream launch", ks[s], ss[s]);
    }
    // Short cold launches leave a 2080 Ti in its idle P-state and read ~30% low: spin 1.5 s of back-to-back launches first, then the median of 3 rounds
    let t0 = std::time::Instant::now();
    let mut i = 0usize;
    while t0.elapsed().as_secs_f64() < 1.5 {
        for _ in 0..50 {
            i += 1;
            bat(i % nl).unwrap();
        }
        g.sync().unwrap();
    }
    let median = |mut v: [f64; 3]| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[1]
    };
    let (mut i_one, mut i_bat) = (0usize, 0usize);
    let ms_bat = median([0; 3].map(|_| {
        time_ms(&g, 320, || {
            i_bat += 1;
            bat(i_bat % nl)
        })
    }));
    let ms_one = median([0; 3].map(|_| {
        time_ms(&g, 160, || {
            i_one += 1;
            one(i_one % nl)
        })
    }));
    println!("sparse_attn_tile75_batch, 8 streams, K 0..512, KV of {nl} layers cycled: {:.1} us a launch (8 single-stream launches: {:.1} us); x40 layers = {:.2} ms a step", ms_bat * 1e3, ms_one * 1e3, ms_bat * 40.0);
}
