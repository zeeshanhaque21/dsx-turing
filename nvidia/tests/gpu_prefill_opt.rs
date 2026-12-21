#![cfg(feature = "cuda")]
//! Wave 13P prefill: `DSX_PREFILL_OPT` (default on) against the prefill before it, on the rig.
//!
//! What it changes (`PrefillBufs::opt`, prefill.rs): the CPU's share of a layer's experts is balanced against every link that streams
//! (not the main GPU's alone) and charged the R2 kernel's cost; the CPU job holds each expert's tokens in one window, so the CPU reads an
//! expert once and not once per 16-row window its tokens fell in; and each GPU's first streamed experts start copying as soon as the
//! split is known, ahead of the CPU job's x download and the shared expert. No kernel changed: `iq1s_gemm_hmma75_*` was audited (SASS: the
//! codebook is read with LDS, 0 spills) and left as it is. The planner's unit tests run without a GPU (`opt_tests` in prefill.rs,
//! `nvidia/tools/prefill_opt_host.sh`).
//!
//! DSX_TEST_ARENA_GB=<GB of pinned host RAM for the experts no GPU holds, the server's `arena`; default 0>: WITHOUT IT THE COPY KICK AND THE
//! R2 COST CURVE DO NOTHING (the kick copies only from the arena's pinned memory, and the R2 shadow is built from the arena), so a run
//! without it measures the CPU share and the windows alone. Every test that loads the model prints whether the arena and the R2 shadow are active.
//!
//! Tests (the first two need a model: DSX_TEST_GGUF=<model.gguf>, DSX_TEST_ENGRAM=<dir> for the Engram tables; without it they return
//! at once; the model is loaded once per test, so run them one at a time, as the two would not fit the GPUs together):
//! - `prefill_opt_parity`: one 256-token prompt prefilled with the switch off, off again (the run-to-run floor) and on. With
//!   `DSX_PREFILL_CPU=0` (no CPU share: only the copy kick differs) the logits must be bit for bit the same; otherwise the CPU sums
//!   different experts in a different order, so they agree to rounding, which a 1.5-bit model's hard top-k routing amplifies: the bound is
//!   the packed-prefill test's (nrms < 0.8, an unrelated vector scores 1.0 or more), and the nrms against the floor is printed.
//! - `prefill_opt_probe` (`#[ignore]`: `-- --ignored --nocapture`, alone): old against new at N = DSX_PROBE_NS (default 32,256,512,1024,4096)
//!   tokens in one sequence and as 8 x 32 packed, legs counterbalanced off / on / on / off after a warm-up each: wall ms, tok/s and the
//!   logits' nrms between the two. `DSX_PROF=1` adds the MoE's time per section in ms (its `wait CPU experts` is the time the GPUs waited
//!   for the CPU: a share that is too big shows there, and a ring line per pass counts the copies the kick queued); `DSX_PRE_CPU_LOG=1`
//!   prints each layer's share and the planner's estimate of both sides with the switch on (stderr; the links' GB/s is its last field).
//!   Sweep the planner with `DSX_PRE_CPU_US_R2` (default 150 with Wave 14P's `DSX_PREFILL_OPT2` on, 250 with it off) and
//!   `DSX_PREFILL_CPU_MAX_N` (default 4096 with `DSX_PREFILL_OPT` and `DSX_PREFILL_OPT2` on, 1024 with `DSX_PREFILL_OPT2=0`, 512 with
//!   the planner off) in separate runs: the env values are read once per process (the cap's default follows `PrefillBufs::opt()` on
//!   every call, so the in-process off legs keep 512). Wave 14P's overlap (`DSX_PREFILL_OPT2=0` turns it off, with the Wave 13P
//!   defaults above) queues the shared expert and the aux x shipment before the host-side planning, downloads the CPU job's x on the
//!   par stream into pinned memory and uploads the embeddings and per-chunk tables from pinned memory; `DSX_PREFILL_OPT=0` turns it off too.
//! - `iq1s_gemm_hmma75_probe` (`#[ignore]`, sm_75, no model): the fused IQ1_S GEMM on its own at the token counts of a prefill expert
//!   (16 .. 256), gate / up 2304 x 5120 and down 5120 x 2304: us, TFLOPS and GB/s of weights, against `dequant_f16_iq8` + cuBLAS, and
//!   that two runs agree bit for bit.
//!
//! Run: DSX_TEST_GGUF=<model.gguf> cargo test --release -p dsx --features cuda --test gpu_prefill_opt -- --nocapture
use dsx::gpu::*;
use dsx::gpumodel::{GpuModel, KvSlot, PackedSeq, Placement, PrefillBufs};
use dsx::model::Model;
use half::f16;
use std::path::PathBuf;
use std::time::Instant;

fn nrms(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt()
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

fn load() -> Option<Model> {
    let gguf = PathBuf::from(std::env::var_os("DSX_TEST_GGUF")?);
    let engram = std::env::var_os("DSX_TEST_ENGRAM").map(PathBuf::from);
    Some(Model::load(&gguf, engram.as_deref(), None).expect("DSX_TEST_GGUF does not load"))
}

/// DSX_TEST_ARENA_GB: the pinned host arena the server streams experts from (0: none, so no kick and no R2 shadow)
fn arena_gb() -> f64 {
    std::env::var("DSX_TEST_ARENA_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0)
}

/// the placement `bench-batch` and the batch engine use, with room for `slots` KV slots of `ctx` tokens and prefill chunks of `chunk`
fn make_gm(m: &Model, slots: usize, ctx: usize, chunk: usize) -> anyhow::Result<(GpuModel<'_>, Vec<KvSlot>)> {
    let slot_bytes = KvSlot::estimate_bytes(m, ctx);
    let extra_gb = ((slots * slot_bytes + dsx::gpumodel::BatchScratch::reserve_bytes(m, slots)) as f64) / 1e9;
    let (gpu0_gb, aux_gb) = dsx::gpumodel::batch_headroom(-0.85, -0.45)?;
    let gpu0_gb = if gpu0_gb < 0.0 { gpu0_gb - extra_gb } else { (gpu0_gb - extra_gb).max(0.0) };
    let pl = Placement { gpu0_gb, aux_gb, arena_gb: arena_gb(), prefill_chunk: chunk, rank: None, batch_decode: true };
    let gm = GpuModel::with_placement(m, -1, ctx, pl)?;
    let shadow = dsx::cpu::iq1s_shadow::active().is_some() && dsx::cpu::qdot::iq1s_kernel_is_auto();
    eprintln!(
        "gpu_prefill_opt: arena requested {:.0} GB, R2 shadow {}{}",
        arena_gb(),
        if shadow { "in use" } else { "NOT in use (none built, or an IQ1_S kernel is pinned)" },
        if arena_gb() > 0.0 { "" } else { " (no arena: the copy kick and the R2 cost curve are inert, set DSX_TEST_ARENA_GB)" }
    );
    let kv = (0..slots).map(|_| KvSlot::new(&gm, ctx)).collect::<anyhow::Result<Vec<_>>>()?;
    Ok((gm, kv))
}

/// `slot` back to position 0 with its window rings cleared, so every leg starts from the same state
fn clear(gm: &GpuModel<'_>, slot: &mut KvSlot) {
    slot.reset();
    for l in &slot.layers {
        gm.g.memset(l.window.ptr, l.window.bytes).expect("clear a window ring");
    }
}

/// one sequence of `tokens` prefilled in one chunk: (wall ms, the last token's logits)
fn run_single(gm: &mut GpuModel<'_>, slot: &mut KvSlot, tokens: &[u32], opt: bool) -> (f64, Vec<f32>) {
    PrefillBufs::set_opt(opt);
    clear(gm, slot);
    let t0 = Instant::now();
    let logits = gm.prefill_slot_chunk(slot, tokens, true).expect("prefill").expect("a prompt's last chunk returns logits");
    (t0.elapsed().as_secs_f64() * 1e3, logits)
}

/// the MoE sections DSX_PROF timed since the last call, in ms (empty without DSX_PROF)
fn moe_prof(gm: &mut GpuModel<'_>) -> String {
    let Some(p) = gm.prof.as_mut() else {
        return String::new();
    };
    let s = p.iter().filter(|(k, _)| k.starts_with("prefill moe")).map(|(k, v)| format!("{k} {:.0} ms", v * 1e3)).collect::<Vec<_>>().join(", ");
    p.clear();
    s
}

/// 8 sequences of 32 tokens in one packed pass (the burst a `--parallel 8` server prefills): (wall ms, every sequence's logits)
fn run_packed(gm: &mut GpuModel<'_>, kv: &mut [KvSlot], prompts: &[Vec<u32>], opt: bool) -> (f64, Vec<Vec<f32>>) {
    PrefillBufs::set_opt(opt);
    for s in kv.iter_mut() {
        clear(gm, s);
    }
    let seqs: Vec<PackedSeq<'_>> = prompts.iter().enumerate().map(|(i, t)| PackedSeq { slot: i, tokens: t, last: true }).collect();
    let t0 = Instant::now();
    let out = gm.prefill_packed(kv, &seqs).expect("packed prefill");
    (t0.elapsed().as_secs_f64() * 1e3, out.into_iter().map(|o| o.expect("every sequence ends its prompt")).collect())
}

#[test]
fn prefill_opt_parity() {
    let Some(m) = load() else {
        eprintln!("gpu_prefill_opt: DSX_TEST_GGUF not set, skipped");
        return;
    };
    let tokens = prompt(0, 256, m.cfg.vocab);
    let (mut gm, mut kv) = make_gm(&m, 1, 512, 256).expect("engine setup");
    let kick_only = std::env::var("DSX_PREFILL_CPU").is_ok_and(|v| v == "0");
    assert!(
        !kick_only || arena_gb() > 0.0,
        "DSX_PREFILL_CPU=0 checks the copy kick, which copies only from the arena: set DSX_TEST_ARENA_GB, or the two runs are one code path"
    );
    run_single(&mut gm, &mut kv[0], &tokens, false);
    let (_, base) = run_single(&mut gm, &mut kv[0], &tokens, false);
    let (_, again) = run_single(&mut gm, &mut kv[0], &tokens, false);
    let (_, opt) = run_single(&mut gm, &mut kv[0], &tokens, true);
    PrefillBufs::set_opt(true);
    let (floor, d) = (nrms(&again, &base), nrms(&opt, &base));
    eprintln!(
        "prefill_opt_parity: 256 tokens, DSX_PREFILL_CPU {}: off against off nrms {floor:.2e}, on against off {d:.2e}",
        if kick_only { "0" } else { "default" }
    );
    if kick_only {
        // no CPU share: the kick only moves a copy earlier in the same stream order, so nothing may differ
        assert!(
            base.iter().zip(&opt).all(|(a, b)| a.to_bits() == b.to_bits()),
            "DSX_PREFILL_CPU=0: the logits differ with the switch on (nrms {d:.3e}; the off run's own floor {floor:.3e})"
        );
    } else {
        assert!(d < 0.8, "on and off logits are unrelated: nrms {d:.4}");
    }
}

#[test]
#[ignore]
fn prefill_opt_probe() {
    let Some(m) = load() else {
        eprintln!("gpu_prefill_opt: DSX_TEST_GGUF not set, skipped");
        return;
    };
    let ns: Vec<usize> =
        std::env::var("DSX_PROBE_NS").unwrap_or_else(|_| "32,256,512,1024,4096".into()).split(',').filter_map(|v| v.trim().parse().ok()).collect();
    let nmax = ns.iter().copied().max().expect("DSX_PROBE_NS names no size").max(256);
    let (mut gm, mut kv) = make_gm(&m, 8, nmax + 128, nmax).expect("engine setup");
    let vocab = m.cfg.vocab;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    eprintln!("{:>16} | {:>8} {:>8} | {:>8} {:>8} | {:>6} | nrms on / off", "case", "off ms", "tok/s", "on ms", "tok/s", "on/off");
    for &n in &ns {
        let tokens = prompt(n as u64, n, vocab);
        run_single(&mut gm, &mut kv[0], &tokens, true);
        run_single(&mut gm, &mut kv[0], &tokens, false);
        let (mut legs, mut logits, mut prof) = ([vec![], vec![]], [vec![], vec![]], [String::new(), String::new()]);
        for opt in [false, true, true, false] {
            if let Some(p) = gm.prof.as_mut() {
                p.clear();
            }
            let (ms, l) = run_single(&mut gm, &mut kv[0], &tokens, opt);
            legs[opt as usize].push(ms);
            logits[opt as usize] = l;
            prof[opt as usize] = moe_prof(&mut gm);
        }
        let (off, on) = (mean(&legs[0]), mean(&legs[1]));
        eprintln!(
            "{:>16} | {off:>8.0} {:>8.0} | {on:>8.0} {:>8.0} | {:>6.2} | {:.2e}   legs off {:.0?} on {:.0?}",
            format!("{n} x 1 seq"),
            n as f64 / off * 1e3,
            n as f64 / on * 1e3,
            on / off,
            nrms(&logits[1], &logits[0]),
            legs[0],
            legs[1]
        );
        if !prof[0].is_empty() {
            eprintln!("{:>16}   off: {}\n{:>16}   on:  {}", "", prof[0], "", prof[1]);
        }
    }
    let prompts: Vec<Vec<u32>> = (0..8).map(|i| prompt(100 + i as u64, 32, vocab)).collect();
    run_packed(&mut gm, &mut kv, &prompts, true);
    run_packed(&mut gm, &mut kv, &prompts, false);
    let (mut legs, mut logits) = ([vec![], vec![]], [vec![], vec![]]);
    for opt in [false, true, true, false] {
        let (ms, l) = run_packed(&mut gm, &mut kv, &prompts, opt);
        legs[opt as usize].push(ms);
        logits[opt as usize] = l;
    }
    PrefillBufs::set_opt(true);
    let (off, on) = (mean(&legs[0]), mean(&legs[1]));
    let d = logits[1].iter().zip(&logits[0]).map(|(a, b)| nrms(a, b)).fold(0f64, f64::max);
    eprintln!(
        "{:>16} | {off:>8.0} {:>8.0} | {on:>8.0} {:>8.0} | {:>6.2} | {d:.2e}   legs off {:.0?} on {:.0?}",
        "8 x 32 packed",
        256.0 / off * 1e3,
        256.0 / on * 1e3,
        on / off,
        legs[0],
        legs[1]
    );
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

/// random IQ1_S matrix as GGUF blocks (50 B per 256 weights: f16 d, qs[32], qh u16[8]); every bit pattern of qs / qh is a valid code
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
#[ignore]
fn iq1s_gemm_hmma75_probe() {
    let g = Gpu::new(0).unwrap();
    if g.arch != 75 {
        eprintln!("skipping iq1s_gemm_hmma75_probe on sm_{}", g.arch);
        return;
    }
    // the kernels as the host loads them (prefill.rs load_optional_kernels): with the 64 KB shared-memory carve-out
    let tiles = [("iq1s_gemm_hmma75_t16", 32usize, 16usize), ("iq1s_gemm_hmma75_t32", 64, 32), ("iq1s_gemm_hmma75_t64", 64, 64)];
    let kern: Vec<Kernel> = tiles
        .iter()
        .map(|t| {
            let k = g.kernel(t.0).unwrap();
            g.bind();
            let _ = g.set_smem_carveout(k, 100);
            k
        })
        .collect();
    let dq = g.kernel("dequant_f16_iq8").unwrap();
    let mut rng = Rng(0x1F2E_3D4C_5B6A_7988);
    eprintln!("{:>5} {:>10} | {:>9} {:>7} {:>6} | {:>12} | {:>7}", "m", "shape", "fused us", "TFLOPS", "GB/s", "dq+cuBLAS us", "fused x");
    for &(n, k) in &[(2304usize, 5120usize), (5120, 2304)] {
        let raw = gen_iq1s(&mut rng, n, k);
        // 16 copies of the weights in rotation: every call reads them cold from DRAM, as an expert streamed in does
        let bufs: Vec<Buf> = (0..16).map(|_| g.upload(&raw).unwrap()).collect();
        let w16 = g.alloc_zeroed(n * k * 2).unwrap();
        for &m in &[16usize, 32, 64, 128, 256] {
            let x: Vec<f16> = (0..m * k).map(|_| f16::from_f32(rng.unif() * 2.0)).collect();
            let dx = g.upload(&x).unwrap();
            let dy = g.alloc_zeroed(m * n * 4).unwrap();
            let t = if m <= 16 {
                0
            } else if m <= 64 {
                1
            } else {
                2
            };
            let launch = |w: u64, y: u64| {
                g.launch(
                    kern[t],
                    (n.div_ceil(tiles[t].1) as u32, m.div_ceil(tiles[t].2) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(w),
                        Arg::I(19),
                        Arg::P(dx.ptr),
                        Arg::I(k as i32),
                        Arg::P(y),
                        Arg::I(m as i32),
                        Arg::I(n as i32),
                        Arg::I(k as i32),
                        Arg::I(n as i32),
                    ],
                )
            };
            // two runs, the same bits: the K-split partial sums are added in a fixed order
            let dy2 = g.alloc_zeroed(m * n * 4).unwrap();
            launch(bufs[0].ptr, dy.ptr).unwrap();
            launch(bufs[0].ptr, dy2.ptr).unwrap();
            g.sync().unwrap();
            let (mut a, mut b) = (vec![0f32; m * n], vec![0f32; m * n]);
            g.dtoh(&mut a, dy.ptr).unwrap();
            g.dtoh(&mut b, dy2.ptr).unwrap();
            assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "m={m} {n}x{k}: two runs differ");
            let mut i = 0usize;
            let fused = time_ms(&g, 30, || {
                i += 1;
                launch(bufs[i % 16].ptr, dy.ptr)
            });
            let base = time_ms(&g, 30, || {
                i += 1;
                g.launch(
                    dq,
                    ((k / 8).div_ceil(256) as u32, n as u32, 1),
                    256,
                    0,
                    &[Arg::I(19), Arg::P(bufs[i % 16].ptr), Arg::P(0), Arg::P(w16.ptr), Arg::I(n as i32), Arg::I(k as i32)],
                )?;
                g.gemm_f16(dx.ptr, w16.ptr, dy.ptr, m, k, n, n)
            });
            eprintln!(
                "{m:>5} {:>10} | {:>9.1} {:>7.1} {:>6.0} | {:>12.1} | {:>7.2}",
                format!("{n}x{k}"),
                fused * 1e3,
                2.0 * m as f64 * n as f64 * k as f64 / fused / 1e9,
                raw.len() as f64 / fused / 1e6,
                base * 1e3,
                base / fused
            );
        }
    }
}
