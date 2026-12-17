//! GPU-unlock check: times a cuBLAS CUBLAS_COMPUTE_32F GEMM (FP16 inputs, FP32 accumulate, 4096 x 4096 x 4096) on every GPU.
//!
//! GeForce Turing runs FP16 tensor cores with FP32 accumulate at half rate (about 54 TFLOPS peak on a 2080 Ti); an unlocked
//! card reaches the full rate (about 108 TFLOPS peak). The verdict compares the median rate per SM against thresholds placed
//! between the two regimes, with an INCONCLUSIVE band between them (cool the card, check clocks and power limit, rerun).
//! The thresholds are calibrated for Turing (sm_75); other archs print the measured rate only.
//! Exit status 2 when any sm_75 GPU is LOCKED.
use anyhow::{Result, ensure};
use dsx::gpu::Gpu;
use half::f16;

const N: usize = 4096;
const WARMUP: usize = 10;
const BATCHES: usize = 5;
const ITERS: usize = 20; // GEMMs per timed batch
/// TFLOPS per SM: at or below = LOCKED (half rate), at or above = UNLOCKED. 2080 Ti: 0.85 -> 57.8, 0.95 -> 64.6 TFLOPS.
const LOCKED_MAX: f64 = 0.85;
const UNLOCKED_MIN: f64 = 0.95;

/// deterministic pseudo-random fp16 values in [-0.5, 0.5), period 4093 (prime) so no two rows repeat
fn pattern(seed: u32) -> Vec<u16> {
    let mut s = seed;
    let pat: Vec<u16> = (0..4093)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            f16::from_f32((s >> 8) as f32 / 16_777_216.0 - 0.5).to_bits()
        })
        .collect();
    (0..N * N).map(|i| pat[i % 4093]).collect()
}

fn main() -> Result<()> {
    let n_gpu = Gpu::count()?;
    ensure!(n_gpu > 0, "no CUDA GPU found");
    let (hx, hw) = (pattern(0x2545_F491), pattern(0x9E37_79B9));
    let flops = 2.0 * (N as f64).powi(3);
    let mut any_locked = false;
    for i in 0..n_gpu {
        let g = Gpu::new(i)?;
        let (x, w, y) = (g.upload(&hx)?, g.upload(&hw)?, g.alloc(N * N * 4)?);
        g.sync()?;
        let (e0, e1) = (g.timed_event()?, g.timed_event()?);
        for _ in 0..WARMUP {
            g.gemm_f16(x.ptr, w.ptr, y.ptr, N, N, N, N)?;
        }
        g.sync()?;
        let mut rates = Vec::with_capacity(BATCHES);
        for _ in 0..BATCHES {
            g.record(e0, false)?;
            for _ in 0..ITERS {
                g.gemm_f16(x.ptr, w.ptr, y.ptr, N, N, N, N)?;
            }
            g.record(e1, false)?;
            g.sync()?;
            let ms = g.elapsed_ms(e0, e1)? as f64;
            rates.push(flops * ITERS as f64 / (ms * 1e-3) / 1e12);
        }
        rates.sort_by(|a, b| a.total_cmp(b));
        let (median, best) = (rates[BATCHES / 2], rates[BATCHES - 1]);
        let per_sm = median / g.sms as f64;
        let list: Vec<String> = rates.iter().map(|r| format!("{r:.1}")).collect();
        print!("GPU{i} {} (sm_{}, {} SMs): FP16->FP32 {N}^3 median {median:.1} TFLOPS (best {best:.1}; batches {}), {per_sm:.2} TFLOPS/SM", g.name, g.arch, g.sms, list.join(" "));
        if g.arch != 75 {
            println!(" -> no verdict (thresholds are for sm_75)");
            continue;
        }
        let verdict = if per_sm >= UNLOCKED_MIN {
            "UNLOCKED (full-rate FP32 accumulate)"
        } else if per_sm <= LOCKED_MAX {
            any_locked = true;
            "LOCKED (half-rate FP32 accumulate: run the gpu-unlock tool, then rerun this probe)"
        } else {
            "INCONCLUSIVE (between half and full rate: check clocks, temperature and power limit, rerun)"
        };
        println!(" -> {verdict}");
    }
    println!("locked <= {LOCKED_MAX} TFLOPS/SM, unlocked >= {UNLOCKED_MIN} TFLOPS/SM (2080 Ti, 68 SMs: {:.1} / {:.1} TFLOPS)", LOCKED_MAX * 68.0, UNLOCKED_MIN * 68.0);
    if any_locked {
        std::process::exit(2);
    }
    Ok(())
}
