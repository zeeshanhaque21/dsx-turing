//! Two-GPU mapped-host all-reduce latency + pinned H2D probe (Gate 1 for Dense-TP2 on 2x 2080 Ti).
//!
//! Measures 40 chained bidirectional hops across GPU 0 and GPU 1 using cuStreamWaitValue32 / cuStreamWriteValue32
//! over pinned mapped host memory at t=1 (10 KiB bf16) and t=8 (80 KiB bf16), reporting p50/p95 per-hop latency
//! and the GO/NO-GO verdict against the 100 us Dense-TP2 break-even gate.
use anyhow::{Result, ensure};
use dsx::gpu::{Gpu, HostBuf};
use std::time::Instant;

fn bench_hops(g0: &Gpu, g1: &Gpu, payload_bytes: usize, hops: usize, rounds: usize) -> Result<(f64, f64)> {
    let stride = payload_bytes.max(64).next_multiple_of(256);
    let total = stride * 2 + 256;
    let host = HostBuf::new(total)?;
    let d0_buf = g0.alloc(payload_bytes.max(64))?;
    let d1_buf = g1.alloc(payload_bytes.max(64))?;
    let d0_recv = g0.alloc(payload_bytes.max(64))?;
    let d1_recv = g1.alloc(payload_bytes.max(64))?;

    let h0_ptr = host.host_ptr();
    let h1_ptr = unsafe { host.host_ptr().add(stride) };
    let flag0_off = (stride * 2) as u64;
    let flag1_off = (stride * 2 + 64) as u64;

    // Device pointers into mapped host memory in each GPU's own context.
    let d0_base = host.dev_ptr(g0)?;
    let d1_base = host.dev_ptr(g1)?;
    let (f0_g0, f1_g0) = (d0_base + flag0_off, d0_base + flag1_off);
    let (f0_g1, f1_g1) = (d1_base + flag0_off, d1_base + flag1_off);

    let mut per_hop_us = Vec::with_capacity(rounds);
    let mut seq = 0u32;

    for r in 0..(rounds + 5) {
        let t0 = Instant::now();
        for _ in 0..hops {
            seq += 1;
            g0.bind();
            g0.dtoh_ptr(h0_ptr, d0_buf.ptr, payload_bytes)?;
            g0.write_value(f0_g0, seq)?;

            g1.bind();
            g1.dtoh_ptr(h1_ptr, d1_buf.ptr, payload_bytes)?;
            g1.write_value(f1_g1, seq)?;

            g0.bind();
            g0.wait_value(f1_g0, seq)?;
            g0.htod_ptr(d0_recv.ptr, h1_ptr as *const u8, payload_bytes)?;

            g1.bind();
            g1.wait_value(f0_g1, seq)?;
            g1.htod_ptr(d1_recv.ptr, h0_ptr as *const u8, payload_bytes)?;
        }
        g0.sync()?;
        g1.sync()?;
        let dt = t0.elapsed().as_secs_f64() * 1e6 / (hops as f64);
        if r >= 5 {
            per_hop_us.push(dt);
        }
    }
    per_hop_us.sort_by(|a, b| a.total_cmp(b));
    let p50 = per_hop_us[per_hop_us.len() / 2];
    let p95 = per_hop_us[(per_hop_us.len() * 95 / 100).min(per_hop_us.len() - 1)];
    Ok((p50, p95))
}

fn main() -> Result<()> {
    let n = Gpu::count()?;
    ensure!(n >= 2, "need at least 2 CUDA GPUs (found {n})");
    let g0 = Gpu::new(0)?;
    let g1 = Gpu::new(1)?;
    println!("GPU0: {} (sm_{}, {} SMs, smem_optin {} B)", g0.name, g0.arch, g0.sms, g0.smem_optin);
    println!("GPU1: {} (sm_{}, {} SMs, smem_optin {} B)", g1.name, g1.arch, g1.sms, g1.smem_optin);

    let stage = HostBuf::new(64 << 20)?;
    let bw0 = g0.h2d_gbs(&stage)?;
    let bw1 = g1.h2d_gbs(&stage)?;
    println!("Pinned H2D (64 MiB): GPU0 = {bw0:.2} GB/s, GPU1 = {bw1:.2} GB/s");

    let (p50_0, p95_0) = bench_hops(&g0, &g1, 64, 40, 30)?;
    let (p50_1, p95_1) = bench_hops(&g0, &g1, 10 * 1024, 40, 30)?;
    let (p50_8, p95_8) = bench_hops(&g0, &g1, 80 * 1024, 40, 30)?;
    println!("Mapped-host symmetric all-reduce (40 chained hops):");
    println!("  64 B   (flag floor): p50 = {p50_0:6.1} us, p95 = {p95_0:6.1} us");
    println!("  10 KiB (t=1, bf16):  p50 = {p50_1:6.1} us, p95 = {p95_1:6.1} us  (40 layers = {:.2} ms)", p50_1 * 40.0 / 1000.0);
    println!("  80 KiB (t=8, bf16):  p50 = {p50_8:6.1} us, p95 = {p95_8:6.1} us  (40 layers = {:.2} ms)", p50_8 * 40.0 / 1000.0);
    if p50_1 < 100.0 {
        println!("VERDICT: GO for Hybrid Dense-TP2 + Expert-EP2 (p50 {p50_1:.1} us < 100 us gate; projected ~{:.1} ms/tok saving)", (144.0 - p50_1) * 40.0 / 1000.0);
    } else {
        println!("VERDICT: NO-GO for Dense-TP2 (p50 {p50_1:.1} us >= 100 us gate); stay on Whole-Expert Dual-x16");
    }
    Ok(())
}
