#![cfg(feature = "cuda")]
//! Wave 18E on the device: the Engram `engram_kv` projections on an aux GPU (GPU1) against the main GPU's path, bit
//! for bit, including the mapped-host slot / flag handshake and the chunked prefill cuBLAS path.
//!
//! * `decode_gemv_parity_and_flags`: [`EngramGpu1`]'s decode GEMV for T = 1 (gemv_q8r1), 2, 3, 8 (gemv_q8_imma75) and
//!   9 (two tiles: T = 8 and T = 1, both `multi`) against the main GPU's `gemv_rows_ld_tile` kernels, with the result
//!   returned through the mapped-host slot into a main-GPU buffer: bit-identical. Back-to-back rounds (no host sync
//!   between them) verify the write flag (the main GPU waits for the result) and the read flag (GPU1 waits for the
//!   main GPU's copy out before reusing a slot), on both Engram slots.
//! * `prefill_dequant_parity`: [`EngramGpu1::dequant_raw_to_f16`] (raw Q8_0 blocks from the pinned host copy,
//!   `dequant_f16` type 8 in chunks into the main GPU's `w16`) + the main GPU's `gemm_f16` against `gemm_raw`'s
//!   repacked type 1008 path, bit for bit, on the real Engram kv shape (25600 x 6144), 72 rows.
//!
//! Run on a 2-GPU machine, e.g. the two RTX 2080 Ti of the rig:
//!   cargo test --release -p dsx --features cuda --test gpu_wave18e -- --nocapture --test-threads=1

use dsx::gpu::*;
use dsx::gpumodel::engram_gpu1::{EngramGpu1, GemvSel};
use half::f16;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// raw GGUF Q8_0 blocks `[rows][cols/32][34]` with positive f16 scales
fn random_q8_raw(rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let nb = rows * (cols / 32);
    let mut raw = vec![0u8; nb * 34];
    for b in 0..nb {
        let sc = f16::from_f32(0.004 + 0.03 * ((rng(seed) >> 40) as f32 / (1u64 << 24) as f32)).to_le_bytes();
        raw[b * 34..b * 34 + 2].copy_from_slice(&sc);
        for j in 0..32 {
            raw[b * 34 + 2 + j] = (rng(seed) & 0xff) as u8;
        }
    }
    raw
}

/// the engine's `repack_q8`: int8 `[rows][cols]` + f16 scale bits `[rows][cols/32]`
fn repack_q8(raw: &[u8], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    let nb = cols / 32;
    let mut qs = vec![0u8; rows * cols];
    let mut d = vec![0u8; rows * nb * 2];
    for b in 0..rows * nb {
        let blk = &raw[b * 34..b * 34 + 34];
        d[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
        qs[b * 32..b * 32 + 32].copy_from_slice(&blk[2..]);
    }
    (qs, d)
}

fn bits_eq(a: &[f32], b: &[f32]) -> usize {
    a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
}

fn nrms(a: &[f32], b: &[f32]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num / den.max(1e-30)).sqrt() as f32
}

/// the main GPU's `gemv_rows_ld_tile` for a Q8_0 repacked matrix over `t` rows in MAXT-row tiles (the engine's
/// `gemv_t`), with the default sm_75 switches (`imma_q8`, `q8r1`, `sk1`)
fn gpu0_ref_gemv(g: &Gpu, qs: &Buf, ds: &Buf, rows: usize, cols: usize, x: &[f32], t: usize, actq: &Buf) -> Vec<f32> {
    let dx = g.upload(x).unwrap();
    let y = g.alloc_zeroed(t * rows * 4).unwrap();
    let (kq, ki, kq1, kq4, kq0, ksk, ksk1) = (
        g.kernel("quant_act_q8_75").unwrap(),
        g.kernel("gemv_q8_imma75").unwrap(),
        g.kernel("gemv_q8r1").unwrap(),
        g.kernel("gemv_q8r4").unwrap(),
        g.kernel("gemv_q8r").unwrap(),
        g.kernel("gemv_q8r_sk").unwrap(),
        g.kernel("gemv_q8r_sk1").unwrap(),
    );
    for (t0, tile) in (0..t).step_by(8).map(|t0| (t0, 8usize.min(t - t0))) {
        let xt = dx.ptr + (t0 * cols * 4) as u64;
        let yt = y.ptr + (t0 * rows * 4) as u64;
        let multi = t > 1;
        let imma = multi && rows >= 1024 && cols % 256 == 0 && tile * cols <= 512 * 1024;
        if imma {
            let xq = actq.ptr;
            let xd = actq.ptr + 512 * 1024;
            g.launch(kq, ((cols / 256) as u32, tile as u32, 1), 256, 0, &[Arg::P(xt), Arg::I(cols as i32), Arg::I(cols as i32), Arg::P(xq), Arg::P(xd)]).unwrap();
            g.launch(
                ki,
                ((rows as u32).div_ceil(16), 1, 1),
                128,
                0,
                &[Arg::P(qs.ptr), Arg::P(xq), Arg::P(xd), Arg::P(yt), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(tile as i32), Arg::I(rows as i32), Arg::P(ds.ptr)],
            )
            .unwrap();
        } else {
            let sk = rows < 2048;
            let kn = if sk {
                if !multi { ksk1 } else { ksk }
            } else if !multi {
                kq1
            } else if rows % 16 == 0 {
                kq4
            } else {
                kq0
            };
            let pb = if sk { 1 } else if multi && rows % 16 == 0 { 16 } else { 4 };
            g.launch(
                kn,
                ((rows as u32).div_ceil(pb), 1, 1),
                128,
                0,
                &[Arg::P(qs.ptr), Arg::P(xt), Arg::P(yt), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(tile as i32), Arg::I(cols as i32), Arg::I(rows as i32), Arg::P(ds.ptr)],
            )
            .unwrap();
        }
    }
    g.sync().unwrap();
    let mut v = vec![0f32; t * rows];
    g.dtoh(&mut v, y.ptr).unwrap();
    v
}

#[test]
fn decode_gemv_parity_and_flags() {
    let n = Gpu::count().unwrap();
    if n < 2 {
        println!("skipping gpu_wave18e decode parity: {n} GPUs");
        return;
    }
    let g0 = Gpu::new(0).unwrap();
    let g1 = Gpu::new(1).unwrap();
    if g0.arch != 75 || g1.arch != 75 {
        println!("skipping gpu_wave18e decode parity on sm_{}/sm_{}", g0.arch, g1.arch);
        return;
    }
    let (rows, cols) = (4096usize, 1024usize);
    let mut seed = 0x18e_5eed_0000_0001u64;
    let raw0 = random_q8_raw(rows, cols, &mut seed);
    let raw1 = random_q8_raw(rows, cols, &mut seed);
    let weights = [Some((rows, cols, raw0.as_slice())), Some((rows, cols, raw1.as_slice()))];
    let mut eg = EngramGpu1::new(&g0, &g1, &weights).unwrap();
    assert!(eg.has_layer(0) && eg.has_layer(1));
    let sel = GemvSel { imma_q8: true, imma_q8_t1: false, q8r1: true, q8r4: false, sk1: true, u4: false };
    // main-GPU reference copies of both layers
    let mut refs = vec![];
    for raw in [&raw0, &raw1] {
        let (qs, d) = repack_q8(raw, rows, cols);
        refs.push((g0.upload(&qs).unwrap(), g0.upload(&d).unwrap()));
    }
    let actq = g0.alloc_zeroed(512 * 1024 + 8 * (cols / 256) * 4).unwrap();

    for &(eidx, t) in &[(0usize, 1usize), (0, 2), (0, 3), (0, 8), (0, 9), (1, 8)] {
        let x: Vec<f32> = (0..t * cols).map(|_| rng(&mut seed) as i32 as f32 / 2e9).collect();
        let want = gpu0_ref_gemv(&g0, &refs[eidx].0, &refs[eidx].1, rows, cols, &x, t, &actq);
        assert!(want.iter().any(|&v| v != 0.0), "reference produced only zeros");

        let mut hb = HostBuf::new(t * cols * 4).unwrap();
        hb.as_mut_slice::<f32>()[..t * cols].copy_from_slice(&x);
        let dst = g0.alloc(t * rows * 4).unwrap();
        let seq = eg.enqueue_decode(&g1, eidx, hb.host_ptr() as *const u8, t, &sel).unwrap();
        eg.consume_to_gpu0(&g0, eidx, seq, dst.ptr, t).unwrap();
        g0.sync().unwrap();
        let mut got = vec![0f32; t * rows];
        g0.dtoh(&mut got, dst.ptr).unwrap();
        let d = bits_eq(&want, &got);
        assert_eq!(d, 0, "eidx {eidx} T={t}: GPU1 differs from GPU0 in {d} of {} outputs (nrms {:.2e})", want.len(), nrms(&want, &got));
        println!("decode eidx {eidx} {rows}x{cols} T={t}: GPU1 bit-identical to GPU0 ({} values)", want.len());
    }

    // flags: two rounds queued back to back with no host sync between them (round 2 must not overwrite the slot
    // before the main GPU copied round 1 out, and each round must wait for GPU1's write flag)
    let t = 8usize;
    let mut xs = vec![];
    let mut want = vec![];
    for _ in 0..2 {
        let x: Vec<f32> = (0..t * cols).map(|_| rng(&mut seed) as i32 as f32 / 2e9).collect();
        want.push(gpu0_ref_gemv(&g0, &refs[0].0, &refs[0].1, rows, cols, &x, t, &actq));
        xs.push(x);
    }
    let mut h0 = HostBuf::new(t * cols * 4).unwrap();
    let mut h1 = HostBuf::new(t * cols * 4).unwrap();
    h0.as_mut_slice::<f32>()[..t * cols].copy_from_slice(&xs[0]);
    h1.as_mut_slice::<f32>()[..t * cols].copy_from_slice(&xs[1]);
    let d0 = g0.alloc(t * rows * 4).unwrap();
    let d1 = g0.alloc(t * rows * 4).unwrap();
    let s0 = eg.enqueue_decode(&g1, 0, h0.host_ptr() as *const u8, t, &sel).unwrap();
    eg.consume_to_gpu0(&g0, 0, s0, d0.ptr, t).unwrap();
    // queued while the main GPU may still be waiting on round 0: GPU1 waits on the read flag of round 0
    let s1 = eg.enqueue_decode(&g1, 0, h1.host_ptr() as *const u8, t, &sel).unwrap();
    eg.consume_to_gpu0(&g0, 0, s1, d1.ptr, t).unwrap();
    g0.sync().unwrap();
    let mut got0 = vec![0f32; t * rows];
    let mut got1 = vec![0f32; t * rows];
    g0.dtoh(&mut got0, d0.ptr).unwrap();
    g0.dtoh(&mut got1, d1.ptr).unwrap();
    assert_eq!(bits_eq(&want[0], &got0), 0, "back-to-back round 0 differs");
    assert_eq!(bits_eq(&want[1], &got1), 0, "back-to-back round 1 differs");
    println!("slot flags: two back-to-back rounds on one slot bit-identical (write and read flags ordered)");
}

/// the main GPU's `gemm_raw` for a repacked Q8_0 Engram projection: to_f16(x), whole-matrix dequant_f16(1008) into
/// f16 `w16`, then cuBLAS `gemm_f16` with the matrix's full row count
fn gpu0_ref_prefill(g: &Gpu, raw: &[u8], rows: usize, cols: usize, x: &[f32], tn: usize) -> Vec<f32> {
    let (qs, d) = repack_q8(raw, rows, cols);
    let (dqs, dd) = (g.upload(&qs).unwrap(), g.upload(&d).unwrap());
    let dx = g.upload(x).unwrap();
    let act16 = g.alloc(tn * cols * 2).unwrap();
    let w16 = g.alloc(rows * cols * 2).unwrap();
    let y = g.alloc(tn * rows * 4).unwrap();
    let nx = tn * cols;
    let to16 = g.kernel("to_f16").unwrap();
    let dq = g.kernel("dequant_f16").unwrap();
    g.launch(to16, ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(act16.ptr), Arg::I(nx as i32)]).unwrap();
    g.launch(dq, ((cols as u32).div_ceil(256), rows as u32, 1), 256, 0, &[Arg::I(1008), Arg::P(dqs.ptr), Arg::P(dd.ptr), Arg::P(w16.ptr), Arg::I(rows as i32), Arg::I(cols as i32)]).unwrap();
    g.gemm_f16(act16.ptr, w16.ptr, y.ptr, tn, cols, rows, rows).unwrap();
    g.sync().unwrap();
    let mut v = vec![0f32; tn * rows];
    g.dtoh(&mut v, y.ptr).unwrap();
    v
}

/// The main GPU's prefill path for weights kept on GPU1: [`EngramGpu1::dequant_raw_to_f16`] (raw Q8_0 blocks from the
/// pinned host copy, `dequant_f16` type 8 in chunks) into `w16`, then the same `gemm_f16` call as `gpu0_ref_prefill`.
/// Bit-identical on the real Engram kv shape (25600 x 6144) and 72 rows.
#[test]
fn prefill_dequant_parity() {
    let n = Gpu::count().unwrap();
    if n < 2 {
        println!("skipping gpu_wave18e prefill parity: {n} GPUs");
        return;
    }
    let g0 = Gpu::new(0).unwrap();
    let g1 = Gpu::new(1).unwrap();
    if g0.arch != 75 || g1.arch != 75 {
        println!("skipping gpu_wave18e prefill parity on sm_{}/sm_{}", g0.arch, g1.arch);
        return;
    }
    let (rows, cols, tn) = (25600usize, 6144usize, 72usize);
    let mut seed = 0x18e_5eed_0000_0002u64;
    let raw = random_q8_raw(rows, cols, &mut seed);
    let x: Vec<f32> = (0..tn * cols).map(|_| rng(&mut seed) as i32 as f32 / 2e9).collect();
    let want = gpu0_ref_prefill(&g0, &raw, rows, cols, &x, tn);
    assert!(want.iter().any(|&v| v != 0.0), "reference produced only zeros");
    let eg = EngramGpu1::new(&g0, &g1, &[Some((rows, cols, raw.as_slice()))]).unwrap();
    let dx = g0.upload(&x).unwrap();
    let act16 = g0.alloc(tn * cols * 2).unwrap();
    let w16 = g0.alloc(rows * cols * 2).unwrap();
    let y = g0.alloc_zeroed(tn * rows * 4).unwrap();
    let nx = tn * cols;
    let to16 = g0.kernel("to_f16").unwrap();
    let dq = g0.kernel("dequant_f16").unwrap();
    let t0 = std::time::Instant::now();
    g0.launch(to16, ((nx as u32).div_ceil(256), 1, 1), 256, 0, &[Arg::P(dx.ptr), Arg::P(act16.ptr), Arg::I(nx as i32)]).unwrap();
    eg.dequant_raw_to_f16(&g0, dq, 0, w16.ptr, rows, cols).unwrap();
    g0.gemm_f16(act16.ptr, w16.ptr, y.ptr, tn, cols, rows, rows).unwrap();
    g0.sync().unwrap();
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let mut got = vec![0f32; tn * rows];
    g0.dtoh(&mut got, y.ptr).unwrap();
    let d = bits_eq(&want, &got);
    println!("prefill {rows}x{cols} tn={tn} (GPU0 raw type 8 dequant + gemm_f16): {ms:.2} ms, {d} of {} outputs differ (nrms {:.2e})", want.len(), nrms(&want, &got));
    assert_eq!(d, 0, "raw type 8 dequant + gemm_f16 differs from the repacked type 1008 reference in {d} of {} outputs (nrms {:.2e})", want.len(), nrms(&want, &got));
}
