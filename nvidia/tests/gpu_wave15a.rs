#![cfg(feature = "cuda")]
//! Wave 15A: the aux exchange without copies (mapped host `x`, `sel`, `wts` read by the GPU1 MoE kernels; `out` written straight
//! into the exchange's aux slot behind a system fence) and `publish_route`'s `copy_x` flag (the main GPU's par-stream `x` copy).
use dsx::experts::{ExpCfg, GpuExperts, RawExpert};
use dsx::gguf::GType;
use dsx::gpu::*;

fn rng(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// IQ1_S rows with sane fp16 scales (the IQ1_S kernels `run_device_fast_host` fences)
fn iq1s_rows(rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
    let (w, b) = GType::Iq1S.block();
    let nb = rows * cols / w;
    let mut v: Vec<u8> = (0..nb * b).map(|_| rng(seed) as u8).collect();
    for blk in 0..nb {
        let s = half::f16::from_f32(0.01 * (1.0 + (rng(seed) % 100) as f32 * 0.01)).to_le_bytes();
        v[blk * b..blk * b + 2].copy_from_slice(&s);
    }
    v
}

/// The host-exchange path (`run_device_fast_host`: mapped host `sel`/`wts`/`x` inputs, mapped host `out` with the down
/// kernel's system fence) writes the same bits as the device-staging path (`run_device_fast`) for 2 and 8 tokens.
#[test]
fn moe_fast_host_exchange_matches_device_staging() {
    let g = Gpu::new(0).unwrap();
    let mut seed = 0x15a0_5eed_cafe_babeu64;
    let c = ExpCfg { n_layers: 1, n_experts: 8, inter: 2304, dim: 5120, lim: 10.0, rot: 0 };
    let mats: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..8)
        .map(|_| (iq1s_rows(c.inter, c.dim, &mut seed), iq1s_rows(c.inter, c.dim, &mut seed), iq1s_rows(c.dim, c.inter, &mut seed)))
        .collect();
    let items: Vec<((usize, usize), RawExpert)> =
        mats.iter().enumerate().map(|(e, m)| ((0, e), RawExpert { gate: &m.0, up: &m.1, down: &m.2, gu: GType::Iq1S, dn: GType::Iq1S })).collect();
    let store = GpuExperts::build(&g, c, &items, true).unwrap();
    let k = 6;
    for t in [2usize, 8] {
        let mut sel = vec![0i32; t * k];
        for tt in 0..t {
            let mut picked: Vec<i32> = vec![];
            while picked.len() < k {
                let e = (rng(&mut seed) % 8) as i32;
                if !picked.contains(&e) {
                    picked.push(e);
                }
            }
            sel[tt * k..(tt + 1) * k].copy_from_slice(&picked);
        }
        let wts: Vec<f32> = (0..t * k).map(|_| 0.05 + (rng(&mut seed) % 100) as f32 * 0.003).collect();
        let x: Vec<f32> = (0..t * c.dim).map(|i| ((rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0) * if i % 97 == 0 { 8.0 } else { 1.0 }).collect();

        // device staging: the existing path
        g.htod_sync(store.sel.ptr, &sel).unwrap();
        g.htod_sync(store.wts.ptr, &wts).unwrap();
        g.htod_sync(store.x.ptr, &x).unwrap();
        store.run_device_fast(&g, 0, store.sel.ptr, store.wts.ptr, k, t, store.x.ptr, store.out.ptr).unwrap();
        let want: Vec<f32> = g.download(store.out.ptr, t * c.dim).unwrap();
        assert!(want.iter().any(|&v| v != 0.0), "T={t}: the device-staging run produced only zeros");

        // mapped host staging: sel/wts/x read by the kernels, out written by moe_down_fast_iq1s with the system fence
        let mut sel_h = HostBuf::new(sel.len() * 4).unwrap();
        let mut wts_h = HostBuf::new(wts.len() * 4).unwrap();
        let mut x_h = HostBuf::new(x.len() * 4).unwrap();
        let mut out_h = HostBuf::new(t * c.dim * 4).unwrap();
        sel_h.as_mut_slice::<i32>()[..sel.len()].copy_from_slice(&sel);
        wts_h.as_mut_slice::<f32>()[..wts.len()].copy_from_slice(&wts);
        x_h.as_mut_slice::<f32>()[..x.len()].copy_from_slice(&x);
        out_h.as_mut_slice::<f32>()[..t * c.dim].fill(f32::NAN);
        let (sel_d, wts_d, x_d, out_d) = (sel_h.dev_ptr(&g).unwrap(), wts_h.dev_ptr(&g).unwrap(), x_h.dev_ptr(&g).unwrap(), out_h.dev_ptr(&g).unwrap());
        store.run_device_fast_host(&g, 0, sel_d, wts_d, k, t, x_d, out_d).unwrap();
        g.sync().unwrap();
        let got = &out_h.as_slice::<f32>()[..t * c.dim];
        let diff = want.iter().zip(got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(diff, 0, "T={t}: host-exchange run differs from device staging in {diff} of {} outputs", want.len());
    }
}

/// `publish_route`'s `copy_x` argument: 1 copies this layer's `x` to the exchange; 0 leaves `XCH_X` as the par stream left
/// it and still publishes `sel`, `wts` and the route flag (Wave 15A's overlapped `x` copy).
#[test]
fn publish_route_copy_x_flag() {
    let g = Gpu::new(0).unwrap();
    let (dim, t, k) = (1024usize, 8usize, 6usize);
    let sel: Vec<i32> = (0..t * k).map(|i| i as i32 % 17).collect();
    let wts: Vec<f32> = (0..t * k).map(|i| 0.01 * (i + 1) as f32).collect();
    let x: Vec<f32> = (0..t * dim).map(|i| (i as f32) * 0.001 + 0.25).collect();
    let sel_b = g.upload(&sel).unwrap();
    let wts_b = g.upload(&wts).unwrap();
    let x_b = g.upload(&x).unwrap();
    let xch_len = dsx::handoff::X + dsx::handoff::slot_bytes(dim) + 64;
    let mut xch = HostBuf::new(xch_len).unwrap();
    let xch_d = xch.dev_ptr(&g).unwrap();
    let kern = g.kernel("publish_route").unwrap();
    let launch = |seq: u32, copy_x: i32| {
        g.launch(
            kern,
            (1, 1, 1),
            1024,
            0,
            &[
                Arg::P(sel_b.ptr),
                Arg::P(wts_b.ptr),
                Arg::I(k as i32),
                Arg::P(x_b.ptr),
                Arg::I(dim as i32),
                Arg::P(xch_d),
                Arg::I(seq as i32),
                Arg::I(t as i32),
                Arg::I(copy_x),
            ],
        )
        .unwrap();
        g.sync().unwrap();
    };
    let flag = |xch: &HostBuf| u32::from_ne_bytes(xch.as_slice::<u8>()[0..4].try_into().unwrap());
    // copy_x = 0: XCH_X keeps the sentinel the host wrote, sel/wts and the flag are published
    xch.as_mut_slice::<f32>()[dsx::handoff::X / 4..dsx::handoff::X / 4 + t * dim].fill(1234.5);
    launch(7, 0);
    assert_eq!(flag(&xch), 7);
    let s = &xch.as_slice::<i32>()[dsx::handoff::SEL / 4..dsx::handoff::SEL / 4 + t * k];
    assert_eq!(s, &sel[..], "sel published");
    let w = &xch.as_slice::<f32>()[dsx::handoff::WTS / 4..dsx::handoff::WTS / 4 + t * k];
    assert_eq!(w, &wts[..], "wts published");
    let kept = &xch.as_slice::<f32>()[dsx::handoff::X / 4..dsx::handoff::X / 4 + t * dim];
    assert!(kept.iter().all(|&v| v == 1234.5), "copy_x = 0 must leave xch.x untouched");
    // copy_x = 1: XCH_X is written as publish_route always did
    launch(8, 1);
    assert_eq!(flag(&xch), 8);
    let copied = &xch.as_slice::<f32>()[dsx::handoff::X / 4..dsx::handoff::X / 4 + t * dim];
    assert_eq!(copied, &x[..], "copy_x = 1 copies x to the exchange");
}
