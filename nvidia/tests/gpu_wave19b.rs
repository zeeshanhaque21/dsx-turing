#![cfg(feature = "cuda")]
//! Wave 19B on the device: every new kernel behind `DSX_WAVE19B` checked bit for bit against the kernel it replaces.
//!
//! * `hc_part_fin19b_is_hc_part_fin`: `hc_part_fin19b` (R = 4 rows a block, G = 6 dot groups, grid (6, B / 4, S)) and
//!   `hc_part_fin19b_r2` (R = 2, G = 4, grid (4, B / 2, S)) against `hc_part_fin` at B = 4..32, dim 256 / 1024 / 5120
//!   and S = 4 / 8 / 16, plain and edge values, two launches in a row so the arrival counter is reused: every partial and
//!   mix word identical, the counters back at zero after each launch.
//! * `combine_post_rows_s_is_combine_post_rows`: `combine_post_rows_s` over device-staged slots (`stg`: y_cpu, cpu2,
//!   cpu3, injection, aux 0..2) against `combine_post_rows` over the exchange buffer, every cpu_mask 0..7, n_aux 0..2,
//!   injection on and off, B = 1 / 4 / 8 / 32 and dim 5120 / 516 / 100, plain and edge values: every word of `a` and `h`
//!   identical.
//! * `pf_copy_stages_the_exchange_slots`: the Wave 19B host path with registered mapped-host memory: the copy engine on
//!   a `pf` stream copies the selected exchange slots into device memory (`Gpu::copy_htod_pf`) and `combine_post_rows_s`
//!   over the copy gives `combine_post_rows`' bytes reading the mapped host slots directly.
//! * `q6k_gemm_hmma75_m8_r16_obhc_is_hc_post_grid`: `q6k_gemm_hmma75_m8_r16_obhc` (the o_b Q6 GEMM with the attention
//!   hc_post in its epilogue) against `q6k_gemm_hmma75_m8_r16` then `hc_post_grid` on random Q6 planes, several
//!   (rows, k, t) shapes and edge activations: every word of `h` identical.
//! * `wave19b_cost` (ignored: `-- --ignored --nocapture`): isolated microseconds of `hc_part_fin14a` against the Wave
//!   19B kernels at the Maya-XS shapes (B = 4, 8, 16, dim 5120, S = 8).
//!
//! `cargo test --release --features cuda --test gpu_wave19b -- --include-ignored --nocapture --test-threads=1` on the rig.
use dsx::gpu::*;
use dsx::handoff;

const DIM: usize = 5120;
const HC: usize = 4;
const XCH_X: usize = 4096;
const XCH_MAX_BATCH: usize = 32;

/// The tests of this file share one GPU and time kernels: each takes this lock first.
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
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn sym(&mut self, scale: f32) -> f32 {
        (self.unif() * 2.0 - 1.0) * scale
    }
    /// kind 0: plain; 1: with zeros, -0.0, subnormals, huge; 2: also inf and NaN
    fn val(&mut self, scale: f32, kind: u32) -> f32 {
        if kind > 0 {
            let p = self.unif();
            let sgn = if self.unif() < 0.5 { 1.0f32 } else { -1.0 };
            if p < 0.03 {
                return 0.0;
            } else if p < 0.04 {
                return -0.0;
            } else if p < 0.07 {
                return sgn * 1e-40 * self.unif();
            } else if p < 0.10 {
                return sgn * 2f32.powi(80 + (self.unif() * 46.0) as i32);
            } else if p < 0.12 {
                return sgn * scale * 1e4;
            } else if kind > 1 && p < 0.13 {
                return sgn * f32::INFINITY;
            } else if kind > 1 && p < 0.14 {
                return f32::NAN;
            }
        }
        self.sym(scale)
    }
    fn vec(&mut self, n: usize, scale: f32, kind: u32) -> Vec<f32> {
        (0..n).map(|_| self.val(scale, kind)).collect()
    }
}

fn words(g: &Gpu, b: &Buf, n: usize) -> Vec<u32> {
    g.download::<u32>(b.ptr, n).unwrap()
}

fn same(what: &str, want: &[u32], got: &[u32]) {
    assert_eq!(want.len(), got.len(), "{what}: lengths");
    if let Some(i) = (0..want.len()).find(|&i| want[i] != got[i]) {
        panic!("{what}: word {i} of {}: old {:#010x}, new {:#010x}", want.len(), want[i], got[i]);
    }
}

fn median_us(g: &Gpu, n: usize, reps: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..10 {
        f();
    }
    g.sync().unwrap();
    let mut v = vec![];
    for _ in 0..n {
        let (e0, e1) = (g.timed_event().unwrap(), g.timed_event().unwrap());
        g.record(e0, false).unwrap();
        for _ in 0..reps {
            f();
        }
        g.record(e1, false).unwrap();
        g.sync().unwrap();
        v.push(g.elapsed_ms(e0, e1).unwrap() as f64 * 1e3 / reps as f64);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

// ---------------------------------------------------------------- hc_part_fin19b

#[test]
fn hc_part_fin19b_is_hc_part_fin() {
    let (_one_at_a_time, g) = gpu0();
    let (old, new, new_r2) = (g.kernel("hc_part_fin").unwrap(), g.kernel("hc_part_fin19b").unwrap(), g.kernel("hc_part_fin19b_r2").unwrap());
    let mut rng = Rng(0x19b0_5e11_7a11_0001);
    // (dim, S, batches)
    let cfgs: &[(usize, usize, &[usize])] = &[
        (256, 8, &[4, 8, 16, 32]),
        (1024, 8, &[4, 6, 8, 16]),
        (1024, 4, &[4, 8]),
        (1024, 16, &[4]),
        (5120, 8, &[4, 8, 12, 16, 32]),
    ];
    let mut cases = 0;
    for &(dim, s, bs) in cfgs {
        let hcd = 4 * dim;
        for &b in bs {
            for kind in 0..2 {
                let mut v = |n: usize, scale: f32| -> Vec<f32> {
                    (0..n).map(|_| if kind == 1 && rng.unif() < 0.05 { match rng.next() % 4 { 0 => 0.0, 1 => -0.0, 2 => rng.sym(1e-40), _ => rng.sym(1e4) } } else { rng.sym(scale) }).collect()
                };
                let fnv = v(24 * hcd, 0.05);
                let h = v(b * hcd, 1.0);
                let (scale, base) = (v(3, 0.5), v(24, 0.5));
                let (fd, hdev, sd, bd) = (g.upload(&fnv).unwrap(), g.upload(&h).unwrap(), g.upload(&scale).unwrap(), g.upload(&base).unwrap());
                let (pa, pb) = (g.alloc_zeroed(b * 25 * s * 4).unwrap(), g.alloc_zeroed(b * 25 * s * 4).unwrap());
                let (ma, mb) = (g.alloc_zeroed(b * 24 * 4).unwrap(), g.alloc_zeroed(b * 24 * 4).unwrap());
                let (ca, cb) = (g.alloc_zeroed(b * 4).unwrap(), g.alloc_zeroed(b * 4).unwrap());
                let args = |part: &Buf, mixes: &Buf, cnt: &Buf| {
                    vec![
                        Arg::P(fd.ptr),
                        Arg::P(hdev.ptr),
                        Arg::P(part.ptr),
                        Arg::I(hcd as i32),
                        Arg::I(s as i32),
                        Arg::F(1e-6),
                        Arg::P(sd.ptr),
                        Arg::P(bd.ptr),
                        Arg::F(1e-6),
                        Arg::I(20),
                        Arg::P(mixes.ptr),
                        Arg::P(cnt.ptr),
                    ]
                };
                let variants: Vec<(&str, Kernel, u32, u32)> =
                    if b % 4 == 0 { vec![("hc_part_fin19b", new, 6, (b / 4) as u32), ("hc_part_fin19b_r2", new_r2, 4, (b / 2) as u32)] } else { vec![("hc_part_fin19b_r2", new_r2, 4, (b / 2) as u32)] };
                for (name, k, gx, gy) in variants {
                    for rep in 0..2 {
                        // the reference: hc_part_fin (grid (25, b, S)) into pa / ma / ca
                        g.launch(old, (25, b as u32, s as u32), 256, 0, &args(&pa, &ma, &ca)).unwrap();
                        // the new kernel: grid (G, b / R, S) into pb / mb / cb
                        g.launch(k, (gx, gy, s as u32), 256, 0, &args(&pb, &mb, &cb)).unwrap();
                        g.sync().unwrap();
                        let (wa, wb) = (words(&g, &ma, b * 24), words(&g, &mb, b * 24));
                        same(&format!("{name} dim {dim} S {s} B {b} kind {kind} rep {rep}: mixes"), &wa, &wb);
                        let (qa, qb) = (words(&g, &pa, b * 25 * s), words(&g, &pb, b * 25 * s));
                        same(&format!("{name} dim {dim} S {s} B {b} kind {kind} rep {rep}: partials"), &qa, &qb);
                        let ca_v: Vec<u32> = g.download(ca.ptr, b).unwrap();
                        let cb_v: Vec<u32> = g.download(cb.ptr, b).unwrap();
                        assert!(ca_v.iter().all(|&x| x == 0) && cb_v.iter().all(|&x| x == 0), "{name} dim {dim} B {b} rep {rep}: counters not back at zero");
                        cases += 1;
                    }
                }
            }
        }
    }
    eprintln!("hc_part_fin19b: {cases} launches of both kernels against hc_part_fin, every partial and mix word identical, counters back at zero");
}

// ---------------------------------------------------------------- combine_post_rows_s

fn slot(dim: usize) -> usize {
    XCH_MAX_BATCH * 4 * dim
}

struct CombFix {
    b: usize,
    dim: usize,
    a: Buf,
    out0: Buf,
    xch: Buf,
    stg: Buf,
    h: Buf,
    prev: Buf,
    mix: Buf,
}

impl CombFix {
    fn new(g: &Gpu, b: usize, dim: usize, kind: u32, seed: u64) -> CombFix {
        let mut rng = Rng(seed);
        let up = |v: &[f32]| g.upload(v).unwrap();
        let xch_bytes = XCH_X + 9 * slot(dim);
        let xch = g.alloc(xch_bytes).unwrap();
        g.htod_sync(xch.ptr, &rng.vec(xch_bytes / 4, 2.0, kind.min(1))).unwrap();
        // 6 slots: y_cpu, cpu2, cpu3, injection, aux 0, aux 1
        let stg = g.alloc_zeroed(6 * b * dim * 4).unwrap();
        CombFix {
            b,
            dim,
            a: up(&rng.vec(b * dim, 1.0, kind)),
            out0: up(&rng.vec(b * dim, 1.0, kind)),
            xch,
            stg,
            h: up(&rng.vec(b * HC * dim, 1.0, kind)),
            prev: up(&rng.vec(b * 24, 0.5, 0)),
            mix: up(&rng.vec(b * 24, 0.5, 0)),
        }
    }

    fn args_old(&self, cpu_mask: i32, n_aux: i32, inj_off: i32) -> Vec<Arg> {
        let d = self.dim;
        vec![
            Arg::P(self.a.ptr),
            Arg::P(self.out0.ptr),
            Arg::P(self.xch.ptr),
            Arg::I(d as i32),
            Arg::I(cpu_mask),
            Arg::I(n_aux),
            Arg::I(handoff::y_cpu2(d) as i32),
            Arg::I(handoff::y_cpu3(d) as i32),
            Arg::P(self.h.ptr),
            Arg::I(inj_off),
            Arg::P(self.prev.ptr + 16),
            Arg::P(self.mix.ptr),
        ]
    }

    fn args_new(&self, cpu_mask: i32, n_aux: i32, inj_off: i32) -> Vec<Arg> {
        vec![
            Arg::P(self.stg.ptr),
            Arg::P(self.a.ptr),
            Arg::P(self.out0.ptr),
            Arg::I(self.dim as i32),
            Arg::I(cpu_mask),
            Arg::I(n_aux),
            Arg::I(inj_off),
            Arg::P(self.h.ptr),
            Arg::P(self.prev.ptr + 16),
            Arg::P(self.mix.ptr),
        ]
    }

    /// the compact staged slots for (cpu_mask, n_aux, inj_off) copied on device from `xch` (combine_post_rows_s' layout)
    fn stage_device(&self, g: &Gpu, cpu_mask: i32, n_aux: i32, inj_off: i32) {
        let d = self.dim;
        let nb = (self.b * d * 4) as u64;
        let copy = |slot: usize, off: usize| g.dtod(self.stg.ptr + slot as u64 * nb, self.xch.ptr + off as u64, nb as usize).unwrap();
        if cpu_mask & 1 != 0 {
            copy(0, handoff::y_cpu_off(d));
        }
        if cpu_mask & 2 != 0 {
            copy(1, handoff::y_cpu2(d));
        }
        if cpu_mask & 4 != 0 {
            copy(2, handoff::y_cpu3(d));
        }
        if inj_off >= 0 {
            copy(3, inj_off as usize);
        }
        for j in 0..n_aux as usize {
            copy(4 + j, handoff::aux_y(j, d));
        }
    }

    fn copy_to(&self, g: &Gpu, dst: &CombFix) {
        let n = self.dim;
        g.htod_sync(dst.a.ptr, &g.download::<f32>(self.a.ptr, self.b * n).unwrap()).unwrap();
        g.htod_sync(dst.h.ptr, &g.download::<f32>(self.h.ptr, self.b * HC * n).unwrap()).unwrap();
        g.htod_sync(dst.xch.ptr, &g.download::<u8>(self.xch.ptr, dst.xch.bytes).unwrap()).unwrap();
    }
}

#[test]
fn combine_post_rows_s_is_combine_post_rows() {
    let (_one_at_a_time, g) = gpu0();
    let old = g.kernel("combine_post_rows").unwrap();
    let new = g.kernel("combine_post_rows_s").unwrap();
    let mut cases = 0;
    // (cpu_mask, n_aux, inj_slot): inj_slot 0 = no injection, 2 = y_cpu2, 3 = y_cpu3
    let combos = [
        (0i32, 0i32, 0i32),
        (1, 0, 0),
        (1, 1, 0),
        (1, 1, 2),
        (2, 0, 3),
        (4, 1, 2),
        (5, 0, 0),
        (6, 1, 2),
        (7, 2, 0),
        (7, 2, 2),
        (7, 2, 3),
    ];
    for b in [1usize, 4, 8, 32] {
        for kind in [0u32, 1, 2] {
            let seed = 0x19b0_c0f1_0000_0001u64 ^ ((b as u64) << 8) ^ kind as u64;
            let u = CombFix::new(&g, b, DIM, kind, seed);
            let f = CombFix::new(&g, b, DIM, kind, seed);
            for &(cpu_mask, n_aux, inj_slot) in &combos {
                let inj_off = match inj_slot {
                    0 => -1,
                    2 => handoff::y_cpu2(DIM) as i32,
                    _ => handoff::y_cpu3(DIM) as i32,
                };
                let n = b * DIM;
                u.copy_to(&g, &f);
                u.stage_device(&g, cpu_mask, n_aux, inj_off);
                f.stage_device(&g, cpu_mask, n_aux, inj_off);
                g.launch(old, ((DIM as u32).div_ceil(256), b as u32, 1), 256, 0, &u.args_old(cpu_mask, n_aux, inj_off)).unwrap();
                g.launch(new, ((DIM as u32).div_ceil(256), b as u32, 1), 256, 0, &f.args_new(cpu_mask, n_aux, inj_off)).unwrap();
                g.sync().unwrap();
                same(&format!("combine_s B {b} kind {kind} mask {cpu_mask} n_aux {n_aux} inj {inj_slot}: a"), &words(&g, &u.a, n), &words(&g, &f.a, n));
                same(&format!("combine_s B {b} kind {kind} mask {cpu_mask} n_aux {n_aux} inj {inj_slot}: h"), &words(&g, &u.h, n * HC), &words(&g, &f.h, n * HC));
                cases += 1;
            }
        }
    }
    for dim in [516usize, 100usize, 4096] {
        for kind in [0u32, 1, 2] {
            let seed = 0x19b0_c0f1_d1_0000u64 ^ ((dim as u64) << 4) ^ kind as u64;
            let u = CombFix::new(&g, 4, dim, kind, seed);
            let f = CombFix::new(&g, 4, dim, kind, seed);
            for &(cpu_mask, n_aux, inj_slot) in &[(7i32, 2i32, 2i32), (1, 1, 0)] {
                let inj_off = if inj_slot == 0 { -1 } else { handoff::y_cpu2(dim) as i32 };
                let n = 4 * dim;
                u.copy_to(&g, &f);
                u.stage_device(&g, cpu_mask, n_aux, inj_off);
                f.stage_device(&g, cpu_mask, n_aux, inj_off);
                g.launch(old, ((dim as u32).div_ceil(256), 4, 1), 256, 0, &u.args_old(cpu_mask, n_aux, inj_off)).unwrap();
                g.launch(new, ((dim as u32).div_ceil(256), 4, 1), 256, 0, &f.args_new(cpu_mask, n_aux, inj_off)).unwrap();
                g.sync().unwrap();
                same(&format!("combine_s dim {dim} kind {kind} mask {cpu_mask} n_aux {n_aux} inj {inj_slot}: a"), &words(&g, &u.a, n), &words(&g, &f.a, n));
                same(&format!("combine_s dim {dim} kind {kind} mask {cpu_mask} n_aux {n_aux} inj {inj_slot}: h"), &words(&g, &u.h, n * HC), &words(&g, &f.h, n * HC));
                cases += 1;
            }
        }
    }
    eprintln!("combine_post_rows_s: {cases} cases, every a and h word bit-identical to combine_post_rows");
}

/// The Wave 19B staging path end to end on registered mapped host memory: two `pf` stream copy-engine copies of
/// exchange slots into device memory (the CPU slot lane and the aux + injection lane), joined by events, then
/// `combine_post_rows_s`; against `combine_post_rows` reading the same mapped host exchange directly.
#[test]
fn pf_copy_stages_the_exchange_slots() {
    let (_one_at_a_time, g) = gpu0();
    let old = g.kernel("combine_post_rows").unwrap();
    let new = g.kernel("combine_post_rows_s").unwrap();
    let mut rng = Rng(0x19b0_9f1f_0000_0002);
    let mut cases = 0;
    for &(b, mask, n_aux, inj_slot, kind) in &[
        (8usize, 1i32, 1i32, 0i32, 0u32),
        (8, 1, 1, 2, 0),
        (8, 1, 1, 2, 1),
        (8, 3, 1, 3, 0),
        (8, 7, 2, 2, 0),
        (4, 1, 1, 2, 1),
        (1, 1, 1, 2, 0),
    ] {
        let d = DIM;
        let n = b * d;
        let nb = n * 4;
        let xch_bytes = XCH_X + 9 * slot(d);
        let mut xch = HostBuf::new(xch_bytes).unwrap();
        {
            let s = xch.as_mut_slice::<f32>();
            for (i, x) in s.iter_mut().enumerate() {
                let _ = i;
                *x = rng.val(2.0, kind);
            }
        }
        let xch_dev = xch.dev_ptr(&g).unwrap();
        let inj_off = match inj_slot {
            0 => -1,
            2 => handoff::y_cpu2(d) as i32,
            _ => handoff::y_cpu3(d) as i32,
        };
        let up = |v: &[f32]| g.upload(v).unwrap();
        let (av, ov, hv) = (rng.vec(n, 1.0, kind), rng.vec(n, 1.0, kind), rng.vec(n * HC, 1.0, kind));
        let (pv, mv) = (rng.vec(b * 24, 0.5, 0), rng.vec(b * 24, 0.5, 0));
        let (a_u, o_u, h_u) = (up(&av), up(&ov), up(&hv));
        let (prev_u, mix_u) = (up(&pv), up(&mv));
        let (a_f, o_f, h_f) = (up(&av), up(&ov), up(&hv));
        let (prev_f, mix_f) = (up(&pv), up(&mv));
        let stg_f = g.alloc_zeroed(6 * nb).unwrap();
        g.htod_sync(a_f.ptr, &g.download::<f32>(a_u.ptr, n).unwrap()).unwrap();
        g.htod_sync(h_f.ptr, &g.download::<f32>(h_u.ptr, n * HC).unwrap()).unwrap();
        // old: combine_post_rows reading the mapped host exchange slots directly
        let old_args = vec![
            Arg::P(a_u.ptr),
            Arg::P(o_u.ptr),
            Arg::P(xch_dev),
            Arg::I(d as i32),
            Arg::I(mask),
            Arg::I(n_aux),
            Arg::I(handoff::y_cpu2(d) as i32),
            Arg::I(handoff::y_cpu3(d) as i32),
            Arg::P(h_u.ptr),
            Arg::I(inj_off),
            Arg::P(prev_u.ptr + 16),
            Arg::P(mix_u.ptr),
        ];
        // new: the host path's two pf lanes, copy engine into device slots, joined by events
        let fork = g.event().unwrap();
        let (join0, join1) = (g.event().unwrap(), g.event().unwrap());
        g.record(fork, false).unwrap();
        g.pf_wait(0, fork).unwrap();
        g.pf_wait(1, fork).unwrap();
        let hp = xch.host_ptr() as u64;
        if inj_off >= 0 {
            g.copy_htod_pf(0, stg_f.ptr + 3 * nb as u64, hp + inj_off as u64, nb).unwrap();
        }
        for j in 0..n_aux as usize {
            g.copy_htod_pf(0, stg_f.ptr + (4 + j) as u64 * nb as u64, hp + handoff::aux_y(j, d) as u64, nb).unwrap();
        }
        g.record_pf(0, join0).unwrap();
        g.copy_htod_pf(1, stg_f.ptr, hp + handoff::y_cpu_off(d) as u64, nb).unwrap();
        if mask & 2 != 0 {
            g.copy_htod_pf(1, stg_f.ptr + nb as u64, hp + handoff::y_cpu2(d) as u64, nb).unwrap();
        }
        if mask & 4 != 0 {
            g.copy_htod_pf(1, stg_f.ptr + 2 * nb as u64, hp + handoff::y_cpu3(d) as u64, nb).unwrap();
        }
        g.record_pf(1, join1).unwrap();
        g.wait(join0, false).unwrap();
        g.wait(join1, false).unwrap();
        let new_args = vec![
            Arg::P(stg_f.ptr),
            Arg::P(a_f.ptr),
            Arg::P(o_f.ptr),
            Arg::I(d as i32),
            Arg::I(mask),
            Arg::I(n_aux),
            Arg::I(inj_off),
            Arg::P(h_f.ptr),
            Arg::P(prev_f.ptr + 16),
            Arg::P(mix_f.ptr),
        ];
        g.launch(old, ((d as u32).div_ceil(256), b as u32, 1), 256, 0, &old_args).unwrap();
        g.launch(new, ((d as u32).div_ceil(256), b as u32, 1), 256, 0, &new_args).unwrap();
        g.sync().unwrap();
        same(&format!("pf stage B {b} mask {mask} n_aux {n_aux} inj {inj_slot} kind {kind}: a"), &words(&g, &a_u, n), &words(&g, &a_f, n));
        same(&format!("pf stage B {b} mask {mask} n_aux {n_aux} inj {inj_slot} kind {kind}: h"), &words(&g, &h_u, n * HC), &words(&g, &h_f, n * HC));
        cases += 1;
    }
    eprintln!("pf copy staging: {cases} cases, combine_post_rows_s over the copy engine's staged slots bit-identical to combine_post_rows on mapped host memory");
}

// ---------------------------------------------------------------- q6k_gemm_hmma75_m8_r16_obhc

/// random Q6 planes: every byte pattern is a valid code stream (lo nibbles k / 2 bytes, hi 2-bit codes k / 4, int8
/// sub-scales k / 16, f16 d k / 256)
fn q6_rand_bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 8);
    while v.len() < n {
        v.extend_from_slice(&rng.next().to_le_bytes());
    }
    v.truncate(n);
    v
}

#[test]
fn q6k_gemm_hmma75_m8_r16_obhc_is_hc_post_grid() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping q6k_gemm_hmma75_m8_r16_obhc on sm_{}", g.arch);
        return;
    }
    let (act, gemm, obhc, hcpost) = (
        g.kernel("q6k_act_f16_75").unwrap(),
        g.kernel("q6k_gemm_hmma75_m8_r16").unwrap(),
        g.kernel("q6k_gemm_hmma75_m8_r16_obhc").unwrap(),
        g.kernel("hc_post_grid").unwrap(),
    );
    let mut rng = Rng(0x19b0_0b0c_0000_0004);
    let mut cases = 0;
    // (rows, k, t): the m8_r16 plan (rows < 8192, k % 256 == 0, t <= 8), ldy = hcd = rows
    for &(rows, k, t, kind) in &[
        (256usize, 512usize, 1usize, 0u32),
        (512, 512, 4, 0),
        (512, 512, 4, 1),
        (1024, 1024, 8, 0),
        (1024, 1024, 8, 1),
        (5120, 512, 8, 0),
    ] {
        let lo = g.upload(&q6_rand_bytes(&mut rng, rows * k / 2)).unwrap();
        let hi = g.upload(&q6_rand_bytes(&mut rng, rows * k / 4)).unwrap();
        let sc: Vec<i8> = q6_rand_bytes(&mut rng, rows * k / 16).into_iter().map(|b| b as i8).collect();
        let sc = g.upload(&sc).unwrap();
        let dp: Vec<u16> = (0..rows * k / 256)
            .map(|_| {
                let v = 1e-3 * (1.0 + rng.unif() * 9.0);
                half::f16::from_f32(if rng.next() & 1 == 1 { -v } else { v }).to_bits()
            })
            .collect();
        let dp = g.upload(&dp).unwrap();
        let x: Vec<f32> = (0..t * k)
            .map(|i| {
                if kind == 1 && i % 97 == 0 {
                    rng.sym(1.5e4)
                } else {
                    (rng.unif() + rng.unif() + rng.unif() - 1.5) * 0.8
                }
            })
            .collect();
        let xdev = g.upload(&x).unwrap();
        let x16 = g.alloc_zeroed(t * (2 * k + 4) + 64).unwrap();
        let ydev = g.alloc_zeroed(t * rows * 4).unwrap();
        let h0: Vec<f32> = (0..t * 4 * rows).map(|_| rng.sym(1.0)).collect();
        let mixes: Vec<f32> = (0..t * 24).map(|_| rng.sym(0.5)).collect();
        let mixes_d = g.upload(&mixes).unwrap();
        let (h_old, h_new) = (g.upload(&h0).unwrap(), g.upload(&h0).unwrap());
        // the activation pre-pass, shared by both paths (same x, same x16)
        g.launch(act, (t as u32, 1, 1), 256, 0, &[Arg::P(xdev.ptr), Arg::P(x16.ptr), Arg::I(k as i32)]).unwrap();
        let common = |y: u64| {
            vec![
                Arg::P(lo.ptr),
                Arg::P(x16.ptr),
                Arg::P(x16.ptr + (t * k * 2) as u64),
                Arg::P(y),
                Arg::I(rows as i32),
                Arg::I(k as i32),
                Arg::I(t as i32),
                Arg::I(k as i32),
                Arg::I(rows as i32),
                Arg::P(hi.ptr),
                Arg::P(sc.ptr),
                Arg::P(dp.ptr),
                Arg::I(rows as i32),
                Arg::I(0),
            ]
        };
        let grid = ((rows as u32).div_ceil(16), 1, 1);
        // old: the plain m8_r16 GEMM then hc_post_grid over its output
        g.launch(gemm, grid, 128, 0, &common(ydev.ptr)).unwrap();
        g.launch(hcpost, ((rows as u32).div_ceil(256), t as u32, 1), 256, 0, &[Arg::P(h_old.ptr), Arg::P(ydev.ptr), Arg::P(mixes_d.ptr), Arg::I(rows as i32)]).unwrap();
        // new: the fused epilogue
        let mut args = common(ydev.ptr);
        args.extend([Arg::P(h_new.ptr), Arg::P(mixes_d.ptr), Arg::I(rows as i32)]);
        g.launch(obhc, grid, 128, 0, &args).unwrap();
        g.sync().unwrap();
        let n = t * 4 * rows;
        same(&format!("obhc rows {rows} k {k} t {t} kind {kind}: h"), &words(&g, &h_old, n), &words(&g, &h_new, n));
        cases += 1;
    }
    eprintln!("q6k_gemm_hmma75_m8_r16_obhc: {cases} cases, every h word bit-identical to m8_r16 + hc_post_grid");
}

#[test]
#[ignore]
fn wave19b_cost() {
    let (_one_at_a_time, g) = gpu0();
    let (old14a, new, new_r2) = (g.kernel("hc_part_fin14a").unwrap(), g.kernel("hc_part_fin19b").unwrap(), g.kernel("hc_part_fin19b_r2").unwrap());
    let mut rng = Rng(0x19b0_c057_0000_0003);
    let (dim, s) = (5120usize, 8usize);
    let hcd = 4 * dim;
    let fd = g.upload(&(0..24 * hcd).map(|_| rng.sym(0.05)).collect::<Vec<f32>>()).unwrap();
    let scale = g.upload(&(0..3).map(|_| rng.sym(0.5)).collect::<Vec<f32>>()).unwrap();
    let base = g.upload(&(0..24).map(|_| rng.sym(0.5)).collect::<Vec<f32>>()).unwrap();
    for b in [4usize, 8, 16] {
        let hdev = g.upload(&(0..b * hcd).map(|_| rng.sym(1.0)).collect::<Vec<f32>>()).unwrap();
        let (part, mixes, cnt) = (g.alloc_zeroed(b * 25 * s * 4).unwrap(), g.alloc_zeroed(b * 24 * 4).unwrap(), g.alloc_zeroed(b * 4).unwrap());
        let args = || {
            vec![
                Arg::P(fd.ptr),
                Arg::P(hdev.ptr),
                Arg::P(part.ptr),
                Arg::I(hcd as i32),
                Arg::I(s as i32),
                Arg::F(1e-6),
                Arg::P(scale.ptr),
                Arg::P(base.ptr),
                Arg::F(1e-6),
                Arg::I(20),
                Arg::P(mixes.ptr),
                Arg::P(cnt.ptr),
            ]
        };
        for (name, k, gx, gy) in [
            ("hc_part_fin14a", old14a, 4u32, b as u32),
            ("hc_part_fin19b", new, 6u32, (b / 4) as u32),
            ("hc_part_fin19b_r2", new_r2, 4u32, (b / 2) as u32),
        ] {
            let t = median_us(&g, 40, 20, || {
                g.launch(k, (gx, gy, s as u32), 256, 0, &args()).unwrap();
            });
            eprintln!("B {b} dim {dim}: {name} {t:.1} us a call; over 80 calls a step {:.2} ms", t * 80.0 / 1e3);
        }
    }
}
