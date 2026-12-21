#![cfg(feature = "cuda")]
//! Wave 12C on the device (kernels in nvidia/src/kernels/batch32_kernels.cuh): the batched attention's merge and its descriptor upload against the
//! originals they stand beside, byte for byte, and what they cost a layer.
//!
//! * `merge_is_the_original`: `sparse_attn_merge_rf_batch12c` against `sparse_attn_merge_rf_batch` at B = 1..32 streams, S = 1..64 splits (all alike and
//!   mixed per stream), with plain data, splits that attend nothing (m = -1e30, l = 0), m = -inf, the maximum in the last split, and garbage in the
//!   split slots past S, both with the stride of 64 split slots a stream and with a tight one. Every output word is compared.
//! * `descriptors_as_an_argument_are_the_upload`: `kv_norm_rope_store_batch12c` (the 40-byte descriptors of every stream as the launch's argument, stored
//!   to the device by its blocks) against the host's `htod` + `kv_norm_rope_store_batch`: normalized kv rows, window rings, the descriptors on the device
//!   (the pad word included) and the descriptors past B untouched.
//! * `merge_cost` (ignored: `-- --ignored --nocapture`): microseconds a call of both merges at B = 1, 4, 8 and S = 8, 9, 16, 40, and over 40 layers.
//! * `descriptor_cost` (ignored): a layer's descriptor upload + window store against the argument form, alone and with an expert's copy in flight on the
//!   side stream (the copy engine's queue the upload waits in).
//!
//! `cargo test --release --features cuda --test gpu_wave12c_merge -- --include-ignored --nocapture --test-threads=1` on the rig (one thread: the cost tests
//! must not share the GPU with the others).
use dsx::gpu::*;

const HD: usize = 512;
const RD: usize = 64;
const W: usize = 128;
/// splits a stream's partial slot holds (ATTN_SPLITS_MAIN)
const SLOTS: usize = 64;
const PACK: usize = 32;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// uniform in [0, 1)
    fn unif(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// uniform in (-scale, scale)
    fn sym(&mut self, scale: f32) -> f32 {
        (self.unif() * 2.0 - 1.0) * scale
    }
}

/// `BatchAttn` of batch32_kernels.cuh (`AttnDesc` of gpumodel/batch.rs): three pointers, four ints, 40 bytes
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
const _: () = assert!(std::mem::size_of::<BatchAttn>() == 40 && std::mem::size_of::<[BatchAttn; PACK]>() == 1280);

fn bytes_of(d: &[BatchAttn]) -> Vec<u8> {
    // SAFETY: BatchAttn is repr(C) with no padding (3 x 8 + 4 x 4 bytes)
    unsafe { std::slice::from_raw_parts(d.as_ptr() as *const u8, std::mem::size_of_val(d)) }.to_vec()
}

fn freqs() -> Vec<f32> {
    (0..RD / 2).map(|p| 1.0f32 / 10000f32.powf(p as f32 / (RD / 2) as f32)).collect()
}

/// shape: 0 random maxima, 1 the last split holds the maximum, 2 splits that attend nothing (m = -1e30, l = 0) and m = -inf (stream 0 attends nothing at all)
fn partials(b: usize, h: usize, s: &[usize], shape: u32, ld: usize, rng: &mut Rng) -> Vec<f32> {
    let zs = h * (HD + 2);
    // garbage in every slot first: the splits past S must not be read
    let mut part: Vec<f32> = (0..b * ld).map(|_| rng.sym(3.0)).collect();
    for t in 0..b {
        for z in 0..s[t] {
            for hh in 0..h {
                let p = &mut part[t * ld + z * zs + hh * (HD + 2)..][..HD + 2];
                for v in p[..HD].iter_mut() {
                    *v = rng.sym(1.0);
                }
                let (mut m, mut l) = (rng.sym(6.0), rng.unif() * 20.0);
                if shape == 1 {
                    m = -5.0 + 0.5 * z as f32 + 0.001 * hh as f32;
                }
                if shape == 2 && (t == 0 || z % 3 == 0) {
                    (m, l) = (-1e30, 0.0);
                    p[..HD].fill(0.0);
                } else if shape == 2 && z % 5 == 1 {
                    (m, l) = (f32::NEG_INFINITY, 0.0);
                }
                (p[HD], p[HD + 1]) = (m, l);
            }
        }
    }
    part
}

fn bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[test]
fn merge_is_the_original() {
    let g = Gpu::new(0).unwrap();
    let (old, new) = (
        g.kernel("sparse_attn_merge_rf_batch").unwrap(),
        g.kernel("sparse_attn_merge_rf_batch12c").unwrap(),
    );
    let mut rng = Rng(0x2468_ace0_1357_9bdf);
    let freqs = g.upload(&freqs()).unwrap();
    let mut cases = 0;
    for b in [1usize, 4, 8, 16, 32] {
        let h = if b <= 8 { 64 } else { 8 };
        let sinks = g.upload(&(0..h).map(|_| rng.sym(2.0)).collect::<Vec<f32>>()).unwrap();
        let mut runs: Vec<(Vec<usize>, u32)> = vec![];
        for s in [1usize, 2, 4, 7, 8, 9, 16, 17, 33, 64] {
            runs.push((vec![s; b], 0));
        }
        for s in [2usize, 9, 64] {
            runs.push((vec![s; b], 1));
            runs.push((vec![s; b], 2));
        }
        for _ in 0..3 {
            runs.push(((0..b).map(|_| 1 + (rng.next() % SLOTS as u64) as usize).collect(), (rng.next() % 3) as u32));
        }
        for (s, shape) in runs {
            let s_max = *s.iter().max().unwrap();
            for ld in [SLOTS * h * (HD + 2), s_max * h * (HD + 2)] {
                let part = g.upload(&partials(b, h, &s, shape, ld, &mut rng)).unwrap();
                let descs: Vec<BatchAttn> = (0..b)
                    .map(|t| BatchAttn {
                        s: s[t] as i32,
                        pos: (rng.next() % 300_000) as i32,
                        ..Default::default()
                    })
                    .collect();
                let dd = g.upload(&descs).unwrap();
                let (o_old, o_new) = (g.alloc_zeroed(b * h * HD * 4).unwrap(), g.alloc_zeroed(b * h * HD * 4).unwrap());
                for (k, o) in [(old, &o_old), (new, &o_new)] {
                    g.launch(
                        k,
                        (b as u32, h as u32, 1),
                        (HD / 2) as u32,
                        0,
                        &[
                            Arg::P(part.ptr),
                            Arg::I(ld as i32),
                            Arg::P(sinks.ptr),
                            Arg::P(o.ptr),
                            Arg::I(h as i32),
                            Arg::I(HD as i32),
                            Arg::P(freqs.ptr),
                            Arg::I(RD as i32),
                            Arg::P(dd.ptr),
                        ],
                    )
                    .unwrap();
                }
                g.sync().unwrap();
                let (want, got): (Vec<f32>, Vec<f32>) = (g.download(o_old.ptr, b * h * HD).unwrap(), g.download(o_new.ptr, b * h * HD).unwrap());
                if !bits(&want, &got) {
                    let i = (0..want.len()).find(|&i| want[i].to_bits() != got[i].to_bits()).unwrap();
                    panic!(
                        "B={b} H={h} S={s:?} shape {shape} ld {ld}: output word {i} (stream {}, head {}): old {:#010x}, new {:#010x}",
                        i / (h * HD),
                        i / HD % h,
                        want[i].to_bits(),
                        got[i].to_bits()
                    );
                }
                cases += 1;
            }
        }
    }
    eprintln!("merge: {cases} launches of both kernels, every output word identical");
}

#[test]
fn descriptors_as_an_argument_are_the_upload() {
    let g = Gpu::new(0).unwrap();
    let (old, new) = (g.kernel("kv_norm_rope_store_batch").unwrap(), g.kernel("kv_norm_rope_store_batch12c").unwrap());
    let mut rng = Rng(0x0f1e_2d3c_4b5a_6978);
    let freqs = g.upload(&freqs()).unwrap();
    let kvw = g.upload(&(0..HD).map(|_| 0.5 + rng.unif()).collect::<Vec<f32>>()).unwrap();
    for b in [1usize, 2, 3, 8, 9, 17, 32] {
        let kv_in: Vec<f32> = (0..b * HD).map(|_| rng.sym(1.0)).collect();
        let (kv_old, kv_new) = (g.upload(&kv_in).unwrap(), g.upload(&kv_in).unwrap());
        // per stream: a window ring for each run (the same words), a position anywhere in the ring, fake pointers the kernel never follows
        let rings: Vec<Vec<u16>> = (0..b).map(|_| (0..W * HD).map(|_| rng.next() as u16).collect()).collect();
        let (ring_old, ring_new): (Vec<Buf>, Vec<Buf>) = (
            rings.iter().map(|r| g.upload(r).unwrap()).collect(),
            rings.iter().map(|r| g.upload(r).unwrap()).collect(),
        );
        let desc = |t: usize, win: u64, pos: i32| BatchAttn {
            win,
            comp: 0xC0DE_0000 + 16 * t as u64,
            comp_idx: 0x1D_0000 + 4 * t as u64,
            k: t as i32,
            s: 1 + (t % 64) as i32,
            pos,
            pad: 0xBEEF_0000u32 as i32 + t as i32,
        };
        let pos: Vec<i32> = (0..b).map(|_| (rng.next() % 100_000) as i32).collect();
        let d_old: Vec<BatchAttn> = (0..b).map(|t| desc(t, ring_old[t].ptr, pos[t])).collect();
        let d_new: Vec<BatchAttn> = (0..b).map(|t| desc(t, ring_new[t].ptr, pos[t])).collect();
        // the original: the descriptors uploaded, then the window store
        let dd = g.upload(&d_old).unwrap();
        g.launch(
            old,
            (b as u32, 1, 1),
            1024,
            0,
            &[
                Arg::P(kv_old.ptr),
                Arg::P(kvw.ptr),
                Arg::I(HD as i32),
                Arg::F(1e-6),
                Arg::P(freqs.ptr),
                Arg::I(RD as i32),
                Arg::P(dd.ptr),
                Arg::I(W as i32),
            ],
        )
        .unwrap();
        // Wave 12C: the descriptors as the argument, the device copy sentinel-filled so a block that does not store its descriptor shows
        let mut pk = [BatchAttn::default(); PACK];
        pk[..b].copy_from_slice(&d_new);
        let dev = g.upload(&vec![0xABu8; (b + 3) * 40]).unwrap();
        g.launch(
            new,
            (b as u32, 1, 1),
            1024,
            0,
            &[
                Arg::P(kv_new.ptr),
                Arg::P(kvw.ptr),
                Arg::I(HD as i32),
                Arg::F(1e-6),
                Arg::P(freqs.ptr),
                Arg::I(RD as i32),
                Arg::Raw(pk.as_ptr() as usize),
                Arg::P(dev.ptr),
                Arg::I(W as i32),
            ],
        )
        .unwrap();
        g.sync().unwrap();
        let (x_old, x_new): (Vec<f32>, Vec<f32>) = (g.download(kv_old.ptr, b * HD).unwrap(), g.download(kv_new.ptr, b * HD).unwrap());
        assert!(bits(&x_old, &x_new), "B={b}: normalized kv rows differ");
        for t in 0..b {
            let (r_old, r_new): (Vec<u16>, Vec<u16>) = (g.download(ring_old[t].ptr, W * HD).unwrap(), g.download(ring_new[t].ptr, W * HD).unwrap());
            assert!(r_old == r_new, "B={b}: window ring of stream {t} differs");
        }
        let mut want = vec![0xABu8; (b + 3) * 40];
        want[..b * 40].copy_from_slice(&bytes_of(&d_new));
        let got: Vec<u8> = g.download(dev.ptr, (b + 3) * 40).unwrap();
        assert!(
            got == want,
            "B={b}: the descriptors on the device differ from the ones passed (or a descriptor past B was written)"
        );
    }
}

/// Microseconds a call of `f` takes on the stream: the median over `n` runs of `reps` back to back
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

#[test]
#[ignore]
fn merge_cost() {
    let g = Gpu::new(0).unwrap();
    let (old, new) = (
        g.kernel("sparse_attn_merge_rf_batch").unwrap(),
        g.kernel("sparse_attn_merge_rf_batch12c").unwrap(),
    );
    let mut rng = Rng(0x1357_9bdf_2468_ace1);
    let (h, freqs) = (64usize, g.upload(&freqs()).unwrap());
    let sinks = g.upload(&(0..h).map(|_| rng.sym(2.0)).collect::<Vec<f32>>()).unwrap();
    for b in [1usize, 4, 8] {
        for s in [8usize, 9, 16, 40] {
            let ld = SLOTS * h * (HD + 2);
            let part = g.upload(&partials(b, h, &vec![s; b], 0, ld, &mut rng)).unwrap();
            let dd = g
                .upload(
                    &(0..b)
                        .map(|t| BatchAttn {
                            s: s as i32,
                            pos: 100 + t as i32,
                            ..Default::default()
                        })
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            let o = g.alloc_zeroed(b * h * HD * 4).unwrap();
            let run = |k: Kernel| {
                median_us(&g, 50, 40, || {
                    g.launch(
                        k,
                        (b as u32, h as u32, 1),
                        (HD / 2) as u32,
                        0,
                        &[
                            Arg::P(part.ptr),
                            Arg::I(ld as i32),
                            Arg::P(sinks.ptr),
                            Arg::P(o.ptr),
                            Arg::I(h as i32),
                            Arg::I(HD as i32),
                            Arg::P(freqs.ptr),
                            Arg::I(RD as i32),
                            Arg::P(dd.ptr),
                        ],
                    )
                    .unwrap()
                })
            };
            let (t_old, t_new) = (run(old), run(new));
            eprintln!(
                "B {b} S {s}: merge {t_old:.1} us a call, 12c {t_new:.1} us ({:.2}x); over 40 layers {:.2} ms against {:.2} ms, saved {:.2} ms",
                t_old / t_new,
                t_old * 40.0 / 1e3,
                t_new * 40.0 / 1e3,
                (t_old - t_new) * 40.0 / 1e3
            );
        }
    }
}

#[test]
#[ignore]
fn descriptor_cost() {
    let g = Gpu::new(0).unwrap();
    let (old, new) = (g.kernel("kv_norm_rope_store_batch").unwrap(), g.kernel("kv_norm_rope_store_batch12c").unwrap());
    let mut rng = Rng(0x9bdf_1357_ace0_2469);
    let freqs = g.upload(&freqs()).unwrap();
    let kvw = g.upload(&(0..HD).map(|_| 0.5 + rng.unif()).collect::<Vec<f32>>()).unwrap();
    // an expert's raw bytes on their way to the device, as `begin_swap` copies them on the side stream (3 copies of ~1 MB)
    let mut swap_src = HostBuf::new(3 << 20).unwrap();
    swap_src.as_mut_slice::<u8>().fill(1);
    let swap_dst = g.alloc(3 << 20).unwrap();
    for b in [4usize, 8] {
        let kv = g.upload(&(0..b * HD).map(|_| rng.sym(1.0)).collect::<Vec<f32>>()).unwrap();
        let rings: Vec<Buf> = (0..b).map(|_| g.alloc_zeroed(W * HD * 2).unwrap()).collect();
        let d: Vec<BatchAttn> = (0..b)
            .map(|t| BatchAttn {
                win: rings[t].ptr,
                pos: 100 + t as i32,
                s: 8,
                ..Default::default()
            })
            .collect();
        // the layer's descriptors in pinned staging, as `attn_stage` holds them
        let mut stage = HostBuf::new(PACK * 40).unwrap();
        stage.as_mut_slice::<BatchAttn>()[..b].copy_from_slice(&d);
        let dd = g.alloc_zeroed(PACK * 40).unwrap();
        let mut pk = [BatchAttn::default(); PACK];
        pk[..b].copy_from_slice(&d);
        for swap in [false, true] {
            let layer = |packed: bool| {
                median_us(&g, 50, 40, || {
                    if swap {
                        let s = swap_src.as_slice::<u8>();
                        g.htod_side(swap_dst.ptr, &s[..1 << 20]).unwrap();
                    }
                    if packed {
                        g.launch(
                            new,
                            (b as u32, 1, 1),
                            1024,
                            0,
                            &[
                                Arg::P(kv.ptr),
                                Arg::P(kvw.ptr),
                                Arg::I(HD as i32),
                                Arg::F(1e-6),
                                Arg::P(freqs.ptr),
                                Arg::I(RD as i32),
                                Arg::Raw(pk.as_ptr() as usize),
                                Arg::P(dd.ptr),
                                Arg::I(W as i32),
                            ],
                        )
                        .unwrap();
                    } else {
                        g.htod(dd.ptr, &stage.as_slice::<BatchAttn>()[..b]).unwrap();
                        g.launch(
                            old,
                            (b as u32, 1, 1),
                            1024,
                            0,
                            &[
                                Arg::P(kv.ptr),
                                Arg::P(kvw.ptr),
                                Arg::I(HD as i32),
                                Arg::F(1e-6),
                                Arg::P(freqs.ptr),
                                Arg::I(RD as i32),
                                Arg::P(dd.ptr),
                                Arg::I(W as i32),
                            ],
                        )
                        .unwrap();
                    }
                })
            };
            let (t_old, t_new) = (layer(false), layer(true));
            g.side_sync().unwrap();
            eprintln!(
                "B {b}, {}: descriptor upload + window store {t_old:.1} us a layer, as the launch's argument {t_new:.1} us; over 40 layers {:.2} ms against {:.2} ms, saved {:.2} ms",
                if swap {
                    "with a 1 MB copy on the side stream before every layer"
                } else {
                    "alone"
                },
                t_old * 40.0 / 1e3,
                t_new * 40.0 / 1e3,
                (t_old - t_new) * 40.0 / 1e3
            );
        }
    }
}
