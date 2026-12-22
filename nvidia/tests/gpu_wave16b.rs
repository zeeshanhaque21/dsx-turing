#![cfg(feature = "cuda")]
//! Wave 16B on the device: the batched attention's 16-bit split partials (`sparse_attn_tile75_batch16` +
//! `sparse_attn_merge_rf_batch12c16`: the split numerator normalized by the split's l stored as half, m and l still f32), the
//! spill-free tile pass loop (`sparse_attn_tile75_batch_ns` / `sparse_attn_tile75_batch16_ns`), and the 32-row split partition
//! the one-wave gate now takes at the 152-token B = 8 shapes. Kernels in nvidia/src/kernels/batch32_kernels.cuh; host switch
//! `DSX_WAVE16B` in gpumodel/batch.rs.
//!
//! * `part16_attention_parity`: tile + merge12c on f32 partials against tile16 + merge12c16 (half) and tile16b + merge12c16b
//!   (bfloat16): merged output `o` nrms against the f32 path asserted below 1e-3 for half (bf16 printed), all finite; and
//!   the partial buffer: (m, l) bit-identical to the f32 tile's, the stored half exactly half(acc * (1 / l)) bit for bit.
//! * `part16_edge_cases`: large logits (scale 40), zero rows, negative rows, rows of +-400, all-invalid rows (l = 0,
//!   m = -1e30), S = 1, S = 64 with garbage in the split slots past S: finite outputs, no NaN / Inf in the partials, half
//!   output within 1e-3 of the f32 path; shapes that attend nothing match.
//! * `merge16_edge_partials_parity`: `sparse_attn_merge_rf_batch12c16` (and 16b) against `sparse_attn_merge_rf_batch12c` on
//!   crafted partials with the same math (f32 numerator = 16-bit value * l_z): random maxima, the maximum in the last split,
//!   splits that attend nothing (m = -1e30, l = 0), m = -inf, garbage past S, S = 1..64, B = 1 / 8.
//! * `spill_free_tile_is_the_original`: `sparse_attn_tile75_batch_ns` / `sparse_attn_tile75_batch16_ns` partial buffers
//!   bit-identical to the originals' at single-pass (16-row splits) and two-pass (32-row splits) shapes.
//! * `split32_partition_parity`: 32-row splits against 16-row at rows 640 / 320 / 224 / 128 (the 152-token B = 8 row counts
//!   221..228 and 314..329), f32 and half partials, original and spill-free tile: nrms below 2e-3 as tests/gpu_wave14a.rs.
//! * `attention_tile_merge_cost` (ignored: `-- --ignored --nocapture`): microseconds of tile and merge a layer at B = 1, 4, 8
//!   for the 152-token shapes (rows 128, 224, 320) and 640 rows, 16-row and 32-row splits, f32 and half partials, original
//!   and spill-free tile.
//!
//! `cargo test --release --features cuda --test gpu_wave16b -- --include-ignored --nocapture --test-threads=1` on the rig.
use dsx::gpu::*;
use half::{bf16, f16};

const HD: usize = 512;
const RD: usize = 64;
const W: usize = 128;
/// splits a stream's partial slot holds (ATTN_SPLITS_MAIN)
const SLOTS: usize = 64;

/// The tests of this file share one GPU and the cost test times kernels: each takes this lock first.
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
const _: () = assert!(std::mem::size_of::<BatchAttn>() == 40);

fn freqs() -> Vec<f32> {
    (0..RD / 2).map(|p| 1.0f32 / 10000f32.powf(p as f32 / (RD / 2) as f32)).collect()
}

/// relative L2 difference ||a - b|| / ||b||
fn nrms(a: &[f32], b: &[f32]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let d = x as f64 - y as f64;
        num += d * d;
        den += (y as f64) * (y as f64);
    }
    (num / den.max(1e-30)).sqrt() as f32
}

/// Which split-partial layout and kernel pair a run uses: f32 (base), half (PART 1) or bfloat16 (PART 2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Part {
    F32,
    F16,
    Bf16,
}

impl Part {
    /// bytes of one (split, head) partial row
    fn row_bytes(self, hd: usize) -> usize {
        if self == Part::F32 { (hd + 2) * 4 } else { hd * 2 + 8 }
    }
}

/// The tile and merge kernels of `part`; `ns` selects the spill-free tile (float and half layouts only).
fn kernels(g: &Gpu, part: Part, ns: bool) -> (Kernel, Kernel) {
    let tile = match (part, ns) {
        (Part::F32, false) => "sparse_attn_tile75_batch",
        (Part::F32, true) => "sparse_attn_tile75_batch_ns",
        (Part::F16, false) => "sparse_attn_tile75_batch16",
        (Part::F16, true) => "sparse_attn_tile75_batch16_ns",
        (Part::Bf16, false) => "sparse_attn_tile75_batch16b",
        (Part::Bf16, true) => panic!("no bfloat16 spill-free tile kernel"),
    };
    let merge = match part {
        Part::F32 => "sparse_attn_merge_rf_batch12c",
        Part::F16 => "sparse_attn_merge_rf_batch12c16",
        Part::Bf16 => "sparse_attn_merge_rf_batch12c16b",
    };
    (g.kernel(tile).unwrap(), g.kernel(merge).unwrap())
}

/// `part_ld` of a stream's split slot: floats for the f32 layout (`SLOTS * h * (hd + 2)`), bytes for the 16-bit layouts
/// (`SLOTS * h * (hd * 2 + 8)`).
fn part_ld_of(part: Part, h: usize, hd: usize) -> usize {
    match part {
        Part::F32 => SLOTS * h * (hd + 2),
        _ => SLOTS * h * (hd * 2 + 8),
    }
}

/// bytes of `b` streams' split slots
fn part_bytes(part: Part, part_ld: usize, b: usize) -> usize {
    b * part_ld * if part == Part::F32 { 4 } else { 1 }
}

/// Attention inputs for one launch: per stream a window ring, a compressed cache of `ks[t]` rows, window and compressed row
/// indices, queries and sinks. `mode`: 0 random rows, 1 zero rows, 2 negative rows, 3 rows of +-400, 4 every row index -1
/// (nothing attends: l = 0, m = -1e30).
struct AttnFixture {
    q: Buf,
    wi: Buf,
    win: Vec<Buf>,
    comp: Vec<Buf>,
    ci: Vec<Buf>,
    sinks: Buf,
    freqs: Buf,
}

impl AttnFixture {
    fn new(g: &Gpu, rng: &mut Rng, b: usize, h: usize, ks: &[usize], mode: u32) -> Self {
        let q: Vec<f32> = (0..b * h * HD).map(|_| rng.sym(2.0)).collect();
        let q = g.upload(&q).unwrap();
        let mut wi = vec![-1i32; b * 256];
        let (mut win, mut comp, mut ci) = (vec![], vec![], vec![]);
        for t in 0..b {
            for i in 0..W {
                // a permuted ring order, with a few invalid slots
                wi[t * 256 + i] = if mode == 4 || (i * 7 + t) % 23 == 0 { -1 } else { ((i * 7 + t) % W) as i32 };
            }
            let row = |rng: &mut Rng| -> bf16 {
                match mode {
                    1 => bf16::from_f32(0.0),
                    2 => bf16::from_f32(-0.5 - rng.unif() * 2.0),
                    3 => bf16::from_f32(rng.sym(400.0)),
                    _ => bf16::from_f32(rng.sym(2.0)),
                }
            };
            let wv: Vec<bf16> = (0..W * HD).map(|_| row(rng)).collect();
            win.push(g.upload(&wv).unwrap());
            if ks[t] > 0 {
                let cv: Vec<bf16> = (0..ks[t] * HD).map(|_| row(rng)).collect();
                let civ: Vec<i32> = (0..ks[t]).map(|i| if mode == 4 || i % 29 == 0 { -1 } else { i as i32 }).collect();
                comp.push(g.upload(&cv).unwrap());
                ci.push(g.upload(&civ).unwrap());
            } else {
                comp.push(g.alloc_zeroed(4).unwrap());
                ci.push(g.alloc_zeroed(4).unwrap());
            }
        }
        let wi = g.upload(&wi).unwrap();
        let sinks = g.upload(&(0..h).map(|_| rng.sym(2.0)).collect::<Vec<f32>>()).unwrap();
        let freqs = g.upload(&freqs()).unwrap();
        AttnFixture { q, wi, win, comp, ci, sinks, freqs }
    }

    fn descs(&self, b: usize, ks: &[usize], ss: &[usize], pos0: i32) -> Vec<BatchAttn> {
        (0..b)
            .map(|t| BatchAttn {
                win: self.win[t].ptr,
                comp: if ks[t] > 0 { self.comp[t].ptr } else { 0 },
                comp_idx: if ks[t] > 0 { self.ci[t].ptr } else { 0 },
                k: ks[t] as i32,
                s: ss[t] as i32,
                pos: pos0 + t as i32,
                pad: 0,
            })
            .collect()
    }
}

/// Garbage words to fill a partial buffer's split slots past S: a quiet-NaN pattern, so any read past S shows.
fn garbage_bytes(n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity((n + 3) / 4 * 4);
    for i in 0..(n + 3) / 4 {
        v.extend_from_slice(&(0x7FC0_0000u32 | (i as u32 & 0xff)).to_le_bytes());
    }
    v.truncate(n);
    v
}

/// Launch `part`'s tile + merge for `b` streams and `s` splits each (output [b][h][hd]) and return `(o, part, part_ld)`.
/// `garbage` prefills the partial buffer (the split slots past S stay garbage through the tile launch).
fn run_attn(
    g: &Gpu,
    f: &AttnFixture,
    b: usize,
    h: usize,
    ks: &[usize],
    ss: &[usize],
    pos0: i32,
    part_kind: Part,
    ns: bool,
    scale: f32,
    garbage: bool,
) -> (Vec<f32>, Buf, usize) {
    let (tile, merge) = kernels(g, part_kind, ns);
    g.bind();
    let _ = g.set_smem_carveout(tile, 100);
    let descs = g.upload(&f.descs(b, ks, ss, pos0)).unwrap();
    let part_ld = part_ld_of(part_kind, h, HD);
    let nbytes = part_bytes(part_kind, part_ld, b);
    let part = if garbage {
        g.upload(&garbage_bytes(nbytes)).unwrap()
    } else {
        g.alloc_zeroed(nbytes).unwrap()
    };
    let o = g.alloc_zeroed(b * h * HD * 4).unwrap();
    let s_max = *ss.iter().max().unwrap() as u32;
    g.launch(
        tile,
        (b as u32, (h / 16) as u32, s_max),
        256,
        0,
        &[
            Arg::P(f.q.ptr),
            Arg::P(f.wi.ptr),
            Arg::I(256),
            Arg::I(W as i32),
            Arg::P(part.ptr),
            Arg::I(part_ld as i32),
            Arg::P(descs.ptr),
            Arg::I(h as i32),
            Arg::I(HD as i32),
            Arg::F(scale),
        ],
    )
    .unwrap();
    g.launch(
        merge,
        (b as u32, h as u32, 1),
        (HD / 2) as u32,
        0,
        &[
            Arg::P(part.ptr),
            Arg::I(part_ld as i32),
            Arg::P(f.sinks.ptr),
            Arg::P(o.ptr),
            Arg::I(h as i32),
            Arg::I(HD as i32),
            Arg::P(f.freqs.ptr),
            Arg::I(RD as i32),
            Arg::P(descs.ptr),
        ],
    )
    .unwrap();
    g.sync().unwrap();
    (g.download(o.ptr, b * h * HD).unwrap(), part, part_ld)
}

/// Launch only `part_kind`'s tile kernel for `b` streams and `s` splits each and return the partial buffer image.
fn run_tile_only(g: &Gpu, f: &AttnFixture, b: usize, h: usize, ks: &[usize], ss: &[usize], pos0: i32, part_kind: Part, ns: bool, scale: f32) -> (Vec<u8>, usize) {
    let (tile, _) = kernels(g, part_kind, ns);
    g.bind();
    let _ = g.set_smem_carveout(tile, 100);
    let descs = g.upload(&f.descs(b, ks, ss, pos0)).unwrap();
    let part_ld = part_ld_of(part_kind, h, HD);
    let nbytes = part_bytes(part_kind, part_ld, b);
    // every byte starts as garbage: only the slots the kernel writes may differ from it
    let part = g.upload(&garbage_bytes(nbytes)).unwrap();
    let s_max = *ss.iter().max().unwrap() as u32;
    g.launch(
        tile,
        (b as u32, (h / 16) as u32, s_max),
        256,
        0,
        &[
            Arg::P(f.q.ptr),
            Arg::P(f.wi.ptr),
            Arg::I(256),
            Arg::I(W as i32),
            Arg::P(part.ptr),
            Arg::I(part_ld as i32),
            Arg::P(descs.ptr),
            Arg::I(h as i32),
            Arg::I(HD as i32),
            Arg::F(scale),
        ],
    )
    .unwrap();
    g.sync().unwrap();
    (g.download(part.ptr, nbytes).unwrap(), part_ld)
}

/// One (split, head) row of a f32 partial buffer: `v` (hd floats), `m`, `l`.
fn f32_row(raw: &[f32], part_ld: usize, h: usize, hd: usize, t: usize, z: usize, hh: usize) -> (Vec<f32>, f32, f32) {
    let base = t * part_ld + (z * h + hh) * (hd + 2);
    (raw[base..base + hd].to_vec(), raw[base + hd], raw[base + hd + 1])
}

/// One (split, head) row of a 16-bit partial buffer: the 16-bit numerators decoded to f32, `m`, `l`.
fn part16_row(raw: &[u8], part_ld: usize, h: usize, hd: usize, t: usize, z: usize, hh: usize, kind: Part) -> (Vec<f32>, f32, f32) {
    let rbytes = hd * 2 + 8;
    let base = t * part_ld + (z * h + hh) * rbytes;
    let mut v = Vec::with_capacity(hd);
    for d in 0..hd {
        let b = [raw[base + 2 * d], raw[base + 2 * d + 1]];
        v.push(match kind {
            Part::F16 => f16::from_le_bytes(b).to_f32(),
            Part::Bf16 => bf16::from_le_bytes(b).to_f32(),
            Part::F32 => unreachable!(),
        });
    }
    let m = f32::from_le_bytes(raw[base + hd * 2..base + hd * 2 + 4].try_into().unwrap());
    let l = f32::from_le_bytes(raw[base + hd * 2 + 4..base + hd * 2 + 8].try_into().unwrap());
    (v, m, l)
}

/// The 16-bit word stored for `x` by `__floats2half2_rn` / `__floats2bfloat162_rn` (round to nearest even)
fn to16_bits(x: f32, kind: Part) -> u16 {
    match kind {
        Part::F16 => f16::from_f32(x).to_bits(),
        Part::Bf16 => bf16::from_f32(x).to_bits(),
        Part::F32 => unreachable!(),
    }
}

/// Assert the 16-bit partial buffer `raw` is exactly the f32 tile's (m, l) and its 16-bit numerator the f32 numerator times
/// `1 / l` rounded to 16 bits. Rows past `s` (garbage) are ignored.
fn check_part16_store(raw32: &[f32], ld32: usize, raw16: &[u8], ld16: usize, b: usize, h: usize, s: usize, kind: Part, what: &str) {
    for t in 0..b {
        for z in 0..s {
            for hh in 0..h {
                let (acc, m, l) = f32_row(raw32, ld32, h, HD, t, z, hh);
                let base32 = t * ld32 + (z * h + hh) * (HD + 2);
                let rbytes = HD * 2 + 8;
                let base16 = t * ld16 + (z * h + hh) * rbytes;
                let m16 = f32::from_le_bytes(raw16[base16 + HD * 2..base16 + HD * 2 + 4].try_into().unwrap());
                let l16 = f32::from_le_bytes(raw16[base16 + HD * 2 + 4..base16 + HD * 2 + 8].try_into().unwrap());
                assert!(
                    m.to_bits() == m16.to_bits() && l.to_bits() == l16.to_bits(),
                    "{what} t {t} z {z} h {hh}: m, l differ: f32 ({m}, {l}) vs 16-bit ({m16}, {l16})"
                );
                let inv = if l > 0.0 { 1.0f32 / l } else { 0.0 };
                for d in 0..HD {
                    let want = to16_bits(acc[d] * inv, kind);
                    let got = u16::from_le_bytes([raw16[base16 + 2 * d], raw16[base16 + 2 * d + 1]]);
                    if want != got {
                        assert!(false, "{what} t {t} z {z} h {hh} d {d}: stored {got:#06x} != {kind:?}(acc / l) {want:#06x} (acc {})", acc[d]);
                    }
                }
                assert!(raw32[base32].is_finite() || raw32[base32].is_nan());
            }
        }
    }
}

/// Assert every 16-bit value and m, l of the rows z < S in the buffer are finite.
fn assert_part16_finite(raw: &[u8], ld: usize, b: usize, h: usize, s: usize, kind: Part, what: &str) {
    for t in 0..b {
        for z in 0..s {
            for hh in 0..h {
                let (v, m, l) = part16_row(raw, ld, h, HD, t, z, hh, kind);
                assert!(m.is_finite() && l.is_finite(), "{what} t {t} z {z} h {hh}: m/l non-finite ({m}, {l})");
                for (d, &x) in v.iter().enumerate() {
                    assert!(x.is_finite(), "{what} t {t} z {z} h {hh} d {d}: stored value non-finite ({x})");
                }
            }
        }
    }
}

/// nrms of the 16-bit numerators against the f32 tile's acc / l over every (stream, split < s, head, dim).
fn partial_nrms(raw32: &[f32], ld32: usize, raw16: &[u8], ld16: usize, b: usize, h: usize, s: usize, kind: Part) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for t in 0..b {
        for z in 0..s {
            for hh in 0..h {
                let (acc, _m, l) = f32_row(raw32, ld32, h, HD, t, z, hh);
                let (v16, _, _) = part16_row(raw16, ld16, h, HD, t, z, hh, kind);
                let inv = if l > 0.0 { 1.0f64 / l as f64 } else { 0.0 };
                for d in 0..HD {
                    let want = acc[d] as f64 * inv;
                    let e = v16[d] as f64 - want;
                    num += e * e;
                    den += want * want;
                }
            }
        }
    }
    (num / den.max(1e-300)).sqrt() as f32
}

/// The merge's sum before its epilogue rounding (`x = a / L`): `get(t, z, h)` returns `(v, m, l)` of a split. With `normalized`
/// the stored numerator is acc / l (its weight is l_z * f_z), else it is acc (weight f_z), as `sparse_attn_merge_rf_batch12c16` /
/// `...12c` and the bodies in batch32_kernels.cuh run them (computed here in f64).
fn merged_values(b: usize, h: usize, s: usize, sinks: &[f32], normalized: bool, get: &dyn Fn(usize, usize, usize) -> (Vec<f32>, f32, f32)) -> Vec<f32> {
    let mut out = vec![0f32; b * h * HD];
    for t in 0..b {
        for hh in 0..h {
            let mut rows = Vec::with_capacity(s);
            let mut m = -1e30f32;
            for z in 0..s {
                let r = get(t, z, hh);
                m = m.max(r.1);
                rows.push(r);
            }
            let mut lsum = (sinks[hh] as f64 - m as f64).exp();
            let mut a = vec![0f64; HD];
            for (v, mz, l) in &rows {
                let f = (*mz as f64 - m as f64).exp();
                let w = if normalized { *l as f64 * f } else { f };
                lsum += *l as f64 * f;
                for d in 0..HD {
                    a[d] += v[d] as f64 * w;
                }
            }
            if lsum > 0.0 {
                for d in 0..HD {
                    out[(t * h + hh) * HD + d] = (a[d] / lsum) as f32;
                }
            }
        }
    }
    out
}

/// nrms of the pre-fake-FP8 merged values (a / L) of the 16-bit partials against the f32 tile's.
fn prequant_nrms(raw32: &[f32], ld32: usize, raw16: &[u8], ld16: usize, b: usize, h: usize, s: usize, sinks: &[f32], kind: Part) -> f32 {
    let ref_v = merged_values(b, h, s, sinks, false, &|t, z, hh| f32_row(raw32, ld32, h, HD, t, z, hh));
    let got_v = merged_values(b, h, s, sinks, true, &|t, z, hh| part16_row(raw16, ld16, h, HD, t, z, hh, kind));
    nrms(&got_v, &ref_v)
}

#[test]
fn part16_attention_parity() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping part16 attention parity on sm_{}", g.arch);
        return;
    }
    let mut rng = Rng(0x16b0_0001_5eed_0001);
    let (h, scale) = (64usize, 1.0f32 / (HD as f32).sqrt());
    // (K, 16-row splits, 32-row splits): rows 128, 224, 320, 640
    let shapes: &[(usize, usize, usize)] = &[(0, 8, 4), (96, 14, 7), (192, 20, 10), (512, 40, 20)];
    let (mut wp16, mut wpbf, mut wq16, mut wqbf, mut wo16, mut wobf) = (0f32, 0f32, 0f32, 0f32, 0f32, 0f32);
    for &(k, s16, s32) in shapes {
        for b in [1usize, 4, 8] {
            let ks = vec![k; b];
            let f = AttnFixture::new(&g, &mut rng, b, h, &ks, 0);
            let sinks: Vec<f32> = g.download(f.sinks.ptr, h).unwrap();
            for s in [s16, s32] {
                let ss = vec![s; b];
                let (o_ref, part_ref, ld32) = run_attn(&g, &f, b, h, &ks, &ss, 37, Part::F32, false, scale, false);
                let (o_f16, part_f16, ld16) = run_attn(&g, &f, b, h, &ks, &ss, 37, Part::F16, false, scale, false);
                let (o_bf, part_bf, ldbf) = run_attn(&g, &f, b, h, &ks, &ss, 37, Part::Bf16, false, scale, false);
                for (nm, o) in [("f32", &o_ref), ("half", &o_f16), ("bf16", &o_bf)] {
                    assert!(o.iter().all(|x| x.is_finite()), "B {b} rows {} s {s}: {nm} output non-finite", W + k);
                }
                let raw32: Vec<f32> = g.download(part_ref.ptr, ld32 * b).unwrap();
                let raw16: Vec<u8> = g.download(part_f16.ptr, ld16 * b).unwrap();
                let rawbf: Vec<u8> = g.download(part_bf.ptr, ldbf * b).unwrap();
                let (p16, pbf) = (partial_nrms(&raw32, ld32, &raw16, ld16, b, h, s, Part::F16), partial_nrms(&raw32, ld32, &rawbf, ldbf, b, h, s, Part::Bf16));
                let (q16, qbf) = (
                    prequant_nrms(&raw32, ld32, &raw16, ld16, b, h, s, &sinks, Part::F16),
                    prequant_nrms(&raw32, ld32, &rawbf, ldbf, b, h, s, &sinks, Part::Bf16),
                );
                let (n16, nbf) = (nrms(&o_f16, &o_ref), nrms(&o_bf, &o_ref));
                wp16 = wp16.max(p16);
                wpbf = wpbf.max(pbf);
                wq16 = wq16.max(q16);
                wqbf = wqbf.max(qbf);
                wo16 = wo16.max(n16);
                wobf = wobf.max(nbf);
                eprintln!(
                    "B {b} rows {} s {s}: partial nrms half {p16:.3e} bf16 {pbf:.3e}; merged a/L nrms half {q16:.3e} bf16 {qbf:.3e}; output o nrms half {n16:.3e} bf16 {nbf:.3e}",
                    W + k
                );
                assert!(p16 <= 1e-3, "B {b} rows {} s {s}: half partial nrms {p16:.3e} > 1e-3", W + k);
                assert!(q16 <= 1e-3, "B {b} rows {} s {s}: half merged a/L nrms {q16:.3e} > 1e-3", W + k);
                if b == 1 {
                    // the stored partials: m, l bit-identical; the half exactly __float2half_rn(acc * (1 / l))
                    check_part16_store(&raw32, ld32, &raw16, ld16, b, h, s, Part::F16, "parity");
                    check_part16_store(&raw32, ld32, &rawbf, ldbf, b, h, s, Part::Bf16, "parity");
                }
            }
        }
    }
    eprintln!(
        "part16 parity: worst partial nrms half {wp16:.3e} bf16 {wpbf:.3e}; worst merged a/L nrms half {wq16:.3e} bf16 {wqbf:.3e}; worst output o nrms half {wo16:.3e} bf16 {wobf:.3e}"
    );
}

#[test]
fn part16_edge_cases() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping part16 edge cases on sm_{}", g.arch);
        return;
    }
    let mut rng = Rng(0x16b0_0002_5eed_0002);
    let (h, scale) = (64usize, 1.0f32 / (HD as f32).sqrt());
    let (b, k) = (2usize, 96usize);
    let ks = [k; 2];
    // (name, fixture mode, scale, splits): the tile shapes of the tests above with edge content
    let cases: &[(&str, u32, f32, usize)] = &[
        ("large logits (scale 40)", 0, 40.0, 14),
        ("zero rows", 1, scale, 14),
        ("negative rows", 2, scale, 14),
        ("rows of +-400", 3, scale, 14),
        ("all rows invalid (l = 0, m = -1e30)", 4, scale, 14),
        ("S = 1", 0, scale, 1),
        ("S = 64 (slot limit, empty splits, garbage past S)", 0, scale, 64),
    ];
    for &(name, mode, sc, s) in cases {
        let f = AttnFixture::new(&g, &mut rng, b, h, &ks, mode);
        let sinks: Vec<f32> = g.download(f.sinks.ptr, h).unwrap();
        let ss = vec![s; b];
        let (o_ref, part_ref, ld32) = run_attn(&g, &f, b, h, &ks, &ss, 5, Part::F32, false, sc, true);
        let (o_f16, part_f16, ld16) = run_attn(&g, &f, b, h, &ks, &ss, 5, Part::F16, false, sc, true);
        let (o_bf, part_bf, ldbf) = run_attn(&g, &f, b, h, &ks, &ss, 5, Part::Bf16, false, sc, true);
        assert!(o_ref.iter().all(|x| x.is_finite()), "{name}: f32 output non-finite");
        assert!(o_f16.iter().all(|x| x.is_finite()), "{name}: half output non-finite");
        assert!(o_bf.iter().all(|x| x.is_finite()), "{name}: bf16 output non-finite");
        let raw16: Vec<u8> = g.download(part_f16.ptr, ld16 * b).unwrap();
        let rawbf: Vec<u8> = g.download(part_bf.ptr, ldbf * b).unwrap();
        let raw32: Vec<f32> = g.download(part_ref.ptr, ld32 * b).unwrap();
        assert_part16_finite(&raw16, ld16, b, h, s, Part::F16, name);
        assert_part16_finite(&rawbf, ldbf, b, h, s, Part::Bf16, name);
        // the empty splits (S = 64 on 224 rows) store zeros and m, l = (-1e30, 0) in both layouts
        if s == 64 {
            for t in 0..b {
                for z in 0..s {
                    let (acc, m, l) = f32_row(&raw32, ld32, h, HD, t, z, 0);
                    let (v16, m16, l16) = part16_row(&raw16, ld16, h, HD, t, z, 0, Part::F16);
                    if z >= 14 {
                        assert!(acc.iter().all(|&x| x == 0.0) && v16.iter().all(|&x| x == 0.0), "{name}: empty split z {z} not zero");
                        assert_eq!((m.to_bits(), l.to_bits()), (m16.to_bits(), l16.to_bits()), "{name}: empty split z {z} m/l");
                    }
                }
            }
        }
        check_part16_store(&raw32, ld32, &raw16, ld16, b, h, s, Part::F16, name);
        check_part16_store(&raw32, ld32, &rawbf, ldbf, b, h, s, Part::Bf16, name);
        let (p16, pbf) = (partial_nrms(&raw32, ld32, &raw16, ld16, b, h, s, Part::F16), partial_nrms(&raw32, ld32, &rawbf, ldbf, b, h, s, Part::Bf16));
        let (q16, qbf) = (
            prequant_nrms(&raw32, ld32, &raw16, ld16, b, h, s, &sinks, Part::F16),
            prequant_nrms(&raw32, ld32, &rawbf, ldbf, b, h, s, &sinks, Part::Bf16),
        );
        let (n16, nbf) = (nrms(&o_f16, &o_ref), nrms(&o_bf, &o_ref));
        eprintln!("{name}: partial nrms half {p16:.3e} bf16 {pbf:.3e}; merged a/L nrms half {q16:.3e} bf16 {qbf:.3e}; output o nrms half {n16:.3e} bf16 {nbf:.3e}");
        assert!(p16 <= 1e-3, "{name}: half partial nrms {p16:.3e} > 1e-3");
        assert!(q16 <= 1e-3, "{name}: half merged a/L nrms {q16:.3e} > 1e-3");
        if mode == 4 || mode == 1 {
            assert!(n16 == 0.0 && nbf == 0.0, "{name}: outputs should be identical (f16 {n16:.3e}, bf16 {nbf:.3e})");
        }
    }
}

/// Craft the same partials in the f32 and 16-bit layouts for one merge launch: returns
/// `(part32 for half, part16 bytes, part32 for bf16, partbf bytes, ld32, ld16)`. Each f32 numerator is the 16-bit value of its
/// own layout times l_z (f32), so the f32 merge and the 16-bit merge sum the same terms before rounding; split slots past `s`
/// hold garbage. shape: 0 random maxima, 1 the maximum in the last split, 2 splits that attend nothing (m = -1e30, l = 0),
/// splits with m = -inf and stream 0 attending nothing at all.
#[allow(clippy::type_complexity)]
fn crafted_partials(b: usize, h: usize, s: &[usize], shape: u32, rng: &mut Rng) -> (Vec<f32>, Vec<u8>, Vec<f32>, Vec<u8>, usize, usize) {
    let ld32 = SLOTS * h * (HD + 2);
    let ld16 = SLOTS * h * (HD * 2 + 8);
    let mut p32h = vec![f32::from_bits(0x7FC0_0000); b * ld32];
    let mut p32b = vec![f32::from_bits(0x7FC0_0000); b * ld32];
    let mut p16 = garbage_bytes(b * ld16);
    let mut pbf = garbage_bytes(b * ld16);
    let rbytes = HD * 2 + 8;
    let (zs32, zs16) = (h * (HD + 2), h * rbytes);
    for t in 0..b {
        for z in 0..s[t] {
            for hh in 0..h {
                let (mut m, mut l) = (rng.sym(6.0), rng.unif() * 20.0);
                let mut v: Vec<f32> = (0..HD).map(|_| rng.sym(3.0)).collect();
                if shape == 1 {
                    m = -5.0 + 0.5 * z as f32 + 0.001 * hh as f32;
                }
                if shape == 2 && (t == 0 || z % 3 == 0) {
                    (m, l) = (-1e30, 0.0);
                    v.fill(0.0);
                } else if shape == 2 && z % 5 == 1 {
                    (m, l) = (f32::NEG_INFINITY, 0.0);
                    v.fill(0.0);
                }
                let base32 = t * ld32 + z * zs32 + hh * (HD + 2);
                let base16 = t * ld16 + z * zs16 + hh * rbytes;
                for d in 0..HD {
                    let h16 = f16::from_f32(v[d]);
                    let hbf = bf16::from_f32(v[d]);
                    p32h[base32 + d] = h16.to_f32() * l;
                    p32b[base32 + d] = hbf.to_f32() * l;
                    let w16 = h16.to_bits().to_le_bytes();
                    let wbf = hbf.to_bits().to_le_bytes();
                    p16[base16 + 2 * d] = w16[0];
                    p16[base16 + 2 * d + 1] = w16[1];
                    pbf[base16 + 2 * d] = wbf[0];
                    pbf[base16 + 2 * d + 1] = wbf[1];
                }
                for (p, base) in [(&mut p32h as &mut [f32], base32), (&mut p32b as &mut [f32], base32)] {
                    p[base + HD] = m;
                    p[base + HD + 1] = l;
                }
                for pb in [&mut p16, &mut pbf] {
                    pb[base16 + HD * 2..base16 + HD * 2 + 4].copy_from_slice(&m.to_le_bytes());
                    pb[base16 + HD * 2 + 4..base16 + HD * 2 + 8].copy_from_slice(&l.to_le_bytes());
                }
            }
        }
    }
    (p32h, p16, p32b, pbf, ld32, ld16)
}

#[test]
fn merge16_edge_partials_parity() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping merge16 parity on sm_{}", g.arch);
        return;
    }
    let (old, new, newb) = (
        g.kernel("sparse_attn_merge_rf_batch12c").unwrap(),
        g.kernel("sparse_attn_merge_rf_batch12c16").unwrap(),
        g.kernel("sparse_attn_merge_rf_batch12c16b").unwrap(),
    );
    let mut rng = Rng(0x16b0_0003_5eed_0003);
    let freqs = g.upload(&freqs()).unwrap();
    let mut worst = (0f32, 0f32);
    for b in [1usize, 8] {
        let h = 64usize;
        let sinks = g.upload(&(0..h).map(|_| rng.sym(2.0)).collect::<Vec<f32>>()).unwrap();
        for s in [1usize, 2, 3, 8, 9, 20, 64] {
            for shape in [0u32, 1, 2] {
                if shape == 2 && s < 3 {
                    continue;
                }
                let ss = vec![s; b];
                let (p32h, p16, p32b, pbf, ld32, ld16) = crafted_partials(b, h, &ss, shape, &mut rng);
                let (d32h, d16, d32b, dbf) = (g.upload(&p32h).unwrap(), g.upload(&p16).unwrap(), g.upload(&p32b).unwrap(), g.upload(&pbf).unwrap());
                let descs: Vec<BatchAttn> = (0..b)
                    .map(|_t| BatchAttn {
                        s: s as i32,
                        pos: (rng.next() % 300_000) as i32,
                        ..Default::default()
                    })
                    .collect();
                let dd = g.upload(&descs).unwrap();
                let outs: Vec<Buf> = (0..4).map(|_| g.alloc_zeroed(b * h * HD * 4).unwrap()).collect();
                let launch = |k: Kernel, ptr: u64, ld: usize, o: &Buf| {
                    g.launch(
                        k,
                        (b as u32, h as u32, 1),
                        (HD / 2) as u32,
                        0,
                        &[
                            Arg::P(ptr),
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
                };
                launch(old, d32h.ptr, ld32, &outs[0]);
                launch(new, d16.ptr, ld16, &outs[1]);
                launch(old, d32b.ptr, ld32, &outs[2]);
                launch(newb, dbf.ptr, ld16, &outs[3]);
                g.sync().unwrap();
                let o: Vec<Vec<f32>> = outs.iter().map(|o| g.download(o.ptr, b * h * HD).unwrap()).collect();
                assert!(o[1].iter().all(|x| x.is_finite()) && o[3].iter().all(|x| x.is_finite()), "B {b} S {s} shape {shape}: merge16 non-finite");
                let (n16, nbf) = (nrms(&o[1], &o[0]), nrms(&o[3], &o[2]));
                worst = (worst.0.max(n16), worst.1.max(nbf));
                eprintln!("merge16 B {b} S {s} shape {shape}: half nrms {n16:.3e}, bf16 nrms {nbf:.3e}");
                assert!(n16 <= 1e-3, "B {b} S {s} shape {shape}: merge16 nrms {n16:.3e} > 1e-3");
                assert!(nbf <= 1e-3, "B {b} S {s} shape {shape}: merge16b nrms {nbf:.3e} > 1e-3");
            }
        }
    }
    eprintln!("merge16 parity: worst half nrms {:.3e}, worst bf16 nrms {:.3e}", worst.0, worst.1);
}
#[test]
fn spill_free_tile_is_the_original() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping spill-free tile parity on sm_{}", g.arch);
        return;
    }
    let mut rng = Rng(0x16b0_0004_5eed_0004);
    let (h, scale) = (64usize, 1.0f32 / (HD as f32).sqrt());
    // (K, splits, passes): single-pass 16-row splits and two-pass 32-row splits (rows > 32 * splits)
    let cases: &[(usize, usize)] = &[(0, 8), (96, 14), (96, 7), (192, 20), (192, 10), (512, 40), (512, 20), (512, 64)];
    for b in [1usize, 4, 8] {
        for &(k, s) in cases {
            let ks = vec![k; b];
            let ss = vec![s; b];
            let f = AttnFixture::new(&g, &mut rng, b, h, &ks, 0);
            for part in [Part::F32, Part::F16] {
                let (old, _) = run_tile_only(&g, &f, b, h, &ks, &ss, 11, part, false, scale);
                let (new, _) = run_tile_only(&g, &f, b, h, &ks, &ss, 11, part, true, scale);
                if old != new {
                    let i = (0..old.len()).find(|&i| old[i] != new[i]).unwrap();
                    panic!("B {b} rows {} s {s} {part:?}: spill-free tile differs at byte {i}: {:#04x} != {:#04x}", W + k, old[i], new[i]);
                }
            }
        }
    }
    eprintln!("spill-free tile: partial buffers bit-identical to the originals at {} shapes, B 1/4/8, f32 and half partials", cases.len());
}

#[test]
fn split32_partition_parity() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping split32 parity on sm_{}", g.arch);
        return;
    }
    let mut rng = Rng(0x16b0_0005_5eed_0005);
    let (h, b, scale) = (64usize, 4usize, 1.0f32 / (HD as f32).sqrt());
    // rows = W + K: 640, 320, 224, 128; 16-row splits s16 and 32-row splits s32 = ceil(rows / 32)
    let cases: &[(usize, usize, usize)] = &[(512, 40, 20), (192, 20, 10), (96, 14, 7), (0, 8, 4)];
    for &(k, s16, s32) in cases {
        let ks = vec![k; b];
        let f = AttnFixture::new(&g, &mut rng, b, h, &ks, 0);
        let sinks: Vec<f32> = g.download(f.sinks.ptr, h).unwrap();
        for (name, part, ns) in [("f32", Part::F32, false), ("f32ns", Part::F32, true), ("f16", Part::F16, false), ("f16ns", Part::F16, true)] {
            let (o16, p16, ld16) = run_attn(&g, &f, b, h, &ks, &vec![s16; b], 37, part, ns, scale, false);
            let (o32, p32, ld32) = run_attn(&g, &f, b, h, &ks, &vec![s32; b], 37, part, ns, scale, false);
            let fin = o16.iter().chain(o32.iter()).all(|x| x.is_finite());
            let err = nrms(&o32, &o16);
            // the merged a / L before the fake-FP8 epilogue (whose coarse rounding turns a 1e-4 shift into ~4e-3 on `o` for
            // half partials: the boundary crossings, see part16_attention_parity)
            let cmp = |pbuf: &Buf, ld: usize, s: usize| -> Vec<f32> {
                if part == Part::F32 {
                    let raw: Vec<f32> = g.download(pbuf.ptr, ld * b).unwrap();
                    merged_values(b, h, s, &sinks, false, &|t, z, hh| f32_row(&raw, ld, h, HD, t, z, hh))
                } else {
                    let raw: Vec<u8> = g.download(pbuf.ptr, ld * b).unwrap();
                    merged_values(b, h, s, &sinks, true, &|t, z, hh| part16_row(&raw, ld, h, HD, t, z, hh, part))
                }
            };
            let err_pre = nrms(&cmp(&p32, ld32, s32), &cmp(&p16, ld16, s16));
            eprintln!("rows {} (K {k}) {name}: 32-row splits S={s32} against 16-row S={s16}: merged a/L nrms {err_pre:.3e}, output o nrms {err:.3e}, finite {fin}", W + k);
            assert!(fin, "K {k} {name}: non-finite attention output");
            assert!(err_pre < 1e-3, "K {k} {name}: 32-row partition deviates from the 16-row partition in merged a/L: nrms {err_pre:.3e}");
            if part == Part::F32 {
                // same bound as tests/gpu_wave14a.rs on the f32 partials' output
                assert!(err < 2e-3, "K {k} {name}: 32-row partition output nrms {err:.3e}");
            }
        }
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
fn attention_tile_merge_cost() {
    let (_one_at_a_time, g) = gpu0();
    if g.arch != 75 {
        println!("skipping attention cost on sm_{}", g.arch);
        return;
    }
    let mut rng = Rng(0x16b0_0006_5eed_0006);
    let (h, scale) = (64usize, 1.0f32 / (HD as f32).sqrt());
    // 152-token prompt shapes (ratio-2 layers rows 221..228, ratio-1 layers rows 314..329, ratio-0 rows 128) and 640 rows
    let shapes: &[(&str, usize, usize, usize)] = &[
        ("152tok-128", 0, 8, 4),
        ("152tok-224", 96, 14, 7),
        ("152tok-320", 192, 20, 10),
        ("640row", 512, 40, 20),
    ];
    for b in [1usize, 4, 8] {
        for &(name, k, s16, s32) in shapes {
            let ks = vec![k; b];
            let f = AttnFixture::new(&g, &mut rng, b, h, &ks, 0);
            for s in [s16, s32] {
                let descs = g.upload(&f.descs(b, &ks, &vec![s; b], 37)).unwrap();
                let o = g.alloc_zeroed(b * h * HD * 4).unwrap();
                for (vname, part, ns) in [("f32", Part::F32, false), ("f32ns", Part::F32, true), ("f16", Part::F16, false), ("f16ns", Part::F16, true)] {
                    let (tile, merge) = kernels(&g, part, ns);
                    g.bind();
                    let _ = g.set_smem_carveout(tile, 100);
                    let part_ld = part_ld_of(part, h, HD);
                    let part_buf = g.alloc_zeroed(part_bytes(part, part_ld, b)).unwrap();
                    let tile_f = || {
                        g.launch(
                            tile,
                            (b as u32, (h / 16) as u32, s as u32),
                            256,
                            0,
                            &[
                                Arg::P(f.q.ptr),
                                Arg::P(f.wi.ptr),
                                Arg::I(256),
                                Arg::I(W as i32),
                                Arg::P(part_buf.ptr),
                                Arg::I(part_ld as i32),
                                Arg::P(descs.ptr),
                                Arg::I(h as i32),
                                Arg::I(HD as i32),
                                Arg::F(scale),
                            ],
                        )
                        .unwrap()
                    };
                    let merge_f = || {
                        g.launch(
                            merge,
                            (b as u32, h as u32, 1),
                            (HD / 2) as u32,
                            0,
                            &[
                                Arg::P(part_buf.ptr),
                                Arg::I(part_ld as i32),
                                Arg::P(f.sinks.ptr),
                                Arg::P(o.ptr),
                                Arg::I(h as i32),
                                Arg::I(HD as i32),
                                Arg::P(f.freqs.ptr),
                                Arg::I(RD as i32),
                                Arg::P(descs.ptr),
                            ],
                        )
                        .unwrap()
                    };
                    let tt = median_us(&g, 21, 10, || tile_f());
                    let tm = median_us(&g, 21, 10, || merge_f());
                    let both = median_us(&g, 21, 10, || {
                        tile_f();
                        merge_f();
                    });
                    let part_mb = b as f64 * s as f64 * h as f64 * part.row_bytes(HD) as f64 / 1e6;
                    eprintln!(
                        "B {b} {name} S {s} {vname}: tile {tt:.1} us + merge {tm:.1} us = {both:.1} us a layer ({part_mb:.1} MB partials); x40 {:.2} ms",
                        both * 40.0 / 1e3
                    );
                }
            }
        }
    }
}
