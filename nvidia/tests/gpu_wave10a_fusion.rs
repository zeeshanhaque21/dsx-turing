#![cfg(feature = "cuda")]
//! Wave 10A on the device (kernels in nvidia/src/kernels/wave10a_kernels.cuh and `repack_expert` in expert_fast.cuh): each fused launch of a batched decode
//! step against the launches it replaces, byte for byte, and what a layer's worth of them costs.
//!
//! * `fused_launches_are_the_unfused_ones`: hc_part_fin, hc_pre_norm_act_rows, rms_act_f16, round_act_f16, swiglu_act_f16 and combine_post_rows at B = 1..32
//!   over plain and edge-case data (zeros, subnormals, +-2^126, inf, NaN), every output buffer compared as raw words, hc_part_fin's counters back at zero.
//! * `repack_expert_is_the_original`: the coalesced repack against `repack_expert_ref` (the original kernel) for every type it moves, a source 2 bytes off 4-byte
//!   alignment included.
//! * `layer_cost` (ignored: `-- --ignored --nocapture`): per layer and over 43 layers, the unfused launches of the step against the fused ones at B = 4 and 8.
//! * `step_beside_side_stream_repack` (ignored): the same fused layer timed with expert repacks queued on the side stream, for DSX_SWAP_LOWPRI=0 against 1.
use dsx::gpu::*;

// Maya-XS shapes (a layer of the batched step at B <= 32)
const DIM: usize = 5120;
const HCD: usize = 4 * DIM;
const QLORA: usize = 1536;
const OA_ROWS: usize = 8192;
const INTER: usize = 2304;
const S: usize = 8;
// the exchange layout (kernels/dsx.cu XCH_*)
const XCH_X: usize = 4096;
const XCH_MAX_BATCH: usize = 32;

fn slot(dim: usize) -> usize {
    XCH_MAX_BATCH * 4 * dim
}
fn y_aux(j: usize, dim: usize) -> usize {
    XCH_X + (2 + j) * slot(dim)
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
    fn normal(&mut self, scale: f32) -> f32 {
        ((0..12).map(|_| self.unif()).sum::<f32>() - 6.0) * scale
    }
    /// kind 0: plain; 1: with zeros, subnormals, huge values; 2: also inf and NaN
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
        self.normal(scale)
    }
    fn vec(&mut self, n: usize, scale: f32, kind: u32) -> Vec<f32> {
        (0..n).map(|_| self.val(scale, kind)).collect()
    }
}

fn words(g: &Gpu, b: &Buf, n: usize) -> Vec<u32> {
    g.download::<u32>(b.ptr, n).unwrap()
}

fn same(what: &str, a: &[u32], b: &[u32]) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
        panic!("{what}: word {i} of {}: unfused {:#010x}, fused {:#010x}", a.len(), a[i], b[i]);
    }
}

/// the f16 rows of q6k_act_f16_75 for `t` rows of `ldx` and its t f32 scales behind them, in words
fn act_words(t: usize, ldx: usize) -> usize {
    (t * ldx * 2 + t * 4) / 4
}

struct K {
    hc_part: Kernel,
    hc_reduce: Kernel,
    hc_finish_w: Kernel,
    hc_part_fin: Kernel,
    hc_pre_norm_rows: Kernel,
    hc_pre_norm_act_rows: Kernel,
    rmsnorm: Kernel,
    rms_act_f16: Kernel,
    round_bf16: Kernel,
    round_act_f16: Kernel,
    swiglu: Kernel,
    swiglu_act_f16: Kernel,
    act: Kernel,
    combine_experts: Kernel,
    hc_add_post_rows: Kernel,
    hc_post: Kernel,
    combine_post_rows: Kernel,
}

impl K {
    fn new(g: &Gpu) -> K {
        let k = |n: &str| g.kernel(n).unwrap();
        K {
            hc_part: k("hc_part"),
            hc_reduce: k("hc_reduce"),
            hc_finish_w: k("hc_finish_w"),
            hc_part_fin: k("hc_part_fin"),
            hc_pre_norm_rows: k("hc_pre_norm_rows"),
            hc_pre_norm_act_rows: k("hc_pre_norm_act_rows"),
            rmsnorm: k("rmsnorm"),
            rms_act_f16: k("rms_act_f16"),
            round_bf16: k("round_bf16"),
            round_act_f16: k("round_act_f16"),
            swiglu: k("swiglu"),
            swiglu_act_f16: k("swiglu_act_f16"),
            act: k("q6k_act_f16_75"),
            combine_experts: k("combine_experts"),
            hc_add_post_rows: k("hc_add_post_rows"),
            hc_post: k("hc_post"),
            combine_post_rows: k("combine_post_rows"),
        }
    }
}

/// One batch size's buffers, the step's: both paths run on copies of the same inputs
struct Bufs {
    b: usize,
    fnw: Buf,
    scale: Buf,
    base: Buf,
    h: Buf,
    part: Buf,
    mix: Buf,
    cnt: Buf,
    w: Buf,
    x: Buf,
    act: Buf,
    qr: Buf,
    wq: Buf,
    r: Buf,
    g: Buf,
    u: Buf,
    hm: Buf,
    a: Buf,
    out0: Buf,
    xch: Buf,
    prev: Buf,
    post_mix: Buf,
}

impl Bufs {
    fn new(g: &Gpu, b: usize, rng: &mut Rng, kind: u32) -> Bufs {
        let up = |v: &[f32]| g.upload(v).unwrap();
        let xch_bytes = XCH_X + 6 * slot(DIM);
        let xch = g.alloc(xch_bytes).unwrap();
        g.htod_sync(xch.ptr, &rng.vec(xch_bytes / 4, 2.0, kind.min(1))).unwrap();
        Bufs {
            b,
            fnw: up(&rng.vec(24 * HCD, 0.05, 0)),
            scale: up(&rng.vec(3, 0.5, 0)),
            base: up(&rng.vec(24, 0.5, 0)),
            h: up(&rng.vec(b * HCD, 1.0, kind)),
            part: g.alloc_zeroed(b * 25 * S * 4).unwrap(),
            mix: g.alloc_zeroed(b * 24 * 4).unwrap(),
            cnt: g.alloc_zeroed(b * 4).unwrap(),
            w: up(&rng.vec(DIM, 1.0, 0)),
            x: g.alloc_zeroed(b * DIM * 4).unwrap(),
            act: g.alloc_zeroed(b * (2 * OA_ROWS + 4)).unwrap(),
            qr: up(&rng.vec(b * QLORA, 2.0, kind)),
            wq: up(&rng.vec(QLORA, 1.0, 0)),
            r: up(&rng.vec(b * OA_ROWS, 2.0, kind)),
            g: up(&rng.vec(b * INTER, 3.0, kind)),
            u: up(&rng.vec(b * INTER, 3.0, kind)),
            hm: g.alloc_zeroed(b * INTER * 4).unwrap(),
            a: up(&rng.vec(b * DIM, 1.0, kind)),
            out0: up(&rng.vec(b * DIM, 1.0, kind)),
            xch,
            prev: up(&rng.vec(b * 24, 0.5, 0)),
            post_mix: up(&rng.vec(b * 24, 0.5, 0)),
        }
    }
}

const EPS: f32 = 1e-6;
const HC_EPS: f32 = 1e-6;
const ITERS: i32 = 20;
const LIM: f32 = 7.0;

fn l(g: &Gpu, k: Kernel, grid: (u32, u32, u32), block: u32, args: &[Arg]) {
    g.launch(k, grid, block, 0, args).unwrap();
}

fn ceil(a: usize, b: usize) -> u32 {
    a.div_ceil(b) as u32
}

/// the step's mixes + pre-norm + the f16 conversion, unfused: hc_part, hc_reduce, hc_finish_w, hc_pre_norm_rows, q6k_act_f16_75
fn mixes_unfused(g: &Gpu, k: &K, s: &Bufs) {
    let b = s.b;
    l(g, k.hc_part, (25, b as u32, S as u32), 256, &[Arg::P(s.fnw.ptr), Arg::P(s.h.ptr), Arg::P(s.part.ptr), Arg::I(HCD as i32), Arg::I(S as i32)]);
    l(g, k.hc_reduce, (b as u32, 1, 1), 32, &[Arg::P(s.part.ptr), Arg::P(s.mix.ptr), Arg::I(HCD as i32), Arg::I(S as i32), Arg::F(EPS)]);
    l(g, k.hc_finish_w, (ceil(b, 4), 1, 1), 128, &[Arg::P(s.mix.ptr), Arg::P(s.scale.ptr), Arg::P(s.base.ptr), Arg::F(HC_EPS), Arg::I(ITERS), Arg::I(b as i32)]);
    l(g, k.hc_pre_norm_rows, (ceil(DIM, 1024), b as u32, 1), 1024, &[Arg::P(s.h.ptr), Arg::P(s.mix.ptr), Arg::P(s.x.ptr), Arg::P(s.w.ptr), Arg::I(DIM as i32), Arg::F(EPS), Arg::I(1)]);
    l(g, k.act, (b as u32, 1, 1), 256, &[Arg::P(s.x.ptr), Arg::P(s.act.ptr), Arg::I(DIM as i32)]);
}

fn mixes_fused(g: &Gpu, k: &K, s: &Bufs) {
    let b = s.b;
    l(
        g,
        k.hc_part_fin,
        (25, b as u32, S as u32),
        256,
        &[
            Arg::P(s.fnw.ptr), Arg::P(s.h.ptr), Arg::P(s.part.ptr), Arg::I(HCD as i32), Arg::I(S as i32), Arg::F(EPS), Arg::P(s.scale.ptr), Arg::P(s.base.ptr), Arg::F(HC_EPS), Arg::I(ITERS),
            Arg::P(s.mix.ptr), Arg::P(s.cnt.ptr),
        ],
    );
    l(g, k.hc_pre_norm_act_rows, (ceil(DIM, 1024), b as u32, 1), 1024, &[Arg::P(s.h.ptr), Arg::P(s.mix.ptr), Arg::P(s.x.ptr), Arg::P(s.w.ptr), Arg::I(DIM as i32), Arg::F(EPS), Arg::I(1), Arg::P(s.act.ptr)]);
}

/// q_a_norm + qr's f16 copy
fn qnorm_unfused(g: &Gpu, k: &K, s: &Bufs) {
    l(g, k.rmsnorm, (s.b as u32, 1, 1), 1024, &[Arg::P(s.qr.ptr), Arg::P(s.wq.ptr), Arg::P(s.qr.ptr), Arg::I(QLORA as i32), Arg::I(QLORA as i32), Arg::I(QLORA as i32), Arg::F(EPS), Arg::I(1)]);
    l(g, k.act, (s.b as u32, 1, 1), 256, &[Arg::P(s.qr.ptr), Arg::P(s.act.ptr), Arg::I(QLORA as i32)]);
}

fn qnorm_fused(g: &Gpu, k: &K, s: &Bufs) {
    l(g, k.rms_act_f16, (s.b as u32, 1, 1), 1024, &[Arg::P(s.qr.ptr), Arg::P(s.wq.ptr), Arg::P(s.qr.ptr), Arg::P(s.act.ptr), Arg::I(QLORA as i32), Arg::F(EPS), Arg::I(1)]);
}

/// o_a's rows rounded and their f16 copy
fn round_unfused(g: &Gpu, k: &K, s: &Bufs) {
    let nr = s.b * OA_ROWS;
    l(g, k.round_bf16, (ceil(nr, 256), 1, 1), 256, &[Arg::P(s.r.ptr), Arg::I(nr as i32)]);
    l(g, k.act, (s.b as u32, 1, 1), 256, &[Arg::P(s.r.ptr), Arg::P(s.act.ptr), Arg::I(OA_ROWS as i32)]);
}

fn round_fused(g: &Gpu, k: &K, s: &Bufs) {
    l(g, k.round_act_f16, (s.b as u32, 1, 1), 256, &[Arg::P(s.r.ptr), Arg::P(s.act.ptr), Arg::I(OA_ROWS as i32)]);
}

/// the shared expert's activation and its f16 copy
fn swiglu_unfused(g: &Gpu, k: &K, s: &Bufs) {
    l(g, k.swiglu, (ceil(INTER, 256), s.b as u32, 1), 256, &[Arg::P(s.g.ptr), Arg::P(s.u.ptr), Arg::I(INTER as i32), Arg::P(0), Arg::P(s.hm.ptr), Arg::I(INTER as i32), Arg::F(LIM)]);
    l(g, k.act, (s.b as u32, 1, 1), 256, &[Arg::P(s.hm.ptr), Arg::P(s.act.ptr), Arg::I(INTER as i32)]);
}

fn swiglu_fused(g: &Gpu, k: &K, s: &Bufs) {
    l(g, k.swiglu_act_f16, (s.b as u32, 1, 1), 256, &[Arg::P(s.g.ptr), Arg::P(s.u.ptr), Arg::I(INTER as i32), Arg::P(s.hm.ptr), Arg::P(s.act.ptr), Arg::I(INTER as i32), Arg::F(LIM)]);
}

/// the CPU's two deferred slots sit where aux GPUs 2 and 3 would (offsets only: the exchange here is a plain device buffer)
const CPU2: usize = 4;
const CPU3: usize = 5;

/// the end of the layer: combine_experts, the deferred experts' injection, the closing hc_post
fn combine_unfused(g: &Gpu, k: &K, s: &Bufs, cpu_mask: i32, n_aux: i32, inj: bool) {
    let b = s.b;
    let (c2, c3, inj_off) = (y_aux(CPU2 - 2, DIM) as i32, y_aux(CPU3 - 2, DIM) as i32, y_aux(1, DIM) as u64);
    if inj {
        l(g, k.hc_add_post_rows, (ceil(DIM, 256), b as u32, 1), 256, &[Arg::P(s.h.ptr), Arg::P(s.xch.ptr + inj_off), Arg::P(s.prev.ptr + 16), Arg::I(DIM as i32)]);
    }
    l(
        g,
        k.combine_experts,
        (ceil(b * DIM, 256), 1, 1),
        256,
        &[Arg::P(s.a.ptr), Arg::P(s.out0.ptr), Arg::P(s.xch.ptr), Arg::I(DIM as i32), Arg::I(cpu_mask), Arg::I(n_aux), Arg::I(b as i32), Arg::I(c2), Arg::I(c3)],
    );
    l(g, k.hc_post, (b as u32, 1, 1), 256, &[Arg::P(s.h.ptr), Arg::P(s.a.ptr), Arg::P(s.post_mix.ptr), Arg::I(DIM as i32)]);
}

fn combine_fused(g: &Gpu, k: &K, s: &Bufs, cpu_mask: i32, n_aux: i32, inj: bool) {
    let b = s.b;
    let (c2, c3) = (y_aux(CPU2 - 2, DIM) as i32, y_aux(CPU3 - 2, DIM) as i32);
    let inj_off = if inj { y_aux(1, DIM) as i32 } else { -1 };
    l(
        g,
        k.combine_post_rows,
        (ceil(DIM, 256), b as u32, 1),
        256,
        &[
            Arg::P(s.a.ptr), Arg::P(s.out0.ptr), Arg::P(s.xch.ptr), Arg::I(DIM as i32), Arg::I(cpu_mask), Arg::I(n_aux), Arg::I(c2), Arg::I(c3), Arg::P(s.h.ptr), Arg::I(inj_off), Arg::P(s.prev.ptr + 16),
            Arg::P(s.post_mix.ptr),
        ],
    );
}

#[test]
fn fused_launches_are_the_unfused_ones() {
    let g = Gpu::new(0).unwrap();
    let k = K::new(&g);
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for b in [1usize, 2, 3, 4, 7, 8, 9, 16, 32] {
        for kind in 0..3u32 {
            // both paths on copies of one set of inputs
            let seed = rng.0;
            let (u, f) = (Bufs::new(&g, b, &mut Rng(seed), kind), Bufs::new(&g, b, &mut Rng(seed), kind));
            // two layers in a row: hc_part_fin's counters must be back at zero after the first
            for layer in 0..2 {
                mixes_unfused(&g, &k, &u);
                mixes_fused(&g, &k, &f);
                g.sync().unwrap();
                same(&format!("B {b} kind {kind} layer {layer}: mixes"), &words(&g, &u.mix, b * 24), &words(&g, &f.mix, b * 24));
                same(&format!("B {b} kind {kind} layer {layer}: x"), &words(&g, &u.x, b * DIM), &words(&g, &f.x, b * DIM));
                same(&format!("B {b} kind {kind} layer {layer}: x f16 rows + scales"), &words(&g, &u.act, act_words(b, DIM)), &words(&g, &f.act, act_words(b, DIM)));
                same(&format!("B {b} kind {kind} layer {layer}: hc_part_fin's counters"), &vec![0u32; b], &words(&g, &f.cnt, b));
            }
            qnorm_unfused(&g, &k, &u);
            qnorm_fused(&g, &k, &f);
            g.sync().unwrap();
            same(&format!("B {b} kind {kind}: qr"), &words(&g, &u.qr, b * QLORA), &words(&g, &f.qr, b * QLORA));
            same(&format!("B {b} kind {kind}: qr f16"), &words(&g, &u.act, act_words(b, QLORA)), &words(&g, &f.act, act_words(b, QLORA)));
            round_unfused(&g, &k, &u);
            round_fused(&g, &k, &f);
            g.sync().unwrap();
            same(&format!("B {b} kind {kind}: o_a rows"), &words(&g, &u.r, b * OA_ROWS), &words(&g, &f.r, b * OA_ROWS));
            same(&format!("B {b} kind {kind}: o_a f16"), &words(&g, &u.act, act_words(b, OA_ROWS)), &words(&g, &f.act, act_words(b, OA_ROWS)));
            swiglu_unfused(&g, &k, &u);
            swiglu_fused(&g, &k, &f);
            g.sync().unwrap();
            same(&format!("B {b} kind {kind}: swiglu h"), &words(&g, &u.hm, b * INTER), &words(&g, &f.hm, b * INTER));
            same(&format!("B {b} kind {kind}: swiglu f16"), &words(&g, &u.act, act_words(b, INTER)), &words(&g, &f.act, act_words(b, INTER)));
            for (cpu_mask, n_aux, inj) in [(0, 0, false), (1, 1, false), (2, 0, true), (5, 1, true), (7, 2, true), (4, 2, false)] {
                combine_unfused(&g, &k, &u, cpu_mask, n_aux, inj);
                combine_fused(&g, &k, &f, cpu_mask, n_aux, inj);
                g.sync().unwrap();
                let what = format!("B {b} kind {kind} cpu_mask {cpu_mask} aux {n_aux} inj {inj}");
                same(&format!("{what}: a"), &words(&g, &u.a, b * DIM), &words(&g, &f.a, b * DIM));
                same(&format!("{what}: h"), &words(&g, &u.h, b * HCD), &words(&g, &f.h, b * HCD));
            }
        }
    }
}

/// repack_expert's types: (ggml id, bytes of 256 weights in the source, name)
const REPACK_TYPES: [(i32, usize, &str); 8] = [(10, 84, "Q2_K"), (18, 98, "IQ3_XXS"), (16, 66, "IQ2_XXS"), (19, 50, "IQ1_S"), (17, 74, "IQ2_XS"), (22, 82, "IQ2_S"), (8, 34 * 8, "Q8_0"), (11, 110, "Q3_K")];

#[test]
fn repack_expert_is_the_original() {
    let g = Gpu::new(0).unwrap();
    let (new, old) = (g.kernel("repack_expert").unwrap(), g.kernel("repack_expert_ref").unwrap());
    let mut rng = Rng(0x0fed_cba9_8765_4322);
    for (ty, bs, name) in REPACK_TYPES {
        for (rows, k) in [(1usize, 256usize), (3, 512), (255, 256), (256, 256), (257, 256), (1000, 512), (2048, DIM)] {
            let nb = rows * (k / 256);
            let bytes = nb * bs;
            let raw: Vec<u8> = (0..bytes + 8).map(|_| (rng.next() >> 24) as u8).collect();
            let src = g.alloc(bytes + 8).unwrap();
            g.htod_sync(src.ptr, &raw).unwrap();
            let blocks = if ty == 8 { rows * (k / 32) } else { nb };
            for off in [0u64, 2] {
                let (da, db) = (g.alloc(bytes + 16).unwrap(), g.alloc(bytes + 16).unwrap());
                for d in [&da, &db] {
                    g.htod_sync(d.ptr, &vec![0xAAu8; bytes + 16]).unwrap();
                }
                for (kern, dst) in [(old, &da), (new, &db)] {
                    g.launch(kern, (ceil(blocks, 256), 1, 1), 256, 0, &[Arg::I(ty), Arg::P(src.ptr + off), Arg::P(dst.ptr), Arg::I(rows as i32), Arg::I(k as i32)]).unwrap();
                }
                g.sync().unwrap();
                let (a, b): (Vec<u8>, Vec<u8>) = (g.download(da.ptr, bytes + 16).unwrap(), g.download(db.ptr, bytes + 16).unwrap());
                if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
                    panic!("{name} rows {rows} k {k} src+{off}: byte {i} of {}: original {:#04x}, new {:#04x}", a.len(), a[i], b[i]);
                }
            }
        }
    }
}

/// Median microseconds of one call of `f` (a layer's launches), over `n` timed calls
fn median_us(g: &Gpu, n: usize, mut f: impl FnMut()) -> f64 {
    for _ in 0..20 {
        f();
    }
    g.sync().unwrap();
    let mut v = vec![];
    for _ in 0..n {
        let (e0, e1) = (g.timed_event().unwrap(), g.timed_event().unwrap());
        g.record(e0, false).unwrap();
        f();
        g.record(e1, false).unwrap();
        g.sync().unwrap();
        v.push(g.elapsed_ms(e0, e1).unwrap() as f64 * 1e3);
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// one layer of the step's launches this wave touches (2 mixes + pre-norms, q_a_norm, o_a round, shared swiglu, the combine), unfused or fused
fn layer(g: &Gpu, k: &K, s: &Bufs, fused: bool) {
    for _ in 0..2 {
        if fused {
            mixes_fused(g, k, s);
        } else {
            mixes_unfused(g, k, s);
        }
    }
    if fused {
        qnorm_fused(g, k, s);
        round_fused(g, k, s);
        swiglu_fused(g, k, s);
        combine_fused(g, k, s, 3, 1, true);
    } else {
        qnorm_unfused(g, k, s);
        round_unfused(g, k, s);
        swiglu_unfused(g, k, s);
        combine_unfused(g, k, s, 3, 1, true);
    }
}

#[test]
#[ignore]
fn layer_cost() {
    let g = Gpu::new(0).unwrap();
    let k = K::new(&g);
    let mut rng = Rng(0x5555_aaaa_5555_aaab);
    for b in [4usize, 8] {
        let s = Bufs::new(&g, b, &mut rng, 0);
        let un = median_us(&g, 200, || layer(&g, &k, &s, false));
        let fu = median_us(&g, 200, || layer(&g, &k, &s, true));
        eprintln!(
            "B {b}: a layer's launches (2 mixes + pre-norms, q_a_norm, o_a round, shared swiglu, combine): unfused {un:.1} us (19 launches), fused {fu:.1} us (8), saved {:.1} us a layer, {:.2} ms over 43 layers",
            un - fu,
            (un - fu) * 43.0 / 1e3
        );
    }
}

#[test]
#[ignore]
fn step_beside_side_stream_repack() {
    let g = Gpu::new(0).unwrap();
    let k = K::new(&g);
    let repack = g.kernel("repack_expert").unwrap();
    let mut rng = Rng(0x7777_1111_7777_1112);
    let s = Bufs::new(&g, 8, &mut rng, 0);
    // an expert's matrix of IQ1_S: 2048 rows x 5120 (what `begin_swap` repacks, three times)
    let (rows, kk) = (2048usize, DIM);
    let bytes = rows * (kk / 256) * 50;
    let raw: Vec<u8> = (0..bytes).map(|_| (rng.next() >> 24) as u8).collect();
    let (src, dst) = (g.upload(&raw).unwrap(), g.alloc(bytes).unwrap());
    let quiet = median_us(&g, 100, || layer(&g, &k, &s, true));
    // a replacement is three repack launches on the side stream, queued while the layers run
    let loaded = median_us(&g, 100, || {
        for _ in 0..3 {
            g.launch_side(repack, (ceil(rows * (kk / 256), 256), 1, 1), 256, 0, &[Arg::I(19), Arg::P(src.ptr), Arg::P(dst.ptr), Arg::I(rows as i32), Arg::I(kk as i32)]).unwrap();
        }
        layer(&g, &k, &s, true);
    });
    g.side_sync().unwrap();
    let lowpri = std::env::var("DSX_SWAP_LOWPRI").map_or(true, |v| v != "0");
    eprintln!("DSX_SWAP_LOWPRI={}: a fused layer at B = 8 {quiet:.1} us alone, {loaded:.1} us with 3 IQ1_S repacks on the side stream ({:+.1} us)", lowpri as u8, loaded - quiet);
}
