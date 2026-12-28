//! GPU-1-resident DSpark speculative drafter (`mtp.*`) for `Fitq2CudaModel`.
//!
//! Because FITQ2 splits layers `0..20` onto GPU 0 and `20..40` + `lm_head` onto GPU 1,
//! all three DSpark target layers (`[37, 38, 39]`) and `lm_head` live on GPU 1 already:
//! zero cross-GPU copies for residuals, hidden states, or logits.
//!
//! Reuses the existing `dsx.cu` kernels on `m.g1.gpu` and `m.run_lm_head_f32` (no duplicate
//! `lm_head` copy in VRAM). Expert slot caching (`--dspark-slots`, default 16 of 128) keeps
//! VRAM overhead around ~1.8 GiB on GPU 1 instead of 8.0 GiB.

use anyhow::{Context, Result};
use dsx_core::gguf::GType;
use dsx_core::model::Mat;
use dsx_core::safetensors::SafeTensors;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::fitq2_cuda::{CudaState, Fitq2CudaModel, TapCapture, VerifySnap};
use crate::gpu::{Arg, Buf, Gpu, Kernel};
use crate::numerics::Rope;
use crate::spec::SpecControl;

const ATTN_SPLITS: usize = 32;
const MAX_DRAFT_BATCH: usize = 8;
const MH_ROWS: usize = 64;
const SWAP_EVERY: usize = 16;
const SWAP_MAX: usize = 2;

const DSPARK_KERNELS: &[&str] = &[
    "rmsnorm",
    "rope_pos",
    "kv_norm_rope_store",
    "hc_dots_t",
    "hc_finish_w",
    "hc_pre",
    "hc_post",
    "sparse_attn_tile",
    "sparse_attn_merge",
    "fake_fp8",
    "fake_fp8_copy",
    "round_bf16",
    "gemv_bf16",
    "gemv_bf16_sk",
    "gemv_f32",
    "gemv_f32_sk",
    "gemv_fp4",
    "gemv_fp4_sel",
    "gemv_fp8b32",
    "gemv_fp8b32_o",
    "gemv_f16",
    "gemv_f16_sk",
    "router_topk",
    "swiglu",
    "dsp_count",
    "dsp_moe_sum",
    "dsp_gather_bf16",
    "dsp_argmax_add",
];

struct DMat {
    buf: Buf,
    scale: Option<Buf>,
    ty: GType,
    rows: usize,
    cols: usize,
    act_fp8: bool,
}

impl DMat {
    fn ptrs(&self, r0: usize) -> (u64, u64) {
        let rb = self.ty.row_bytes(self.cols);
        // FP8: one scale row per 32 weight rows; FP4: one per weight row
        let srow = if self.ty == GType::Fp4 { r0 } else { r0 / 32 };
        let w = self.buf.ptr + (r0 * rb) as u64;
        let s = self.scale.as_ref().map_or(0, |b| b.ptr + (srow * (self.cols / 32)) as u64);
        (w, s)
    }
}

struct DLayer {
    attn_norm: Buf,
    ffn_norm: Buf,
    q_a: DMat,
    q_a_norm: Buf,
    q_b: DMat,
    kv: DMat,
    kv_norm: Buf,
    o_a: DMat,
    o_b: DMat,
    sinks: Buf,
    hc_attn: (DMat, Buf, Buf),
    hc_ffn: (DMat, Buf, Buf),
    gate_w: DMat,
    gate_bias: Buf,
    host: Vec<[Mat; 3]>,
    slots: Vec<[DMat; 3]>,
    slot_of: Vec<Option<usize>>,
    who: Vec<usize>,
    wtab_h: [Vec<u64>; 3],
    stab_h: [Vec<u64>; 3],
    wtab: [Buf; 3],
    stab: [Buf; 3],
    sh: [DMat; 3],
    ring: Buf,
}

struct Bufs {
    h: Buf,
    x: Buf,
    mix_a: Buf,
    mix_f: Buf,
    qr: Buf,
    q: Buf,
    kv: Buf,
    blk: Buf,
    o: Buf,
    r: Buf,
    a: Buf,
    sh_out: Buf,
    pos: Buf,
    win_idx: Buf,
    blk_idx: Buf,
    rl: Buf,
    sel: Buf,
    wts: Buf,
    eg: Buf,
    eu: Buf,
    eh: Buf,
    ey: Buf,
    xq: Buf,
    ehq: Buf,
    toks: Buf,
    embs: Buf,
    mtab: Buf,
    logits: Buf,
    bias: Buf,
    mh: Buf,
    mx: Buf,
    kvo: Buf,
    actq: Buf,
    attn_part: Buf,
    freqs0: Buf,
}

pub struct Fitq2Dspark {
    k: HashMap<&'static str, Kernel>,
    layers: Vec<DLayer>,
    main_proj: DMat,
    main_norm: Buf,
    norm: Buf,
    markov_embed: Mat,
    markov_head: DMat,
    conf: Vec<f32>,
    _st: SafeTensors,
    b: Bufs,
    pub block: usize,
    pub noise: u32,
    pub targets: Vec<usize>,
    top_k: usize,
    ne: usize,
    pub bytes: usize,
    hist: Vec<f32>, // host ring [window * 3 * dim] (small: 128*3*5120*4 = 7.5 MiB)
    seen: Option<(usize, usize)>,
    noted: Option<(usize, usize)>,
    counts: Buf,
    heat: Vec<Vec<f64>>,
    since_swap: usize,
    pub swaps: usize,
    pub drafts: usize,
    _zero: [DMat; 3],
}

fn f32buf(g: &Gpu, v: &[f32]) -> Result<Buf> {
    g.upload(v)
}

fn up(g: &Gpu, w: &Mat) -> Result<DMat> {
    let scale = if w.scale_bytes().is_empty() { None } else { Some(g.upload(w.scale_bytes())?) };
    Ok(DMat {
        buf: g.upload(w.bytes())?,
        scale,
        ty: w.ty,
        rows: w.rows,
        cols: w.cols,
        act_fp8: w.act_fp8,
    })
}

fn f32mat(g: &Gpu, v: &[f32], rows: usize) -> Result<DMat> {
    Ok(DMat { buf: g.upload(v)?, scale: None, ty: GType::F32, rows, cols: v.len() / rows, act_fp8: false })
}

fn bf16mat(g: &Gpu, v: &[f32], rows: usize) -> Result<DMat> {
    let h: Vec<half::bf16> = v.iter().map(|&x| half::bf16::from_f32(x)).collect();
    Ok(DMat { buf: g.upload(&h)?, scale: None, ty: GType::BF16, rows, cols: v.len() / rows, act_fp8: false })
}

impl Fitq2Dspark {
    /// Estimated GPU 1 VRAM bytes to reserve before `expert_arena1` is packed.
    pub fn estimate_bytes(dir: &Path, slots: usize) -> Result<usize> {
        let st = SafeTensors::open_prefix(dir, "mtp.")?;
        let ne = 128.0f64;
        let sl = (slots as f64).clamp(1.0, ne);
        let w: usize = st
            .tensors
            .iter()
            .map(|(k, t)| {
                if k.contains(".ffn.experts.") {
                    ((t.end - t.start) as f64 * (sl + 1.0) / ne) as usize
                } else {
                    t.end - t.start
                }
            })
            .sum();
        let extra: usize = st
            .tensors
            .iter()
            .filter(|(k, t)| t.dtype != "I8" && t.dtype != "F8_E4M3" && !k.contains("experts"))
            .map(|(_, t)| t.end - t.start)
            .sum();
        // Measured actual on GPU1 with slots=16 is 1.65 GiB (was reserving 1.96 GiB).
        Ok(w + extra + (64 << 20))
    }

    pub fn load(m: &Fitq2CudaModel, dir: &Path, nslots: usize) -> Result<Self> {
        let g = &m.g1.gpu;
        let c = &m.cfg;
        g.bind();
        let (free0, _) = g.mem_info()?;
        let mut k = HashMap::new();
        for &name in DSPARK_KERNELS {
            k.insert(name, g.kernel(name)?);
        }
        let st = SafeTensors::open_prefix(dir, "mtp.")?;
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("dspark config.json")?)?;
        let t = &cfg["text_config"];
        let nl = t["num_nextn_predict_layers"].as_u64().unwrap_or(3) as usize;
        let ne = t["dspark_n_routed_experts"].as_u64().unwrap_or(128) as usize;
        let block = t["dspark_block_size"].as_u64().unwrap_or(5) as usize;
        let top_k = t["dspark_num_experts_per_tok"].as_u64().unwrap_or(3) as usize;
        let targets: Vec<usize> = t["dspark_target_layer_ids"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_else(|| vec![37, 38, 39]);
        anyhow::ensure!(targets.len() == 3, "DSpark expects 3 target layers, got {targets:?}");
        anyhow::ensure!(
            targets.iter().all(|&l| l >= 20 && l < c.n_layers),
            "DSpark targets {targets:?} must all live on GPU 1 (layers 20..{})",
            c.n_layers
        );
        anyhow::ensure!(block + 1 <= MAX_DRAFT_BATCH && top_k <= 8 && c.hc == 4, "unexpected DSpark config");

        let mat = |n: &str| crate::model::hf_mat_pub(&st, n);
        let v = |n: &str| -> Result<Vec<f32>> { Ok(crate::model::mat_f32_pub(&mat(n)?)) };
        let (d, hd, w) = (c.dim, c.head_dim, c.window);
        let nslots = nslots.clamp(1, ne);
        let mut zero: Option<[DMat; 3]> = None;

        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = |s: &str| format!("mtp.{l}.{s}");
            let mut o_a = mat(&p("attn.wo_a.weight"))?;
            o_a.act_fp8 = false;
            let ex = |e: usize, wn: &str| -> Result<Mat> { mat(&p(&format!("ffn.experts.{e}.{wn}.weight"))) };
            let host = (0..ne)
                .map(|e| Ok([ex(e, "w1")?, ex(e, "w3")?, ex(e, "w2")?]))
                .collect::<Result<Vec<[Mat; 3]>>>()?;
            anyhow::ensure!(
                host.iter().all(|x| x.iter().all(|m| m.ty == GType::Fp4)),
                "DSpark experts must be checkpoint MXFP4"
            );
            if zero.is_none() {
                let z = |mt: &Mat| -> Result<DMat> {
                    Ok(DMat {
                        buf: g.alloc_zeroed(mt.bytes().len())?,
                        scale: Some(g.alloc_zeroed(mt.scale_bytes().len())?),
                        ty: mt.ty,
                        rows: mt.rows,
                        cols: mt.cols,
                        act_fp8: mt.act_fp8,
                    })
                };
                zero = Some([z(&host[0][0])?, z(&host[0][1])?, z(&host[0][2])?]);
            }
            let zr = zero.as_ref().unwrap();
            let bias = v(&p("ffn.gate.bias"))?;
            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| bias[b].total_cmp(&bias[a]));
            let mut slots = Vec::with_capacity(nslots);
            let mut slot_of = vec![None; ne];
            let mut who = Vec::with_capacity(nslots);
            for &e in order.iter().take(nslots) {
                slot_of[e] = Some(slots.len());
                who.push(e);
                slots.push([up(g, &host[e][0])?, up(g, &host[e][1])?, up(g, &host[e][2])?]);
            }
            let ptrs = |j: usize, s: bool| -> Vec<u64> {
                (0..ne)
                    .map(|e| {
                        let mt = match slot_of[e] {
                            Some(i) => &slots[i][j],
                            None => &zr[j],
                        };
                        if s { mt.scale.as_ref().unwrap().ptr } else { mt.buf.ptr }
                    })
                    .collect()
            };
            let wtab_h = [ptrs(0, false), ptrs(1, false), ptrs(2, false)];
            let stab_h = [ptrs(0, true), ptrs(1, true), ptrs(2, true)];
            let wtab = [g.upload(&wtab_h[0])?, g.upload(&wtab_h[1])?, g.upload(&wtab_h[2])?];
            let stab = [g.upload(&stab_h[0])?, g.upload(&stab_h[1])?, g.upload(&stab_h[2])?];
            layers.push(DLayer {
                attn_norm: f32buf(g, &v(&p("attn_norm.weight"))?)?,
                ffn_norm: f32buf(g, &v(&p("ffn_norm.weight"))?)?,
                q_a: up(g, &mat(&p("attn.wq_a.weight"))?)?,
                q_a_norm: f32buf(g, &v(&p("attn.q_norm.weight"))?)?,
                q_b: up(g, &mat(&p("attn.wq_b.weight"))?)?,
                kv: up(g, &mat(&p("attn.wkv.weight"))?)?,
                kv_norm: f32buf(g, &v(&p("attn.kv_norm.weight"))?)?,
                o_a: up(g, &o_a)?,
                o_b: up(g, &mat(&p("attn.wo_b.weight"))?)?,
                sinks: f32buf(g, &v(&p("attn.attn_sink"))?)?,
                hc_attn: (
                    f32mat(g, &v(&p("hc_attn_fn"))?, 24)?,
                    f32buf(g, &v(&p("hc_attn_scale"))?)?,
                    f32buf(g, &v(&p("hc_attn_base"))?)?,
                ),
                hc_ffn: (
                    f32mat(g, &v(&p("hc_ffn_fn"))?, 24)?,
                    f32buf(g, &v(&p("hc_ffn_scale"))?)?,
                    f32buf(g, &v(&p("hc_ffn_base"))?)?,
                ),
                gate_w: bf16mat(g, &v(&p("ffn.gate.weight"))?, ne)?,
                gate_bias: f32buf(g, &bias)?,
                host,
                slots,
                slot_of,
                who,
                wtab_h,
                stab_h,
                wtab,
                stab,
                sh: [
                    up(g, &mat(&p("ffn.shared_experts.w1.weight"))?)?,
                    up(g, &mat(&p("ffn.shared_experts.w3.weight"))?)?,
                    up(g, &mat(&p("ffn.shared_experts.w2.weight"))?)?,
                ],
                ring: g.alloc_zeroed(w * hd * 2)?,
            });
        }

        let last = nl - 1;
        let markov_embed = mat(&format!("mtp.{last}.markov_head.embed.weight"))?;
        let rank = markov_embed.cols;
        let markov_head = up(g, &mat(&format!("mtp.{last}.markov_head.head.weight"))?)?;
        let main_proj = up(g, &mat("mtp.0.main_proj.weight")?)?;
        let main_norm = f32buf(g, &v("mtp.0.main_norm.weight")?)?;
        let norm = f32buf(g, &v(&format!("mtp.{last}.norm.weight"))?)?;
        let conf = v(&format!("mtp.{last}.confidence_head.proj.weight"))?;
        let rope0 = Rope::new(c.rope_dim, 0, c.rope_theta, c.rope_factor, c.beta_fast, c.beta_slow);

        let fz = |n: usize| g.alloc_zeroed(n * 4);
        let (b, nh, inter, vocab) = (block, c.n_heads, c.inter, c.vocab);
        let mut mtab_h = vec![half::bf16::ZERO; markov_embed.rows * rank];
        let mut row_tmp = vec![0f32; rank];
        for r in 0..markov_embed.rows {
            markov_embed.dequant(r, &mut row_tmp);
            for (o, &vv) in mtab_h[r * rank..(r + 1) * rank].iter_mut().zip(&row_tmp) {
                *o = half::bf16::from_f32(vv);
            }
        }
        let bufs = Bufs {
            h: fz(b * 4 * d)?,
            x: fz(b * d)?,
            mix_a: fz(b * 24)?,
            mix_f: fz(b * 24)?,
            qr: fz(b * c.q_lora)?,
            q: fz(b * nh * hd)?,
            kv: fz(b * hd)?,
            blk: g.alloc_zeroed(b * hd * 2)?,
            o: fz(b * nh * hd)?,
            r: fz(b * c.o_groups * c.o_lora)?,
            a: fz(b * d)?,
            sh_out: fz(b * d)?,
            pos: fz(b)?,
            win_idx: fz(b * w)?,
            blk_idx: g.upload(&(0..b * b).map(|i| (i % b) as i32).collect::<Vec<i32>>())?,
            rl: fz(b * ne)?,
            sel: fz(b * top_k)?,
            wts: fz(b * top_k)?,
            eg: fz(b * top_k * inter)?,
            eu: fz(b * top_k * inter)?,
            eh: fz(b * top_k * inter)?,
            ey: fz(b * top_k * d)?,
            xq: fz(b * d)?,
            ehq: fz(b * top_k * inter)?,
            toks: fz(b + 1)?,
            embs: fz(b * rank)?,
            mtab: g.upload(&mtab_h)?,
            logits: fz(b * vocab)?,
            bias: fz(vocab.max(markov_head.rows))?,
            mh: fz(MH_ROWS * 3 * d)?,
            mx: fz(MAX_DRAFT_BATCH * d)?,
            kvo: fz(MAX_DRAFT_BATCH * hd)?,
            actq: fz(MAX_DRAFT_BATCH * 32768)?,
            attn_part: fz(MAX_DRAFT_BATCH * ATTN_SPLITS * nh * (hd + 2))?,
            freqs0: f32buf(g, &rope0.freqs)?,
        };
        let counts = g.alloc_zeroed(nl * ne * 4)?;
        let (free1, _) = g.mem_info()?;
        let bytes = free0.saturating_sub(free1);
        eprintln!(
            "fitq2-dspark: loaded {nl} layers (block={block}, top_k={top_k}, slots={nslots}/{ne}, targets={targets:?}) on GPU1 using {:.2} GiB",
            bytes as f64 / (1u64 << 30) as f64
        );
        Ok(Self {
            k,
            layers,
            main_proj,
            main_norm,
            norm,
            markov_embed,
            markov_head,
            conf,
            _st: st,
            b: bufs,
            block,
            noise: t["dspark_noise_token_id"].as_u64().unwrap_or(128799) as u32,
            targets,
            top_k,
            ne,
            bytes,
            hist: vec![0.0f32; w * 3 * d],
            seen: None,
            noted: None,
            counts,
            heat: vec![vec![0.0; ne]; nl],
            since_swap: 0,
            swaps: 0,
            drafts: 0,
            _zero: zero.context("no DSpark layers")?,
        })
    }

    fn launch(&self, g: &Gpu, name: &str, grid: (u32, u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        g.launch(self.k[name], grid, block, 0, args)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemv_rows_ld(&self, g: &Gpu, w: &DMat, r0: usize, n: usize, x: u64, ldx: usize, y: u64, ldy: usize, t: usize) -> Result<()> {
        let kname = match w.ty {
            GType::F16 => "gemv_f16",
            GType::BF16 => "gemv_bf16",
            GType::F32 => "gemv_f32",
            GType::Fp8B32 if !w.act_fp8 => "gemv_fp8b32_o",
            GType::Fp8B32 => "gemv_fp8b32",
            GType::Fp4 => "gemv_fp4",
            tt => anyhow::bail!("fitq2-dspark: unsupported gemv dtype {tt:?}"),
        };
        let (wp, sp) = w.ptrs(r0);
        let x = if w.act_fp8 {
            self.launch(
                g,
                "fake_fp8_copy",
                ((((t * w.cols) / 32) as u32).div_ceil(8), 1, 1),
                256,
                &[Arg::P(x), Arg::P(self.b.actq.ptr), Arg::I((t * w.cols) as i32)],
            )?;
            self.b.actq.ptr
        } else {
            x
        };
        let sk = n < 2048 && matches!(kname, "gemv_f16" | "gemv_bf16" | "gemv_f32");
        let kname = if sk {
            match kname {
                "gemv_f16" => "gemv_f16_sk",
                "gemv_bf16" => "gemv_bf16_sk",
                _ => "gemv_f32_sk",
            }
        } else {
            kname
        };
        let per_block = if sk { 1 } else if matches!(kname, "gemv_fp8b32" | "gemv_fp4") { 16 } else { 4 };
        self.launch(
            g,
            kname,
            ((n as u32).div_ceil(per_block), 1, 1),
            128,
            &[
                Arg::P(wp),
                Arg::P(x),
                Arg::P(y),
                Arg::I(n as i32),
                Arg::I(w.cols as i32),
                Arg::I(t as i32),
                Arg::I(ldx as i32),
                Arg::I(ldy as i32),
                Arg::P(sp),
            ],
        )
    }

    fn gemv_t(&self, g: &Gpu, w: &DMat, x: u64, y: u64, t: usize) -> Result<()> {
        self.gemv_rows_ld(g, w, 0, w.rows, x, w.cols, y, w.rows, t)
    }

    fn rms_rows(&self, g: &Gpu, x: u64, w: &Buf, out: u64, n: usize, rows: usize, round: bool, eps: f32) -> Result<()> {
        self.launch(
            g,
            "rmsnorm",
            (rows as u32, 1, 1),
            1024,
            &[Arg::P(x), Arg::P(w.ptr), Arg::P(out), Arg::I(n as i32), Arg::I(n as i32), Arg::I(n as i32), Arg::F(eps), Arg::I(round as i32)],
        )
    }

    /// Record `n` contiguous rows from a `TapCapture` covering positions `pos0..pos0+n`.
    pub fn observe_tap(&mut self, m: &Fitq2CudaModel, tc: &TapCapture, pos0: usize, n: usize) -> Result<()> {
        let (d, w) = (m.cfg.dim, m.cfg.window);
        for r in 0..n {
            let pos = pos0 + r;
            let slot = pos % w;
            for (ki, &tl) in self.targets.iter().enumerate() {
                let src = tc.hc_means.get(&tl).with_context(|| format!("missing hc_mean tap for L{tl}"))?;
                let dst = &mut self.hist[(slot * 3 + ki) * d..(slot * 3 + ki + 1) * d];
                dst.copy_from_slice(&src[r * d..(r + 1) * d]);
            }
            self.noted = match self.noted {
                Some((lo, hi)) if pos == hi + 1 => Some((lo, pos)),
                Some((lo, hi)) if pos <= hi && pos >= lo => Some((lo, pos)),
                _ => Some((pos, pos)),
            };
            if let Some((lo, hi)) = self.seen {
                if pos <= hi {
                    self.seen = (pos > lo).then_some((lo, pos - 1));
                }
            }
        }
        Ok(())
    }

    fn catch_up(&mut self, m: &Fitq2CudaModel, pos: usize) -> Result<()> {
        let g = &m.g1.gpu;
        let c = &m.cfg;
        let (d, hd, w) = (c.dim, c.head_dim, c.window);
        let Some((nlo, nhi)) = self.noted else { return Ok(()) };
        if nhi < pos {
            return Ok(());
        }
        let need = nlo.max((pos + 1).saturating_sub(w));
        let start = match self.seen {
            Some((lo, hi)) if hi + 1 >= need && hi <= pos && lo <= need.max(lo) => hi + 1,
            _ => need,
        };
        if start > pos {
            return Ok(());
        }
        let continues = start != need || matches!(self.seen, Some((_, hi)) if hi + 1 == start);
        let positions: Vec<usize> = (start..=pos).collect();
        for chunk in positions.chunks(MH_ROWS) {
            let mut v = Vec::with_capacity(chunk.len() * 3 * d);
            for &p in chunk {
                let s = p % w;
                v.extend_from_slice(&self.hist[s * 3 * d..(s + 1) * 3 * d]);
            }
            g.htod_sync(self.b.mh.ptr, &v)?;
            for s in (0..chunk.len()).step_by(MAX_DRAFT_BATCH) {
                let t = MAX_DRAFT_BATCH.min(chunk.len() - s);
                let x = self.b.mh.ptr + (s * 3 * d * 4) as u64;
                self.gemv_t(g, &self.main_proj, x, self.b.mx.ptr, t)?;
                self.rms_rows(g, self.b.mx.ptr, &self.main_norm, self.b.mx.ptr, d, t, true, c.eps)?;
                for l in &self.layers {
                    self.gemv_t(g, &l.kv, self.b.mx.ptr, self.b.kvo.ptr, t)?;
                    for r in 0..t {
                        let p = chunk[s + r];
                        self.launch(
                            g,
                            "kv_norm_rope_store",
                            (1, 1, 1),
                            1024,
                            &[
                                Arg::P(self.b.kvo.ptr + (r * hd * 4) as u64),
                                Arg::P(l.kv_norm.ptr),
                                Arg::I(hd as i32),
                                Arg::F(c.eps),
                                Arg::P(self.b.freqs0.ptr),
                                Arg::I(c.rope_dim as i32),
                                Arg::I(p as i32),
                                Arg::P(l.ring.ptr + ((p % w) * hd * 2) as u64),
                            ],
                        )?;
                    }
                }
            }
        }
        self.seen = match self.seen {
            Some((lo, _)) if continues => Some((lo, pos)),
            _ => Some((start, pos)),
        };
        Ok(())
    }

    pub fn draft(&mut self, m: &Fitq2CudaModel, pos: usize, next: u32) -> Result<(Vec<u32>, Vec<f32>)> {
        let g = &m.g1.gpu;
        let c = &m.cfg;
        g.bind();
        self.catch_up(m, pos)?;
        let (d, hc, hd, nh, w, bl) = (c.dim, c.hc, c.head_dim, c.n_heads, c.window, self.block);
        let (inter, k) = (c.inter, self.top_k);
        let b = &self.b;
        let f4 = |n: usize| n * 4;

        let mut h = vec![0f32; bl * hc * d];
        for i in 0..bl {
            let tok = if i == 0 { next } else { self.noise } as usize;
            let e = &m.embed[tok * d..(tok + 1) * d];
            for s in 0..hc {
                h[(i * hc + s) * d..(i * hc + s + 1) * d].copy_from_slice(e);
            }
        }
        g.htod_sync(b.h.ptr, &h)?;
        let mut pre = vec![0f32; bl * 24];
        for i in 0..bl {
            pre[i * 24] = 1.0;
        }
        g.htod_sync(b.mix_f.ptr, &pre)?;
        g.htod_sync(b.pos.ptr, &(0..bl).map(|i| (pos + 1 + i) as i32).collect::<Vec<i32>>())?;
        let lo = match self.seen {
            Some((s_lo, s_hi)) if s_hi >= pos => s_lo.max((pos + 1).saturating_sub(w)),
            _ => anyhow::bail!("fitq2-dspark: draft without observed positions at pos={pos}"),
        };
        let slot = |s: usize| -> i32 {
            let off = (pos % w + w - s) % w;
            if off <= pos && pos - off >= lo { s as i32 } else { -1 }
        };
        let widx: Vec<i32> = (0..bl * w).map(|j| slot(j % w)).collect();
        g.htod_sync(b.win_idx.ptr, &widx)?;
        let gsz = nh * hd / c.o_groups;

        for (li, l) in self.layers.iter().enumerate() {
            self.launch(g, "hc_dots_t", (6, (bl as u32).div_ceil(4), 1), 256, &[Arg::P(l.hc_attn.0.buf.ptr), Arg::P(b.h.ptr), Arg::P(b.mix_a.ptr), Arg::I((hc * d) as i32), Arg::F(c.eps), Arg::I(bl as i32)])?;
            self.launch(g, "hc_finish_w", ((bl as u32).div_ceil(4), 1, 1), 128, &[Arg::P(b.mix_a.ptr), Arg::P(l.hc_attn.1.ptr), Arg::P(l.hc_attn.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::I(bl as i32)])?;
            self.launch(g, "hc_pre", (bl as u32, 1, 1), 256, &[Arg::P(b.h.ptr), Arg::P(b.mix_f.ptr), Arg::I(0), Arg::P(b.x.ptr), Arg::I(d as i32)])?;
            self.rms_rows(g, b.x.ptr, &l.attn_norm, b.x.ptr, d, bl, true, c.eps)?;
            self.gemv_t(g, &l.q_a, b.x.ptr, b.qr.ptr, bl)?;
            self.rms_rows(g, b.qr.ptr, &l.q_a_norm, b.qr.ptr, c.q_lora, bl, true, c.eps)?;
            self.gemv_t(g, &l.q_b, b.qr.ptr, b.q.ptr, bl)?;
            self.launch(g, "rope_pos", (bl as u32, 1, 1), 256, &[Arg::P(b.q.ptr), Arg::P(b.freqs0.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((nh * hd) as i32), Arg::P(b.pos.ptr), Arg::I(0)])?;
            self.gemv_t(g, &l.kv, b.x.ptr, b.kv.ptr, bl)?;
            for i in 0..bl {
                self.launch(g, "kv_norm_rope_store", (1, 1, 1), 1024, &[Arg::P(b.kv.ptr + f4(i * hd) as u64), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(b.freqs0.ptr), Arg::I(c.rope_dim as i32), Arg::I((pos + 1 + i) as i32), Arg::P(b.blk.ptr + (i * hd * 2) as u64)])?;
            }
            let s = (w + bl).div_ceil(32);
            let scale = 1.0 / (hd as f32).sqrt();
            self.launch(g, "sparse_attn_tile", (bl as u32, (nh / 16) as u32, s as u32), 256, &[Arg::P(b.q.ptr), Arg::P(l.ring.ptr), Arg::P(b.win_idx.ptr), Arg::I(w as i32), Arg::P(b.blk.ptr), Arg::P(b.blk_idx.ptr), Arg::I(bl as i32), Arg::P(b.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)])?;
            self.launch(g, "sparse_attn_merge", (bl as u32, nh as u32, 1), 256, &[Arg::P(b.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(b.o.ptr), Arg::I(nh as i32), Arg::I(hd as i32)])?;
            self.launch(g, "rope_pos", (bl as u32, 1, 1), 256, &[Arg::P(b.o.ptr), Arg::P(b.freqs0.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((nh * hd) as i32), Arg::P(b.pos.ptr), Arg::I(1)])?;
            self.launch(g, "fake_fp8", (((bl * nh * hd) as u32 / 32).div_ceil(8), 1, 1), 256, &[Arg::P(b.o.ptr), Arg::I((bl * nh * hd) as i32)])?;
            let rw = c.o_groups * c.o_lora;
            for gi in 0..c.o_groups {
                self.gemv_rows_ld(g, &l.o_a, gi * c.o_lora, c.o_lora, b.o.ptr + f4(gi * gsz) as u64, nh * hd, b.r.ptr + f4(gi * c.o_lora) as u64, rw, bl)?;
            }
            self.launch(g, "round_bf16", (((bl * rw) as u32).div_ceil(256), 1, 1), 256, &[Arg::P(b.r.ptr), Arg::I((bl * rw) as i32)])?;
            self.gemv_t(g, &l.o_b, b.r.ptr, b.a.ptr, bl)?;
            self.launch(g, "hc_post", (bl as u32, 1, 1), 256, &[Arg::P(b.h.ptr), Arg::P(b.a.ptr), Arg::P(b.mix_a.ptr), Arg::I(d as i32)])?;

            self.launch(g, "hc_pre", (bl as u32, 1, 1), 256, &[Arg::P(b.h.ptr), Arg::P(b.mix_a.ptr), Arg::I(0), Arg::P(b.x.ptr), Arg::I(d as i32)])?;
            self.launch(g, "hc_dots_t", (6, (bl as u32).div_ceil(4), 1), 256, &[Arg::P(l.hc_ffn.0.buf.ptr), Arg::P(b.h.ptr), Arg::P(b.mix_f.ptr), Arg::I((hc * d) as i32), Arg::F(c.eps), Arg::I(bl as i32)])?;
            self.launch(g, "hc_finish_w", ((bl as u32).div_ceil(4), 1, 1), 128, &[Arg::P(b.mix_f.ptr), Arg::P(l.hc_ffn.1.ptr), Arg::P(l.hc_ffn.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::I(bl as i32)])?;
            self.rms_rows(g, b.x.ptr, &l.ffn_norm, b.x.ptr, d, bl, true, c.eps)?;
            self.moe(g, c, li, l, bl, k, inter)?;
            self.launch(g, "hc_post", (bl as u32, 1, 1), 256, &[Arg::P(b.h.ptr), Arg::P(b.a.ptr), Arg::P(b.mix_f.ptr), Arg::I(d as i32)])?;
        }

        // Reuse main model's FP16 lm_head on GPU 1!
        self.launch(g, "hc_pre", (bl as u32, 1, 1), 256, &[Arg::P(b.h.ptr), Arg::P(b.mix_f.ptr), Arg::I(0), Arg::P(b.x.ptr), Arg::I(d as i32)])?;
        self.rms_rows(g, b.x.ptr, &self.norm, b.x.ptr, d, bl, false, c.eps)?;
        m.run_lm_head_f32(b.x.ptr, b.logits.ptr, bl)?;

        let rank = self.markov_embed.cols;
        let nv = c.vocab.min(self.markov_embed.rows).min(self.markov_head.rows);
        g.htod_sync(b.toks.ptr, &[next as i32])?;
        for i in 0..bl {
            let emb = b.embs.ptr + f4(i * rank) as u64;
            self.launch(g, "dsp_gather_bf16", (1, 1, 1), 256, &[Arg::P(b.mtab.ptr), Arg::P(b.toks.ptr + f4(i) as u64), Arg::I(rank as i32), Arg::P(emb)])?;
            self.gemv_rows_ld(g, &self.markov_head, 0, self.markov_head.rows, emb, self.markov_head.cols, b.bias.ptr, self.markov_head.rows, 1)?;
            self.launch(g, "dsp_argmax_add", (1, 1, 1), 1024, &[Arg::P(b.logits.ptr + f4(i * c.vocab) as u64), Arg::P(b.bias.ptr), Arg::I(nv as i32), Arg::P(b.toks.ptr + f4(i + 1) as u64)])?;
        }
        let toks: Vec<i32> = g.download(b.toks.ptr, bl + 1)?;
        let xs: Vec<f32> = g.download(b.x.ptr, bl * d)?;
        let embs: Vec<f32> = g.download(b.embs.ptr, bl * rank)?;
        let mut conf = Vec::with_capacity(bl);
        for i in 0..bl {
            let (x, emb) = (&xs[i * d..(i + 1) * d], &embs[i * rank..(i + 1) * rank]);
            conf.push(x.iter().chain(emb).zip(&self.conf).map(|(a, b)| a * b).sum());
        }
        self.since_swap += 1;
        self.drafts += 1;
        Ok((toks[1..].iter().map(|&x| x as u32).collect(), conf))
    }

    fn moe(&self, g: &Gpu, c: &dsx_core::model::Config, li: usize, l: &DLayer, bl: usize, k: usize, inter: usize) -> Result<()> {
        let (d, b) = (c.dim, &self.b);
        self.gemv_t(g, &l.gate_w, b.x.ptr, b.rl.ptr, bl)?;
        self.launch(g, "router_topk", (bl as u32, 1, 1), 32, &[Arg::P(b.rl.ptr), Arg::P(l.gate_bias.ptr), Arg::P(b.sel.ptr), Arg::P(b.wts.ptr), Arg::I(self.ne as i32), Arg::I(k as i32), Arg::F(c.route_scale), Arg::P(0)])?;
        self.launch(g, "dsp_count", (1, 1, 1), 64, &[Arg::P(b.sel.ptr), Arg::I((bl * k) as i32), Arg::P(self.counts.ptr + (li * self.ne * 4) as u64), Arg::I(self.ne as i32)])?;
        self.gemv_t(g, &l.sh[0], b.x.ptr, b.eg.ptr, bl)?;
        self.gemv_t(g, &l.sh[1], b.x.ptr, b.eu.ptr, bl)?;
        self.launch(g, "swiglu", ((inter as u32).div_ceil(256), bl as u32, 1), 256, &[Arg::P(b.eg.ptr), Arg::P(b.eu.ptr), Arg::I(inter as i32), Arg::P(0), Arg::P(b.eh.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        self.gemv_t(g, &l.sh[2], b.eh.ptr, b.sh_out.ptr, bl)?;
        let n = bl * k;
        self.launch(g, "fake_fp8_copy", ((((bl * d) / 32) as u32).div_ceil(8), 1, 1), 256, &[Arg::P(b.x.ptr), Arg::P(b.xq.ptr), Arg::I((bl * d) as i32)])?;
        for (j, rows, kk, x_ptr, xdiv, y_ptr) in [
            (0usize, inter, d, b.xq.ptr, k, b.eg.ptr),
            (1usize, inter, d, b.xq.ptr, k, b.eu.ptr),
        ] {
            self.launch(g, "gemv_fp4_sel", ((rows as u32).div_ceil(16), n as u32, 1), 128, &[Arg::P(l.wtab[j].ptr), Arg::P(l.stab[j].ptr), Arg::P(b.sel.ptr), Arg::I(rows as i32), Arg::I(kk as i32), Arg::P(x_ptr), Arg::I(xdiv as i32), Arg::P(y_ptr)])?;
        }
        self.launch(g, "swiglu", ((inter as u32).div_ceil(256), n as u32, 1), 256, &[Arg::P(b.eg.ptr), Arg::P(b.eu.ptr), Arg::I(inter as i32), Arg::P(b.wts.ptr), Arg::P(b.eh.ptr), Arg::I(inter as i32), Arg::F(c.swiglu_limit)])?;
        self.launch(g, "fake_fp8_copy", ((((n * inter) / 32) as u32).div_ceil(8), 1, 1), 256, &[Arg::P(b.eh.ptr), Arg::P(b.ehq.ptr), Arg::I((n * inter) as i32)])?;
        self.launch(g, "gemv_fp4_sel", ((d as u32).div_ceil(16), n as u32, 1), 128, &[Arg::P(l.wtab[2].ptr), Arg::P(l.stab[2].ptr), Arg::P(b.sel.ptr), Arg::I(d as i32), Arg::I(inter as i32), Arg::P(b.ehq.ptr), Arg::I(1), Arg::P(b.ey.ptr)])?;
        self.launch(g, "dsp_moe_sum", (bl as u32, 1, 1), 256, &[Arg::P(b.a.ptr), Arg::P(b.ey.ptr), Arg::P(b.sh_out.ptr), Arg::I(d as i32), Arg::I(k as i32)])
    }

    pub fn maintain(&mut self, m: &Fitq2CudaModel) -> Result<()> {
        if self.since_swap < SWAP_EVERY {
            return Ok(());
        }
        self.since_swap = 0;
        let g = &m.g1.gpu;
        let ne = self.ne;
        let cnt: Vec<u32> = g.download(self.counts.ptr, self.layers.len() * ne)?;
        g.memset(self.counts.ptr, self.layers.len() * ne * 4)?;
        let mut budget = if self.drafts < 128 { 4 * SWAP_MAX } else { SWAP_MAX };
        for (li, l) in self.layers.iter_mut().enumerate() {
            let heat = &mut self.heat[li];
            for e in 0..ne {
                heat[e] = 0.8 * heat[e] + cnt[li * ne + e] as f64;
            }
            if l.slots.len() >= ne {
                continue;
            }
            let mut want: Vec<usize> = (0..ne).filter(|&e| l.slot_of[e].is_none()).collect();
            want.sort_by(|&a, &b| heat[b].total_cmp(&heat[a]));
            for e in want {
                if budget == 0 {
                    break;
                }
                let (si, &victim) = l.who.iter().enumerate().min_by(|a, b| heat[*a.1].total_cmp(&heat[*b.1])).unwrap();
                if heat[e] <= 1.25 * heat[victim] + 0.5 {
                    break;
                }
                for j in 0..3 {
                    let (mt, s) = (&l.host[e][j], &l.slots[si][j]);
                    g.htod_sync(s.buf.ptr, mt.bytes())?;
                    g.htod_sync(s.scale.as_ref().unwrap().ptr, mt.scale_bytes())?;
                    l.wtab_h[j][e] = s.buf.ptr;
                    l.stab_h[j][e] = s.scale.as_ref().unwrap().ptr;
                    l.wtab_h[j][victim] = self._zero[j].buf.ptr;
                    l.stab_h[j][victim] = self._zero[j].scale.as_ref().unwrap().ptr;
                    g.htod_sync(l.wtab[j].ptr, &l.wtab_h[j])?;
                    g.htod_sync(l.stab[j].ptr, &l.stab_h[j])?;
                }
                l.slot_of[victim] = None;
                l.slot_of[e] = Some(si);
                l.who[si] = e;
                self.swaps += 1;
                budget -= 1;
            }
        }
        Ok(())
    }
}

/// Speculative greedy generation stats for `B=1` A/B benchmarking.
pub struct SpecStats {
    pub tokens: Vec<u32>,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub steps: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub drafted: usize,
    pub accepted: usize,
    pub swaps: usize,
}

/// Single-stream greedy generation with DSpark speculative decoding on GPU 1.
/// Exact greedy parity with `generate_cuda` (every emitted token is argmax of main model).
pub fn generate_dspark_cuda(
    m: &Fitq2CudaModel,
    ds: &mut Fitq2Dspark,
    prompt: &[u32],
    n: usize,
    use_copy_gate: bool,
) -> Result<SpecStats> {
    let mut st = CudaState::new(m, prompt.len() + n + ds.block + 64)?;
    let mut tc = TapCapture::for_layers(ds.targets.clone(), vec![], false);
    let t0 = Instant::now();
    let mut last_logits = Vec::new();
    let mut pos_acc = 0usize;
    for (ci, chunk) in prompt.chunks(crate::fitq2_cuda::MAX_CHUNK).enumerate() {
        let is_last = (ci + 1) * crate::fitq2_cuda::MAX_CHUNK >= prompt.len();
        if let Some(l) = m.prefill_chunk_tap(&mut st, chunk, is_last, Some(&mut tc))? {
            last_logits = l;
        }
        ds.observe_tap(m, &tc, pos_acc, chunk.len())?;
        pos_acc += chunk.len();
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    *m.stats.lock().unwrap() = crate::fitq2_cuda::Fitq2CudaStats::default();

    let mut out = Vec::with_capacity(n);
    let mut next = crate::fitq2_cuda::greedy(&last_logits);
    out.push(next);
    let mut ctrl = SpecControl::new(ds.block);
    ctrl.begin(prompt);
    ctrl.note_token(next);

    let td = Instant::now();
    let mut steps = 0usize;
    let mut draft_ms = 0.0f64;
    let mut verify_ms = 0.0f64;
    let mut drafted = 0usize;
    let mut accepted = 0usize;

    while out.len() < n {
        let want = (n - out.len()).min(ds.block);
        let p0 = st.pos;
        let do_draft = !use_copy_gate || ctrl.copying();
        if do_draft && want >= 1 {
            let td0 = Instant::now();
            let (mut dtoks, mut dconf) = ds.draft(m, p0.saturating_sub(1), next)?;
            let dt_ms = td0.elapsed().as_secs_f64() * 1000.0;
            draft_ms += dt_ms;
            dtoks.truncate(want);
            dconf.truncate(want);
            if use_copy_gate {
                let cut = ctrl.cut(&dconf, dconf.len());
                dtoks.truncate(cut);
            }
            if !dtoks.is_empty() {
                let mut verify_in = Vec::with_capacity(1 + dtoks.len());
                verify_in.push(next);
                verify_in.extend_from_slice(&dtoks);
                drafted += dtoks.len();

                let tv0 = Instant::now();
                let (preds, snap): (Vec<u32>, VerifySnap) = m.forward_verify_greedy(&mut st, &verify_in, Some(&mut tc))?;
                let vt_ms = tv0.elapsed().as_secs_f64() * 1000.0;
                verify_ms += vt_ms;
                steps += 1;

                // Greedy accept prefix: preds[i] is target's argmax after verify_in[0..=i].
                let mut k_acc = 0usize;
                for i in 0..dtoks.len() {
                    if preds[i] == dtoks[i] {
                        k_acc += 1;
                    } else {
                        break;
                    }
                }
                let kept = 1 + k_acc; // anchor + k_acc accepted drafts
                if std::env::var_os("DSX_SPEC_DEBUG").is_some() {
                    eprintln!("dspark-dbg p0={p0} dtoks={dtoks:?} preds={:?} k_acc={k_acc}", &preds[..dtoks.len() + 1]);
                }
                m.keep_verify(&mut st, &snap, kept)?;
                ds.observe_tap(m, &tc, p0, kept)?;
                ds.maintain(m)?;
                ctrl.note_cut(&dconf, dtoks.len(), k_acc);
                ctrl.note_pass(dtoks.len(), k_acc, dt_ms, vt_ms);

                for i in 0..k_acc {
                    if out.len() < n {
                        out.push(dtoks[i]);
                        ctrl.note_token(dtoks[i]);
                    }
                }
                let bonus = preds[k_acc];
                if out.len() < n {
                    out.push(bonus);
                    ctrl.note_token(bonus);
                }
                next = bonus;
                accepted += k_acc;
                continue;
            }
        }
        // Fallback: plain 1-token verify step (still observes target hidden states!)
        let tv0 = Instant::now();
        let (preds, _snap) = m.forward_verify_greedy(&mut st, &[next], Some(&mut tc))?;
        verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
        steps += 1;
        ds.observe_tap(m, &tc, p0, 1)?;
        next = preds[0];
        out.push(next);
        ctrl.note_token(next);
    }
    let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
    Ok(SpecStats {
        tokens: out,
        prefill_ms,
        decode_ms,
        steps,
        draft_ms,
        verify_ms,
        drafted,
        accepted,
        swaps: ds.swaps,
    })
}
