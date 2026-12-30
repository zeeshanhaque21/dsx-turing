//! GPU-1-resident DFly2-B6 speculative drafter (`AngelSlim/DS-V4.1-Flash-DFly2-B6`) for `Fitq2CudaModel`.
//!
//! Zero drafter context KV cache and zero prefill overhead:
//! * Shares target layers `[28, 32, 36]` `win_kv` (128 window) + `comp_kv` (layer 20) indexed by
//!   each target layer's `indexer.topk` (top 512), all living on GPU 1 (`SPLIT_LAYER = 20`).
//! * Uses `mtp_fusion = "slot0"` (target post-`out_norm` `last_hidden` + anchor embedding) at slot 0.
//! * Runs 3 draft layers (4-stream Sinkhorn mHC, latent MQA with `wo_a`/`wo_b`, 128 MXFP4 routed experts
//!   with slot caching `--dfly2-slots` + 1 shared expert) in ONE parallel block pass (`block_size = 6`).
//! * Runs autoregressive `hidden_correction` + `attentive_correction` (gated block read + context read
//!   on layer 36) for slots `k = 1..5`, reusing GPU 1's FP16 `lm_head`.

use anyhow::{Context, Result};
use dsx_core::gguf::GType;
use dsx_core::model::Mat;
use dsx_core::numerics::{Rope, rmsnorm_inplace, round_bf16_slice};
use dsx_core::safetensors::SafeTensors;
use half::bf16;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use crate::fitq2_cuda::{CudaState, Fitq2CudaModel, TapCapture, VerifySnap, WIN_CAP};
use crate::gpu::{Arg, Buf, Gpu, Kernel};

const ATTN_SPLITS: usize = 32;
const SWAP_EVERY: usize = 16;
const SWAP_MAX: usize = 2;

const DFLY2_KERNELS: &[&str] = &[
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

struct DFlyLayer {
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
}

struct MtpFusion {
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: DMat,
    gate: Vec<f32>,
}

struct HiddenCorr {
    hidden_norm: Vec<f32>,
    embed_norm: Vec<f32>,
    gate_proj: DMat,
    up_proj: DMat,
    down_proj: DMat,
    // Attentive correction (matches DeepSeek-V4.1 latent MQA)
    attn_sink: Buf,
    block_sink: Buf,
    block_rel_bias: Buf,  // [nh, max_block_slots]
    block_gate: DMat,     // [nh, 2*d]
    block_gate_bias: Buf, // [nh, max_block_slots]
    max_block_slots: usize,
    kv_in: DMat,               // [hd, 2*d] (hd = 512 = kv_lora + rope_dim? Wait: check tensor shape [512, 10240])
    kv_norm: Buf,              // [kv_lora] on GPU (for zero-dtoh kv_norm_rope_store)
    q_in: DMat,                // [q_lora, 2*d]
    q_norm: Buf,               // [q_lora]
    wq_b: DMat,                // [nh*hd, q_lora]
    wo_a: DMat,                // [o_groups*o_lora, group_in]
    wo_b: DMat,                // [d, o_groups*o_lora]
}

struct Bufs {
    h: Buf,
    x: Buf,
    mix_a: Buf,
    mix_f: Buf,
    qr: Buf,
    q: Buf,
    kv: Buf,
    blk: Buf,       // [b, hd] bf16
    ctx_bf16: Buf,  // [max_ctx, hd] bf16 (target win+comp converted from f16)
    ctx_idx: Buf,   // [b, max_ctx] i32
    blk_idx: Buf,   // [b, b] i32
    o: Buf,
    r: Buf,
    a: Buf,
    sh_out: Buf,
    pos: Buf,
    rl: Buf,
    sel: Buf,
    wts: Buf,
    eg: Buf,
    eu: Buf,
    eh: Buf,
    ey: Buf,
    xq: Buf,
    ehq: Buf,
    logits: Buf,    // [b, vocab] f32
    actq: Buf,
    attn_part: Buf,
    freqs_comp: Buf,
    // Small correction scratch (1 row at a time)
    corr_in: Buf,   // [2*d] f32
    corr_g: Buf,    // [inter_c] f32
    corr_u: Buf,    // [inter_c] f32
    corr_qr: Buf,   // [q_lora] f32
    corr_q: Buf,    // [nh*hd] f32
    corr_o: Buf,    // [nh*hd] f32
    corr_r: Buf,    // [o_groups*o_lora] f32
    corr_out: Buf,  // [d] f32
    corr_pos: Buf,  // [1] i32
    corr_kv: Buf,   // [hd] f32
    corr_k_bf16: Buf, // [b, hd] bf16 (block keys 0..k)
    corr_blk_idx: Buf,// [b] i32
    corr_ctx_idx: Buf,// [max_ctx] i32
    fusion_in: Buf, // [2*d] f32
    fusion_out: Buf,// [d] f32
}

pub struct Fitq2DFly2 {
    k: HashMap<&'static str, Kernel>,
    layers: Vec<DFlyLayer>,
    final_norm: Buf,
    fusion: MtpFusion,
    corr: HiddenCorr,
    _st: SafeTensors,
    b: Bufs,
    pub block: usize,
    pub mask_token_id: u32,
    pub target_kv_layers: Vec<usize>,
    pub target_index_layers: Vec<usize>,
    pub index_topk: usize,
    pub window: usize,
    top_k: usize,
    ne: usize,
    max_ctx: usize,
    pub bytes: usize,
    rope_comp: Rope,
    /// Cached length of `ctx_idx` currently uploaded on GPU (avoids rebuilding/uploading every draft!).
    cached_ctx_len: usize,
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
    let h: Vec<bf16> = v.iter().map(|&x| bf16::from_f32(x)).collect();
    Ok(DMat { buf: g.upload(&h)?, scale: None, ty: GType::BF16, rows, cols: v.len() / rows, act_fp8: false })
}

fn rmsnorm_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut out = x.to_vec();
    rmsnorm_inplace(&mut out, w, eps);
    out
}

impl Fitq2DFly2 {
    /// Estimated GPU 1 VRAM bytes to reserve before `expert_arena1` is packed.
    pub fn estimate_bytes(dir: &Path, slots: usize) -> Result<usize> {
        let st = SafeTensors::open_prefix(dir, "model.")?;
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
        let w_est = w;
        let _ = extra;
        // Measured actual on GPU1: slots=16 is 2.49 GiB, slots=1 is 1.65 GiB.
        Ok(w_est + (48 << 20))
    }

    pub fn load(m: &Fitq2CudaModel, dir: &Path, nslots: usize) -> Result<Self> {
        let g = &m.g1.gpu;
        let c = &m.cfg;
        g.bind();
        let (free0, _) = g.mem_info()?;
        let mut k = HashMap::new();
        for &name in DFLY2_KERNELS {
            k.insert(name, g.kernel(name)?);
        }
        let st = SafeTensors::open_prefix(dir, "model.")?;
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).context("dfly2 config.json")?)?;
        let dc = &cfg["dfly_config"];
        let block = dc["block_size"].as_u64().unwrap_or(6) as usize;
        let mask_token_id = dc["mask_token_id"].as_u64().unwrap_or(128799) as u32;
        let target_kv_layers: Vec<usize> = dc["target_kv_layers"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_else(|| vec![28, 32, 36]);
        let target_index_layers: Vec<usize> = dc["target_index_layers"]
            .as_array()
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect())
            .unwrap_or_else(|| vec![28, 32, 36]);
        let index_topk = dc["index_topk"].as_u64().unwrap_or(512) as usize;
        let nl = target_kv_layers.len();
        let ne = 128usize;
        let top_k = 3usize;
        anyhow::ensure!(
            target_kv_layers.iter().all(|&l| l >= 20 && l < c.n_layers)
                && target_index_layers.iter().all(|&l| l >= 20 && l < c.n_layers),
            "DFly2 targets kv={target_kv_layers:?} idx={target_index_layers:?} must all live on GPU 1 (20..{})",
            c.n_layers
        );
        anyhow::ensure!(block <= 8 && c.hc == 4, "unexpected DFly2 block={block}");

        let mat = |n: &str| crate::model::hf_mat_pub(&st, n);
        let v = |n: &str| -> Result<Vec<f32>> { Ok(crate::model::mat_f32_pub(&mat(n)?)) };
        let (d, hd, w) = (c.dim, c.head_dim, c.window);
        let nslots = nslots.clamp(1, ne);
        let mut zero: Option<[DMat; 3]> = None;

        let mut layers = Vec::with_capacity(nl);
        for l in 0..nl {
            let p = |s: &str| format!("model.layers.{l}.{s}");
            let mut o_a = mat(&p("attn.wo_a.weight"))?;
            o_a.act_fp8 = false;
            let ex = |e: usize, wn: &str| -> Result<Mat> { mat(&p(&format!("ffn.experts.{e}.{wn}.weight"))) };
            let host = (0..ne)
                .map(|e| Ok([ex(e, "w1")?, ex(e, "w3")?, ex(e, "w2")?]))
                .collect::<Result<Vec<[Mat; 3]>>>()?;
            anyhow::ensure!(
                host.iter().all(|x| x.iter().all(|mt| mt.ty == GType::Fp4)),
                "DFly2 experts must be checkpoint MXFP4"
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
            layers.push(DFlyLayer {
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
            });
        }

        let final_norm = f32buf(g, &v("model.final_norm.weight")?)?;
        let fusion = MtpFusion {
            enorm: v("model.mtp_fusion.enorm.weight")?,
            hnorm: v("model.mtp_fusion.hnorm.weight")?,
            eh_proj: up(g, &mat("model.mtp_fusion.eh_proj.weight")?)?,
            gate: v("model.mtp_fusion.gate")?,
        };
        let mut hc_wo_a = mat("model.hidden_correction.attention.wo_a.weight")?;
        hc_wo_a.act_fp8 = false;
        let ac = &dc["attentive_correction"];
        let max_block_slots = ac["max_block_slots"].as_u64().unwrap_or(16) as usize;
        let corr_gate_mat = mat("model.hidden_correction.gate_proj.weight")?;
        let inter_c = corr_gate_mat.rows;
        let corr = HiddenCorr {
            hidden_norm: v("model.hidden_correction.hidden_norm.weight")?,
            embed_norm: v("model.hidden_correction.embed_norm.weight")?,
            gate_proj: up(g, &corr_gate_mat)?,
            up_proj: up(g, &mat("model.hidden_correction.up_proj.weight")?)?,
            down_proj: up(g, &mat("model.hidden_correction.down_proj.weight")?)?,
            attn_sink: f32buf(g, &v("model.hidden_correction.attention.attn_sink")?)?,
            block_sink: f32buf(g, &v("model.hidden_correction.attention.block_sink")?)?,
            block_rel_bias: f32buf(g, &v("model.hidden_correction.attention.block_rel_bias")?)?,
            block_gate: up(g, &mat("model.hidden_correction.attention.block_gate.weight")?)?,
            block_gate_bias: f32buf(g, &v("model.hidden_correction.attention.block_gate_bias")?)?,
            max_block_slots,
            kv_in: up(g, &mat("model.hidden_correction.attention.kv_in.weight")?)?,
            kv_norm: f32buf(g, &v("model.hidden_correction.attention.kv_norm.weight")?)?,
            q_in: up(g, &mat("model.hidden_correction.attention.q_in.weight")?)?,
            q_norm: f32buf(g, &v("model.hidden_correction.attention.q_norm.weight")?)?,
            wq_b: up(g, &mat("model.hidden_correction.attention.wq_b.weight")?)?,
            wo_a: up(g, &hc_wo_a)?,
            wo_b: up(g, &mat("model.hidden_correction.attention.wo_b.weight")?)?,
        };

        let rope_cfg = &dc["rope"];
        let rope_comp = Rope::new(
            c.rope_dim,
            rope_cfg["original_seq_len"].as_u64().unwrap_or(65536) as usize,
            rope_cfg["theta"].as_f64().unwrap_or(160000.0) as f32,
            rope_cfg["factor"].as_f64().unwrap_or(16.0) as f32,
            rope_cfg["beta_fast"].as_f64().unwrap_or(32.0) as f32,
            rope_cfg["beta_slow"].as_f64().unwrap_or(1.0) as f32,
        );

        let max_ctx = w + index_topk; // 128 + 512 = 640
        let (nh, inter, vocab) = (c.n_heads, c.inter, c.vocab);
        let fz = |n: usize| g.alloc_zeroed(n * 4);
        let bufs = Bufs {
            h: fz(block * 4 * d)?,
            x: fz(block * d)?,
            mix_a: fz(block * 24)?,
            mix_f: fz(block * 24)?,
            qr: fz(block * c.q_lora)?,
            q: fz(block * nh * hd)?,
            kv: fz(block * hd)?,
            blk: g.alloc_zeroed(block * hd * 2)?,
            ctx_bf16: g.alloc_zeroed(max_ctx * hd * 2)?,
            ctx_idx: fz(block * max_ctx)?,
            blk_idx: g.upload(&(0..block * block).map(|i| (i % block) as i32).collect::<Vec<i32>>())?,
            o: fz(block * nh * hd)?,
            r: fz(block * c.o_groups * c.o_lora)?,
            a: fz(block * d)?,
            sh_out: fz(block * d)?,
            pos: fz(block)?,
            rl: fz(block * ne)?,
            sel: fz(block * top_k)?,
            wts: fz(block * top_k)?,
            eg: fz(block * top_k * inter)?,
            eu: fz(block * top_k * inter)?,
            eh: fz(block * top_k * inter)?,
            ey: fz(block * top_k * d)?,
            xq: fz(block * d)?,
            ehq: fz(block * top_k * inter)?,
            logits: fz(block * vocab)?,
            actq: fz(block * 32768)?,
            attn_part: fz(block * ATTN_SPLITS * nh * (hd + 2))?,
            freqs_comp: f32buf(g, &rope_comp.freqs)?,
            corr_in: fz(2 * d)?,
            corr_g: fz(inter_c)?,
            corr_u: fz(inter_c)?,
            corr_qr: fz(c.q_lora)?,
            corr_q: fz(nh * hd)?,
            corr_o: fz(nh * hd)?,
            corr_r: fz(c.o_groups * c.o_lora)?,
            corr_out: fz(d)?,
            corr_pos: fz(1)?,
            corr_kv: fz(hd)?,
            corr_k_bf16: g.alloc_zeroed(block * hd * 2)?,
            corr_blk_idx: g.upload(&(0..block as i32).collect::<Vec<i32>>())?,
            corr_ctx_idx: fz(max_ctx)?,
            fusion_in: fz(2 * d)?,
            fusion_out: fz(d)?,
        };
        let counts = g.alloc_zeroed(nl * ne * 4)?;
        let (free1, _) = g.mem_info()?;
        let bytes = free0.saturating_sub(free1);
        eprintln!(
            "fitq2-dfly2: loaded {nl} layers (block={block}, top_k={top_k}, slots={nslots}/{ne}, kv={target_kv_layers:?}, idx={target_index_layers:?}) on GPU1 using {:.2} GiB",
            bytes as f64 / (1u64 << 30) as f64
        );
        Ok(Self {
            k,
            layers,
            final_norm,
            fusion,
            corr,
            _st: st,
            b: bufs,
            block,
            mask_token_id,
            target_kv_layers,
            target_index_layers,
            index_topk,
            window: w,
            top_k,
            ne,
            max_ctx,
            bytes,
            rope_comp,
            cached_ctx_len: 0,
            counts,
            heat: vec![vec![0.0; ne]; nl],
            since_swap: 0,
            swaps: 0,
            drafts: 0,
            _zero: zero.context("no DFly2 layers")?,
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
            tt => anyhow::bail!("fitq2-dfly2: unsupported gemv dtype {tt:?}"),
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

    /// Gather target `win_kv` (last `<= window` valid positions up to `pos`) + `comp_kv[topk_row]` (FP16 -> BF16)
    /// 100% on GPU 1 in ONE kernel launch (`fitq2_gather_ctx_f16_to_bf16` — zero dtoh/sync stalls!).
    fn gather_target_ctx_gpu(
        &self,
        m: &Fitq2CudaModel,
        st: &CudaState,
        kv_layer: usize,
        topk_row: &[i32],
        pos: usize,
        hd: usize,
    ) -> Result<usize> {
        let g = &m.g1.gpu;
        let win_n = self.window.min(pos + 1);
        let win_start = pos + 1 - win_n;
        let ls_w = &st.layers[kv_layer];
        let cs = st.comp_src;
        let (comp_ptr, clen) = match st.layers[cs].comp_kv {
            Some(ref cbuf) => (cbuf.ptr, st.layers[cs].comp_len),
            None => (0u64, 0usize),
        };
        let n_k = topk_row.len().min(self.max_ctx.saturating_sub(win_n));
        let tk_ptr = if n_k > 0 {
            g.htod_sync(self.b.corr_ctx_idx.ptr, &topk_row[..n_k])?;
            self.b.corr_ctx_idx.ptr
        } else {
            0u64
        };
        let n_ctx = win_n + n_k;
        if n_ctx > 0 {
            g.launch(
                m.g1.fm.gather_ctx_f16_to_bf16,
                (n_ctx as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(ls_w.win_kv.ptr),
                    Arg::I(WIN_CAP as i32),
                    Arg::I(win_start as i32),
                    Arg::I(win_n as i32),
                    Arg::P(comp_ptr),
                    Arg::I(clen as i32),
                    Arg::P(tk_ptr),
                    Arg::I(n_k as i32),
                    Arg::P(self.b.ctx_bf16.ptr),
                    Arg::I(hd as i32),
                ],
            )?;
        }
        Ok(n_ctx)
    }

    /// Draft `block - 1` (= 5) tokens after position `pos` (where `anchor` is the token to feed at `pos + 1`,
    /// and `prev_hidden` is the target's post-`out_norm` hidden state at `pos`).
    pub fn draft(
        &mut self,
        m: &Fitq2CudaModel,
        st: &CudaState,
        pos: usize,
        anchor: u32,
        prev_hidden: &[f32],
        topk_rows: &[Vec<i32>],
    ) -> Result<Vec<u32>> {
        let g = &m.g1.gpu;
        let c = &m.cfg;
        g.bind();
        let (d, hc, hd, nh, bl) = (c.dim, c.hc, c.head_dim, c.n_heads, self.block);
        let (inter, k) = (c.inter, self.top_k);
        let b = &self.b;
        let f4 = |n: usize| n * 4;

        let prof_df = std::env::var_os("DSX_DFLY2_PROF").is_some();
        let t_df_all = if prof_df { Some(Instant::now()) } else { None };
        // --- 1. Build slot embeddings with MTPFusion at slot 0 ---
        let e0 = &m.embed[anchor as usize * d..(anchor as usize + 1) * d];
        let en0 = rmsnorm_cpu(e0, &self.fusion.enorm, c.eps);
        let hn0 = rmsnorm_cpu(prev_hidden, &self.fusion.hnorm, c.eps);
        let mut fin = Vec::with_capacity(2 * d);
        fin.extend_from_slice(&en0);
        fin.extend_from_slice(&hn0);
        g.htod_sync(b.fusion_in.ptr, &fin)?;
        self.gemv_t(g, &self.fusion.eh_proj, b.fusion_in.ptr, b.fusion_out.ptr, 1)?;
        let fout: Vec<f32> = g.download(b.fusion_out.ptr, d)?;
        let mut slot0_e = vec![0.0f32; d];
        for j in 0..d {
            slot0_e[j] = e0[j] + self.fusion.gate[j] * fout[j];
        }
        round_bf16_slice(&mut slot0_e);

        let emask = &m.embed[self.mask_token_id as usize * d..(self.mask_token_id as usize + 1) * d];
        let mut h = vec![0.0f32; bl * hc * d];
        for i in 0..bl {
            let src = if i == 0 { &slot0_e[..] } else { emask };
            for s in 0..hc {
                h[(i * hc + s) * d..(i * hc + s + 1) * d].copy_from_slice(src);
            }
        }
        g.htod_sync(b.h.ptr, &h)?;
        let mut pre = vec![0.0f32; bl * 24];
        for i in 0..bl {
            pre[i * 24] = 1.0;
        }
        g.htod_sync(b.mix_f.ptr, &pre)?;
        g.htod_sync(b.pos.ptr, &(0..bl).map(|i| (pos + 1 + i) as i32).collect::<Vec<i32>>())?;

        // --- 2. Run 3 DFly2 draft layers in parallel over all `block=6` rows ---
        let t_df_l = if prof_df { Some(Instant::now()) } else { None };
        let gsz = nh * hd / c.o_groups;
        let mut last_n_ctx = 0usize;
        for (li, l) in self.layers.iter().enumerate() {
            let tk = topk_rows.get(li).map(|v| v.as_slice()).unwrap_or(&[]);
            let n_ctx = self.gather_target_ctx_gpu(m, st, self.target_kv_layers[li], tk, pos, hd)?;
            if li + 1 == self.layers.len() {
                last_n_ctx = n_ctx;
            }
            if n_ctx > 0 && n_ctx != self.cached_ctx_len {
                let cidx: Vec<i32> = (0..bl * n_ctx).map(|j| (j % n_ctx) as i32).collect();
                g.htod_sync(b.ctx_idx.ptr, &cidx)?;
                self.cached_ctx_len = n_ctx;
            }

            self.launch(g, "hc_dots_t", (6, (bl as u32).div_ceil(4), 1), 256, &[Arg::P(l.hc_attn.0.buf.ptr), Arg::P(b.h.ptr), Arg::P(b.mix_a.ptr), Arg::I((hc * d) as i32), Arg::F(c.eps), Arg::I(bl as i32)])?;
            self.launch(g, "hc_finish_w", ((bl as u32).div_ceil(4), 1, 1), 128, &[Arg::P(b.mix_a.ptr), Arg::P(l.hc_attn.1.ptr), Arg::P(l.hc_attn.2.ptr), Arg::F(c.hc_eps), Arg::I(c.sinkhorn_iters as i32), Arg::I(bl as i32)])?;
            self.launch(g, "hc_pre", (bl as u32, 1, 1), 256, &[Arg::P(b.h.ptr), Arg::P(b.mix_f.ptr), Arg::I(0), Arg::P(b.x.ptr), Arg::I(d as i32)])?;
            self.rms_rows(g, b.x.ptr, &l.attn_norm, b.x.ptr, d, bl, true, c.eps)?;
            self.gemv_t(g, &l.q_a, b.x.ptr, b.qr.ptr, bl)?;
            self.rms_rows(g, b.qr.ptr, &l.q_a_norm, b.qr.ptr, c.q_lora, bl, true, c.eps)?;
            self.gemv_t(g, &l.q_b, b.qr.ptr, b.q.ptr, bl)?;
            self.launch(g, "rope_pos", (bl as u32, 1, 1), 256, &[Arg::P(b.q.ptr), Arg::P(b.freqs_comp.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((nh * hd) as i32), Arg::P(b.pos.ptr), Arg::I(0)])?;
            self.gemv_t(g, &l.kv, b.x.ptr, b.kv.ptr, bl)?;
            for i in 0..bl {
                self.launch(g, "kv_norm_rope_store", (1, 1, 1), 1024, &[Arg::P(b.kv.ptr + f4(i * hd) as u64), Arg::P(l.kv_norm.ptr), Arg::I(hd as i32), Arg::F(c.eps), Arg::P(b.freqs_comp.ptr), Arg::I(c.rope_dim as i32), Arg::I((pos + 1 + i) as i32), Arg::P(b.blk.ptr + (i * hd * 2) as u64)])?;
            }
            let s = (n_ctx + bl).div_ceil(32);
            let scale = 1.0 / (hd as f32).sqrt();
            self.launch(g, "sparse_attn_tile", (bl as u32, (nh / 16) as u32, s as u32), 256, &[Arg::P(b.q.ptr), Arg::P(b.ctx_bf16.ptr), Arg::P(b.ctx_idx.ptr), Arg::I(n_ctx as i32), Arg::P(b.blk.ptr), Arg::P(b.blk_idx.ptr), Arg::I(bl as i32), Arg::P(b.attn_part.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::F(scale)])?;
            self.launch(g, "sparse_attn_merge", (bl as u32, nh as u32, 1), 256, &[Arg::P(b.attn_part.ptr), Arg::I(s as i32), Arg::P(l.sinks.ptr), Arg::P(b.o.ptr), Arg::I(nh as i32), Arg::I(hd as i32)])?;
            self.launch(g, "rope_pos", (bl as u32, 1, 1), 256, &[Arg::P(b.o.ptr), Arg::P(b.freqs_comp.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((nh * hd) as i32), Arg::P(b.pos.ptr), Arg::I(1)])?;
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

        // --- 3. Final norm for all `block` slots ---
        self.launch(g, "hc_pre", (bl as u32, 1, 1), 256, &[Arg::P(b.h.ptr), Arg::P(b.mix_f.ptr), Arg::I(0), Arg::P(b.x.ptr), Arg::I(d as i32)])?;
        self.rms_rows(g, b.x.ptr, &self.final_norm, b.x.ptr, d, bl, false, c.eps)?;
        let h_all: Vec<f32> = g.download(b.x.ptr, bl * d)?;
        let df_layers_ms = t_df_l.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        let t_df_c = if prof_df { Some(Instant::now()) } else { None };
        let mut df_lmh_ms = 0.0f64;

        // --- 4. Slot 0 predicts first draft token `y_0`; seed attentive block key 0 with (h_0, anchor) ---
        let make_inp = |slot: usize, prev_tok: u32| -> Vec<f32> {
            let hk = &h_all[slot * d..(slot + 1) * d];
            let hn = rmsnorm_cpu(hk, &self.corr.hidden_norm, c.eps);
            let pe = &m.embed[prev_tok as usize * d..(prev_tok as usize + 1) * d];
            let en = rmsnorm_cpu(pe, &self.corr.embed_norm, c.eps);
            let mut inp = Vec::with_capacity(2 * d);
            inp.extend_from_slice(&hn);
            inp.extend_from_slice(&en);
            inp
        };
        // GPU-side block key store (1 kernel launch, zero dtoh/sync/htod round-trips!).
        // Assumes `b.corr_in` already contains `inp`.
        let store_block_key_gpu = |slot: usize, slot_pos: usize| -> Result<()> {
            self.gemv_t(g, &self.corr.kv_in, b.corr_in.ptr, b.corr_kv.ptr, 1)?;
            self.launch(
                g,
                "kv_norm_rope_store",
                (1, 1, 1),
                1024,
                &[
                    Arg::P(b.corr_kv.ptr),
                    Arg::P(self.corr.kv_norm.ptr),
                    Arg::I(hd as i32),
                    Arg::F(c.eps),
                    Arg::P(b.freqs_comp.ptr),
                    Arg::I(c.rope_dim as i32),
                    Arg::I(slot_pos as i32),
                    Arg::P(b.corr_k_bf16.ptr + (slot * hd * 2) as u64),
                ],
            )
        };
        // Seed block key 0 (slot 0 uses anchor twice per AngelSpec).
        // Per AngelSpec/vLLM speculator.py: slot 0 is NEVER sampled! Draft tokens 0..5 come from slots 1..=5,
        // with `previous` starting at `anchor`.
        let inp0 = make_inp(0, anchor);
        g.htod_sync(b.corr_in.ptr, &inp0)?;
        store_block_key_gpu(0, pos + 1)?;
        let mut tok_buf = [0u32; 1];
        let mut drafts = Vec::with_capacity(bl - 1);
        let mut prev_tok = anchor;

        // --- 5. Autoregressive hidden_correction + GPU attentive_correction for slots 1..bl ---
        let scale = 1.0 / (hd as f32).sqrt();
        for slot in 1..bl {
            let slot_pos = pos + 1 + slot;
            let pos_ptr = b.pos.ptr + (slot * 4) as u64;
            let inp = make_inp(slot, prev_tok);
            g.htod_sync(b.corr_in.ptr, &inp)?;

            // (a) SwiGLU MLP delta — keep result on GPU in `b.fusion_out` (zero dtoh!)
            self.gemv_t(g, &self.corr.gate_proj, b.corr_in.ptr, b.corr_g.ptr, 1)?;
            self.gemv_t(g, &self.corr.up_proj, b.corr_in.ptr, b.corr_u.ptr, 1)?;
            let inter_c = self.corr.gate_proj.rows;
            self.launch(
                g,
                "swiglu",
                ((inter_c as u32).div_ceil(256), 1, 1),
                256,
                &[
                    Arg::P(b.corr_g.ptr),
                    Arg::P(b.corr_u.ptr),
                    Arg::I(inter_c as i32),
                    Arg::P(0),
                    Arg::P(b.corr_g.ptr),
                    Arg::I(inter_c as i32),
                    Arg::F(1e30),
                ],
            )?;
            self.gemv_t(g, &self.corr.down_proj, b.corr_g.ptr, b.fusion_out.ptr, 1)?;

            // (b) GPU Attentive correction delta (context latents of L36 + gated block keys 0..=slot)
            store_block_key_gpu(slot, slot_pos)?;
            self.gemv_t(g, &self.corr.q_in, b.corr_in.ptr, b.corr_qr.ptr, 1)?;
            self.rms_rows(g, b.corr_qr.ptr, &self.corr.q_norm, b.corr_qr.ptr, c.q_lora, 1, true, c.eps)?;
            self.gemv_t(g, &self.corr.wq_b, b.corr_qr.ptr, b.corr_q.ptr, 1)?;
            self.launch(g, "rope_pos", (1, 1, 1), 256, &[Arg::P(b.corr_q.ptr), Arg::P(b.freqs_comp.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((nh * hd) as i32), Arg::P(pos_ptr), Arg::I(0)])?;
            self.gemv_t(g, &self.corr.block_gate, b.corr_in.ptr, b.corr_out.ptr, 1)?;
            g.launch(
                m.g1.fm.dfly2_corr_attn_f32,
                (nh as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(b.corr_q.ptr),
                    Arg::P(b.ctx_bf16.ptr),
                    Arg::I(last_n_ctx as i32),
                    Arg::P(self.corr.attn_sink.ptr),
                    Arg::P(b.corr_k_bf16.ptr),
                    Arg::I((slot + 1) as i32),
                    Arg::I(slot as i32),
                    Arg::P(self.corr.block_rel_bias.ptr),
                    Arg::I(self.corr.max_block_slots as i32),
                    Arg::P(self.corr.block_sink.ptr),
                    Arg::P(b.corr_out.ptr),
                    Arg::P(self.corr.block_gate_bias.ptr),
                    Arg::P(b.corr_o.ptr),
                    Arg::I(hd as i32),
                    Arg::F(scale),
                ],
            )?;
            self.launch(g, "rope_pos", (1, 1, 1), 256, &[Arg::P(b.corr_o.ptr), Arg::P(b.freqs_comp.ptr), Arg::I(nh as i32), Arg::I(hd as i32), Arg::I(c.rope_dim as i32), Arg::I((nh * hd) as i32), Arg::P(pos_ptr), Arg::I(1)])?;
            self.launch(g, "fake_fp8", (((nh * hd) as u32 / 32).div_ceil(8), 1, 1), 256, &[Arg::P(b.corr_o.ptr), Arg::I((nh * hd) as i32)])?;
            let rw = c.o_groups * c.o_lora;
            for gi in 0..c.o_groups {
                self.gemv_rows_ld(g, &self.corr.wo_a, gi * c.o_lora, c.o_lora, b.corr_o.ptr + f4(gi * gsz) as u64, nh * hd, b.corr_r.ptr + f4(gi * c.o_lora) as u64, rw, 1)?;
            }
            self.launch(g, "round_bf16", ((rw as u32).div_ceil(256), 1, 1), 256, &[Arg::P(b.corr_r.ptr), Arg::I(rw as i32)])?;
            self.gemv_t(g, &self.corr.wo_b, b.corr_r.ptr, b.corr_out.ptr, 1)?;

            // (c) Fuse h_corr = h_k + mlp_delta + attn_delta 100% ON GPU (zero 3x dtoh/htod round-trips!)
            let h_slot_ptr = b.x.ptr + f4(slot * d) as u64;
            g.launch(m.g1.fm.add_rows, ((d as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(b.corr_out.ptr), Arg::P(b.fusion_out.ptr), Arg::I(d as i32),
            ])?;
            g.launch(m.g1.fm.add_rows, ((d as u32).div_ceil(256), 1, 1), 256, 0, &[
                Arg::P(b.corr_out.ptr), Arg::P(h_slot_ptr), Arg::I(d as i32),
            ])?;
            let t_lh = if prof_df { Some(Instant::now()) } else { None };
            m.run_lm_head_f32(b.corr_out.ptr, b.logits.ptr, 1)?;
            g.launch(
                m.g1.fm.argmax_rows_f32,
                (1, 1, 1),
                256,
                0,
                &[Arg::P(b.logits.ptr), Arg::P(m.g1.sc.exp_idx.ptr), Arg::I(c.vocab as i32)],
            )?;
            g.dtoh(&mut tok_buf, m.g1.sc.exp_idx.ptr)?;
            g.sync()?;
            if let Some(t) = t_lh { df_lmh_ms += t.elapsed().as_secs_f64() * 1000.0; }
            prev_tok = tok_buf[0];
            drafts.push(prev_tok);
        }
        if let Some(t_all) = t_df_all {
            let corr_ms = t_df_c.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
            eprintln!(
                "dfly2-prof layers={df_layers_ms:.2}ms corr={corr_ms:.2}ms (lmh={df_lmh_ms:.2}ms) tot={:.2}ms",
                t_all.elapsed().as_secs_f64() * 1000.0
            );
        }

        self.since_swap += 1;
        self.drafts += 1;
        Ok(drafts)
    }

    fn moe(&self, g: &Gpu, c: &dsx_core::model::Config, li: usize, l: &DFlyLayer, bl: usize, k: usize, inter: usize) -> Result<()> {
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

/// Extract row `row_idx` of each target index layer's top-k capture.
fn extract_topk_rows(tc: &TapCapture, layers: &[usize], row_idx: usize) -> Vec<Vec<i32>> {
    layers
        .iter()
        .map(|l| {
            if let Some((k, flat)) = tc.topk.get(l) {
                let s = row_idx * k;
                if s + k <= flat.len() {
                    return flat[s..s + k].to_vec();
                }
            }
            Vec::new()
        })
        .collect()
}

/// Single-stream greedy generation with DFly2-B6 speculative decoding on GPU 1.
/// Exact greedy parity with `generate_cuda`.
pub fn generate_dfly2_cuda(
    m: &mut Fitq2CudaModel,
    df: &mut Fitq2DFly2,
    prompt: &[u32],
    n: usize,
    use_copy_gate: bool,
) -> Result<crate::fitq2_dspark::SpecStats> {
    let swap_on = std::env::var("FITQ2_SWAP").ok().as_deref() == Some("1");
    let swap_prefill_max: usize = std::env::var("FITQ2_SWAP_PREFILL_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let swap_min_heat: f64 = std::env::var("FITQ2_SWAP_MIN_HEAT").ok().and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let (mut swap_heat, mut swap_prev) = m.init_swap_state();
    let mut st = CudaState::new(m, prompt.len() + n + df.block + 64)?;
    let mut tc = TapCapture::for_layers(vec![], df.target_index_layers.clone(), true);
    let t0 = Instant::now();
    let mut last_logits = Vec::new();
    let mut prev_hidden = vec![0.0f32; m.cfg.dim];
    let mut topk_rows = vec![Vec::new(); df.target_index_layers.len()];
    if prompt.len() > 1 {
        let _ = m.prefill_one_pass(std::slice::from_mut(&mut st), &prompt[..prompt.len() - 1], crate::fitq2_cuda::MAX_CHUNK)?;
    }
    if let Some(l) = m.prefill_chunk_tap(&mut st, &prompt[prompt.len() - 1..], true, Some(&mut tc))? {
        last_logits = l;
    }
    {
        let d = m.cfg.dim;
        prev_hidden.copy_from_slice(&tc.last_hidden[0..d]);
        topk_rows = extract_topk_rows(&tc, &df.target_index_layers, 0);
    }
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if swap_on && swap_prefill_max > 0 {
        let ts0 = Instant::now();
        let nsw = m.maintain_swaps(&mut swap_heat, &mut swap_prev, swap_prefill_max, swap_min_heat, 1.0)?;
        if nsw > 0 {
            eprintln!("fitq2-swap: dfly2 post-prefill promoted {nsw} experts in {:.1} ms", ts0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    *m.stats.lock().unwrap() = crate::fitq2_cuda::Fitq2CudaStats::default();

    let mut out = Vec::with_capacity(n);
    let mut next = crate::fitq2_cuda::greedy(&last_logits);
    out.push(next);
    let mut ctrl = crate::spec::SpecControl::new(df.block - 1);
    ctrl.begin(prompt);
    ctrl.note_token(next);

    let td = Instant::now();
    let mut steps = 0usize;
    let mut draft_ms = 0.0f64;
    let mut verify_ms = 0.0f64;
    let mut drafted = 0usize;
    let mut accepted = 0usize;

    while out.len() < n {
        let want = (n - out.len()).min(df.block - 1);
        let p0 = st.pos;
        let do_draft = !use_copy_gate || ctrl.copying();
        if do_draft && want >= 1 {
            let td0 = Instant::now();
            let mut dtoks = df.draft(m, &st, p0.saturating_sub(1), next, &prev_hidden, &topk_rows)?;
            draft_ms += td0.elapsed().as_secs_f64() * 1000.0;
            dtoks.truncate(want);

            if !dtoks.is_empty() {
                let mut verify_in = Vec::with_capacity(1 + dtoks.len());
                verify_in.push(next);
                verify_in.extend_from_slice(&dtoks);
                drafted += dtoks.len();

                let tv0 = Instant::now();
                let (preds, snap): (Vec<u32>, VerifySnap) = m.forward_verify_greedy(&mut st, &verify_in, Some(&mut tc))?;
                verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
                steps += 1;

                let mut k_acc = 0usize;
                for i in 0..dtoks.len() {
                    if preds[i] == dtoks[i] {
                        k_acc += 1;
                    } else {
                        break;
                    }
                }
                let kept = 1 + k_acc;
                if std::env::var_os("DSX_SPEC_DEBUG").is_some() {
                    eprintln!("dfly2-dbg p0={p0} dtoks={dtoks:?} preds={:?} k_acc={k_acc}", &preds[..dtoks.len() + 1]);
                }
                m.keep_verify(&mut st, &snap, kept)?;
                let d = m.cfg.dim;
                prev_hidden.copy_from_slice(&tc.last_hidden[k_acc * d..(k_acc + 1) * d]);
                topk_rows = extract_topk_rows(&tc, &df.target_index_layers, k_acc);
                df.maintain(m)?;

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
        let tv0 = Instant::now();
        let (preds, _snap) = m.forward_verify_greedy(&mut st, &[next], Some(&mut tc))?;
        verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
        steps += 1;
        let d = m.cfg.dim;
        prev_hidden.copy_from_slice(&tc.last_hidden[..d]);
        topk_rows = extract_topk_rows(&tc, &df.target_index_layers, 0);
        next = preds[0];
        out.push(next);
        ctrl.note_token(next);
    }
    let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
    Ok(crate::fitq2_dspark::SpecStats {
        tokens: out,
        prefill_ms,
        decode_ms,
        steps,
        draft_ms,
        verify_ms,
        drafted,
        accepted,
        swaps: df.swaps,
    })
}


/// Statistics for batched speculative decoding (`B >= 1` concurrent streams with DFly2-B6).
pub struct BatchSpecStats {
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tokens: Vec<Vec<u32>>,
    pub steps: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub draft_ms: f64,
    pub verify_ms: f64,
}

/// Batched speculative decoding (`B = 1..=8` concurrent streams) with DFly2-B6!
/// Prefills all `B` streams in ONE 1-pass `prefill_one_pass` super-batch, then verifies all `B`
/// streams together in ONE fused `forward_verify_batch_greedy` call per step (`B * k_tok` tokens),
/// reading every routed GPU/PCIe expert ONCE across all `B * k_tok` verify tokens!
pub fn generate_dfly2_batch_cuda(
    m: &mut Fitq2CudaModel,
    df: &mut Fitq2DFly2,
    prompt: &[u32],
    batch: usize,
    n: usize,
    use_copy_gate: bool,
) -> Result<BatchSpecStats> {
    if batch == 1 {
        let ss = generate_dfly2_cuda(m, df, prompt, n, use_copy_gate)?;
        return Ok(BatchSpecStats {
            prefill_ms: ss.prefill_ms,
            decode_ms: ss.decode_ms,
            tokens: vec![ss.tokens],
            steps: ss.steps,
            drafted: ss.drafted,
            accepted: ss.accepted,
            draft_ms: ss.draft_ms,
            verify_ms: ss.verify_ms,
        });
    }
    anyhow::ensure!(batch >= 1 && batch <= 8, "generate_dfly2_batch_cuda expects B in 1..=8, got {batch}");
    let swap_on = std::env::var("FITQ2_SWAP").ok().as_deref() == Some("1");
    let swap_prefill_max: usize = std::env::var("FITQ2_SWAP_PREFILL_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
    let swap_min_heat: f64 = std::env::var("FITQ2_SWAP_MIN_HEAT").ok().and_then(|s| s.parse().ok()).unwrap_or(2.0);
    let (mut swap_heat, mut swap_prev) = m.init_swap_state();

    let mut states: Vec<CudaState> = (0..batch)
        .map(|_| CudaState::new(m, prompt.len() + n + df.block + 64))
        .collect::<Result<Vec<_>>>()?;
    let mut tc = TapCapture::for_layers(vec![], df.target_index_layers.clone(), true);
    let d = m.cfg.dim;

    let t0 = Instant::now();
    if prompt.len() > 1 {
        let _ = m.prefill_one_pass(&mut states, &prompt[..prompt.len() - 1], crate::fitq2_cuda::MAX_CHUNK)?;
    }
    let last_tok_per_stream: Vec<Vec<u32>> = vec![vec![prompt[prompt.len() - 1]]; batch];
    let (first_preds, _) = {
        let mut refs: Vec<&mut CudaState> = states.iter_mut().collect();
        m.forward_verify_batch_greedy(&mut refs, &last_tok_per_stream, Some(&mut tc))?
    };
    let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

    if swap_on && swap_prefill_max > 0 {
        let ts0 = Instant::now();
        let nsw = m.maintain_swaps(&mut swap_heat, &mut swap_prev, swap_prefill_max, swap_min_heat, 1.0)?;
        if nsw > 0 {
            eprintln!("fitq2-swap: dfly2-batch(B={batch}) post-prefill promoted {nsw} experts in {:.1} ms", ts0.elapsed().as_secs_f64() * 1000.0);
        }
    }
    *m.stats.lock().unwrap() = crate::fitq2_cuda::Fitq2CudaStats::default();

    let mut outs: Vec<Vec<u32>> = (0..batch).map(|_| Vec::with_capacity(n)).collect();
    let mut nexts: Vec<u32> = (0..batch).map(|si| first_preds[si][0]).collect();
    let mut prev_hiddens: Vec<Vec<f32>> = (0..batch)
        .map(|si| tc.last_hidden[si * d..(si + 1) * d].to_vec())
        .collect();
    let mut topk_rows_all: Vec<Vec<Vec<i32>>> = (0..batch)
        .map(|si| extract_topk_rows(&tc, &df.target_index_layers, si))
        .collect();
    let mut ctrls: Vec<crate::spec::SpecControl> = (0..batch)
        .map(|si| {
            let mut c = crate::spec::SpecControl::new(df.block - 1);
            c.begin(prompt);
            c.note_token(nexts[si]);
            c
        })
        .collect();
    for si in 0..batch {
        outs[si].push(nexts[si]);
    }

    let td = Instant::now();
    let mut steps = 0usize;
    let mut draft_ms = 0.0f64;
    let mut verify_ms = 0.0f64;
    let mut drafted = 0usize;
    let mut accepted = 0usize;

    while outs.iter().any(|o| o.len() < n) {
        let mut drafts_per_stream: Vec<Vec<u32>> = vec![Vec::new(); batch];
        let mut max_d = 0usize;
        for si in 0..batch {
            let rem = n.saturating_sub(outs[si].len());
            if rem == 0 { continue; }
            let want = rem.min(df.block - 1);
            let do_draft = !use_copy_gate || ctrls[si].copying();
            if do_draft && want >= 1 {
                let td0 = Instant::now();
                let mut dtoks = df.draft(m, &states[si], states[si].pos.saturating_sub(1), nexts[si], &prev_hiddens[si], &topk_rows_all[si])?;
                draft_ms += td0.elapsed().as_secs_f64() * 1000.0;
                dtoks.truncate(want);
                max_d = max_d.max(dtoks.len());
                drafts_per_stream[si] = dtoks;
            }
        }
        let k_tok = 1 + max_d;
        let mut verify_in: Vec<Vec<u32>> = Vec::with_capacity(batch);
        for si in 0..batch {
            let mut v = Vec::with_capacity(k_tok);
            v.push(nexts[si]);
            v.extend_from_slice(&drafts_per_stream[si]);
            while v.len() < k_tok {
                v.push(nexts[si]);
            }
            drafted += drafts_per_stream[si].len();
            verify_in.push(v);
        }

        let tv0 = Instant::now();
        let (preds, snaps) = {
            let mut refs: Vec<&mut CudaState> = states.iter_mut().collect();
            m.forward_verify_batch_greedy(&mut refs, &verify_in, Some(&mut tc))?
        };
        verify_ms += tv0.elapsed().as_secs_f64() * 1000.0;
        steps += 1;

        for si in 0..batch {
            let rem = n.saturating_sub(outs[si].len());
            if rem == 0 {
                // Stream already finished; rewind all k_tok dummy tokens so state stays bounded
                m.keep_verify_slot(&mut states[si], si, &snaps[si], 0)?;
                continue;
            }
            let dtoks = &drafts_per_stream[si];
            let mut k_acc = 0usize;
            for i in 0..dtoks.len() {
                if preds[si][i] == dtoks[i] {
                    k_acc += 1;
                } else {
                    break;
                }
            }
            let bonus = preds[si][k_acc];
            accepted += k_acc;
            let keep_n = (1 + k_acc).min(k_tok);
            m.keep_verify_slot(&mut states[si], si, &snaps[si], keep_n)?;

            let mut pushed = 0usize;
            for i in 0..k_acc {
                if outs[si].len() < n {
                    outs[si].push(dtoks[i]);
                    ctrls[si].note_token(dtoks[i]);
                    pushed += 1;
                }
            }
            if outs[si].len() < n {
                outs[si].push(bonus);
                ctrls[si].note_token(bonus);
                let _ = pushed;
            }
            nexts[si] = bonus;
            let row = si * k_tok + k_acc;
            prev_hiddens[si].copy_from_slice(&tc.last_hidden[row * d..(row + 1) * d]);
            topk_rows_all[si] = extract_topk_rows(&tc, &df.target_index_layers, row);
        }
        df.maintain(m)?;
    }
    let decode_ms = td.elapsed().as_secs_f64() * 1000.0;
    Ok(BatchSpecStats {
        prefill_ms,
        decode_ms,
        tokens: outs,
        steps,
        drafted,
        accepted,
        draft_ms,
        verify_ms,
    })
}
