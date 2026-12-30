//! Muse-Glimmer-1.5-30B FITQ2-3.8bpw text-tower engine for sm_75 (RTX 2080 Ti).
//!
//! Weights stay in their packed FITQ2 form on the GPU; each projection reuses
//! the tested `fitq2` block-128 INT8 GEMV kernels (`fitq2_m1_x2_kernel` for
//! M=1 and `fitq2_m8_xnv_kernel` for 2..8-token chunks) plus the block-128
//! Hadamard/sign rotations. This module adds the Muse-specific embedding
//! (int8row + scaleless RMSNorm), centered sandwich RMSNorms, QK scaleless
//! norm, NeoX half-split RoPE on sliding layers, gated attention, SwiGLU MLP,
//! plain8 LM head, logit scaling/soft-capping, and the sliding-window (2048,
//! 39 layers) + full NoPE (13 layers) KV caches.

use anyhow::{Context, Result, bail, ensure};
use cudarc::driver::sys as cu;
use dsx_core::fitq2::FitqManifest;
use dsx_core::safetensors::SafeTensors;
use serde_json::Value;
use std::path::Path;
use std::time::Instant;

use crate::fitq2_engine::{decode_exact, dequant_dense, part_bytes};
use crate::fitq2_gpu;
use crate::muse_chat::{Rng, sample_from_dist, target_top_dist};
use crate::gpu::{Arg, Buf, Gpu, Kernel};

const MUSE_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/muse.fatbin"));
const FITQ2_FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/fitq2.fatbin"));

const MAX_M: usize = 8;
const CAP_ROWS: usize = 16;
const CAP_SLOTS: usize = 5;
const TARGET_CAPTURE_LAYERS: [usize; CAP_SLOTS] = [1, 13, 25, 37, 49];
const RING_CELLS: usize = 4096;
const N_Q_HEADS: usize = 32;
const N_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 128;
const Q_DIM: usize = N_Q_HEADS * HEAD_DIM;
const KV_DIM: usize = N_KV_HEADS * HEAD_DIM;

#[derive(Debug, Clone)]
pub struct MuseConfig {
    pub hidden: usize,
    pub inter: usize,
    pub n_layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub sliding_window: usize,
    pub rms_eps: f32,
    pub post_eps: f32,
    pub qk_scale: f32,
    pub out_mult: f32,
    pub softcap: f32,
    pub sliding: Vec<bool>,
    pub use_rope: Vec<bool>,
    pub bos: u32,
    pub eos: Vec<u32>,
}

impl MuseConfig {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let v: Value = serde_json::from_slice(
            &std::fs::read(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?,
        )
        .context("config.json: invalid JSON")?;
        let t = v.get("text_config").context("config.json: missing text_config")?;
        let u = |k: &str| -> Result<usize> {
            t.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .with_context(|| format!("config.json text_config.{k} missing"))
        };
        let f = |k: &str| -> Result<f32> {
            t.get(k)
                .and_then(Value::as_f64)
                .map(|x| x as f32)
                .with_context(|| format!("config.json text_config.{k} missing"))
        };
        let hidden = u("hidden_size")?;
        let inter = u("intermediate_size")?;
        let n_layers = u("num_hidden_layers")?;
        let n_q_heads = u("num_attention_heads")?;
        let n_kv_heads = u("num_key_value_heads")?;
        let head_dim = u("head_dim")?;
        let vocab = u("vocab_size")?;
        let sliding_window = u("sliding_window")?;
        ensure!(
            hidden == 6656
                && inter == 19968
                && n_layers == 52
                && n_q_heads == 32
                && n_kv_heads == 2
                && head_dim == 128
                && vocab == 202048,
            "unexpected Muse-Glimmer geometry: hidden={hidden} inter={inter} layers={n_layers} qh={n_q_heads} kvh={n_kv_heads} hd={head_dim} vocab={vocab}"
        );
        let layer_types = t
            .get("layer_types")
            .and_then(Value::as_array)
            .context("config.json: layer_types missing")?;
        let theta = t
            .get("layer_rope_theta")
            .and_then(Value::as_array)
            .context("config.json: layer_rope_theta missing")?;
        ensure!(
            layer_types.len() == n_layers && theta.len() == n_layers,
            "layer_types/layer_rope_theta length mismatch"
        );
        let sliding: Vec<bool> = layer_types
            .iter()
            .map(|x| x.as_str() == Some("sliding_attention"))
            .collect();
        let use_rope: Vec<bool> = theta
            .iter()
            .map(|x| x.as_f64().unwrap_or(0.0) != 0.0)
            .collect();
        ensure!(
            sliding.iter().filter(|&&s| s).count() == 39 && use_rope.iter().filter(|&&s| s).count() == 39,
            "expected 39 sliding / 39 RoPE layers, got {}/{}",
            sliding.iter().filter(|&&s| s).count(),
            use_rope.iter().filter(|&&s| s).count()
        );
        ensure!(
            sliding.iter().zip(use_rope.iter()).all(|(a, b)| a == b),
            "layer_types and layer_rope_theta disagree"
        );
        let bos = t
            .get("bos_token_id")
            .and_then(Value::as_u64)
            .unwrap_or(200000) as u32;
        let mut eos = vec![200001u32, 200008u32];
        if let Ok(text) = std::fs::read_to_string(dir.join("generation_config.json")) {
            if let Ok(g) = serde_json::from_str::<Value>(&text) {
                if let Some(arr) = g.get("eos_token_id").and_then(Value::as_array) {
                    let v: Vec<u32> = arr
                        .iter()
                        .filter_map(|x| x.as_u64().map(|y| y as u32))
                        .collect();
                    if !v.is_empty() {
                        eos = v;
                    }
                }
            }
        }
        Ok(Self {
            hidden,
            inter,
            n_layers,
            n_q_heads,
            n_kv_heads,
            head_dim,
            vocab,
            sliding_window,
            rms_eps: f("rms_norm_eps")?,
            post_eps: f("post_norm_eps")?,
            qk_scale: f("qk_scale_factor")?,
            out_mult: f("output_multiplier")?,
            softcap: f("final_logit_softcapping")?,
            sliding,
            use_rope,
            bos,
            eos,
        })
    }
}

struct MuseMod {
    _muse_module: cu::CUmodule,
    _fitq2_module: cu::CUmodule,
    quantize: Kernel,
    m1: [Kernel; 15],
    m8: [Kernel; 15],
    had128_sign_pad: Kernel,
    embed_norm: Kernel,
    rmsnorm: Kernel,
    rope: Kernel,
    kv_store: Kernel,
    attn_full: Kernel,
    attn_slide: Kernel,
    attn_gate: Kernel,
    swiglu: Kernel,
    add: Kernel,
    zero_f32: Kernel,
    zero_f64: Kernel,
    lmhead: Kernel,
    plain8_gemm1: Kernel,
    plain8_gemm8: Kernel,
    plain8_gemm16: Kernel,
    embed_raw: Kernel,
    capture_layer: Kernel,
    draft_conv: Kernel,
    draft_attn: Kernel,
}

impl MuseMod {
    fn load(gpu: &Gpu) -> Result<Self> {
        let muse_module = gpu.load_module_image(MUSE_FATBIN, "muse.fatbin")?;
        let fitq2_module = gpu.load_module_image(FITQ2_FATBIN, "fitq2.fatbin")?;
        let m = |name: &str| gpu.function_in(muse_module, name);
        let q = |name: &str| gpu.function_in(fitq2_module, name);
        let quantize = q("_Z15quantize_kernelPKfPjS1_PfPiPdii")?;
        let mut m1 = [quantize; 15];
        let mut m8 = [quantize; 15];
        for c in 8..=13usize {
            m1[c] = q(&format!(
                "_Z18fitq2_m1_x2_kernelILi{c}ELi4EEvPKjPKfS1_S3_PKdffiimmmPf"
            ))?;
            m8[c] = q(&format!(
                "_Z19fitq2_m8_xnv_kernelILi{c}ELi4ELi4EEvPKjPKfS1_S3_PKdffiimmmPf"
            ))?;
        }
        Ok(Self {
            _muse_module: muse_module,
            _fitq2_module: fitq2_module,
            quantize,
            m1,
            m8,
            had128_sign_pad: q("fitq2_had128_sign_pad")?,
            embed_norm: m("muse_embed_norm")?,
            rmsnorm: m("muse_rmsnorm_rows")?,
            rope: m("muse_rope_qk")?,
            kv_store: m("muse_kv_store_rows")?,
            attn_full: m("muse_attn_full_kernel")?,
            attn_slide: m("muse_attn_slide_kernel")?,
            attn_gate: m("muse_attn_gate")?,
            swiglu: m("muse_swiglu")?,
            add: m("muse_add_inplace")?,
            zero_f32: m("muse_zero_f32")?,
            zero_f64: m("muse_zero_f64")?,
            lmhead: m("muse_lmhead_plain8")?,
            plain8_gemm1: m("muse_plain8_gemm1")?,
            plain8_gemm8: m("muse_plain8_gemm8")?,
            plain8_gemm16: m("muse_plain8_gemm16")?,
            embed_raw: m("muse_embed_raw")?,
            capture_layer: m("muse_capture_layer")?,
            draft_conv: m("muse_draft_conv")?,
            draft_attn: m("muse_draft_attn")?,
        })
    }
}

struct GpuProj {
    name: String,
    n: usize,
    k: usize,
    code_idx: usize,
    unit: f32,
    centre: f32,
    streams: Buf,
    s_row: Buf,
    out_signs: Option<Buf>,
    sign_in: Buf,
}

struct LayerW {
    is_sliding: bool,
    use_rope: bool,
    full_idx: usize,
    slide_idx: usize,
    q: GpuProj,
    k: GpuProj,
    v: GpuProj,
    attn_gate: GpuProj,
    o: GpuProj,
    mlp_gate: GpuProj,
    mlp_up: GpuProj,
    mlp_down: GpuProj,
    input_norm: Buf,
    post_attn_norm: Buf,
    pre_ffn_norm: Buf,
    post_ffn_norm: Buf,
}

struct Scratch {
    x: Buf,
    normed: Buf,
    branch: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn_gate: Buf,
    attn_out: Buf,
    mlp_gate: Buf,
    mlp_up: Buf,
    mlp_act: Buf,
    rot: Buf,
    a32: Buf,
    bp: Buf,
    scales: Buf,
    suma: Buf,
    ct: Buf,
    tok_ids: Buf,
    rope_cos: Buf,
    rope_sin: Buf,
    logits: Buf,
    kv_full_k: Buf,
    kv_full_v: Buf,
    kv_slide_k: Buf,
    kv_slide_v: Buf,
    capture: Buf,
}


// ---------------------------------------------------------------------------
// DFlash-2 drafter (Muse-Glimmer-1.5-30B-assistant, FITQ2 plain8)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct DraftConfig {
    hidden: usize,
    inter: usize,
    n_layers: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    vocab: usize,
    block_size: usize,
    mask_token_id: u32,
    target_layers: Vec<usize>,
    conv_kernel: usize,
    conv_group: usize,
    selector_rank: usize,
    selector_top_k: usize,
    sliding_window: usize,
    rms_eps: f32,
    rope_theta: f64,
    out_mult: f32,
    softcap: Option<f32>,
}

impl DraftConfig {
    fn load(man: &FitqManifest) -> Result<Self> {
        let cfg = man
            .raw_meta
            .pointer("/drafter/source/config")
            .context("drafter manifest: missing meta.drafter.source.config")?;
        let u = |v: &Value, k: &str| -> Result<usize> {
            v.get(k)
                .and_then(Value::as_u64)
                .map(|x| x as usize)
                .with_context(|| format!("drafter config missing {k}"))
        };
        let dflash = cfg.get("dflash_config").context("drafter config missing dflash_config")?;
        let hidden = u(cfg, "hidden_size")?;
        let inter = u(cfg, "intermediate_size")?;
        let n_layers = u(cfg, "num_hidden_layers")?;
        let n_q_heads = u(cfg, "num_attention_heads")?;
        let n_kv_heads = u(cfg, "num_key_value_heads")?;
        let head_dim = u(cfg, "head_dim")?;
        let vocab = u(cfg, "vocab_size")?;
        let block_size = u(dflash, "block_size")?;
        let mask_token_id = u(dflash, "mask_token_id")? as u32;
        let target_layers: Vec<usize> = dflash
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .context("dflash_config.target_layer_ids missing")?
            .iter()
            .map(|x| Ok(x.as_u64().context("target_layer_ids entry")? as usize))
            .collect::<Result<_>>()?;
        let conv_kernel = u(dflash, "conv_kernel_size")?;
        let conv_group = u(dflash, "conv_group_size")?;
        let selector_rank = u(dflash, "selector_rank")?;
        let selector_top_k = u(dflash, "selector_top_k")?;
        let sliding_window = u(cfg, "sliding_window")?;
        let rms_eps = cfg.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-5) as f32;
        let rope_theta = cfg
            .pointer("/rope_parameters/rope_theta")
            .or_else(|| cfg.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(500000.0);
        let out_mult = dflash.get("output_multiplier").and_then(Value::as_f64).unwrap_or(1.0) as f32;
        let softcap = dflash
            .get("final_logit_softcapping")
            .and_then(Value::as_f64)
            .filter(|&v| v > 0.0)
            .map(|v| v as f32);
        ensure!(
            hidden == 6656
                && inter == 19968
                && n_layers == 5
                && n_q_heads == 32
                && n_kv_heads == 8
                && head_dim == 128
                && vocab == 202048
                && block_size == 16
                && conv_kernel == 2
                && conv_group == 16
                && selector_rank == 256
                && selector_top_k == 16
                && sliding_window == 2048
                && target_layers == vec![1, 13, 25, 37, 49],
            "unsupported DFlash drafter geometry: hidden={hidden} inter={inter} layers={n_layers} qh={n_q_heads} kvh={n_kv_heads} hd={head_dim} vocab={vocab} block={block_size} mask={mask_token_id} layers={target_layers:?} conv={conv_kernel}/{conv_group} sel={selector_rank}/{selector_top_k} sw={sliding_window}"
        );
        Ok(Self {
            hidden,
            inter,
            n_layers,
            n_q_heads,
            n_kv_heads,
            head_dim,
            vocab,
            block_size,
            mask_token_id,
            target_layers,
            conv_kernel,
            conv_group,
            selector_rank,
            selector_top_k,
            sliding_window,
            rms_eps,
            rope_theta,
            out_mult,
            softcap,
        })
    }
}

struct Plain8Proj {
    n: usize,
    k: usize,
    q: Buf,
    s_row: Buf,
}

fn load_plain8(
    gpu: &Gpu,
    st: &SafeTensors,
    man: &FitqManifest,
    name: &str,
) -> Result<Plain8Proj> {
    let rec = man
        .tensors
        .get(name)
        .with_context(|| format!("drafter manifest missing {name}"))?;
    ensure!(rec.kind == "plain8", "{name}: expected plain8, got {}", rec.kind);
    ensure!(rec.shape.len() == 2, "{name}: expected 2-D shape");
    let (n, k) = (rec.shape[0], rec.shape[1]);
    ensure!(
        k % 128 == 0 && n > 0,
        "{name}: unsupported plain8 shape {n}x{k}"
    );
    ensure!(
        rec.rot_in.unwrap_or(1) == 1
            && rec.rot_out.unwrap_or(1) == 1
            && rec.sign_in.as_ref().and_then(|s| s.as_deref()).is_none(),
        "{name}: expected unrotated plain8, got rot_in={:?} rot_out={:?} sign_in={:?}",
        rec.rot_in,
        rec.rot_out,
        rec.sign_in
    );
    let q_b = part_bytes(st, man, name, "u8")?;
    ensure!(q_b.len() == n * k, "{name}: u8 len {} != {}", q_b.len(), n * k);
    let q = gpu.upload(q_b)?;
    let sr_b = part_bytes(st, man, name, "s_row")?;
    let sr: Vec<f32> = sr_b
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    ensure!(sr.len() == n, "{name}: s_row len {} != {n}", sr.len());
    let s_row = gpu.upload(&sr)?;
    Ok(Plain8Proj { n, k, q, s_row })
}

struct DraftLayer {
    input_norm: Buf,
    post_attn_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    q: Plain8Proj,
    k: Plain8Proj,
    v: Plain8Proj,
    o: Plain8Proj,
    gate: Plain8Proj,
    up: Plain8Proj,
    down: Plain8Proj,
    attn_conv_proj: Plain8Proj,
    attn_conv_base: Buf,
    mlp_conv_proj: Plain8Proj,
    mlp_conv_base: Buf,
}

struct DraftScratch {
    x: Buf,
    normed: Buf,
    branch: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    attn_out: Buf,
    proj: Buf,
    proj2: Buf,
    conv_dyn: Buf,
    mlp_act: Buf,
    rot: Buf,
    a32: Buf,
    scales: Buf,
    suma: Buf,
    ct: Buf,
    tok_ids: Buf,
    rope_cos: Buf,
    rope_sin: Buf,
    block_k: Buf,
    block_v: Buf,
    logits: Buf,
}

struct MuseDrafter {
    cfg: DraftConfig,
    fc: Plain8Proj,
    hidden_norm: Buf,
    final_norm: Buf,
    selector_hidden: Plain8Proj,
    sel_prev: Vec<f32>,
    sel_next: Vec<f32>,
    layers: Vec<DraftLayer>,
    kv_k: Buf,
    kv_v: Buf,
    kv_layer_bytes: usize,
    sc: DraftScratch,
    rope_inv_freq: Vec<f64>,
    ctx_pos: usize,
}

impl MuseDrafter {
    fn load(gpu: &Gpu, dir: &Path) -> Result<Self> {
        let t0 = Instant::now();
        let man = FitqManifest::load(dir)?;
        let st = SafeTensors::open(dir, &[])?;
        let cfg = DraftConfig::load(&man)?;
        ensure!(
            cfg.target_layers == TARGET_CAPTURE_LAYERS.to_vec(),
            "drafter target layers {:?} != engine capture layers {:?}",
            cfg.target_layers,
            TARGET_CAPTURE_LAYERS
        );
        let d = cfg.hidden;
        let inter = cfg.inter;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let max_k = (cfg.target_layers.len() * d).max(inter).max(q_dim).max(d);
        let fc = load_plain8(gpu, &st, &man, "fc.weight")?;
        ensure!(fc.n == d && fc.k == cfg.target_layers.len() * d, "fc shape");
        let hidden_norm = load_norm(gpu, &st, &man, "hidden_norm.weight", false)?;
        let final_norm = load_norm(gpu, &st, &man, "norm.weight", false)?;
        let selector_hidden = load_plain8(
            gpu,
            &st,
            &man,
            "candidate_selector.hidden_projection.weight",
        )?;
        ensure!(
            selector_hidden.n == cfg.selector_rank && selector_hidden.k == d,
            "selector hidden projection shape"
        );
        let sel_prev = decode_exact(&st, &man, "candidate_selector.predecessor_codebook")?;
        let sel_next = decode_exact(&st, &man, "candidate_selector.successor_codebook")?;
        ensure!(
            sel_prev.len() == cfg.vocab * cfg.selector_rank
                && sel_next.len() == cfg.vocab * cfg.selector_rank,
            "selector codebook size"
        );
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for l in 0..cfg.n_layers {
            let p = format!("layers.{l}");
            let lp = |name: &str| load_plain8(gpu, &st, &man, &format!("{p}.{name}.weight"));
            let q = lp("self_attn.q_proj")?;
            let k = lp("self_attn.k_proj")?;
            let v = lp("self_attn.v_proj")?;
            let o = lp("self_attn.o_proj")?;
            let gate = lp("mlp.gate_proj")?;
            let up = lp("mlp.up_proj")?;
            let down = lp("mlp.down_proj")?;
            let attn_conv_proj = lp("attention_conv.kernel_projection")?;
            let mlp_conv_proj = lp("mlp_conv.kernel_projection")?;
            ensure!(
                q.n == q_dim && q.k == d
                    && k.n == kv_dim && k.k == d
                    && v.n == kv_dim && v.k == d
                    && o.n == d && o.k == q_dim
                    && gate.n == inter && gate.k == d
                    && up.n == inter && up.k == d
                    && down.n == d && down.k == inter
                    && attn_conv_proj.n == 2 * cfg.conv_kernel * (d / cfg.conv_group)
                    && attn_conv_proj.k == d
                    && mlp_conv_proj.n == attn_conv_proj.n
                    && mlp_conv_proj.k == d,
                "layer {l}: unexpected drafter projection shapes"
            );
            let input_norm =
                load_norm(gpu, &st, &man, &format!("{p}.input_layernorm.weight"), false)?;
            let post_attn_norm = load_norm(
                gpu,
                &st,
                &man,
                &format!("{p}.post_attention_layernorm.weight"),
                false,
            )?;
            let q_norm = load_norm(gpu, &st, &man, &format!("{p}.self_attn.q_norm.weight"), false)?;
            let k_norm = load_norm(gpu, &st, &man, &format!("{p}.self_attn.k_norm.weight"), false)?;
            let attn_conv_base =
                gpu.upload(&decode_exact(&st, &man, &format!("{p}.attention_conv.base_kernel"))?)?;
            let mlp_conv_base =
                gpu.upload(&decode_exact(&st, &man, &format!("{p}.mlp_conv.base_kernel"))?)?;
            ensure!(
                decode_exact(&st, &man, &format!("{p}.attention_conv.base_kernel"))?.len()
                    == 2 * cfg.conv_kernel * d,
                "base kernel size"
            );
            layers.push(DraftLayer {
                input_norm,
                post_attn_norm,
                q_norm,
                k_norm,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
                attn_conv_proj,
                attn_conv_base,
                mlp_conv_proj,
                mlp_conv_base,
            });
        }
        let kv_layer_bytes = cfg.n_kv_heads * RING_CELLS * cfg.head_dim * 2;
        let kv_total = cfg.n_layers * kv_layer_bytes;
        let kv_k = gpu
            .alloc_zeroed(kv_total)
            .context("drafter kv_k allocation")?;
        let kv_v = gpu
            .alloc_zeroed(kv_total)
            .context("drafter kv_v allocation")?;
        let alloc = |name: &str, n: usize| -> Result<Buf> {
            gpu.alloc_zeroed(n)
                .with_context(|| format!("drafter scratch {name}: alloc {n} bytes failed"))
        };
        let sc = DraftScratch {
            x: alloc("x", 16 * d * 4)?,
            normed: alloc("normed", 16 * d * 4)?,
            branch: alloc("branch", 16 * d * 4)?,
            q: alloc("q", 16 * q_dim * 4)?,
            k: alloc("k", 16 * kv_dim * 4)?,
            v: alloc("v", 16 * kv_dim * 4)?,
            attn_out: alloc("attn_out", 16 * q_dim * 4)?,
            proj: alloc("proj", 16 * inter * 4)?,
            proj2: alloc("proj2", 16 * inter * 4)?,
            conv_dyn: alloc("conv_dyn", 16 * 4 * (d / cfg.conv_group) * 4)?,
            mlp_act: alloc("mlp_act", 16 * inter * 4)?,
            rot: alloc("rot", 16 * max_k * 4)?,
            a32: alloc("a32", 16 * (max_k / 4) * 4)?,
            scales: alloc("scales", 16 * (max_k / 128) * 4)?,
            suma: alloc("suma", 16 * (max_k / 128) * 4)?,
            ct: alloc("ct", 16 * 8)?,
            tok_ids: alloc("tok_ids", 16 * 4)?,
            rope_cos: alloc("rope_cos", 16 * (cfg.head_dim / 2) * 4)?,
            rope_sin: alloc("rope_sin", 16 * (cfg.head_dim / 2) * 4)?,
            block_k: alloc("block_k", cfg.n_kv_heads * 16 * cfg.head_dim * 2)?,
            block_v: alloc("block_v", cfg.n_kv_heads * 16 * cfg.head_dim * 2)?,
            logits: alloc("logits", 16 * cfg.vocab * 4)?,
        };
        let rope_inv_freq: Vec<f64> = (0..cfg.head_dim / 2)
            .map(|i| cfg.rope_theta.powf(-2.0 * i as f64 / cfg.head_dim as f64))
            .collect();
        eprintln!(
            "muse: drafter loaded ({:.1}s), {} layers, block={}, selector k/rank={}/{}, ctx ring={}",
            t0.elapsed().as_secs_f64(),
            cfg.n_layers,
            cfg.block_size,
            cfg.selector_top_k,
            cfg.selector_rank,
            RING_CELLS
        );
        Ok(Self {
            cfg,
            fc,
            hidden_norm,
            final_norm,
            selector_hidden,
            sel_prev,
            sel_next,
            layers,
            kv_k,
            kv_v,
            kv_layer_bytes,
            sc,
            rope_inv_freq,
            ctx_pos: 0,
        })
    }

    fn reset(&mut self) {
        self.ctx_pos = 0;
    }

    fn set_pos(&mut self, pos: usize) {
        self.ctx_pos = pos;
    }

    fn quantize(
        &self,
        gpu: &Gpu,
        mods: &MuseMod,
        src: u64,
        k: usize,
        mt: usize,
    ) -> Result<()> {
        ensure!(mt == 1 || mt == 8 || mt == 16, "bad quantize MT {mt}");
        gpu.launch(
            mods.zero_f64,
            (1, 1, 1),
            32,
            0,
            &[Arg::P(self.sc.ct.ptr), Arg::I(mt as i32)],
        )?;
        gpu.launch(
            mods.quantize,
            ((mt * (k / 128)) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(src),
                Arg::P(self.sc.a32.ptr),
                Arg::P(0),
                Arg::P(self.sc.scales.ptr),
                Arg::P(self.sc.suma.ptr),
                Arg::P(self.sc.ct.ptr),
                Arg::I(k as i32),
                Arg::I(mt as i32),
            ],
        )?;
        Ok(())
    }

    fn gemm_raw(
        &self,
        gpu: &Gpu,
        mods: &MuseMod,
        q: u64,
        s_row: u64,
        out: u64,
        n: usize,
        k: usize,
        mt: usize,
        out_stride: usize,
    ) -> Result<()> {
        let kernel = match mt {
            1 => mods.plain8_gemm1,
            8 => mods.plain8_gemm8,
            16 => mods.plain8_gemm16,
            _ => bail!("bad plain8 MT {mt}"),
        };
        gpu.launch(
            kernel,
            (((n + 7) / 8) as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(q),
                Arg::P(s_row),
                Arg::P(self.sc.a32.ptr),
                Arg::P(self.sc.scales.ptr),
                Arg::P(out),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(out_stride as i32),
            ],
        )
    }

    fn gemm(
        &self,
        gpu: &Gpu,
        mods: &MuseMod,
        proj: &Plain8Proj,
        out: u64,
        mt: usize,
        out_stride: usize,
    ) -> Result<()> {
        self.gemm_raw(
            gpu,
            mods,
            proj.q.ptr,
            proj.s_row.ptr,
            out,
            proj.n,
            proj.k,
            mt,
            out_stride,
        )
    }

    fn quantize_gemm(
        &self,
        gpu: &Gpu,
        mods: &MuseMod,
        proj: &Plain8Proj,
        src: u64,
        mt: usize,
        out: u64,
        out_stride: usize,
    ) -> Result<()> {
        self.quantize(gpu, mods, src, proj.k, mt)?;
        self.gemm(gpu, mods, proj, out, mt, out_stride)
    }

    fn rmsnorm_draft(
        &self,
        gpu: &Gpu,
        mods: &MuseMod,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<()> {
        gpu.launch(
            mods.rmsnorm,
            (rows as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(x),
                Arg::P(w),
                Arg::P(y),
                Arg::I(rows as i32),
                Arg::I(dim as i32),
                Arg::F(eps),
                Arg::F(1.0),
            ],
        )
    }

    fn upload_rope(&self, gpu: &Gpu, pos0: usize) -> Result<()> {
        let half = self.cfg.head_dim / 2;
        let rows = 16usize;
        let mut cos = vec![0f32; rows * half];
        let mut sin = vec![0f32; rows * half];
        for r in 0..rows {
            let pos = (pos0 + r) as f64;
            for i in 0..half {
                let ang = pos * self.rope_inv_freq[i];
                cos[r * half + i] = ang.cos() as f32;
                sin[r * half + i] = ang.sin() as f32;
            }
        }
        gpu.htod_sync(self.sc.rope_cos.ptr, &cos)?;
        gpu.htod_sync(self.sc.rope_sin.ptr, &sin)?;
        Ok(())
    }

    fn rope(
        &self,
        gpu: &Gpu,
        mods: &MuseMod,
        x: u64,
        rows: usize,
        heads: usize,
    ) -> Result<()> {
        gpu.launch(
            mods.rope,
            ((rows * heads) as u32, 1, 1),
            64,
            0,
            &[
                Arg::P(x),
                Arg::P(self.sc.rope_cos.ptr),
                Arg::P(self.sc.rope_sin.ptr),
                Arg::I(rows as i32),
                Arg::I(heads as i32),
                Arg::I(self.cfg.head_dim as i32),
            ],
        )
    }

    fn draft_conv(
        &self,
        gpu: &Gpu,
        mods: &MuseMod,
        x: u64,
        dynp: u64,
        base: u64,
        out: u64,
        side: usize,
    ) -> Result<()> {
        let d = self.cfg.hidden;
        let total = 16 * d;
        gpu.launch(
            mods.draft_conv,
            ((total as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(x),
                Arg::P(dynp),
                Arg::P(base),
                Arg::P(out),
                Arg::I(16),
                Arg::I(d as i32),
                Arg::I(self.cfg.conv_group as i32),
                Arg::I(side as i32),
            ],
        )
    }

    fn add(&self, gpu: &Gpu, mods: &MuseMod, dst: u64, src: u64, n: usize) -> Result<()> {
        gpu.launch(
            mods.add,
            ((n as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[Arg::P(dst), Arg::P(src), Arg::I(n as i32)],
        )
    }

    /// Project target hidden-state captures ([rows][5*hidden], rows <= 16)
    /// through the encoder + every layer's context K/V projections and store
    /// them in the draft sliding-window ring at positions pos0..pos0+rows-1.
    fn update_context(
        &mut self,
        gpu: &Gpu,
        mods: &MuseMod,
        capture_ptr: u64,
        pos0: usize,
        rows: usize,
    ) -> Result<()> {
        ensure!(rows >= 1 && rows <= 16, "draft context rows {rows} outside 1..=16");
        let mt = if rows <= 8 { 8 } else { 16 };
        let d = self.cfg.hidden;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let n_feat = self.cfg.target_layers.len() * d;
        if self.ctx_pos != pos0 {
            // Caller must keep draft context aligned with the target KV state.
            self.ctx_pos = pos0;
        }
        self.quantize(gpu, mods, capture_ptr, n_feat, mt)?;
        self.gemm(gpu, mods, &self.fc, self.sc.x.ptr, mt, d)?;
        self.rmsnorm_draft(
            gpu,
            mods,
            self.sc.x.ptr,
            self.hidden_norm.ptr,
            self.sc.normed.ptr,
            mt,
            d,
            self.cfg.rms_eps,
        )?;
        self.upload_rope(gpu, pos0)?;
        self.quantize(gpu, mods, self.sc.normed.ptr, d, mt)?;
        for l in 0..self.cfg.n_layers {
            let lw = &self.layers[l];
            self.gemm(gpu, mods, &lw.k, self.sc.k.ptr, mt, kv_dim)?;
            self.gemm(gpu, mods, &lw.v, self.sc.v.ptr, mt, kv_dim)?;
            self.rmsnorm_draft(
                gpu,
                mods,
                self.sc.k.ptr,
                lw.k_norm.ptr,
                self.sc.k.ptr,
                mt * self.cfg.n_kv_heads,
                self.cfg.head_dim,
                self.cfg.rms_eps,
            )?;
            self.rope(gpu, mods, self.sc.k.ptr, mt, self.cfg.n_kv_heads)?;
            let off = l * self.kv_layer_bytes;
            gpu.launch(
                mods.kv_store,
                (rows as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sc.k.ptr),
                    Arg::P(self.sc.v.ptr),
                    Arg::P(self.kv_k.ptr + off as u64),
                    Arg::P(self.kv_v.ptr + off as u64),
                    Arg::I(pos0 as i32),
                    Arg::I(rows as i32),
                    Arg::I(self.cfg.n_kv_heads as i32),
                    Arg::I(self.cfg.head_dim as i32),
                    Arg::I(RING_CELLS as i32),
                    Arg::I(1),
                ],
            )?;
        }
        self.ctx_pos = pos0 + rows;
        Ok(())
    }

    /// Run the 16-token DFlash block for anchor token at position ctx_pos.
    /// Returns (raw draft logits for the 15 denoised slots [15][vocab],
    /// selector hidden projections [15][rank]).
    fn draft_block(
        &self,
        gpu: &Gpu,
        mods: &MuseMod,
        embed_q: u64,
        embed_scales: u64,
        lm_q: u64,
        lm_srow: u64,
        lm_sign_in: u64,
        anchor: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let cfg = &self.cfg;
        let d = cfg.hidden;
        let inter = cfg.inter;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let pos0 = self.ctx_pos;
        let mut toks = vec![0i32; 16];
        toks[0] = anchor as i32;
        for t in toks.iter_mut().skip(1) {
            *t = cfg.mask_token_id as i32;
        }
        gpu.htod_sync(self.sc.tok_ids.ptr, &toks)?;
        gpu.launch(
            mods.embed_raw,
            (16, 1, 1),
            256,
            0,
            &[
                Arg::P(embed_q),
                Arg::P(embed_scales),
                Arg::P(self.sc.tok_ids.ptr),
                Arg::P(self.sc.x.ptr),
                Arg::I(16),
                Arg::I(cfg.vocab as i32),
                Arg::I(d as i32),
            ],
        )?;
        self.upload_rope(gpu, pos0)?;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        for l in 0..cfg.n_layers {
            let lw = &self.layers[l];
            // Attention sublayer
            self.rmsnorm_draft(
                gpu,
                mods,
                self.sc.x.ptr,
                lw.input_norm.ptr,
                self.sc.normed.ptr,
                16,
                d,
                cfg.rms_eps,
            )?;
            self.quantize(gpu, mods, self.sc.normed.ptr, d, 16)?;
            self.gemm(
                gpu,
                mods,
                &lw.attn_conv_proj,
                self.sc.conv_dyn.ptr,
                16,
                4 * (d / cfg.conv_group),
            )?;
            self.draft_conv(
                gpu,
                mods,
                self.sc.normed.ptr,
                self.sc.conv_dyn.ptr,
                lw.attn_conv_base.ptr,
                self.sc.branch.ptr,
                0,
            )?;
            self.quantize(gpu, mods, self.sc.branch.ptr, d, 16)?;
            self.gemm(gpu, mods, &lw.q, self.sc.q.ptr, 16, q_dim)?;
            self.gemm(gpu, mods, &lw.k, self.sc.k.ptr, 16, kv_dim)?;
            self.gemm(gpu, mods, &lw.v, self.sc.v.ptr, 16, kv_dim)?;
            self.rmsnorm_draft(
                gpu,
                mods,
                self.sc.q.ptr,
                lw.q_norm.ptr,
                self.sc.q.ptr,
                16 * cfg.n_q_heads,
                cfg.head_dim,
                cfg.rms_eps,
            )?;
            self.rmsnorm_draft(
                gpu,
                mods,
                self.sc.k.ptr,
                lw.k_norm.ptr,
                self.sc.k.ptr,
                16 * cfg.n_kv_heads,
                cfg.head_dim,
                cfg.rms_eps,
            )?;
            self.rope(gpu, mods, self.sc.q.ptr, 16, cfg.n_q_heads)?;
            self.rope(gpu, mods, self.sc.k.ptr, 16, cfg.n_kv_heads)?;
            gpu.launch(
                mods.kv_store,
                (16, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sc.k.ptr),
                    Arg::P(self.sc.v.ptr),
                    Arg::P(self.sc.block_k.ptr),
                    Arg::P(self.sc.block_v.ptr),
                    Arg::I(0),
                    Arg::I(16),
                    Arg::I(cfg.n_kv_heads as i32),
                    Arg::I(cfg.head_dim as i32),
                    Arg::I(16),
                    Arg::I(0),
                ],
            )?;
            let off = l * self.kv_layer_bytes;
            gpu.launch(
                mods.draft_attn,
                (16, (cfg.n_q_heads / 8) as u32, 1),
                256,
                0,
                &[
                    Arg::P(self.sc.q.ptr),
                    Arg::P(self.kv_k.ptr + off as u64),
                    Arg::P(self.kv_v.ptr + off as u64),
                    Arg::P(self.sc.block_k.ptr),
                    Arg::P(self.sc.block_v.ptr),
                    Arg::P(self.sc.attn_out.ptr),
                    Arg::I(16),
                    Arg::I(pos0 as i32),
                    Arg::I(pos0 as i32),
                    Arg::I(RING_CELLS as i32),
                    Arg::I(cfg.n_q_heads as i32),
                    Arg::I(cfg.n_kv_heads as i32),
                    Arg::I((cfg.n_q_heads / cfg.n_kv_heads) as i32),
                    Arg::I(cfg.head_dim as i32),
                    Arg::I(cfg.sliding_window as i32),
                    Arg::F(scale),
                ],
            )?;
            self.quantize_gemm(
                gpu,
                mods,
                &lw.o,
                self.sc.attn_out.ptr,
                16,
                self.sc.proj.ptr,
                d,
            )?;
            self.draft_conv(
                gpu,
                mods,
                self.sc.proj.ptr,
                self.sc.conv_dyn.ptr,
                lw.attn_conv_base.ptr,
                self.sc.branch.ptr,
                1,
            )?;
            self.add(gpu, mods, self.sc.x.ptr, self.sc.branch.ptr, 16 * d)?;
            // MLP sublayer
            self.rmsnorm_draft(
                gpu,
                mods,
                self.sc.x.ptr,
                lw.post_attn_norm.ptr,
                self.sc.normed.ptr,
                16,
                d,
                cfg.rms_eps,
            )?;
            self.quantize(gpu, mods, self.sc.normed.ptr, d, 16)?;
            self.gemm(
                gpu,
                mods,
                &lw.mlp_conv_proj,
                self.sc.conv_dyn.ptr,
                16,
                4 * (d / cfg.conv_group),
            )?;
            self.draft_conv(
                gpu,
                mods,
                self.sc.normed.ptr,
                self.sc.conv_dyn.ptr,
                lw.mlp_conv_base.ptr,
                self.sc.branch.ptr,
                0,
            )?;
            self.quantize(gpu, mods, self.sc.branch.ptr, d, 16)?;
            self.gemm(gpu, mods, &lw.gate, self.sc.proj.ptr, 16, inter)?;
            self.gemm(gpu, mods, &lw.up, self.sc.proj2.ptr, 16, inter)?;
            gpu.launch(
                mods.swiglu,
                (((16 * inter) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.sc.proj.ptr),
                    Arg::P(self.sc.proj2.ptr),
                    Arg::P(self.sc.mlp_act.ptr),
                    Arg::I((16 * inter) as i32),
                ],
            )?;
            self.quantize_gemm(
                gpu,
                mods,
                &lw.down,
                self.sc.mlp_act.ptr,
                16,
                self.sc.proj.ptr,
                d,
            )?;
            self.draft_conv(
                gpu,
                mods,
                self.sc.proj.ptr,
                self.sc.conv_dyn.ptr,
                lw.mlp_conv_base.ptr,
                self.sc.branch.ptr,
                1,
            )?;
            self.add(gpu, mods, self.sc.x.ptr, self.sc.branch.ptr, 16 * d)?;
        }
        self.rmsnorm_draft(
            gpu,
            mods,
            self.sc.x.ptr,
            self.final_norm.ptr,
            self.sc.normed.ptr,
            16,
            d,
            cfg.rms_eps,
        )?;
        // Selector hidden projection on denoised slots 1..15 (also computes row 0).
        self.quantize(gpu, mods, self.sc.normed.ptr, d, 16)?;
        self.gemm(
            gpu,
            mods,
            &self.selector_hidden,
            self.sc.proj.ptr,
            16,
            cfg.selector_rank,
        )?;
        let mut gate_all = vec![0f32; 16 * cfg.selector_rank];
        gpu.dtoh(&mut gate_all, self.sc.proj.ptr)?;
        gpu.sync()?;
        let gate = gate_all[cfg.selector_rank..].to_vec();
        // Shared target LM head on denoised slots 1..15 (rows 0..15 with row 15 zeroed).
        gpu.launch(
            mods.had128_sign_pad,
            ((15 * (d / 128)) as u32, 1, 1),
            32,
            0,
            &[
                Arg::P(self.sc.normed.ptr + (d * 4) as u64),
                Arg::P(lm_sign_in),
                Arg::P(self.sc.rot.ptr),
                Arg::I(15),
                Arg::I(d as i32),
                Arg::I(d as i32),
                Arg::I(1),
            ],
        )?;
        gpu.launch(
            mods.zero_f32,
            ((d as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[Arg::P(self.sc.rot.ptr + (15 * d * 4) as u64), Arg::I(d as i32)],
        )?;
        gpu.launch(
            mods.zero_f64,
            (1, 1, 1),
            32,
            0,
            &[Arg::P(self.sc.ct.ptr), Arg::I(16)],
        )?;
        gpu.launch(
            mods.quantize,
            ((16 * (d / 128)) as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(self.sc.rot.ptr),
                Arg::P(self.sc.a32.ptr),
                Arg::P(0),
                Arg::P(self.sc.scales.ptr),
                Arg::P(self.sc.suma.ptr),
                Arg::P(self.sc.ct.ptr),
                Arg::I(d as i32),
                Arg::I(16),
            ],
        )?;
        self.gemm_raw(
            gpu,
            mods,
            lm_q,
            lm_srow,
            self.sc.logits.ptr,
            cfg.vocab,
            d,
            16,
            cfg.vocab,
        )?;
        let mut logits = vec![0f32; 15 * cfg.vocab];
        gpu.dtoh(&mut logits, self.sc.logits.ptr)?;
        gpu.sync()?;
        Ok((logits, gate))
    }

    /// Greedy selector path over the 15 denoised slots. Returns the 15
    /// proposed token ids (slot p is draft token p+1).
    fn propose(&self, logits: &[f32], gate: &[f32], anchor: u32) -> Vec<u32> {
        let cfg = &self.cfg;
        let v = cfg.vocab;
        let rank = cfg.selector_rank;
        let top_k = cfg.selector_top_k;
        let mut proposals = Vec::with_capacity(15);
        let mut prev = anchor as usize;
        for p in 0..15 {
            let row = &logits[p * v..(p + 1) * v];
            let mut best: Vec<(f32, u32)> = Vec::with_capacity(top_k);
            for (i, &lv) in row.iter().enumerate() {
                if !lv.is_finite() {
                    continue;
                }
                if best.len() < top_k {
                    best.push((lv, i as u32));
                    best.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                } else if lv > best[top_k - 1].0 {
                    best[top_k - 1] = (lv, i as u32);
                    let mut j = top_k - 1;
                    while j > 0 && best[j].0 > best[j - 1].0 {
                        best.swap(j, j - 1);
                        j -= 1;
                    }
                }
                let _ = i;
            }
            let g_row = &gate[p * rank..(p + 1) * rank];
            let pred = &self.sel_prev[prev * rank..(prev + 1) * rank];
            let mut ag = vec![0f32; rank];
            for r in 0..rank {
                ag[r] = pred[r] * g_row[r];
            }
            let mut best_score = f32::NEG_INFINITY;
            let mut best_id = 0u32;
            for &(raw_v, id) in &best {
                let mut unary = raw_v * cfg.out_mult;
                if let Some(cap) = cfg.softcap {
                    unary = cap * (unary / cap).tanh();
                }
                let succ = &self.sel_next[id as usize * rank..(id as usize + 1) * rank];
                let mut dot = 0f32;
                for r in 0..rank {
                    dot += ag[r] * succ[r];
                }
                let mut score = unary + dot;
                if let Some(cap) = cfg.softcap {
                    score = cap * (score / cap).tanh();
                }
                if score > best_score {
                    best_score = score;
                    best_id = id;
                }
            }
            proposals.push(best_id);
            prev = best_id as usize;
        }
        proposals
    }
}

pub struct MuseModel {
    pub cfg: MuseConfig,
    gpu: Gpu,
    mods: MuseMod,
    layers: Vec<LayerW>,
    final_norm: Buf,
    embed_q: Buf,
    embed_scales: Buf,
    lm_q: Buf,
    lm_srow: Buf,
    lm_sign_in: Buf,
    sc: Scratch,
    pub max_ctx: usize,
    kv_full_layer_bytes: usize,
    kv_slide_layer_bytes: usize,
    rope_inv_freq: Vec<f64>,
    state_pos: usize,
    cache_tokens: Vec<u32>,
    drafter: Option<MuseDrafter>,
    pub load_secs: f64,
}

fn signs_from_bits(bits: &[u8], n: usize) -> Result<Vec<f32>> {
    let words: Vec<u32> = bits
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    ensure!(
        words.len() * 32 >= n,
        "sign bit count too small: {} words for {n} signs",
        words.len()
    );
    Ok((0..n)
        .map(|i| {
            if (words[i / 32] >> (i % 32)) & 1 == 1 {
                -1.0
            } else {
                1.0
            }
        })
        .collect())
}

fn load_sign_record(st: &SafeTensors, man: &FitqManifest, name: &str) -> Result<Vec<f32>> {
    let rec = man
        .tensors
        .get(name)
        .with_context(|| format!("signs record {name} missing"))?;
    let bits = part_bytes(st, man, name, "bits")?;
    signs_from_bits(bits, rec.shape[0])
}

fn load_proj(gpu: &Gpu, st: &SafeTensors, man: &FitqManifest, name: &str) -> Result<GpuProj> {
    let rec = man
        .tensors
        .get(name)
        .with_context(|| format!("manifest missing {name}"))?;
    ensure!(rec.kind == "packed", "{name}: expected packed, got {}", rec.kind);
    let desc = rec
        .descriptor()
        .with_context(|| format!("{name}: unsupported code {:?}", rec.code))?;
    let code_idx = fitq2_gpu::code_index(desc)
        .with_context(|| format!("{name}: unknown code index"))? as usize;
    ensure!(
        (8..=13).contains(&code_idx),
        "{name}: code {:?} not enabled in this build",
        rec.code
    );
    let unit = rec.unit.with_context(|| format!("{name}: missing unit"))?;
    let centre = desc.centre;
    let (n, k) = (rec.shape[0], rec.shape[1]);
    ensure!(
        n % 64 == 0 && k % 128 == 0,
        "{name}: unsupported shape {n}x{k} for m1/m8 kernels"
    );
    ensure!(
        rec.rot_in.unwrap_or(1) == 128 && rec.rot_out.unwrap_or(1) == 128,
        "{name}: expected rot_in=rot_out=128, got {:?}/{:?}",
        rec.rot_in,
        rec.rot_out
    );
    let streams_b = part_bytes(st, man, name, "streams")?;
    let expected = (k / 16) * (n / 16) * desc.w * 4;
    ensure!(
        streams_b.len() == expected,
        "{name}: streams len {} != {expected}",
        streams_b.len()
    );
    let streams = gpu.upload(streams_b)?;
    let srow_b = part_bytes(st, man, name, "s_row")?;
    let srow: Vec<f32> = srow_b
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    ensure!(srow.len() == n, "{name}: s_row len {} != {n}", srow.len());
    let s_row = gpu.upload(&srow)?;
    let out_bits = part_bytes(st, man, name, "out_signs")?;
    let out_v = signs_from_bits(out_bits, n)?;
    let out_signs = Some(gpu.upload(&out_v)?);
    let sign_name = rec
        .sign_in
        .as_ref()
        .and_then(|s| s.as_deref())
        .with_context(|| format!("{name}: missing sign_in"))?;
    let sin = load_sign_record(st, man, sign_name)?;
    ensure!(
        sin.len() == k,
        "{name}: sign_in {sign_name} len {} != K {k}",
        sin.len()
    );
    let sign_in = gpu.upload(&sin)?;
    Ok(GpuProj {
        name: name.to_string(),
        n,
        k,
        code_idx,
        unit,
        centre,
        streams,
        s_row,
        out_signs,
        sign_in,
    })
}

fn load_norm(
    gpu: &Gpu,
    st: &SafeTensors,
    man: &FitqManifest,
    name: &str,
    centered: bool,
) -> Result<Buf> {
    let mut w = decode_exact(st, man, name).with_context(|| format!("load norm {name}"))?;
    if centered {
        for v in w.iter_mut() {
            *v += 1.0;
        }
    }
    gpu.upload(&w).with_context(|| format!("upload norm {name}"))
}

impl MuseModel {
    pub fn load(dir: &Path, max_ctx: usize, gpu_ordinal: i32) -> Result<Self> {
        Self::load_with_drafter(dir, max_ctx, gpu_ordinal, None)
    }

    pub fn load_with_drafter(
        dir: &Path,
        max_ctx: usize,
        gpu_ordinal: i32,
        drafter_dir: Option<&Path>,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = MuseConfig::load(dir)?;
        ensure!(
            max_ctx >= cfg.sliding_window && max_ctx <= 1_048_576,
            "ctx must be in [{}..=1048576], got {max_ctx}",
            cfg.sliding_window
        );
        let man = FitqManifest::load(dir)?;
        let st = SafeTensors::open(dir, &[])?;
        let gpu = Gpu::new(gpu_ordinal)?;
        if gpu.arch != 75 {
            eprintln!(
                "warning: GPU{} is sm_{} (kernels were built for sm_75; may still load via PTX)",
                gpu.ordinal, gpu.arch
            );
        }
        let (free0, total0) = gpu.mem_info()?;
        eprintln!(
            "muse: GPU{} {} (sm_{}) {:.1} GiB free / {:.1} GiB",
            gpu.ordinal,
            gpu.name,
            gpu.arch,
            free0 as f64 / 2f64.powi(30),
            total0 as f64 / 2f64.powi(30)
        );
        let mods = MuseMod::load(&gpu)?;

        // Embedding (int8row).
        let embed_name = "model.language_model.embed_tokens.weight";
        let embed_rec = man
            .tensors
            .get(embed_name)
            .with_context(|| format!("manifest missing {embed_name}"))?;
        ensure!(embed_rec.kind == "int8row", "embed: expected int8row");
        ensure!(
            embed_rec.shape == vec![cfg.vocab, cfg.hidden],
            "embed shape {:?}",
            embed_rec.shape
        );
        let embed_q_b = part_bytes(&st, &man, embed_name, "u8")?;
        ensure!(
            embed_q_b.len() == cfg.vocab * cfg.hidden,
            "embed u8 bytes {}",
            embed_q_b.len()
        );
        let embed_q = gpu.upload(embed_q_b)?;
        let embed_scales_b = part_bytes(&st, &man, embed_name, "scale")?;
        ensure!(
            embed_scales_b.len() == cfg.vocab * 2,
            "embed scales bytes {}",
            embed_scales_b.len()
        );
        let embed_scales = gpu.upload(embed_scales_b)?;

        // LM head (plain8, rot_in=128, rot_out=1).
        let head_name = "lm_head.weight";
        let head_rec = man
            .tensors
            .get(head_name)
            .with_context(|| format!("manifest missing {head_name}"))?;
        ensure!(head_rec.kind == "plain8", "lm_head: expected plain8");
        ensure!(
            head_rec.shape == vec![cfg.vocab, cfg.hidden],
            "lm_head shape {:?}",
            head_rec.shape
        );
        ensure!(
            head_rec.rot_in.unwrap_or(1) == 128 && head_rec.rot_out.unwrap_or(1) == 1,
            "lm_head rotation contract"
        );
        let lm_q_b = part_bytes(&st, &man, head_name, "u8")?;
        ensure!(lm_q_b.len() == cfg.vocab * cfg.hidden, "lm_head u8 bytes");
        let lm_q = gpu.upload(lm_q_b)?;
        let lm_srow_b = part_bytes(&st, &man, head_name, "s_row")?;
        let lm_srow_v: Vec<f32> = lm_srow_b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        ensure!(lm_srow_v.len() == cfg.vocab, "lm_head s_row len");
        let lm_srow = gpu.upload(&lm_srow_v)?;
        let head_sign = head_rec
            .sign_in
            .as_ref()
            .and_then(|s| s.as_deref())
            .with_context(|| "lm_head missing sign_in")?;
        let lm_sin = load_sign_record(&st, &man, head_sign)?;
        ensure!(lm_sin.len() == cfg.hidden, "lm_head sign_in len");
        let lm_sign_in = gpu.upload(&lm_sin)?;

        // Final standard RMSNorm weight.
        let final_norm = load_norm(
            &gpu,
            &st,
            &man,
            "model.language_model.norm.weight",
            false,
        )?;

        eprintln!(
            "muse: loaded embedding + lm_head ({:.1}s)",
            t0.elapsed().as_secs_f64()
        );

        // Layers.
        let mut layers = Vec::with_capacity(cfg.n_layers);
        let (mut full_idx, mut slide_idx) = (0usize, 0usize);
        for l in 0..cfg.n_layers {
            let p = format!("model.language_model.layers.{l}");
            let mk = |suffix: &str| -> Result<GpuProj> {
                load_proj(&gpu, &st, &man, &format!("{p}.{suffix}.weight"))
            };
            let q = mk("self_attn.q_proj")?;
            let k = mk("self_attn.k_proj")?;
            let v = mk("self_attn.v_proj")?;
            let attn_gate = mk("self_attn.gate_proj")?;
            let o = mk("self_attn.o_proj")?;
            let mlp_gate = mk("mlp.gate_proj")?;
            let mlp_up = mk("mlp.up_proj")?;
            let mlp_down = mk("mlp.down_proj")?;
            // Verify the shared-sign contracts used by the grouped forward.
            ensure!(q.k == cfg.hidden && k.k == cfg.hidden && v.k == cfg.hidden && attn_gate.k == cfg.hidden);
            ensure!(o.k == Q_DIM && o.n == cfg.hidden);
            ensure!(q.n == Q_DIM && attn_gate.n == Q_DIM);
            ensure!(k.n == KV_DIM && v.n == KV_DIM);
            ensure!(mlp_gate.n == cfg.inter && mlp_up.n == cfg.inter && mlp_gate.k == cfg.hidden && mlp_up.k == cfg.hidden);
            ensure!(mlp_down.n == cfg.hidden && mlp_down.k == cfg.inter);
            // Input sign vectors must match within each grouped projection
            // (q/k/v/attn_gate share one; mlp gate/up share one). Compare
            // against the manifest sign names to be strict.
            let name_of = |rec: &str| -> Result<String> {
                let r = man
                    .tensors
                    .get(&format!("{p}.{rec}.weight"))
                    .with_context(|| format!("missing {p}.{rec}.weight"))?;
                Ok(r.sign_in
                    .as_ref()
                    .and_then(|s| s.as_deref())
                    .unwrap_or("")
                    .to_string())
            };
            let sq = name_of("self_attn.q_proj")?;
            for rec in ["self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"] {
                ensure!(
                    name_of(rec)? == sq,
                    "layer {l}: {rec} sign_in differs from q_proj"
                );
            }
            let sg = name_of("mlp.gate_proj")?;
            ensure!(
                name_of("mlp.up_proj")? == sg,
                "layer {l}: mlp.up_proj sign_in differs from gate_proj"
            );
            let input_norm =
                load_norm(&gpu, &st, &man, &format!("{p}.input_layernorm.weight"), true)?;
            let post_attn_norm = load_norm(
                &gpu,
                &st,
                &man,
                &format!("{p}.post_attention_layernorm.weight"),
                true,
            )?;
            let pre_ffn_norm = load_norm(
                &gpu,
                &st,
                &man,
                &format!("{p}.pre_feedforward_layernorm.weight"),
                true,
            )?;
            let post_ffn_norm = load_norm(
                &gpu,
                &st,
                &man,
                &format!("{p}.post_feedforward_layernorm.weight"),
                true,
            )?;
            let is_sliding = cfg.sliding[l];
            let (fi, si) = if is_sliding {
                let x = slide_idx;
                slide_idx += 1;
                (usize::MAX, x)
            } else {
                let x = full_idx;
                full_idx += 1;
                (x, usize::MAX)
            };
            layers.push(LayerW {
                is_sliding,
                use_rope: cfg.use_rope[l],
                full_idx: fi,
                slide_idx: si,
                q,
                k,
                v,
                attn_gate,
                o,
                mlp_gate,
                mlp_up,
                mlp_down,
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
            });
            if (l + 1) % 8 == 0 || l + 1 == cfg.n_layers {
                eprintln!(
                    "muse: loaded {}/{} layers ({:.1}s)",
                    l + 1,
                    cfg.n_layers,
                    t0.elapsed().as_secs_f64()
                );
            }
        }
        ensure!(full_idx == 13 && slide_idx == 39);

        // KV caches.
        let kv_full_layer_bytes = N_KV_HEADS * max_ctx * HEAD_DIM * 2;
        let kv_slide_layer_bytes = N_KV_HEADS * RING_CELLS * HEAD_DIM * 2;
        let full_bytes = full_idx * kv_full_layer_bytes;
        let slide_bytes = slide_idx * kv_slide_layer_bytes;
        let alloc = |name: &str, n: usize| -> Result<Buf> {
            gpu.alloc_zeroed(n).with_context(|| {
                format!(
                    "{name}: cuMemAlloc {:.2} GiB failed (try a smaller --ctx)",
                    n as f64 / 2f64.powi(30)
                )
            })
        };
        let kv_full_k = alloc("kv_full_k", full_bytes)?;
        let kv_full_v = alloc("kv_full_v", full_bytes)?;
        let kv_slide_k = alloc("kv_slide_k", slide_bytes)?;
        let kv_slide_v = alloc("kv_slide_v", slide_bytes)?;

        // Scratch.
        let d = cfg.hidden;
        let inter = cfg.inter;
        let max_k = d.max(inter);
        let n_kv = N_KV_HEADS;
        let sc = Scratch {
            x: gpu.alloc_zeroed(MAX_M * d * 4)?,
            normed: gpu.alloc_zeroed(MAX_M * d * 4)?,
            branch: gpu.alloc_zeroed(MAX_M * d * 4)?,
            q: gpu.alloc_zeroed(MAX_M * Q_DIM * 4)?,
            k: gpu.alloc_zeroed(MAX_M * n_kv * HEAD_DIM * 4)?,
            v: gpu.alloc_zeroed(MAX_M * n_kv * HEAD_DIM * 4)?,
            attn_gate: gpu.alloc_zeroed(MAX_M * Q_DIM * 4)?,
            attn_out: gpu.alloc_zeroed(MAX_M * Q_DIM * 4)?,
            mlp_gate: gpu.alloc_zeroed(MAX_M * inter * 4)?,
            mlp_up: gpu.alloc_zeroed(MAX_M * inter * 4)?,
            mlp_act: gpu.alloc_zeroed(MAX_M * inter * 4)?,
            rot: gpu.alloc_zeroed(MAX_M * max_k * 4)?,
            a32: gpu.alloc_zeroed(MAX_M * (max_k / 4) * 4)?,
            bp: gpu.alloc_zeroed(MAX_M * (max_k / 16) * 32 * 4)?,
            scales: gpu.alloc_zeroed(MAX_M * (max_k / 128) * 4)?,
            suma: gpu.alloc_zeroed(MAX_M * (max_k / 128) * 4)?,
            ct: gpu.alloc_zeroed(MAX_M * 8)?,
            tok_ids: gpu.alloc_zeroed(MAX_M * 4)?,
            rope_cos: gpu.alloc_zeroed(MAX_M * (HEAD_DIM / 2) * 4)?,
            rope_sin: gpu.alloc_zeroed(MAX_M * (HEAD_DIM / 2) * 4)?,
            logits: gpu.alloc_zeroed(MAX_M * cfg.vocab * 4)?,
            kv_full_k,
            kv_full_v,
            kv_slide_k,
            kv_slide_v,
            capture: gpu.alloc_zeroed(CAP_ROWS * CAP_SLOTS * d * 4)?,
        };
        let (free1, _) = gpu.mem_info()?;
        eprintln!(
            "muse: ready ({:.1}s), VRAM free {:.1} GiB, ctx={}",
            t0.elapsed().as_secs_f64(),
            free1 as f64 / 2f64.powi(30),
            max_ctx
        );
        let theta = 500_000.0f64;
        let rope_inv_freq: Vec<f64> = (0..HEAD_DIM / 2)
            .map(|i| theta.powf(-2.0 * i as f64 / HEAD_DIM as f64))
            .collect();
        let mut model = Self {
            cfg,
            gpu,
            mods,
            layers,
            final_norm,
            embed_q,
            embed_scales,
            lm_q,
            lm_srow,
            lm_sign_in,
            sc,
            max_ctx,
            kv_full_layer_bytes,
            kv_slide_layer_bytes,
            rope_inv_freq,
            state_pos: 0,
            cache_tokens: Vec::new(),
            drafter: None,
            load_secs: t0.elapsed().as_secs_f64(),
        };
        if let Some(dd) = drafter_dir {
            let dm = FitqManifest::load(dd)?;
            let want = dm
                .raw_meta
                .pointer("/drafter/target")
                .context("drafter manifest: missing meta.drafter.target")?;
            let have = man
                .raw_meta
                .get("model")
                .context("target manifest: missing meta.model")?;
            let want_ty = want.get("model_type").and_then(Value::as_str);
            let want_cfg = want.get("config_sha256").and_then(Value::as_str);
            let have_ty = have.get("model_type").and_then(Value::as_str);
            let have_cfg = have.get("config_sha256").and_then(Value::as_str);
            ensure!(
                want_ty == have_ty && want_cfg == have_cfg,
                "drafter/target mismatch: drafter pairs with ({want_ty:?}, {want_cfg:?}) but target is ({have_ty:?}, {have_cfg:?})"
            );
            let dr = MuseDrafter::load(&model.gpu, dd)?;
            model.drafter = Some(dr);
        }
        Ok(model)
    }

    pub fn reset_state(&mut self) {
        self.state_pos = 0;
        self.cache_tokens.clear();
    }

    pub fn state_pos(&self) -> usize {
        self.state_pos
    }

    pub fn cache_tokens(&self) -> &[u32] {
        &self.cache_tokens
    }

    fn launcher(&self, k: Kernel, grid: (u32, u32, u32), block: u32, args: &[Arg]) -> Result<()> {
        self.gpu.launch(k, grid, block, 0, args)
    }

    fn rmsnorm(
        &self,
        x: u64,
        w: u64,
        y: u64,
        rows: usize,
        dim: usize,
        eps: f32,
        scale_out: f32,
    ) -> Result<()> {
        self.launcher(
            self.mods.rmsnorm,
            (rows as u32, 1, 1),
            256,
            &[
                Arg::P(x),
                Arg::P(w),
                Arg::P(y),
                Arg::I(rows as i32),
                Arg::I(dim as i32),
                Arg::F(eps),
                Arg::F(scale_out),
            ],
        )
    }

    fn zero_f32(&self, ptr: u64, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        self.launcher(
            self.mods.zero_f32,
            ((n as u32).div_ceil(256), 1, 1),
            256,
            &[Arg::P(ptr), Arg::I(n as i32)],
        )
    }

    fn add_inplace(&self, dst: u64, src: u64, n: usize) -> Result<()> {
        self.launcher(
            self.mods.add,
            ((n as u32).div_ceil(256), 1, 1),
            256,
            &[Arg::P(dst), Arg::P(src), Arg::I(n as i32)],
        )
    }

    /// Rotate src rows with sign_in, zero-pad to m_pad, quantize A8 block-128
    /// into the shared scratch (rot/a32/bp/scales/suma/ct).
    fn prepare_input(
        &self,
        src: u64,
        sign_in: u64,
        m: usize,
        m_pad: usize,
        k: usize,
    ) -> Result<()> {
        self.launcher(
            self.mods.had128_sign_pad,
            ((m * (k / 128)) as u32, 1, 1),
            32,
            &[
                Arg::P(src),
                Arg::P(sign_in),
                Arg::P(self.sc.rot.ptr),
                Arg::I(m as i32),
                Arg::I(k as i32),
                Arg::I(k as i32),
                Arg::I(1),
            ],
        )?;
        if m_pad > m {
            let pad_elems = (m_pad - m) * k;
            self.zero_f32(self.sc.rot.ptr + (m * k * 4) as u64, pad_elems)?;
        }
        self.launcher(
            self.mods.zero_f64,
            (1, 1, 1),
            32,
            &[Arg::P(self.sc.ct.ptr), Arg::I(m_pad as i32)],
        )?;
        let bp_ptr = if m_pad == 1 { 0u64 } else { self.sc.bp.ptr };
        self.launcher(
            self.mods.quantize,
            ((m_pad * (k / 128)) as u32, 1, 1),
            128,
            &[
                Arg::P(self.sc.rot.ptr),
                Arg::P(self.sc.a32.ptr),
                Arg::P(bp_ptr),
                Arg::P(self.sc.scales.ptr),
                Arg::P(self.sc.suma.ptr),
                Arg::P(self.sc.ct.ptr),
                Arg::I(k as i32),
                Arg::I(m_pad as i32),
            ],
        )
    }

    /// Run a packed projection on the already-prepared activation scratch.
    fn gemv_prepared(&self, proj: &GpuProj, m: usize, out_ptr: u64) -> Result<()> {
        let m_pad = if m == 1 { 1 } else { 8 };
        let zero: usize = 0;
        let out_stride: usize = proj.n;
        let (a_ptr, kernel, grid, block) = if m == 1 {
            (
                self.sc.a32.ptr,
                self.mods.m1[proj.code_idx],
                fitq2_gpu::m1_x2_grid_block(proj.n, 1, 4).0,
                128u32,
            )
        } else {
            (
                self.sc.bp.ptr,
                self.mods.m8[proj.code_idx],
                fitq2_gpu::m8_xnv_grid_block(proj.n, 1, 4).0,
                128u32,
            )
        };
        let _ = m_pad;
        self.launcher(
            kernel,
            grid,
            block,
            &[
                Arg::P(proj.streams.ptr),
                Arg::P(proj.s_row.ptr),
                Arg::P(a_ptr),
                Arg::P(self.sc.scales.ptr),
                Arg::P(self.sc.ct.ptr),
                Arg::F(proj.unit),
                Arg::F(proj.centre),
                Arg::I(proj.n as i32),
                Arg::I(proj.k as i32),
                Arg::Raw(&zero as *const usize as usize),
                Arg::Raw(&zero as *const usize as usize),
                Arg::Raw(&out_stride as *const usize as usize),
                Arg::P(out_ptr),
            ],
        )?;
        if let Some(os) = &proj.out_signs {
            self.launcher(
                self.mods.had128_sign_pad,
                ((m * (proj.n / 128)) as u32, 1, 1),
                32,
                &[
                    Arg::P(out_ptr),
                    Arg::P(os.ptr),
                    Arg::P(out_ptr),
                    Arg::I(m as i32),
                    Arg::I(proj.n as i32),
                    Arg::I(proj.n as i32),
                    Arg::I(0),
                ],
            )?;
        }
        Ok(())
    }

    /// Generic plain8 batched GEMM over pre-quantized block-128 A8 activations
    /// (layout [MT][K/4] words, scales [MT][K/128]). Output layout
    /// [MT][out_stride] floats; rows beyond the actual M are computed but ignored.
    fn plain8_gemm_buf(
        &self,
        q: u64,
        s_row: u64,
        a32: u64,
        scales: u64,
        out: u64,
        n: usize,
        k: usize,
        m: usize,
        out_stride: usize,
    ) -> Result<()> {
        let kernel = if m <= 1 {
            self.mods.plain8_gemm1
        } else if m <= 8 {
            self.mods.plain8_gemm8
        } else {
            self.mods.plain8_gemm16
        };
        self.launcher(
            kernel,
            (((n + 7) / 8) as u32, 1, 1),
            256,
            &[
                Arg::P(q),
                Arg::P(s_row),
                Arg::P(a32),
                Arg::P(scales),
                Arg::P(out),
                Arg::I(n as i32),
                Arg::I(k as i32),
                Arg::I(out_stride as i32),
            ],
        )
    }

    fn forward_chunk(&self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<Vec<f32>> {
        self.forward_chunk_ex(tokens, pos0, want_logits, false, None)
    }

    fn forward_chunk_ex(
        &self,
        tokens: &[u32],
        pos0: usize,
        want_logits: bool,
        all_logits: bool,
        cap_off: Option<usize>,
    ) -> Result<Vec<f32>> {
        let m = tokens.len();
        ensure!(
            (1..=MAX_M).contains(&m),
            "forward chunk size {m} outside 1..={MAX_M}"
        );
        ensure!(
            pos0 + m <= self.max_ctx,
            "context length exceeded: pos {pos0} + {m} > max_ctx {}",
            self.max_ctx
        );
        let cfg = &self.cfg;
        let d = cfg.hidden;
        let inter = cfg.inter;
        let m_pad = if m == 1 { 1 } else { 8 };
        let tok_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        self.gpu.htod_sync(self.sc.tok_ids.ptr, &tok_i32)?;
        // Embedding lookup + scaleless RMSNorm.
        self.launcher(
            self.mods.embed_norm,
            (m as u32, 1, 1),
            256,
            &[
                Arg::P(self.embed_q.ptr),
                Arg::P(self.embed_scales.ptr),
                Arg::P(self.sc.tok_ids.ptr),
                Arg::P(self.sc.x.ptr),
                Arg::I(m as i32),
                Arg::I(cfg.vocab as i32),
                Arg::I(d as i32),
                Arg::F(cfg.rms_eps),
            ],
        )?;
        // RoPE cos/sin table for this chunk (f64 computed on host).
        let half = HEAD_DIM / 2;
        let mut cos = vec![0f32; m * half];
        let mut sin = vec![0f32; m * half];
        for r in 0..m {
            let pos = (pos0 + r) as f64;
            for i in 0..half {
                let ang = pos * self.rope_inv_freq[i];
                cos[r * half + i] = ang.cos() as f32;
                sin[r * half + i] = ang.sin() as f32;
            }
        }
        self.gpu.htod_sync(self.sc.rope_cos.ptr, &cos)?;
        self.gpu.htod_sync(self.sc.rope_sin.ptr, &sin)?;

        let softmax_scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
        let group = N_Q_HEADS / N_KV_HEADS;
        let attn_blocks = (N_KV_HEADS * group.div_ceil(8)) as u32;

        for l in 0..cfg.n_layers {
            let lw = &self.layers[l];
            // input_layernorm (centered, eps rms)
            self.rmsnorm(
                self.sc.x.ptr,
                lw.input_norm.ptr,
                self.sc.normed.ptr,
                m,
                d,
                cfg.rms_eps,
                1.0,
            )?;
            // q/k/v/attn_gate share input sign_in and K=d.
            self.prepare_input(self.sc.normed.ptr, lw.q.sign_in.ptr, m, m_pad, d)?;
            self.gemv_prepared(&lw.q, m, self.sc.q.ptr)?;
            self.gemv_prepared(&lw.k, m, self.sc.k.ptr)?;
            self.gemv_prepared(&lw.v, m, self.sc.v.ptr)?;
            self.gemv_prepared(&lw.attn_gate, m, self.sc.attn_gate.ptr)?;
            // scaleless QK-norm (q * qk_scale, k * 1).
            self.rmsnorm(
                self.sc.q.ptr,
                0,
                self.sc.q.ptr,
                m * N_Q_HEADS,
                HEAD_DIM,
                cfg.rms_eps,
                cfg.qk_scale,
            )?;
            self.rmsnorm(
                self.sc.k.ptr,
                0,
                self.sc.k.ptr,
                m * N_KV_HEADS,
                HEAD_DIM,
                cfg.rms_eps,
                1.0,
            )?;
            // RoPE only on sliding layers (full layers have theta=0 -> NoPE).
            if lw.use_rope {
                self.launcher(
                    self.mods.rope,
                    ((m * N_Q_HEADS) as u32, 1, 1),
                    64,
                    &[
                        Arg::P(self.sc.q.ptr),
                        Arg::P(self.sc.rope_cos.ptr),
                        Arg::P(self.sc.rope_sin.ptr),
                        Arg::I(m as i32),
                        Arg::I(N_Q_HEADS as i32),
                        Arg::I(HEAD_DIM as i32),
                    ],
                )?;
                self.launcher(
                    self.mods.rope,
                    ((m * N_KV_HEADS) as u32, 1, 1),
                    64,
                    &[
                        Arg::P(self.sc.k.ptr),
                        Arg::P(self.sc.rope_cos.ptr),
                        Arg::P(self.sc.rope_sin.ptr),
                        Arg::I(m as i32),
                        Arg::I(N_KV_HEADS as i32),
                        Arg::I(HEAD_DIM as i32),
                    ],
                )?;
            }
            // Store K/V into the layer cache.
            let (kc_ptr, vc_ptr, slots, ring) = if lw.is_sliding {
                let off = lw.slide_idx as u64 * self.kv_slide_layer_bytes as u64;
                (
                    self.sc.kv_slide_k.ptr + off,
                    self.sc.kv_slide_v.ptr + off,
                    RING_CELLS,
                    1,
                )
            } else {
                let off = lw.full_idx as u64 * self.kv_full_layer_bytes as u64;
                (
                    self.sc.kv_full_k.ptr + off,
                    self.sc.kv_full_v.ptr + off,
                    self.max_ctx,
                    0,
                )
            };
            self.launcher(
                self.mods.kv_store,
                (m as u32, 1, 1),
                256,
                &[
                    Arg::P(self.sc.k.ptr),
                    Arg::P(self.sc.v.ptr),
                    Arg::P(kc_ptr),
                    Arg::P(vc_ptr),
                    Arg::I(pos0 as i32),
                    Arg::I(m as i32),
                    Arg::I(N_KV_HEADS as i32),
                    Arg::I(HEAD_DIM as i32),
                    Arg::I(slots as i32),
                    Arg::I(ring),
                ],
            )?;
            // Attention (full causal or sliding-window causal).
            let attn_kernel = if lw.is_sliding {
                self.mods.attn_slide
            } else {
                self.mods.attn_full
            };
            self.launcher(
                attn_kernel,
                (attn_blocks, m as u32, 1),
                256,
                &[
                    Arg::P(self.sc.q.ptr),
                    Arg::P(kc_ptr),
                    Arg::P(vc_ptr),
                    Arg::P(self.sc.attn_out.ptr),
                    Arg::I(m as i32),
                    Arg::I(pos0 as i32),
                    Arg::I(slots as i32),
                    Arg::I(N_KV_HEADS as i32),
                    Arg::I(group as i32),
                    Arg::I(HEAD_DIM as i32),
                    Arg::F(softmax_scale),
                ],
            )?;
            // Gated attention: attn *= sigmoid(attn_gate).
            let q_elems = m * Q_DIM;
            self.launcher(
                self.mods.attn_gate,
                ((q_elems as u32).div_ceil(256), 1, 1),
                256,
                &[
                    Arg::P(self.sc.attn_out.ptr),
                    Arg::P(self.sc.attn_gate.ptr),
                    Arg::P(self.sc.attn_out.ptr),
                    Arg::I(q_elems as i32),
                ],
            )?;
            // o_proj
            self.prepare_input(
                self.sc.attn_out.ptr,
                lw.o.sign_in.ptr,
                m,
                m_pad,
                Q_DIM,
            )?;
            self.gemv_prepared(&lw.o, m, self.sc.branch.ptr)?;
            // post_attention_layernorm (centered, eps post) + residual
            self.rmsnorm(
                self.sc.branch.ptr,
                lw.post_attn_norm.ptr,
                self.sc.branch.ptr,
                m,
                d,
                cfg.post_eps,
                1.0,
            )?;
            self.add_inplace(self.sc.x.ptr, self.sc.branch.ptr, m * d)?;
            // pre_feedforward_layernorm
            self.rmsnorm(
                self.sc.x.ptr,
                lw.pre_ffn_norm.ptr,
                self.sc.normed.ptr,
                m,
                d,
                cfg.rms_eps,
                1.0,
            )?;
            // MLP gate/up share input sign_in and K=d.
            self.prepare_input(self.sc.normed.ptr, lw.mlp_gate.sign_in.ptr, m, m_pad, d)?;
            self.gemv_prepared(&lw.mlp_gate, m, self.sc.mlp_gate.ptr)?;
            self.gemv_prepared(&lw.mlp_up, m, self.sc.mlp_up.ptr)?;
            let inter_elems = m * inter;
            self.launcher(
                self.mods.swiglu,
                ((inter_elems as u32).div_ceil(256), 1, 1),
                256,
                &[
                    Arg::P(self.sc.mlp_gate.ptr),
                    Arg::P(self.sc.mlp_up.ptr),
                    Arg::P(self.sc.mlp_act.ptr),
                    Arg::I(inter_elems as i32),
                ],
            )?;
            // down_proj
            self.prepare_input(
                self.sc.mlp_act.ptr,
                lw.mlp_down.sign_in.ptr,
                m,
                m_pad,
                inter,
            )?;
            self.gemv_prepared(&lw.mlp_down, m, self.sc.branch.ptr)?;
            // post_feedforward_layernorm (centered, eps post) + residual
            self.rmsnorm(
                self.sc.branch.ptr,
                lw.post_ffn_norm.ptr,
                self.sc.branch.ptr,
                m,
                d,
                cfg.post_eps,
                1.0,
            )?;
            self.add_inplace(self.sc.x.ptr, self.sc.branch.ptr, m * d)?;
            if let Some(co) = cap_off {
                if let Some(slot) = TARGET_CAPTURE_LAYERS.iter().position(|&x| x == l) {
                    let n = m * d;
                    self.launcher(
                        self.mods.capture_layer,
                        ((n as u32).div_ceil(256), 1, 1),
                        256,
                        &[
                            Arg::P(self.sc.capture.ptr),
                            Arg::P(self.sc.x.ptr),
                            Arg::I(m as i32),
                            Arg::I(d as i32),
                            Arg::I(slot as i32),
                            Arg::I(CAP_SLOTS as i32),
                            Arg::I(co as i32),
                        ],
                    )?;
                }
            }
        }
        if !want_logits && !all_logits {
            return Ok(Vec::new());
        }
        let mult = cfg.out_mult;
        let cap = cfg.softcap;
        if all_logits {
            // Final standard RMSNorm on all rows, then batched plain8 LM head.
            self.rmsnorm(
                self.sc.x.ptr,
                self.final_norm.ptr,
                self.sc.normed.ptr,
                m,
                d,
                cfg.rms_eps,
                1.0,
            )?;
            let m_pad = if m == 1 { 1 } else { MAX_M };
            self.prepare_input(self.sc.normed.ptr, self.lm_sign_in.ptr, m, m_pad, d)?;
            self.plain8_gemm_buf(
                self.lm_q.ptr,
                self.lm_srow.ptr,
                self.sc.a32.ptr,
                self.sc.scales.ptr,
                self.sc.logits.ptr,
                cfg.vocab,
                d,
                m,
                cfg.vocab,
            )?;
            let mut logits = vec![0f32; m * cfg.vocab];
            self.gpu.dtoh(&mut logits, self.sc.logits.ptr)?;
            self.gpu.sync()?;
            if cap > 0.0 {
                for v in logits.iter_mut() {
                    *v = cap * ((*v * mult) / cap).tanh();
                }
            } else {
                for v in logits.iter_mut() {
                    *v *= mult;
                }
            }
            return Ok(logits);
        }
        // Final standard RMSNorm on the last token only.
        let last_off = ((m - 1) * d * 4) as u64;
        self.rmsnorm(
            self.sc.x.ptr + last_off,
            self.final_norm.ptr,
            self.sc.branch.ptr,
            1,
            d,
            cfg.rms_eps,
            1.0,
        )?;
        // LM head: rot_in (HEAD.in.lm_head) + A8 quantize + plain8 dot.
        self.prepare_input(self.sc.branch.ptr, self.lm_sign_in.ptr, 1, 1, d)?;
        self.launcher(
            self.mods.lmhead,
            ((cfg.vocab / 4) as u32, 1, 1),
            128,
            &[
                Arg::P(self.lm_q.ptr),
                Arg::P(self.lm_srow.ptr),
                Arg::P(self.sc.a32.ptr),
                Arg::P(self.sc.scales.ptr),
                Arg::P(self.sc.logits.ptr),
                Arg::I(cfg.vocab as i32),
                Arg::I(d as i32),
            ],
        )?;
        let mut logits = vec![0f32; cfg.vocab];
        self.gpu.dtoh(&mut logits, self.sc.logits.ptr)?;
        self.gpu.sync()?;
        if cap > 0.0 {
            for v in logits.iter_mut() {
                *v = cap * ((*v * mult) / cap).tanh();
            }
        } else {
            for v in logits.iter_mut() {
                *v *= mult;
            }
        }
        Ok(logits)
    }

    /// Target verification forward for up to 8 tokens: captures the 5 DFlash
    /// layer hidden states at token rows cap_off..cap_off+m and returns all m
    /// rows of post-transform target logits (flattened [m][vocab]).
    pub fn forward_verify_chunk(
        &self,
        tokens: &[u32],
        pos0: usize,
        cap_off: usize,
    ) -> Result<Vec<f32>> {
        ensure!(
            !tokens.is_empty() && tokens.len() <= MAX_M,
            "verify chunk must have 1..={MAX_M} tokens"
        );
        self.forward_chunk_ex(tokens, pos0, true, true, Some(cap_off))
    }

    /// Pointer to the GPU capture buffer ([token row][5 taps][hidden] f32).
    pub fn capture_ptr(&self) -> u64 {
        self.sc.capture.ptr
    }

    /// Advance the KV cache for `tokens` at absolute position `pos0`.
    pub fn forward_at(&self, tokens: &[u32], pos0: usize, want_logits: bool) -> Result<Vec<f32>> {
        self.forward_chunk(tokens, pos0, want_logits)
    }

    /// Prefill a prompt using the persistent KV cache (longest common prefix
    /// with the cached token sequence when the cached suffix fits in the
    /// sliding-window ring). Leaves at least the final prompt token to run so
    /// logits for the last position are always produced.
    pub fn prefill(&mut self, tokens: &[u32], chunk_size: usize) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "empty prompt");
        let chunk_size = chunk_size.clamp(1, MAX_M);
        let mut reuse = 0usize;
        if !self.cache_tokens.is_empty() && self.cache_tokens.len() <= RING_CELLS {
            let max_lcp = tokens.len().min(self.cache_tokens.len());
            while reuse < max_lcp && tokens[reuse] == self.cache_tokens[reuse] {
                reuse += 1;
            }
            // Always recompute the final prompt token so we have fresh logits.
            reuse = reuse.min(tokens.len().saturating_sub(1));
        }
        let mut start = 0usize;
        if reuse > 0 {
            self.state_pos = reuse;
            self.cache_tokens.truncate(reuse);
            start = reuse;
            if let Some(d) = self.drafter.as_mut() {
                d.set_pos(reuse);
            }
        } else {
            self.reset_state();
            if let Some(d) = self.drafter.as_mut() {
                d.reset();
            }
        }
        ensure!(
            tokens.len() <= self.max_ctx,
            "prompt length {} exceeds max context {}",
            tokens.len(),
            self.max_ctx
        );
        let mut last_logits = Vec::new();
        let mut i = start;
        while i < tokens.len() {
            let end = (i + chunk_size).min(tokens.len());
            let chunk = &tokens[i..end];
            let want = end == tokens.len();
            let pos0 = self.state_pos;
            let cap = if self.drafter.is_some() { Some(0) } else { None };
            let logits = self.forward_chunk_ex(chunk, pos0, want, false, cap)?;
            if let Some(d) = self.drafter.as_mut() {
                let cap_ptr = self.sc.capture.ptr;
                d.update_context(&self.gpu, &self.mods, cap_ptr, pos0, chunk.len())?;
            }
            self.state_pos += chunk.len();
            self.cache_tokens.extend_from_slice(chunk);
            if want {
                last_logits = logits;
            }
            i = end;
        }
        if last_logits.is_empty() {
            bail!("prefill produced no logits");
        }
        Ok(last_logits)
    }

    /// Feed one generated token at the current position and return logits.
    pub fn decode_token(&mut self, token: u32) -> Result<Vec<f32>> {
        ensure!(
            self.state_pos < self.max_ctx,
            "context length exceeded: {} >= {}",
            self.state_pos,
            self.max_ctx
        );
        let logits = self.forward_chunk(&[token], self.state_pos, true)?;
        self.state_pos += 1;
        self.cache_tokens.push(token);
        Ok(logits)
    }

    pub fn eos_ids(&self) -> &[u32] {
        &self.cfg.eos
    }

    pub fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    pub fn drafter_pos(&self) -> Option<usize> {
        self.drafter.as_ref().map(|d| d.ctx_pos)
    }

    /// One DFlash-2 speculative step at the current target state.
    ///
    /// `anchor` is the already-emitted bonus token from the previous target
    /// step (at absolute position `state_pos`). Drafts a 16-token block
    /// ([anchor, MASK x15]), verifies all 16 tokens with the target in two
    /// M=8 chunks, accepts the longest matching/rejection-sampled prefix, and
    /// commits the accepted sequence + next bonus into both target and
    /// drafter KV state. Returns `(accepted draft tokens, next bonus token)`.
    pub fn spec_step(
        &mut self,
        anchor: u32,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Result<(Vec<u32>, u32)> {
        ensure!(self.drafter.is_some(), "spec_step requires a loaded drafter");
        let p = self.state_pos;
        ensure!(
            p + 16 <= self.max_ctx,
            "speculative block exceeds context: pos {p} + 16 > {}",
            self.max_ctx
        );
        let (logits, gate) = {
            let d = self.drafter.as_ref().unwrap();
            ensure!(
                d.ctx_pos == p,
                "drafter context pos {} out of sync with target {}",
                d.ctx_pos,
                p
            );
            d.draft_block(
                &self.gpu,
                &self.mods,
                self.embed_q.ptr,
                self.embed_scales.ptr,
                self.lm_q.ptr,
                self.lm_srow.ptr,
                self.lm_sign_in.ptr,
                anchor,
            )?
        };
        let proposals = self
            .drafter
            .as_ref()
            .unwrap()
            .propose(&logits, &gate, anchor);
        drop(logits);
        drop(gate);
        ensure!(proposals.len() == 15, "draft proposals must have 15 tokens");
        let mut cand = Vec::with_capacity(16);
        cand.push(anchor);
        cand.extend_from_slice(&proposals);
        let v = self.cfg.vocab;
        let logits0 = self.forward_verify_chunk(&cand[..8], p, 0)?;
        let logits1 = self.forward_verify_chunk(&cand[8..], p + 8, 8)?;
        let row = |i: usize| -> &[f32] {
            if i < 8 {
                &logits0[i * v..(i + 1) * v]
            } else {
                &logits1[(i - 8) * v..(i - 7) * v]
            }
        };
        let mut accepted: Vec<u32> = Vec::new();
        let mut bonus = 0u32;
        let mut rejected = false;
        for slot in 0..15 {
            let dist = target_top_dist(row(slot), temperature, top_p, top_k);
            let d_tok = proposals[slot];
            let mut p_d = 0f32;
            for &(t, pr) in &dist {
                if t == d_tok {
                    p_d = pr;
                    break;
                }
            }
            let accept = if p_d >= 1.0 {
                true
            } else {
                rng.f32() < p_d
            };
            if accept {
                accepted.push(d_tok);
                continue;
            }
            // Reject: sample from target distribution with the proposed token
            // removed (q is the point mass on the greedy draft proposal).
            let mass: f32 = dist
                .iter()
                .filter(|(t, _)| *t != d_tok)
                .map(|(_, pr)| *pr)
                .sum();
            bonus = if mass > 1e-12 {
                let mut r = rng.f32() * mass;
                let mut pick = d_tok;
                for &(t, pr) in &dist {
                    if t == d_tok {
                        continue;
                    }
                    pick = t;
                    r -= pr;
                    if r <= 0.0 {
                        break;
                    }
                }
                pick
            } else {
                sample_from_dist(&dist, rng)
            };
            rejected = true;
            break;
        }
        if !rejected {
            let dist15 = target_top_dist(row(15), temperature, top_p, top_k);
            bonus = sample_from_dist(&dist15, rng);
        }
        let k = accepted.len();
        let new_pos = p + k + 1;
        self.state_pos = new_pos;
        self.cache_tokens.truncate(p);
        self.cache_tokens.extend_from_slice(&cand[..=k]);
        if let Some(d) = self.drafter.as_mut() {
            d.update_context(
                &self.gpu,
                &self.mods,
                self.sc.capture.ptr,
                p,
                k + 1,
            )?;
        }
        Ok((accepted, bonus))
    }

    /// Compare one projection (layer 0 q_proj) against a CPU f64/f32
    /// dequantized reference for both M=1 and M=8 paths.
    pub fn selftest_projection(&self, dir: &Path) -> Result<()> {
        let man = FitqManifest::load(dir)?;
        let st = SafeTensors::open(dir, &[])?;
        let name = "model.language_model.layers.0.self_attn.q_proj.weight";
        let rec = man.tensors.get(name).with_context(|| format!("missing {name}"))?;
        let proj = &self.layers[0].q;
        let (n, k) = (proj.n, proj.k);
        eprintln!("selftest: dequantizing {name} [{n},{k}] on CPU...");
        let w = dequant_dense(&st, &man, name)?;
        ensure!(w.len() == n * k);
        let sign_name = rec
            .sign_in
            .as_ref()
            .and_then(|s| s.as_deref())
            .context("missing sign_in")?;
        let s_in = load_sign_record(&st, &man, sign_name)?;
        let m = 8usize;
        let mut xs = vec![0f32; m * k];
        for r in 0..m {
            for i in 0..k {
                xs[r * k + i] =
                    ((0.013 * (r * k + i) as f32).sin() + 0.25 * ((i as f32) * 0.001).cos())
                        * 0.5;
            }
        }
        // CPU reference: quantize rotated input exactly like the A8 kernel,
        // map back to the original basis, then multiply by dequantized W.
        let mut xs_ref = xs.clone();
        for r in 0..m {
            let row = &mut xs_ref[r * k..(r + 1) * k];
            had128_rows(row, k, &s_in, true, 1.0);
            for block in row.chunks_mut(128) {
                let amax = block.iter().fold(0f32, |a, &v| a.max(v.abs())).max(1e-8);
                let scale = amax / 127.0;
                for v in block.iter_mut() {
                    let q = (*v / scale).round_ties_even().clamp(-127.0, 127.0);
                    *v = q * scale;
                }
            }
            had128_rows(row, k, &s_in, false, 1.0);
        }
        // Upload inputs into the scratch normed buffer (m=8 <= MAX_M).
        self.gpu.htod_sync(self.sc.normed.ptr, &xs)?;
        self.prepare_input(self.sc.normed.ptr, proj.sign_in.ptr, m, 8, k)?;
        self.gemv_prepared(proj, m, self.sc.q.ptr)?;
        let mut got = vec![0f32; m * n];
        self.gpu.dtoh(&mut got, self.sc.q.ptr)?;
        self.gpu.sync()?;
        // CPU matvec with rayon.
        use rayon::prelude::*;
        let mut max_abs = 0f32;
        let mut max_rel = 0f32;
        let mut norm = 0f64;
        let mut out_ref = vec![0f32; m * n];
        out_ref
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(r, dst)| {
                let xr = &xs_ref[r * k..(r + 1) * k];
                for row in 0..n {
                    let wr = &w[row * k..(row + 1) * k];
                    let mut acc = 0f32;
                    for j in 0..k {
                        acc += wr[j] * xr[j];
                    }
                    dst[row] = acc;
                }
            });
        for i in 0..m * n {
            let d = (got[i] - out_ref[i]).abs();
            if d > max_abs {
                max_abs = d;
            }
            norm += (out_ref[i] as f64) * (out_ref[i] as f64);
        }
        let rms = (norm / (m * n) as f64).sqrt() as f32;
        max_rel = max_abs / rms.max(1e-6);
        eprintln!(
            "selftest m=8 fq4p5 projection: max_abs={max_abs:.6e} rms_ref={rms:.6e} rel_rms={max_rel:.6e}"
        );
        ensure!(
            max_rel < 2e-3,
            "projection mismatch too large: max_abs={max_abs} rms={rms} rel={max_rel}"
        );
        // m=1 path on row 0.
        self.gpu.htod_sync(self.sc.normed.ptr, &xs[..k])?;
        self.prepare_input(self.sc.normed.ptr, proj.sign_in.ptr, 1, 1, k)?;
        self.gemv_prepared(proj, 1, self.sc.q.ptr)?;
        let mut got1 = vec![0f32; n];
        self.gpu.dtoh(&mut got1, self.sc.q.ptr)?;
        self.gpu.sync()?;
        let mut m1_abs = 0f32;
        for row in 0..n {
            let d = (got1[row] - out_ref[row]).abs();
            if d > m1_abs {
                m1_abs = d;
            }
        }
        eprintln!("selftest m=1 projection: max_abs={m1_abs:.6e}");
        ensure!(
            m1_abs / rms.max(1e-6) < 2e-3,
            "m=1 projection mismatch too large: {m1_abs}"
        );
        Ok(())
    }

    /// Validate both attention kernels (full NoPE causal and 2048-token
    /// sliding window with the 4096-slot ring wrapping) against a CPU
    /// reference. The test cache holds synthetic K/V for positions 0..=4097
    /// and runs a 4-row chunk at positions 4094..4097, crossing the ring
    /// wrap boundary (4096) and exercising the 2048-token mask.
    pub fn selftest_attention(&self) -> Result<()> {
        fn lcg(state: &mut u64) -> f32 {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((*state >> 33) as f32) / (1u32 << 31) as f32) * 2.0 - 1.0
        }
        let n_q = N_Q_HEADS;
        let n_kv = N_KV_HEADS;
        let hd = HEAD_DIM;
        let group = n_q / n_kv;
        let m = 4usize;
        let pos0 = 4094usize;
        let last_pos = pos0 + m - 1;
        let rows_all = last_pos + 1;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut q = vec![0f32; m * n_q * hd];
        for v in q.iter_mut() {
            *v = lcg(&mut seed);
        }
        let mut k_all = vec![0f32; rows_all * n_kv * hd];
        let mut v_all = vec![0f32; rows_all * n_kv * hd];
        for v in k_all.iter_mut() {
            *v = lcg(&mut seed);
        }
        for v in v_all.iter_mut() {
            *v = lcg(&mut seed);
        }
        let k_h: Vec<f32> = k_all
            .iter()
            .map(|&x| half::f16::from_f32(x).to_f32())
            .collect();
        let v_h: Vec<f32> = v_all
            .iter()
            .map(|&x| half::f16::from_f32(x).to_f32())
            .collect();
        let q_buf = self.gpu.upload(&q)?;
        let k_in = self.gpu.upload(&k_all)?;
        let v_in = self.gpu.upload(&v_all)?;
        let out_buf = self.gpu.alloc_zeroed(m * n_q * hd * 4)?;
        let scale = 1.0f32 / (hd as f32).sqrt();

        for slide in [false, true] {
            let slots = if slide { RING_CELLS } else { rows_all };
            let ring = if slide { 1 } else { 0 };
            let kc = self.gpu.alloc_zeroed(n_kv * slots * hd * 2)?;
            let vc = self.gpu.alloc_zeroed(n_kv * slots * hd * 2)?;
            self.launcher(
                self.mods.kv_store,
                (rows_all as u32, 1, 1),
                256,
                &[
                    Arg::P(k_in.ptr),
                    Arg::P(v_in.ptr),
                    Arg::P(kc.ptr),
                    Arg::P(vc.ptr),
                    Arg::I(0),
                    Arg::I(rows_all as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(hd as i32),
                    Arg::I(slots as i32),
                    Arg::I(ring),
                ],
            )?;
            self.launcher(
                if slide {
                    self.mods.attn_slide
                } else {
                    self.mods.attn_full
                },
                ((n_kv * group.div_ceil(8)) as u32, m as u32, 1),
                256,
                &[
                    Arg::P(q_buf.ptr),
                    Arg::P(kc.ptr),
                    Arg::P(vc.ptr),
                    Arg::P(out_buf.ptr),
                    Arg::I(m as i32),
                    Arg::I(pos0 as i32),
                    Arg::I(slots as i32),
                    Arg::I(n_kv as i32),
                    Arg::I(group as i32),
                    Arg::I(hd as i32),
                    Arg::F(scale),
                ],
            )?;
            let mut got = vec![0f32; m * n_q * hd];
            self.gpu.dtoh(&mut got, out_buf.ptr)?;
            self.gpu.sync()?;
            let mut max_abs = 0f32;
            let mut sum_sq = 0f64;
            for r in 0..m {
                let pos = pos0 + r;
                let j_start = if slide { pos.saturating_sub(2047) } else { 0 };
                for h in 0..n_q {
                    let kv = h / group;
                    let qh = &q[(r * n_q + h) * hd..(r * n_q + h + 1) * hd];
                    let mut logits = Vec::with_capacity(pos - j_start + 1);
                    for j in j_start..=pos {
                        let kh = &k_h[(j * n_kv + kv) * hd..(j * n_kv + kv + 1) * hd];
                        let mut dot = 0f32;
                        for d in 0..hd {
                            dot += qh[d] * kh[d];
                        }
                        logits.push(dot * scale);
                    }
                    let max_l = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                    let mut denom = 0f32;
                    let mut acc = vec![0f32; hd];
                    for (idx, &l) in logits.iter().enumerate() {
                        let p = (l - max_l).exp();
                        denom += p;
                        let j = j_start + idx;
                        let vh = &v_h[(j * n_kv + kv) * hd..(j * n_kv + kv + 1) * hd];
                        for d in 0..hd {
                            acc[d] += p * vh[d];
                        }
                    }
                    for d in 0..hd {
                        let refv = acc[d] / denom;
                        let gotv = got[(r * n_q + h) * hd + d];
                        let diff = (gotv - refv).abs();
                        if diff > max_abs {
                            max_abs = diff;
                        }
                        sum_sq += (refv as f64) * (refv as f64);
                    }
                }
            }
            let rms = (sum_sq / (m * n_q * hd) as f64).sqrt() as f32;
            eprintln!(
                "selftest attention {}: max_abs={max_abs:.6e} rms_ref={rms:.6e} rel={:.6e}",
                if slide { "sliding(2048,ring4096)" } else { "full" },
                max_abs / rms.max(1e-6)
            );
            ensure!(
                max_abs < 2e-3,
                "attention {} mismatch: max_abs={max_abs}",
                if slide { "sliding" } else { "full" }
            );
        }
        Ok(())
    }
}

/// Block-128 Walsh-Hadamard + sign transform on host, matching
/// fitq2_had128_sign_pad. `sign_first=true`: y = H(signs*x)/sqrt(128);
/// `sign_first=false`: y = signs*H(x)/sqrt(128). `rows` rows of length `cols`.
fn had128_rows(data: &mut [f32], cols: usize, signs: &[f32], sign_first: bool, _scale: f32) {
    let inv = 1.0f32 / 128f32.sqrt();
    for row in data.chunks_exact_mut(cols) {
        for base in (0..cols).step_by(128) {
            let blk = &mut row[base..base + 128];
            if sign_first {
                for i in 0..128 {
                    blk[i] *= signs[base + i];
                }
            }
            let mut h = 1usize;
            while h < 128 {
                let mut off = 0usize;
                while off < 128 {
                    for i in 0..h {
                        let a = blk[off + i];
                        let b = blk[off + h + i];
                        blk[off + i] = a + b;
                        blk[off + h + i] = a - b;
                    }
                    off += 2 * h;
                }
                h *= 2;
            }
            for i in 0..128 {
                blk[i] *= inv;
                if !sign_first {
                    blk[i] *= signs[base + i];
                }
            }
        }
    }
}
