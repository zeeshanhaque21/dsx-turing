use anyhow::Result;
use clap::{Parser, Subcommand};
use dsx::model::{Model, RefState};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "DeepSeek-V4.1-Flash on 2x RTX 3090")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
    /// the loop adapter (Looped-DeepSeek-V4.1-Flash: loop.json, entry.safetensors, lora.safetensors): runs the core
    /// layers --loop-passes times per token. Off by default; same as DSX_LOOP.
    #[arg(long = "loop", value_name = "DIR", global = true)]
    loop_dir: Option<PathBuf>,
    /// core passes with --loop (the adapter trains 2-3; 1 is the stock model)
    #[arg(long, value_name = "N", default_value_t = 2, global = true)]
    loop_passes: usize,
}

#[derive(Subcommand)]
enum Cmd {
    /// CPU reference forward, token by token: prints the top-5 after every prompt token, then decodes greedily.
    Ref {
        /// a GGUF export, or DeepSeek's HF checkpoint dir (FP8/FP4: the exact reference)
        #[arg(long)]
        model: PathBuf,
        /// HF checkpoint dir holding the Engram tables (GGUF models only)
        #[arg(long)]
        engram: Option<PathBuf>,
        /// prompt token ids, comma separated
        #[arg(long, value_delimiter = ',')]
        ids: Vec<u32>,
        #[arg(short, default_value_t = 8)]
        n: usize,
        /// write the final logits (f32 LE) here
        #[arg(long)]
        dump_logits: Option<PathBuf>,
    },
    /// FITQ2 end-to-end (CPU-resident, kernel6 AVX2 experts + SSD Engram): greedy decode on a
    /// Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw checkpoint dir.
    GenFitq2 {
        /// FITQ 2.0.1 checkpoint dir (fitq_manifest.json + safetensors shards)
        #[arg(long)]
        model: PathBuf,
        /// tokenizer.json (used for the Engram compressed-vocab map)
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// prompt token ids, comma separated, or @file
        #[arg(long, default_value = "")]
        ids: String,
        /// prompt text (encoded with --tokenizer); overrides --ids
        #[arg(long)]
        text: Option<String>,
        #[arg(short, default_value_t = 32)]
        n: usize,
        /// rayon threads for dense matvecs
        #[arg(long, default_value_t = 20)]
        threads: usize,
    },
    /// FITQ2 dual-GPU (2x RTX 2080 Ti) end-to-end coherence + resident 16K prefill/decode bench for B=1,2,4,8.
    #[cfg(feature = "cuda")]
    #[command(name = "bench-fitq2-16k")]
    BenchFitq216k {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// path to 4096-token prompt ids fixture (comma/whitespace separated), tiled to prompt_len
        #[arg(long)]
        prompt_file: PathBuf,
        /// target input prompt length (default 16384)
        #[arg(long, default_value_t = 16384)]
        prompt_len: usize,
        /// comma-separated concurrency values (model stays loaded across all!)
        #[arg(long, default_value = "1,2,4,8")]
        batches: String,
        /// decode tokens per request
        #[arg(short, default_value_t = 32)]
        n: usize,
        /// prefill chunk size (<= 256)
        #[arg(long, default_value_t = 256)]
        chunk: usize,
        /// rayon threads for CPU overflow experts & Engram SSD pread
        #[arg(long, default_value_t = 20)]
        threads: usize,
        /// VRAM safety reserve per GPU in MiB (KV + cuBLAS workspace + headroom)
        #[arg(long, default_value_t = 1800)]
        vram_reserve_mb: usize,
        /// run Gate 1 coherence check on "The capital of France is" first
        #[arg(long, default_value_t = true)]
        coherence: bool,
        /// optional dsx-turing tier JSON for hot-expert GPU placement (e.g. tier.mayaxs-warmed.json)
        #[arg(long)]
        tier_file: Option<PathBuf>,
        /// optional output path to save measured hot-expert routing counts (tier JSON)
        #[arg(long)]
        dump_tier: Option<PathBuf>,
        /// optional DSpark (`mtp.*`) directory for speculative B=1 decoding test & parity check
        #[arg(long)]
        dspark: Option<PathBuf>,
        /// resident DSpark MXFP4 draft experts per layer on GPU 1 (default 16 of 128)
        #[arg(long, default_value_t = 16)]
        dspark_slots: usize,
        /// enable DSpark trigram copy gate + confidence cut (default false = always draft for raw accept/speed bench)
        #[arg(long, default_value_t = false)]
        dspark_copy_gate: bool,
        /// optional DFly2-B6 directory (`AngelSlim/DS-V4.1-Flash-DFly2-B6`) for speculative B=1 decoding test & parity check
        #[arg(long)]
        dfly2: Option<PathBuf>,
        /// resident DFly2 MXFP4 draft experts per layer on GPU 1 (default 16 of 128)
        #[arg(long, default_value_t = 16)]
        dfly2_slots: usize,
        /// enable DFly2 trigram copy gate (skip drafting when not copying, e.g. prose)
        #[arg(long, default_value_t = false)]
        dfly2_copy_gate: bool,
        /// optional decode length for B=1 speculative A/B benchmark (e.g. 64; 0 = Gate 1 only)
        #[arg(long, default_value_t = 0)]
        spec_bench_n: usize,
        /// optional text file to tokenize and use as the speculative benchmark prompt (overrides --prompt-file)
        #[arg(long)]
        prompt_text_file: Option<PathBuf>,
    },
    /// FITQ2 throughput: prefill lengths + B=1 / B=8 decode on a FITQ2 checkpoint.
    BenchFitq2 {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// prompt token ids, comma separated, or @file
        #[arg(long, default_value = "")]
        ids: String,
        /// prompt text (encoded with --tokenizer); overrides --ids
        #[arg(long)]
        text: Option<String>,
        #[arg(short, default_value_t = 16)]
        n: usize,
        /// prefill lengths to time (token counts; first prompt padded/repeated)
        #[arg(long, default_value = "128,512,1024")]
        prefill: String,
        #[arg(long, default_value_t = 20)]
        threads: usize,
    },
    /// DSpark acceptance on the CPU reference (HF checkpoint): greedy main decode, a 5-token draft after every
    /// token, scored against the tokens the main model actually produces next.
    Spec {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, value_delimiter = ',')]
        ids: Vec<u32>,
        #[arg(short, default_value_t = 32)]
        n: usize,
    },
    /// Download DSpark's draft weights (only the checkpoint shards holding `mtp.*`, ~8 GB of ~150) plus config.json and
    /// the index into DIR, resumably, each shard checked against the hub's SHA-256. Uses `curl` and `sha256sum`.
    FetchMtp {
        dir: PathBuf,
        #[arg(long, default_value = "deepseek-ai/DeepSeek-V4.1-Flash-1017")]
        repo: String,
        /// base URL of the hub (a mirror may be given)
        #[arg(long, default_value = "https://huggingface.co")]
        hub: String,
    },
    /// Weight-streaming speed of each GPU: the decode GEMV kernels (Q8 repacked, one and five tokens, attention- and
    /// head-sized) and a device copy, in GB/s of weights read; with and without fused multiply-add. Needs no model;
    /// allocates ~1.5 GB per GPU. Prints one `gemv-json` line.
    #[cfg(feature = "cuda")]
    BenchGemv {
        #[arg(long, default_value_t = 50)]
        iters: usize,
    },
    /// Benchmark continuous-batching decode across 1..=32 concurrent streams in a single model load.
    #[cfg(feature = "cuda")]
    BenchBatch {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        /// prompt token ids, comma separated, or @file
        #[arg(long)]
        ids: String,
        /// batch sizes to sweep, each 1..=32 (e.g. "1,4,8,16,32"); every stream holds its own KV cache on GPU0 (~58 MB at --ctx 16384)
        #[arg(long, default_value = "1,4,8")]
        streams: String,
        /// decode steps per batch size
        #[arg(short, default_value_t = 64)]
        n: usize,
        #[arg(long, default_value_t = 16384)]
        ctx: usize,
        #[arg(long, default_value_t = 512)]
        chunk: usize,
        /// GB of VRAM left free on the main GPU once the experts, KV slots and step scratch are in (negative), or a fixed expert
        /// budget (positive). The KV reserve is exact, so this only covers what is allocated after the placement (lazy kernel
        /// images, swap stages). `DSX_VRAM_HEADROOM_MB=<main>[,<aux>]` overrides both flags (1431,954 is the old -1.5 / -1.0)
        #[arg(long = "main-gb", value_name = "GB", default_value_t = -0.85, allow_negative_numbers = true)]
        gpu0_gb: f64,
        /// the same per aux GPU
        #[arg(long = "aux-gb", value_name = "GB", default_value_t = -0.45, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
        #[arg(long)]
        rank: Option<PathBuf>,
        /// speculative decoding for the sweep: off, suffix (zero VRAM, drafts from each stream's own prompt + output), dspark
        /// (the checkpoint's draft stack, one state per stream) or hybrid (suffix first, DSpark when it finds fewer than 2 tokens).
        /// One pass verifies every stream's pending token plus its drafts (at most 32 rows in all) and accepts greedily, so the
        /// tokens equal plain decode's. Prints acceptance, tokens per pass, draft / verify ms and aggregate tok/s.
        #[arg(long, default_value = "off")]
        spec: String,
        /// draft tokens a stream may offer per pass (each stream verifies 1 + K rows; K is cut so all streams fit 32 rows: 7 at B=4, 3 at B=8;
        /// DSpark drafts at most its block - 1 = 4)
        #[arg(long = "spec-k", default_value_t = 7)]
        spec_k: usize,
        /// the checkpoint directory holding the mtp.* shards, for --spec dspark / hybrid
        #[arg(long)]
        dspark: Option<PathBuf>,
        /// after each speculative run, decode the same prompts plainly and require identical tokens (needs DSX_Q6K_HMMA=0 and DSX_DEFER unset)
        #[arg(long = "spec-verify-parity")]
        spec_verify_parity: bool,
    },
    /// DSpark acceptance on the GPU engine (a GGUF plus the checkpoint's mtp.* shards): greedy decode on the GPUs, a
    /// draft from the CPU reference after every token, scored against the tokens the model actually produces next.
    /// Prints one `dspark-json` line (per draft: accepted count and confidences) for offline cost models.
    #[cfg(feature = "cuda")]
    SpecDraft {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        /// directory with config.json, model.safetensors.index.json and the shards holding mtp.*
        #[arg(long)]
        mtp: PathBuf,
        /// prompt token ids, comma separated, or @file; several prompts separated by ';'
        #[arg(long)]
        ids: String,
        #[arg(short, default_value_t = 128)]
        n: usize,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long = "main-gb", value_name = "GB", default_value_t = -1.5, allow_negative_numbers = true)]
        gpu0_gb: f64,
        #[arg(long = "aux-gb", value_name = "GB", default_value_t = -1.0, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
        #[arg(long)]
        rank: Option<PathBuf>,
        /// draft on the main GPU (DSpark stack uploaded next to the model) instead of the CPU reference
        #[arg(long)]
        gpu: bool,
        /// with --gpu: also draft with the CPU reference for the first N tokens and compare
        #[arg(long, default_value_t = 0)]
        check_cpu: usize,
        /// with --gpu: afterwards decode the same n tokens speculatively (draft, verify pass, keep the accepted
        /// prefix) in several variants, against the plain run's tokens and time
        #[arg(long)]
        spec: bool,
        /// prefill buffer rows (verify passes need them)
        #[arg(long, default_value_t = 128)]
        chunk: usize,
    },
    /// Prefill a prompt in chunks, then decode greedily; --check also runs the prompt token by token and compares.
    #[cfg(feature = "cuda")]
    Gen {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        /// prompt token ids, comma separated, or @file with comma/whitespace separated ids
        #[arg(long)]
        ids: String,
        #[arg(short, default_value_t = 32)]
        n: usize,
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        #[arg(long, default_value_t = 4096)]
        chunk: usize,
        #[arg(long = "main-gb", alias = "gpu0-gb", value_name = "GB", default_value_t = -1.5, allow_negative_numbers = true)]
        gpu0_gb: f64,
        #[arg(long = "aux-gb", alias = "gpu1-gb", value_name = "GB", default_value_t = -1.0, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
        #[arg(long)]
        check: bool,
        /// expert hotness ranking (rank.json from calibration)
        #[arg(long)]
        rank: Option<PathBuf>,
        /// after decoding, time verify passes of T tokens (speculative-decoding cost); state is not rolled back
        #[arg(long, default_value_t = 0)]
        bench_verify: usize,
        /// rebuild the model, prefill the prompt again and verify the first N decoded tokens in one pass: its logits
        /// against decode's (DSX_ADAPT=0 for a like-for-like placement)
        #[arg(long, default_value_t = 0)]
        check_verify: usize,
        /// speculative decoding with drafts looked up in the context (up to N per step), then the same tokens decoded
        /// plainly for comparison
        #[arg(long, default_value_t = 0)]
        spec: usize,
    },
    /// `eval` on the CPU reference (ref_step), teacher-forced over the first STEPS positions of each sequence: the
    /// quality check for reference-only features (the DSX_LOOP loop adapter). Prints KL, top-1 and NLL every 32 steps.
    RefEval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        #[arg(long)]
        eval: PathBuf,
        #[arg(long, default_value_t = 1)]
        seqs: usize,
        #[arg(long, default_value_t = 1024)]
        len: usize,
        #[arg(long, default_value_t = 256)]
        topk: usize,
        #[arg(long, default_value_t = 128)]
        steps: usize,
        /// write each scored position's (nll, kl, top1) as f64 LE triples here, for paired comparisons
        #[arg(long)]
        per_pos: Option<PathBuf>,
    },
    /// Quality on a held-out set against teacher top-k log-probs (Lucebox's 1017 eval: 8 x 1024 tokens, top-256):
    /// KL(teacher || model) over the teacher's top-k, top-1 agreement, perplexity.
    #[cfg(feature = "cuda")]
    Eval {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        /// directory with heldout.i32 [S][L], teacher_idx.i32 / teacher_lp.f32 [S*(L-1)][K]
        #[arg(long)]
        eval: PathBuf,
        #[arg(long, default_value_t = 8)]
        seqs: usize,
        #[arg(long, default_value_t = 1024)]
        len: usize,
        #[arg(long, default_value_t = 256)]
        topk: usize,
        #[arg(long = "main-gb", alias = "gpu0-gb", value_name = "GB", default_value_t = -1.5, allow_negative_numbers = true)]
        gpu0_gb: f64,
        #[arg(long = "aux-gb", alias = "gpu1-gb", value_name = "GB", default_value_t = -1.0, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
        #[arg(long)]
        rank: Option<PathBuf>,
        /// feed each sequence token by token through decode (step) instead of one prefill pass
        #[arg(long)]
        decode: bool,
        /// score only predictions of positions >= FROM in each sequence (llama-perplexity scores the second half)
        #[arg(long, default_value_t = 0)]
        from: usize,
        /// write each scored position's (nll, kl, top1) as f64 LE triples here, for per-position comparisons
        #[arg(long)]
        per_pos: Option<PathBuf>,
        /// i32 LE token ids: --per-pos gains a fourth column, the model's probability mass on these tokens
        #[arg(long)]
        watch: Option<PathBuf>,
    },
    /// Teacher-force a conversation through decode: per-position log-prob, rank and entropy of each continuation
    /// token, and the probability of ending the reasoning (`</think>`). TSV to stdout.
    #[cfg(feature = "cuda")]
    Score {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        #[arg(long)]
        tokenizer: PathBuf,
        /// OpenAI chat-completions request (JSON); rendered with the server's V4.1 template
        #[arg(long)]
        request: PathBuf,
        /// text that follows the rendered prompt (reasoning, `</think>`, answer)
        #[arg(long)]
        continuation: PathBuf,
        #[arg(long = "main-gb", alias = "gpu0-gb", value_name = "GB", default_value_t = -1.5, allow_negative_numbers = true)]
        gpu0_gb: f64,
        #[arg(long = "aux-gb", alias = "gpu1-gb", value_name = "GB", default_value_t = -1.0, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
        #[arg(long)]
        rank: Option<PathBuf>,
        /// also score the first N tokens in one prefill pass (column lp_prefill)
        #[arg(long, default_value_t = 0)]
        prefill_check: usize,
    },
    /// Copy the vision tower, aligner and image delimiter embeddings (bf16) from the official checkpoint into one
    /// `vision.safetensors` (what `dsx-server --vision` loads).
    VisionExtract {
        checkpoint: PathBuf,
        out: PathBuf,
    },
    /// Run the vision tower alone on one image and write its span rows (raw f32 [tokens][dim]).
    #[cfg(feature = "cuda")]
    VisionCheck {
        #[arg(long)]
        vision: PathBuf,
        #[arg(long)]
        image: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Write a split GGUF (`<prefix>-00001-of-0000N.gguf`) as one file and check every tensor's bytes.
    Merge { input: PathBuf, out: PathBuf },
    /// Write a GGUF as llama.cpp-style split files (`<prefix>-0000k-of-0000N.gguf`) and check every tensor's bytes.
    Split {
        input: PathBuf,
        prefix: String,
        #[arg(long, default_value_t = 4)]
        shards: usize,
        /// new `general.name`
        #[arg(long)]
        name: Option<String>,
        /// write dsx.expert_rot from a quant output dir (QDIR/LNN.json "rot" per layer)
        #[arg(long)]
        expert_rot_from: Option<PathBuf>,
        /// another GGUF's tensors (e.g. the Engram table, per_layer_token_embd) as one more shard at the end
        #[arg(long)]
        add: Option<PathBuf>,
        /// store this tokenizer.json in the metadata (`dsx.tokenizer_json`): dsx-server then needs no --tokenizer
        #[arg(long)]
        tokenizer_json: Option<PathBuf>,
    },
    /// Render answered chat requests (JSON lines: system, user, effort, reasoning, answer) as training-style text with
    /// the server's V4.1 template: prompt, reasoning, `</think>`, answer, end of sentence. JSON lines {"text"} to stdout.
    Render {
        input: PathBuf,
    },
    /// GPU0 decode (experts on the CPU) next to the CPU reference, per-token logit comparison.
    #[cfg(feature = "cuda")]
    Cmp {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        engram: Option<PathBuf>,
        #[arg(long, value_delimiter = ',')]
        ids: Vec<u32>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// skip the CPU reference (GPU only, greedy)
        #[arg(long)]
        no_ref: bool,
        #[arg(short, default_value_t = 0)]
        n: usize,
        /// GB of routed experts to keep on the main GPU / on each other GPU (negative = all free memory minus that
        /// headroom; the main GPU is the best-linked one)
        #[arg(long = "main-gb", alias = "gpu0-gb", value_name = "GB", default_value_t = -1.5, allow_negative_numbers = true)]
        gpu0_gb: f64,
        #[arg(long = "aux-gb", alias = "gpu1-gb", value_name = "GB", default_value_t = -1.0, allow_negative_numbers = true)]
        gpu1_gb: f64,
        #[arg(long, default_value_t = 0.0)]
        arena_gb: f64,
    },
}

fn parse_ids(s: &str) -> Result<Vec<u32>> {
    let text = if let Some(p) = s.strip_prefix('@') {
        std::fs::read_to_string(p)?
    } else {
        s.to_string()
    };
    Ok(text
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<u32>())
        .collect::<std::result::Result<Vec<_>, _>>()?)
}

fn top(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    // partial selection, not a full sort of the 129K vocabulary
    let mut v: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &x)| (i as u32, x)).collect();
    let k = k.min(v.len());
    // highest logit first, the lowest id among equal ones: the order of the device argmax (GpuModel::step_argmax), so the
    // greedy token does not depend on which of the two produced it
    let by = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
    v.select_nth_unstable_by(k - 1, by);
    v.truncate(k);
    v.sort_by(by);
    v
}

/// DSX_OVERLAY: a GGUF of replacement tensors over the model's (the server's --overlay)
fn load(p: &std::path::Path, engram: Option<&std::path::Path>) -> Result<Model> {
    let overlay = std::env::var_os("DSX_OVERLAY").map(std::path::PathBuf::from);
    if p.is_dir() { Model::load_hf(p) } else { Model::load(p, engram, overlay.as_deref()) }
}

/// Decoder rows the final prefill chunk must hold (`GpuModel::cone`): every visit after the candidate layer reaches one
/// window back. Known from the loaded model alone (the loop adapter's visits decide it), so a chunk plan can be made, and
/// checked, before the minutes it takes to build the model into VRAM.
#[cfg(feature = "cuda")]
fn prefill_cone(m: &Model) -> usize {
    let c = &m.cfg;
    let lp = dsx::looped::Loop::get().filter(|l| l.passes > 1);
    (dsx::looped::Loop::visits(lp, c.n_layers).len() - 1 - c.cand_layer) * c.window
}

/// The prefill chunk plan of a `total`-token prompt for `--chunk`: the chunk size the prefill buffers must have, and the
/// (start, end) of every chunk. The final chunk holds the decoder cone (`cone` tokens) or the whole prompt, since every
/// earlier chunk skips the decoder half; a longer prompt therefore needs a chunk of at least that many tokens, and a
/// smaller `chunk` is raised to it (it used to panic in the final chunk, after the model was built and the first
/// chunks prefilled).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn plan_chunks(total: usize, chunk: usize, cone: usize) -> (usize, Vec<(usize, usize)>) {
    let chunk = chunk.max(if total > chunk { cone.min(total) } else { 0 }).max(1);
    let mut bounds = vec![];
    let mut s0 = 0;
    while s0 < total {
        let mut e = (s0 + chunk).min(total);
        if e < total && total - e < cone {
            // the final chunk takes the rest (it must hold the cone; shrinking this one to total - cone made
            // 1-token chunks once s0 passed total - cone)
            e = if total - cone > s0 { total - cone } else { total };
        }
        bounds.push((s0, e));
        s0 = e;
    }
    (chunk, bounds)
}

#[cfg(test)]
mod chunk_plan_tests {
    use super::plan_chunks;

    /// every plan tiles the prompt, no chunk exceeds the chunk size the buffers get, and the final chunk holds the cone
    /// (or the whole prompt): over chunk sizes below, at and above the cone and prompts of every length around them
    #[test]
    fn plans_fit_their_buffers_and_end_in_the_cone() {
        let cone = 19 * 128;
        for total in (0..=cone * 2 + 300).step_by(7).chain([1, 2, cone - 1, cone, cone + 1, 4096, 4097]) {
            for chunk in [1, 64, 256, 1000, 2047, cone - 1, cone, cone + 1, 4096, 8192] {
                let (fit, bounds) = plan_chunks(total, chunk, cone);
                assert!(fit >= chunk && (fit == chunk || total > chunk), "total {total} chunk {chunk}: fit {fit}");
                let mut at = 0;
                for &(a, b) in &bounds {
                    assert_eq!(a, at, "total {total} chunk {chunk}: gap before {a}");
                    assert!(b > a && b - a <= fit, "total {total} chunk {chunk}: chunk {a}..{b} over {fit}");
                    at = b;
                }
                assert_eq!(at, total, "total {total} chunk {chunk}");
                if let Some(&(a, b)) = bounds.last() {
                    assert!(b - a >= cone.min(total), "total {total} chunk {chunk}: final chunk {a}..{b} is short of the cone");
                }
            }
        }
    }

    /// the reported failure: a 4096-token prompt with --chunk below the 2432-token cone
    #[test]
    fn a_small_chunk_is_raised_to_the_cone() {
        let (fit, bounds) = plan_chunks(4096, 1024, 2432);
        assert_eq!(fit, 2432);
        assert_eq!(bounds.last(), Some(&(4096 - 2432, 4096)));
        // a prompt that fits one chunk keeps its --chunk
        assert_eq!(plan_chunks(512, 1024, 2432).0, 1024);
        // a prompt shorter than the cone but longer than the chunk is one chunk of the whole prompt
        assert_eq!(plan_chunks(2000, 1024, 2432), (2000, vec![(0, 2000)]));
    }
}

/// `dsx fetch-mtp`: the draft shards of the official checkpoint, nothing else
/// A shard name from the index that is safe to join to the target directory: one plain component, no `..`, not absolute.
fn safe_shard_name(s: &str) -> bool {
    let p = std::path::Path::new(s);
    !s.is_empty() && !s.contains('\\') && p.components().count() == 1 && matches!(p.components().next(), Some(std::path::Component::Normal(_)))
}

#[cfg(test)]
mod top_tests {
    /// the greedy token must be the same whether the device argmax (lowest id among equal logits) or `top` picks it
    #[test]
    fn top_breaks_ties_to_the_lowest_id_like_the_device_argmax() {
        let mut v = vec![0.5f32; 1000];
        v[700] = 2.0;
        v[300] = 2.0;
        v[900] = 2.0;
        assert_eq!(super::top(&v, 1), vec![(300, 2.0)]);
        assert_eq!(super::top(&v, 3).iter().map(|p| p.0).collect::<Vec<_>>(), vec![300, 700, 900]);
        let flat = vec![1.0f32; 64];
        assert_eq!(super::top(&flat, 1)[0].0, 0);
    }
}

#[cfg(test)]
mod fetch_tests {
    #[test]
    fn shard_names_are_plain_file_names() {
        assert!(super::safe_shard_name("model-00046-of-00046.safetensors"));
        for bad in ["", "..", "../x.safetensors", "/etc/passwd", "a/b.safetensors", ".", "a\\..\\b"] {
            assert!(!super::safe_shard_name(bad), "{bad}");
        }
    }
}

fn fetch_mtp(dir: &std::path::Path, repo: &str, hub: &str) -> Result<()> {
    use std::process::Command;
    std::fs::create_dir_all(dir)?;
    let base = format!("{}/{repo}/resolve/main", hub.trim_end_matches('/'));
    let curl = |name: &str, extra: &[&str]| -> Result<()> {
        let st = Command::new("curl").args(["-fL", "--retry", "5", "--retry-delay", "5", "-C", "-", "-o"]).arg(dir.join(name)).args(extra).arg(format!("{base}/{name}")).status()?;
        anyhow::ensure!(st.success(), "curl {name}: {st}");
        Ok(())
    };
    // HEAD: size and, for LFS files, the SHA-256 (x-linked-etag)
    let head = |name: &str| -> Result<(Option<u64>, Option<String>)> {
        let out = Command::new("curl").args(["-fsIL"]).arg(format!("{base}/{name}")).output()?;
        anyhow::ensure!(out.status.success(), "HEAD {name}: {}", String::from_utf8_lossy(&out.stderr));
        let txt = String::from_utf8_lossy(&out.stdout).to_lowercase();
        let field = |k: &str| txt.lines().rev().find_map(|l| l.strip_prefix(k).map(|v| v.trim().trim_matches('"').to_string()));
        let size = field("x-linked-size:").or_else(|| field("content-length:")).and_then(|v| v.parse().ok());
        Ok((size, field("x-linked-etag:")))
    };
    for f in ["config.json", "model.safetensors.index.json"] {
        let _ = std::fs::remove_file(dir.join(f));
        curl(f, &[])?;
    }
    let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json"))?)?;
    let mut shards: Vec<String> = idx["weight_map"].as_object().ok_or_else(|| anyhow::anyhow!("index without weight_map"))?.iter().filter(|(k, _)| k.starts_with("mtp.")).filter_map(|(_, v)| v.as_str().map(String::from)).collect();
    shards.sort();
    shards.dedup();
    anyhow::ensure!(!shards.is_empty(), "{repo}: no mtp.* tensors in the index");
    // the names come from a downloaded file and become paths under `dir`: plain file names only
    for s in &shards {
        anyhow::ensure!(safe_shard_name(s), "{repo}: index names shard {s:?}, not a plain file name: refused");
    }
    for s in &shards {
        let (size, sha) = head(s)?;
        let have = std::fs::metadata(dir.join(s)).map(|m| m.len()).ok();
        if have.is_some() && have == size {
            eprintln!("{s}: present ({} GB)", size.unwrap_or(0) as f64 / 1e9);
        } else {
            eprintln!("{s}: downloading {} GB", size.unwrap_or(0) as f64 / 1e9);
            curl(s, &[])?;
        }
        match sha.filter(|h| h.len() == 64) {
            Some(want) => {
                let out = Command::new("sha256sum").arg(dir.join(s)).output()?;
                let got = String::from_utf8_lossy(&out.stdout).split_whitespace().next().unwrap_or("").to_string();
                if got != want {
                    let _ = std::fs::remove_file(dir.join(s));
                    anyhow::bail!("{s}: SHA-256 {got} != {want} (removed; run again)");
                }
            }
            None => eprintln!("warning: {s}: the hub sent no SHA-256 (x-linked-etag), so the file is checked by size only"),
        }
    }
    let st = dsx::safetensors::SafeTensors::open_prefix(dir, "mtp.")?;
    eprintln!("DSpark weights complete in {}: {} tensors in {} shards", dir.display(), st.tensors.len(), shards.len());
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(dir) = &cli.loop_dir {
        let l = dsx::looped::Loop::configure(dir, cli.loop_passes)?;
        eprintln!("loop adapter: {}", l.ident);
    }
    match cli.cmd {
        #[cfg(feature = "cuda")]
        Cmd::BenchFitq216k { model, tokenizer, prompt_file, prompt_len, batches, n, chunk, threads, vram_reserve_mb, coherence, tier_file, dump_tier, dspark, dspark_slots, dspark_copy_gate, dfly2, dfly2_slots, dfly2_copy_gate, spec_bench_n, prompt_text_file } => {
            let tok = tokenizer.unwrap_or_else(|| model.join("tokenizer.json"));
            let mut extra_g1 = 0usize;
            if let Some(dir) = dspark.as_deref() {
                let b = dsx::fitq2_dspark::Fitq2Dspark::estimate_bytes(dir, dspark_slots)?;
                eprintln!("fitq2-dspark: reserving {:.2} GiB on GPU 1 (slots={dspark_slots})", b as f64 / (1u64 << 30) as f64);
                extra_g1 += b;
            }
            if let Some(dir) = dfly2.as_deref() {
                let b = dsx::fitq2_dfly2::Fitq2DFly2::estimate_bytes(dir, dfly2_slots)?;
                eprintln!("fitq2-dfly2: reserving {:.2} GiB on GPU 1 (slots={dfly2_slots})", b as f64 / (1u64 << 30) as f64);
                extra_g1 += b;
            }
            let mut m = dsx::fitq2_cuda::Fitq2CudaModel::load_with_options(&model, &tok, threads, vram_reserve_mb, extra_g1, tier_file.as_deref())?;
            let mut ds = match dspark.as_deref() {
                Some(dir) => Some(dsx::fitq2_dspark::Fitq2Dspark::load(&m, dir, dspark_slots)?),
                None => None,
            };
            let mut df = match dfly2.as_deref() {
                Some(dir) => Some(dsx::fitq2_dfly2::Fitq2DFly2::load(&m, dir, dfly2_slots)?),
                None => None,
            };
            println!("loaded: {}", m.vram_summary()?);
            if let Ok(s) = std::fs::read_to_string("/proc/self/status") {
                for line in s.lines() {
                    if line.starts_with("VmRSS:") || line.starts_with("VmHWM:") {
                        println!("mem: {line}");
                    }
                }
            }
            if coherence {
                let tk = tokenizers::Tokenizer::from_file(&tok).map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
                let enc = tk.encode("The capital of France is", true).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
                let pids = enc.get_ids().to_vec();
                println!("=== GATE 1: COHERENCE (prompt: {:?} -> {:?}) ===", "The capital of France is", pids);
                let (out, p_ms, s_ms) = dsx::fitq2_cuda::generate_cuda(&m, &pids, 16)?;
                let text = tk.decode(&out, true).unwrap_or_default();
                let d_ms: f64 = s_ms.iter().sum();
                println!("gate1 prefill {} tok: {:.1} ms ({:.1} tok/s)", pids.len(), p_ms, pids.len() as f64 * 1000.0 / p_ms.max(1e-9));
                println!("gate1 decode 16 tok: {:.1} ms ({:.2} ms/step, {:.2} tok/s)", d_ms, d_ms / s_ms.len().max(1) as f64, 16.0 * 1000.0 / d_ms.max(1e-9));
                println!("gate1 ids: {out:?}");
                println!("gate1 text: {text:?}");
                if let Some(ref mut d) = ds {
                    let ss = dsx::fitq2_dspark::generate_dspark_cuda(&m, d, &pids, 16, dspark_copy_gate)?;
                    let stext = tk.decode(&ss.tokens, true).unwrap_or_default();
                    let match_n = out.iter().zip(&ss.tokens).take_while(|(a, b)| a == b).count();
                    let acc_rate = if ss.drafted > 0 { 100.0 * ss.accepted as f64 / ss.drafted as f64 } else { 0.0 };
                    let tau = 16.0 / ss.steps.max(1) as f64;
                    println!(
                        "gate1-dspark decode 16 tok: {:.1} ms ({:.2} tok/s), steps={}, tau={:.2}, drafted={}, accepted={} ({:.1}%), draft_ms={:.1}, verify_ms={:.1}, parity={}/16",
                        ss.decode_ms,
                        16.0 * 1000.0 / ss.decode_ms.max(1e-9),
                        ss.steps,
                        tau,
                        ss.drafted,
                        ss.accepted,
                        acc_rate,
                        ss.draft_ms,
                        ss.verify_ms,
                        match_n,
                    );
                    println!("gate1-dspark ids: {:?}", ss.tokens);
                    println!("gate1-dspark text: {stext:?}");
                }
                if let Some(ref mut d) = df {
                    let ss = dsx::fitq2_dfly2::generate_dfly2_cuda(&mut m, d, &pids, 16, dfly2_copy_gate)?;
                    let stext = tk.decode(&ss.tokens, true).unwrap_or_default();
                    let match_n = out.iter().zip(&ss.tokens).take_while(|(a, b)| a == b).count();
                    let acc_rate = if ss.drafted > 0 { 100.0 * ss.accepted as f64 / ss.drafted as f64 } else { 0.0 };
                    let tau = 16.0 / ss.steps.max(1) as f64;
                    println!(
                        "gate1-dfly2 decode 16 tok: {:.1} ms ({:.2} tok/s), steps={}, tau={:.2}, drafted={}, accepted={} ({:.1}%), draft_ms={:.1}, verify_ms={:.1}, parity={}/16",
                        ss.decode_ms,
                        16.0 * 1000.0 / ss.decode_ms.max(1e-9),
                        ss.steps,
                        tau,
                        ss.drafted,
                        ss.accepted,
                        acc_rate,
                        ss.draft_ms,
                        ss.verify_ms,
                        match_n,
                    );
                    println!("gate1-dfly2 ids: {:?}", ss.tokens);
                    println!("gate1-dfly2 text: {stext:?}");
                }
                println!("gate1 vram: {}", m.vram_summary()?);
            }
            // Load prompt fixture (or tokenize prompt_text_file) and tile to prompt_len
            let prompt = if let Some(ref ptf) = prompt_text_file {
                let txt = std::fs::read_to_string(ptf)?;
                let tk = tokenizers::Tokenizer::from_file(&tok).map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
                let enc = tk.encode(txt.as_str(), true).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
                let ids = enc.get_ids().to_vec();
                println!("prompt_text_file {}: {} tokens", ptf.display(), ids.len());
                ids
            } else {
                let raw = std::fs::read_to_string(&prompt_file)?;
                let base: Vec<u32> = raw
                    .split(|c: char| c == ',' || c.is_whitespace())
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<u32>())
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                anyhow::ensure!(!base.is_empty(), "empty prompt_file {}", prompt_file.display());
                let mut prompt = Vec::with_capacity(prompt_len);
                while prompt.len() < prompt_len {
                    prompt.extend_from_slice(&base);
                }
                prompt.truncate(prompt_len);
                prompt
            };
            if spec_bench_n > 0 {
                println!("=== SPECULATIVE B=1 BENCH (L={}, decode={spec_bench_n}) ===", prompt.len());
                // Apples-to-apples fast greedy baseline (same forward_batch_greedy path as opt34 B=1!)
                let swap_on = std::env::var("FITQ2_SWAP").ok().as_deref() == Some("1");
                let swap_prefill_max: usize = std::env::var("FITQ2_SWAP_PREFILL_MAX").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
                let swap_min_heat: f64 = std::env::var("FITQ2_SWAP_MIN_HEAT").ok().and_then(|s| s.parse().ok()).unwrap_or(2.0);
                let (mut b_heat, mut b_prev) = m.init_swap_state();
                let mut bst = dsx::fitq2_cuda::CudaState::new(&m, prompt.len() + spec_bench_n + 64)?;
                let bt0 = Instant::now();
                let mut blast = Vec::new();
                for (ci, ch) in prompt.chunks(dsx::fitq2_cuda::MAX_CHUNK).enumerate() {
                    let is_last = (ci + 1) * dsx::fitq2_cuda::MAX_CHUNK >= prompt.len();
                    if let Some(l) = m.prefill_chunk_tap(&mut bst, ch, is_last, None)? {
                        blast = l;
                    }
                }
                let bp_ms = bt0.elapsed().as_secs_f64() * 1000.0;
                if swap_on && swap_prefill_max > 0 {
                    let ts0 = Instant::now();
                    let nsw = m.maintain_swaps(&mut b_heat, &mut b_prev, swap_prefill_max, swap_min_heat, 1.0)?;
                    if nsw > 0 {
                        eprintln!("fitq2-swap: baseline post-prefill promoted {nsw} experts in {:.1} ms", ts0.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                *m.stats.lock().unwrap() = dsx::fitq2_cuda::Fitq2CudaStats::default();
                let bd0 = Instant::now();
                let mut base_out = Vec::with_capacity(spec_bench_n);
                let mut bnext = dsx::fitq2_cuda::greedy(&blast);
                base_out.push(bnext);
                while base_out.len() < spec_bench_n {
                    bnext = m.forward_batch_greedy(&mut [&mut bst], &[bnext])?[0];
                    base_out.push(bnext);
                }
                let bd_ms = bd0.elapsed().as_secs_f64() * 1000.0;
                let bs_st = *m.stats.lock().unwrap();
                let b_hit = 100.0 * bs_st.gpu_expert_hits as f64 / (bs_st.gpu_expert_hits + bs_st.cpu_expert_hits).max(1) as f64;
                let base_tps = spec_bench_n as f64 * 1000.0 / bd_ms.max(1e-9);
                println!(
                    "baseline(greedy) prefill={bp_ms:.1} ms  decode={bd_ms:.1} ms ({:.2} ms/tok, {base_tps:.2} tok/s)  gpu_hit={b_hit:.1}%  dense={:.1} attn={:.1} egpu={:.1} ecpu={:.1} eng={:.1} hc={:.1}",
                    bd_ms / spec_bench_n.max(1) as f64,
                    bs_st.dense_us as f64 / 1000.0,
                    bs_st.attn_us as f64 / 1000.0,
                    bs_st.expert_gpu_us as f64 / 1000.0,
                    bs_st.expert_cpu_us as f64 / 1000.0,
                    bs_st.engram_us as f64 / 1000.0,
                    bs_st.hc_us as f64 / 1000.0,
                );
                if let Some(ref mut d) = ds {
                    *m.stats.lock().unwrap() = dsx::fitq2_cuda::Fitq2CudaStats::default();
                    let ss = dsx::fitq2_dspark::generate_dspark_cuda(&m, d, &prompt, spec_bench_n, dspark_copy_gate)?;
                    let st_v = *m.stats.lock().unwrap();
                    let v_hit = 100.0 * st_v.gpu_expert_hits as f64 / (st_v.gpu_expert_hits + st_v.cpu_expert_hits).max(1) as f64;
                    let match_n = base_out.iter().zip(&ss.tokens).take_while(|(a, b)| a == b).count();
                    let acc_rate = if ss.drafted > 0 { 100.0 * ss.accepted as f64 / ss.drafted as f64 } else { 0.0 };
                    let tau = spec_bench_n as f64 / ss.steps.max(1) as f64;
                    let tps = spec_bench_n as f64 * 1000.0 / ss.decode_ms.max(1e-9);
                    println!(
                        "dspark    prefill={:.1} ms  decode={:.1} ms ({tps:.2} tok/s, {:.2}x)  steps={} tau={tau:.2} acc={}/{} ({acc_rate:.1}%) draft_ms={:.1} verify_ms={:.1} gpu_hit={v_hit:.1}% swaps={} parity={match_n}/{spec_bench_n} | v_ms: dense={:.1} attn={:.1} egpu={:.1} ecpu={:.1} eng={:.1} hc={:.1}",
                        ss.prefill_ms, ss.decode_ms, tps / base_tps.max(1e-9), ss.steps, ss.accepted, ss.drafted, ss.draft_ms, ss.verify_ms, ss.swaps,
                        st_v.dense_us as f64 / 1000.0, st_v.attn_us as f64 / 1000.0, st_v.expert_gpu_us as f64 / 1000.0,
                        st_v.expert_cpu_us as f64 / 1000.0, st_v.engram_us as f64 / 1000.0, st_v.hc_us as f64 / 1000.0,
                    );
                }
                if let Some(ref mut d) = df {
                    *m.stats.lock().unwrap() = dsx::fitq2_cuda::Fitq2CudaStats::default();
                    let ss = dsx::fitq2_dfly2::generate_dfly2_cuda(&mut m, d, &prompt, spec_bench_n, dfly2_copy_gate)?;
                    let st_v = *m.stats.lock().unwrap();
                    let v_hit = 100.0 * st_v.gpu_expert_hits as f64 / (st_v.gpu_expert_hits + st_v.cpu_expert_hits).max(1) as f64;
                    let match_n = base_out.iter().zip(&ss.tokens).take_while(|(a, b)| a == b).count();
                    let acc_rate = if ss.drafted > 0 { 100.0 * ss.accepted as f64 / ss.drafted as f64 } else { 0.0 };
                    let tau = spec_bench_n as f64 / ss.steps.max(1) as f64;
                    let tps = spec_bench_n as f64 * 1000.0 / ss.decode_ms.max(1e-9);
                    println!(
                        "dfly2-b6  prefill={:.1} ms  decode={:.1} ms ({tps:.2} tok/s, {:.2}x)  steps={} tau={tau:.2} acc={}/{} ({acc_rate:.1}%) draft_ms={:.1} verify_ms={:.1} gpu_hit={v_hit:.1}% swaps={} parity={match_n}/{spec_bench_n} | v_ms: dense={:.1} attn={:.1} egpu={:.1} ecpu={:.1} eng={:.1} hc={:.1}",
                        ss.prefill_ms, ss.decode_ms, tps / base_tps.max(1e-9), ss.steps, ss.accepted, ss.drafted, ss.draft_ms, ss.verify_ms, ss.swaps,
                        st_v.dense_us as f64 / 1000.0, st_v.attn_us as f64 / 1000.0, st_v.expert_gpu_us as f64 / 1000.0,
                        st_v.expert_cpu_us as f64 / 1000.0, st_v.engram_us as f64 / 1000.0, st_v.hc_us as f64 / 1000.0,
                    );
                }
            }
            println!("=== GATE 2: RESIDENT DUAL-GPU {} TOK BENCH (chunk={chunk}, decode={n}, batches={batches}) ===", prompt.len());
            println!("B\tprefill_ms\tprefill_toks\tdecode_ms\tms_per_step\tdecode_toks\tgpu_hit_pct\tdense_ms\tattn_ms\texp_gpu_ms\texp_cpu_ms\tengram_ms\thc_ms");
            for b in batches.split(',').filter_map(|s| s.trim().parse::<usize>().ok()) {
                let (p_ms, d_ms, _outs, st) = dsx::fitq2_cuda::bench_concurrent(&m, &prompt, b, n, chunk)?;
                let p_toks = (b * prompt.len()) as f64 * 1000.0 / p_ms.max(1e-9);
                let d_toks = (b * n) as f64 * 1000.0 / d_ms.max(1e-9);
                let ms_step = d_ms / n.max(1) as f64;
                let tot_exp = st.gpu_expert_hits + st.cpu_expert_hits;
                let gpu_pct = if tot_exp > 0 { 100.0 * st.gpu_expert_hits as f64 / tot_exp as f64 } else { 0.0 };
                println!(
                    "{b}\t{p_ms:.1}\t{p_toks:.1}\t{d_ms:.1}\t{ms_step:.2}\t{d_toks:.2}\t{gpu_pct:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}",
                    st.dense_us as f64 / 1000.0,
                    st.attn_us as f64 / 1000.0,
                    st.expert_gpu_us as f64 / 1000.0,
                    st.expert_cpu_us as f64 / 1000.0,
                    st.engram_us as f64 / 1000.0,
                    st.hc_us as f64 / 1000.0,
                );
                eprintln!("after B={b}: {} | engram_rows={}", m.vram_summary()?, st.engram_rows);
                if let Some(ref dt) = dump_tier {
                    m.save_tier_json(dt)?;
                    eprintln!("saved measured tier JSON to {}", dt.display());
                }
            }
        }
        Cmd::GenFitq2 { model, tokenizer, ids, text, n, threads } => {
            let tok = tokenizer.unwrap_or_else(|| model.join("tokenizer.json"));
            let ids = match &text {
                Some(t) => {
                    let tk = tokenizers::Tokenizer::from_file(&tok).map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
                    let enc = tk.encode(t.as_str(), true).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
                    eprintln!("fitq2: prompt {:?} -> {:?}", t, enc.get_ids());
                    enc.get_ids().to_vec()
                }
                None => parse_ids(&ids)?,
            };
            let t0 = Instant::now();
            let m = dsx::fitq2_engine::Fitq2Model::load(&model, &tok, threads)?;
            eprintln!("fitq2: loaded in {:.1} s", t0.elapsed().as_secs_f32());
            let (out, prefill_ms, step_ms) = dsx::fitq2_engine::generate(&m, &ids, n)?;
            println!("prefill {} tokens: {:.1} ms ({:.1} tok/s)", ids.len(), prefill_ms, ids.len() as f64 * 1000.0 / prefill_ms.max(1e-9));
            println!("generated ids: {out:?}");
            let dec_ms: f64 = step_ms.iter().sum();
            println!("decode {n} tokens: {:.1} ms total, {:.2} ms/step, {:.2} tok/s", dec_ms, dec_ms / step_ms.len().max(1) as f64, n as f64 * 1000.0 / dec_ms.max(1e-9));
            let s = m.stats.lock().unwrap();
            println!("stats: expert_matvecs={} expert_cpu={:.1} ms engram_rows={} engram={:.1} ms steps={}", s.expert_matvecs, s.expert_cpu_us as f64 / 1000.0, s.engram_rows, s.engram_us as f64 / 1000.0, s.steps);
            if let Ok(t) = tokenizers::Tokenizer::from_file(&tok) {
                println!("text: {:?}", t.decode(&out, true).unwrap_or_default());
            }
        }
        Cmd::BenchFitq2 { model, tokenizer, ids, text, n, prefill, threads } => {
            let tok = tokenizer.unwrap_or_else(|| model.join("tokenizer.json"));
            let base = match &text {
                Some(t) => {
                    let tk = tokenizers::Tokenizer::from_file(&tok).map_err(|e| anyhow::anyhow!("tokenizer.json: {e}"))?;
                    let enc = tk.encode(t.as_str(), true).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
                    enc.get_ids().to_vec()
                }
                None => parse_ids(&ids)?,
            };
            let m = dsx::fitq2_engine::Fitq2Model::load(&model, &tok, threads)?;
            for len in prefill.split(',').filter_map(|s| s.trim().parse::<usize>().ok()) {
                let mut prompt = base.clone();
                while prompt.len() < len {
                    prompt.extend_from_slice(&base);
                }
                prompt.truncate(len);
                let t0 = Instant::now();
                let mut st = dsx::fitq2_engine::State::new(&m);
                let mut logits = Vec::new();
                for &tok_id in &prompt {
                    logits = m.step(&mut st, tok_id)?;
                }
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                println!("prefill {len}: {ms:.1} ms ({:.1} tok/s)", len as f64 * 1000.0 / ms.max(1e-9));
                let _ = &mut logits;
            }
            // B=1 decode
            let (out, prefill_ms, step_ms) = dsx::fitq2_engine::generate(&m, &base, n)?;
            let dec_ms: f64 = step_ms.iter().sum();
            println!("B=1: prefill {} tokens {:.1} ms; decode {n} {:.1} ms ({:.2} ms/step, {:.2} tok/s) ids={out:?}", base.len(), prefill_ms, dec_ms, dec_ms / step_ms.len().max(1) as f64, n as f64 * 1000.0 / dec_ms.max(1e-9));
            // B=8 decode (8 independent streams, same prompt)
            let prompts = vec![base.clone(); 8];
            let (outs, bstep_ms) = dsx::fitq2_engine::generate_batch(&m, &prompts, n)?;
            let bdec: f64 = bstep_ms.iter().sum();
            println!("B=8: decode {n} steps {:.1} ms ({:.2} ms/step, {:.2} tok/s aggregate) all_same={}", bdec, bdec / bstep_ms.len().max(1) as f64, 8.0 * n as f64 * 1000.0 / bdec.max(1e-9), outs.iter().all(|o| *o == outs[0]));
            let s = m.stats.lock().unwrap();
            println!("stats: expert_matvecs={} expert_cpu={:.1} ms engram_rows={} engram={:.1} ms steps={}", s.expert_matvecs, s.expert_cpu_us as f64 / 1000.0, s.engram_rows, s.engram_us as f64 / 1000.0, s.steps);
        }
        Cmd::Ref { model, engram, ids, n, dump_logits } => {
            let t0 = Instant::now();
            let m = load(&model, engram.as_deref())?;
            eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f32());
            let mut st = RefState::new(&m);
            let mut logits = vec![];
            for (i, &tok) in ids.iter().enumerate() {
                let t = Instant::now();
                logits = m.ref_step(&mut st, tok)?;
                println!("prompt[{i}] tok {tok}: top5 {:?}  ({:.2} s)", top(&logits, 5), t.elapsed().as_secs_f32());
            }
            let mut out = vec![];
            for _ in 0..n {
                let next = top(&logits, 1)[0].0;
                out.push(next);
                let t = Instant::now();
                logits = m.ref_step(&mut st, next)?;
                println!("gen tok {next}: next top5 {:?}  ({:.2} s)", top(&logits, 5), t.elapsed().as_secs_f32());
            }
            println!("generated ids: {out:?}");
            // expert overlap: distinct experts per layer over windows of w consecutive tokens (verify-batch cost)
            let n_tok = st.routes.len();
            for w in [1usize, 2, 4, 5, 6, 8] {
                if n_tok < w { break; }
                let mut tot = 0f64; let mut cnt = 0f64;
                for s0 in 0..=n_tok - w {
                    for l in 0..m.cfg.n_layers {
                        let mut set: Vec<u16> = (s0..s0 + w).flat_map(|t| st.routes[t][l].iter().cloned()).collect();
                        set.sort(); set.dedup();
                        tot += set.len() as f64; cnt += 1.0;
                    }
                }
                println!("window {w}: {:.1} distinct experts per layer (of {} picks)", tot / cnt, w * m.cfg.top_k);
            }
            if let Some(p) = dump_logits {
                let b: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(p, b)?;
            }
        }
        Cmd::Spec { model, ids, n } => {
            let m = Model::load_hf(&model)?;
            let st_hf = dsx::safetensors::SafeTensors::open(&model, &[])?;
            let ds = dsx::dspark::Dspark::load(&m, &st_hf, &model)?;
            let mut dst = ds.new_state(&m);
            let mut st = RefState::new(&m);
            let mut logits = vec![];
            for &tok in &ids {
                logits = m.ref_step(&mut st, tok)?;
                ds.observe(&m, &mut dst, &st.main_hidden, st.pos - 1);
            }
            let mut drafts: Vec<(usize, Vec<u32>, Vec<f32>)> = vec![];
            let mut seq: Vec<u32> = vec![];
            for _ in 0..n {
                let next = top(&logits, 1)[0].0;
                // draft from the newest position before feeding `next`
                let (d, cf) = ds.draft(&m, &dst, st.pos - 1, next);
                drafts.push((seq.len() + 1, d, cf));
                seq.push(next);
                logits = m.ref_step(&mut st, next)?;
                ds.observe(&m, &mut dst, &st.main_hidden, st.pos - 1);
            }
            let mut hist = vec![0usize; ds.block + 1];
            for (start, d, cf) in &drafts {
                let mut a = 0;
                while a < d.len() && start + a < seq.len() && d[a] == seq[start + a] {
                    a += 1;
                }
                if start + d.len() <= seq.len() {
                    hist[a] += 1;
                }
                println!("at {start}: drafts {d:?} conf {:?} accepted {a}", cf.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>());
            }
            let tot: usize = hist.iter().sum();
            let mean = hist.iter().enumerate().map(|(a, n)| a * n).sum::<usize>() as f64 / tot.max(1) as f64;
            println!("accepted-draft histogram {hist:?}; mean {mean:.2} drafts accepted per step (+1 main token)");
            // verify-batch cost: distinct experts per layer over windows of consecutive tokens
            let n_tok = st.routes.len();
            for w in [1usize, 2, 4, 6] {
                if n_tok < w { break; }
                let (mut tot, mut cnt) = (0f64, 0f64);
                for s0 in 0..=n_tok - w {
                    for l in 0..m.cfg.n_layers {
                        let mut set: Vec<u16> = (s0..s0 + w).flat_map(|t| st.routes[t][l].iter().cloned()).collect();
                        set.sort();
                        set.dedup();
                        tot += set.len() as f64;
                        cnt += 1.0;
                    }
                }
                println!("window {w}: {:.1} distinct experts per layer (of {} picks)", tot / cnt, w * m.cfg.top_k);
            }
            println!("generated ids: {seq:?}");
        }
        Cmd::FetchMtp { dir, repo, hub } => fetch_mtp(&dir, &repo, &hub)?,
        #[cfg(feature = "cuda")]
        Cmd::BenchGemv { iters } => bench_gemv(iters)?,
        #[cfg(feature = "cuda")]
        Cmd::BenchBatch { model, engram, ids, streams, n, ctx, chunk, gpu0_gb, gpu1_gb, arena_gb, rank, spec, spec_k, dspark, spec_verify_parity } => {
            use dsx::gpumodel::batch_spec::{self as bspec, SpecKind};
            let kind = SpecKind::parse(&spec)?;
            if kind.needs_dspark() && dspark.is_none() {
                anyhow::bail!("--spec {spec} needs --dspark <checkpoint dir with the mtp.* shards>");
            }
            if spec_verify_parity {
                anyhow::ensure!(kind != SpecKind::Off, "--spec-verify-parity needs --spec suffix, dspark or hybrid");
                bspec::parity_env_ok()?;
            }
            let text = match ids.trim().strip_prefix('@') {
                Some(f) => std::fs::read_to_string(f)?,
                None => ids.clone(),
            };
            let prompt: Vec<u32> = text
                .split(|ch: char| ch == ',' || ch.is_whitespace())
                .filter(|x| !x.is_empty())
                .map(|x| x.parse())
                .collect::<std::result::Result<_, _>>()?;
            let bs: Vec<usize> = streams.split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse::<usize>()).collect::<std::result::Result<_, _>>()?;
            // before the model loads: a batch size the engine cannot run is an argument error, not one found minutes in
            if let Some(b) = bs.iter().find(|b| !(1..=dsx::handoff::MAX_BATCH).contains(*b)) {
                anyhow::bail!("batch size {b} out of 1..={}", dsx::handoff::MAX_BATCH);
            }
            let max_b = bs.iter().copied().max().unwrap_or(1);
            let m = Model::load(&model, engram.as_deref(), None)?;
            anyhow::ensure!(max_b <= dsx::gpumodel::BatchScratch::max_rows(&m), "this model's experts take at most {} streams per batch, got {max_b}", dsx::gpumodel::BatchScratch::max_rows(&m));
            // a speculative pass holds up to B x (1 + K) rows: the step scratch is sized by rows, the KV slots by streams
            let scratch_rows = if kind == SpecKind::Off { max_b } else { (max_b * (1 + spec_k)).min(dsx::gpumodel::BatchScratch::max_rows(&m)).max(max_b).max(2) };
            let slot_bytes = dsx::gpumodel::KvSlot::estimate_bytes(&m, ctx);
            let scratch_bytes = dsx::gpumodel::BatchScratch::estimate_bytes(&m, scratch_rows);
            // speculation: the per-row top-k / ring snapshot / carry scratch, and DSpark's stack plus 7 MB of state a stream
            let dspark_need = match (&dspark, kind.needs_dspark()) {
                (Some(dir), true) => dsx::gpumodel::DsparkGpu::estimate_bytes(dir)?,
                _ => 0,
            };
            let spec_extra = if kind == SpecKind::Off { 0 } else { bspec::VerifyScratch::estimate_bytes(&m, scratch_rows, ctx, if kind.needs_dspark() { 3 } else { 0 }) };
            let extra_gb = ((max_b * slot_bytes + dsx::gpumodel::BatchScratch::reserve_bytes(&m, scratch_rows) + spec_extra) as f64) / 1e9;
            eprintln!("bench-batch: reserving {extra_gb:.2} GB on GPU0 for {max_b} KV slots ({:.1} MB each at ctx {ctx}) and {:.1} MB of step scratch", slot_bytes as f64 / 1e6, scratch_bytes as f64 / 1e6);
            if kind != SpecKind::Off {
                eprintln!("bench-batch: speculation {spec} K<={spec_k}: passes of up to {scratch_rows} rows, verify scratch {:.1} MB, DSpark {:.2} GB", spec_extra as f64 / 1e6, dspark_need as f64 / 1e9);
            }
            let (gpu0_gb, gpu1_gb) = dsx::gpumodel::batch_headroom(gpu0_gb, gpu1_gb)?;
            let adj_gpu0 = if gpu0_gb < 0.0 { gpu0_gb - extra_gb } else { (gpu0_gb - extra_gb).max(0.0) };
            let pl = dsx::gpumodel::Placement { gpu0_gb: adj_gpu0, aux_gb: gpu1_gb, arena_gb, prefill_chunk: chunk, rank, batch_decode: max_b >= 2 || kind != SpecKind::Off };
            let mut gm = if dspark_need > 0 { dsx::gpumodel::GpuModel::with_placement_draft(&m, -1, ctx, pl, dspark_need)? } else { dsx::gpumodel::GpuModel::with_placement(&m, -1, ctx, pl)? };
            // DSpark reads the residuals of its target layers: load the stack and capture them before the scratch is sized
            let mut dspark_state: Option<(dsx::gpumodel::DsparkGpu, Vec<dsx::gpumodel::DsparkStream>)> = match (&dspark, kind.needs_dspark()) {
                (Some(dir), true) => {
                    let dg = dsx::gpumodel::DsparkGpu::load(&gm, dir, Some(gm.draft_gpu))?;
                    gm.capture_hidden(&dg.targets.clone())?;
                    let states = (0..max_b).map(|_| dg.new_stream(&gm)).collect::<Result<Vec<_>>>()?;
                    eprintln!("bench-batch: DSpark on GPU{}: {:.2} GB, block {} ({} drafts a pass), {max_b} stream states", dg.ordinal, dg.bytes as f64 / 1e9, dg.block, dg.block.saturating_sub(1));
                    Some((dg, states))
                }
                _ => None,
            };
            let scratch = dsx::gpumodel::BatchScratch::new(&mut gm, scratch_rows)?;
            let mut vscratch = if kind == SpecKind::Off { None } else { Some(bspec::VerifyScratch::new(&gm, scratch_rows)?) };
            let mut slots = Vec::with_capacity(max_b);
            let free_before = gm.g.mem_info().map(|(free, _)| free).ok();
            for _ in 0..max_b {
                slots.push(dsx::gpumodel::KvSlot::new(&gm, ctx)?);
            }
            if let (Some(before), Ok((after, _))) = (free_before, gm.g.mem_info()) {
                // device bytes include cuMemAlloc's rounding to 2 MiB pages, which `KvSlot::estimate_bytes` counts per buffer: the
                // two agree to about 1%, and a wider gap comes out of the headroom
                let (on_device, estimated) = (before.saturating_sub(after) as f64 / 1e6, (max_b * slot_bytes) as f64 / 1e6);
                let gap = (on_device - estimated) / estimated.max(1.0);
                eprintln!("bench-batch: {max_b} KV slots took {on_device:.1} MB on GPU0 ({estimated:.1} MB estimated, {:+.1}%){}", gap * 100.0, if gap.abs() > dsx::gpumodel::KV_GAP_WARN { " WARNING: the estimate is off by more than 2% (KvSlot::estimate_bytes out of step with KvSlot::new)" } else { "" });
            }
            report_free_vram(&gm, &format!("after experts, {max_b} KV slots and scratch"));
            // the lowest id among equal logits, a NaN never wins: the server sampler's argmax and the device's (`sample_f32_batch`), so the
            // host and device reads of a stream pick the same token
            let argmax = |v: &[f32]| {
                let mut best = (0usize, f32::NEG_INFINITY);
                for (i, &x) in v.iter().enumerate() {
                    if x > best.1 {
                        best = (i, x);
                    }
                }
                best.0 as u32
            };
            let tf: Option<Vec<u32>> = match std::env::var("DSX_BENCH_TF") {
                Ok(f) => Some(std::fs::read_to_string(f)?.split_whitespace().map(|x| x.parse()).collect::<std::result::Result<_, _>>()?),
                Err(_) => None,
            };
            let out_prefix = std::env::var("DSX_BENCH_OUT").ok();
            for &b in &bs {
                if let Some(vs) = vscratch.as_mut() {
                    // speculative sweep: prefill, draft, one verify pass for all streams, accept, rewind (batch_spec.rs)
                    let ds = dspark_state.as_mut().map(|(d, s)| (d, s));
                    bspec::bench_streams(&mut gm, &m, &scratch, vs, &mut slots, ds, &prompt, b, n, chunk, kind, spec_k, spec_verify_parity)?;
                    continue;
                }
                let mut cur_toks = Vec::with_capacity(b);
                let active: Vec<usize> = (0..b).collect();
                for s in 0..b {
                    slots[s].reset();
                    let mut p = prompt.clone();
                    if s > 0 && p.len() > 2 && std::env::var_os("DSX_BENCH_SAME").is_none() {
                        // Slightly perturb each stream's final prompt token so streams diverge genuinely (DSX_BENCH_SAME=1: every
                        // stream gets the same prompt, so every row of a batch must come out identical).
                        let last = p.len() - 1;
                        p[last] = ((p[last] as usize + s * 17) % m.cfg.vocab.min(65536)) as u32;
                    }
                    let mut off = 0;
                    let mut last_logits = None;
                    while off < p.len() {
                        let end = (off + chunk).min(p.len());
                        last_logits = gm.prefill_slot_chunk(&mut slots[s], &p[off..end], end == p.len())?;
                        off = end;
                    }
                    cur_toks.push(argmax(&last_logits.unwrap()));
                }
                let p0 = gm.cpu_picks();
                let t0 = Instant::now();
                let mut out_toks = vec![Vec::with_capacity(n); b];
                // DSX_BENCH_TF=file: teacher-force stream 0 with these ids (one per step); DSX_BENCH_OUT=prefix: write every
                // stream's per-step logits (f32 LE) to `prefix.B{b}.s{stream}.logits` and stream 0's fed ids to `prefix.B{b}.toks`
                let mut fed: Vec<u32> = Vec::with_capacity(n);
                let mut lfs: Vec<std::fs::File> = match &out_prefix {
                    Some(p) => (0..b).map(|s| std::fs::File::create(format!("{p}.B{b}.s{s}.logits"))).collect::<std::io::Result<_>>()?,
                    None => vec![],
                };
                // greedy: the device picks each stream's argmax and 8 bytes a stream come back (DSX_GPU_SAMPLE=0: the whole logits, as before);
                // DSX_BENCH_OUT writes the logits, so every row downloads
                let reads = vec![if out_prefix.is_some() { dsx::gpumodel::RowRead::Full } else { dsx::gpumodel::RowRead::Greedy }; b];
                for step in 0..n {
                    if let Some(tf) = &tf {
                        cur_toks[0] = tf[step];
                    }
                    fed.push(cur_toks[0]);
                    let rows = gm.decode_batch_step_read(&scratch, &mut slots, &active, &cur_toks, &reads)?;
                    for (f, row) in lfs.iter_mut().zip(&rows) {
                        use std::io::Write;
                        if let dsx::gpumodel::RowOut::Logits(lv) = row {
                            f.write_all(&lv.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                        }
                    }
                    for (bi, row) in rows.iter().enumerate() {
                        let tok = match row {
                            dsx::gpumodel::RowOut::Token(t) => *t,
                            dsx::gpumodel::RowOut::Logits(lv) => argmax(lv),
                        };
                        out_toks[bi].push(tok);
                        cur_toks[bi] = tok;
                    }
                }
                let dt = t0.elapsed().as_secs_f64();
                if let Some(p) = &out_prefix {
                    std::fs::write(format!("{p}.B{b}.toks"), fed.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(" "))?;
                }
                let p1 = gm.cpu_picks();
                let cpu_pct = 100.0 * (p1.1 - p0.1) as f64 / (p1.0 - p0.0).max(1) as f64;
                let agg = (b * n) as f64 / dt;
                let per_stream = n as f64 / dt;
                println!(
                    "batch B={b}: {n} steps ({} tok) in {dt:.2} s -> {agg:.2} tok/s agg ({per_stream:.2} tok/s/stream, {:.1} ms/step, CPU picks {cpu_pct:.1}%); s0={:?}",
                    b * n,
                    dt * 1e3 / n as f64,
                    out_toks[0]
                );
            }
            // after the sweep: the kernels the decode loaded lazily are in now, so this is the run's real floor
            report_free_vram(&gm, "after the sweep");
        }
        #[cfg(feature = "cuda")]
        Cmd::SpecDraft { model, engram, mtp, ids, n, ctx, gpu0_gb, gpu1_gb, arena_gb, rank, gpu, check_cpu, spec, chunk } => {
            // one or more prompts (';' separated, each comma/whitespace ids or @file), measured in one load
            let prompts: Vec<(String, Vec<u32>)> = ids
                .split(';')
                .filter(|x| !x.trim().is_empty())
                .enumerate()
                .map(|(i, part)| -> Result<(String, Vec<u32>)> {
                    let part = part.trim();
                    let (name, text) = match part.strip_prefix('@') {
                        Some(f) => (std::path::Path::new(f).file_stem().map_or(format!("p{i}"), |s| s.to_string_lossy().into_owned()), std::fs::read_to_string(f)?),
                        None => (format!("p{i}"), part.to_string()),
                    };
                    let v = text.split(|ch: char| ch == ',' || ch.is_whitespace()).filter(|x| !x.is_empty()).map(|x| x.parse()).collect::<std::result::Result<Vec<u32>, _>>()?;
                    Ok((name, v))
                })
                .collect::<Result<_>>()?;
            let t0 = Instant::now();
            let m = load(&model, engram.as_deref())?;
            let st = dsx::safetensors::SafeTensors::open_prefix(&mtp, "mtp.")?;
            let ds = dsx::dspark::Dspark::load(&m, &st, &mtp)?;
            let chunk = if spec { chunk.max(dsx::handoff::MAXT) } else { 0 };
            let need = if gpu { dsx::gpumodel::DsparkGpu::estimate_bytes(&mtp)? } else { 0 };
            let mut gm = dsx::gpumodel::GpuModel::with_placement_draft(&m, -1, ctx, dsx::gpumodel::Placement { gpu0_gb, aux_gb: gpu1_gb, arena_gb, prefill_chunk: chunk, rank, batch_decode: false }, need)?;
            let pb = gm.pb.take();
            gm.capture_hidden(&ds.targets)?;
            let mut dg = if gpu {
                let tg = Instant::now();
                let dg = dsx::gpumodel::DsparkGpu::load(&gm, &mtp, Some(gm.draft_gpu))?;
                eprintln!("DSpark on GPU{}: {:.2} GB in {:.1} s", dg.ordinal, dg.bytes as f64 / 1e9, tg.elapsed().as_secs_f32());
                Some(dg)
            } else {
                None
            };
            eprintln!("loaded in {:.1} s; draft block {}, targets {:?}", t0.elapsed().as_secs_f32(), ds.block, ds.targets);
            for (pname, ids) in &prompts {
                gm.reset();
                let cpu_ref = !gpu || check_cpu > 0;
                let mut dst = ds.new_state(&m);
                let mut logits = vec![];
                for &tok in ids {
                    logits = gm.step(tok)?;
                    if cpu_ref {
                        ds.observe(&m, &mut dst, &gm.main_hidden()?, gm.pos - 1);
                    }
                    if let Some(dg) = dg.as_mut() {
                        dg.observe(&gm, gm.pos - 1)?;
                    }
                }
                // the state after the prompt, for the speculative runs below
                let after_prompt = if spec && gpu { Some((gm.snapshot()?, logits.clone())) } else { None };
                if let (Some(dg), true) = (dg.as_mut(), spec) {
                    dg.save_rings(&gm)?;
                }
                let (mut cmp_n, mut cmp_same, mut cmp_lead, mut cmp_conf) = (0usize, 0usize, 0usize, 0f64);
                let (mut drafts, mut seq): (Vec<(usize, Vec<u32>, Vec<f32>)>, Vec<u32>) = (vec![], vec![]);
                let (mut t_draft, mut t_step) = (0f64, 0f64);
                for _ in 0..n {
                    let next = top(&logits, 1)[0].0;
                    let i = seq.len();
                    let t = Instant::now();
                    let (d, cf) = match dg.as_mut() {
                        Some(dg) => dg.draft(&gm, gm.pos - 1, next)?,
                        None => ds.draft(&m, &dst, gm.pos - 1, next),
                    };
                    t_draft += t.elapsed().as_secs_f64();
                    if gpu && i < check_cpu {
                        let (dc, cc) = ds.draft(&m, &dst, gm.pos - 1, next);
                        cmp_n += 1;
                        cmp_same += (dc == d) as usize;
                        cmp_lead += dc.iter().zip(&d).take_while(|(a, b)| a == b).count();
                        cmp_conf = cmp_conf.max(cc.iter().zip(&cf).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max));
                        if dc != d {
                            eprintln!("{pname} draft {i}: gpu {d:?} cpu {dc:?}");
                        }
                    }
                    drafts.push((seq.len() + 1, d, cf));
                    seq.push(next);
                    let t = Instant::now();
                    logits = gm.step(next)?;
                    t_step += t.elapsed().as_secs_f64();
                    if cpu_ref && (!gpu || seq.len() < check_cpu) {
                        ds.observe(&m, &mut dst, &gm.main_hidden()?, gm.pos - 1);
                    }
                    if let Some(dg) = dg.as_mut() {
                        dg.observe(&gm, gm.pos - 1)?;
                        dg.maintain(&gm)?;
                    }
                }
                // per draft: how many leading drafts match what the model produced (only drafts that end inside the run)
                let scored: Vec<(usize, &Vec<f32>)> = drafts
                    .iter()
                    .filter(|(start, d, _)| start + d.len() <= seq.len())
                    .map(|(start, d, cf)| (d.iter().zip(&seq[*start..]).take_while(|(a, b)| a == b).count(), cf))
                    .collect();
                let mut hist = vec![0usize; ds.block + 1];
                for (a, _) in &scored {
                    hist[*a] += 1;
                }
                let tot = scored.len().max(1) as f64;
                let mean = scored.iter().map(|(a, _)| *a).sum::<usize>() as f64 / tot;
                let reach = |i: usize| scored.iter().filter(|(a, _)| *a >= i).count() as f64;
                let cond: Vec<f64> = (1..=ds.block).map(|i| (reach(i) / reach(i - 1).max(1.0) * 1000.0).round() / 1000.0).collect();
                println!("[{pname}] dspark: {} drafts scored, accepted histogram {hist:?}, mean {mean:.2} of {}; hit rate per position given the previous hit {cond:?}", scored.len(), ds.block);
                if cmp_n > 0 {
                    println!("[{pname}] gpu vs cpu draft: {cmp_same}/{cmp_n} identical, {:.2} of {} leading tokens agree on average, max |conf diff| {cmp_conf:.4}", cmp_lead as f64 / cmp_n as f64, ds.block);
                }
                let (step_ms, draft_ms) = (t_step * 1e3 / n as f64, t_draft * 1e3 / n as f64);
                println!("[{pname}] timing: main step {step_ms:.1} ms/token, {} draft {draft_ms:.2} ms/draft", if gpu { "GPU" } else { "CPU reference" });
                if let Some(dg) = dg.as_ref() {
                    let r = dg.prof_report();
                    if !r.is_empty() {
                        println!("[{pname}] draft sections ms: {r}");
                        println!("[{pname}] draft expert picks: {}", dg.usage_report());
                        println!("[{pname}] draft expert cache: {} swaps so far", dg.swaps);
                    }
                }
                let rows: Vec<String> = scored
                    .iter()
                    .map(|(a, cf)| format!("[{a},[{}]]", cf.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(",")))
                    .collect();
                // speculative decoding for real: draft, one verify pass, keep the accepted prefix, observe it
                let mut runs: Vec<String> = vec![];
                if let (Some((snap, lg0)), Some(dg), Some(pb)) = (after_prompt.as_ref(), dg.as_mut(), pb.as_ref()) {
                    // (name, most drafts per pass, confidence threshold: drafts up to the first one below it)
                    dg.set_prof(false);
                    // "auto": SpecControl picks the draft length per token from live costs and hit rates (0 = plain)
                    let variants: [(&str, usize, Option<f32>); 4] = [("block 3", 3, None), ("block 5", 5, None), ("conf>1", 5, Some(1.0)), ("auto", 0, None)];
                    // DSX_SPEC_TOKENS=1: print the token ids of the plain run and of every variant (to decode and read them)
                    let dump = std::env::var_os("DSX_SPEC_TOKENS").is_some();
                    if dump {
                        println!("[{pname}] tokens plain: {seq:?}");
                    }
                    for (vname, maxl, thr) in variants {
                        gm.restore(snap)?;
                        dg.restore_rings(&gm)?;
                        let (mut out, mut passes, mut acc, mut steps, mut verified) = (vec![], 0usize, 0usize, 0usize, 0usize);
                        // ms over the verified passes: verify_spec alone, the whole pass (verify + keep + observe), the draft before it
                        let (mut v_ms, mut p_ms, mut d_ms) = (0f64, 0f64, 0f64);
                        let mut next = top(lg0, 1)[0].0;
                        let auto = maxl == 0;
                        let mut ctl = dsx::spec::SpecControl::new(ds.block);
                        let t0 = Instant::now();
                        while out.len() < n {
                            let room = n - out.len() - 1;
                            let want = if auto { ctl.choose(room.min(dsx::handoff::MAXT - 1)) } else { maxl.min(room).min(dsx::handoff::MAXT - 1) };
                            let td = Instant::now();
                            let (d, cf) = if want > 0 { dg.draft(&gm, gm.pos - 1, next)? } else { (vec![], vec![]) };
                            let dms = td.elapsed().as_secs_f64() * 1e3;
                            let mut l = d.len().min(want);
                            if let Some(th) = thr {
                                l = l.min(cf.iter().take_while(|&&c| c >= th).count());
                            }
                            if l == 0 {
                                out.push(next);
                                let ts = Instant::now();
                                let lg = gm.step(next)?;
                                ctl.note_step(ts.elapsed().as_secs_f64() * 1e3);
                                ctl.note_conf(dsx::spec::top_prob(&lg));
                                dg.observe(&gm, gm.pos - 1)?;
                                next = top(&lg, 1)[0].0;
                                steps += 1;
                                continue;
                            }
                            let tv = Instant::now();
                            let mut toks = vec![next];
                            toks.extend_from_slice(&d[..l]);
                            let p0 = gm.pos;
                            let lv = gm.verify_spec(pb, &toks)?;
                            v_ms += tv.elapsed().as_secs_f64() * 1e3;
                            let mut j = 0;
                            while j < l && top(&lv[j], 1)[0].0 == d[j] {
                                j += 1;
                            }
                            gm.keep(1 + j)?;
                            dg.observe_span(&gm, p0, 0, j + 1)?;
                            gm.after_pass(1 + j)?;
                            dg.maintain(&gm)?;
                            for v in &lv[..=j] {
                                ctl.note_conf(dsx::spec::top_prob(v));
                            }
                            ctl.note_pass(l, j, dms, tv.elapsed().as_secs_f64() * 1e3);
                            p_ms += tv.elapsed().as_secs_f64() * 1e3;
                            d_ms += dms;
                            out.push(next);
                            out.extend_from_slice(&d[..j]);
                            next = top(&lv[j], 1)[0].0;
                            passes += 1;
                            acc += j;
                            verified += l;
                        }
                        let el = t0.elapsed().as_secs_f64();
                        out.truncate(n);
                        let same = out.iter().zip(&seq).take_while(|(a, b)| a == b).count();
                        let tps = n as f64 / el;
                        println!("[{pname}] spec {vname}: {:.2} tok/s vs plain {:.2} = {:.2}x; {passes} verify passes ({acc}/{verified} drafts accepted), {steps} plain steps; same as plain for the first {same}/{n} tokens; per verified pass: verify {:.1} ms, whole pass {:.1} ms, draft {:.1} ms, {:.2} tokens", tps, 1e3 / step_ms, tps * step_ms / 1e3, v_ms / passes.max(1) as f64, p_ms / passes.max(1) as f64, d_ms / passes.max(1) as f64, (acc + passes) as f64 / passes.max(1) as f64);
                        if dump {
                            println!("[{pname}] tokens {vname}: {out:?}");
                        }
                        if auto {
                            println!("[{pname}]   control: probe gap {}, conf {:.2} (paid at {:.2}), step {:.1} ms, draft {:.1} ms, verify ms by T {:?}, hit {:?}", ctl.probe_gap, ctl.conf, ctl.conf_paid, ctl.step_ms, ctl.draft_ms, ctl.verify_ms.iter().skip(1).map(|v| (v * 10.0).round() / 10.0).collect::<Vec<_>>(), ctl.hit.iter().map(|v| (v * 100.0).round() / 100.0).collect::<Vec<_>>());
                        }
                        runs.push(format!("{{\"name\":\"{vname}\",\"tps\":{tps:.3},\"x\":{:.4},\"passes\":{passes},\"accepted\":{acc},\"verified\":{verified},\"steps\":{steps},\"same\":{same}}}", tps * step_ms / 1e3));
                    }
                }
                let (vf, vb) = dsx::gpumodel::verify_q6k_counts();
                println!("[{pname}] verify-pass Q6 GEMVs of DSX_Q6K_HMMA_MIN_M rows or more, so far: {vf} fused, {vb} fell back to the old kernels");
                println!("dspark-json {{\"name\":\"{pname}\",\"block\":{},\"step_ms\":{step_ms:.3},\"draft_ms\":{draft_ms:.3},\"spec\":[{}],\"drafts\":[{}]}}", ds.block, runs.join(","), rows.join(","));
            }
            if let Some(dg) = dg.as_ref() {
                dg.save_heat();
            }
        }
        #[cfg(feature = "cuda")]
        Cmd::Gen { model, engram, ids, n, ctx, chunk, gpu0_gb, gpu1_gb, arena_gb, check, rank, bench_verify, check_verify, spec } => {
            let ids: Vec<u32> = if let Some(f) = ids.strip_prefix('@') {
                std::fs::read_to_string(f)?.split(|ch: char| ch == ',' || ch.is_whitespace()).filter(|x| !x.is_empty()).map(|x| x.parse().unwrap()).collect()
            } else {
                ids.split(',').map(|x| x.trim().parse().unwrap()).collect()
            };
            let m = load(&model, engram.as_deref())?;
            // chunk plan, made before the model is built into VRAM (the prefill buffers are sized by it): the final chunk
            // must hold the decoder cone (19 x 128 tokens, more with --loop) or the whole prompt, so a prompt longer than
            // --chunk needs a chunk of at least the cone
            let total = ids.len();
            let cone = prefill_cone(&m);
            let (fit, bounds) = plan_chunks(total, chunk, cone);
            if fit != chunk {
                eprintln!("--chunk {chunk} raised to {fit}: a {total}-token prompt ends in a chunk of {} tokens (the decoder cone, or the whole prompt when it is shorter), which the {chunk}-token prefill buffers cannot hold", fit.min(cone));
            }
            let chunk = fit;
            let mut gm = dsx::gpumodel::GpuModel::with_placement(&m, -1, ctx, dsx::gpumodel::Placement { gpu0_gb, aux_gb: gpu1_gb, arena_gb, prefill_chunk: chunk, rank: rank.clone(), batch_decode: false })?;
            let pb = gm.pb.take().unwrap();
            anyhow::ensure!(gm.cone() == cone, "the built model's decoder cone is {} tokens, not the {cone} the chunk plan used", gm.cone());
            let t0 = Instant::now();
            let mut logits = vec![];
            for (i, &(a, b)) in bounds.iter().enumerate() {
                let tc = Instant::now();
                let r = gm.prefill_chunk(&pb, &ids[a..b], i + 1 == bounds.len())?;
                eprintln!("prefill chunk {a}..{b}: {:.2} s", tc.elapsed().as_secs_f64());
                if let Some(l) = r { logits = l; }
            }
            let tp = t0.elapsed().as_secs_f64();
            println!("prefill {total} tokens in {tp:.2} s ({:.0} tok/s); next top5 {:?}", total as f64 / tp, top(&logits, 5));
            if let Some(p) = &gm.prof {
                for (k, v) in p {
                    println!("  {k:<28} {:.2} s", v);
                }
            }
            let mut out = vec![];
            // --spec: rewind here afterwards and decode the same tokens speculatively
            let after_prompt = if spec > 0 { Some((gm.snapshot()?, logits.clone())) } else { None };
            if let Some(p) = gm.prof.as_mut() {
                p.clear();
            }
            if let Some(p) = gm.evprof.as_mut() {
                p.clear();
            }
            let busy0 = gm.cpu_busy_s();
            let (p0, c0) = gm.cpu_picks();
            let ad0 = gm.adapt_s;
            let split0 = gm.cpu_split_s();
            let td = Instant::now();
            let mut dec_logits: Vec<Vec<f32>> = vec![];
            if !check && check_verify == 0 {
                // greedy decode needs the next token only: step_argmax reduces the logits on the device and copies 8 bytes,
                // not the 517 KB vocabulary plus a CPU scan per token (--check and --check-verify compare logits: `step`)
                let mut next = top(&logits, 1)[0].0;
                for _ in 0..n {
                    out.push(next);
                    next = gm.step_argmax(next)?;
                }
            } else {
                for _ in 0..n {
                    let next = top(&logits, 1)[0].0;
                    out.push(next);
                    logits = gm.step(next)?;
                    if dec_logits.len() < check_verify {
                        dec_logits.push(logits.clone());
                    }
                }
            }
            let el = td.elapsed().as_secs_f64();
            let (p1, c1) = gm.cpu_picks();
            println!(
                "decode {n} tokens in {el:.2} s ({:.2} tok/s); CPU experts busy {:.1} ms/token, {:.1}% of picks on the CPU; GPU0 expert swaps {} ({:.2} ms/token host)",
                n as f64 / el,
                (gm.cpu_busy_s() - busy0) * 1e3 / n as f64,
                100.0 * (c1 - c0) as f64 / (p1 - p0).max(1) as f64,
                gm.adapt_swaps,
                (gm.adapt_s - ad0) * 1e3 / n as f64
            );
            if let Some(p) = &gm.prof {
                for (k, v) in p {
                    println!("  {k:<28} {:.2} ms/token", v * 1e3 / n as f64);
                }
            }
            let legs = gm.handoff_legs_us();
            if !legs.is_empty() && std::env::var_os("DSX_SPIN_WAIT").is_some() {
                let s: Vec<String> = legs.iter().enumerate().map(|(l, (a, b))| format!("{l}:{a:.0}/{b:.0}")).collect();
                println!("  handoff legs us (GPU->CPU / CPU->GPU): {}", s.join(" "));
            }
            let sp = gm.cpu_split_s();
            println!("  CPU worker idle / prep / forward: {:.2} / {:.2} / {:.2} ms/token", (sp[0] - split0[0]) * 1e3 / n as f64, (sp[1] - split0[1]) * 1e3 / n as f64, (sp[2] - split0[2]) * 1e3 / n as f64);
            if let Some(p) = &gm.evprof {
                let steps = p.get("steps").copied().unwrap_or(1.0);
                for (k, v) in p.iter().filter(|(k, _)| **k != "steps") {
                    println!("  {k:<40} {:.2} ms/token", v / steps);
                }
                // the stages 0-9 and A-D partition a token: their sum against the decode loop's wall time per token; the rest
                // is the sync wake-up and the loop's own bookkeeping
                let acc = dsx::gpumodel::ev_top_stages().iter().map(|k| p.get(k).copied().unwrap_or(0.0)).sum::<f64>() / steps;
                let wall = el * 1e3 / n as f64;
                println!("  {:<40} {acc:.2} of {wall:.2} ms/token wall, {:.2} unattributed", "stages 0-9 + A-D, sum", wall - acc);
            }
            if gm.pregate_stats[0] > 0 {
                let p = gm.pregate_stats;
                println!("pre-gating (DSX_PREGATE=1: layer L+1's router on layer L's expert input; 2: layer L's router on its attention input): {:.1}% of picks in the predicted top-6, {:.1}% in the top-8; CPU picks {:.1}% of all, {:.1}% of them in the predicted top-8",
                    100.0 * p[1] as f64 / p[0] as f64, 100.0 * p[2] as f64 / p[0] as f64, 100.0 * p[3] as f64 / p[0] as f64, 100.0 * p[4] as f64 / p[3].max(1) as f64);
            }
            println!("generated: {out:?}");
            if spec > 0 {
                // the same prompt again, speculatively: drafts from the context, verified in one pass, the rest rewound
                let (snap, lg) = after_prompt.unwrap();
                gm.restore(&snap)?;
                let oracle = std::env::var_os("DSX_SPEC_ORACLE").is_some();
                if oracle {
                    // the reference: greedy decode through 1-token verify passes, so speculative decoding (same
                    // arithmetic, when the verify passes stay below DSX_Q6K_HMMA_MIN_M rows or DSX_VERIFY_Q6K_HMMA=0,
                    // else their Q6 GEMVs round x to f16) must reproduce it exactly, and its own continuation makes perfect drafts
                    let mut l = lg.clone();
                    out.clear();
                    let t = Instant::now();
                    for _ in 0..n {
                        let nx = top(&l, 1)[0].0;
                        out.push(nx);
                        l = gm.verify_spec(&pb, &[nx])?.pop().unwrap();
                        gm.keep(1)?;
                    }
                    println!("verify-path decode {n} tokens in {:.2} s ({:.2} tok/s)", t.elapsed().as_secs_f64(), n as f64 / t.elapsed().as_secs_f64());
                    gm.restore(&snap)?;
                }
                if std::env::var_os("DSX_SPEC_ROLLTEST").is_some() {
                    // rollback check that numerics cannot fool: every step verifies [next, dummy] and keeps 1; the
                    // first token cannot depend on the dummy, so two dummies must give the same tokens
                    let mut seqs = vec![];
                    for dummy in [11u32, 4242] {
                        gm.restore(&snap)?;
                        let mut l = lg.clone();
                        let mut s2 = vec![];
                        for _ in 0..n {
                            let nx = top(&l, 1)[0].0;
                            s2.push(nx);
                            l = gm.verify_spec(&pb, &[nx, dummy])?.swap_remove(0);
                            gm.keep(1)?;
                        }
                        seqs.push(s2);
                    }
                    let same = seqs[0].iter().zip(&seqs[1]).take_while(|(a, b)| a == b).count();
                    println!("rollback test: dummies 11 vs 4242 agree on the first {same}/{n} tokens");
                    return Ok(());
                }
                let (g2, pb2) = (&mut gm, &pb);
                let mut ctxt: Vec<u32> = ids.clone();
                let mut out2: Vec<u32> = vec![];
                let legacy_spec = std::env::var("DSX_SPEC_LEGACY").is_ok_and(|v| v == "1");
                let mut sam = dsx::spec::suffix::SuffixDrafter::new();
                sam.index_prompt(&ids);
                let mut gov = dsx::spec::verify_gov::VerifyGovernor::new((el * 1e3 / n.max(1) as f64).max(10.0));
                let (mut passes, mut drafted, mut accepted) = (0usize, 0usize, 0usize);
                let mut verify_ms = 0f64;
                let t0 = Instant::now();
                let mut next = top(&lg, 1)[0].0;
                let mut last_pmax = dsx::spec::top_prob(&lg) as f32;
                while out2.len() < n {
                    ctxt.push(next);
                    sam.commit(&[next]);
                    let room = (n - out2.len() - 1).min(spec).min(dsx::handoff::MAXT - 1);
                    // DSX_SPEC_ORACLE=1: drafts are plain decode's own continuation (a rollback check and the best case)
                    let (drafts, draft_ctx, draft_ms) = if room == 0 {
                        (vec![], 0u8, 0.0)
                    } else if oracle {
                        let i = out2.len() + 1;
                        (out[i.min(out.len())..(i + room).min(out.len())].to_vec(), 0u8, 0.0)
                    } else if legacy_spec {
                        (dsx::spec::lookup(&ctxt, room), 0u8, 0.0)
                    } else {
                        let td = Instant::now();
                        match sam.draft(room) {
                            Some(d) => {
                                let dms = td.elapsed().as_secs_f64() * 1e3;
                                let ctx_b = dsx::spec::verify_gov::ctx_bin(true, last_pmax, d.len_bucket(), d.locked);
                                let offer = gov.offer(dsx::spec::verify_gov::Src::Sam, d.toks.len(), ctx_b);
                                let plan = gov.plan(&[offer], room);
                                let k_use = plan.k.min(d.toks.len());
                                (d.toks[..k_use].to_vec(), ctx_b, dms)
                            }
                            None => (vec![], 0u8, 0.0),
                        }
                    };
                    if drafts.is_empty() {
                        out2.push(next);
                        let ts = Instant::now();
                        let l = g2.step(next)?;
                        gov.note_step(ts.elapsed().as_secs_f64() * 1e3, None, 0.0);
                        last_pmax = dsx::spec::top_prob(&l) as f32;
                        next = top(&l, 1)[0].0;
                        continue;
                    }
                    let mut toks = vec![next];
                    toks.extend(&drafts);
                    let tv = Instant::now();
                    let lv = g2.verify_spec(&pb2, &toks)?;
                    let vms = tv.elapsed().as_secs_f64() * 1e3;
                    verify_ms += vms;
                    let mut j = 0;
                    while j < drafts.len() && top(&lv[j], 1)[0].0 == drafts[j] {
                        j += 1;
                    }
                    g2.keep(1 + j)?;
                    let mut obs = dsx::spec::verify_gov::PassObs::new(
                        dsx::spec::verify_gov::Src::Sam,
                        drafts.len(),
                        j,
                        draft_ms,
                        vms,
                    );
                    obs.ctx = draft_ctx;
                    gov.note_pass(&obs);
                    out2.push(next);
                    out2.extend(&drafts[..j]);
                    ctxt.extend(&drafts[..j]);
                    if j > 0 {
                        sam.commit(&drafts[..j]);
                    }
                    last_pmax = dsx::spec::top_prob(&lv[j]) as f32;
                    next = top(&lv[j], 1)[0].0;
                    passes += 1;
                    drafted += drafts.len();
                    accepted += j;
                }
                let el2 = t0.elapsed().as_secs_f64();
                out2.truncate(n);
                let same = out.iter().zip(&out2).take_while(|(a, b)| a == b).count();
                println!("spec decode {} tokens in {el2:.2} s ({:.2} tok/s vs {:.2} plain); {passes} verify passes, {accepted}/{drafted} drafts accepted; same as plain decode for the first {same}/{n} tokens; per verify pass {:.1} ms and {:.2} tokens, {:.2} drafts offered",
                    out2.len(), out2.len() as f64 / el2, n as f64 / el, verify_ms / passes.max(1) as f64, (accepted + passes) as f64 / passes.max(1) as f64, drafted as f64 / passes.max(1) as f64);
                let (vf, vb) = dsx::gpumodel::verify_q6k_counts();
                println!("verify-pass Q6 GEMVs of DSX_Q6K_HMMA_MIN_M rows or more, so far: {vf} fused, {vb} fell back to the old kernels");
                return Ok(());
            }
            if bench_verify > 0 {
                // the same tokens again, T at a time: what one speculative verify pass costs next to a decode step
                let mut times = vec![];
                if let Some(p) = gm.prof.as_mut() {
                    p.clear();
                }
                for i in 0..6 {
                    let toks: Vec<u32> = (0..bench_verify).map(|j| out[(i + j) % out.len()]).collect();
                    let t = Instant::now();
                    let lg = gm.verify(&pb, &toks)?;
                    times.push(t.elapsed().as_secs_f64());
                    let _ = lg;
                }
                times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!("verify T={bench_verify}: median {:.1} ms per pass ({:.1} ms per token if all accepted) vs decode {:.1} ms per token",
                    times[3] * 1e3, times[3] * 1e3 / bench_verify as f64, el * 1e3 / n as f64);
                if let Some(p) = &gm.prof {
                    for (k, v) in p {
                        println!("  verify {k:<34} {:.2} ms/pass", v * 1e3 / 6.0);
                    }
                }
            }
            if check_verify > 0 {
                drop(gm);
                let mut g2 = dsx::gpumodel::GpuModel::with_placement(&m, -1, ctx, dsx::gpumodel::Placement { gpu0_gb, aux_gb: gpu1_gb, arena_gb, prefill_chunk: chunk, rank: rank.clone(), batch_decode: false })?;
                let pb2 = g2.pb.take().unwrap();
                for (i, &(a, b)) in bounds.iter().enumerate() {
                    g2.prefill_chunk(&pb2, &ids[a..b], i + 1 == bounds.len())?;
                }
                let lv = g2.verify(&pb2, &out[..check_verify])?;
                for (j, (v, d)) in lv.iter().zip(&dec_logits).enumerate() {
                    let maxd = v.iter().zip(d).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("verify row {j}: top1 {} vs decode {}, max |logit diff| {maxd:.4}", top(v, 1)[0].0, top(d, 1)[0].0);
                }
                return Ok(());
            }
            if check {
                drop(gm);
                let mut g2 = dsx::gpumodel::GpuModel::with_placement(&m, -1, ctx, dsx::gpumodel::Placement { gpu0_gb, aux_gb: gpu1_gb, arena_gb, prefill_chunk: 0, rank: rank.clone(), batch_decode: false })?;
                let mut l2 = vec![];
                for &t in &ids { l2 = g2.step(t)?; }
                let maxd = l2.iter().zip(&logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                let _ = maxd;
                println!("token-by-token next top5 {:?}", top(&l2, 5));
                let mut out2 = vec![];
                for _ in 0..n {
                    let next = top(&l2, 1)[0].0;
                    out2.push(next);
                    l2 = g2.step(next)?;
                }
                let same = out.iter().zip(&out2).take_while(|(a, b)| a == b).count();
                println!("token-by-token generated: {out2:?}\nidentical prefix: {same}/{n}");
            }
        }
        Cmd::RefEval { model, engram, eval, seqs, len, topk, steps, per_pos } => {
            // without teacher files (a plain token set): NLL only, KL and top-1 read 0
            let rd = |f: &str| std::fs::read(eval.join(f));
            let toks: Vec<u32> = rd("heldout.i32")?.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32).collect();
            let teacher = eval.join("teacher_idx.i32").exists();
            let tidx: Vec<i32> = if teacher { rd("teacher_idx.i32")?.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect() } else { vec![0; toks.len() * topk] };
            let tlp: Vec<f32> = if teacher { rd("teacher_lp.f32")?.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect() } else { vec![f32::NEG_INFINITY; toks.len() * topk] };
            let m = load(&model, engram.as_deref())?;
            let (mut nll, mut kl, mut agree, mut cnt) = (0f64, 0f64, 0usize, 0usize);
            let mut rows: Vec<u8> = vec![];
            let t0 = Instant::now();
            for sq in 0..seqs {
                let seq = &toks[sq * len..(sq + 1) * len];
                let mut st = RefState::new(&m);
                for p in 0..steps.min(len - 1) {
                    let l = m.ref_step(&mut st, seq[p])?;
                    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let lse = mx + l.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
                    let lq = |i: usize| l[i] as f64 - lse;
                    let row = sq * (len - 1) + p;
                    let (ti, tl) = (&tidx[row * topk..(row + 1) * topk], &tlp[row * topk..(row + 1) * topk]);
                    let n1 = -lq(seq[p + 1] as usize);
                    let k1 = ti.iter().zip(tl).map(|(&i, &lt)| (lt as f64).exp() * (lt as f64 - lq(i as usize))).sum::<f64>();
                    let am = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
                    let a1 = (teacher && am as i32 == ti[0]) as usize;
                    let k1 = if teacher { k1 } else { 0.0 };
                    rows.extend([n1, k1, a1 as f64].iter().flat_map(|v| v.to_le_bytes()));
                    nll += n1;
                    kl += k1;
                    agree += a1;
                    cnt += 1;
                    if cnt % 32 == 0 {
                        eprintln!("seq {sq} pos {p}: kl {:.4} top1 {:.4} nll {:.4} ({:.1} s/token)", kl / cnt as f64, agree as f64 / cnt as f64, nll / cnt as f64, t0.elapsed().as_secs_f64() / cnt as f64);
                    }
                }
            }
            if let Some(f) = per_pos {
                std::fs::write(f, rows)?;
            }
            println!("{{\"tokens\": {cnt}, \"nll\": {:.6}, \"ppl\": {:.4}, \"kl_top{topk}\": {:.6}, \"top1_agree\": {:.6}, \"s_per_token\": {:.2}}}", nll / cnt as f64, (nll / cnt as f64).exp(), kl / cnt as f64, agree as f64 / cnt as f64, t0.elapsed().as_secs_f64() / cnt as f64);
        }
        #[cfg(feature = "cuda")]
        Cmd::Eval { model, engram, eval, seqs, len, topk, gpu0_gb, gpu1_gb, arena_gb, rank, decode, from, per_pos, watch } => {
            let rd = |f: &str| std::fs::read(eval.join(f));
            let toks: Vec<u32> = rd("heldout.i32")?.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as u32).collect();
            let tidx: Vec<i32> = rd("teacher_idx.i32")?.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
            let tlp: Vec<f32> = rd("teacher_lp.f32")?.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let m = load(&model, engram.as_deref())?;
            let mut gm = dsx::gpumodel::GpuModel::with_placement(&m, -1, len + 64, dsx::gpumodel::Placement { gpu0_gb, aux_gb: gpu1_gb, arena_gb, prefill_chunk: len, rank, batch_decode: false })?;
            let (mut nll, mut kl, mut agree, mut cnt) = (0f64, 0f64, 0usize, 0usize);
            let mut rows: Vec<u8> = vec![];
            let watch: Vec<usize> = match &watch {
                Some(f) => std::fs::read(f)?.chunks(4).map(|b| i32::from_le_bytes(b.try_into().unwrap()) as usize).collect(),
                None => vec![],
            };
            let t0 = Instant::now();
            // --decode: the steps alone (teacher-forced: every arm decodes the same tokens), for speed A/Bs
            let (mut steps, mut t_steps) = (0usize, 0f64);
            for sq in 0..seqs {
                gm.reset();
                let seq = &toks[sq * len..(sq + 1) * len];
                let ts = Instant::now();
                let lg = if decode { seq[..len - 1].iter().map(|&tk| gm.step(tk)).collect::<Result<Vec<_>>>()? } else { gm.eval_logits(seq)? };
                if decode {
                    steps += len - 1;
                    t_steps += ts.elapsed().as_secs_f64();
                }
                for p in from.saturating_sub(1)..len - 1 {
                    let l = &lg[p];
                    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let lse = mx + l.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
                    let lq = |i: usize| l[i] as f64 - lse;
                    let n1 = -lq(seq[p + 1] as usize);
                    let row = sq * (len - 1) + p;
                    let (ti, tl) = (&tidx[row * topk..(row + 1) * topk], &tlp[row * topk..(row + 1) * topk]);
                    let k1 = ti.iter().zip(tl).map(|(&i, &lt)| (lt as f64).exp() * (lt as f64 - lq(i as usize))).sum::<f64>();
                    let am = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
                    let a1 = am as i32 == ti[0];
                    rows.extend([n1, k1, a1 as u8 as f64].iter().flat_map(|v| v.to_le_bytes()));
                    if !watch.is_empty() {
                        rows.extend(watch.iter().map(|&i| lq(i).exp()).sum::<f64>().to_le_bytes());
                    }
                    nll += n1;
                    kl += k1;
                    agree += a1 as usize;
                    cnt += 1;
                }
                eprintln!("seq {sq}: running ppl {:.3} kl {:.4} top1 {:.4} ({:.0} s)", (nll / cnt as f64).exp(), kl / cnt as f64, agree as f64 / cnt as f64, t0.elapsed().as_secs_f64());
            }
            if let Some(f) = per_pos {
                std::fs::write(f, rows)?;
            }
            if decode {
                println!("teacher-forced decode {steps} steps in {t_steps:.2} s ({:.2} tok/s)", steps as f64 / t_steps);
                if let Some(p) = &gm.prof {
                    for (k, v) in p {
                        println!("  {k:<28} {:.2} ms/token", v * 1e3 / steps as f64);
                    }
                }
            }
            println!("{{\"tokens\": {cnt}, \"nll\": {:.6}, \"ppl\": {:.4}, \"kl_top{topk}\": {:.6}, \"top1_agree\": {:.6}}}", nll / cnt as f64, (nll / cnt as f64).exp(), kl / cnt as f64, agree as f64 / cnt as f64);
        }
        #[cfg(feature = "cuda")]
        Cmd::VisionCheck { vision, image, out } => {
            let g = dsx::gpu::Gpu::new(0)?;
            let mut k = std::collections::HashMap::new();
            for &n in dsx::gpumodel::KERNELS {
                k.insert(n, g.kernel(n)?);
            }
            let t0 = Instant::now();
            let vw = dsx::gpumodel::VisionWeights::load(&vision)?;
            eprintln!("vision weights in {:.1} s", t0.elapsed().as_secs_f64());
            let im = dsx_core::vision::load(&std::fs::read(&image)?, 0)?;
            for pass in 0..2 {
                let t = Instant::now();
                let rows = dsx::gpumodel::encode_image(&g, &k, &vw, &im)?;
                eprintln!("pass {pass}: {}x{} patches -> {} tokens in {:.0} ms", im.n_vit_h, im.n_vit_w, im.len(), t.elapsed().as_secs_f64() * 1e3);
                if pass == 1 {
                    std::fs::write(&out, rows.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
                }
            }
        }
        Cmd::VisionExtract { checkpoint, out } => {
            let idx: serde_json::Value = serde_json::from_slice(&std::fs::read(checkpoint.join("model.safetensors.index.json"))?)?;
            let mut names: Vec<String> = idx["weight_map"].as_object().unwrap().keys()
                .filter(|k| k.starts_with("vision.") || k.starts_with("aligner.") || k.starts_with("image_")).cloned().collect();
            names.sort();
            anyhow::ensure!(!names.is_empty(), "no vision tensors in {}", checkpoint.display());
            let want: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
            let st = dsx::safetensors::SafeTensors::open(&checkpoint, &want)?;
            let (mut hdr, mut off) = (serde_json::Map::new(), 0usize);
            for n in &names {
                let t = st.get(n)?;
                let len = t.end - t.start;
                hdr.insert(n.clone(), serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + len]}));
                off += len;
            }
            hdr.insert("__metadata__".into(), serde_json::json!({"format": "pt", "source": "deepseek-ai/DeepSeek-V4.1-Flash-1017"}));
            let mut h = serde_json::to_vec(&serde_json::Value::Object(hdr))?;
            while h.len() % 8 != 0 {
                h.push(b' ');
            }
            use std::io::Write;
            let mut w = std::io::BufWriter::new(std::fs::File::create(&out)?);
            w.write_all(&(h.len() as u64).to_le_bytes())?;
            w.write_all(&h)?;
            for n in &names {
                w.write_all(st.bytes(st.get(n)?))?;
            }
            w.flush()?;
            println!("{}: {} tensors, {:.2} GB", out.display(), names.len(), off as f64 / 1e9);
        }
        Cmd::Merge { input, out } => {
            dsx::gguf::merge(&input, &out)?;
            let (a, b) = (dsx::gguf::Gguf::open(&input)?, dsx::gguf::Gguf::open(&out)?);
            anyhow::ensure!(a.order == b.order, "tensor order differs");
            for k in &a.order {
                let (x, y) = (&a.tensors[k], &b.tensors[k]);
                anyhow::ensure!(x.dims == y.dims && x.ty == y.ty && a.bytes(x) == b.bytes(y), "tensor {k} differs");
            }
            // shards after the first carry general.alignment even when shard 1 has none (default 32)
            let same = |k: &String, v| k.starts_with("split.") || b.kv.get(k) == Some(v) || (k == "general.alignment" && !b.kv.contains_key(k));
            anyhow::ensure!(a.kv.iter().all(|(k, v)| same(k, v)), "metadata differs");
            anyhow::ensure!(!b.kv.keys().any(|k| k.starts_with("split.")), "split keys left");
            println!("{}: {} tensors and all metadata match {}", out.display(), b.order.len(), input.display());
        }
        Cmd::Split { input, prefix, shards, name, expert_rot_from, add, tokenizer_json } => {
            let mut arrays = vec![];
            if let Some(q) = &expert_rot_from {
                let nl = dsx::gguf::Gguf::open(&input)?.u64("deepseek41.num_hidden_layers")? as usize;
                let rot: Vec<u32> = (0..nl)
                    .map(|l| -> Result<u32> {
                        let j: serde_json::Value = serde_json::from_slice(&std::fs::read(q.join(format!("L{l:02}.json")))?)?;
                        Ok(j["rot"].as_u64().unwrap_or(0) as u32)
                    })
                    .collect::<Result<_>>()?;
                println!("dsx.expert_rot: {} of {nl} layers rotated", rot.iter().filter(|&&r| r != 0).count());
                arrays.push(("dsx.expert_rot".to_string(), rot));
            }
            let mut strs = vec![];
            if let Some(f) = &tokenizer_json {
                let s = std::fs::read_to_string(f)?;
                s.parse::<tokenizers::Tokenizer>().map_err(|e| anyhow::anyhow!("{}: {e}", f.display()))?;
                strs.push(("dsx.tokenizer_json".to_string(), s));
            }
            let paths = dsx::gguf::split(&input, &prefix, shards, name.as_deref(), &arrays, &strs, add.as_deref())?;
            let (a, b) = (dsx::gguf::Gguf::open(&input)?, dsx::gguf::Gguf::open(&paths[0])?);
            let xa = add.as_deref().map(dsx::gguf::Gguf::open).transpose()?;
            let na = a.order.len() + xa.as_ref().map_or(0, |x| x.order.len());
            anyhow::ensure!(na == b.order.len(), "tensor count {na} vs {}", b.order.len());
            for src in std::iter::once(&a).chain(xa.as_ref()) {
                for k in &src.order {
                    let (x, y) = (&src.tensors[k], b.get(k)?);
                    anyhow::ensure!(x.dims == y.dims && x.ty == y.ty && src.bytes(x) == b.bytes(y), "tensor {k} differs");
                }
            }
            let kv_same = a.kv.iter().all(|(k, v)| b.kv.get(k) == Some(v) || (name.is_some() && k == "general.name") || arrays.iter().any(|(n, _)| n == k) || strs.iter().any(|(n, _)| n == k));
            anyhow::ensure!(kv_same, "metadata differs");
            for (k, v) in &strs {
                anyhow::ensure!(b.kv.get(k).and_then(|x| x.as_str()) == Some(v.as_str()), "{k} not stored");
            }
            println!("{na} tensors and {} metadata keys match", a.kv.len());
        }
        Cmd::Render { input } => {
            use deepseek_recipe::request::{ConversionOptions, ProtocolRequest};
            use deepseek_recipe_encoding::PromptEncoding;
            let enc = deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding::new();
            for line in std::fs::read_to_string(&input)?.lines().filter(|l| !l.trim().is_empty()) {
                let r: serde_json::Value = serde_json::from_str(line)?;
                let s = |k: &str| r.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
                let req = serde_json::json!({"model": "deepseek-v4.1-flash", "reasoning_effort": s("effort"),
                    "messages": [{"role": "system", "content": s("system")}, {"role": "user", "content": s("user")}]});
                let req: deepseek_recipe::openai::ChatCompletionRequest = serde_json::from_value(req)?;
                let conv = req.convert(ConversionOptions::default()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
                let prompt = enc.render_conversation(&conv.conversation).prompt;
                anyhow::ensure!(prompt.ends_with("<think>"), "prompt does not open a reasoning block: {:?}", &prompt[prompt.len().saturating_sub(80)..]);
                let text = format!("{prompt}{}</think>{}<｜end▁of▁sentence｜>", s("reasoning"), s("answer"));
                println!("{}", serde_json::json!({"text": text, "id": s("id")}));
            }
        }
        #[cfg(feature = "cuda")]
        Cmd::Score { model, engram, tokenizer, request, continuation, gpu0_gb, gpu1_gb, arena_gb, rank, prefill_check } => {
            use deepseek_recipe::request::{ConversionOptions, ProtocolRequest};
            use deepseek_recipe_encoding::PromptEncoding;
            let tok = tokenizers::Tokenizer::from_file(&tokenizer).map_err(|e| anyhow::anyhow!("{e}"))?;
            let req: deepseek_recipe::openai::ChatCompletionRequest = serde_json::from_slice(&std::fs::read(&request)?)?;
            let conv = req.convert(ConversionOptions::default()).map_err(|e| anyhow::anyhow!("{e:?}"))?;
            let prompt = deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding::new().render_conversation(&conv.conversation).prompt;
            eprintln!("thinking={} effort={:?}; prompt tail: {:?}", conv.conversation.thinking_mode, conv.conversation.reasoning_effort, &prompt[prompt.len().saturating_sub(300)..]);
            let enc = |t: &str| tok.encode(t, false).map(|e| e.get_ids().to_vec()).map_err(|e| anyhow::anyhow!("{e}"));
            let mut ids = enc(&prompt)?;
            let np = ids.len();
            ids.extend(enc(&std::fs::read_to_string(&continuation)?)?);
            let end_think = tok.token_to_id("</think>").unwrap_or(u32::MAX) as usize;
            eprintln!("{np} prompt + {} continuation tokens; </think> = {end_think}", ids.len() - np);
            let m = load(&model, engram.as_deref())?;
            let chunk = prefill_check.max(4096);
            let mut gm = dsx::gpumodel::GpuModel::with_placement(&m, -1, ids.len() + 64, dsx::gpumodel::Placement { gpu0_gb, aux_gb: gpu1_gb, arena_gb, prefill_chunk: chunk, rank, batch_decode: false })?;
            let lsm = |l: &[f32]| {
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = mx + l.iter().map(|&v| (v as f64 - mx).exp()).sum::<f64>().ln();
                lse
            };
            let mut pre: Vec<f64> = vec![];
            if prefill_check > 0 {
                let n = prefill_check.min(ids.len());
                let lg = gm.eval_logits(&ids[..n])?;
                pre = (0..n - 1).map(|p| lg[p][ids[p + 1] as usize] as f64 - lsm(&lg[p])).collect();
                gm.reset();
            }
            println!("pos\ttarget\tlp\trank\ttop1\tlp_top1\tentropy\tlp_endthink\tlp_prefill");
            let t0 = Instant::now();
            for p in 0..ids.len() - 1 {
                let l = gm.step(ids[p])?;
                if p + 1 < np {
                    continue;
                }
                let lse = lsm(&l);
                let tgt = ids[p + 1] as usize;
                let lt = l[tgt];
                let rank = l.iter().filter(|&&v| v > lt).count();
                let (am, av) = l.iter().enumerate().fold((0usize, f32::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a });
                let ent: f64 = l.iter().map(|&v| { let lp = v as f64 - lse; if lp > -30.0 { -lp.exp() * lp } else { 0.0 } }).sum();
                let le = if end_think < l.len() { l[end_think] as f64 - lse } else { f64::NAN };
                let lpp = pre.get(p).copied().unwrap_or(f64::NAN);
                println!("{}\t{tgt}\t{:.4}\t{rank}\t{am}\t{:.4}\t{ent:.4}\t{le:.3}\t{lpp:.4}", p + 1 - np, lt as f64 - lse, av as f64 - lse);
                if (p + 1 - np) % 1000 == 0 {
                    eprintln!("{} / {} ({:.0} s)", p + 1 - np, ids.len() - np, t0.elapsed().as_secs_f64());
                }
            }
        }
        #[cfg(feature = "cuda")]
        Cmd::Cmp { model, engram, ids, ctx, no_ref, n, gpu0_gb, gpu1_gb, arena_gb } => {
            let m = load(&model, engram.as_deref())?;
            let mut gm = dsx::gpumodel::GpuModel::with_placement(&m, -1, ctx, dsx::gpumodel::Placement { gpu0_gb, aux_gb: gpu1_gb, arena_gb, prefill_chunk: 0, rank: None, batch_decode: false })?;
            let t_all = Instant::now();
            let mut st = RefState::new(&m);
            let mut toks = ids.clone();
            let mut i = 0;
            while i < toks.len() {
                let tok = toks[i];
                let t = Instant::now();
                let gl = gm.step(tok)?;
                let tg = t.elapsed().as_secs_f32();
                let gt = top(&gl, 5);
                if no_ref {
                    println!("[{i}] tok {tok}: gpu top5 {gt:?} ({tg:.3} s)");
                } else {
                    let t = Instant::now();
                    let rl = m.ref_step(&mut st, tok)?;
                    let tr = t.elapsed().as_secs_f32();
                    let rt = top(&rl, 5);
                    let maxd = gl.iter().zip(&rl).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("[{i}] tok {tok}: gpu {:?} ref {:?} max|dlogit| {maxd:.4} (gpu {tg:.3} s, ref {tr:.2} s)", &gt[..3], &rt[..3]);
                }
                if i + 1 == toks.len() && toks.len() < ids.len() + n {
                    toks.push(gt[0].0);
                }
                i += 1;
            }
            println!("ids: {toks:?}");
            let el = t_all.elapsed().as_secs_f64();
            if let Some(p) = &gm.prof {
                for (k, v) in p {
                    println!("  {k:<10} {:.1} ms/token", v * 1e3 / toks.len() as f64);
                }
            }
            println!("{} tokens in {el:.1} s ({:.2} tok/s); CPU experts {:.1} s; routed evals main GPU/aux GPUs/CPU {:?}", toks.len(), toks.len() as f64 / el, gm.t_experts, gm.n_routed);
        }
    }
    Ok(())
}

/// What each GPU has left to allocate, in CUDA's count (`nvidia-smi`'s total is ~500 MiB per card larger than what a `cuMemAlloc`
/// can take). A diagnostic: failing to read it is reported, not fatal.
#[cfg(feature = "cuda")]
fn report_free_vram(gm: &dsx::gpumodel::GpuModel<'_>, when: &str) {
    match gm.vram_free() {
        Ok(gpus) => {
            for (ordinal, free, total) in gpus {
                let (line, low) = dsx::gpumodel::free_line(ordinal, free, total);
                eprintln!("bench-batch: {when}: {line}{}", if low { " (WARNING)" } else { "" });
            }
        }
        Err(e) => eprintln!("bench-batch: {when}: cannot read the free memory: {e:#}"),
    }
}

#[cfg(feature = "cuda")]
fn bench_gemv(iters: usize) -> Result<()> {
    use dsx::gpu::{Arg, Gpu};
    let n = Gpu::count()?;
    let mut out = vec![];
    // (label, rows, cols, tokens): attention output / q-sized, a large dense layer, the vocabulary head
    let shapes: [(&str, usize, usize, usize); 5] = [("attn 5120x8192", 5120, 8192, 1), ("attn 8192x5120", 8192, 5120, 1), ("dense 16384x5120", 16384, 5120, 1), ("head 129280x5120", 129280, 5120, 1), ("head t5", 129280, 5120, 5)];
    for ord in 0..n {
        for nofma in [false, true] {
            if nofma && !dsx::gpu::has_nofma() {
                continue;
            }
            let g = Gpu::new_with(ord, nofma)?;
            let mut res = serde_json::Map::new();
            res.insert("gpu".into(), ord.into());
            res.insert("name".into(), g.name.clone().into());
            res.insert("nofma".into(), nofma.into());
            for &(label, rows, cols, t) in &shapes {
                let w = g.alloc(rows * cols)?;
                g.memset(w.ptr, rows * cols)?;
                // f16 scales 2^-8 (bits 0x1c00), activations 0
                let sc: Vec<u16> = vec![0x1c00; rows * cols / 32];
                let s = g.upload(&sc)?;
                let x = g.alloc_zeroed(t * cols * 4)?;
                let y = g.alloc_zeroed(t * rows * 4)?;
                let (kn, per) = if t > 1 { ("gemv_q8r4", 16u32) } else { ("gemv_q8r", 4u32) };
                let k = g.kernel(kn)?;
                let run = |m: usize| -> Result<f64> {
                    g.sync()?;
                    let t0 = Instant::now();
                    for _ in 0..m {
                        g.launch(k, ((rows as u32).div_ceil(per), 1, 1), 128, 0, &[Arg::P(w.ptr), Arg::P(x.ptr), Arg::P(y.ptr), Arg::I(rows as i32), Arg::I(cols as i32), Arg::I(t as i32), Arg::I(cols as i32), Arg::I(rows as i32), Arg::P(s.ptr)])?;
                    }
                    g.sync()?;
                    Ok(t0.elapsed().as_secs_f64() / m as f64)
                };
                run(5)?;
                let sec = run(iters)?;
                let gbs = (rows * cols + rows * cols / 16) as f64 / sec / 1e9;
                eprintln!("GPU{ord} {}{}: {label}: {:.1} us, {gbs:.0} GB/s", g.name, if nofma { " (no FMA)" } else { "" }, sec * 1e6);
                res.insert(label.into(), serde_json::json!({"us": sec * 1e6, "gbs": gbs}));
            }
            if !nofma {
                let bytes = 1usize << 30;
                let a = g.alloc(bytes)?;
                let b = g.alloc(bytes)?;
                g.dtod(b.ptr, a.ptr, bytes)?;
                g.sync()?;
                let t0 = Instant::now();
                for _ in 0..10 {
                    g.dtod(b.ptr, a.ptr, bytes)?;
                }
                g.sync()?;
                let gbs = 2.0 * bytes as f64 * 10.0 / t0.elapsed().as_secs_f64() / 1e9;
                eprintln!("GPU{ord} {}: device copy {gbs:.0} GB/s (read + write)", g.name);
                res.insert("copy_gbs".into(), gbs.into());
            }
            out.push(serde_json::Value::Object(res));
        }
    }
    println!("gemv-json {}", serde_json::Value::Array(out));
    Ok(())
}
