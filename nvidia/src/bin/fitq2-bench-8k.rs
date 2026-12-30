use anyhow::{Context, Result};
use clap::Parser;
use dsx::fitq2_cuda::{bench_concurrent, bench_concurrent_swap, Fitq2CudaModel};
use dsx::fitq2_dfly2::{generate_dfly2_batch_cuda, Fitq2DFly2};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    tokenizer: PathBuf,
    #[arg(long)]
    tier_file: Option<PathBuf>,
    #[arg(long, default_value = "model")]
    label: String,
    #[arg(long, default_value_t = 8192)]
    prompt_len: usize,
    #[arg(long, default_value_t = 128)]
    decode_tokens: usize,
    #[arg(long, default_value_t = 256)]
    chunk: usize,
    #[arg(long, default_value_t = 36)]
    threads: usize,
    #[arg(long, default_value_t = 1800)]
    vram_reserve_mb: usize,
    /// Comma-separated batches, e.g. "1,2,4"
    #[arg(long, default_value = "1,2,4")]
    batches: String,
    /// Comma-separated `name:raw_path:tail_type`
    #[arg(long)]
    domains: String,
    /// Optional DFly2-B6 drafter dir for B=1 speculative decoding
    #[arg(long)]
    dfly2: Option<PathBuf>,
    #[arg(long, default_value_t = 1)]
    dfly2_slots: usize,
    #[arg(long, default_value_t = false)]
    dfly2_copy_gate: bool,
    /// Skip base bench_concurrent loop when true (only run DFly2)
    #[arg(long, default_value_t = false)]
    dfly2_only: bool,
    /// When both base and --dfly2 run, assert exact greedy parity per stream
    #[arg(long, default_value_t = false)]
    verify_parity: bool,
}

fn build_exact_prompt(tok: &Tokenizer, raw_path: &str, tail_type: &str, target_len: usize) -> Result<Vec<u32>> {
    let tail = match tail_type {
        "prose" => "\n\n---\nBased on the technical documentation above, write a concise architectural summary explaining the core design decisions, memory layout trade-offs, and quantization constraints:\n\nIn summary,",
        "code" => "\n\n// Continue implementing the next helper function cleanly in Rust, preserving the exact error-handling style and types used above:\nfn ",
        "structured" => "\n]\n\nNow output ONLY a valid JSON object summarizing the quantization telemetry above with fields `total_analyzed`, `dominant_codes`, `risk_layers`, and `recommendations`:\n```json\n{\n  \"total_analyzed\": ",
        _ => "",
    };
    let tail_ids: Vec<u32> = tok.encode(tail, false)
        .map_err(|e| anyhow::anyhow!("tail encode: {e}"))?
        .get_ids()
        .to_vec();
    let raw = std::fs::read_to_string(raw_path).with_context(|| format!("read {raw_path}"))?;
    let body_ids: Vec<u32> = tok.encode(raw.as_str(), false)
        .map_err(|e| anyhow::anyhow!("body encode: {e}"))?
        .get_ids()
        .to_vec();
    anyhow::ensure!(
        body_ids.len() + tail_ids.len() >= target_len,
        "{raw_path} only tokenized to {} + {} < {target_len} tokens",
        body_ids.len(),
        tail_ids.len()
    );
    let body_take = target_len - tail_ids.len();
    let mut ids = Vec::with_capacity(target_len);
    ids.extend_from_slice(&body_ids[..body_take]);
    ids.extend_from_slice(&tail_ids);
    anyhow::ensure!(ids.len() == target_len, "expected {target_len}, got {}", ids.len());
    Ok(ids)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let tok = Tokenizer::from_file(&args.tokenizer).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let batches: Vec<usize> = args.batches.split(',').map(|s| s.trim().parse()).collect::<std::result::Result<_, _>>()?;
    let mut doms: Vec<(String, Vec<u32>)> = Vec::new();
    for item in args.domains.split(',') {
        let parts: Vec<&str> = item.split(':').collect();
        anyhow::ensure!(parts.len() == 3, "domain format name:path:tail");
        let ids = build_exact_prompt(&tok, parts[1], parts[2], args.prompt_len)?;
        eprintln!("Prepared domain {:12}: exact {} tokens", parts[0], ids.len());
        doms.push((parts[0].to_string(), ids));
    }

    let t0 = Instant::now();
    eprintln!(
        "Loading [{}] from {} (threads={}, reserve={} MiB)...",
        args.label, args.model.display(), args.threads, args.vram_reserve_mb
    );
    let extra_g1 = if let Some(dir) = args.dfly2.as_deref() {
        Fitq2DFly2::estimate_bytes(dir, args.dfly2_slots)?
    } else { 0 };
    let mut m = Fitq2CudaModel::load_with_options(
        &args.model,
        &args.tokenizer,
        args.threads,
        args.vram_reserve_mb,
        extra_g1,
        args.tier_file.as_deref(),
    )?;
    let mut df = match args.dfly2.as_deref() {
        Some(dir) => Some(Fitq2DFly2::load(&m, dir, args.dfly2_slots)?),
        None => None,
    };
    eprintln!("Loaded [{}] in {:.1}s | {}", args.label, t0.elapsed().as_secs_f64(), m.vram_summary()?);

    // Quick 1-second Gate 1 sanity check
    {
        let g1_ids: Vec<u32> = tok.encode("The capital of France is", false)
            .map_err(|e| anyhow::anyhow!("{e}"))?.get_ids().to_vec();
        let (_, _, outs, _) = bench_concurrent(&m, &g1_ids, 1, 8, args.chunk)?;
        let g1_txt = tok.decode(&outs[0], true).unwrap_or_default();
        eprintln!("[{}] GATE 1 (8 tok): {:?}", args.label, g1_txt);
    }

    println!(
        "RESULT_HEADER | model | domain | B | prompt_tok | decode_tok | prefill_s | prefill_tok_s | decode_s | dec_tok_s_total | dec_tok_s_per_user | gpu_hit_pct"
    );
    for (dname, pids) in &doms {
        if !args.dfly2_only {
        for &b in &batches {
            let (pref_ms, dec_ms, outs, st) = bench_concurrent_swap(&mut m, pids, b, args.decode_tokens, args.chunk)?;
            let pref_s = pref_ms / 1000.0;
            let dec_s = dec_ms / 1000.0;
            let total_pref_tok = (b * pids.len()) as f64;
            let total_dec_tok = (b * args.decode_tokens) as f64;
            let pref_tps = total_pref_tok / pref_s.max(1e-9);
            let dec_tps_tot = total_dec_tok / dec_s.max(1e-9);
            let dec_tps_usr = (args.decode_tokens as f64) / dec_s.max(1e-9);
            let tot_hits = (st.gpu_expert_hits + st.cpu_expert_hits).max(1) as f64;
            let gpu_pct = 100.0 * st.gpu_expert_hits as f64 / tot_hits;
            println!(
                "RESULT | {:10} | {:10} | B={} | {:5} | {:4} | {:6.2}s | {:8.1} tok/s | {:6.2}s | {:7.2} tok/s | {:6.2} tok/s/u | {:5.1}%",
                args.label, dname, b, pids.len(), args.decode_tokens,
                pref_s, pref_tps, dec_s, dec_tps_tot, dec_tps_usr, gpu_pct
            );
            if b == 1 {
                let snippet: Vec<u32> = outs[0].iter().copied().take(32).collect();
                let txt = tok.decode(&snippet, true).unwrap_or_default().replace('\n', "\\n");
                println!("SAMPLE | {:10} | {:10} | B=1 | {:?}", args.label, dname, txt);
            }
        }
        }
        if let Some(ref mut d) = df {
            for &b in &batches {
                let ss = generate_dfly2_batch_cuda(&mut m, d, pids, b, args.decode_tokens, args.dfly2_copy_gate)?;
                let pref_s = ss.prefill_ms / 1000.0;
                let dec_s = ss.decode_ms / 1000.0;
                let total_pref_tok = (b * pids.len()) as f64;
                let total_dec_tok = (b * args.decode_tokens) as f64;
                let pref_tps = total_pref_tok / pref_s.max(1e-9);
                let dec_tps_tot = total_dec_tok / dec_s.max(1e-9);
                let dec_tps_usr = (args.decode_tokens as f64) / dec_s.max(1e-9);
                let acc_pct = if ss.drafted > 0 { 100.0 * ss.accepted as f64 / ss.drafted as f64 } else { 0.0 };
                let tau = (args.decode_tokens as f64) / ss.steps.max(1) as f64;
                println!(
                    "DFLY2  | {:10} | {:10} | B={} | {:5} | {:4} | {:6.2}s | {:8.1} tok/s | {:6.2}s | {:7.2} tok/s | {:6.2} tok/s/u | tau={:.2} acc={:.1}% (d={:.1}ms v={:.1}ms)",
                    args.label, dname, b, pids.len(), args.decode_tokens,
                    pref_s, pref_tps, dec_s, dec_tps_tot, dec_tps_usr, tau, acc_pct, ss.draft_ms, ss.verify_ms
                );
                if args.verify_parity {
                    let (_, _, base_outs, _) = bench_concurrent(&m, pids, b, args.decode_tokens, args.chunk)?;
                    for si in 0..b {
                        let m_n = base_outs[si].iter().zip(&ss.tokens[si]).take_while(|(a, b)| a == b).count();
                        if m_n == args.decode_tokens {
                            println!("PARITY | {:10} | {:10} | B={} s={} | {}/{} PASS", args.label, dname, b, si, m_n, args.decode_tokens);
                        } else {
                            let bt: Vec<u32> = base_outs[si].iter().copied().take(8).collect();
                            let dt: Vec<u32> = ss.tokens[si].iter().copied().take(8).collect();
                            println!("PARITY | {:10} | {:10} | B={} s={} | {}/{} MISMATCH base={bt:?} dfly={dt:?}", args.label, dname, b, si, m_n, args.decode_tokens);
                        }
                    }
                }
                if b == 1 {
                    let snippet: Vec<u32> = ss.tokens[0].iter().copied().take(32).collect();
                    let txt = tok.decode(&snippet, true).unwrap_or_default().replace('\n', "\\n");
                    println!("DFLY2S | {:10} | {:10} | B=1 | {:?}", args.label, dname, txt);
                }
            }
        }
    }
    Ok(())
}
