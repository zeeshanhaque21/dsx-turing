use anyhow::{Context, Result};
use clap::Parser;
use dsx::fitq2_engine::{Fitq2Model, State};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser)]
struct Args {
    /// Dump mode: --model DIR --tokenizer FILE --prompts p1,p2,... --out FILE
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    /// Comma-separated text prompt files
    #[arg(long)]
    prompts: Option<String>,
    /// Max tokens per prompt (total fed)
    #[arg(long, default_value_t = 48)]
    max_tok: usize,
    /// Number of trailing positions per prompt to score (predict next token)
    #[arg(long, default_value_t = 24)]
    score_n: usize,
    #[arg(long, default_value_t = 36)]
    threads: usize,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Score mode: --ref FILE --cand FILE [--label NAME]
    #[arg(long)]
    ref_file: Option<PathBuf>,
    #[arg(long)]
    cand_file: Option<PathBuf>,
    #[arg(long, default_value = "cand")]
    label: String,
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let mut m = f32::NEG_INFINITY;
    for &v in logits {
        if v > m { m = v; }
    }
    let mut s = 0.0f64;
    for &v in logits {
        s += ((v - m) as f64).exp();
    }
    let lse = m as f64 + s.ln();
    logits.iter().map(|&v| (v as f64 - lse) as f32).collect()
}

fn score_pair(ref_p: &PathBuf, cand_p: &PathBuf, label: &str) -> Result<()> {
    let mut rf = File::open(ref_p)?;
    let mut cf = File::open(cand_p)?;
    let mut hdr = [0u8; 8];
    rf.read_exact(&mut hdr)?;
    let n_r = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let v_r = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    cf.read_exact(&mut hdr)?;
    let n_c = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let v_c = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    anyhow::ensure!(n_r == n_c && v_r == v_c, "shape mismatch ref=({n_r},{v_r}) cand=({n_c},{v_c})");

    let mut rbuf = vec![0u8; v_r * 4];
    let mut cbuf = vec![0u8; v_r * 4];
    let mut tgt_b = [0u8; 4];

    let mut top1 = 0usize;
    let mut top5 = 0usize;
    let mut fwd_kl = 0.0f64;
    let mut rev_kl = 0.0f64;
    let mut hc_tot = 0usize;
    let mut hc_flip = 0usize;
    let mut r_nll = 0.0f64;
    let mut c_nll = 0.0f64;

    for _ in 0..n_r {
        rf.read_exact(&mut tgt_b)?;
        let tgt = u32::from_le_bytes(tgt_b) as usize;
        cf.read_exact(&mut tgt_b)?;
        rf.read_exact(&mut rbuf)?;
        cf.read_exact(&mut cbuf)?;

        let rlog: Vec<f32> = rbuf.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let clog: Vec<f32> = cbuf.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let rlp = log_softmax(&rlog);
        let clp = log_softmax(&clog);

        let mut r_top: Vec<(usize, f32)> = rlp.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        r_top.select_nth_unstable_by(5, |a, b| b.1.partial_cmp(&a.1).unwrap());
        let r_best = r_top[..6].iter().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap().0;
        let r_pmax = (rlp[r_best] as f64).exp();

        // Top-1 and Top-5 of cand against ref top-1
        let c_best = clp.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        if c_best == r_best { top1 += 1; }

        let mut c_top5: Vec<(usize, f32)> = clp.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        c_top5.select_nth_unstable_by(5, |a, b| b.1.partial_cmp(&a.1).unwrap());
        if c_top5[..5].iter().any(|&(i, _)| i == r_best) { top5 += 1; }

        if r_pmax >= 0.90 {
            hc_tot += 1;
            if c_best != r_best { hc_flip += 1; }
        }

        let mut fkl_t = 0.0f64;
        let mut rkl_t = 0.0f64;
        for i in 0..v_r {
            let pr = (rlp[i] as f64).exp();
            let pc = (clp[i] as f64).exp();
            if pr > 0.0 { fkl_t += pr * (rlp[i] as f64 - clp[i] as f64); }
            if pc > 0.0 { rkl_t += pc * (clp[i] as f64 - rlp[i] as f64); }
        }
        fwd_kl += fkl_t;
        rev_kl += rkl_t;
        r_nll -= rlp[tgt] as f64;
        c_nll -= clp[tgt] as f64;
    }

    let nf = n_r as f64;
    let r_ppl = (r_nll / nf).exp();
    let c_ppl = (c_nll / nf).exp();
    println!(
        "{label:14} | n={n_r:3} | top1={:6.2}% | top5={:6.2}% | fwd_KL={:.5} | rev_KL={:.5} | hc_flip={hc_flip}/{hc_tot} | PPL {r_ppl:.3}->{c_ppl:.3} ({:+.2}%)",
        100.0 * top1 as f64 / nf,
        100.0 * top5 as f64 / nf,
        fwd_kl / nf,
        rev_kl / nf,
        100.0 * (c_ppl - r_ppl) / r_ppl,
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let (Some(rf), Some(cf)) = (&args.ref_file, &args.cand_file) {
        return score_pair(rf, cf, &args.label);
    }
    let model_dir = args.model.context("--model required")?;
    let tok_p = args.tokenizer.context("--tokenizer required")?;
    let prompts_s = args.prompts.context("--prompts required")?;
    let out_p = args.out.context("--out required")?;

    let t0 = Instant::now();
    let tok = Tokenizer::from_file(&tok_p).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let mut seqs: Vec<Vec<u32>> = Vec::new();
    for path in prompts_s.split(',') {
        let txt = std::fs::read_to_string(path.trim()).with_context(|| format!("read {path}"))?;
        let enc = tok.encode(txt.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
        let ids: Vec<u32> = enc.get_ids().iter().copied().take(args.max_tok).collect();
        anyhow::ensure!(ids.len() >= 4, "prompt {path} too short: {}", ids.len());
        println!("prompt {path}: {} tokens (scoring last {})", ids.len(), args.score_n.min(ids.len() - 1));
        seqs.push(ids);
    }
    let total_scored: usize = seqs.iter().map(|s| args.score_n.min(s.len() - 1)).sum();

    eprintln!("Loading {} (threads={})...", model_dir.display(), args.threads);
    let m = Fitq2Model::load(&model_dir, &tok_p, args.threads)?;
    let vocab = m.cfg.vocab;
    eprintln!("Loaded in {:.1}s (vocab={vocab}). Dumping {total_scored} scored positions...", t0.elapsed().as_secs_f64());

    let mut w = BufWriter::new(File::create(&out_p)?);
    w.write_all(&(total_scored as u32).to_le_bytes())?;
    w.write_all(&(vocab as u32).to_le_bytes())?;

    let t_eval = Instant::now();
    let mut done = 0usize;
    for (si, ids) in seqs.iter().enumerate() {
        let mut st = State::new(&m);
        let start_score = ids.len() - 1 - args.score_n.min(ids.len() - 1);
        for (pos, &id) in ids[..ids.len() - 1].iter().enumerate() {
            let logits = m.step(&mut st, id)?;
            if pos >= start_score {
                let tgt = ids[pos + 1];
                w.write_all(&tgt.to_le_bytes())?;
                for &v in &logits {
                    w.write_all(&v.to_le_bytes())?;
                }
                done += 1;
                if done % 8 == 0 || done == total_scored {
                    eprintln!("  [{done}/{total_scored}] seq={si} pos={pos} elapsed={:.1}s", t_eval.elapsed().as_secs_f64());
                }
            }
        }
    }
    w.flush()?;
    eprintln!("DONE -> {} ({:.1}s total)", out_p.display(), t0.elapsed().as_secs_f64());
    Ok(())
}
