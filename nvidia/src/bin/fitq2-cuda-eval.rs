use anyhow::{Context, Result};
use clap::Parser;
use dsx::fitq2_cuda::{CudaState, Fitq2CudaModel};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: Option<PathBuf>,
    #[arg(long)]
    tokenizer: Option<PathBuf>,
    #[arg(long)]
    tier_file: Option<PathBuf>,
    /// Comma-separated entries `path:max_tok:score_n`
    #[arg(long)]
    specs: Option<String>,
    #[arg(long, default_value_t = 36)]
    threads: usize,
    #[arg(long, default_value_t = 1200)]
    vram_reserve_mb: usize,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Score mode
    #[arg(long)]
    ref_file: Option<PathBuf>,
    #[arg(long)]
    cand_file: Option<PathBuf>,
    #[arg(long, default_value = "cand")]
    label: String,
    #[arg(long)]
    names: Option<String>,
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

fn score_pair(ref_p: &PathBuf, cand_p: &PathBuf, label: &str, names: Option<&str>) -> Result<()> {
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

    // Optional per-domain breakdown `name:count,...`
    let mut doms: Vec<(String, usize)> = Vec::new();
    if let Some(ns) = names {
        for part in ns.split(',') {
            let (nm, cnt) = part.split_once(':').context("names format name:count")?;
            doms.push((nm.to_string(), cnt.parse()?));
        }
    }
    let mut d_idx = 0usize;
    let mut d_seen = 0usize;
    let mut d_t1 = 0usize;
    let mut d_t5 = 0usize;
    let mut d_fkl = 0.0f64;
    let mut d_rnll = 0.0f64;
    let mut d_cnll = 0.0f64;
    let mut d_hc_t = 0usize;
    let mut d_hc_f = 0usize;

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
        let r_best = rlp.iter().enumerate().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap().0;
        let r_pmax = (rlp[r_best] as f64).exp();
        let c_best = clp.iter().enumerate().max_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap().0;
        let hit1 = c_best == r_best;
        if hit1 { top1 += 1; d_t1 += 1; }
        let mut c_top5: Vec<(usize, f32)> = clp.iter().enumerate().map(|(i, &v)| (i, v)).collect();
        c_top5.select_nth_unstable_by(5, |a, b| b.1.partial_cmp(&a.1).unwrap());
        let hit5 = c_top5[..5].iter().any(|&(i, _)| i == r_best);
        if hit5 { top5 += 1; d_t5 += 1; }
        if r_pmax >= 0.90 {
            hc_tot += 1; d_hc_t += 1;
            if !hit1 { hc_flip += 1; d_hc_f += 1; }
        }
        let mut fkl_t = 0.0f64;
        let mut rkl_t = 0.0f64;
        for i in 0..v_r {
            let pr = (rlp[i] as f64).exp();
            let pc = (clp[i] as f64).exp();
            if pr > 0.0 { fkl_t += pr * (rlp[i] as f64 - clp[i] as f64); }
            if pc > 0.0 { rkl_t += pc * (clp[i] as f64 - rlp[i] as f64); }
        }
        fwd_kl += fkl_t; d_fkl += fkl_t;
        rev_kl += rkl_t;
        let rn = -(rlp[tgt] as f64);
        let cn = -(clp[tgt] as f64);
        r_nll += rn; d_rnll += rn;
        c_nll += cn; d_cnll += cn;

        d_seen += 1;
        if d_idx < doms.len() && d_seen == doms[d_idx].1 {
            let df = d_seen as f64;
            println!(
                "  [{label:12}] {:14} n={d_seen:3} | t1={:6.2}% t5={:6.2}% | KL={:.4} | hc={d_hc_f}/{d_hc_t} | PPL {:.2}->{:.2}",
                doms[d_idx].0, 100.0 * d_t1 as f64 / df, 100.0 * d_t5 as f64 / df,
                d_fkl / df, (d_rnll / df).exp(), (d_cnll / df).exp()
            );
            d_idx += 1; d_seen = 0; d_t1 = 0; d_t5 = 0; d_fkl = 0.0; d_rnll = 0.0; d_cnll = 0.0; d_hc_t = 0; d_hc_f = 0;
        }
    }

    let nf = n_r as f64;
    let r_ppl = (r_nll / nf).exp();
    let c_ppl = (c_nll / nf).exp();
    println!(
        "{label:14} | n={n_r:3} | top1={:6.2}% | top5={:6.2}% | fwd_KL={:.5} | rev_KL={:.5} | hc_flip={hc_flip}/{hc_tot} | PPL {r_ppl:.3}->{c_ppl:.3} ({:+.2}%)",
        100.0 * top1 as f64 / nf, 100.0 * top5 as f64 / nf,
        fwd_kl / nf, rev_kl / nf, 100.0 * (c_ppl - r_ppl) / r_ppl,
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let (Some(rf), Some(cf)) = (&args.ref_file, &args.cand_file) {
        return score_pair(rf, cf, &args.label, args.names.as_deref());
    }
    let model_dir = args.model.context("--model required")?;
    let tok_p = args.tokenizer.context("--tokenizer required")?;
    let specs_s = args.specs.context("--specs required")?;
    let out_p = args.out.context("--out required")?;

    let t0 = Instant::now();
    let tok = Tokenizer::from_file(&tok_p).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    let mut seqs: Vec<(String, Vec<u32>, usize)> = Vec::new();
    let mut max_ctx = 64usize;
    for item in specs_s.split(',') {
        let mut it = item.split(':');
        let path = it.next().context("spec path")?.trim();
        let max_tok: usize = it.next().context("spec max_tok")?.parse()?;
        let score_n: usize = it.next().context("spec score_n")?.parse()?;
        let txt = std::fs::read_to_string(path).with_context(|| format!("read {path}"))?;
        let enc = tok.encode(txt.as_str(), false).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
        let ids: Vec<u32> = enc.get_ids().iter().copied().take(max_tok).collect();
        let eff_score = score_n.min(ids.len() - 1);
        max_ctx = max_ctx.max(ids.len() + 16);
        eprintln!("spec {path}: {} tokens (prefill {}, score last {eff_score})", ids.len(), ids.len() - 1 - eff_score);
        seqs.push((path.to_string(), ids, eff_score));
    }
    let total_scored: usize = seqs.iter().map(|s| s.2).sum();

    eprintln!("Loading GPU+CPU hybrid {} (threads={}, reserve={} MiB)...", model_dir.display(), args.threads, args.vram_reserve_mb);
    let m = Fitq2CudaModel::load_with_tier(&model_dir, &tok_p, args.threads, args.vram_reserve_mb, args.tier_file.as_deref())?;
    let vocab = m.cfg.vocab;
    eprintln!("Loaded in {:.1}s (vocab={vocab}). Dumping {total_scored} scored positions...", t0.elapsed().as_secs_f64());

    // Built-in 1-second Gate 1 sanity check before dumping!
    {
        let g1_enc = tok.encode("The capital of France is", false).map_err(|e| anyhow::anyhow!("g1 encode: {e}"))?;
        let g1_ids: Vec<u32> = g1_enc.get_ids().to_vec();
        let mut gst = CudaState::new(&m, g1_ids.len() + 16)?;
        let (g1_logs, _) = m.prefill_one_pass(std::slice::from_mut(&mut gst), &g1_ids, 256)?;
        let gl = &g1_logs[0];
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        let mut best_id = 0usize;
        for (i, &v) in gl.iter().enumerate() {
            anyhow::ensure!(v.is_finite(), "Gate 1 produced non-finite logit at {i}: {v}");
            if v < mn { mn = v; }
            if v > mx { mx = v; best_id = i; }
        }
        let best_tok = tok.decode(&[best_id as u32], false).unwrap_or_default();
        eprintln!("GATE 1 SANITY: min={mn:.3} max={mx:.3} top1={best_id} ({best_tok:?})");
        anyhow::ensure!(mx - mn > 1.0, "Gate 1 FAILED: flat/zero logits (min={mn}, max={mx})!");
    }

    let mut w = BufWriter::new(File::create(&out_p)?);
    w.write_all(&(total_scored as u32).to_le_bytes())?;
    w.write_all(&(vocab as u32).to_le_bytes())?;

    let t_eval = Instant::now();
    let mut done = 0usize;
    for (si, (_path, ids, eff_score)) in seqs.iter().enumerate() {
        let mut st = CudaState::new(&m, ids.len() + 16)?;
        let start_score = ids.len() - 1 - eff_score;
        // 1-pass streaming GPU Tensor-Core prefill (handles arbitrary length + CPU experts cleanly!)
        if start_score > 0 {
            let _ = m.prefill_one_pass(std::slice::from_mut(&mut st), &ids[..start_score], 256)?;
        }
        eprintln!("  [seq={si}] prefilled {start_score} tok in {:.1}s; scoring {eff_score} tok...", t_eval.elapsed().as_secs_f64());
        // Score trailing positions (m=1 exact logits on GPU 1 lm_head)
        for pos in start_score..ids.len() - 1 {
            let logits = m.forward_batch(&mut [&mut st], &ids[pos..pos + 1], true, true)?
                .context("expected logits")?;
            let tgt = ids[pos + 1];
            w.write_all(&tgt.to_le_bytes())?;
            for &v in &logits {
                w.write_all(&v.to_le_bytes())?;
            }
            done += 1;
        }
        eprintln!("  [seq={si}] DONE ({done}/{total_scored}) elapsed={:.1}s", t_eval.elapsed().as_secs_f64());
    }
    w.flush()?;
    eprintln!("DONE -> {} ({:.1}s total)", out_p.display(), t0.elapsed().as_secs_f64());
    Ok(())
}
