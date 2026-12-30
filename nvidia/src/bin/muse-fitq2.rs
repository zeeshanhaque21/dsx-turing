//! Muse-Glimmer-1.5-30B-FITQ2-3.8bpw runner + OpenAI-compatible HTTP server
//! for sm_75 (RTX 2080 Ti), built on the dsx FITQ2 kernels.

use anyhow::{Context, Result, bail};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use clap::{Parser, Subcommand};
use dsx::muse_chat::{
    ChannelDelta, ChatMsg, MuseGlimmerOutputParser, MuseTokenizer, OutputChannel, ReasoningEffort,
    Rng, TokenStream, render_muse_chat, sample_logits, utc_date_ymd,
};
use dsx::muse_gpu::MuseModel;
use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context as TaskContext, Poll};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tokio_stream::Stream;

#[derive(Parser, Debug)]
#[command(name = "muse-fitq2", about = "Muse-Glimmer-1.5-30B-FITQ2 on RTX 2080 Ti (sm_75)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Generate text from a prompt (chat template or raw completion)
    Generate {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long)]
        prompt: String,
        /// chat | raw
        #[arg(long, default_value = "chat")]
        mode: String,
        /// none | low | medium | high | xhigh
        #[arg(long, default_value = "none")]
        reasoning_effort: String,
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,
        /// <= 0 means greedy
        #[arg(long, default_value_t = 0.0)]
        temperature: f32,
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,
        #[arg(long, default_value_t = 64)]
        top_k: usize,
        #[arg(long, default_value_t = 8)]
        chunk_size: usize,
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        show_prompt: bool,
        #[arg(long)]
        show_tokens: bool,
        #[arg(long)]
        show_topk: bool,
    },
    /// Check one packed projection on GPU against a CPU dequantized reference
    Selftest {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
    },
    /// Serve OpenAI-compatible HTTP endpoints (/health, /v1/models,
    /// /v1/chat/completions, /v1/completions)
    Serve {
        #[arg(long)]
        model_dir: PathBuf,
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        #[arg(long, default_value_t = 8096)]
        port: u16,
        #[arg(long, default_value_t = 32768)]
        ctx: usize,
        #[arg(long, default_value_t = 0)]
        gpu: i32,
        #[arg(long, default_value = "muse-glimmer-1.5-30b-fitq2")]
        model_id: String,
        /// none | low | medium | high | xhigh
        #[arg(long, default_value = "none")]
        default_reasoning_effort: String,
        #[arg(long, default_value_t = 2048)]
        default_max_tokens: usize,
        #[arg(long, default_value_t = 8)]
        chunk_size: usize,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Generate {
            model_dir,
            prompt,
            mode,
            reasoning_effort,
            max_tokens,
            temperature,
            top_p,
            top_k,
            chunk_size,
            ctx,
            gpu,
            seed,
            show_prompt,
            show_tokens,
            show_topk,
        } => cmd_generate(
            &model_dir,
            &prompt,
            &mode,
            &reasoning_effort,
            max_tokens,
            temperature,
            top_p,
            top_k,
            chunk_size,
            ctx,
            gpu,
            seed,
            show_prompt,
            show_tokens,
            show_topk,
        ),
        Cmd::Selftest { model_dir, ctx, gpu } => cmd_selftest(&model_dir, ctx, gpu),
        Cmd::Serve {
            model_dir,
            host,
            port,
            ctx,
            gpu,
            model_id,
            default_reasoning_effort,
            default_max_tokens,
            chunk_size,
        } => {
            let effort = ReasoningEffort::parse(&default_reasoning_effort)
                .with_context(|| format!("bad --default-reasoning-effort {default_reasoning_effort:?}"))?;
            let rt = tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?;
            rt.block_on(cmd_serve(ServeOpts {
                model_dir,
                host,
                port,
                ctx,
                gpu,
                model_id,
                default_effort: effort,
                default_max_tokens,
                chunk_size,
            }))
        }
    }
}

fn cmd_generate(
    model_dir: &Path,
    prompt: &str,
    mode: &str,
    effort_s: &str,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    chunk_size: usize,
    ctx: usize,
    gpu: i32,
    seed: u64,
    show_prompt: bool,
    show_tokens: bool,
    show_topk: bool,
) -> Result<()> {
    let tok = MuseTokenizer::from_file(&model_dir.join("tokenizer.json"))?;
    let effort = ReasoningEffort::parse(effort_s)
        .with_context(|| format!("bad --reasoning-effort {effort_s:?}"))?;
    let (prompt_tokens, thinking) = match mode {
        "chat" => {
            let msgs = vec![ChatMsg {
                role: "user".to_string(),
                content: prompt.to_string(),
                reasoning_content: None,
            }];
            let rendered = render_muse_chat(&msgs, effort, true, &utc_date_ymd())?;
            if show_prompt {
                eprintln!("--- prompt ---\n{rendered}\n--- end prompt ---");
            }
            (tok.encode(&rendered)?, effort.is_enabled())
        }
        "raw" => {
            if show_prompt {
                eprintln!("--- raw prompt ---\n{prompt}\n--- end raw prompt ---");
            }
            (tok.encode_raw(prompt)?, false)
        }
        other => bail!("--mode must be chat or raw, got {other:?}"),
    };
    if show_tokens {
        eprintln!("prompt tokens ({}): {:?}", prompt_tokens.len(), prompt_tokens);
        if let Ok(decoded) = tok.decode_ids(&prompt_tokens) {
            eprintln!("prompt detok: {decoded:?}");
        }
    }
    let mut model = MuseModel::load(model_dir, ctx, gpu)?;
    if prompt_tokens.len() >= model.max_ctx {
        bail!(
            "prompt is {} tokens; max context is {}",
            prompt_tokens.len(),
            model.max_ctx
        );
    }
    let max_new = max_tokens.min(model.max_ctx - prompt_tokens.len());
    let logits = model.prefill(&prompt_tokens, chunk_size)?;
    if show_topk {
        let mut idx: Vec<usize> = (0..logits.len()).collect();
        idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
        let mut parts = Vec::new();
        for &i in idx.iter().take(8) {
            let lit = tok.token_literal(i as u32).unwrap_or_default();
            parts.push(format!("{i}:{:?}={:.4}", lit, logits[i]));
        }
        eprintln!("top logits: {}", parts.join("  "));
    }
    let mut logits = logits;
    let mut rng = Rng::new(seed);
    let mut stream = TokenStream::new();
    let mut parser = MuseGlimmerOutputParser::new(thinking);
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut completion = 0usize;
    let mut finish_reason = "length";
    let mut raw_out = String::new();
    if max_new == 0 {
        finish_reason = "length";
    }
    for step in 0..max_new {
        let token = sample_logits(&logits, temperature, top_p, top_k, &mut rng);
        completion += 1;
        if show_tokens {
            let lit = tok.token_literal(token).unwrap_or_default();
            eprintln!("tok[{step}]={token} {lit:?}");
        }
        let is_stop = token == 200001 || token == 200008 || model.eos_ids().contains(&token);
        let piece = if is_stop && token != 200008 {
            stream.finish()
        } else {
            stream.push(&tok, token)
        };
        raw_out.push_str(&piece);
        let mut deltas: Vec<ChannelDelta> = parser.feed(&piece);
        let mut done_gen = false;
        if is_stop {
            finish_reason = "stop";
            done_gen = true;
        } else if parser.is_done() {
            finish_reason = "stop";
            done_gen = true;
        } else if step + 1 == max_new {
            finish_reason = "length";
            done_gen = true;
        }
        if done_gen {
            let tail = stream.finish();
            if !tail.is_empty() {
                raw_out.push_str(&tail);
                deltas.extend(parser.feed(&tail));
            }
            deltas.extend(parser.finish());
        }
        for d in deltas {
            match d.channel {
                OutputChannel::Reasoning => reasoning.push_str(&d.text),
                OutputChannel::Content => content.push_str(&d.text),
            }
        }
        if done_gen {
            break;
        }
        logits = model.decode_token(token)?;
    }
    if !raw_out.is_empty() {
        eprintln!("--- raw generated ({completion} tokens, finish={finish_reason}) ---");
        eprintln!("{raw_out}");
        eprintln!("--- end raw generated ---");
    }
    println!("reasoning:\n{reasoning}");
    println!("content:\n{content}");
    eprintln!(
        "prompt_tokens={} completion_tokens={} finish_reason={}",
        prompt_tokens.len(),
        completion,
        finish_reason
    );
    Ok(())
}

fn cmd_selftest(model_dir: &Path, ctx: usize, gpu: i32) -> Result<()> {
    let model = MuseModel::load(model_dir, ctx, gpu)?;
    model.selftest_projection(model_dir)?;
    model.selftest_attention()
}

// ---------------------------------------------------------------------------
// server
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct GenParams {
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seed: u64,
    thinking: bool,
    chunk_size: usize,
}

#[derive(Debug)]
enum EngineEvent {
    Delta {
        channel: OutputChannel,
        text: String,
    },
    Done {
        prompt_tokens: usize,
        completion_tokens: usize,
        finish_reason: String,
    },
    Error(String),
}

struct EngineJob {
    prompt_tokens: Vec<u32>,
    params: GenParams,
    reply: mpsc::UnboundedSender<EngineEvent>,
}

fn emit_deltas(reply: &mpsc::UnboundedSender<EngineEvent>, deltas: Vec<ChannelDelta>) -> bool {
    for d in deltas {
        if reply
            .send(EngineEvent::Delta {
                channel: d.channel,
                text: d.text,
            })
            .is_err()
        {
            return false;
        }
    }
    true
}

fn run_job(model: &mut MuseModel, tok: &Arc<MuseTokenizer>, job: EngineJob) {
    let reply = job.reply.clone();
    if let Err(e) = run_job_inner(model, tok, job) {
        let _ = reply.send(EngineEvent::Error(format!("{e:#}")));
    }
}

fn run_job_inner(
    model: &mut MuseModel,
    tok: &Arc<MuseTokenizer>,
    job: EngineJob,
) -> Result<()> {
    let prompt = &job.prompt_tokens;
    if prompt.len() >= model.max_ctx {
        bail!(
            "prompt is {} tokens; max context is {} tokens",
            prompt.len(),
            model.max_ctx
        );
    }
    let room = model.max_ctx - prompt.len();
    let max_new = job.params.max_tokens.min(room);
    let mut logits = model.prefill(prompt, job.params.chunk_size)?;
    if max_new == 0 {
        let _ = job.reply.send(EngineEvent::Done {
            prompt_tokens: prompt.len(),
            completion_tokens: 0,
            finish_reason: "length".to_string(),
        });
        return Ok(());
    }
    let mut rng = Rng::new(job.params.seed);
    let mut stream = TokenStream::new();
    let mut parser = MuseGlimmerOutputParser::new(job.params.thinking);
    let mut completion = 0usize;
    let mut finish_reason = "length".to_string();
    for step in 0..max_new {
        let token = sample_logits(
            &logits,
            job.params.temperature,
            job.params.top_p,
            job.params.top_k,
            &mut rng,
        );
        completion += 1;
        let is_stop = token == 200001 || token == 200008 || model.eos_ids().contains(&token);
        let piece = if is_stop && token != 200008 {
            stream.finish()
        } else {
            stream.push(tok, token)
        };
        let mut deltas = parser.feed(&piece);
        let mut done_gen = false;
        if is_stop {
            finish_reason = "stop".to_string();
            done_gen = true;
        } else if parser.is_done() {
            finish_reason = "stop".to_string();
            done_gen = true;
        } else if step + 1 == max_new {
            finish_reason = "length".to_string();
            done_gen = true;
        }
        if done_gen {
            let tail = stream.finish();
            if !tail.is_empty() {
                deltas.extend(parser.feed(&tail));
            }
            deltas.extend(parser.finish());
        }
        if !emit_deltas(&job.reply, deltas) {
            return Ok(());
        }
        if done_gen {
            break;
        }
        logits = model.decode_token(token)?;
    }
    let _ = job.reply.send(EngineEvent::Done {
        prompt_tokens: prompt.len(),
        completion_tokens: completion,
        finish_reason,
    });
    Ok(())
}

#[derive(Clone)]
struct AppState {
    model_id: String,
    tokenizer: Arc<MuseTokenizer>,
    job_tx: mpsc::UnboundedSender<EngineJob>,
    ctx: usize,
    created: u64,
    default_max_tokens: usize,
    default_effort: ReasoningEffort,
    default_chunk_size: usize,
    next_id: Arc<AtomicU64>,
}

struct ServeOpts {
    model_dir: PathBuf,
    host: String,
    port: u16,
    ctx: usize,
    gpu: i32,
    model_id: String,
    default_effort: ReasoningEffort,
    default_max_tokens: usize,
    chunk_size: usize,
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn request_id(prefix: &str, counter: &AtomicU64) -> String {
    let n = counter.fetch_add(1, Ordering::Relaxed);
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    format!("{prefix}{ms:x}{n:x}")
}

async fn cmd_serve(opts: ServeOpts) -> Result<()> {
    let tokenizer = Arc::new(MuseTokenizer::from_file(
        &opts.model_dir.join("tokenizer.json"),
    )?);
    let (job_tx, mut job_rx) = mpsc::unbounded_channel::<EngineJob>();
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel::<Result<(), String>>();
    let model_dir = opts.model_dir.clone();
    let ctx = opts.ctx;
    let gpu = opts.gpu;
    let tok_engine = tokenizer.clone();
    std::thread::Builder::new()
        .name("muse-engine".to_string())
        .spawn(move || {
            match MuseModel::load(&model_dir, ctx, gpu) {
                Ok(mut model) => {
                    let _ = ready_tx.send(Ok(()));
                    while let Some(job) = job_rx.blocking_recv() {
                        run_job(&mut model, &tok_engine, job);
                    }
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(format!("{e:#}")));
                }
            }
        })
        .context("spawn engine thread")?;
    match ready_rx.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => bail!("model load failed: {e}"),
        Err(e) => bail!("engine thread exited before ready: {e}"),
    }
    let addr = format!("{}:{}", opts.host, opts.port);
    let state = Arc::new(AppState {
        model_id: opts.model_id.clone(),
        tokenizer,
        job_tx,
        ctx: opts.ctx,
        created: unix_now(),
        default_max_tokens: opts.default_max_tokens,
        default_effort: opts.default_effort,
        default_chunk_size: opts.chunk_size,
        next_id: Arc::new(AtomicU64::new(1)),
    });
    let app = Router::new()
        .route("/health", get(health_handler))
        .route("/v1/models", get(models_handler))
        .route("/v1/chat/completions", post(chat_completions_handler))
        .route("/v1/completions", post(completions_handler))
        .with_state(state);
    let listener = tokio::net::TcpListener::bind(&addr)
        .await
        .with_context(|| format!("bind {addr}"))?;
    eprintln!("muse-fitq2: listening on http://{addr} (model={})", opts.model_id);
    axum::serve(listener, app).await.context("axum serve")?;
    Ok(())
}

fn err_json(status: StatusCode, msg: impl Into<String>) -> Response {
    let body = json!({
        "error": {
            "message": msg.into(),
            "type": if status.is_client_error() { "invalid_request_error" } else { "server_error" },
            "param": null,
            "code": null
        }
    });
    (status, Json(body)).into_response()
}

async fn health_handler(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({
        "status": "ok",
        "model": st.model_id,
        "context_length": st.ctx,
        "loaded": true
    }))
    .into_response()
}

async fn models_handler(State(st): State<Arc<AppState>>) -> Response {
    Json(json!({
        "object": "list",
        "data": [{
            "id": st.model_id,
            "object": "model",
            "created": st.created,
            "owned_by": "local",
            "max_model_len": st.ctx
        }]
    }))
    .into_response()
}

fn msg_content_string(m: &Value) -> Result<String, String> {
    match m.get("content") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                let ty = p.get("type").and_then(Value::as_str).unwrap_or("text");
                match ty {
                    "text" | "input_text" | "output_text" => {
                        if let Some(s) = p.get("text").and_then(Value::as_str) {
                            out.push_str(s);
                        }
                    }
                    "image_url" | "image" | "input_image" | "video" | "video_url" => {
                        return Err("vision inputs are not supported by this sm_75 text-only Muse server".to_string());
                    }
                    other => {
                        return Err(format!("unsupported content part type {other:?}"));
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err("message content must be a string or array of parts".to_string()),
    }
}

fn parse_effort(body: &Value, default_effort: ReasoningEffort) -> Result<ReasoningEffort, String> {
    let ctk = body.get("chat_template_kwargs");
    let get_effort_str = || -> Option<String> {
        for v in [
            body.get("reasoning_effort"),
            ctk.and_then(|k| k.get("reasoning_effort")),
        ] {
            if let Some(s) = v.and_then(Value::as_str) {
                let t = s.trim();
                if !t.is_empty() && !t.eq_ignore_ascii_case("auto") {
                    return Some(t.to_string());
                }
            }
        }
        None
    };
    let enable_thinking = || -> Option<bool> {
        for v in [
            body.get("enable_thinking"),
            ctk.and_then(|k| k.get("enable_thinking")),
        ] {
            if let Some(b) = v.and_then(Value::as_bool) {
                return Some(b);
            }
        }
        None
    };
    if let Some(s) = get_effort_str() {
        if let Some(e) = ReasoningEffort::parse(&s) {
            return Ok(e);
        }
        return Err(format!(
            "invalid reasoning_effort {s:?} (expected none, low, medium, high, xhigh)"
        ));
    }
    if let Some(false) = enable_thinking() {
        return Ok(ReasoningEffort::None);
    }
    if let Some(true) = enable_thinking() {
        return Ok(if default_effort.is_enabled() {
            default_effort
        } else {
            ReasoningEffort::High
        });
    }
    Ok(default_effort)
}

fn parse_chat_messages(body: &Value) -> Result<Vec<ChatMsg>, String> {
    let arr = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| "messages must be a non-empty array".to_string())?;
    if arr.is_empty() {
        return Err("messages must be a non-empty array".to_string());
    }
    let mut out = Vec::with_capacity(arr.len());
    for m in arr {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| "message.role must be a string".to_string())?
            .to_string();
        let content = msg_content_string(m)?;
        let reasoning_content = m
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(|s| s.to_string());
        out.push(ChatMsg {
            role,
            content,
            reasoning_content,
        });
    }
    Ok(out)
}

fn parse_sampling(
    body: &Value,
    st: &AppState,
    prompt_len: usize,
    thinking: bool,
    raw_seed_counter: &AtomicU64,
) -> Result<GenParams, String> {
    let room = st.ctx.saturating_sub(prompt_len);
    let max_tokens_req = body
        .get("max_completion_tokens")
        .and_then(Value::as_u64)
        .or_else(|| body.get("max_tokens").and_then(Value::as_u64))
        .map(|v| v as usize)
        .unwrap_or(st.default_max_tokens);
    let max_tokens = max_tokens_req.min(room);
    let temperature = match body.get("temperature") {
        Some(Value::Null) | None => 1.0f32,
        Some(v) => v
            .as_f64()
            .ok_or_else(|| "temperature must be a number".to_string())? as f32,
    };
    if !temperature.is_finite() || temperature < 0.0 {
        return Err("temperature must be >= 0".to_string());
    }
    let top_p = match body.get("top_p") {
        Some(Value::Null) | None => 0.95f32,
        Some(v) => v
            .as_f64()
            .ok_or_else(|| "top_p must be a number".to_string())? as f32,
    };
    if !(top_p > 0.0 && top_p <= 1.0) {
        return Err("top_p must be in (0, 1]".to_string());
    }
    let top_k = match body.get("top_k") {
        Some(Value::Null) | None => 64usize,
        Some(v) => v
            .as_u64()
            .ok_or_else(|| "top_k must be a non-negative integer".to_string())? as usize,
    };
    let seed = match body.get("seed") {
        Some(Value::Null) | None => {
            let n = raw_seed_counter.fetch_add(1, Ordering::Relaxed);
            let t = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            t ^ n.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        }
        Some(v) => v.as_u64().ok_or_else(|| "seed must be an integer".to_string())?,
    };
    Ok(GenParams {
        max_tokens,
        temperature,
        top_p,
        top_k,
        seed,
        thinking,
        chunk_size: st.default_chunk_size,
    })
}

fn is_stream_requested(body: &Value) -> bool {
    body.get("stream").and_then(Value::as_bool).unwrap_or(false)
}

fn wants_usage(body: &Value) -> bool {
    body.get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

struct RxStream {
    rx: mpsc::UnboundedReceiver<Result<String, std::io::Error>>,
}

impl Stream for RxStream {
    type Item = Result<String, std::io::Error>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

fn sse_response(rx: mpsc::UnboundedReceiver<Result<String, std::io::Error>>) -> Response {
    let mut res = Response::new(Body::from_stream(RxStream { rx }));
    let h = res.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    res
}

async fn chat_completions_handler(State(st): State<Arc<AppState>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let msgs = match parse_chat_messages(&v) {
        Ok(m) => m,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let effort = match parse_effort(&v, st.default_effort) {
        Ok(e) => e,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let thinking = effort.is_enabled();
    let rendered = match render_muse_chat(&msgs, effort, true, &utc_date_ymd()) {
        Ok(r) => r,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    let prompt_tokens = match st.tokenizer.encode(&rendered) {
        Ok(t) => t,
        Err(e) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    };
    if prompt_tokens.len() >= st.ctx {
        return err_json(
            StatusCode::BAD_REQUEST,
            format!(
                "prompt is {} tokens; this server's context window is {} tokens",
                prompt_tokens.len(),
                st.ctx
            ),
        );
    }
    let prompt_len = prompt_tokens.len();
    let params = match parse_sampling(&v, &st, prompt_len, thinking, &st.next_id) {
        Ok(p) => p,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let stream = is_stream_requested(&v);
    let include_usage = wants_usage(&v);
    let id = request_id("chatcmpl-", &st.next_id);
    let model = v
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&st.model_id)
        .to_string();
    let (reply_tx, mut reply_rx) = mpsc::unbounded_channel::<EngineEvent>();
    let job = EngineJob {
        prompt_tokens,
        params,
        reply: reply_tx,
    };
    if st.job_tx.send(job).is_err() {
        return err_json(StatusCode::SERVICE_UNAVAILABLE, "engine is not running");
    }
    let created = unix_now();
    if !stream {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = prompt_len;
        let mut completion_tokens = 0usize;
        loop {
            match reply_rx.recv().await {
                Some(EngineEvent::Delta { channel, text }) => match channel {
                    OutputChannel::Reasoning => reasoning.push_str(&text),
                    OutputChannel::Content => content.push_str(&text),
                },
                Some(EngineEvent::Done {
                    prompt_tokens: p,
                    completion_tokens: c,
                    finish_reason: f,
                }) => {
                    prompt_tokens = p;
                    completion_tokens = c;
                    finish_reason = f;
                    break;
                }
                Some(EngineEvent::Error(e)) => {
                    return err_json(StatusCode::INTERNAL_SERVER_ERROR, e);
                }
                None => {
                    return err_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "engine closed the response channel",
                    );
                }
            }
        }
        let mut message = json!({
            "role": "assistant",
            "content": content,
        });
        if thinking || !reasoning.is_empty() {
            message["reasoning_content"] = json!(reasoning);
        }
        let resp = json!({
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        });
        return Json(resp).into_response();
    }

    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<String, std::io::Error>>();
    let first = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "content": ""},
            "finish_reason": null
        }]
    });
    let _ = sse_tx.send(Ok(format!("data: {first}\n\n")));
    let id2 = id.clone();
    let model2 = model.clone();
    tokio::spawn(async move {
        loop {
            let ev = match tokio::time::timeout(Duration::from_secs(15), reply_rx.recv()).await {
                Ok(ev) => ev,
                Err(_) => {
                    if sse_tx.send(Ok(": keep-alive\n\n".to_string())).is_err() {
                        break;
                    }
                    continue;
                }
            };
            match ev {
                Some(EngineEvent::Delta { channel, text }) => {
                    let delta = match channel {
                        OutputChannel::Reasoning => json!({"reasoning_content": text}),
                        OutputChannel::Content => json!({"content": text}),
                    };
                    let chunk = json!({
                        "id": id2,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model2,
                        "choices": [{
                            "index": 0,
                            "delta": delta,
                            "finish_reason": null
                        }]
                    });
                    if sse_tx.send(Ok(format!("data: {chunk}\n\n"))).is_err() {
                        break;
                    }
                }
                Some(EngineEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    finish_reason,
                }) => {
                    let mut chunk = json!({
                        "id": id2,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model2,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason
                        }]
                    });
                    if include_usage {
                        chunk["usage"] = json!({
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens
                        });
                    }
                    let _ = sse_tx.send(Ok(format!("data: {chunk}\n\n")));
                    let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string()));
                    break;
                }
                Some(EngineEvent::Error(e)) => {
                    let chunk = json!({"error": {"message": e, "type": "server_error"}});
                    let _ = sse_tx.send(Ok(format!("data: {chunk}\n\n")));
                    let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string()));
                    break;
                }
                None => break,
            }
        }
    });
    sse_response(sse_rx)
}

async fn completions_handler(State(st): State<Arc<AppState>>, body: String) -> Response {
    let v: Value = match serde_json::from_str(&body) {
        Ok(v) => v,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")),
    };
    let prompt_tokens = match v.get("prompt") {
        Some(Value::String(s)) => match st.tokenizer.encode_raw(s) {
            Ok(t) => t,
            Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("{e:#}")),
        },
        Some(Value::Array(arr)) => {
            if let Some(nums) = arr.iter().map(|x| x.as_u64()).collect::<Option<Vec<u64>>>() {
                nums.into_iter().map(|x| x as u32).collect()
            } else if let Some(s) = arr.first().and_then(Value::as_str) {
                match st.tokenizer.encode_raw(s) {
                    Ok(t) => t,
                    Err(e) => return err_json(StatusCode::BAD_REQUEST, format!("{e:#}")),
                }
            } else {
                return err_json(
                    StatusCode::BAD_REQUEST,
                    "prompt array must be token ids or strings",
                );
            }
        }
        _ => return err_json(StatusCode::BAD_REQUEST, "prompt is required"),
    };
    if prompt_tokens.len() >= st.ctx {
        return err_json(
            StatusCode::BAD_REQUEST,
            format!(
                "prompt is {} tokens; this server's context window is {} tokens",
                prompt_tokens.len(),
                st.ctx
            ),
        );
    }
    let prompt_len = prompt_tokens.len();
    let params = match parse_sampling(&v, &st, prompt_len, false, &st.next_id) {
        Ok(p) => p,
        Err(e) => return err_json(StatusCode::BAD_REQUEST, e),
    };
    let stream = is_stream_requested(&v);
    let include_usage = wants_usage(&v);
    let id = request_id("cmpl-", &st.next_id);
    let model = v
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or(&st.model_id)
        .to_string();
    let (reply_tx, mut reply_rx) = mpsc::unbounded_channel::<EngineEvent>();
    let job = EngineJob {
        prompt_tokens,
        params,
        reply: reply_tx,
    };
    if st.job_tx.send(job).is_err() {
        return err_json(StatusCode::SERVICE_UNAVAILABLE, "engine is not running");
    }
    let created = unix_now();
    if !stream {
        let mut text = String::new();
        let mut finish_reason = "stop".to_string();
        let mut prompt_tokens = prompt_len;
        let mut completion_tokens = 0usize;
        loop {
            match reply_rx.recv().await {
                Some(EngineEvent::Delta { channel, text: t }) => {
                    if channel == OutputChannel::Content {
                        text.push_str(&t);
                    }
                }
                Some(EngineEvent::Done {
                    prompt_tokens: p,
                    completion_tokens: c,
                    finish_reason: f,
                }) => {
                    prompt_tokens = p;
                    completion_tokens = c;
                    finish_reason = f;
                    break;
                }
                Some(EngineEvent::Error(e)) => {
                    return err_json(StatusCode::INTERNAL_SERVER_ERROR, e);
                }
                None => {
                    return err_json(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "engine closed the response channel",
                    );
                }
            }
        }
        let resp = json!({
            "id": id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{
                "text": text,
                "index": 0,
                "finish_reason": finish_reason
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens
            }
        });
        return Json(resp).into_response();
    }
    let (sse_tx, sse_rx) = mpsc::unbounded_channel::<Result<String, std::io::Error>>();
    let id2 = id.clone();
    let model2 = model.clone();
    tokio::spawn(async move {
        loop {
            let ev = match tokio::time::timeout(Duration::from_secs(15), reply_rx.recv()).await {
                Ok(ev) => ev,
                Err(_) => {
                    if sse_tx.send(Ok(": keep-alive\n\n".to_string())).is_err() {
                        break;
                    }
                    continue;
                }
            };
            match ev {
                Some(EngineEvent::Delta { channel, text }) => {
                    if channel != OutputChannel::Content {
                        continue;
                    }
                    let chunk = json!({
                        "id": id2,
                        "object": "text_completion",
                        "created": created,
                        "model": model2,
                        "choices": [{
                            "text": text,
                            "index": 0,
                            "finish_reason": null
                        }]
                    });
                    if sse_tx.send(Ok(format!("data: {chunk}\n\n"))).is_err() {
                        break;
                    }
                }
                Some(EngineEvent::Done {
                    prompt_tokens,
                    completion_tokens,
                    finish_reason,
                }) => {
                    let mut chunk = json!({
                        "id": id2,
                        "object": "text_completion",
                        "created": created,
                        "model": model2,
                        "choices": [{
                            "text": "",
                            "index": 0,
                            "finish_reason": finish_reason
                        }]
                    });
                    if include_usage {
                        chunk["usage"] = json!({
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": completion_tokens,
                            "total_tokens": prompt_tokens + completion_tokens
                        });
                    }
                    let _ = sse_tx.send(Ok(format!("data: {chunk}\n\n")));
                    let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string()));
                    break;
                }
                Some(EngineEvent::Error(e)) => {
                    let chunk = json!({"error": {"message": e, "type": "server_error"}});
                    let _ = sse_tx.send(Ok(format!("data: {chunk}\n\n")));
                    let _ = sse_tx.send(Ok("data: [DONE]\n\n".to_string()));
                    break;
                }
                None => break,
            }
        }
    });
    sse_response(sse_rx)
}
