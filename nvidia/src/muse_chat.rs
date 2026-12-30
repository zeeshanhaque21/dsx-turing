//! Muse-Glimmer 1.5 chat template, output-channel parser and tokenizer stream
//! decoding (text-only; tool calls / vision are intentionally out of scope for
//! the sm_75 FITQ2 text server).

use anyhow::{Result, bail};
use std::collections::HashMap;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};
use tokenizers::Tokenizer;

// ---------------------------------------------------------------------------
// reasoning effort
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReasoningEffort {
    None,
    Low,
    Medium,
    High,
    XHigh,
}

impl ReasoningEffort {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "none" => Some(Self::None),
            "low" | "minimal" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" => Some(Self::XHigh),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
        }
    }

    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::None)
    }

    pub fn glimmer_strength(self) -> u32 {
        match self {
            Self::None | Self::Low => 8,
            Self::Medium => 32,
            Self::High => 256,
            Self::XHigh => 512,
        }
    }
}

// ---------------------------------------------------------------------------
// chat template
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
pub struct ChatMsg {
    pub role: String,
    pub content: String,
    pub reasoning_content: Option<String>,
}

fn escape_text(s: &str) -> String {
    s.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

fn rewrite_instructions(s: &str) -> String {
    escape_text(s)
        .replace("Reasoning effort", "Reasoning strength")
        .replace("Reasoning Effort", "Reasoning Strength")
        .replace("reasoning effort", "reasoning strength")
        .replace("REASONING EFFORT", "REASONING STRENGTH")
}

/// Current UTC date as YYYY-MM-DD without pulling in chrono.
pub fn utc_date_ymd() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = mp + if mp < 10 { 3 } else { -9 };
    let y = y + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

fn valid_recipients_block() -> String {
    [
        "Use the appropriate recipient for each message:",
        "",
        "- \"self\": private reasoning and tool planning.",
        "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.",
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.",
        "",
        "# Valid recipients: \"self\", \"commentary\", \"user\".",
    ]
    .join("\n")
}

/// Render the official Muse-Glimmer text-only chat template.
/// `add_generation_prompt=true` appends `<|start|>assistant`; for
/// `reasoning_effort == None` (thinking off) the official runtime also
/// prefills ` to=user<|message|>`.
pub fn render_muse_chat(
    messages: &[ChatMsg],
    effort: ReasoningEffort,
    add_generation_prompt: bool,
    current_date: &str,
) -> Result<String> {
    if messages.is_empty() {
        bail!("messages must not be empty");
    }
    let (instructions, rest) = if matches!(messages[0].role.as_str(), "system" | "developer") {
        (rewrite_instructions(&messages[0].content), &messages[1..])
    } else {
        (String::new(), messages)
    };
    let mut parts = vec![
        "You are an open source large language model trained by Meta Superintelligence Labs".to_string(),
        "Knowledge cutoff: 2026-02-28.".to_string(),
        format!("Current date: {current_date}."),
    ];
    if !instructions.is_empty() {
        parts.push(instructions.clone());
    }
    if !instructions.to_lowercase().contains("reasoning strength:") {
        parts.push(format!("Reasoning strength: {}.", effort.glimmer_strength()));
    }
    parts.push(valid_recipients_block());

    let mut out = String::from("<|begin_of_text|><|start|>system<|message|>");
    out.push_str(&parts.join("\n\n"));
    out.push_str("<|eot|>");

    for (i, msg) in rest.iter().enumerate() {
        let next_same_role = rest.get(i + 1).is_some_and(|n| n.role == msg.role);
        match msg.role.as_str() {
            "system" | "developer" => {
                out.push_str(&format!("<|start|>{}<|message|>", msg.role));
                out.push_str(&escape_text(&msg.content));
                out.push_str("<|eot|>");
            }
            "user" => {
                out.push_str("<|start|>user<|message|>");
                out.push_str(&escape_text(&msg.content));
                out.push_str("<|eot|>");
            }
            "assistant" => {
                let reasoning = msg.reasoning_content.as_deref().filter(|s| !s.is_empty());
                if let Some(reasoning) = reasoning {
                    out.push_str("<|start|>assistant to=self<|message|>");
                    out.push_str(&escape_text(reasoning));
                    out.push_str("<|eom|>");
                }
                let body = escape_text(&msg.content);
                if !body.is_empty() || reasoning.is_none() {
                    out.push_str("<|start|>assistant to=user<|message|>");
                    out.push_str(&body);
                    out.push_str(if next_same_role { "<|eom|>" } else { "<|eot|>" });
                }
            }
            "tool" | "function" => {
                bail!("tool messages are not supported by this text-only Muse server")
            }
            other => bail!("unsupported message role: {other}"),
        }
    }
    if add_generation_prompt {
        out.push_str("<|start|>assistant");
        if effort == ReasoningEffort::None {
            out.push_str(" to=user<|message|>");
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// output parser
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputChannel {
    Reasoning,
    Content,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelDelta {
    pub channel: OutputChannel,
    pub text: String,
}

const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const STRUCTURAL: [&str; 4] = [START, MESSAGE, EOM, EOT];
const BODY_MARKERS: [&str; 3] = [EOM, EOT, START];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParserState {
    Header,
    Body,
    Done,
}

#[derive(Debug, Clone)]
pub struct MuseGlimmerOutputParser {
    state: ParserState,
    recipient: String,
    buf: String,
}

impl MuseGlimmerOutputParser {
    pub fn new(thinking: bool) -> Self {
        Self {
            state: if thinking { ParserState::Header } else { ParserState::Body },
            recipient: if thinking { String::new() } else { "user".to_string() },
            buf: String::new(),
        }
    }

    pub fn is_done(&self) -> bool {
        self.state == ParserState::Done
    }

    pub fn feed(&mut self, piece: &str) -> Vec<ChannelDelta> {
        if piece.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(piece);
        let mut out = Vec::new();
        self.drain(&mut out);
        out
    }

    pub fn finish(&mut self) -> Vec<ChannelDelta> {
        let mut out = Vec::new();
        let buf = std::mem::take(&mut self.buf);
        match self.state {
            ParserState::Body => {
                if !buf.is_empty() {
                    let channel = self.channel();
                    push_delta(&mut out, channel, buf);
                }
            }
            ParserState::Header => {
                let trimmed = buf.trim();
                if !trimmed.is_empty()
                    && !is_partial_marker(trimmed)
                    && !header_prefix_plausible(trimmed)
                {
                    push_delta(&mut out, OutputChannel::Content, buf);
                }
            }
            ParserState::Done => {}
        }
        self.state = ParserState::Done;
        out
    }

    fn channel(&self) -> OutputChannel {
        if self.recipient == "self" {
            OutputChannel::Reasoning
        } else {
            OutputChannel::Content
        }
    }

    fn drain(&mut self, out: &mut Vec<ChannelDelta>) {
        loop {
            let keep_going = match self.state {
                ParserState::Header => self.header_step(out),
                ParserState::Body => self.body_step(out),
                ParserState::Done => {
                    self.buf.clear();
                    false
                }
            };
            if !keep_going {
                break;
            }
        }
    }

    fn header_step(&mut self, _out: &mut Vec<ChannelDelta>) -> bool {
        let trim = self.buf.len() - self.buf.trim_start().len();
        if trim > 0 {
            self.buf.drain(..trim);
        }
        if self.buf.is_empty() {
            return false;
        }
        if self.buf.starts_with(EOM) {
            self.buf.drain(..EOM.len());
            self.recipient.clear();
            return true;
        }
        if self.buf.starts_with(EOT) {
            self.buf.drain(..EOT.len());
            self.state = ParserState::Done;
            return false;
        }
        if self.buf.starts_with(START) {
            self.buf.drain(..START.len());
            return true;
        }
        if is_partial_marker(&self.buf) {
            return false;
        }
        if let Some(pos) = self.buf.find(MESSAGE) {
            let head = self.buf[..pos].to_string();
            let after = self.buf[pos + MESSAGE.len()..].to_string();
            self.recipient = parse_header_recipient(&head);
            self.buf = after;
            self.state = ParserState::Body;
            return true;
        }
        if header_prefix_plausible(&self.buf) {
            return false;
        }
        // Not a protocol header: fall back to plain text on the answer channel.
        self.recipient = "user".to_string();
        self.state = ParserState::Body;
        true
    }

    fn body_step(&mut self, out: &mut Vec<ChannelDelta>) -> bool {
        let mut earliest: Option<(usize, &'static str)> = None;
        for marker in BODY_MARKERS {
            if let Some(i) = self.buf.find(marker) {
                if earliest.map_or(true, |(ei, _)| i < ei) {
                    earliest = Some((i, marker));
                }
            }
        }
        if let Some((i, marker)) = earliest {
            let channel = self.channel();
            if i > 0 {
                let text = self.buf[..i].to_string();
                push_delta(out, channel, text);
            }
            let n = marker.len();
            self.buf.drain(..i + n);
            match marker {
                EOM => {
                    self.recipient.clear();
                    self.state = ParserState::Header;
                    return true;
                }
                START => {
                    self.recipient.clear();
                    self.state = ParserState::Header;
                    return true;
                }
                EOT => {
                    self.state = ParserState::Done;
                    self.buf.clear();
                    return false;
                }
                _ => unreachable!(),
            }
        }
        let hold = suffix_prefix_len(&self.buf, &BODY_MARKERS);
        let split = self.buf.len().saturating_sub(hold);
        if split > 0 {
            let channel = self.channel();
            let text = self.buf[..split].to_string();
            self.buf.drain(..split);
            push_delta(out, channel, text);
        }
        false
    }
}

fn push_delta(out: &mut Vec<ChannelDelta>, channel: OutputChannel, text: String) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut() {
        if last.channel == channel {
            last.text.push_str(&text);
            return;
        }
    }
    out.push(ChannelDelta { channel, text });
}

fn parse_header_recipient(head: &str) -> String {
    let mut h = head.trim();
    if let Some(rest) = h.strip_prefix("assistant") {
        h = rest.trim_start();
    }
    if let Some(rest) = h.strip_prefix("to=") {
        rest.trim().to_string()
    } else {
        String::new()
    }
}

fn header_prefix_plausible(s: &str) -> bool {
    let s = s.trim_start();
    if s.is_empty() {
        return true;
    }
    if s.len() > 512 {
        return false;
    }
    if let Some(rest) = s.strip_prefix("assistant") {
        let rest = rest.trim_start();
        return rest.is_empty() || "to=".starts_with(rest) || rest.starts_with("to=");
    }
    if "assistant".starts_with(s) {
        return true;
    }
    if "to=".starts_with(s) {
        return true;
    }
    if let Some(rest) = s.strip_prefix("to=") {
        return !rest.contains('\n') && rest.len() <= 256;
    }
    false
}

fn is_partial_marker(s: &str) -> bool {
    STRUCTURAL
        .iter()
        .any(|marker| s.len() < marker.len() && marker.starts_with(s))
}

fn suffix_prefix_len(s: &str, markers: &[&str]) -> usize {
    let mut hold = 0usize;
    for marker in markers {
        let max_len = marker.len().min(s.len());
        for len in (1..=max_len).rev() {
            if marker.is_char_boundary(len)
                && s.is_char_boundary(s.len() - len)
                && s.ends_with(&marker[..len])
            {
                if len > hold {
                    hold = len;
                }
                break;
            }
        }
    }
    hold
}

// ---------------------------------------------------------------------------
// tokenizer + incremental byte-level UTF-8 decoding
// ---------------------------------------------------------------------------

pub struct MuseTokenizer {
    tok: Tokenizer,
    model_vocab: u32,
    byte_decoder: HashMap<char, u8>,
}

impl MuseTokenizer {
    pub fn from_file(path: &Path) -> Result<Self> {
        let tok = Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("load tokenizer {}: {e}", path.display()))?;
        let model_vocab = tok.get_vocab_size(false) as u32;
        Ok(Self {
            tok,
            model_vocab,
            byte_decoder: gpt2_byte_decoder(),
        })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .tok
            .encode(text, false)
            .map_err(|e| anyhow::anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Raw completion prompt encoding: tokenize without the chat template but
    /// make sure the sequence starts with `<|begin_of_text|>` (the tokenizer
    /// post-processor prepends it; `encode` disables special-token post
    /// processing so the template's explicit BOS is not doubled).
    pub fn encode_raw(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = self.encode(text)?;
        if let Some(bos) = self.bos_id() {
            if ids.first() != Some(&bos) {
                ids.insert(0, bos);
            }
        }
        Ok(ids)
    }

    pub fn decode_ids(&self, ids: &[u32]) -> Result<String> {
        let enc_ids: Vec<u32> = ids.to_vec();
        self.tok
            .decode(&enc_ids, false)
            .map_err(|e| anyhow::anyhow!("detokenize: {e}"))
    }

    pub fn is_special(&self, id: u32) -> bool {
        id >= self.model_vocab
    }

    pub fn token_literal(&self, id: u32) -> Option<String> {
        self.tok.id_to_token(id)
    }

    pub fn bos_id(&self) -> Option<u32> {
        self.tok.token_to_id("<|begin_of_text|>")
    }

    pub fn eos_ids(&self) -> Vec<u32> {
        let mut v = Vec::new();
        for s in ["<|end_of_text|>", "<|eot|>"] {
            if let Some(id) = self.tok.token_to_id(s) {
                if !v.contains(&id) {
                    v.push(id);
                }
            }
        }
        v
    }

    fn push_bytes(&self, s: &str, out: &mut Vec<u8>) {
        for ch in s.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
}

/// Incremental decoder: accumulates raw byte-level token bytes, emits only
/// complete UTF-8, and passes special tokens through as literal strings so the
/// channel parser can see `<|start|>`, `<|eom|>`, `<|eot|>`.
pub struct TokenStream {
    pending: Vec<u8>,
}

impl TokenStream {
    pub fn new() -> Self {
        Self { pending: Vec::new() }
    }

    pub fn push(&mut self, tok: &MuseTokenizer, id: u32) -> String {
        let mut out = String::new();
        if tok.is_special(id) {
            if !self.pending.is_empty() {
                out.push_str(&String::from_utf8_lossy(&self.pending));
                self.pending.clear();
            }
            if let Some(lit) = tok.token_literal(id) {
                out.push_str(&lit);
            }
            return out;
        }
        if let Some(piece) = tok.token_literal(id) {
            tok.push_bytes(&piece, &mut self.pending);
        }
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let v = e.valid_up_to();
                    if v > 0 {
                        out.push_str(
                            std::str::from_utf8(&self.pending[..v]).expect("valid prefix"),
                        );
                        self.pending.drain(..v);
                    }
                    if let Some(bad) = e.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..bad);
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            String::new()
        } else {
            let s = String::from_utf8_lossy(&self.pending).into_owned();
            self.pending.clear();
            s
        }
    }
}

impl Default for TokenStream {
    fn default() -> Self {
        Self::new()
    }
}

fn gpt2_byte_decoder() -> HashMap<char, u8> {
    let mut bs: Vec<u16> = Vec::new();
    bs.extend(33u16..=126);
    bs.extend(161u16..=172);
    bs.extend(174u16..=255);
    let mut cs = bs.clone();
    let mut n = 0u16;
    for b in 0u16..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = HashMap::new();
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        if let Some(ch) = char::from_u32(c as u32) {
            map.insert(ch, b as u8);
        }
    }
    map
}

/// Simple deterministic RNG (xorshift64*) for sampling without extra deps.
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let s = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        Self(s)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

/// Sample from logits with temperature, top-k and top-p. Greedy when
/// temperature <= 0 or top_k == 1.
pub fn sample_logits(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut Rng,
) -> u32 {
    if temperature <= 0.0 || top_k == 1 {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        return best as u32;
    }
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    // Min-heap of (value, index) keeping the top-k logits.
    use std::cmp::Ordering;
    #[derive(Clone, Copy)]
    struct Item(f32, u32);
    impl PartialEq for Item {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
    impl Eq for Item {}
    impl PartialOrd for Item {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Item {
        fn cmp(&self, other: &Self) -> Ordering {
            // Reversed for BinaryHeap (BinaryHeap is max-heap, we want min-heap by value).
            other
                .0
                .partial_cmp(&self.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| other.1.cmp(&self.1))
        }
    }
    let mut heap: std::collections::BinaryHeap<Item> = std::collections::BinaryHeap::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let it = Item(v, i as u32);
        if heap.len() < k {
            heap.push(it);
        } else if let Some(min) = heap.peek() {
            if v > min.0 {
                heap.pop();
                heap.push(it);
            }
        }
    }
    let mut items = heap.into_vec();
    items.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    if items.is_empty() {
        return 0;
    }
    let inv_t = 1.0 / temperature;
    let max_v = items[0].0;
    let mut probs: Vec<f32> = items
        .iter()
        .map(|it| ((it.0 - max_v) * inv_t).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return items[0].1;
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }
    // top-p nucleus
    let mut cutoff = probs.len();
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = i + 1;
                break;
            }
        }
    }
    let mass: f32 = probs[..cutoff].iter().sum();
    let mut r = rng.f32() * mass.max(1e-30);
    for i in 0..cutoff {
        r -= probs[i];
        if r <= 0.0 {
            return items[i].1;
        }
    }
    items[cutoff - 1].1
}

/// Full filtered target distribution used by speculative verification:
/// normalized probabilities after temperature, top-k and top-p, restricted to
/// the retained support. Greedy (temperature <= 0 or top_k == 1) returns the
/// point mass on the argmax.
pub fn target_top_dist(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
) -> Vec<(u32, f32)> {
    if temperature <= 0.0 || top_k == 1 {
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        return vec![(best as u32, 1.0)];
    }
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    use std::cmp::Ordering;
    #[derive(Clone, Copy)]
    struct Item(f32, u32);
    impl PartialEq for Item {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }
    impl Eq for Item {}
    impl PartialOrd for Item {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Item {
        fn cmp(&self, other: &Self) -> Ordering {
            other
                .0
                .partial_cmp(&self.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| other.1.cmp(&self.1))
        }
    }
    let mut heap: std::collections::BinaryHeap<Item> =
        std::collections::BinaryHeap::with_capacity(k + 1);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        let it = Item(v, i as u32);
        if heap.len() < k {
            heap.push(it);
        } else if let Some(min) = heap.peek() {
            if v > min.0 {
                heap.pop();
                heap.push(it);
            }
        }
    }
    let mut items = heap.into_vec();
    items.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal));
    if items.is_empty() {
        return vec![(0, 1.0)];
    }
    let inv_t = 1.0 / temperature;
    let max_v = items[0].0;
    let mut probs: Vec<f32> = items
        .iter()
        .map(|it| ((it.0 - max_v) * inv_t).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return vec![(items[0].1, 1.0)];
    }
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let mut cutoff = probs.len();
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            if cum >= top_p {
                cutoff = i + 1;
                break;
            }
        }
    }
    let mass: f32 = probs[..cutoff].iter().sum();
    let inv_mass = 1.0 / mass.max(1e-30);
    (0..cutoff)
        .map(|i| (items[i].1, probs[i] * inv_mass))
        .collect()
}

/// Draw one token id from a normalized distribution.
pub fn sample_from_dist(dist: &[(u32, f32)], rng: &mut Rng) -> u32 {
    let mut r = rng.f32();
    for &(tok, p) in dist {
        r -= p;
        if r <= 0.0 {
            return tok;
        }
    }
    dist.last().map(|x| x.0).unwrap_or(0)
}
