//! SuffixDrafter v5: zero-VRAM lookup drafting, about 0.05 ms of host work per step. A lookup draft is a point mass, so
//! verification stays exact at any temperature. Sources, in the order they are tried each step:
//!
//! 1. a locked **cursor** into a source span (O(1) emission),
//! 2. a **recent-generation** n-gram lookup over the last 2,048 generated tokens,
//! 3. the **raw automaton** over prompt + generated tokens (longest earlier repeat of the current suffix),
//! 4. the **shadow automaton** over JSON-escaped and diff-prefixed views of tool-result text.
//!
//! Sources 2 to 4 each propose a candidate with a match length and the longest match wins (ties keep the order above), so a
//! 2-token coincidence never shadows a 12-token raw match. A candidate must reach its minimum (2 / 4 / 5 tokens).
//!
//! Confidence gating (the lesson of q4x, where wide verifies on coincidental 4-token matches cost 327 -> 184 tok/s): only a
//! locked cursor or a match of 10 tokens or more sets `allow_confident` and may draft up to 7 tokens; every other draft is
//! capped at 3. Rows are expensive on a CPU-offloaded MoE, so the governor ([`crate::verify_gov`]) decides the final length.

use super::sam::{Sam, Walk, SENTINEL};
use super::shadow::{MAX_SHADOW_TOKENS, build_shadow_sam};

/// the recent-generation lookup only looks at this many trailing generated tokens
pub const RECENT_WINDOW: usize = 2048;
/// n-gram lengths of the recent-generation lookup, tried in this order
const RECENT_NGRAMS: [usize; 2] = [3, 2];
pub const MIN_RAW: usize = 4;
pub const MIN_SHADOW: usize = 5;
/// longest draft without confidence
pub const WEAK_CAP: usize = 3;
/// longest draft with confidence (anchor + 7 = the engine's 8 verify rows)
pub const MAX_CONFIDENT: usize = 7;
/// match length from which a raw, shadow or recent match is confident
pub const CONFIDENT_MATCH: usize = 10;
/// drafts that must be accepted in one pass (and the bonus token must continue the source) before a cursor locks on
pub const LOCK_MIN_ACCEPTED: usize = 4;
/// trailing context tokens fed to the shadow walk when it is (re)seeded
const WALK_TAIL: usize = 512;
/// how far a recent-generation match is extended backwards to measure its length
const EXT_CAP: usize = 64;

/// Which source produced a draft.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Cursor,
    Recent,
    Raw,
    Shadow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Buf {
    Raw,
    Shadow,
}

/// A locked cursor: `pos` is the index in `buf` of the next token to emit, `run` the tokens followed so far.
#[derive(Clone, Copy, Debug)]
struct Cursor {
    buf: Buf,
    pos: usize,
    run: usize,
}

/// What the last draft was copied from: the first drafted token sat at `buf[start]`.
#[derive(Clone, Copy, Debug)]
struct Pending {
    buf: Buf,
    start: usize,
}

#[derive(Clone, Copy, Debug)]
struct Cand {
    src: Source,
    buf: Buf,
    /// index of the last matched token in `buf`; the draft continues at `end + 1`
    end: usize,
    ml: usize,
}

/// One draft: the tokens, where they came from and how sure the source is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Draft {
    pub toks: Vec<u32>,
    pub src: Source,
    /// matched suffix length (for a cursor: tokens followed since the lock)
    pub match_len: usize,
    pub locked: bool,
    /// the draft may be longer than [`WEAK_CAP`]: a locked cursor or a match of [`CONFIDENT_MATCH`] tokens or more
    pub allow_confident: bool,
}

impl Draft {
    /// governor context bucket of the match length, see [`len_bucket`]
    pub fn len_bucket(&self) -> u8 {
        len_bucket(self.match_len)
    }
}

/// Match-length bucket for the governor's context bin: 0 = up to 6 (the 4-6 bucket), 1 = 7-9, 2 = 10-15, 3 = 16 and more.
pub fn len_bucket(match_len: usize) -> u8 {
    match match_len {
        0..=6 => 0,
        7..=9 => 1,
        10..=15 => 2,
        _ => 3,
    }
}

/// Up to `k` tokens of `buf` from `pos`, cut before a sentinel.
fn take_clean(buf: &[u32], pos: usize, k: usize) -> &[u32] {
    let from = pos.min(buf.len());
    let s = &buf[from..from.saturating_add(k).min(buf.len())];
    let n = s.iter().position(|&t| t == SENTINEL).unwrap_or(s.len());
    &s[..n]
}

/// length of the common prefix
fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The drafter. Index the prompt once, optionally the shadow views, then per step: [`SuffixDrafter::draft`] and, after the
/// verify pass, [`SuffixDrafter::commit`] with the tokens that pass committed.
#[derive(Clone)]
pub struct SuffixDrafter {
    /// prompt + committed generated tokens
    raw: Sam,
    n_prompt: usize,
    shadow: Option<Sam>,
    /// longest suffix of the context that occurs in the shadow text
    walk: Walk,
    cursor: Option<Cursor>,
    pending: Option<Pending>,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        SuffixDrafter::new()
    }
}

impl SuffixDrafter {
    pub fn new() -> SuffixDrafter {
        SuffixDrafter { raw: Sam::new(), n_prompt: 0, shadow: None, walk: Walk::default(), cursor: None, pending: None }
    }

    /// New prompt: forget everything and index it (about 100-200 ns per token).
    pub fn index_prompt(&mut self, prompt: &[u32]) {
        *self = SuffixDrafter::new();
        self.raw.extend_all(prompt);
        self.n_prompt = prompt.len();
    }

    /// Build the shadow views of the tool-result `spans` (their text, as the server rendered it into the prompt). Costs three
    /// or four tokenizations per span, so call it lazily, off the decode critical path; drafting works without it.
    pub fn index_shadow(&mut self, spans: &[&str], tokenize: &dyn Fn(&str) -> Vec<u32>) {
        self.shadow = build_shadow_sam(spans, tokenize, MAX_SHADOW_TOKENS);
        self.reseed_walk();
    }

    /// Rewind (session restore, prefix reuse): the context becomes exactly `keep`. Drops the cursor.
    pub fn truncate_rebuild(&mut self, keep: &[u32]) {
        self.raw.truncate_rebuild(keep);
        self.n_prompt = self.n_prompt.min(keep.len());
        self.cursor = None;
        self.pending = None;
        self.reseed_walk();
    }

    /// prompt + committed tokens
    pub fn tokens(&self) -> &[u32] {
        self.raw.toks()
    }

    pub fn has_shadow(&self) -> bool {
        self.shadow.is_some()
    }

    pub fn locked(&self) -> bool {
        self.cursor.is_some()
    }

    fn reseed_walk(&mut self) {
        self.walk = Walk::default();
        if let Some(sh) = &self.shadow {
            let t = self.raw.toks();
            for &x in &t[t.len().saturating_sub(WALK_TAIL)..] {
                self.walk = sh.step(self.walk, x);
            }
        }
    }

    fn buf(&self, b: Buf) -> &[u32] {
        match b {
            Buf::Raw => self.raw.toks(),
            Buf::Shadow => self.shadow.as_ref().map_or(&[][..], |s| s.toks()),
        }
    }

    /// The n-gram lookup of `spec::lookup`, restricted to the last [`RECENT_WINDOW`] generated tokens, newest match first.
    fn recent(&self) -> Option<Cand> {
        let t = self.raw.toks();
        let len = t.len();
        let lo = self.n_prompt.max(len.saturating_sub(RECENT_WINDOW));
        for n in RECENT_NGRAMS {
            if len < n + 1 {
                continue;
            }
            // the match must leave at least one token after it
            let hi = len - n - 1;
            if lo > hi {
                continue;
            }
            let tail = &t[len - n..];
            for s in (lo..=hi).rev() {
                if &t[s..s + n] == tail {
                    let end = s + n - 1;
                    let mut ml = n;
                    while ml < EXT_CAP && end >= ml && t[end - ml] == t[len - 1 - ml] {
                        ml += 1;
                    }
                    return Some(Cand { src: Source::Recent, buf: Buf::Raw, end, ml });
                }
            }
        }
        None
    }

    /// Up to `max_k` draft tokens continuing the context, or `None` when no source has a usable match.
    pub fn draft(&mut self, max_k: usize) -> Option<Draft> {
        self.pending = None;
        if max_k == 0 || self.raw.is_empty() {
            return None;
        }
        if let Some(c) = self.cursor {
            let toks = take_clean(self.buf(c.buf), c.pos, max_k.min(MAX_CONFIDENT)).to_vec();
            if toks.is_empty() {
                // the source ran out
                self.cursor = None;
            } else {
                self.pending = Some(Pending { buf: c.buf, start: c.pos });
                return Some(Draft { toks, src: Source::Cursor, match_len: c.run, locked: true, allow_confident: true });
            }
        }
        let mut cands: Vec<Cand> = Vec::with_capacity(3);
        cands.extend(self.recent());
        if let Some((ml, end)) = self.raw.longest_repeat().filter(|&(ml, _)| ml >= MIN_RAW) {
            cands.push(Cand { src: Source::Raw, buf: Buf::Raw, end, ml });
        }
        let shadow = self.shadow.as_ref().and_then(|sh| sh.walk_source(self.walk));
        if let Some((ml, end)) = shadow.filter(|&(ml, _)| ml >= MIN_SHADOW) {
            cands.push(Cand { src: Source::Shadow, buf: Buf::Shadow, end, ml });
        }
        // stable: equal lengths keep the order recent, raw, shadow
        cands.sort_by_key(|c| std::cmp::Reverse(c.ml));
        for c in cands {
            let allow = c.ml >= CONFIDENT_MATCH;
            let cap = if allow { MAX_CONFIDENT } else { WEAK_CAP };
            let toks = take_clean(self.buf(c.buf), c.end + 1, max_k.min(cap)).to_vec();
            if toks.is_empty() {
                continue;
            }
            self.pending = Some(Pending { buf: c.buf, start: c.end + 1 });
            return Some(Draft { toks, src: c.src, match_len: c.ml, locked: false, allow_confident: allow });
        }
        None
    }

    /// The tokens one pass committed: the accepted drafts followed by the bonus token, or the single token of a plain step.
    /// Call it once per pass. It keeps the cursor honest (a cursor survives only while every committed token continued its
    /// source, and a draft locks one on when at least [`LOCK_MIN_ACCEPTED`] drafts were accepted and the bonus token is the
    /// source's next token), then extends the automata and the shadow walk.
    pub fn commit(&mut self, toks: &[u32]) {
        if toks.is_empty() {
            return;
        }
        let pend = self.pending.take();
        if let Some(c) = self.cursor {
            let m = lcp(toks, take_clean(self.buf(c.buf), c.pos, toks.len()));
            self.cursor = (m == toks.len()).then_some(Cursor { pos: c.pos + m, run: c.run + m, ..c });
        } else if let Some(p) = pend {
            let m = lcp(toks, take_clean(self.buf(p.buf), p.start, toks.len()));
            if m == toks.len() && toks.len() > LOCK_MIN_ACCEPTED {
                self.cursor = Some(Cursor { buf: p.buf, pos: p.start + m, run: m });
            }
        }
        self.raw.extend_all(toks);
        if let Some(sh) = &self.shadow {
            for &t in toks {
                self.walk = sh.step(self.walk, t);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suffix::shadow::{diff_view, json_escape};

    fn chars(s: &str) -> Vec<u32> {
        s.chars().map(|c| c as u32).collect()
    }

    /// a prompt of 60 distinct tokens, 100..160
    fn prompt() -> Vec<u32> {
        (100..160).collect()
    }

    fn drafter_with_generated(gen_toks: &[u32]) -> SuffixDrafter {
        let mut d = SuffixDrafter::new();
        d.index_prompt(&prompt());
        d.commit(gen_toks);
        d
    }

    #[test]
    fn weak_raw_match_is_capped_at_three() {
        let mut d = drafter_with_generated(&[100, 101, 102, 103, 104]);
        let dr = d.draft(7).unwrap();
        assert_eq!(dr.src, Source::Raw);
        assert_eq!(dr.match_len, 5);
        assert_eq!(dr.toks, vec![105, 106, 107]);
        assert!(!dr.allow_confident && !dr.locked);
        assert_eq!(d.draft(2).unwrap().toks, vec![105, 106], "max_k still applies");
        assert!(d.draft(0).is_none());
    }

    #[test]
    fn long_raw_match_is_confident_and_drafts_up_to_seven() {
        let g: Vec<u32> = (100..112).collect();
        let mut d = drafter_with_generated(&g);
        let dr = d.draft(7).unwrap();
        assert_eq!((dr.src, dr.match_len, dr.allow_confident), (Source::Raw, 12, true));
        assert_eq!(dr.toks, (112..119).collect::<Vec<u32>>());
        assert_eq!(d.draft(20).unwrap().toks.len(), MAX_CONFIDENT, "never above the 8-row verify");
        // exactly 10 is already confident, 9 is not
        let mut d10 = drafter_with_generated(&(100..110).collect::<Vec<u32>>());
        assert!(d10.draft(7).unwrap().allow_confident);
        let mut d9 = drafter_with_generated(&(100..109).collect::<Vec<u32>>());
        let w = d9.draft(7).unwrap();
        assert!(!w.allow_confident);
        assert_eq!(w.toks.len(), WEAK_CAP);
    }

    #[test]
    fn matches_below_the_minimum_draft_nothing() {
        // 3 raw tokens: below MIN_RAW, and the recent window excludes the prompt
        let mut d = drafter_with_generated(&[100, 101, 102]);
        assert_eq!(d.draft(7), None);
        let mut empty = SuffixDrafter::new();
        assert_eq!(empty.draft(7), None);
        let mut only_prompt = SuffixDrafter::new();
        only_prompt.index_prompt(&prompt());
        assert_eq!(only_prompt.draft(7), None);
    }

    #[test]
    fn recent_generation_lookup_finds_a_short_repeat_in_generated_text() {
        let mut d = drafter_with_generated(&[1, 2, 3, 9, 1, 2, 3]);
        let dr = d.draft(7).unwrap();
        assert_eq!(dr.src, Source::Recent);
        assert_eq!(dr.toks, vec![9, 1, 2]);
        assert_eq!(dr.match_len, 3);
        assert!(!dr.allow_confident);
        // a bigram is enough for the recent lookup
        let mut b = drafter_with_generated(&[5, 6, 8, 5, 6]);
        let dr = b.draft(7).unwrap();
        assert_eq!((dr.src, dr.toks.clone()), (Source::Recent, vec![8, 5, 6]));
    }

    #[test]
    fn the_longest_match_wins_over_a_shorter_earlier_source() {
        // generated: [106, 107] occurred earlier in the generated text (a 2-token recent match, continuing 555), and the whole
        // 8-token run [100..108) also repeats the prompt
        let mut g: Vec<u32> = vec![106, 107, 555];
        g.extend(100..108);
        let mut d = drafter_with_generated(&g);
        let dr = d.draft(7).unwrap();
        assert_eq!(dr.src, Source::Raw, "8 raw tokens beat a 2-token recent match");
        assert_eq!(dr.match_len, 8);
        assert_eq!(dr.toks, vec![108, 109, 110]);
    }

    #[test]
    fn the_recent_window_only_covers_generated_tokens() {
        // a long generated stream of distinct tokens, then a tail whose earlier occurrence is older than the window
        let mut d = SuffixDrafter::new();
        d.index_prompt(&prompt());
        d.commit(&[7000, 7001, 7002, 7003]);
        let filler: Vec<u32> = (10_000..10_000 + RECENT_WINDOW as u32 + 100).collect();
        d.commit(&filler);
        d.commit(&[7000, 7001, 7002]);
        let dr = d.draft(7);
        // the raw automaton still finds it (match length 3 is below MIN_RAW, so nothing), and the recent lookup cannot
        assert_eq!(dr, None);
        // inside the window it is found
        let mut near = SuffixDrafter::new();
        near.index_prompt(&prompt());
        near.commit(&[7000, 7001, 7002, 7003, 1, 2, 3, 7000, 7001, 7002]);
        assert_eq!(near.draft(3).unwrap().toks, vec![7003, 1, 2]);
    }

    #[test]
    fn cursor_locks_on_after_four_accepted_drafts_and_a_continuing_bonus() {
        let p = prompt();
        let mut d = drafter_with_generated(&p[0..8]);
        // 8 matched tokens: weak, 3 drafts
        let dr = d.draft(7).unwrap();
        assert_eq!(dr.toks, p[8..11].to_vec());
        assert!(!dr.locked);
        // all 3 accepted and the bonus is the source's next token: 3 accepted is below the lock minimum
        d.commit(&p[8..12]);
        assert!(!d.locked());
        // now 12 matched tokens: confident, 7 drafts; all accepted and the bonus continues the source
        let dr = d.draft(7).unwrap();
        assert_eq!((dr.src, dr.toks.clone(), dr.allow_confident), (Source::Raw, p[12..19].to_vec(), true));
        d.commit(&p[12..20]);
        assert!(d.locked());
        // locked: O(1) emission from the cursor
        let dr = d.draft(7).unwrap();
        assert_eq!((dr.src, dr.locked, dr.allow_confident), (Source::Cursor, true, true));
        assert_eq!(dr.toks, p[20..27].to_vec());
        assert_eq!(dr.len_bucket(), len_bucket(dr.match_len));
        // the whole pass followed the source: the lock persists, even for a short draft
        d.commit(&p[20..28]);
        assert!(d.locked());
        assert_eq!(d.draft(3).unwrap().toks, p[28..31].to_vec());
        d.commit(&p[28..31]);
        assert!(d.locked(), "3 drafts accepted, nothing deviated");
        // a plain step that follows the source keeps it too
        assert_eq!(d.draft(1).unwrap().toks, vec![p[31]]);
        d.commit(&[p[31]]);
        assert!(d.locked());
        // a deviating token drops it
        d.commit(&[999]);
        assert!(!d.locked());
        assert_eq!(d.draft(7), None);
    }

    #[test]
    fn cursor_needs_the_bonus_token_to_continue_the_source() {
        let p = prompt();
        let g: Vec<u32> = p[0..12].to_vec();
        let mut d = drafter_with_generated(&g);
        let dr = d.draft(7).unwrap();
        assert_eq!(dr.toks.len(), 7);
        // 6 drafts accepted, but the bonus token is not the source's next token
        let mut pass = p[12..18].to_vec();
        pass.push(555);
        d.commit(&pass);
        assert!(!d.locked());
        // and a pass that accepted fewer than four does not lock either
        let mut d2 = drafter_with_generated(&g);
        d2.draft(7).unwrap();
        d2.commit(&p[12..16]);
        assert!(!d2.locked());
    }

    #[test]
    fn a_pass_without_a_draft_never_locks_and_commit_without_pending_is_safe() {
        let mut d = SuffixDrafter::new();
        d.index_prompt(&prompt());
        d.commit(&[]);
        d.commit(&prompt()[0..9]);
        assert!(!d.locked());
        assert_eq!(d.tokens().len(), 60 + 9);
    }

    #[test]
    fn rewind_rebuilds_and_clears_the_cursor() {
        let p = prompt();
        let mut d = drafter_with_generated(&p[0..12]);
        d.draft(7).unwrap();
        d.commit(&p[12..20]);
        assert!(d.locked());
        let keep: Vec<u32> = d.tokens()[..65].to_vec();
        d.truncate_rebuild(&keep);
        assert!(!d.locked());
        assert_eq!(d.tokens(), &keep[..]);
        let mut fresh = SuffixDrafter::new();
        fresh.index_prompt(&keep[..60]);
        fresh.commit(&keep[60..]);
        assert_eq!(d.draft(7), fresh.draft(7));
        // rewinding into the prompt leaves no generated tokens
        d.truncate_rebuild(&p[..30]);
        assert_eq!(d.draft(7), None);
    }

    const SPAN: &str = "alpha beta\ngamma \"delta\"\nepsilon zeta\neta theta\n";

    /// prompt = a tool result in its raw form, shadow built from the same span
    fn shadow_drafter() -> SuffixDrafter {
        let mut d = SuffixDrafter::new();
        d.index_prompt(&chars(&format!("tool says: {SPAN}ok done")));
        assert!(!d.has_shadow());
        d.index_shadow(&[SPAN], &chars);
        assert!(d.has_shadow());
        d
    }

    #[test]
    fn json_escaped_copy_is_found_by_the_shadow_automaton() {
        let mut d = shadow_drafter();
        // the model writes the span back as a JSON string: the raw automaton only matches the unescaped pieces
        let json = json_escape(SPAN);
        let head = &json[..23];
        assert_eq!(head, "alpha beta\\ngamma \\\"del");
        d.commit(&chars(head));
        let dr = d.draft(7).unwrap();
        assert_eq!(dr.src, Source::Shadow);
        assert!(dr.match_len >= 23, "the whole escaped prefix matches, got {}", dr.match_len);
        assert!(dr.allow_confident);
        assert_eq!(dr.toks, chars(&json[23..30]));
        assert_eq!(dr.toks, chars("ta\\\"\\ne"));
    }

    #[test]
    fn diff_prefixed_copy_is_found_by_the_shadow_automaton() {
        let span = "let alpha = 1;\nlet beta = 2;\nlet gamma = 3;\n";
        for prefix in ['+', ' ', '-'] {
            let mut d = SuffixDrafter::new();
            d.index_prompt(&chars(&format!("diff of {span}")));
            d.index_shadow(&[span], &chars);
            let view = diff_view(span, prefix);
            let cut = view.find("mma").unwrap();
            d.commit(&chars(&view[..cut]));
            let dr = d.draft(7).unwrap();
            assert_eq!(dr.src, Source::Shadow, "prefix {prefix:?}");
            assert_eq!(dr.toks, chars("mma = 3"), "prefix {prefix:?}");
        }
    }

    #[test]
    fn shadow_match_below_five_tokens_drafts_nothing_and_never_crosses_the_view_end() {
        let mut d = SuffixDrafter::new();
        d.index_prompt(&chars("zzz alpha\nbeta zzz"));
        d.index_shadow(&["alpha\nbeta"], &chars);
        // 4 escaped tokens match the shadow, one short of the minimum (and the raw text has no such run)
        d.commit(&chars("\\nbe"));
        assert_eq!(d.draft(7), None);
        // the view ends in "ta": the draft is cut there although more tokens (the next view) follow the sentinel
        let mut e = SuffixDrafter::new();
        e.index_prompt(&chars("zzz alpha\nbeta zzz"));
        e.index_shadow(&["alpha\nbeta"], &chars);
        e.commit(&chars("alpha\\nbe"));
        let dr = e.draft(7).unwrap();
        assert_eq!(dr.src, Source::Shadow);
        assert_eq!(dr.toks, chars("ta"));
        assert!(!dr.toks.contains(&SENTINEL));
    }

    #[test]
    fn cursor_can_follow_the_shadow_text_and_unlocks_at_the_end_of_the_view() {
        let mut d = shadow_drafter();
        let json = chars(&json_escape(SPAN));
        d.commit(&json[..23]);
        let dr = d.draft(7).unwrap();
        assert_eq!(dr.src, Source::Shadow);
        // 7 drafts accepted, the bonus is the view's next token: lock on the shadow buffer
        let mut pass = dr.toks.clone();
        pass.push(json[30]);
        d.commit(&pass);
        assert!(d.locked());
        let dr = d.draft(7).unwrap();
        assert_eq!((dr.src, dr.locked), (Source::Cursor, true));
        assert_eq!(dr.toks, json[31..38].to_vec());
        // run to the end of the view: the cursor emits what is left and stops there
        let mut pass = dr.toks.clone();
        pass.push(json[38]);
        d.commit(&pass);
        let mut pos = 39;
        let mut guard = 0;
        while d.locked() && guard < 20 {
            guard += 1;
            let dr = match d.draft(7) {
                Some(dr) => dr,
                None => break,
            };
            assert_eq!(dr.src, Source::Cursor);
            assert!(!dr.toks.contains(&SENTINEL));
            assert_eq!(dr.toks, json[pos..pos + dr.toks.len()].to_vec());
            pos += dr.toks.len();
            if pos >= json.len() {
                // the view is exhausted: the bonus token comes from the model, not the source
                let mut pass = dr.toks.clone();
                pass.push(0x41);
                d.commit(&pass);
                break;
            }
            let mut pass = dr.toks.clone();
            pass.push(json[pos]);
            pos += 1;
            d.commit(&pass);
        }
        assert!(!d.locked(), "the view ended, nothing left to follow");
    }

    #[test]
    fn len_buckets_follow_the_governor_context_table() {
        assert_eq!([4, 6, 7, 9, 10, 15, 16, 400].map(len_bucket), [0, 0, 1, 1, 2, 2, 3, 3]);
        assert_eq!(len_bucket(0), 0);
    }
}
