//! Shadow views. Agents copy tool-result text in altered forms: inside a JSON string argument of a `write_file` or `edit`
//! call (escaped), and as diff lines (prefixed with `+`, a space or `-`). A raw-text automaton cannot match those, so one
//! extra automaton is built over the re-tokenized altered forms of the tool-result spans. Views are separated by
//! [`SENTINEL`], so a match can never run from one view into the next, and a draft never contains the sentinel.
//!
//! The tokenizer is a `&dyn Fn(&str) -> Vec<u32>` so this stays testable without the model's tokenizer. Tokenization of an
//! altered text at span boundaries is not identical to the model's own tokenization of its output; that costs a few tokens at
//! the start of each match and is why shadow matches need a higher minimum length than raw ones.

use std::fmt::Write as _;

use super::sam::{Sam, SENTINEL};

/// Budget for one prompt's shadow text (content tokens, all views together). When the server has no message roles (raw
/// completion) it passes the whole prompt as one span, and this keeps that bounded.
pub const MAX_SHADOW_TOKENS: usize = 32_768;

/// JSON string escaping as the model writes it inside a tool-call argument (the same as `serde_json`): backslash, quote,
/// `\n`, `\r`, `\t`, `\b`, `\f`, every other control character as `\u00xx`. Non-ASCII text is left as it is.
pub fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + s.len() / 8 + 2);
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(o, "\\u{:04x}", c as u32);
            }
            c => o.push(c),
        }
    }
    o
}

/// Every line of `s` prefixed with `prefix` (line breaks kept, so the view reads like the body of a unified diff).
pub fn diff_view(s: &str, prefix: char) -> String {
    let mut o = String::with_capacity(s.len() + s.len() / 16 + 2);
    for line in s.split_inclusive('\n') {
        o.push(prefix);
        o.push_str(line);
    }
    o
}

/// The four views of one span, in the order they are indexed: JSON-escaped, `+`, context (a single space), `-`.
pub fn views(text: &str) -> [String; 4] {
    [json_escape(text), diff_view(text, '+'), diff_view(text, ' '), diff_view(text, '-')]
}

/// The shadow token stream of `spans`: each view tokenized and followed by [`SENTINEL`]. At most `max_tokens` content tokens
/// in all (the view that reaches the budget is cut, later views and spans are dropped). Empty spans and empty views add nothing.
pub fn shadow_tokens(spans: &[&str], tokenize: &dyn Fn(&str) -> Vec<u32>, max_tokens: usize) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut content = 0usize;
    'spans: for span in spans {
        if span.is_empty() {
            continue;
        }
        for view in views(span) {
            if content >= max_tokens {
                break 'spans;
            }
            let mut t = tokenize(&view);
            t.retain(|&x| x != SENTINEL);
            t.truncate(max_tokens - content);
            if t.is_empty() {
                continue;
            }
            content += t.len();
            out.extend_from_slice(&t);
            out.push(SENTINEL);
        }
    }
    out
}

/// The shadow automaton over [`shadow_tokens`], or `None` when the spans produced no tokens.
pub fn build_shadow_sam(spans: &[&str], tokenize: &dyn Fn(&str) -> Vec<u32>, max_tokens: usize) -> Option<Sam> {
    let t = shadow_tokens(spans, tokenize, max_tokens);
    if t.is_empty() {
        return None;
    }
    let mut sam = Sam::new();
    sam.extend_all(&t);
    Some(sam)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suffix::testutil::Rng;

    /// one token per char: enough to test the views without a real tokenizer
    fn chars(s: &str) -> Vec<u32> {
        s.chars().map(|c| c as u32).collect()
    }

    const SRC: &str = "fn main() {\n    println!(\"hi\\n\");\n}\n";

    #[test]
    fn golden_views_of_a_rust_source_file() {
        let [json, plus, ctx, minus] = views(SRC);
        assert_eq!(json, r#"fn main() {\n    println!(\"hi\\n\");\n}\n"#);
        assert_eq!(plus, "+fn main() {\n+    println!(\"hi\\n\");\n+}\n");
        assert_eq!(ctx, " fn main() {\n     println!(\"hi\\n\");\n }\n");
        assert_eq!(minus, "-fn main() {\n-    println!(\"hi\\n\");\n-}\n");
    }

    #[test]
    fn json_escape_equals_serde_json_on_random_text() {
        let pool: Vec<char> = "ab \t\n\r\u{8}\u{c}\u{0}\u{1b}\u{1f}\"\\/{}é中😀\u{7f}".chars().collect();
        let mut rng = Rng(0x15_0AD);
        for _ in 0..3000 {
            let n = rng.below(40) as usize;
            let s: String = (0..n).map(|_| pool[rng.below(pool.len() as u64) as usize]).collect();
            let want = serde_json::to_string(&s).unwrap();
            assert_eq!(format!("\"{}\"", json_escape(&s)), want, "text {s:?}");
            // and the escape round-trips
            let back: String = serde_json::from_str(&format!("\"{}\"", json_escape(&s))).unwrap();
            assert_eq!(back, s);
        }
    }

    #[test]
    fn diff_views_handle_empty_blank_and_unterminated_lines() {
        assert_eq!(diff_view("", '+'), "");
        assert_eq!(diff_view("a", '+'), "+a");
        assert_eq!(diff_view("a\n", '-'), "-a\n");
        assert_eq!(diff_view("a\n\nb", ' '), " a\n \n b");
        assert_eq!(diff_view("\n", '+'), "+\n");
    }

    #[test]
    fn shadow_tokens_separate_every_view_with_one_sentinel() {
        let t = shadow_tokens(&["ab\n", "", "c"], &chars, 1000);
        let parts: Vec<&[u32]> = t.split(|&x| x == SENTINEL).collect();
        // 8 views (2 non-empty spans x 4) and a trailing empty piece after the last sentinel
        assert_eq!(parts.len(), 9);
        assert_eq!(parts[8], &[] as &[u32]);
        assert_eq!(t.iter().filter(|&&x| x == SENTINEL).count(), 8);
        let json: Vec<u32> = chars("ab\\n");
        assert_eq!(parts[0], &json[..]);
        assert_eq!(parts[1], &chars("+ab\n")[..]);
        assert_eq!(parts[4], &chars("c")[..]);
        assert_eq!(parts[5], &chars("+c")[..]);
        assert!(shadow_tokens(&[], &chars, 100).is_empty());
        assert!(shadow_tokens(&[""], &chars, 100).is_empty());
        assert!(build_shadow_sam(&[""], &chars, 100).is_none());
    }

    #[test]
    fn shadow_tokens_respect_the_budget_and_filter_the_sentinel() {
        let big = "x".repeat(500);
        let t = shadow_tokens(&[&big, &big], &chars, 700);
        let content = t.iter().filter(|&&x| x != SENTINEL).count();
        assert_eq!(content, 700, "the view that reaches the budget is cut, later ones dropped");
        assert!(t.len() <= 700 + 4);
        assert_eq!(*t.last().unwrap(), SENTINEL);
        // a tokenizer that leaks the sentinel cannot corrupt the separators
        let leaky = |_: &str| vec![1, SENTINEL, 2];
        let t = shadow_tokens(&["a"], &leaky, 100);
        assert_eq!(t, vec![1, 2, SENTINEL, 1, 2, SENTINEL, 1, 2, SENTINEL, 1, 2, SENTINEL]);
    }

    fn full_match(sam: &Sam, text: &str) -> usize {
        sam.walk_all(&chars(text)).len()
    }

    #[test]
    fn json_and_diff_forms_match_their_views() {
        let span = "let alpha = 1;\nlet beta = \"two\";\nlet gamma = 3;\n";
        let sam = build_shadow_sam(&[span], &chars, MAX_SHADOW_TOKENS).unwrap();
        // the model writes the file back as a JSON string argument
        let json = json_escape(span);
        assert_eq!(full_match(&sam, &json), json.chars().count());
        // and as diff lines
        for p in ['+', ' ', '-'] {
            let d = diff_view(span, p);
            assert_eq!(full_match(&sam, &d), d.chars().count(), "prefix {p:?}");
        }
        // a partial copy from the middle of the escaped text matches to its end
        let part = &json[10..40];
        assert_eq!(full_match(&sam, part), part.chars().count());
        // unrelated text barely matches
        assert!(full_match(&sam, "zzzzqqqqwwww") < 2);
    }

    #[test]
    fn matches_never_cross_a_view_boundary() {
        let span = "abcdef\nghijkl\n";
        let sam = build_shadow_sam(&[span], &chars, MAX_SHADOW_TOKENS).unwrap();
        // end of the JSON view followed by the start of the plus view: the text exists only across a sentinel
        let json = json_escape(span);
        let crossing = format!("{}{}", &json[json.len() - 6..], "+abcde");
        let len = full_match(&sam, &crossing);
        assert!(len <= 6, "crossing match must stop at the boundary, got {len}");
        let w = sam.walk_all(&chars(&json));
        let (ml, end) = sam.walk_source(w).unwrap();
        assert_eq!(ml, json.chars().count());
        assert!(sam.continuation(end, 20).is_empty(), "the view ends here, the next one must not leak in");
    }
}
