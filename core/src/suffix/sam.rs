//! Online suffix automaton over `u32` tokens. Construction is linear (O(1) amortized per token), `longest_repeat` is O(1)
//! and a [`Walk`] follows the longest suffix of a stream that occurs in the indexed text, one token at a time.

/// Separator between independent texts held in one automaton (shadow views). It is never a real token id, so no match
/// that consists of real tokens can run across it, and [`Sam::continuation`] never emits it.
pub const SENTINEL: u32 = u32::MAX;

/// Transitions of one state: sorted `(token, state)` pairs.
// ponytail: sorted Vec, insertion is O(degree). Root and very common tokens reach degrees in the thousands, which costs a
// memmove per new distinct token. Switch the high-degree states to a hash map if build time shows up in profiles.
#[derive(Clone, Default)]
struct SmallMap(Vec<(u32, u32)>);

impl SmallMap {
    fn get(&self, t: u32) -> Option<u32> {
        self.0.binary_search_by_key(&t, |e| e.0).ok().map(|i| self.0[i].1)
    }

    fn set(&mut self, t: u32, s: u32) {
        match self.0.binary_search_by_key(&t, |e| e.0) {
            Ok(i) => self.0[i].1 = s,
            Err(i) => self.0.insert(i, (t, s)),
        }
    }
}

#[derive(Clone)]
struct St {
    /// length of the longest string of this state
    len: u32,
    /// suffix link, -1 for the root
    link: i32,
    /// end position (token index) of the first occurrence of the state's strings
    first_end: u32,
    next: SmallMap,
}

/// Where a match walk stands: the state of the longest suffix seen so far that occurs in the automaton, and its length.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Walk {
    state: u32,
    len: u32,
}

impl Walk {
    /// length of the matched suffix (0 = nothing matches)
    pub fn len(&self) -> usize {
        self.len as usize
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Suffix automaton plus the token text it indexes. At most `u32::MAX` tokens.
#[derive(Clone)]
pub struct Sam {
    st: Vec<St>,
    last: u32,
    toks: Vec<u32>,
}

impl Default for Sam {
    fn default() -> Self {
        Sam::new()
    }
}

impl Sam {
    pub fn new() -> Sam {
        Sam { st: vec![St { len: 0, link: -1, first_end: 0, next: SmallMap::default() }], last: 0, toks: Vec::new() }
    }

    /// tokens indexed so far
    pub fn toks(&self) -> &[u32] {
        &self.toks
    }

    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    /// number of automaton states (at most `2 * len - 1` for `len >= 2`)
    pub fn states(&self) -> usize {
        self.st.len()
    }

    fn reset(&mut self) {
        self.st.clear();
        self.st.push(St { len: 0, link: -1, first_end: 0, next: SmallMap::default() });
        self.last = 0;
        self.toks.clear();
    }

    /// Append one token (online construction).
    pub fn extend(&mut self, t: u32) {
        let pos = self.toks.len() as u32;
        self.toks.push(t);
        let cur = self.st.len() as u32;
        let len = self.st[self.last as usize].len + 1;
        self.st.push(St { len, link: 0, first_end: pos, next: SmallMap::default() });
        let mut p = self.last as i32;
        while p >= 0 && self.st[p as usize].next.get(t).is_none() {
            self.st[p as usize].next.set(t, cur);
            p = self.st[p as usize].link;
        }
        if p < 0 {
            self.st[cur as usize].link = 0;
        } else {
            let q = self.st[p as usize].next.get(t).expect("the loop stopped on a state that has the transition");
            if self.st[p as usize].len + 1 == self.st[q as usize].len {
                self.st[cur as usize].link = q as i32;
            } else {
                // split q: the clone keeps q's transitions and first occurrence (its end positions are a superset of q's)
                let clone = self.st.len() as u32;
                let c = {
                    let qs = &self.st[q as usize];
                    St { len: self.st[p as usize].len + 1, link: qs.link, first_end: qs.first_end, next: qs.next.clone() }
                };
                self.st.push(c);
                while p >= 0 && self.st[p as usize].next.get(t) == Some(q) {
                    self.st[p as usize].next.set(t, clone);
                    p = self.st[p as usize].link;
                }
                self.st[q as usize].link = clone as i32;
                self.st[cur as usize].link = clone as i32;
            }
        }
        self.last = cur;
    }

    pub fn extend_all(&mut self, ts: &[u32]) {
        self.toks.reserve(ts.len());
        self.st.reserve(ts.len() * 2);
        for &t in ts {
            self.extend(t);
        }
    }

    /// The longest suffix of the text so far that also occurred earlier: `(match_len, source_end)` where `source_end` is the
    /// index of the last token of its FIRST occurrence (always before the current end). `link[last]` is the state of that
    /// suffix, so no query walk is needed.
    // ponytail: first occurrence, not the most recent. Recency tracking costs a suffix-link walk per extend; add it only if
    // the first-occurrence rule measurably loses on edits that touch repeated text.
    pub fn longest_repeat(&self) -> Option<(usize, usize)> {
        let l = self.st[self.last as usize].link;
        if l > 0 {
            let s = &self.st[l as usize];
            Some((s.len as usize, s.first_end as usize))
        } else {
            None
        }
    }

    /// Up to `k` tokens that follow the token at index `end`, stopping before a [`SENTINEL`].
    pub fn continuation(&self, end: usize, k: usize) -> &[u32] {
        let from = end.saturating_add(1).min(self.toks.len());
        let to = from.saturating_add(k).min(self.toks.len());
        let s = &self.toks[from..to];
        let n = s.iter().position(|&t| t == SENTINEL).unwrap_or(s.len());
        &s[..n]
    }

    /// Rewind: make the automaton index exactly `keep`. A pure extension of the current text only appends; anything else
    /// rebuilds from scratch (a suffix automaton cannot delete a suffix), about 20 ms per 100,000 tokens.
    // ponytail: rebuild on rewind; a persistent versioned automaton only if that rebuild shows up in profiles.
    pub fn truncate_rebuild(&mut self, keep: &[u32]) {
        let n = self.toks.len();
        if keep.len() >= n && keep[..n] == self.toks[..] {
            self.extend_all(&keep[n..]);
            return;
        }
        self.reset();
        self.extend_all(keep);
    }

    /// Advance a match walk by one token: the longest suffix of (stream so far + `t`) that occurs in the indexed text.
    /// Amortized O(1). A [`SENTINEL`] never matches.
    pub fn step(&self, w: Walk, t: u32) -> Walk {
        if t == SENTINEL || w.state as usize >= self.st.len() {
            return Walk::default();
        }
        let (mut s, mut l) = (w.state as usize, w.len);
        loop {
            if let Some(n) = self.st[s].next.get(t) {
                return Walk { state: n, len: l + 1 };
            }
            let link = self.st[s].link;
            if link < 0 {
                return Walk::default();
            }
            s = link as usize;
            l = self.st[s].len;
        }
    }

    /// Walk over a whole slice from the empty state.
    pub fn walk_all(&self, ts: &[u32]) -> Walk {
        ts.iter().fold(Walk::default(), |w, &t| self.step(w, t))
    }

    /// `(match_len, source_end)` of a walk: the index of the last token of the first occurrence of the matched suffix.
    pub fn walk_source(&self, w: Walk) -> Option<(usize, usize)> {
        if w.len == 0 || w.state as usize >= self.st.len() {
            return None;
        }
        Some((w.len as usize, self.st[w.state as usize].first_end as usize))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::suffix::testutil::Rng;

    fn random_string(rng: &mut Rng) -> Vec<u32> {
        let alpha = 2 + rng.below(3);
        let n = 1 + rng.below(48) as usize;
        (0..n).map(|_| rng.below(alpha) as u32).collect()
    }

    /// longest suffix of `s` that also ends earlier, with the earliest such end: O(n^2) brute force
    fn oracle_repeat(s: &[u32]) -> Option<(usize, usize)> {
        let n = s.len();
        if n < 2 {
            return None;
        }
        let (mut best_len, mut best_end) = (0, 0);
        for e in 0..n - 1 {
            let mut l = 0;
            while l <= e && s[e - l] == s[n - 1 - l] {
                l += 1;
            }
            if l > best_len {
                best_len = l;
                best_end = e;
            }
        }
        (best_len > 0).then_some((best_len, best_end))
    }

    #[test]
    fn longest_repeat_matches_brute_force_on_2000_random_strings() {
        let mut rng = Rng(0xD5C0_FFEE);
        for case in 0..2000 {
            let s = random_string(&mut rng);
            let mut sam = Sam::new();
            for (i, &t) in s.iter().enumerate() {
                sam.extend(t);
                assert_eq!(sam.longest_repeat(), oracle_repeat(&s[..=i]), "case {case}, prefix {:?}", &s[..=i]);
            }
            assert_eq!(sam.toks(), &s[..]);
            if s.len() >= 2 {
                assert!(sam.states() <= 2 * s.len(), "state bound, case {case}");
            }
        }
    }

    #[test]
    fn hand_cases() {
        let mut sam = Sam::new();
        assert_eq!(sam.longest_repeat(), None);
        sam.extend_all(&[1, 2, 3, 4, 1, 2, 3]);
        // suffix [1,2,3] first ended at index 2
        assert_eq!(sam.longest_repeat(), Some((3, 2)));
        assert_eq!(sam.continuation(2, 4), &[4, 1, 2, 3]);
        assert_eq!(sam.continuation(2, 2), &[4, 1]);
        // overlapping self copy
        let mut p = Sam::new();
        p.extend_all(&[7, 8, 7, 8, 7, 8]);
        assert_eq!(p.longest_repeat(), Some((4, 3)));
        // a fresh token has no repeat
        sam.extend(99);
        assert_eq!(sam.longest_repeat(), None);
    }

    #[test]
    fn continuation_is_bounded_and_stops_at_the_sentinel() {
        let mut sam = Sam::new();
        sam.extend_all(&[1, 2, 3, SENTINEL, 4, 5]);
        assert_eq!(sam.continuation(0, 10), &[2, 3]);
        assert_eq!(sam.continuation(2, 10), &[] as &[u32]);
        assert_eq!(sam.continuation(3, 10), &[4, 5]);
        assert_eq!(sam.continuation(5, 10), &[] as &[u32]);
        assert_eq!(sam.continuation(100, 10), &[] as &[u32]);
        assert_eq!(sam.continuation(usize::MAX, usize::MAX), &[] as &[u32]);
    }

    #[test]
    fn truncate_rebuild_equals_a_fresh_build_on_every_path() {
        let mut rng = Rng(7);
        for _ in 0..200 {
            let base = random_string(&mut rng);
            let mut sam = Sam::new();
            sam.extend_all(&base);
            // a different history: shorter prefix, same, extension, and an unrelated string
            let cut = rng.below(base.len() as u64 + 1) as usize;
            let mut ext = base.clone();
            ext.extend(random_string(&mut rng));
            for keep in [base[..cut].to_vec(), base.clone(), ext, random_string(&mut rng)] {
                let mut a = sam.clone();
                a.truncate_rebuild(&keep);
                let mut fresh = Sam::new();
                fresh.extend_all(&keep);
                assert_eq!(a.toks(), fresh.toks());
                assert_eq!(a.longest_repeat(), fresh.longest_repeat());
                assert_eq!(a.states(), fresh.states());
                // and it keeps working online afterwards
                a.extend(1);
                fresh.extend(1);
                assert_eq!(a.longest_repeat(), fresh.longest_repeat());
            }
        }
    }

    /// longest suffix of `q` that is a substring of `text`, with the earliest end of that substring in `text`
    fn oracle_walk(text: &[u32], q: &[u32]) -> Option<(usize, usize)> {
        for l in (1..=q.len()).rev() {
            let pat = &q[q.len() - l..];
            if let Some(s) = (0..=text.len().saturating_sub(l)).find(|&s| s + l <= text.len() && &text[s..s + l] == pat) {
                return Some((l, s + l - 1));
            }
        }
        None
    }

    #[test]
    fn walk_follows_the_longest_matching_suffix() {
        let mut rng = Rng(99);
        for case in 0..600 {
            let text = random_string(&mut rng);
            let q = random_string(&mut rng);
            let mut sam = Sam::new();
            sam.extend_all(&text);
            let mut w = Walk::default();
            for (i, &t) in q.iter().enumerate() {
                w = sam.step(w, t);
                assert_eq!(sam.walk_source(w), oracle_walk(&text, &q[..=i]), "case {case}, query prefix {:?}", &q[..=i]);
                assert_eq!(w.len(), sam.walk_source(w).map_or(0, |x| x.0));
            }
            assert_eq!(sam.walk_all(&q), w);
        }
    }

    #[test]
    fn sentinel_separates_texts() {
        let a = [1u32, 2, 3, 4];
        let b = [5u32, 6, 7, 8];
        // joined with a sentinel: a stream that crosses the boundary matches only the part after it
        let mut sep = Sam::new();
        sep.extend_all(&a);
        sep.extend(SENTINEL);
        sep.extend_all(&b);
        sep.extend(SENTINEL);
        let cross = [3u32, 4, 5, 6];
        let w = sep.walk_all(&cross);
        assert_eq!(sep.walk_source(w), Some((2, 6)), "only [5, 6] matches, ending at index 6 of the joined text");
        // joined without it the whole stream would match: the sentinel is what isolates the views
        let mut joined = Sam::new();
        joined.extend_all(&a);
        joined.extend_all(&b);
        assert_eq!(joined.walk_all(&cross).len(), 4);
        // a sentinel in the stream resets the walk and the automaton never emits it
        assert_eq!(sep.step(w, SENTINEL), Walk::default());
        let w = sep.walk_all(&[7, 8]);
        let (_, end) = sep.walk_source(w).unwrap();
        assert_eq!(sep.continuation(end, 5), &[] as &[u32]);
    }

    #[test]
    fn large_stream_builds_and_stays_within_the_state_bound() {
        let mut rng = Rng(5);
        // zipf-ish: small ids are common
        let s: Vec<u32> = (0..200_000)
            .map(|_| {
                let m = rng.below(4000) + 1;
                rng.below(m) as u32
            })
            .collect();
        let mut sam = Sam::new();
        sam.extend_all(&s);
        assert!(sam.states() < 2 * s.len());
        let (ml, end) = sam.longest_repeat().expect("a long random stream repeats");
        assert!(ml >= 1 && end + 1 < s.len());
        assert_eq!(&s[end + 1 - ml..=end], &s[s.len() - ml..]);
    }
}
