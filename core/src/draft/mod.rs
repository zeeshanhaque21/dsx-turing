//! The single interface every drafter implements: the DSpark block drafter, DFly2, the dense HyperDFlash drafter and the
//! suffix-automaton adapter. Plain data and one trait, no CUDA: the GPU implementations live in the runner crates and name
//! their target model through [`Drafter::Target`], so this crate stays pure Rust and builds and tests anywhere.

use anyhow::Result;

/// What a drafter needs the target to capture while it runs a pass (the target copies these out at the capture site).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Tap {
    /// mean of the 4 hyper-connection streams entering layer L (the DSpark capture)
    HcMean(usize),
    /// gated residual reducer output, computed on the target GPU at the capture site
    HcGated(usize),
    /// post `hc_head` hidden state of the final layer
    LastHidden,
    /// per-row top-k of an index layer (DFly2)
    IndexerTopK(usize),
    /// read-only access to a layer's window ring
    Window(usize),
    /// read-only access to a KV source layer's compressed cache
    CompLatent(usize),
}

/// The full set of taps one drafter wants; the target unions the specs of all loaded drafters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TapSpec {
    pub taps: Vec<Tap>,
}

impl TapSpec {
    pub fn new(taps: impl IntoIterator<Item = Tap>) -> TapSpec {
        TapSpec { taps: taps.into_iter().collect() }
    }

    /// Union with another spec, keeping first-seen order and dropping duplicates.
    pub fn union(&self, other: &TapSpec) -> TapSpec {
        let mut taps = self.taps.clone();
        for t in &other.taps {
            if !taps.contains(t) {
                taps.push(*t);
            }
        }
        TapSpec { taps }
    }
}

/// How a drafter reports confidence. Confidence values are always LOGITS (log-odds that a draft position is accepted given
/// the earlier ones were): a drafter that has a probability supplies [`logit`] of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfKind {
    /// no per-position confidence; the governor uses its context-binned acceptance only
    None,
    /// main-model style top probability, supplied as a logit
    TopProb,
    /// already calibrated against acceptance by the governor's bins
    Calibrated,
    /// a learned confidence head's logit
    Head,
}

/// Static facts about a drafter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterCaps {
    /// "dspark" | "dfly2" | "hyper" | "sam"
    pub id: &'static str,
    /// anchor + drafts
    pub block_rows: usize,
    /// `block_rows - 1`
    pub max_k: usize,
    pub conf: ConfKind,
    pub vram_bytes: usize,
    /// reads the target's own KV, so the target's snapshot already rewinds what it reads (no `save` / `restore` needed)
    pub uses_target_kv: bool,
    pub needs_tokenizer: bool,
}

/// One draft request: `pos` is the last accepted position, `anchor` the token at it, `want` how many drafts are useful.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftQuery {
    pub pos: usize,
    pub anchor: u32,
    pub want: usize,
}

/// A finished draft: tokens, per-position confidence logits (empty when the drafter has none) and its wall time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DraftOut {
    pub toks: Vec<u32>,
    pub conf: Vec<f32>,
    pub ms: f64,
}

impl DraftOut {
    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }
}

/// The rows of a target pass that are final: rows `0..kept` of the pass that started at position `p0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassSpan {
    pub p0: usize,
    pub kept: usize,
}

impl PassSpan {
    /// position just after the last kept row
    pub fn end(&self) -> usize {
        self.p0 + self.kept
    }
}

/// Log-odds of a probability, clamped so a certain or impossible draft stays finite.
pub fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

/// What every drafter implements. `Target` is the model the drafter reads from (the GPU model in the runner crates, `()`
/// for lookup drafters that read nothing), so implementations need no shared dependency here.
pub trait Drafter {
    type Target: ?Sized;

    fn caps(&self) -> DrafterCaps;

    /// what the target must capture for this drafter
    fn taps(&self) -> TapSpec;

    /// after the target kept the rows of a pass: rows `0..s.kept` are final
    fn on_pass(&mut self, tgt: &Self::Target, s: PassSpan) -> Result<()>;

    fn on_prefill(&mut self, tgt: &Self::Target) -> Result<()>;

    fn draft(&mut self, tgt: &Self::Target, q: DraftQuery) -> Result<Option<DraftOut>>;

    /// Optional overlap with other work: start the draft and return `true` when one is in flight. The default starts nothing.
    fn draft_start(&mut self, _tgt: &Self::Target, _q: &DraftQuery) -> Result<bool> {
        Ok(false)
    }

    /// Finish what [`Drafter::draft_start`] started. When it returned `false` this runs the whole draft now.
    fn draft_finish(&mut self, tgt: &Self::Target, q: DraftQuery) -> Result<Option<DraftOut>> {
        self.draft(tgt, q)
    }

    /// the target went back to `from_pos`: drop everything the drafter holds at or after it
    fn rewind(&mut self, from_pos: usize);

    /// paired with the target's snapshot
    fn save(&mut self, tgt: &Self::Target) -> Result<()>;

    /// paired with the target's restore
    fn restore(&mut self, tgt: &Self::Target) -> Result<()>;

    /// between passes (expert cache swaps and the like)
    fn maintain(&mut self, _tgt: &Self::Target) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// a lookup drafter: reads nothing from the target, proposes the anchor repeated
    struct Echo {
        pos: usize,
        saved: Option<usize>,
    }

    impl Drafter for Echo {
        type Target = ();

        fn caps(&self) -> DrafterCaps {
            DrafterCaps {
                id: "sam",
                block_rows: 4,
                max_k: 3,
                conf: ConfKind::None,
                vram_bytes: 0,
                uses_target_kv: false,
                needs_tokenizer: true,
            }
        }
        fn taps(&self) -> TapSpec {
            TapSpec::default()
        }
        fn on_pass(&mut self, _: &(), s: PassSpan) -> Result<()> {
            self.pos = s.end();
            Ok(())
        }
        fn on_prefill(&mut self, _: &()) -> Result<()> {
            self.pos = 0;
            Ok(())
        }
        fn draft(&mut self, _: &(), q: DraftQuery) -> Result<Option<DraftOut>> {
            if q.want == 0 {
                return Ok(None);
            }
            Ok(Some(DraftOut { toks: vec![q.anchor; q.want.min(3)], conf: vec![], ms: 0.0 }))
        }
        fn draft_start(&mut self, _: &(), _: &DraftQuery) -> Result<bool> {
            Ok(true)
        }
        fn rewind(&mut self, from_pos: usize) {
            self.pos = self.pos.min(from_pos);
        }
        fn save(&mut self, _: &()) -> Result<()> {
            self.saved = Some(self.pos);
            Ok(())
        }
        fn restore(&mut self, _: &()) -> Result<()> {
            self.pos = self.saved.take().unwrap_or(0);
            Ok(())
        }
    }

    #[test]
    fn trait_is_object_safe_and_defaults_work() {
        let mut d: Box<dyn Drafter<Target = ()>> = Box::new(Echo { pos: 0, saved: None });
        assert_eq!(d.caps().max_k, d.caps().block_rows - 1);
        d.on_prefill(&()).unwrap();
        d.on_pass(&(), PassSpan { p0: 10, kept: 3 }).unwrap();
        d.save(&()).unwrap();
        d.rewind(5);
        d.restore(&()).unwrap();
        d.maintain(&()).unwrap();
        let q = DraftQuery { pos: 12, anchor: 7, want: 5 };
        assert!(d.draft_start(&(), &q).unwrap());
        let out = d.draft_finish(&(), q).unwrap().unwrap();
        assert_eq!(out.toks, vec![7, 7, 7]);
        assert_eq!(out.len(), 3);
        assert!(!out.is_empty());
        assert!(d.draft(&(), DraftQuery { pos: 0, anchor: 1, want: 0 }).unwrap().is_none());
    }

    #[test]
    fn default_draft_start_starts_nothing_and_finish_drafts() {
        struct Plain;
        impl Drafter for Plain {
            type Target = ();
            fn caps(&self) -> DrafterCaps {
                DrafterCaps {
                    id: "x",
                    block_rows: 2,
                    max_k: 1,
                    conf: ConfKind::Head,
                    vram_bytes: 1,
                    uses_target_kv: true,
                    needs_tokenizer: false,
                }
            }
            fn taps(&self) -> TapSpec {
                TapSpec::new([Tap::LastHidden])
            }
            fn on_pass(&mut self, _: &(), _: PassSpan) -> Result<()> {
                Ok(())
            }
            fn on_prefill(&mut self, _: &()) -> Result<()> {
                Ok(())
            }
            fn draft(&mut self, _: &(), q: DraftQuery) -> Result<Option<DraftOut>> {
                Ok(Some(DraftOut { toks: vec![q.anchor + 1], conf: vec![logit(0.9)], ms: 1.5 }))
            }
            fn rewind(&mut self, _: usize) {}
            fn save(&mut self, _: &()) -> Result<()> {
                Ok(())
            }
            fn restore(&mut self, _: &()) -> Result<()> {
                Ok(())
            }
        }
        let mut d = Plain;
        let q = DraftQuery { pos: 0, anchor: 41, want: 1 };
        assert!(!d.draft_start(&(), &q).unwrap());
        let out = d.draft_finish(&(), q).unwrap().unwrap();
        assert_eq!(out.toks, vec![42]);
        assert!((out.conf[0] - 2.1972).abs() < 1e-3);
    }

    #[test]
    fn tap_spec_union_keeps_order_and_drops_duplicates() {
        let a = TapSpec::new([Tap::HcMean(3), Tap::LastHidden]);
        let b = TapSpec::new([Tap::LastHidden, Tap::IndexerTopK(7), Tap::HcMean(3)]);
        assert_eq!(a.union(&b).taps, vec![Tap::HcMean(3), Tap::LastHidden, Tap::IndexerTopK(7)]);
        assert_eq!(a.union(&TapSpec::default()), a);
    }

    #[test]
    fn logit_is_finite_and_monotone() {
        assert!(logit(0.0).is_finite() && logit(1.0).is_finite());
        assert!(logit(0.2) < logit(0.5) && logit(0.5) < logit(0.8));
        assert!(logit(0.5).abs() < 1e-6);
        assert_eq!(PassSpan { p0: 4, kept: 3 }.end(), 7);
    }
}
