//! Zero-VRAM lookup drafting: an online suffix automaton over the token stream ([`sam`]), JSON-escaped and diff-prefixed
//! "shadow" views of tool-result text ([`shadow`]) and the SuffixDrafter v5 source ladder that combines them ([`drafter`]).
//! Pure Rust, CPU only, microseconds per step, so it never touches the pinned CPU expert worker pool.

pub mod drafter;
pub mod sam;
pub mod shadow;

pub use drafter::{Draft, Source, SuffixDrafter};
pub use sam::{Sam, Walk, SENTINEL};

/// Deterministic generator for the unit tests (the crate has no `rand` dev-dependency).
#[cfg(test)]
pub(crate) mod testutil {
    pub struct Rng(pub u64);

    impl Rng {
        pub fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        /// uniform in `0..n`
        pub fn below(&mut self, n: u64) -> u64 {
            self.next_u64() % n
        }
    }
}
