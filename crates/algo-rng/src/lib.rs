//! Deterministic PRNGs: `SplitMix64`, Xorshift128+, PCG32.
//!
//! Canonical leaf for seeded deterministic randomness (layering L1, no
//! dependencies, `no_std`, no allocation). Every generator has a sealed
//! state (private fields), takes its seed explicitly at construction, and
//! is re-seedable: same seed, bit-identical sequence. There is no
//! `Default` on purpose — an implicit seed is a determinism bug.
//!
//! Hot path contract: no panics, no allocation, no syscalls, `no_std`.
//! The spec-form references live in [`oracle`] and are kept forever;
//! differential tests prove the optimized forms are bit-identical to them.

#![no_std]

/// The forever-oracle for differential testing: spec forms transcribed
/// from the primary sources, never optimized.
pub mod oracle;

#[cfg(kani)]
mod verify;

/// `SplitMix64` (Steele, Lea, Flood 2014, "Fast Splittable Pseudorandom
/// Number Generators", Table 8 line 3).
///
/// Not a stand-alone generator: its niche is seeding larger-state
/// generators from one 64-bit word. The well-known first output for seed
/// `0` is `0xE220_A839_7B1D_CDAF` (locked by tests/props.rs).
#[derive(Debug, Clone, Copy)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// New generator from an explicit 64-bit seed (the "golden gamma"
    /// itself is a valid seed).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Next 64-bit output. Ignoring the result still advances state, so
    /// `#[must_use]`: silently dropping draws breaks reproducibility.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Xorshift128+ (Vigna 2014, "Further scramblings of Marsaglia's
/// xorshift generators", the reference listing used by V8).
///
/// Seeding is restricted: the all-zero state is a fixed point with a
/// degenerate (all-zero) sequence, so [`Xorshift128Plus::new`] rejects it
/// with [`None`] rather than silently returning constant output.
#[derive(Debug, Clone, Copy)]
pub struct Xorshift128Plus {
    s0: u64,
    s1: u64,
}

impl Xorshift128Plus {
    /// New generator from a 128-bit seed pair. Returns [`None`] when both
    /// halves are zero: that state can never leave the zero fixed point.
    #[must_use]
    pub const fn new(state: [u64; 2]) -> Option<Self> {
        if state[0] == 0 && state[1] == 0 {
            None
        } else {
            Some(Self {
                s0: state[0],
                s1: state[1],
            })
        }
    }

    /// Next 64-bit output (sum scrambler over the shifted state).
    /// `#[must_use]`: silently dropping draws breaks reproducibility.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        let s0 = self.s0;
        let s1 = self.s1;
        let result = s0.wrapping_add(s1);
        self.s0 = s1;
        let mut s0_shifted = s0;
        s0_shifted ^= s0_shifted << 23;
        self.s1 = s0_shifted ^ s1 ^ (s0_shifted >> 17) ^ (s1 >> 26);
        result
    }
}

/// PCG XSH-RR 64/32 (O'Neill, "PCG: A Family of Simple Fast Space-Efficient
/// Statistically Good Algorithms for Random Number Generation").
///
/// 64-bit LCG state with the xorshift-random-rotate output mixer: the LCG
/// multiplier is the fixed constant `6364136223846793005`, the stream
/// selector becomes the odd increment `stream << 1 | 1`, and the output is
/// the high-quality low 32 bits of the state before advancement.
#[derive(Debug, Clone, Copy)]
pub struct Pcg32 {
    state: u64,
    inc: u64,
}

impl Pcg32 {
    /// New generator on an explicit LCG state and stream id. Distinct
    /// streams produce disjoint (uncorrelated) sequences.
    #[must_use]
    pub const fn new(state: u64, stream: u64) -> Self {
        Self {
            state,
            inc: (stream << 1) | 1,
        }
    }

    /// Next 32-bit output: XSH-RR mixer over the pre-advance state.
    /// `#[must_use]`: silently dropping draws breaks reproducibility.
    #[must_use]
    // the u64 -> u32 truncation below IS the PCG output mixer (the low
    // bits of the xorshifted state are the published output function)
    #[allow(clippy::cast_possible_truncation)]
    pub fn next_u32(&mut self) -> u32 {
        let old_state = self.state;
        self.state = old_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old_state >> 18) ^ old_state) >> 27) as u32;
        let rot = (old_state >> 59) as u32;
        xorshifted.rotate_right(rot)
    }
}
