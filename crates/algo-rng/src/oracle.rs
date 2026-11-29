//! Spec-form reference implementations: the forever-oracle.
//!
//! Transcribed literally from the primary sources — SplitMix64 from
//! Steele, Lea & Flood 2014 (Table 8 line 3), Xorshift128+ from Vigna
//! 2014 in the chained shift form of the reference listing, PCG32's
//! `output_XSH_RR` from O'Neill's pcg_basic. The optimized forms must
//! produce bit-identical sequences (tests/props.rs). These are spec
//! forms, not optimized. Do not optimize this module.

/// Spec-form `SplitMix64` (Steele et al. 2014, Table 8 line 3).
#[derive(Debug, Clone, Copy)]
pub struct OracleSplitMix64 {
    /// Raw 64-bit state; the caller seeds it directly.
    pub state: u64,
}

impl OracleSplitMix64 {
    /// Next 64-bit output, exactly as the paper writes it.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Spec-form Xorshift128+ (Vigna 2014, chained `x ^= x << a; x ^= x >> b;
/// x ^= y ^ (y >> c)` listing form; the output sum is taken before the
/// state advances, exactly as the reference code orders it).
#[derive(Debug, Clone, Copy)]
pub struct OracleXorshift128Plus {
    /// First state word (`state[0]` in the reference listing).
    pub s0: u64,
    /// Second state word (`state[1]` in the reference listing).
    pub s1: u64,
}

impl OracleXorshift128Plus {
    /// Next 64-bit output, exactly as the reference listing writes it.
    #[must_use]
    pub fn next_u64(&mut self) -> u64 {
        let x = self.s0;
        let y = self.s1;
        let result = y.wrapping_add(x);
        self.s0 = y;
        let mut x = x;
        x ^= x << 23; // a
        x ^= x >> 17; // b
        x ^= y ^ (y >> 26); // c
        self.s1 = x;
        result
    }
}

/// Spec-form PCG32: LCG advance plus `output_XSH_RR` (O'Neill, `pcg_basic`).
#[derive(Debug, Clone, Copy)]
pub struct OraclePcg32 {
    /// Raw 64-bit LCG state.
    pub state: u64,
    /// Odd increment (`stream << 1 | 1`).
    pub inc: u64,
}

impl OraclePcg32 {
    /// Next 32-bit output, exactly as `pcg_basic` writes it.
    #[must_use]
    // the u64 -> u32 truncation IS the published output mixer
    #[allow(clippy::cast_possible_truncation)]
    pub fn next_u32(&mut self) -> u32 {
        let old_state = self.state;
        self.state = old_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.inc);
        let xorshifted = (((old_state >> 18) ^ old_state) >> 27) as u32;
        let rot = (old_state >> 59) as u32;
        (xorshifted >> rot) | (xorshifted << (rot.wrapping_neg() & 31))
    }
}
