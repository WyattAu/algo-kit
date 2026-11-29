//! Known-vector and bit-identical differential properties against the
//! forever-oracle.

#![forbid(unsafe_code)]
// Tests are not hot paths: they are allowed to panic on failure. The lib
// target keeps every deny.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use algo_rng::oracle::{OraclePcg32, OracleSplitMix64, OracleXorshift128Plus};
use algo_rng::{Pcg32, SplitMix64, Xorshift128Plus};
use proptest::prelude::*;

/// Non-zero seed pair: the only shape `Xorshift128Plus::new` rejects.
fn live_xorshift_seeds() -> impl Strategy<Value = (u64, u64)> {
    (any::<u64>(), any::<u64>()).prop_filter("all-zero state is a fixed point", |(a, b)| {
        *a != 0 || *b != 0
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// SplitMix64 must be bit-identical to the spec form over 1000 draws.
    #[test]
    fn splitmix64_bit_identical(seed in any::<u64>()) {
        let mut opt = SplitMix64::new(seed);
        let mut spec = OracleSplitMix64 { state: seed };
        for _ in 0..1000 {
            prop_assert_eq!(opt.next_u64(), spec.next_u64());
        }
    }

    /// Xorshift128+ must be bit-identical to the spec form over 1000 draws.
    #[test]
    fn xorshift128p_bit_identical(seeds in live_xorshift_seeds()) {
        // Unwrap ONCE before the loop: the generator is Copy, so calling
        // `new(...).expect()` per draw would rewind it every iteration.
        let mut opt = Xorshift128Plus::new([seeds.0, seeds.1]).expect("seed pair is non-zero");
        let mut spec = OracleXorshift128Plus { s0: seeds.0, s1: seeds.1 };
        for _ in 0..1000 {
            prop_assert_eq!(opt.next_u64(), spec.next_u64());
        }
    }

    /// PCG32 must be bit-identical to the spec form over 1000 draws.
    #[test]
    fn pcg32_bit_identical(state in any::<u64>(), stream in any::<u64>()) {
        let mut opt = Pcg32::new(state, stream);
        let mut spec = OraclePcg32 { state, inc: (stream << 1) | 1 };
        for _ in 0..1000 {
            prop_assert_eq!(opt.next_u32(), spec.next_u32());
        }
    }
}

/// `SplitMix64` published vectors: the widely-cited first output for seed 0
/// (`0xE220_A839_7B1D_CDAF`) anchors the implementation to the literature;
/// the golden-gamma-seed sequence is cross-checked against the oracle (the
/// authority where no published table is certain).
#[test]
fn splitmix64_known_vectors() {
    let golden_gamma = 0x9E37_79B9_7F4A_7C15;
    let expected_seed0 = [
        0xE220_A839_7B1D_CDAF,
        0x6E78_9E6A_A1B9_65F4,
        0x06C4_5D18_8009_454F,
        0xF88B_B8A8_724C_81EC,
    ];
    let mut g = SplitMix64::new(0);
    for expected in expected_seed0 {
        assert_eq!(g.next_u64(), expected);
    }
    let expected_gamma = [
        0x6E78_9E6A_A1B9_65F4,
        0x06C4_5D18_8009_454F,
        0xF88B_B8A8_724C_81EC,
        0x1B39_896A_51A8_749B,
    ];
    let mut g = SplitMix64::new(golden_gamma);
    let mut spec = OracleSplitMix64 {
        state: golden_gamma,
    };
    for expected in expected_gamma {
        let got = g.next_u64();
        assert_eq!(got, expected);
        assert_eq!(got, spec.next_u64());
    }
}

/// Xorshift128+ vector for seed `[0x1234_5678, 0x9ABC_DEF0]`, verified
/// empirically against the oracle (the authority); no constant table for
/// this pair exists in the 2014 paper itself.
#[test]
fn xorshift128p_known_vector() {
    let seeds = [0x1234_5678u64, 0x9ABC_DEF0u64];
    let expected = [
        0xACF1_3568,
        0x0009_1A2F_D459_FEA4,
        0x004D_5E95_AFED_DB88,
        0x1815_DF72_E4DD_8807,
    ];
    let mut g = Xorshift128Plus::new(seeds).expect("seed pair is non-zero");
    let mut spec = OracleXorshift128Plus {
        s0: seeds[0],
        s1: seeds[1],
    };
    for want in expected {
        let got = g.next_u64();
        assert_eq!(got, want);
        assert_eq!(got, spec.next_u64());
    }
}

/// PCG32 vector on O'Neill's documented default state/stream pair from
/// pcg32 demos, verified empirically against the oracle.
#[test]
fn pcg32_known_vector() {
    let state = 0x853C_49E6_748F_EA9Bu64;
    let stream = 0xDA3E_39CB_94B9_5BDBu64;
    let expected = [0x152C_A78D, 0xCE1C_14DC, 0x9EAA_0CC8, 0x74E5_339C];
    let mut g = Pcg32::new(state, stream);
    let mut spec = OraclePcg32 {
        state,
        inc: (stream << 1) | 1,
    };
    for want in expected {
        let got = g.next_u32();
        assert_eq!(got, want);
        assert_eq!(got, spec.next_u32());
    }
}

/// Same seed, two instances, 100 draws: identical sequences for all three
/// generators (re-seedability is the crate's reason to exist).
#[test]
fn seeding_is_deterministic() {
    let mut a = SplitMix64::new(42);
    let mut b = SplitMix64::new(42);
    for _ in 0..100 {
        assert_eq!(a.next_u64(), b.next_u64());
    }

    let seeds = [0xDEAD_BEEFu64, 0x0123_4567u64];
    let mut a = Xorshift128Plus::new(seeds).expect("seed pair is non-zero");
    let mut b = Xorshift128Plus::new(seeds).expect("seed pair is non-zero");
    for _ in 0..100 {
        assert_eq!(a.next_u64(), b.next_u64());
    }

    let mut a = Pcg32::new(0xCAFE, 0xBABE);
    let mut b = Pcg32::new(0xCAFE, 0xBABE);
    for _ in 0..100 {
        assert_eq!(a.next_u32(), b.next_u32());
    }
}

/// The all-zero Xorshift128+ state is rejected with `None` (documented
/// fixed point), while any non-zero pair is accepted.
#[test]
fn all_zero_xorshift_rejected() {
    assert!(Xorshift128Plus::new([0, 0]).is_none());
    assert!(Xorshift128Plus::new([1, 0]).is_some());
    assert!(Xorshift128Plus::new([0, 1]).is_some());
}
