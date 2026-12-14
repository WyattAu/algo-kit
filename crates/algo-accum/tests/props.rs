//! Differential properties: optimized forms vs the forever-oracle.

#![forbid(unsafe_code)]
// Tests are not hot paths: they bridge integer/float strategies and are
// allowed to panic on failure. The lib target keeps every deny.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use algo_accum::oracle::{naive_moments, naive_sum};
use algo_accum::{kahan_sum, neumaier_sum, Ewma, Neumaier, Welford};

// proptest does not build for wasm (io-lanes 2026-12-13): the property block
// is native-only; the deterministic tests below still run under wasmtime.
#[cfg(not(target_family = "wasm"))]
use proptest::prelude::*;

/// Integer-valued f64s whose exact sum fits f64 mantissa: no rounding in
/// the reference, so accuracy comparisons are against ground truth.
#[cfg(not(target_family = "wasm"))]
fn int_floats(len: usize) -> impl Strategy<Value = Vec<f64>> {
    proptest::collection::vec((-1_000_000_i64..=1_000_000).prop_map(|x| x as f64), len)
}

#[cfg(not(target_family = "wasm"))]
proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Neumaier is exactly correct when the true sum is representable.
    #[test]
    fn neumaier_exact_on_integer_inputs(xs in int_floats(64)) {
        let exact: i128 = xs.iter().map(|x| *x as i128).sum();
        let got = neumaier_sum(xs.iter().copied());
        prop_assert!((got - exact as f64).abs() <= 1e-6, "neumaier {got} vs exact {exact}");
    }

    /// Neumaier never does worse than the naive fold (domination).
    #[test]
    fn neumaier_dominates_naive(xs in int_floats(64)) {
        let exact: i128 = xs.iter().map(|x| *x as i128).sum();
        let e = |v: f64| (v - exact as f64).abs();
        prop_assert!(e(neumaier_sum(xs.iter().copied())) <= e(naive_sum(xs.iter().copied())));
    }

    /// Kahan dominates naive too (weaker bound, same direction).
    #[test]
    fn kahan_dominates_naive(xs in int_floats(64)) {
        let exact: i128 = xs.iter().map(|x| *x as i128).sum();
        let e = |v: f64| (v - exact as f64).abs();
        prop_assert!(e(kahan_sum(xs.iter().copied())) <= e(naive_sum(xs.iter().copied())));
    }

    /// Welford agrees with the two-pass oracle within tolerance.
    #[test]
    fn welford_matches_two_pass(xs in int_floats(200)) {
        let mut w = Welford::new();
        for x in &xs {
            w.push(*x);
        }
        let (mean, var) = naive_moments(&xs).unwrap_or((f64::NAN, f64::NAN));
        prop_assert!((w.mean() - mean).abs() <= 1e-9 * mean.abs().max(1.0));
        if let Some(wv) = w.sample_variance() {
            prop_assert!((wv - var).abs() <= 1e-6 * var.abs().max(1.0));
        }
    }

    /// Non-finite observations are rejected; finite ones advance the count.
    #[test]
    fn welford_count_is_finite_only(bad in proptest::array::uniform4(any::<f64>()), xs in int_floats(8)) {
        let mut w = Welford::new();
        for x in &xs {
            w.push(*x);
        }
        let n = w.n();
        for x in bad {
            w.push(x); // arbitrary f64s include NaN/inf
        }
        let finite_bad = bad.iter().filter(|x| x.is_finite()).count() as u64;
        prop_assert_eq!(w.n(), n + finite_bad);
    }

    /// EWMA follows the signal direction and is seeded by its first value.
    #[test]
    fn ewma_direction(seed in -100.0..100.0, next in -100.0..100.0, alpha in 0.01..0.99) {
        let mut e = Ewma::new(alpha).expect("strategy keeps alpha inside (0, 1)");
        e.push(seed);
        prop_assert_eq!(e.value(), Some(seed));
        let before = e.value().expect("primed EWMA exposes a value");
        e.push(next);
        let after = e.value().expect("primed EWMA exposes a value");
        if next > before {
            prop_assert!(after > before, "up move must raise EWMA");
        } else if next < before {
            prop_assert!(after < before, "down move must lower EWMA");
        }
    }

    /// EWMA construction rejects alpha outside the open (0, 1) interval.
    #[test]
    fn ewma_rejects_bad_alpha(alpha in -2.0..3.0) {
        let expect_some = alpha > 0.0 && alpha < 1.0;
        prop_assert_eq!(Ewma::new(alpha).is_some(), expect_some);
    }
}

/// The incremental `Neumaier` struct agrees with the free fold bit-for-bit
/// on the same term sequence (they are one accumulator, two shapes).
#[test]
fn neumaier_struct_matches_fold() {
    for n in [0usize, 1, 7, 100, 1000] {
        let xs: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0).recip()).collect();
        let folded = neumaier_sum(xs.iter().copied());
        let mut acc = Neumaier::new();
        for x in &xs {
            acc.push(*x);
        }
        // bit-for-bit equality is the property: one algorithm, two shapes
        #[allow(clippy::float_cmp)] // exactness IS the contract here
        let same = folded == acc.total();
        assert!(same, "n={n}");
    }
}

/// The adversarial magnitude pattern from the survey (huge + tiny
/// alternating, the GARCH/Pearson shape): the struct form dominates naive.
#[test]
fn neumaier_struct_dominates_naive_on_mixed_magnitudes() {
    let xs: Vec<f64> = (0..1024)
        .map(|i| {
            if i % 2 == 0 {
                1e12 + f64::from(i as u16)
            } else {
                1e-3 * f64::from((i % 7) as u16 + 1)
            }
        })
        .collect();
    let exact_scaled: i128 = (0..1024_i128)
        .map(|i| {
            if i % 2 == 0 {
                (1_000_000_000_000_i128 + i) * 1000
            } else {
                (i % 7 + 1).abs()
            }
        })
        .sum();
    let exact = exact_scaled as f64 / 1000.0;
    let mut acc = Neumaier::new();
    for x in &xs {
        acc.push(*x);
    }
    let naive = naive_sum(xs.iter().copied());
    assert!(
        (acc.total() - exact).abs() < (naive - exact).abs(),
        "struct {} vs naive {} vs exact {exact}",
        acc.total(),
        naive
    );
}
