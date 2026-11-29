//! Differential and edge-case properties: optimized forms vs the forever-oracle.

#![forbid(unsafe_code)]
// Tests are not hot paths: they bridge float strategies and are allowed to
// panic on failure. The lib target keeps every deny.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use algo_search::oracle::{naive_exact_search, naive_lower_bound, naive_upper_bound};
use algo_search::{exponential_search, lower_bound, upper_bound};
use proptest::prelude::*;

/// Finite floats sorted in the test after generation; targets below keep
/// full `any::<f64>()` coverage (including NaN/inf) for exact differential
/// agreement, since both sides share comparison semantics.
fn sorted_floats(len: usize) -> impl Strategy<Value = Vec<f64>> {
    proptest::collection::vec(any::<f64>(), len).prop_map(|mut xs| {
        xs.retain(|x| x.is_finite());
        xs.sort_by(f64::total_cmp);
        xs
    })
}

/// Deterministic probe set: NaN, infinities, in-range and out-of-range
/// finite targets — every comparison branch the docs promise.
fn probe_targets() -> Vec<f64> {
    vec![
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        -0.0,
        0.0,
        1.0,
        5.0,
        1234.0,
    ]
}

/// Differential assertion across every documented probe target.
fn check_all_targets(xs: &[f64]) {
    for target in probe_targets() {
        assert_eq!(lower_bound(xs, target), naive_lower_bound(xs, target));
        assert_eq!(upper_bound(xs, target), naive_upper_bound(xs, target));
        assert_eq!(
            exponential_search(xs, target),
            naive_exact_search(xs, target)
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    /// Bounds and exact search agree with the linear-scan oracle exactly
    /// (identical index, not merely a valid answer).
    #[test]
    fn search_matches_oracle(xs in sorted_floats(64), target in any::<f64>()) {
        prop_assert_eq!(lower_bound(&xs, target), naive_lower_bound(&xs, target));
        prop_assert_eq!(upper_bound(&xs, target), naive_upper_bound(&xs, target));
        prop_assert_eq!(exponential_search(&xs, target), naive_exact_search(&xs, target));
    }

    /// Same agreement for short slices, where the gallop window collapses.
    #[test]
    fn short_slices_match_oracle(xs in sorted_floats(3), target in any::<f64>()) {
        prop_assert_eq!(lower_bound(&xs, target), naive_lower_bound(&xs, target));
        prop_assert_eq!(upper_bound(&xs, target), naive_upper_bound(&xs, target));
        prop_assert_eq!(exponential_search(&xs, target), naive_exact_search(&xs, target));
    }
}

/// Empty slice: bounds are 0, exact search is None, at every probe target.
#[test]
fn empty_slice() {
    check_all_targets(&[]);
}

/// Single element: both neighbors and the hit itself resolve exactly.
#[test]
fn single_element() {
    check_all_targets(&[5.0]);
    assert_eq!(lower_bound(&[5.0], 4.0), 0);
    assert_eq!(lower_bound(&[5.0], 5.0), 0);
    assert_eq!(lower_bound(&[5.0], 6.0), 1);
    assert_eq!(upper_bound(&[5.0], 5.0), 1);
    assert_eq!(exponential_search(&[5.0], 5.0), Some(0));
    assert_eq!(exponential_search(&[5.0], 4.0), None);
}

/// All-equal elements: lower bound pins the front, upper bound the end.
#[test]
fn all_equal_elements() {
    let xs = vec![2.5; 16];
    assert_eq!(lower_bound(&xs, 2.5), 0);
    assert_eq!(upper_bound(&xs, 2.5), 16);
    assert_eq!(exponential_search(&xs, 2.5), Some(0));
    check_all_targets(&xs);
}

/// Target strictly below the range resolves to the front; above the range
/// resolves past the end (bounds) or None (exact).
#[test]
fn targets_outside_range() {
    let xs = vec![10.0, 20.0, 30.0];
    assert_eq!(lower_bound(&xs, -1.0), 0);
    assert_eq!(upper_bound(&xs, -1.0), 0);
    assert_eq!(exponential_search(&xs, -1.0), None);
    assert_eq!(lower_bound(&xs, 99.0), 3);
    assert_eq!(upper_bound(&xs, 99.0), 3);
    assert_eq!(exponential_search(&xs, 99.0), None);
    check_all_targets(&xs);
}

/// NaN targets resolve to the documented sentinels: bounds 0, exact None.
#[test]
fn nan_target_sentinels() {
    let xs = vec![1.0, 2.0, 3.0];
    assert_eq!(lower_bound(&xs, f64::NAN), 0);
    assert_eq!(upper_bound(&xs, f64::NAN), 0);
    assert_eq!(exponential_search(&xs, f64::NAN), None);
}
