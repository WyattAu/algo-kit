//! Differential and edge-case properties: optimized forms vs the forever-oracle.

#![forbid(unsafe_code)]
// Tests are not hot paths: they bridge float strategies and are allowed to
// panic on failure. The lib target keeps every deny.
#![allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
#![allow(clippy::cast_precision_loss, clippy::cast_sign_loss)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Mutex;

use algo_search::oracle::{
    naive_exact_search, naive_lower_bound, naive_partition_point, naive_upper_bound,
};
use algo_search::{exponential_search, lower_bound, partition_point, upper_bound};

// proptest does not build for wasm (io-lanes 2026-12-13): the property block
// is native-only; the deterministic tests below still run under wasmtime.
#[cfg(not(target_family = "wasm"))]
use proptest::prelude::*;

/// Finite floats sorted in the test after generation; targets below keep
/// full `any::<f64>()` coverage (including NaN/inf) for exact differential
/// agreement, since both sides share comparison semantics.
#[cfg(not(target_family = "wasm"))]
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

#[cfg(not(target_family = "wasm"))]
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

/// `partition_point` over a virtual view agrees with the oracle linear scan
/// and with `slice::partition_point` on the materialized form. Predicate
/// polarity follows std: `true` answers form a prefix; the result is the
/// count of `true` answers.
#[test]
fn partition_point_matches_oracle_and_std() {
    fn exec(len: usize, boundary: usize) {
        // monotone predicate: `true` below `boundary`, `false` at and above
        let pred = |i: usize| i < boundary;
        let got = partition_point(len, pred);
        let oracle = naive_partition_point(len, |i| i < boundary);
        assert_eq!(got, oracle, "len {len} boundary {boundary}");
        // the materialized form must agree (std is the spec here)
        let fake: Vec<bool> = (0..len).map(|i| i < boundary).collect();
        assert_eq!(
            got,
            fake.partition_point(|&b| b),
            "std len {len} boundary {boundary}"
        );
    }
    // every boundary position at several sizes, plus the degenerate shapes
    for len in [0usize, 1, 2, 3, 7, 8, 31, 32, 63, 64, 100, 129] {
        for boundary in 0..=len {
            exec(len, boundary);
        }
    }
}

/// The probe never leaves `0..len`: a counting predicate catches any
/// out-of-range call (the accessor contract behind segment-buffer use).
#[test]
fn partition_point_probe_indices_stay_in_range() {
    for len in [1usize, 2, 5, 64, 1000] {
        let boundary = len / 2;
        let calls: Mutex<Vec<usize>> = Mutex::new(Vec::new());
        let got = partition_point(len, |i| {
            calls.lock().expect("no poison").push(i);
            i < boundary
        });
        assert_eq!(got, boundary);
        let calls = calls.into_inner().expect("no poison");
        assert!(
            calls.iter().all(|&i| i < len),
            "probe out of range in {calls:?}"
        );
        // sub-linear: at most log2(len) + 1 probes
        assert!(
            calls.len() <= (usize::BITS as usize).min(len.ilog2() as usize + 2),
            "too many probes ({}) for len {len}",
            calls.len()
        );
    }
}
