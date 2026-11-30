//! Differential properties: optimized index math vs the linear-scan
//! oracle, and value selection vs a sorted-copy reference.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use algo_stream::oracle::naive_nearest_rank_index;
use algo_stream::{nearest_rank, nearest_rank_fraction, nearest_rank_index};
use proptest::prelude::*;

/// Index math agrees with the linear-scan oracle across the full (n,
/// num, den) grid, including the saturation and clamp edges.
#[test]
fn index_matches_oracle_on_the_grid() {
    for n in [0usize, 1, 2, 3, 5, 8, 100, 4096] {
        for &(num, den) in &[
            (0, 100),
            (1, 2),
            (1, 1000),
            (50, 100),
            (99, 100),
            (999, 1_000),
            (100, 100),
            (150, 100),
            (1, 0),
            (0, 0),
        ] {
            assert_eq!(
                nearest_rank_index(n, num, den),
                naive_nearest_rank_index(n, num, den),
                "n={n} num={num} den={den}"
            );
        }
    }
}

/// Saturation: absurd scales still clamp into `[0, n)`.
#[test]
fn index_stays_in_bounds_under_saturation() {
    for n in [1usize, 2, 4096, usize::MAX] {
        let got = nearest_rank_index(n, usize::MAX, 2);
        match got {
            Some(idx) => assert!(idx < n, "idx {idx} out of range for n={n}"),
            None => assert_eq!(n, 0, "None only for n == 0"),
        }
    }
}

/// Value selection over random samples matches a sorted-copy reference
/// at every fraction, and is monotone in `num`.
#[test]
fn selection_matches_sorted_reference_and_is_monotone() {
    proptest!(|(vals in proptest::collection::vec(any::<f64>(), 1usize..64usize))| {
        let mut sorted = vals.clone();
        // total_cmp: a total order over f64 (the caller's sort contract)
        sorted.sort_by(f64::total_cmp);
        let fractions = [(1usize, 1000usize), (1, 2), (50, 100), (90, 100), (99, 100), (999, 1_000), (1, 1), (2, 1)];
        let mut prev_idx = 0usize;
        for &(num, den) in &fractions {
            let idx = nearest_rank_index(sorted.len(), num, den).expect("non-empty");
            // oracle: sort a copy and index (the definition)
            assert_eq!(
                sorted.get(idx),
                nearest_rank(&sorted, num, den),
                "num={num}/den={den}"
            );
            // selection is monotone in the fraction
            assert!(idx >= prev_idx, "monotone: {idx} < {prev_idx} at num={num}");
            prev_idx = idx;
        }
    });
}

/// The float-`q` form agrees with `ceil(q * n)` indexing on
/// representable fractions and stays monotone in `q`.
#[test]
fn fraction_form_is_monotone_in_q() {
    let sorted: Vec<f64> = (1..=100).map(f64::from).collect();
    let mut prev = 0.0;
    for i in 0..=100usize {
        #[allow(clippy::cast_precision_loss)] // q IS the float contract
        let q = i as f64 / 100.0;
        let got = nearest_rank_fraction(&sorted, q).expect("in-range q");
        assert!(*got >= prev, "monotone in q at {q}");
        prev = *got;
        // the definition: rank ceil(q*n), 1-based
        #[allow(clippy::cast_precision_loss)] // q IS the float contract
        let rank = (q * 100.0).ceil().clamp(1.0, 100.0);
        // exact: the samples ARE the integers 1..=100, so the selected
        // value equals the rank itself; float_cmp deny is met by abs-diff
        assert!(
            (*got - rank).abs() < 1e-9,
            "definition at q={q}: {got} vs {rank}"
        );
    }
}
