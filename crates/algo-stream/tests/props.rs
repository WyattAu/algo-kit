//! Differential properties: optimized index math vs the linear-scan
//! oracle, and value selection vs a sorted-copy reference.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use algo_stream::oracle::{
    naive_nearest_rank_index, naive_rolling_mean, naive_rolling_median, naive_rolling_minmax,
    naive_rolling_var_population, naive_rolling_var_sample,
};
use algo_stream::{
    nearest_rank, nearest_rank_fraction, nearest_rank_index, Ewma, RollingMean, RollingMedian,
    RollingMinMax, RollingVar,
};
use proptest::prelude::*;

/// Finite, dyadic sample values: exact in binary, so min/max/median
/// comparisons are exact and only the variance identity rounds.
fn finite_sample() -> impl Strategy<Value = f64> {
    (-1_000_000i32..=1_000_000).prop_map(|raw| f64::from(raw) / 128.0)
}

/// Tolerance for the compensated-sum estimators: relative to the
/// magnitude of the expected value, with an absolute floor.
fn close(got: f64, want: f64, rel: f64, what: &str) {
    let tol = rel * want.abs().max(1.0);
    assert!(
        (got - want).abs() <= tol,
        "{what}: got {got}, want {want} (tolerance {tol})"
    );
}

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

/// Rolling mean: the incremental compensated estimator tracks the naive
/// recompute at every push, including pushes past capacity (window wrap).
#[test]
fn rolling_mean_matches_naive_recompute() {
    proptest!(|(
        window in 1usize..16,
        samples in proptest::collection::vec(finite_sample(), 0..80),
    )| {
        let mut est = RollingMean::new(window).expect("window >= 1");
        let expected = naive_rolling_mean(&samples, window);
        for (i, (&x, want)) in samples.iter().zip(&expected).enumerate() {
            let got = est.push(x).expect("non-empty window");
            close(got, want.expect("non-empty window"), 1e-9, "rolling mean");
            assert_eq!(est.len(), (i + 1).min(window), "window occupancy");
        }
        assert_eq!(est.window(), window);
    });
}

/// Rolling variance: both denominators track the naive two-pass recompute
/// at every push, including pushes past capacity (window wrap).
#[test]
fn rolling_var_matches_naive_recompute() {
    proptest!(|(
        window in 1usize..16,
        samples in proptest::collection::vec(finite_sample(), 0..80),
    )| {
        let mut est = RollingVar::new(window).expect("window >= 1");
        let expected_pop = naive_rolling_var_population(&samples, window);
        let expected_sample = naive_rolling_var_sample(&samples, window);
        for (&x, (want_pop, want_sample)) in samples.iter().zip(expected_pop.iter().zip(&expected_sample)) {
            let got = est.push(x).expect("population variance over a non-empty window");
            close(got, want_pop.expect("non-empty window"), 1e-6, "population variance");
            match (est.sample_variance(), want_sample) {
                (Some(g), Some(w)) => close(g, *w, 1e-6, "sample variance"),
                (None, None) => {}
                other => panic!("sample variance disagreement: {other:?}"),
            }
            assert!(got >= 0.0, "variance is never negative");
        }
        assert_eq!(est.len(), samples.len().min(window));
    });
}

/// Rolling min/max: the monotonic deques agree exactly with a linear scan
/// per window, duplicates and window wrap included.
#[test]
fn rolling_minmax_matches_naive_scan() {
    proptest!(|(
        window in 1usize..16,
        samples in proptest::collection::vec(finite_sample(), 0..80),
    )| {
        let mut est = RollingMinMax::new(window).expect("window >= 1");
        let expected = naive_rolling_minmax(&samples, window);
        for (i, (&x, want)) in samples.iter().zip(&expected).enumerate() {
            let got = est.push(x).expect("non-empty window");
            assert_eq!(Some(got), *want, "min/max at sample {i}");
        }
    });
}

/// Rolling median: the two-multiset estimator agrees exactly with the
/// sorted-window reference, even/odd counts and window wrap included.
#[test]
fn rolling_median_matches_naive_sort() {
    proptest!(|(
        window in 1usize..16,
        samples in proptest::collection::vec(finite_sample(), 0..80),
    )| {
        let mut est = RollingMedian::new(window).expect("window >= 1");
        let expected = naive_rolling_median(&samples, window);
        for (i, (&x, want)) in samples.iter().zip(&expected).enumerate() {
            let got = est.push(x).expect("non-empty window");
            assert_eq!(Some(got), *want, "median at sample {i}");
        }
    });
}

/// EWMA: the re-exported estimator is bit-identical to the naive fold,
/// with the documented warmup (first sample initializes the value).
#[test]
fn ewma_matches_naive_fold() {
    proptest!(|(
        alpha in 0.01f64..1.0,
        samples in proptest::collection::vec(finite_sample(), 0..80),
    )| {
        let mut est = Ewma::new(alpha).expect("alpha in (0, 1)");
        let mut want: Option<f64> = None;
        for &x in &samples {
            est.push(x);
            want = Some(match want {
                None => x,
                Some(prev) => prev + alpha * (x - prev),
            });
            assert_eq!(est.value(), want, "warmup and decay contract");
        }
        assert_eq!(est.value(), want);
    });
}

/// The documented NaN policy: non-finite pushes are no-ops for every
/// estimator (the window and the estimate are unchanged).
#[test]
fn non_finite_samples_are_rejected() {
    let mut mean = RollingMean::new(4).expect("window >= 1");
    let mut var = RollingVar::new(4).expect("window >= 1");
    let mut minmax = RollingMinMax::new(4).expect("window >= 1");
    let mut median = RollingMedian::new(4).expect("window >= 1");
    let mut ewma = Ewma::new(0.5).expect("alpha in (0, 1)");
    for x in [1.0, 2.0, 3.0] {
        mean.push(x);
        var.push(x);
        minmax.push(x);
        median.push(x);
        ewma.push(x);
    }
    for poison in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(mean.push(poison), mean.mean(), "mean unchanged");
        assert_eq!(var.push(poison), var.population_variance(), "var unchanged");
        assert_eq!(minmax.push(poison), Some((1.0, 3.0)), "min/max unchanged");
        assert_eq!(median.push(poison), median.median(), "median unchanged");
        let before = ewma.value();
        ewma.push(poison);
        assert_eq!(ewma.value(), before, "ewma unchanged");
    }
    for est_len in [mean.len(), var.len(), minmax.len(), median.len()] {
        assert_eq!(est_len, 3, "poison never enters a window");
    }
}

/// Zero-capacity windows are refused at construction for every estimator.
#[test]
fn zero_window_is_refused() {
    assert!(RollingMean::new(0).is_none());
    assert!(RollingVar::new(0).is_none());
    assert!(RollingMinMax::new(0).is_none());
    assert!(RollingMedian::new(0).is_none());
}
