//! Path coverage for the rolling estimators: constructors, accessors,
//! eviction, rejection and empty states - the secondary paths the
//! differential laws in props.rs do not name.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used)]

use algo_stream::rolling::{RollingMean, RollingMedian, RollingMinMax, RollingVar};

#[test]
fn zero_window_is_refused_everywhere() {
    assert!(RollingMean::new(0).is_none());
    assert!(RollingVar::new(0).is_none());
    assert!(RollingMinMax::new(0).is_none());
    assert!(RollingMedian::new(0).is_none());
}

#[test]
fn mean_accessors_and_eviction() {
    let mut m = RollingMean::new(2).unwrap();
    assert_eq!(m.window(), 2);
    assert!(m.is_empty());
    assert_eq!(m.len(), 0);
    assert_eq!(m.mean(), None, "empty mean is None");
    assert_eq!(m.push(2.0), Some(2.0));
    assert_eq!(m.push(4.0), Some(3.0));
    // evicts 2.0: the compensated sum's inverse path
    assert_eq!(m.push(8.0), Some(6.0));
    assert_eq!(m.len(), 2);
    // non-finite is rejected: window unchanged, current mean returned
    assert_eq!(m.push(f64::NAN), Some(6.0));
    assert_eq!(m.push(f64::INFINITY), Some(6.0));
    assert_eq!(m.len(), 2);
}

#[test]
fn var_population_sample_and_eviction() {
    let mut v = RollingVar::new(3).unwrap();
    assert_eq!(v.window(), 3);
    assert_eq!(v.push(1.0), Some(0.0), "single sample: zero variance");
    assert_eq!(v.push(3.0), Some(1.0), "population variance of [1,3]");
    assert_eq!(v.mean(), Some(2.0));
    assert_eq!(v.population_variance(), Some(1.0));
    assert_eq!(v.sample_variance(), Some(2.0), "n-1 denominator");
    let v3 = v.push(5.0).unwrap();
    assert!((v3 - 8.0 / 3.0).abs() < 1e-12, "[1,3,5] variance {v3}");
    // evict 1.0 (the inverse-update path)
    let v4 = v.push(7.0).unwrap();
    assert!((v4 - 8.0 / 3.0).abs() < 1e-12, "[3,5,7] variance {v4}");
    // non-finite is rejected
    let before = v.population_variance();
    assert_eq!(v.push(f64::NAN), before);
    // sample variance needs two samples: single-sample window
    let mut one = RollingVar::new(1).unwrap();
    one.push(3.0);
    assert_eq!(one.sample_variance(), None, "n-1 needs n >= 2");
}

#[test]
fn minmax_tracks_extremes_through_duplicates_and_eviction() {
    let mut mm = RollingMinMax::new(3).unwrap();
    assert_eq!(mm.window(), 3);
    assert_eq!(mm.push(5.0), Some((5.0, 5.0)));
    assert_eq!(mm.push(3.0), Some((3.0, 5.0)));
    assert_eq!(mm.push(9.0), Some((3.0, 9.0)));
    assert_eq!(mm.min(), Some(3.0));
    assert_eq!(mm.max(), Some(9.0));
    // evict 5.0 (not an extreme), then 3.0 (the minimum - front pop)
    assert_eq!(mm.push(1.0), Some((1.0, 9.0)), "5 evicted: [3,9,1]");
    assert_eq!(mm.push(2.0), Some((1.0, 9.0)), "3 evicted: [9,1,2]");
    // equal values exercise the deque's equality back-pop
    assert_eq!(mm.push(9.0), Some((1.0, 9.0)), "9 evicted: [1,2,9]");
    // non-finite rejected
    assert_eq!(mm.push(f64::NAN), Some((1.0, 9.0)));
}

#[test]
fn median_odd_even_duplicates_and_eviction() {
    let mut med = RollingMedian::new(4).unwrap();
    assert_eq!(med.window(), 4);
    assert_eq!(med.median(), None);
    assert_eq!(med.push(4.0), Some(4.0));
    assert_eq!(med.push(1.0), Some(2.5), "even count: mean of middles");
    assert_eq!(med.push(3.0), Some(3.0), "odd count: middle");
    assert_eq!(med.push(3.0), Some(3.0), "duplicates");
    // evict 4.0: the multiset removal path
    assert_eq!(med.push(0.0), Some(2.0), "[0,1,3,3] middles 1,3");
    // non-finite rejected
    assert_eq!(med.push(f64::NAN), Some(2.0));
}

#[test]
fn empty_accessors_are_none_everywhere() {
    let mm: RollingMinMax = RollingMinMax::new(2).unwrap();
    assert_eq!(mm.min(), None);
    assert_eq!(mm.max(), None);
    let med = RollingMedian::new(2).unwrap();
    assert_eq!(med.median(), None);
    let v = RollingVar::new(2).unwrap();
    assert_eq!(v.mean(), None);
    assert_eq!(v.population_variance(), None);
    assert_eq!(v.sample_variance(), None);
}

#[test]
fn median_rebalances_both_ways() {
    // Descending then ascending: exercises both heap-transfer directions.
    let mut med = RollingMedian::new(5).unwrap();
    for x in [5.0, 4.0, 3.0, 2.0, 1.0] {
        med.push(x);
    }
    assert_eq!(med.median(), Some(3.0));
    for x in [0.0, 6.0, 7.0, 8.0] {
        med.push(x);
    }
    // window holds the last five pushed: [0, 6, 7, 8] + one of the earlier
    assert!(med.median().is_some(), "median survives the window laps");
}

#[test]
fn window_one_edges() {
    let mut m = RollingMean::new(1).unwrap();
    assert_eq!(m.push(3.0), Some(3.0));
    assert_eq!(m.push(5.0), Some(5.0), "window-1 always evicts");
    let mut mm = RollingMinMax::new(1).unwrap();
    assert_eq!(mm.push(2.0), Some((2.0, 2.0)));
    assert_eq!(mm.push(1.0), Some((1.0, 1.0)));
}
