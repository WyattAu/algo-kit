//! Kani verification harnesses (A3 proof tier, model checking).
//!
//! The crate's hot-path contract — no panics, index-for-index oracle
//! agreement, the monotone-predicate call discipline — checked
//! EXHAUSTIVELY over symbolic inputs, which property tests only sample.
//! Run with `cargo kani` from the crate directory; results are recorded
//! in REQUIREMENTS.md.
//!
//! Domain: slices are sorted ascending over finite values — the crate's
//! claimed differential domain (tests/props.rs `sorted_floats` filters
//! non-finite elements before sorting). Targets are full `f64`
//! (NaN/infinities included), exercising the documented NaN sentinels.
//! Slices are bounded to 16 elements so each `cargo kani` run stays
//! minutes-scale; the branchless loops are length-independent, so the
//! bound covers the algorithm shape, not just samples of it.
//!
//! Properties:
//! - P1 totality + bounds agreement: `lower_bound`/`upper_bound` never
//!   panic and agree with the linear-scan oracle, full-domain targets.
//! - P2 exact-match agreement: `exponential_search` returns the oracle's
//!   leftmost match (`Some` iff present, same index).
//! - P3 partition discipline: `partition_point` agrees with the linear
//!   scan on the monotone predicate family and only ever probes
//!   `0..len`.
#![allow(dead_code)]

use crate::oracle::{
    naive_exact_search, naive_lower_bound, naive_partition_point, naive_upper_bound,
};
use crate::{exponential_search, lower_bound, partition_point, upper_bound};

/// A sorted symbolic slice: non-decreasing grid-valued f64s built from
/// cumulative non-negative deltas — sorted by construction, so no sort
/// loop runs symbolically (that unwind dominated the solve). Values are
/// small integers (cheap float comparisons); duplicates occur, which is
/// wanted: duplicate handling is part of the bounds contract.
fn any_sorted_slice() -> ([f64; 16], usize) {
    let mut vals = [0.0f64; 16];
    let mut acc: i32 = -16;
    for slot in &mut vals {
        let delta = kani::any::<u8>();
        kani::assume(delta <= 8);
        acc += i32::from(delta);
        *slot = f64::from(acc);
    }
    let len: usize = kani::any();
    kani::assume(len <= 16);
    (vals, len)
}

/// P1: bounds never panic and agree index-for-index with the linear
/// scan — exhaustive over sorted finite slices with full-domain targets
/// (NaN/infinities included: the sentinel behavior is part of the
/// contract).
#[kani::proof]
#[kani::unwind(32)]
fn bounds_match_linear_scan_oracle() {
    let (vals, len) = any_sorted_slice();
    let xs = &vals[..len];
    let target: f64 = kani::any();
    assert_eq!(
        lower_bound(xs, target),
        naive_lower_bound(xs, target),
        "lower_bound must be the linear scan"
    );
    assert_eq!(
        upper_bound(xs, target),
        naive_upper_bound(xs, target),
        "upper_bound must be the linear scan"
    );
}

/// P2: exact match agrees with the oracle — leftmost `Some(idx)` with
/// `xs[idx] == target`, `None` when absent — covering the gallop-window
/// collapse on short slices symbolically. Domain is 8 elements:
/// the gallop front-clusters, and the 16-element symbolic loop bodies
/// blew the minutes-scale per-harness budget (bound recorded in
/// REQUIREMENTS.md).
#[kani::proof]
#[kani::unwind(20)]
fn exact_search_matches_linear_scan_oracle() {
    let mut vals = [0.0f64; 8];
    let mut acc: i32 = -8;
    for slot in &mut vals {
        let delta = kani::any::<u8>();
        kani::assume(delta <= 8);
        acc += i32::from(delta);
        *slot = f64::from(acc);
    }
    let len: usize = kani::any();
    kani::assume(len <= 8);
    let xs = &vals[..len];
    let target: f64 = kani::any();
    assert_eq!(
        exponential_search(xs, target),
        naive_exact_search(xs, target),
        "exponential_search must be the linear scan"
    );
}

/// P3: the branchless partition point agrees with the linear scan for
/// the canonical monotone predicate family (prefix-true at symbolic
/// split k) and only ever probes indices inside `0..len` — the
/// documented call discipline, asserted inside the predicate itself so
/// any out-of-range probe is a verification failure.
#[kani::proof]
#[kani::unwind(32)]
fn partition_point_matches_linear_scan_oracle() {
    let len: usize = kani::any();
    kani::assume(len <= 16);
    let k: usize = kani::any();
    kani::assume(k <= len);
    let got = partition_point(len, |i| {
        assert!(i < len, "partition_point must only probe 0..len");
        i < k
    });
    assert_eq!(
        got,
        naive_partition_point(len, |i| i < k),
        "partition_point must be the linear scan"
    );
    assert!(got <= len, "the result is an in-bounds insertion point");
}
