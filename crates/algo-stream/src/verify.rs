//! Kani verification harnesses (A3 proof tier, model checking).
//!
//! The crate's rank-math contract — the ceil definition against the
//! linear-scan oracle, the refusal surfaces, rank monotonicity in q —
//! checked EXHAUSTIVELY over symbolic bounded inputs, which property
//! tests only sample. Run with `cargo kani` from the crate directory;
//! results are recorded in REQUIREMENTS.md.
//!
//! Bounds: fractions live in n ≤ 32, num ≤ 64, den ≤ 32 — wide
//! enough to reach both clamp ends and the `None` refusals (the
//! usize::MAX scale claim is separately locked by
//! `saturating_scale_reaches_the_max` in tests), slices ≤ 16 elements.
//! The fraction range was shrunk stepwise (1000 → 128 → 32) as the
//! oracle's linear unwind proved to be the solver bottleneck under
//! concurrent load; bounds recorded in REQUIREMENTS.md. Loop unwinds
//! are pinned per harness.
//!
//! Properties:
//! - P1 ceil semantics: `nearest_rank_index` agrees with the linear-scan
//!   oracle (smallest rank whose scaled value reaches the target) for
//!   symbolic fractions, and is an in-bounds index whenever `Some`.
//! - P2 float-q refusal: `nearest_rank_fraction` is `None` exactly for
//!   NaN, q outside [0, 1], or an empty slice — full symbolic q domain.
//! - P3 monotonicity: larger q never selects a smaller-ranked element
//!   of the same sorted slice (symbolic sorted slices, ≤ 16 elements).
//! - P4 ring FIFO: the wrapping ring agrees with a shift-based model.
#![allow(dead_code)]

use crate::nearest_rank_fraction;
use crate::nearest_rank_index;
use crate::oracle::naive_nearest_rank_index;
use core::cmp::Ordering;

/// P1: the integer rank math agrees with the linear-scan oracle —
/// exact ceil semantics, both clamp ends (`num == 0` -> index 0, any
/// fraction past 1 -> index n - 1), and the two `None` refusals — for
/// every fraction in the bounded symbolic range.
#[kani::proof]
#[kani::unwind(40)]
fn nearest_rank_index_matches_linear_scan_oracle() {
    let n: usize = kani::any();
    kani::assume(n <= 32);
    let num: usize = kani::any();
    kani::assume(num <= 64);
    let den: usize = kani::any();
    kani::assume(den <= 32);
    assert_eq!(
        nearest_rank_index(n, num, den),
        naive_nearest_rank_index(n, num, den),
        "the closed-form rank must be the linear scan"
    );
    if let Some(idx) = nearest_rank_index(n, num, den) {
        assert!(idx < n, "an answered rank is an in-bounds index");
    }
}

/// P2: the float-q form refuses exactly the out-of-contract inputs —
/// NaN, q < 0, q > 1, empty slice — and answers with an in-slice
/// element otherwise, for full-domain symbolic q.
#[kani::proof]
#[kani::unwind(20)]
fn nearest_rank_fraction_refuses_exactly_outside_the_unit_interval() {
    let mut vals = [0.0f64; 16];
    for slot in &mut vals {
        *slot = f64::from(kani::any::<i16>());
    }
    let len: usize = kani::any();
    kani::assume(len <= 16);
    let q: f64 = kani::any();
    let got = nearest_rank_fraction(&vals[..len], q);
    if q.is_nan() || q < 0.0 || q > 1.0 || len == 0 {
        assert!(
            got.is_none(),
            "NaN, out-of-interval q, and empty slices must refuse"
        );
    } else {
        assert!(
            got.is_some(),
            "in-contract q on a non-empty slice must answer"
        );
    }
}

/// P3: monotonicity — for symbolic q1 <= q2 in [0, 1] over the same
/// sorted slice, the larger q never selects a smaller-ranked element
/// (total_cmp order cannot decrease).
#[kani::proof]
#[kani::unwind(32)]
fn nearest_rank_fraction_is_monotone_in_q() {
    let mut vals = [0.0f64; 16];
    // sorted by construction: cumulative non-negative deltas, no sort
    // loop running symbolically
    let mut acc: i32 = -16;
    for slot in &mut vals {
        let delta = kani::any::<u8>();
        kani::assume(delta <= 8);
        acc += i32::from(delta);
        *slot = f64::from(acc);
    }
    let len: usize = kani::any();
    kani::assume(len >= 1 && len <= 16);
    let q1: f64 = kani::any();
    let q2: f64 = kani::any();
    kani::assume((0.0..=1.0).contains(&q1) && (0.0..=1.0).contains(&q2));
    kani::assume(q1 <= q2);
    if let (Some(v1), Some(v2)) = (
        nearest_rank_fraction(&vals[..len], q1),
        nearest_rank_fraction(&vals[..len], q2),
    ) {
        assert!(
            v1.total_cmp(v2) != Ordering::Greater,
            "larger q must never select a smaller-ranked element"
        );
    }
}

// ---------------------------------------------------------------------------
// Rolling-window estimators (Q2-2): the ring-index math at the wrap
// boundary. The ring is the only modular arithmetic in the crate; a FIFO
// model that shifts instead of wrapping is the independent reference.
// ---------------------------------------------------------------------------

use crate::rolling::Ring;

/// Ring capacity used by the rolling harnesses: small enough to exhaust
/// the wrap state space, large enough that the boundary is reached.
const RING_CAP: usize = 3;

/// P4: the wrapping ring is a FIFO across the wrap boundary. A symbolic
/// interleaving of pushes (i8-valued f64s, exactly representable) and pops
/// against a shift-based model with no modular arithmetic: evicted values,
/// popped values, length, and full contents agree after every operation.
#[kani::proof]
#[kani::unwind(12)]
fn ring_is_fifo_across_the_wrap() {
    let mut ring = Ring::with_capacity(RING_CAP);
    let mut model = [0.0f64; RING_CAP];
    let mut model_len = 0usize;
    for _ in 0..6 {
        let is_push: bool = kani::any();
        if is_push {
            let x = f64::from(kani::any::<i8>());
            let evicted = ring.push(x);
            let model_evicted = if model_len == RING_CAP {
                let oldest = model[0];
                for i in 1..RING_CAP {
                    model[i - 1] = model[i];
                }
                model[RING_CAP - 1] = x;
                Some(oldest)
            } else {
                model[model_len] = x;
                model_len += 1;
                None
            };
            assert_eq!(evicted, model_evicted, "eviction order is FIFO");
        } else {
            let popped = ring.pop();
            let model_popped = if model_len == 0 {
                None
            } else {
                let oldest = model[0];
                for i in 1..model_len {
                    model[i - 1] = model[i];
                }
                model_len -= 1;
                Some(oldest)
            };
            assert_eq!(popped, model_popped, "pop order is FIFO");
        }
        assert_eq!(ring.len(), model_len, "length tracks the model");
        assert_eq!(
            ring.oldest(),
            if model_len == 0 { None } else { Some(model[0]) }
        );
        for (k, value) in ring.iter().enumerate() {
            assert_eq!(value, model[k], "contents oldest -> newest");
        }
    }
}
