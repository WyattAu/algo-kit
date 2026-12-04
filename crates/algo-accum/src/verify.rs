//! Kani verification harnesses (A3 proof tier, model checking).
//!
//! The crate's accuracy contract — exact compensated sums on
//! representable inputs, Welford within documented tolerance of the
//! two-pass oracle, the non-finite poison guards, and the Some/None
//! construction surfaces — checked EXHAUSTIVELY over symbolic bounded
//! inputs, which property tests only sample. Run with `cargo kani`
//! from the crate directory; results are recorded in REQUIREMENTS.md.
//!
//! Bounds: sums are 4-term shapes with the first two terms symbolic
//! (integer-valued f64s, so the exact integer sum is ground truth and
//! every partial sum stays under the 2^53 mantissa); Welford is a
//! 3-term unit-magnitude shape with two symbolic terms. Wider symbolic
//! widths and lengths stalled CBMC's witness extraction on the loaded
//! workstation (verified stepwise down from 8-term/6-term first
//! attempts); the bounds are recorded in REQUIREMENTS.md and each
//! shrink was itself verified before adoption.
//!
//! Properties:
//! - P1 exactness: `kahan_sum`/`neumaier_sum` equal the exact sum on
//!   bounded integer-valued addends, and the incremental `Neumaier`
//!   struct matches the free fold bit-for-bit.
//! - P2 guard totality: non-finite pushes are no-ops for `Welford` and
//!   `Ewma` (the documented poison guard), for full-domain symbolic
//!   inputs; empty/identity surfaces refuse exactly as documented.
//! - P3 construction contract: `Ewma::new`/`Ewma::half_life` are `Some`
//!   iff alpha is finite and inside (0, 1), full alpha domain.
//! - P4 Welford agreement: running mean and sample variance agree with
//!   the two-pass oracle within the documented tolerances on bounded
//!   unit-magnitude inputs.
#![allow(dead_code)]

use crate::oracle::naive_moments;
use crate::{kahan_sum, neumaier_sum, Ewma, Neumaier, Welford};

/// P1: on bounded integer-valued addends the compensated sums are exact
/// (the reference is ground truth: every partial sum is an integer
/// under the 2^53 mantissa), the incremental struct is bit-identical to
/// the free fold, and the empty accumulator is the additive identity.
/// Domain: 4 terms of |x| <= 128, first two symbolic (symbolic widths
/// beyond two terms stalled CBMC's witness extraction — bound
/// recorded in REQUIREMENTS.md).
#[kani::proof]
#[kani::unwind(6)]
fn compensated_sums_are_exact_on_integer_addends() {
    let r1: i8 = kani::any();
    let r2: i8 = kani::any();
    let raws = [r1, r2, 0i8, 0]; // 4-term shape, first two terms symbolic
                                 // (three symbolic terms exceed the minutes-scale budget on the
                                 // loaded workstation — bound recorded in REQUIREMENTS.md)
    let mut exact: i64 = 0;
    for raw in &raws {
        exact += i64::from(*raw);
    }
    // |exact| <= 4 * 128: the i64 -> f64 cast is exact here.
    #[allow(clippy::cast_precision_loss)]
    let expected = exact as f64;
    // direct literal: core::array::from_fn unwinds through a helper loop
    let xs = [
        f64::from(raws[0]),
        f64::from(raws[1]),
        f64::from(raws[2]),
        f64::from(raws[3]),
    ];
    let folded = neumaier_sum(xs.iter().copied());
    assert!(
        (folded - expected).abs() <= 1e-6,
        "neumaier fold must equal the exact sum on representable inputs"
    );
    let kahan = kahan_sum(xs.iter().copied());
    assert!(
        (kahan - expected).abs() <= 1e-6,
        "kahan fold must equal the exact sum on representable inputs"
    );
    let mut acc = Neumaier::new();
    for x in &xs {
        acc.push(*x);
    }
    // bit-for-bit equality is the property: one accumulator, two shapes
    assert_eq!(acc.total(), folded, "struct and fold must agree exactly");
    assert_eq!(
        Neumaier::new().total(),
        0.0,
        "the empty accumulator is the additive identity"
    );
}

/// P2: the poison guard — full-domain symbolic pushes. A non-finite
/// value must be a no-op (Welford stays empty, Ewma stays unprimed); a
/// finite first push must initialize the state exactly; and the
/// variance surface must refuse below two samples.
#[kani::proof]
#[kani::unwind(8)]
fn poison_guards_and_option_surfaces() {
    let x: f64 = kani::any();
    let mut w = Welford::new();
    assert_eq!(w.n(), 0, "a new accumulator is empty");
    assert_eq!(w.mean(), 0.0, "an empty accumulator reads mean 0.0");
    assert!(
        w.sample_variance().is_none(),
        "sample variance must refuse below two samples"
    );
    assert!(
        w.population_variance().is_none(),
        "population variance must refuse when empty"
    );
    w.push(x);
    if x.is_finite() {
        assert_eq!(w.n(), 1, "a finite push counts exactly once");
        assert_eq!(
            w.mean(),
            x,
            "the first push must initialize the mean exactly"
        );
        assert!(
            w.sample_variance().is_none(),
            "sample variance still refuses at one sample"
        );
        assert_eq!(
            w.population_variance(),
            Some(0.0),
            "one sample: zero spread"
        );
    } else {
        assert_eq!(w.n(), 0, "a poisoned push must be a no-op");
        assert_eq!(w.mean(), 0.0, "a poisoned push must not touch the mean");
    }
    let mut e = Ewma::new(0.5).expect("0.5 is inside (0, 1)");
    e.push(x);
    if x.is_finite() {
        assert_eq!(e.value(), Some(x), "the first push must initialize exactly");
    } else {
        assert_eq!(e.value(), None, "a poisoned push must be a no-op");
    }
}

/// P3: construction is `Some` exactly for finite alpha in (0, 1) —
/// full symbolic alpha domain, NaN and both infinities included. The
/// half-life refusal is checked on the out-of-contract side only, so
/// `libm::log` never runs symbolically (it would dominate the solve).
#[kani::proof]
#[kani::unwind(8)]
fn ewma_construction_is_some_exactly_inside_the_open_interval() {
    let alpha: f64 = kani::any();
    let expect_some = alpha > 0.0 && alpha < 1.0 && alpha.is_finite();
    assert_eq!(
        Ewma::new(alpha).is_some(),
        expect_some,
        "Ewma::new must be Some iff alpha is finite and in (0, 1)"
    );
    if !expect_some {
        assert!(
            Ewma::half_life(alpha).is_none(),
            "half_life must refuse wherever new refuses"
        );
    }
}

/// P4: Welford agrees with the two-pass oracle within the documented
/// tolerances (mean: 1e-9 * max(1, |mean|); variance: 1e-6 *
/// max(1, |var|)) on bounded unit-magnitude symbolic inputs —
/// exhaustively, not just for sampled inputs. Domain: 3 terms of
/// |x| <= 1, first two symbolic — 3 is the rounding-stressful length
/// (the divisor 3 is inexact in binary); wider symbolic widths stalled
/// CBMC's witness extraction (bound recorded in REQUIREMENTS.md).
#[kani::proof]
#[kani::unwind(6)]
fn welford_matches_two_pass_oracle_on_unit_inputs() {
    let r1: i8 = kani::any();
    let r2: i8 = kani::any();
    let raws = [r1, r2, 0i8]; // 3-term shape, first two terms symbolic
                              // /128.0: dyadic and exact, |x| <= 1 (unit magnitude); direct
                              // literal keeps the helper loop out of the formula
    let xs = [
        f64::from(raws[0]) / 128.0,
        f64::from(raws[1]) / 128.0,
        f64::from(raws[2]) / 128.0,
    ];
    let (mean, var) = naive_moments(&xs).expect("len = 3 answers");
    let mut w = Welford::new();
    for x in &xs {
        w.push(*x);
    }
    let wm = w.mean();
    assert!(
        (wm - mean).abs() <= 1e-9 * mean.abs().max(1.0),
        "running mean must track the two-pass oracle"
    );
    let wv = w
        .sample_variance()
        .expect("n >= 2 must answer sample_variance");
    assert!(
        (wv - var).abs() <= 1e-6 * var.abs().max(1.0),
        "sample variance must track the two-pass oracle"
    );
}
