//! Nearest-rank percentile selection over sorted slices.
//!
//! The estate's canonical rank math (ADR-0024's kit pattern; the A0
//! survey measured the nearest-rank definition duplicated across 8-9
//! crates, each with its own rounding and clamping edge cases). Two
//! contracts, deliberately distinct:
//!
//! - [`nearest_rank_index`] / [`nearest_rank`]: integer-exact fractions
//!   (`num/den`), saturating arithmetic, no floating point. This is the
//!   hot-path form (latency rings, budget gates): `99/100` is exact,
//!   `0.99 * n` is not.
//! - [`nearest_rank_fraction`]: the float-`q` contract (`q ∈ [0, 1]`,
//!   rank = `ceil(q · n)`). This is the published percentile-kit shape;
//!   kept as a separate function because float multiplication and
//!   integer fractions can disagree at representability boundaries, and
//!   the difference is a documented contract, not an accident.
//!
//! Precondition on every form: the slice is sorted ascending. The
//! functions do not sort; callers sort once per snapshot.
//!
//! Hot path contract: no panics, no allocation, no syscalls, `no_std`.
//! The naive reference lives in [`oracle`] and is kept forever for
//! differential testing.
//!
//! The crate also owns the rolling-window estimators ([`rolling`]:
//! [`RollingMean`], [`RollingVar`], [`RollingMinMax`], [`RollingMedian`],
//! and the re-exported [`Ewma`]) that domain crates would otherwise
//! recompute naively per bar. They are `no_std` + `alloc` (one ring buffer
//! allocated at construction); the percentile hot path above stays
//! allocation-free.

#![no_std]

extern crate alloc;

/// The forever-oracle for differential testing: linear-scan reference
/// forms with independent arithmetic, never optimized. Do not optimize
/// this module; do not delete it.
pub mod oracle;

/// Rolling-window estimators: O(1) amortized per sample (median O(log n)).
pub mod rolling;

#[cfg(kani)]
mod verify;

pub use rolling::{Ewma, RollingMean, RollingMedian, RollingMinMax, RollingVar};

/// 0-based index of the nearest-rank percentile in a sorted slice of
/// length `n`: rank `ceil(n · num / den)` clamped to `[1, n]`, minus one.
///
/// Exact at every `usize` scale: the rank arithmetic runs in a `u128`
/// intermediate, where `n · num + den` cannot overflow, so no scale
/// saturates and no fraction loses its comparison against 1 (a
/// saturating-`usize` form returns `MAX / den` for absurd fractions —
/// a wrong rank that still passes a bounds check, caught by
/// `saturating_scale_reaches_the_max`). `num == 0` resolves to index
/// `0` (the minimum); `num >= den` to `n - 1` (the maximum).
///
/// Returns `None` for `n == 0` (no samples) or `den == 0` (a fraction
/// with no denominator is not a rank definition).
#[must_use]
pub fn nearest_rank_index(n: usize, num: usize, den: usize) -> Option<usize> {
    if n == 0 || den == 0 {
        return None;
    }
    // rank = ceil(n * num / den) = (n*num).div_ceil(den), exact in
    // u128: n*num <= (2^64-1)^2, so the product never overflows.
    let rank = (u128::from(n as u64) * u128::from(num as u64)).div_ceil(u128::from(den as u64));
    #[allow(clippy::cast_possible_truncation)] // clamped to <= n first
    Some(rank.clamp(1, u128::from(n as u64)) as usize - 1)
}

/// The nearest-rank percentile value of a **sorted-ascending** slice at
/// the integer fraction `num/den` (see [`nearest_rank_index`]).
///
/// `None` for an empty slice or `den == 0`; otherwise the rank-th
/// smallest element. No allocation, no panics, works for any `T`.
#[must_use]
pub fn nearest_rank<T>(sorted: &[T], num: usize, den: usize) -> Option<&T> {
    sorted.get(nearest_rank_index(sorted.len(), num, den)?)
}

/// The float-`q` contract: rank `ceil(q · n)` clamped to `[1, n]` on a
/// **sorted-ascending** slice.
///
/// This is the published percentile-kit shape (and the inline math this
/// kit absorbs from flag-kit): `q = 0.0` is the minimum, `q = 1.0` the
/// maximum. `None` for an empty slice, `q` outside `0.0..=1.0`
/// (including NaN), or `n == 0`.
///
/// Distinct from [`nearest_rank`] on purpose: float multiplication can
/// disagree with the integer fraction at representability boundaries
/// (`0.29 * 100`), and which convention a caller honors is part of its
/// contract, not an implementation detail.
#[must_use]
pub fn nearest_rank_fraction<T>(sorted: &[T], q: f64) -> Option<&T> {
    if !(0.0..=1.0).contains(&q) {
        return None;
    }
    let n = sorted.len();
    if n == 0 {
        return None;
    }
    // ceil(q * n) in f64, clamped to [1, n]. The n-as-f64 precision loss
    // above 2^53 is part of the published float-q contract (percentile-kit
    // has the same shape); n that large cannot back a real slice here.
    #[allow(
        clippy::cast_possible_truncation, // clamped to [1, n] before the cast
        clippy::cast_sign_loss,           // clamped >= 1.0 first
        clippy::cast_precision_loss       // the float-q contract, documented
    )]
    let rank = libm::ceil(q * n as f64).clamp(1.0, n as f64) as usize;
    sorted.get(rank - 1)
}

#[cfg(test)]
// Test code: panics are the failure signal.
#[allow(clippy::panic, clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{nearest_rank, nearest_rank_fraction, nearest_rank_index};

    #[test]
    fn bounds_refuse_not_panic() {
        assert_eq!(nearest_rank_index(0, 99, 100), None, "no samples");
        assert_eq!(nearest_rank_index(10, 99, 0), None, "no denominator");
        assert_eq!(nearest_rank::<u64>(&[], 99, 100), None);
        assert_eq!(nearest_rank_fraction(&[1.0], 1.1), None);
        assert_eq!(nearest_rank_fraction(&[1.0], f64::NAN), None);
    }

    #[test]
    fn boundaries_are_min_and_max() {
        let s = [10u64, 20, 30, 40];
        assert_eq!(nearest_rank(&s, 0, 100), Some(&10));
        assert_eq!(nearest_rank(&s, 100, 100), Some(&40));
        assert_eq!(
            nearest_rank(&s, 150, 100),
            Some(&40),
            "fraction > 1 clamps to max"
        );
    }

    #[test]
    fn ceil_semantics_match_the_definition() {
        let s = [1u64, 2, 3, 4, 5, 6, 7, 8];
        // rank ceil(8 * 1/2) = 4 -> value 4
        assert_eq!(nearest_rank(&s, 1, 2), Some(&4));
        // rank ceil(8 * 99/100) = ceil(7.92) = 8 -> value 8
        assert_eq!(nearest_rank(&s, 99, 100), Some(&8));
        // rank ceil(8 * 999/1000) = ceil(7.992) = 8 -> value 8
        assert_eq!(nearest_rank(&s, 999, 1_000), Some(&8));
        // 5 samples: p50 -> ceil(2.5) = 3 -> value 3
        let s5 = [1u64, 2, 3, 4, 5];
        assert_eq!(nearest_rank(&s5, 1, 2), Some(&3));
    }

    #[test]
    fn fraction_form_matches_the_published_percentile_kit_shape() {
        let s = [10.0, 20.0, 30.0, 40.0];
        assert_eq!(nearest_rank_fraction(&s, 0.0), Some(&10.0));
        assert_eq!(nearest_rank_fraction(&s, 0.5), Some(&20.0));
        assert_eq!(nearest_rank_fraction(&s, 0.51), Some(&30.0));
        assert_eq!(nearest_rank_fraction(&s, 1.0), Some(&40.0));
    }

    #[test]
    fn saturating_scale_reaches_the_max() {
        // n * num would overflow usize far past any legal CAP; the
        // saturating path still resolves to the maximum rank.
        assert_eq!(
            nearest_rank_index(usize::MAX, usize::MAX, 2),
            Some(usize::MAX - 1),
            "rank clamps to n"
        );
    }
}
