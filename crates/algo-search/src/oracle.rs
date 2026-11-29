//! Naive reference implementations: the forever-oracle.
//!
//! Linear scans over the slice with the exact comparison semantics the
//! optimized forms must reproduce. Differential tests (tests/props.rs)
//! prove index-for-index agreement; the oracle is never deleted.
//! Do not optimize this module.

/// Linear-scan lower bound: first index with `xs[idx] >= target`.
///
/// A NaN target compares false against every element; the crate's
/// documented convention resolves that to index 0, so the oracle encodes
/// the sentinel explicitly rather than falling through to `xs.len()`.
#[must_use]
pub fn naive_lower_bound(xs: &[f64], target: f64) -> usize {
    if target.is_nan() {
        return 0;
    }
    xs.iter().position(|x| *x >= target).unwrap_or(xs.len())
}

/// Linear-scan upper bound: first index with `xs[idx] > target`.
///
/// NaN target resolves to the documented sentinel 0, as in
/// [`naive_lower_bound`].
#[must_use]
pub fn naive_upper_bound(xs: &[f64], target: f64) -> usize {
    if target.is_nan() {
        return 0;
    }
    xs.iter().position(|x| *x > target).unwrap_or(xs.len())
}

/// Linear-scan exact match: leftmost index with `xs[idx] == target`.
///
/// NaN targets compare false against every element, yielding [`None`].
// exact equality IS the oracle's definition of a hit; never approximate
#[allow(clippy::float_cmp)]
#[must_use]
pub fn naive_exact_search(xs: &[f64], target: f64) -> Option<usize> {
    xs.iter().position(|x| *x == target)
}

/// Linear-scan partition point over a virtual sequence, with the same
/// predicate polarity as `slice::partition_point`: `pred` answers `true`
/// for a prefix; the result is the count of `true` answers (`len` when
/// all true, `0` when none or when `len == 0` — without calling `pred`).
#[must_use]
pub fn naive_partition_point<P>(len: usize, mut pred: P) -> usize
where
    P: FnMut(usize) -> bool,
{
    (0..len).find(|&i| !pred(i)).unwrap_or(len)
}
