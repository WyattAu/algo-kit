//! Branchless search primitives for sorted slices.
//!
//! Canonical leaf for ordered lookup over `f64` slices: the binary-search
//! loop updates only counters with arithmetic (multiply-by-bool, add), so
//! the CPU branch predictor never sees data-dependent outcomes. This crate
//! is layering L1: no dependencies, `no_std`, no allocation.
//!
//! Hot path contract: no panics, no allocation, no syscalls, `no_std`.
//! The naive reference lives in [`oracle`] and is kept forever for
//! differential testing.
//!
//! NaN semantics: all comparisons with a NaN target are false, so bounds
//! resolve to index 0 and exact search yields [`None`]; this is the
//! documented sentinel, not an error path.

#![no_std]

/// The forever-oracle for differential testing: naive linear scans,
/// never optimized.
pub mod oracle;

/// First index `idx` with `xs[idx] >= target` (the `lower_bound` contract).
///
/// Branchless binary search: each iteration probes the midpoint of the
/// remaining window and advances the base by `half * (probe < target)`,
/// an arithmetic update with no data-dependent branch. Runs in
/// `O(log n)` probes regardless of where the answer lies.
///
/// Contract: `xs` is sorted ascending (as `f64::total_cmp` orders it).
/// Empty slice returns `0`. A NaN target compares false against every
/// element, so it returns `0`.
#[must_use]
pub fn lower_bound(xs: &[f64], target: f64) -> usize {
    if xs.is_empty() {
        return 0;
    }
    // Invariant: the answer lies in [base, base + n] and base + n == len.
    let mut base = 0usize;
    let mut n = xs.len();
    while n > 1 {
        let half = n / 2;
        // base + half - 1 < len holds by the invariant; `nth` cannot fail,
        // but the fallback is a safe no-op rather than a panic path.
        let advance = xs
            .get(base + half - 1)
            .map_or(0, |&x| usize::from(x < target))
            * half;
        base += advance;
        n -= half;
    }
    // n == 1 and base == len - 1: one arithmetic correction decides between
    // the last two candidate positions.
    base += xs.get(base).map_or(0, |&x| usize::from(x < target));
    base
}

/// First index `idx` with `xs[idx] > target` (the `upper_bound` contract).
///
/// Same branchless scheme as [`lower_bound`] with the probe condition
/// flipped to `<=`. Empty slice returns `0`; a NaN target returns `0`
/// (NaN comparisons are always false).
#[must_use]
pub fn upper_bound(xs: &[f64], target: f64) -> usize {
    if xs.is_empty() {
        return 0;
    }
    // Invariant: the answer lies in [base, base + n] and base + n == len.
    let mut base = 0usize;
    let mut n = xs.len();
    while n > 1 {
        let half = n / 2;
        let advance = xs
            .get(base + half - 1)
            .map_or(0, |&x| usize::from(x <= target))
            * half;
        base += advance;
        n -= half;
    }
    base += xs.get(base).map_or(0, |&x| usize::from(x <= target));
    base
}

/// Exact-match search over a sorted slice, galloping from index 0.
///
/// Doubles the probe offset (0, 1, 2, 4, 8, ...) until the probe reaches
/// or passes `target`, then resolves the leftmost match inside that
/// window — `O(log i)` work for a match at index `i`, ahead of a plain
/// binary search when hits cluster near the front.
///
/// Returns the leftmost `Some(idx)` with `xs[idx] == target`, or [`None`]
/// when absent. Empty slice returns [`None`]; a NaN target compares false
/// against every element, so it returns [`None`].
// exact-match search means bit equality; approximation would break the
// differential contract against the oracle's `==` linear scan
#[allow(clippy::float_cmp)]
#[must_use]
pub fn exponential_search(xs: &[f64], target: f64) -> Option<usize> {
    if xs.is_empty() || target.is_nan() {
        return None;
    }
    let len = xs.len();
    // lo is the previous gallop point: every value at or before it is
    // strictly < target, so the first element >= target lies in [lo, hi).
    let mut lo = 0usize;
    let mut bound = 1usize;
    let hi = loop {
        let hi = bound.min(len);
        let probe = xs.get(hi - 1).map_or(f64::NAN, |&x| x);
        if probe >= target {
            break hi;
        }
        if hi == len {
            // Every element compared < target (sorted, so this holds
            // from the probe alone).
            return None;
        }
        lo = hi;
        // hi == len exits above, so doubling is bounded by 2 * len; the
        // saturating multiply makes that airtight.
        bound = bound.saturating_mul(2);
    };
    // Leftmost position >= target inside the gallop window; equality on
    // that position decides hit or miss (this also resolves duplicates to
    // the first occurrence).
    xs.iter()
        .enumerate()
        .skip(lo)
        .take(hi - lo)
        .find(|(_, x)| **x >= target)
        .filter(|(_, x)| **x == target)
        .map(|(idx, _)| idx)
}
