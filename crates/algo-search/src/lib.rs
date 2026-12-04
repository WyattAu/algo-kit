//! Branchless search primitives for sorted slices and sorted accessors.
//!
//! Canonical leaf for ordered lookup: the binary-search loop updates only
//! counters with arithmetic (multiply-by-bool, add), so the CPU branch
//! predictor never sees data-dependent outcomes. Two surfaces:
//! the `f64`-slice bounds ([`lower_bound`], [`upper_bound`]) and the
//! general accessor form [`partition_point`] for sequences that are
//! sorted but not materialized as a slice (segment buffers, decoded
//! streams, virtual views).
//!
//! This crate is a layering L0 leaf: no dependencies, `no_std`, no
//! allocation.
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

#[cfg(kani)]
mod verify;

/// First index `i` in `0..len` whose `pred(i)` is `false`, given that
/// `pred` answers `true` for a prefix — the `partition_point` contract
/// over a virtual sorted sequence, with the same predicate polarity as
/// `slice::partition_point` (`true` at the start, `false` at the end;
/// the result is the count of `true` answers).
///
/// Branchless: each iteration probes the midpoint of the remaining
/// window and advances the base by `half * pred(probe)` — an arithmetic
/// update with no data-dependent branch. `O(log n)` probes regardless
/// of where the boundary lies.
///
/// Contract: `pred` is monotone over `0..len` (`true`, then `false`) and
/// is only ever called with indices in `0..len`; `len == 0` returns `0`
/// without calling `pred`. This is the accessor form of
/// `slice::partition_point` — the canonical entry point when the sorted
/// sequence is a segment buffer, a decoded stream, or any virtual view
/// that cannot expose `&[T]`.
///
/// The `f64`-slice bounds specialize this loop (one branchless probe
/// per step, target bound in registers); prefer them when the data is a
/// plain `&[f64]`.
#[must_use]
pub fn partition_point<P>(len: usize, mut pred: P) -> usize
where
    P: FnMut(usize) -> bool,
{
    if len == 0 {
        return 0;
    }
    // Invariant: the answer lies in [base, base + n] and base + n == len.
    let mut base = 0usize;
    let mut n = len;
    while n > 1 {
        let half = n / 2;
        // base + half - 1 < len holds by the invariant; the probe is the
        // last index of the upper half, so a `true` answer moves the
        // boundary into that half and a `false` answer into the lower.
        let advance = usize::from(pred(base + half - 1)) * half;
        base += advance;
        n -= half;
    }
    // n == 1 and base == len - 1: one arithmetic correction decides
    // between the last two candidate positions.
    base += usize::from(pred(base));
    base
}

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
