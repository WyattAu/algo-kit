//! Naive reference forms: the forever-oracle. The rank is found by a
//! linear scan (`r` is the rank iff `r * den >= n * num`) — an
//! independent formulation of the ceil arithmetic, no multiply-add
//! trick, no clamping shortcuts. Do not optimize this module; do not
//! delete it.
//!
//! The rolling references recompute every window from scratch with a
//! plain (uncompensated) sum and a two-pass variance, so they share no
//! arithmetic with the incremental estimators they check.

use alloc::vec::Vec;

/// Linear-scan nearest-rank index: the smallest `r in 1..=n` with
/// `r * den >= n * num`, or `None` for `n == 0` / `den == 0`. Matches
/// [`crate::nearest_rank_index`] including the clamp semantics
/// (`num == 0` -> index 0; any fraction past 1 -> index `n - 1`).
#[must_use]
pub fn naive_nearest_rank_index(n: usize, num: usize, den: usize) -> Option<usize> {
    if n == 0 || den == 0 {
        return None;
    }
    let target = n.checked_mul(num)?;
    let mut r = 1usize;
    loop {
        match r.checked_mul(den) {
            // the smallest rank whose scaled value reaches the target
            Some(scaled) if scaled >= target => return Some(r - 1),
            _ => {}
        }
        if r == n {
            // every rank below n fell short: the clamp puts the answer
            // at the maximum
            return Some(n - 1);
        }
        r += 1;
    }
}

/// Samples of the window ending at `i` (inclusive): the last `window`
/// samples of `samples[..=i]`. `window` must be at least 1.
#[allow(clippy::indexing_slicing)] // start <= i < samples.len() by construction
fn window_at(samples: &[f64], window: usize, i: usize) -> &[f64] {
    let start = (i + 1).saturating_sub(window);
    &samples[start..=i]
}

/// Naive rolling mean: one recomputed plain-sum mean per sample position.
///
/// Returns one entry per sample (`Some` always, since a window ending at
/// `i` is never empty); an empty vector for `window == 0`. Samples must be
/// finite (the estimators reject non-finite pushes by contract).
#[must_use]
#[allow(clippy::cast_precision_loss)] // window lengths are small counts
pub fn naive_rolling_mean(samples: &[f64], window: usize) -> Vec<Option<f64>> {
    if window == 0 {
        return Vec::new();
    }
    (0..samples.len())
        .map(|i| {
            let w = window_at(samples, window, i);
            Some(w.iter().sum::<f64>() / w.len() as f64)
        })
        .collect()
}

/// Naive rolling population variance (`n` denominator): one recomputed
/// two-pass variance per sample position.
///
/// `None` for positions with an empty window (impossible for
/// `window >= 1`), an empty vector for `window == 0`. Samples must be
/// finite.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn naive_rolling_var_population(samples: &[f64], window: usize) -> Vec<Option<f64>> {
    if window == 0 {
        return Vec::new();
    }
    (0..samples.len())
        .map(|i| {
            let w = window_at(samples, window, i);
            let mean = w.iter().sum::<f64>() / w.len() as f64;
            let m2: f64 = w.iter().map(|x| (x - mean) * (x - mean)).sum();
            Some(m2 / w.len() as f64)
        })
        .collect()
}

/// Naive rolling sample variance (`n - 1` denominator): one recomputed
/// two-pass variance per sample position.
///
/// `None` for windows with fewer than two samples, an empty vector for
/// `window == 0`. Samples must be finite.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn naive_rolling_var_sample(samples: &[f64], window: usize) -> Vec<Option<f64>> {
    if window == 0 {
        return Vec::new();
    }
    (0..samples.len())
        .map(|i| {
            let w = window_at(samples, window, i);
            if w.len() < 2 {
                return None;
            }
            let mean = w.iter().sum::<f64>() / w.len() as f64;
            let m2: f64 = w.iter().map(|x| (x - mean) * (x - mean)).sum();
            Some(m2 / (w.len() - 1) as f64)
        })
        .collect()
}

/// Naive rolling `(min, max)`: one linear scan per sample position.
///
/// Returns one entry per sample; an empty vector for `window == 0`.
/// Samples must be finite.
#[must_use]
pub fn naive_rolling_minmax(samples: &[f64], window: usize) -> Vec<Option<(f64, f64)>> {
    if window == 0 {
        return Vec::new();
    }
    (0..samples.len())
        .map(|i| {
            let w = window_at(samples, window, i);
            let min = w.iter().copied().fold(f64::INFINITY, f64::min);
            let max = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            Some((min, max))
        })
        .collect()
}

/// Naive rolling median: sort a copy of each window and take the middle
/// element (mean of the two middle elements for an even count).
///
/// Returns one entry per sample; an empty vector for `window == 0`.
/// Samples must be finite.
#[must_use]
#[allow(clippy::indexing_slicing)] // mid indices are < sorted.len() by construction
pub fn naive_rolling_median(samples: &[f64], window: usize) -> Vec<Option<f64>> {
    if window == 0 {
        return Vec::new();
    }
    (0..samples.len())
        .map(|i| {
            let mut sorted = window_at(samples, window, i).to_vec();
            sorted.sort_by(f64::total_cmp);
            let mid = sorted.len() / 2;
            if sorted.len() % 2 == 1 {
                Some(sorted[mid])
            } else {
                Some(sorted[mid - 1].midpoint(sorted[mid]))
            }
        })
        .collect()
}
