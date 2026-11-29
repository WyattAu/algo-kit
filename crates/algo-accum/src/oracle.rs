//! Naive reference implementations: the forever-oracle.
//!
//! These are deliberately the textbook-naive forms. Differential tests
//! (tests/props.rs) prove the optimized forms dominate them; the oracle is
//! never deleted (roadmap Part 2.4 step 2). Do not optimize this module.

/// Textbook left-to-right f64 fold.
#[must_use]
pub fn naive_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    for x in xs {
        sum += x;
    }
    sum
}

/// Two-pass mean and variance (the exactness reference for Welford).
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn naive_moments(xs: &[f64]) -> Option<(f64, f64)> {
    let n = xs.len();
    if n == 0 {
        return None;
    }
    let mut sum = 0.0;
    for x in xs {
        sum += x;
    }
    let mean = sum / n as f64;
    let mut sq = 0.0;
    for x in xs {
        let d = x - mean;
        sq += d * d;
    }
    let variance = if n < 2 {
        None
    } else {
        Some(sq / (n - 1) as f64)
    };
    Some((mean, variance?))
}
