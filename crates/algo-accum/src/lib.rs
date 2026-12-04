//! Compensated summation and online statistics.
//!
//! Estate survey 2026-11-29: zero compensated summation anywhere in the
//! estate; plychart accumulates GARCH log-likelihood and Pearson r in naive
//! f64 folds. This crate is the canonical leaf: every domain crate may
//! depend on it (layering L1, no upward edges).
//!
//! Hot path contract: no panics, no allocation, no syscalls, `no_std`.
//! The naive reference lives in [`oracle`] and is kept forever for
//! differential testing (roadmap Part 2.4).

#![no_std]

/// The forever-oracle for differential testing (roadmap Part 2.4): naive
/// reference forms, never optimized.
pub mod oracle;

#[cfg(kani)]
mod verify;

/// Kahan (1965) compensated summation.
///
/// Tracks a running compensation term so low-order bits of small addends
/// survive otherwise-lossy accumulation. Error bound: `2eps * sum(|x|)`.
#[must_use]
pub fn kahan_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut c = 0.0;
    for x in xs {
        let y = x - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Neumaier (1974) improved Kahan summation.
///
/// Also compensates addends larger than the running sum (Kahan misses
/// those). Error bound: `2eps^2 * sum(|x|)` in the typical case. This is
/// the default accumulator for the estate; see `tests/props.rs` for the
/// differential property against [`oracle::naive_sum`].
#[must_use]
pub fn neumaier_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut acc = Neumaier::new();
    for x in xs {
        acc.push(x);
    }
    acc.total()
}

/// Incremental Neumaier accumulator: same compensated semantics as
/// [`neumaier_sum`], usable inside loops where the terms arrive one at a
/// time (recursive filters, online statistics). This is the struct form
/// of the estate's default accumulator; the free function is its fold.
#[derive(Debug, Clone, Copy)]
pub struct Neumaier {
    /// Running (rounded) sum.
    sum: f64,
    /// Running compensation for lost low-order bits.
    comp: f64,
}

impl Neumaier {
    /// Empty accumulator (`total() == 0.0`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sum: 0.0,
            comp: 0.0,
        }
    }

    /// Add one term.
    pub fn push(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.comp += (self.sum - t) + x;
        } else {
            self.comp += (x - t) + self.sum;
        }
        self.sum = t;
    }

    /// The compensated total (`sum + comp`). The accumulator stays
    /// usable afterwards; further `push` calls extend it.
    #[must_use]
    pub fn total(&self) -> f64 {
        self.sum + self.comp
    }
}

impl Default for Neumaier {
    fn default() -> Self {
        Self::new()
    }
}

/// Online mean and variance (Welford 1962).
///
/// Single pass, numerically stable, constant memory. Guarantees: pushing
/// then reading `sample_variance` agrees with the two-pass oracle within
/// `1e-9 * max(1, mean^2)` for inputs of unit magnitude (proptest-checked).
#[derive(Debug, Clone, Copy)]
pub struct Welford {
    n: u64,
    mean: f64,
    m2: f64,
}

impl Welford {
    /// Empty accumulator; `mean` is `0.0` and variance undefined until the
    /// first push (callers pattern-match on [`Welford::n`] first).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            n: 0,
            mean: 0.0,
            m2: 0.0,
        }
    }

    /// Observe one value. `f64::NAN` and infinities are rejected and count
    /// as no-ops: a poisoned accumulator is worse than a short one.
    // counts above 2^53 would already be a contract violation elsewhere
    #[allow(clippy::cast_precision_loss)]
    pub fn push(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        self.n += 1;
        let delta = x - self.mean;
        self.mean += delta / self.n as f64;
        let delta2 = x - self.mean;
        self.m2 += delta * delta2;
    }

    /// Observations accepted so far (non-finite pushes excluded).
    #[must_use]
    pub const fn n(&self) -> u64 {
        self.n
    }

    /// Running mean; `0.0` when empty.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// Sample variance (`n - 1` denominator); `None` for `n < 2`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn sample_variance(&self) -> Option<f64> {
        if self.n < 2 {
            None
        } else {
            #[allow(clippy::cast_precision_loss)]
            Some(self.m2 / (self.n - 1) as f64)
        }
    }

    /// Population variance (`n` denominator); `None` when empty.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn population_variance(&self) -> Option<f64> {
        if self.n == 0 {
            None
        } else {
            #[allow(clippy::cast_precision_loss)]
            Some(self.m2 / self.n as f64)
        }
    }
}

impl Default for Welford {
    fn default() -> Self {
        Self::new()
    }
}

/// Exponentially weighted moving average.
///
/// `alpha` is the per-observation decay weight in `(0, 1)`; the half-life
/// is `ln(2) / ln(1 - alpha)`. Construction returns `None` for `alpha`
/// outside the open interval rather than panicking or clamping.
#[derive(Debug, Clone, Copy)]
pub struct Ewma {
    alpha: f64,
    value: f64,
    primed: bool,
}

impl Ewma {
    /// New EWMA with decay weight `alpha` in `(0, 1)`.
    #[must_use]
    pub fn new(alpha: f64) -> Option<Self> {
        if alpha > 0.0 && alpha < 1.0 && alpha.is_finite() {
            Some(Self {
                alpha,
                value: 0.0,
                primed: false,
            })
        } else {
            None
        }
    }

    /// Half-life for a decay weight `alpha` in `(0, 1)` (see [`Ewma::new`]).
    #[must_use]
    pub fn half_life(alpha: f64) -> Option<f64> {
        if alpha > 0.0 && alpha < 1.0 && alpha.is_finite() {
            Some(libm::log(2.0) / libm::log(1.0 - alpha))
        } else {
            None
        }
    }

    /// Observe one value. The first observation initializes the state
    /// (no bootstrap bias); non-finite values are no-ops.
    pub fn push(&mut self, x: f64) {
        if !x.is_finite() {
            return;
        }
        if self.primed {
            self.value += self.alpha * (x - self.value);
        } else {
            self.value = x;
            self.primed = true;
        }
    }

    /// Current average; `None` before the first accepted observation.
    #[must_use]
    pub const fn value(&self) -> Option<f64> {
        if self.primed {
            Some(self.value)
        } else {
            None
        }
    }
}
