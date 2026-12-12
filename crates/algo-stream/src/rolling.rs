//! Rolling-window estimators: O(1) amortized per sample (median: O(log n)).
//!
//! Every estimator keeps a fixed-capacity FIFO ring of the most recent
//! accepted samples and updates its state incrementally on push (and on the
//! eviction a push causes when the window is full) instead of recomputing
//! over the window. This is the crate's answer to the hand-rolled window
//! loops domain crates (plychart) recompute per bar.
//!
//! # Contracts (identical across the estimators)
//!
//! - **Construction**: `new(window)` returns `None` for `window == 0`
//!   (there is no zero-capacity window; refusing beats panicking).
//! - **Window**: at most `window` most recent accepted samples; a push past
//!   capacity evicts the oldest sample.
//! - **Warmup / total contract**: estimators report over the samples seen so
//!   far, up to `window` (not `None` until full). `None` is returned only
//!   while the window is empty.
//! - **NaN policy**: non-finite samples (`NaN`, `±inf`) are rejected: the
//!   push is a no-op that returns the unchanged current estimate. This is
//!   the estate's documented poison guard (see `algo_accum`), applied once
//!   here for every estimator; a rolling window over poisoned data is worse
//!   than a short one.
//! - **Hot path**: no panics, no syscalls, `no_std` + `alloc`. The ring is
//!   allocated once at construction (capacity = window); pushes never
//!   allocate.
//!
//! # Numerics
//!
//! Mean and variance maintain compensated (Neumaier) running sums through
//! [`algo_accum::Neumaier`], so push and pop each add at most the
//! accumulator's documented rounding (error bound `2eps^2 * sum(|x|)` per
//! operation instead of an error that grows with the window length). The
//! variance is still computed from the `E[x^2] - E[x]^2` identity: its
//! absolute error is bounded by the sums' error, but its *relative* error
//! degrades when `|mean|` dwarfs the spread (catastrophic cancellation, the
//! documented caveat of the O(1) approach). Population and sample variance
//! are separate methods. A variance that rounds slightly negative on a
//! near-constant window is clamped to `0.0` (a negative variance is never
//! reported).
//!
//! # Complexity
//!
//! | Estimator | Per sample |
//! |---|---|
//! | [`RollingMean`] | O(1) |
//! | [`RollingVar`] | O(1) |
//! | [`RollingMinMax`] | O(1) amortized (monotonic deques) |
//! | [`RollingMedian`] | O(log n) - an O(1) sliding median is impossible |
//! | [`Ewma`] | O(1) |
//!
//! `Ewma` is re-exported from [`algo_accum`], where the estate's canonical
//! online estimator already lives (warmup contract: the first accepted
//! sample initializes the value exactly; later samples decay by `alpha`).
//! This crate does not fork it.

use alloc::collections::{BTreeMap, VecDeque};
use alloc::vec::Vec;
use core::cmp::Ordering;

use algo_accum::Neumaier;

pub use algo_accum::Ewma;

/// Fixed-capacity FIFO ring of `f64` samples.
///
/// Capacity is at least 1 (the public constructors refuse `window == 0`).
/// The ring is the single place the crate does modular index arithmetic;
/// its wrap behavior is the target of the kani harness in `verify.rs`.
#[derive(Debug, Clone)]
pub(crate) struct Ring {
    buf: Vec<f64>,
    /// Index of the oldest sample.
    head: usize,
    len: usize,
}

impl Ring {
    /// Ring holding at most `cap` samples. `cap` must be at least 1.
    pub(crate) fn with_capacity(cap: usize) -> Self {
        Self {
            buf: alloc::vec![0.0; cap],
            head: 0,
            len: 0,
        }
    }

    pub(crate) fn capacity(&self) -> usize {
        self.buf.len()
    }

    pub(crate) const fn len(&self) -> usize {
        self.len
    }

    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Append `x`, evicting and returning the oldest sample when full.
    #[allow(clippy::indexing_slicing)] // head/tail < capacity by construction
    pub(crate) fn push(&mut self, x: f64) -> Option<f64> {
        let cap = self.buf.len();
        if self.len < cap {
            let tail = (self.head + self.len) % cap;
            self.buf[tail] = x;
            self.len += 1;
            None
        } else {
            let oldest = self.buf[self.head];
            self.buf[self.head] = x;
            self.head = (self.head + 1) % cap;
            Some(oldest)
        }
    }

    /// Remove and return the oldest sample.
    #[allow(clippy::indexing_slicing)] // head < capacity by construction
    #[cfg_attr(not(kani), allow(dead_code))] // exercised by the cfg(kani) ring harness
    pub(crate) fn pop(&mut self) -> Option<f64> {
        if self.len == 0 {
            return None;
        }
        let oldest = self.buf[self.head];
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        Some(oldest)
    }

    /// The oldest sample, if any.
    #[allow(clippy::indexing_slicing)] // head < capacity by construction
    #[cfg_attr(not(kani), allow(dead_code))] // exercised by the cfg(kani) ring harness
    pub(crate) fn oldest(&self) -> Option<f64> {
        if self.len == 0 {
            None
        } else {
            Some(self.buf[self.head])
        }
    }

    /// Samples from oldest to newest.
    #[allow(clippy::indexing_slicing)] // (head + i) % cap < capacity
    #[cfg_attr(not(kani), allow(dead_code))] // exercised by the cfg(kani) ring harness
    pub(crate) fn iter(&self) -> impl Iterator<Item = f64> + '_ {
        let cap = self.buf.len();
        (0..self.len).map(move |i| self.buf[(self.head + i) % cap])
    }
}

/// Rolling mean over a fixed-size window.
///
/// Contract: `push` returns the mean over the samples currently in the
/// window (`Some` after the first accepted sample, `None` only while
/// empty); non-finite samples are rejected (see the module docs). The
/// running sum is compensated, so the mean does not drift with the number
/// of evictions.
#[derive(Debug, Clone)]
pub struct RollingMean {
    ring: Ring,
    sum: Neumaier,
}

impl RollingMean {
    /// New estimator over `window` samples; `None` for `window == 0`.
    #[must_use]
    pub fn new(window: usize) -> Option<Self> {
        if window == 0 {
            return None;
        }
        Some(Self {
            ring: Ring::with_capacity(window),
            sum: Neumaier::new(),
        })
    }

    /// Window capacity.
    #[must_use]
    pub fn window(&self) -> usize {
        self.ring.capacity()
    }

    /// Samples currently in the window.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.ring.len()
    }

    /// Whether the window is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Push one sample and return the mean over the window.
    ///
    /// Non-finite samples are rejected: the window is unchanged and the
    /// current mean is returned.
    // counts above 2^53 would already be a contract violation elsewhere
    #[allow(clippy::cast_precision_loss)]
    pub fn push(&mut self, x: f64) -> Option<f64> {
        if !x.is_finite() {
            return self.mean();
        }
        if let Some(oldest) = self.ring.push(x) {
            self.sum.push(-oldest);
        }
        self.sum.push(x);
        self.mean()
    }

    /// Mean over the current window; `None` while empty.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mean(&self) -> Option<f64> {
        if self.ring.is_empty() {
            None
        } else {
            Some(self.sum.total() / self.ring.len() as f64)
        }
    }
}

/// Rolling variance over a fixed-size window.
///
/// Contract: `push` returns the population variance over the samples
/// currently in the window; [`RollingVar::population_variance`] and
/// [`RollingVar::sample_variance`] expose both denominators explicitly
/// (`n` and `n - 1`). The running sums of `x` and `x^2` are compensated and
/// updated with the inverse operation on eviction, which is the O(1)
/// amortized approach; its rounding contract (including the cancellation
/// caveat of `E[x^2] - E[x]^2`) is documented in the module docs.
#[derive(Debug, Clone)]
pub struct RollingVar {
    ring: Ring,
    sum: Neumaier,
    sum_sq: Neumaier,
}

impl RollingVar {
    /// New estimator over `window` samples; `None` for `window == 0`.
    #[must_use]
    pub fn new(window: usize) -> Option<Self> {
        if window == 0 {
            return None;
        }
        Some(Self {
            ring: Ring::with_capacity(window),
            sum: Neumaier::new(),
            sum_sq: Neumaier::new(),
        })
    }

    /// Window capacity.
    #[must_use]
    pub fn window(&self) -> usize {
        self.ring.capacity()
    }

    /// Samples currently in the window.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.ring.len()
    }

    /// Whether the window is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Push one sample and return the population variance over the window.
    ///
    /// Non-finite samples are rejected: the window is unchanged and the
    /// current variance is returned.
    pub fn push(&mut self, x: f64) -> Option<f64> {
        if !x.is_finite() {
            return self.population_variance();
        }
        if let Some(oldest) = self.ring.push(x) {
            self.sum.push(-oldest);
            self.sum_sq.push(-(oldest * oldest));
        }
        self.sum.push(x);
        self.sum_sq.push(x * x);
        self.population_variance()
    }

    /// Mean over the current window; `None` while empty.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn mean(&self) -> Option<f64> {
        if self.ring.is_empty() {
            None
        } else {
            Some(self.sum.total() / self.ring.len() as f64)
        }
    }

    /// Population variance (`n` denominator); `None` while empty.
    ///
    /// The identity `E[x^2] - E[x]^2` can round slightly negative on a
    /// near-constant window; the reported value is clamped at `0.0`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn population_variance(&self) -> Option<f64> {
        let n = self.ring.len();
        if n == 0 {
            return None;
        }
        let n_f = n as f64;
        let mean = self.sum.total() / n_f;
        Some((self.sum_sq.total() / n_f - mean * mean).max(0.0))
    }

    /// Sample variance (`n - 1` denominator); `None` for fewer than two
    /// samples.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn sample_variance(&self) -> Option<f64> {
        let n = self.ring.len();
        if n < 2 {
            return None;
        }
        self.population_variance()
            .map(|var| var * n as f64 / (n - 1) as f64)
    }
}

/// Rolling minimum and maximum over a fixed-size window.
///
/// Monotonic-deque algorithm: each sample enters and leaves each deque at
/// most once, so a push is O(1) amortized. Contract: `push` returns
/// `(min, max)` over the samples currently in the window; non-finite
/// samples are rejected (see the module docs).
#[derive(Debug, Clone)]
pub struct RollingMinMax {
    ring: Ring,
    /// Non-increasing values; front is the window maximum.
    maxq: VecDeque<f64>,
    /// Non-decreasing values; front is the window minimum.
    minq: VecDeque<f64>,
}

impl RollingMinMax {
    /// New estimator over `window` samples; `None` for `window == 0`.
    #[must_use]
    pub fn new(window: usize) -> Option<Self> {
        if window == 0 {
            return None;
        }
        Some(Self {
            ring: Ring::with_capacity(window),
            maxq: VecDeque::new(),
            minq: VecDeque::new(),
        })
    }

    /// Window capacity.
    #[must_use]
    pub fn window(&self) -> usize {
        self.ring.capacity()
    }

    /// Samples currently in the window.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.ring.len()
    }

    /// Whether the window is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Push one sample and return `(min, max)` over the window.
    ///
    /// Non-finite samples are rejected: the window is unchanged and the
    /// current `(min, max)` is returned.
    pub fn push(&mut self, x: f64) -> Option<(f64, f64)> {
        if !x.is_finite() {
            return self.min_max();
        }
        if let Some(oldest) = self.ring.push(x) {
            // The front entry of each deque is always the oldest surviving
            // occurrence of the extreme value, so a value match evicts it;
            // equal duplicates keep the newer entry (see the differential
            // property test over duplicate-heavy windows).
            if self.maxq.front() == Some(&oldest) {
                self.maxq.pop_front();
            }
            if self.minq.front() == Some(&oldest) {
                self.minq.pop_front();
            }
        }
        while self.maxq.back().is_some_and(|back| *back < x) {
            self.maxq.pop_back();
        }
        while self.minq.back().is_some_and(|back| *back > x) {
            self.minq.pop_back();
        }
        self.maxq.push_back(x);
        self.minq.push_back(x);
        self.min_max()
    }

    /// Minimum over the current window; `None` while empty.
    #[must_use]
    pub fn min(&self) -> Option<f64> {
        self.minq.front().copied()
    }

    /// Maximum over the current window; `None` while empty.
    #[must_use]
    pub fn max(&self) -> Option<f64> {
        self.maxq.front().copied()
    }

    fn min_max(&self) -> Option<(f64, f64)> {
        Some((self.min()?, self.max()?))
    }
}

/// Total-order `f64` key: `NaN` is never admitted (rejected at the door),
/// so `total_cmp` is a lawful `Ord`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct OrdF64(f64);

impl Eq for OrdF64 {}

impl PartialOrd for OrdF64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrdF64 {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Rolling median over a fixed-size window.
///
/// Two balanced multisets (a max side and a min side) over
/// [`BTreeMap`]: insertion, eviction, and the median read are O(log n).
/// There is no O(1) sliding median - this implementation does not pretend
/// otherwise. Contract: `push` returns the median over the samples
/// currently in the window (the middle element for an odd count, the mean
/// of the two middle elements for an even count); non-finite samples are
/// rejected (see the module docs).
#[derive(Debug, Clone)]
pub struct RollingMedian {
    ring: Ring,
    /// Lower half: multiset of the smallest samples (max side).
    low: BTreeMap<OrdF64, usize>,
    /// Upper half: multiset of the largest samples (min side).
    high: BTreeMap<OrdF64, usize>,
    /// Occurrences in `low`.
    low_n: usize,
    /// Occurrences in `high`.
    high_n: usize,
}

impl RollingMedian {
    /// New estimator over `window` samples; `None` for `window == 0`.
    #[must_use]
    pub fn new(window: usize) -> Option<Self> {
        if window == 0 {
            return None;
        }
        Some(Self {
            ring: Ring::with_capacity(window),
            low: BTreeMap::new(),
            high: BTreeMap::new(),
            low_n: 0,
            high_n: 0,
        })
    }

    /// Window capacity.
    #[must_use]
    pub fn window(&self) -> usize {
        self.ring.capacity()
    }

    /// Samples currently in the window.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.ring.len()
    }

    /// Whether the window is empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.ring.is_empty()
    }

    /// Push one sample and return the median over the window.
    ///
    /// Non-finite samples are rejected: the window is unchanged and the
    /// current median is returned.
    pub fn push(&mut self, x: f64) -> Option<f64> {
        if !x.is_finite() {
            return self.median();
        }
        if let Some(oldest) = self.ring.push(x) {
            self.remove(oldest);
        }
        self.insert(x);
        self.median()
    }

    /// Median over the current window; `None` while empty.
    #[must_use]
    pub fn median(&self) -> Option<f64> {
        if self.low_n == 0 {
            return None;
        }
        let low_max = self.low.last_key_value().map(|(&key, _)| key.0)?;
        if self.low_n > self.high_n {
            Some(low_max)
        } else {
            let high_min = self.high.first_key_value().map(|(&key, _)| key.0)?;
            Some(low_max.midpoint(high_min))
        }
    }

    fn insert(&mut self, x: f64) {
        let key = OrdF64(x);
        let goes_low = self.low.last_key_value().is_none_or(|(&max, _)| x <= max.0);
        if goes_low {
            *self.low.entry(key).or_insert(0) += 1;
            self.low_n += 1;
        } else {
            *self.high.entry(key).or_insert(0) += 1;
            self.high_n += 1;
        }
        self.rebalance();
    }

    /// Remove one occurrence of `x` from the union of both multisets.
    ///
    /// Which side holds the copy does not matter: both sides are views of
    /// one multiset, so removing the occurrence from either leaves the same
    /// union. The size invariant is restored by `rebalance`.
    fn remove(&mut self, x: f64) {
        let key = OrdF64(x);
        let high_min = self.high.first_key_value().map(|(&min, _)| min.0);
        let take_low = self.low.contains_key(&key) && high_min.is_none_or(|min| x <= min);
        if take_low || !self.high.contains_key(&key) {
            remove_one(&mut self.low, key);
            self.low_n -= 1;
        } else {
            remove_one(&mut self.high, key);
            self.high_n -= 1;
        }
        self.rebalance();
    }

    fn rebalance(&mut self) {
        while self.low_n > self.high_n + 1 {
            if let Some(value) = take_max(&mut self.low) {
                *self.high.entry(OrdF64(value)).or_insert(0) += 1;
                self.low_n -= 1;
                self.high_n += 1;
            }
        }
        while self.low_n < self.high_n {
            if let Some(value) = take_min(&mut self.high) {
                *self.low.entry(OrdF64(value)).or_insert(0) += 1;
                self.high_n -= 1;
                self.low_n += 1;
            }
        }
    }
}

/// Remove and return the maximum key of a multiset.
fn take_max(map: &mut BTreeMap<OrdF64, usize>) -> Option<f64> {
    let (&key, count) = map.last_key_value()?;
    let value = key.0;
    if *count == 1 {
        map.remove(&key);
    } else {
        *map.get_mut(&key)? -= 1;
    }
    Some(value)
}

/// Remove and return the minimum key of a multiset.
fn take_min(map: &mut BTreeMap<OrdF64, usize>) -> Option<f64> {
    let (&key, count) = map.first_key_value()?;
    let value = key.0;
    if *count == 1 {
        map.remove(&key);
    } else {
        *map.get_mut(&key)? -= 1;
    }
    Some(value)
}

/// Remove one occurrence of `key` from a multiset.
fn remove_one(map: &mut BTreeMap<OrdF64, usize>, key: OrdF64) {
    if let Some(count) = map.get_mut(&key) {
        *count -= 1;
        if *count == 0 {
            map.remove(&key);
        }
    }
}
