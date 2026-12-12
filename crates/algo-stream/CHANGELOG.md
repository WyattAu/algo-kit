# Changelog

All notable changes to `algo-stream` are documented here. The format
follows Keep a Changelog; versions follow SemVer.

## [0.3.0] - 2026-12-12

### Added

- `rolling` module: fixed-window streaming estimators with O(1) amortized
  per-sample updates (median O(log n)), replacing the naive per-bar window
  recomputes domain crates hand-roll:
  - `RollingMean` - compensated (Neumaier) window sum.
  - `RollingVar` - compensated sums of `x` and `x^2` with the inverse
    update on eviction; population and sample variance exposed separately,
    with the cancellation caveat documented.
  - `RollingMinMax` - monotonic-deque minimum and maximum.
  - `RollingMedian` - two balanced multisets over `BTreeMap`.
  - `Ewma` - re-exported from `algo-accum` (the estate's canonical online
    EWMA; warmup initializes on the first sample).
- `oracle::naive_rolling_*` - forever-oracle references (plain-sum
  recompute, two-pass variance, sorted median, linear min/max scan) for
  differential testing.
- Proptest differentials per estimator (random ops including window
  overflow) and kani harnesses for the ring wrap math.

### Changed

- The crate now depends on `algo-accum` (layer L1) for the compensated
  accumulator and the EWMA. The percentile hot path stays allocation-free;
  rolling windows allocate one ring at construction and never again.
