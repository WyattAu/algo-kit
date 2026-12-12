# algo-kit

Canonical algorithms and mathematics for the WyattAu estate: hyperfast,
low latency, low memory footprint, `no_std`-leaning, and proved. The best
known implementation of every algorithm lives here; consumers depend on it
instead of re-implementing (the estate survey measured 8-9 percentile
copies, 6 hand-rolled PRNGs, 4 binary search rewrites: see
`engineering-standards/docs/algo-survey.md`).

## Crates

| Crate | Concern |
|-------|---------|
| `algo-accum` | Compensated summation (Kahan/Neumaier), Welford moments, EWMA |
| `algo-search` | Branchless search on sorted slices: lower/upper bound, exponential |
| `algo-rng` | Deterministic PRNGs: SplitMix64, Xorshift128+, PCG32 |
| `algo-stream` | Streaming statistics: nearest-rank percentiles, rolling-window mean/variance/min/max/median |

## Method (short version)

Every algorithm carries a naive oracle kept forever; differential proptests
prove the optimized form dominates it; iai-callgrind counter regressions
gate in CI (ADR-0022); proofs climb the proptest -> kani -> Lean ladder
(OMNI-CORE 11f). When a better or more general implementation is found, it
replaces the incumbent through the challenger pipeline in the roadmap
(Part 2.4) and the old implementation is deleted.

## Status

A1 seed phase; roadmap and survey live in
[WyattAu/engineering-standards](https://github.com/WyattAu/engineering-standards)
(`docs/ROADMAP.md`, `docs/algo-survey.md`). License: Apache-2.0.
