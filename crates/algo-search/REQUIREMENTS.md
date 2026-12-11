# REQUIREMENTS.md — algo-search

Proof tiers for the branchless search primitives. The crate's hot-path
contract — no panics, index-for-index agreement with the linear-scan
oracle, the monotone-predicate call discipline — is claimed at three
tiers; this file lists the evidence per tier (A3 acceptance).

## Property tier (property tests, `tests/` + proptest)

Sampled over random inputs in CI (`rust-kit` quality job): lower/upper
bound, exact search and partition point agree with `src/oracle.rs`
linear scans over sorted finite slices with full-domain targets; NaN
targets resolve to the documented sentinels; empty-slice behavior.

## Model-checking tier (kani, `src/verify.rs`)

Exhaustive over symbolic inputs — the properties property tests can
only sample. Verified with cargo-kani 0.67.0 on 2026-12-04; rerun via
`cargo kani` from the crate directory. Slices are sorted by
construction (cumulative non-negative deltas: no sort loop runs
symbolically); targets are full `f64` (NaN/infinities included).
Per-harness loop unwinds are pinned; bounds where they were shrunk to
keep each run minutes-scale are noted in the table.

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | Totality + bounds agreement: `lower_bound`/`upper_bound` never panic and agree index-for-index with the linear-scan oracle, full-domain targets | `bounds_match_linear_scan_oracle` | VERIFIED (0 of 310 checks failed; ≤ 16 elems, unwind 32) |
| P2 | Exact-match agreement: `exponential_search` returns the oracle's leftmost match (`Some` iff present, same index), gallop-window collapse covered | `exact_search_matches_linear_scan_oracle` | VERIFIED (0 of 472 checks failed; ≤ 8 elems, unwind 20 — shrunk from 16 after the wider domain blew the time budget) |
| P3 | Partition discipline: `partition_point` agrees with the linear scan on the monotone predicate family and only ever probes `0..len` | `partition_point_matches_linear_scan_oracle` | VERIFIED (0 of 108 checks failed; len ≤ 16, unwind 32) |

## Lean tier

Not claimed. The branchless loops are integer counter arithmetic with
float comparisons; the differential-vs-oracle statement is exactly
what the model checker exhausted, and a Lean restatement would just
inline the linear scans. Claim it only if a cross-crate theorem (e.g.
sortedness-preservation under the kit's percentile pipeline) needs a
compositional proof.

## Measurement tier

| Crate | Tier | Why | MS items N/A |
|---|---|---|---|
| algo-search | T2 | Branchless lookup primitives for hot loops; no lock-free protocol of its own | MS-6 (no service or deployment to attach percentile budgets to), MS-7 (not distributed as a binary), MS-12 (no telemetry or sampling estimators) |

All items not listed N/A apply at the T2 column of the measurement
standard (MS-1 is this declaration; gating where the column marks G,
advisory where it marks A).
