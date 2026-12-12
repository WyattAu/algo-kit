# REQUIREMENTS.md — algo-stream

Proof tiers for the streaming statistics: the nearest-rank percentile
math and the rolling-window estimators. The crate's contracts - the ceil
definition against the linear-scan oracle, the refusal surfaces, rank
monotonicity in q, and each estimator against its naive recompute - are
claimed at three tiers; this file lists the evidence per tier (A3
acceptance).

## Property tier (property tests, `tests/` + proptest)

Sampled over random inputs in CI (`rust-kit` quality job):

- Percentile math: index math agrees with the `src/oracle.rs`
  linear-scan formulation including the clamp semantics, `num == 0`
  resolves to the minimum, fractions past 1 clamp to the maximum,
  refusal cases (`n == 0`, `den == 0`, q outside `[0, 1]`, NaN) return
  `None`, and the `usize::MAX` scale case reaches the clamped maximum.
- Rolling estimators: for random sample sequences and random windows
  (window wrap included - more samples than capacity), each estimator
  tracks its naive oracle (`oracle::naive_rolling_*`, independent
  arithmetic: plain-sum recompute, two-pass variance, sorted median,
  linear min/max scan) at every push; the EWMA is bit-identical to the
  naive fold; non-finite pushes are no-ops for every estimator; zero
  windows are refused at construction.

## Model-checking tier (kani, `src/verify.rs`)

Exhaustive over symbolic bounded inputs - the properties property
tests can only sample. Verified with cargo-kani 0.67.0; rerun via
`cargo kani` from the crate directory. Slices are sorted by
construction (cumulative non-negative deltas - no sort loop runs
symbolically). Bounds were shrunk stepwise (fraction range 1000 → 128
→ 32; the oracle's linear unwind is the solver bottleneck, amplified
by concurrent solver load on the workstation) and loop unwinds are
pinned per harness; the shrinking affects the fraction RANGE only -
every rank behavior (ceil, both clamps, both refusals) stays inside
the verified range. The rolling harness uses a 3-slot ring (the
smallest capacity that reaches the wrap boundary) and i8-valued f64
samples (exactly representable). The min/max deque algorithm is
covered at the property tier only: a symbolic-window kani harness
exceeded the minutes-scale solver budget, and the ring it indexes is
already P4-verified.

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | Ceil semantics: `nearest_rank_index` agrees with the linear-scan oracle (smallest rank whose scaled value reaches the target), answered ranks are in-bounds, `None` exactly for `n == 0`/`den == 0` | `nearest_rank_index_matches_linear_scan_oracle` | VERIFIED (0 of 96 checks failed; n ≤ 32, num ≤ 64, den ≤ 32, unwind 40) |
| P2 | Float-q refusal: `nearest_rank_fraction` is `None` exactly for NaN, q outside `[0, 1]`, or an empty slice - full symbolic q domain | `nearest_rank_fraction_refuses_exactly_outside_the_unit_interval` | VERIFIED (0 of 196 checks failed; ≤ 16 elems) |
| P3 | Monotonicity: for q1 ≤ q2 in `[0, 1]` over the same sorted slice, larger q never selects a smaller-ranked element (total_cmp order cannot decrease) | `nearest_rank_fraction_is_monotone_in_q` | VERIFIED (0 of 234 checks failed; ≤ 16 elems) |
| P4 | Ring FIFO: symbolic push/pop interleavings across the wrap boundary agree with a shift-based model (evicted value, popped value, length, contents) | `ring_is_fifo_across_the_wrap` | VERIFIED (0 checks failed; 3-slot ring, 6 symbolic ops) |

## Lean tier

Not claimed. The rank math is a one-line exact `u128` ceiling
division plus a clamp; the rolling estimators are incremental
bookkeeping over the ring, whose correctness is the kani-checked FIFO
plus the differential oracles. Claim it only if a cross-crate theorem
needs these functions compositionally (e.g. percentile-band routing
proofs).

## Measurement tier

| Crate | Tier | Why | MS items N/A |
|---|---|---|---|
| algo-stream | T2 | Nearest-rank percentile math and streaming estimators; consumers own the latency budgets | MS-6 (no service or deployment to attach percentile budgets to), MS-7 (not distributed as a binary), MS-12 (no telemetry or sampling estimators) |

All items not listed N/A apply at the T2 column of the measurement
standard (MS-1 is this declaration; gating where the column marks G,
advisory where it marks A).
