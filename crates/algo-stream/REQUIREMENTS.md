# REQUIREMENTS.md — algo-stream

Proof tiers for the nearest-rank percentile math. The crate's
rank-math contract — the ceil definition against the linear-scan
oracle, the refusal surfaces, rank monotonicity in q — is claimed at
three tiers; this file lists the evidence per tier (A3 acceptance).

## Property tier (property tests, `tests/` + proptest)

Sampled over random inputs in CI (`rust-kit` quality job): index math
agrees with the `src/oracle.rs` linear-scan formulation including the
clamp semantics, `num == 0` resolves to the minimum, fractions past 1
clamp to the maximum, refusal cases (`n == 0`, `den == 0`, q outside
`[0, 1]`, NaN) return `None`, and the `usize::MAX` scale case reaches
the clamped maximum.

## Model-checking tier (kani, `src/verify.rs`)

Exhaustive over symbolic bounded inputs — the properties property
tests can only sample. Verified with cargo-kani 0.67.0 on 2026-12-04;
rerun via `cargo kani` from the crate directory. Slices are sorted by
construction (cumulative non-negative deltas — no sort loop runs
symbolically). Bounds were shrunk stepwise (fraction range 1000 → 128
→ 32; the oracle's linear unwind is the solver bottleneck, amplified
by concurrent solver load on the workstation) and loop unwinds are
pinned per harness; the shrinking affects the fraction RANGE only —
every rank behavior (ceil, both clamps, both refusals) stays inside
the verified range.

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | Ceil semantics: `nearest_rank_index` agrees with the linear-scan oracle (smallest rank whose scaled value reaches the target), answered ranks are in-bounds, `None` exactly for `n == 0`/`den == 0` | `nearest_rank_index_matches_linear_scan_oracle` | VERIFIED (0 of 96 checks failed; n ≤ 32, num ≤ 64, den ≤ 32, unwind 40) |
| P2 | Float-q refusal: `nearest_rank_fraction` is `None` exactly for NaN, q outside `[0, 1]`, or an empty slice — full symbolic q domain | `nearest_rank_fraction_refuses_exactly_outside_the_unit_interval` | VERIFIED (0 of 196 checks failed; ≤ 16 elems) |
| P3 | Monotonicity: for q1 ≤ q2 in `[0, 1]` over the same sorted slice, larger q never selects a smaller-ranked element (total_cmp order cannot decrease) | `nearest_rank_fraction_is_monotone_in_q` | VERIFIED (0 of 234 checks failed; ≤ 16 elems) |

## Lean tier

Not claimed. The rank math is a one-line exact `u128` ceiling
division plus a clamp; the model checker exhausted the interesting
fraction space, and a Lean statement would restate `div_ceil`. Claim
it only if a cross-crate theorem needs the rank function's
monotonicity compositionally (e.g. percentile-band routing proofs).

## Measurement tier

| Crate | Tier | Why | MS items N/A |
|---|---|---|---|
| algo-stream | T2 | Nearest-rank percentile math; consumers own the latency budgets | MS-6 (no service or deployment to attach percentile budgets to), MS-7 (not distributed as a binary), MS-12 (no telemetry or sampling estimators) |

All items not listed N/A apply at the T2 column of the measurement
standard (MS-1 is this declaration; gating where the column marks G,
advisory where it marks A).
