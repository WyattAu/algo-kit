# REQUIREMENTS.md — algo-accum

Proof tiers for the compensated summation and online statistics. The
crate's accuracy contract — exact compensated sums on representable
inputs, the non-finite poison guards, the Some/None construction
surfaces, and Welford's agreement with the two-pass oracle — is
claimed at three tiers; this file lists the evidence per tier (A3
acceptance).

## Property tier (property tests, `tests/` + proptest)

Sampled over random inputs in CI (`rust-kit` quality job): Neumaier
exactness against the exact integer sum on integer-valued addends,
Neumaier/Kahan domination of the naive fold, the incremental struct
matching the free fold bit-for-bit, Welford within documented
tolerances of the two-pass oracle, Ewma construction inside `(0, 1)`.

## Model-checking tier (kani, `src/verify.rs`)

Exhaustive over symbolic bounded inputs — the properties property
tests can only sample. Verified with cargo-kani 0.67.0 on 2026-12-04;
rerun via `cargo kani` from the crate directory. The workstation was
under concurrent solver load from another session, so widths were
shrunk stepwise (each shrink itself verified before adoption) to keep
CBMC's witness extraction inside a minutes-scale budget; the bounds
are recorded per harness. The guard and construction harnesses cover
full unbounded domains (complete f64 for pushes and alpha).

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | Exactness: `kahan_sum`/`neumaier_sum` equal the exact sum on bounded integer-valued addends; the incremental `Neumaier` struct matches the free fold bit-for-bit; empty accumulator is the identity | `compensated_sums_are_exact_on_integer_addends` | VERIFIED (0 of 234 checks failed; 4-term shape, first two terms symbolic, unwind 6) |
| P2 | Guard totality: non-finite pushes are no-ops for `Welford` and `Ewma`; finite first pushes initialize exactly; variance surfaces refuse below two samples — full-domain symbolic pushes | `poison_guards_and_option_surfaces` | VERIFIED (0 of 260 checks failed; complete f64 domain) |
| P3 | Construction contract: `Ewma::new`/`Ewma::half_life` are `Some` iff alpha is finite and inside `(0, 1)` — full symbolic alpha domain, NaN and infinities included | `ewma_construction_is_some_exactly_inside_the_open_interval` | VERIFIED (0 of 67 checks failed) |
| P4 | Welford agreement: running mean and sample variance track the two-pass oracle within the documented tolerances (mean 1e-9·max(1, \|mean\|); variance 1e-6·max(1, \|var\|)) on bounded unit-magnitude inputs | `welford_matches_two_pass_oracle_on_unit_inputs` | VERIFIED (0 of 177 checks failed; 3-term shape (the divisor-3 rounding case), first two terms symbolic, unwind 6) |

## Lean tier

Not claimed. The accuracy claims are floating-point rounding
statements; Lean would need a full IEEE-754 model to restate them,
and the model checker already exhausts the bounded domains the crate
claims. Claim a Lean tier only if a cross-crate money algebra theorem
(e.g. allocation sum-to-gross over `Fixed`/compensated accumulators)
needs compositional reasoning that sampling and model checking cannot
close.

## Measurement tier

| Crate | Tier | Why | MS items N/A |
|---|---|---|---|
| algo-accum | T2 | Numeric kernel (compensated sums, online statistics) folded into hot loops by consumers | MS-6 (no service or deployment to attach percentile budgets to), MS-7 (not distributed as a binary), MS-12 (no telemetry or sampling estimators) |

All items not listed N/A apply at the T2 column of the measurement
standard (MS-1 is this declaration; gating where the column marks G,
advisory where it marks A).
