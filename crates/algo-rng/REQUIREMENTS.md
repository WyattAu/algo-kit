# REQUIREMENTS.md — algo-rng

Proof tiers for the deterministic PRNGs. The crate's headline contract
— same seed, bit-identical sequence, spec-form oracle identity, and the
zero-state seeding discipline — is claimed at three tiers; this file
lists the evidence per tier (A3 acceptance).

## Property tier (property tests, `tests/` + proptest)

Sampled over random seeds in CI (`rust-kit` quality job): each
optimized form is bit-identical to its `src/oracle.rs` spec form
(SplitMix64 per Steele-Lea-Flood Table 8 line 3, Xorshift128+ per the
Vigna 2014 listing, PCG32 per pcg_basic); the SplitMix64 golden value
for seed 0 is locked.

## Model-checking tier (kani, `src/verify.rs`)

Exhaustive over symbolic states, three draws per generator. Verified
with cargo-kani 0.67.0 on 2026-12-04; rerun via `cargo kani` from the
crate directory. Note: chained symbolic 64×64 multiplies are the SAT
solver's worst case, so seed domains are bounded where noted — the
bit-identity claim is width-independent (identical integer ops), and
the full-domain xorshift harness (no multiplies) anchors the unbounded
end. Bounds were shrunk from full-width/3-draw first attempts that
exceeded the minutes-scale budget.

| ID | Property | Harness | Result |
|---|---|---|---|
| P1 | Determinism: identically-seeded generators emit identical streams | all three harnesses | VERIFIED |
| P2 | Oracle identity: each optimized form is bit-identical to its spec-form reference | `splitmix_is_deterministic_and_matches_oracle` (0 of 101; 16-bit seeds, 3 draws), `xorshift_rejects_zero_state_and_matches_oracle` (0 of 137; full `[u64; 2]` domain), `pcg32_is_deterministic_and_matches_oracle` (0 of 115; 16-bit state/stream, 2 draws) | VERIFIED |
| P3 | Seeding discipline + totality: Xorshift128+ rejects exactly the all-zero state; draws never panic on any symbolic state | `xorshift_rejects_zero_state_and_matches_oracle` | VERIFIED (None iff both halves are zero, full domain) |

## Lean tier

Not claimed. The generators are fixed integer recurrences; the
bit-identity statement is definitional once the ops match. A Lean tier
would only pay off for stream-disjointness theorems over PCG stream
ids (the doc's "distinct streams are uncorrelated" is statistical, not
a bit-level claim, and is deliberately not stated as a proof
obligation here).

## Measurement tier

| Crate | Tier | Why | MS items N/A |
|---|---|---|---|
| algo-rng | T2 | Deterministic PRNG leaf; correctness and distribution claims, no runtime service | MS-6 (no service or deployment to attach percentile budgets to), MS-7 (not distributed as a binary), MS-12 (no telemetry or sampling estimators) |

All items not listed N/A apply at the T2 column of the measurement
standard (MS-1 is this declaration; gating where the column marks G,
advisory where it marks A).
