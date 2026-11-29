# AGENTS.md

Canonical algorithms library for the estate (roadmap Part 2, A1 seed). One
concern per crate under `crates/algo-*`; this repo consumes the estate
tier-A gate via the shared rust-kit workflow.

## The contract

- Read `docs/ROADMAP.md` (Part 2) in WyattAu/engineering-standards before
  adding a crate: the challenger pipeline (oracle forever, proptest -> kani
  -> Lean proof ladder, iai-gated benches) is not optional.
- Hot path: no panics, no allocation, no syscalls. Tier-A lints deny the
  panic family; test targets may panic (module-level allow with a
  justification comment).
- Every crate ships: `src/oracle.rs` (naive reference, never optimized,
  never deleted), proptest differential tests against it, and an iai bench.
- Oracle test failure means the optimization is wrong, never that the oracle
  should be updated.
- Layer: L0/L1 leaf. Dependencies must never point up the stack; this repo
  must stay consumable by every domain crate (that is the point: the estate
  survey measured crates copying algorithms to avoid upward deps).
- `make bench` runs iai only; wall-clock verdicts wait for bench-hub (M-12).

## Commands

`make build test bench lint fmt fmt-check coverage contract ci` (see Makefile).
