# Requirements: algo-kit

## IO lane

Declared per the io-lanes contract (2026-12-13). Lanes: `native-only`,
`io_uring`, `both` (IO behind a trait), `wasm` (pure logic, stdio, clock, fs).

| Crate | Lane | Reason |
|-------|------|--------|
| algo-accum | wasm | Pure accumulation algorithms; no IO. |
| algo-rng | wasm | Pure RNG algorithms; entropy is caller-provided. |
| algo-search | wasm | Pure search algorithms; no IO. |
| algo-stream | wasm | In-memory stream transforms; no IO. |
