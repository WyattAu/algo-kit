//! Deterministic counter benchmarks (ADR-0022): iai gates regressions,
//! criterion-style wall clock does not.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#![allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
// the group macro generates undocumented pub items; bench target only
#![allow(missing_docs)]

use algo_rng::{Pcg32, SplitMix64, Xorshift128Plus};
use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use std::hint::black_box;

#[library_benchmark]
fn bench_splitmix64() -> u64 {
    let mut g = SplitMix64::new(0x9E37_79B9_7F4A_7C15);
    black_box(g.next_u64())
}

/// Setup runs outside measurement: `new` cannot reject this non-zero pair,
/// so the Option wrapper costs one predictable branch inside the window.
fn xorshift_setup() -> Option<Xorshift128Plus> {
    Xorshift128Plus::new([0x1234_5678, 0x9ABC_DEF0])
}

#[library_benchmark]
#[benches::fixed(xorshift_setup())]
fn bench_xorshift128p(state: Option<Xorshift128Plus>) -> u64 {
    black_box(state).map_or(0, |mut g| g.next_u64())
}

// fixed constant state/stream pair (O'Neill's documented defaults)
#[library_benchmark]
fn bench_pcg32() -> u32 {
    let mut g = Pcg32::new(0x853C_49E6_748F_EA9B, 0xDA3E_39CB_94B9_5BDB);
    black_box(g.next_u32())
}

library_benchmark_group!(
    name = bench_rng;
    benchmarks = bench_splitmix64, bench_xorshift128p, bench_pcg32
);
main!(library_benchmark_groups = bench_rng);
