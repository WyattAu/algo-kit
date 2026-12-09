//! Deterministic counter benchmarks (ADR-0022): iai gates regressions,
//! criterion-style wall clock does not.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#![allow(missing_docs)]
// bench fixture offsets are static and in bounds by construction
#![allow(clippy::unwrap_used, clippy::expect_used)]

use algo_stream::{nearest_rank, nearest_rank_index};
use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use std::hint::black_box;

/// Fixed sorted input (1..=4096), built by iterator chain: no RNG.
fn sorted_input() -> Vec<u64> {
    (1u64..=4096).collect()
}

#[library_benchmark]
#[benches::fixed(sorted_input())]
fn bench_nearest_rank_p99(buf: Vec<u64>) -> u64 {
    *nearest_rank(black_box(&buf), 99, 100).expect("non-empty")
}

#[library_benchmark]
#[benches::fixed(sorted_input())]
fn bench_nearest_rank_p999(buf: Vec<u64>) -> u64 {
    *nearest_rank(black_box(&buf), 999, 1_000).expect("non-empty")
}

#[library_benchmark]
#[benches::fixed(4096)]
fn bench_index_math(n: usize) -> usize {
    nearest_rank_index(black_box(n), 99, 100).expect("n > 0")
}

library_benchmark_group!(
    name = bench_stream;
    benchmarks = bench_nearest_rank_p99, bench_nearest_rank_p999, bench_index_math
);
main!(library_benchmark_groups = bench_stream);
