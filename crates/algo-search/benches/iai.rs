//! Deterministic counter benchmarks (ADR-0022): iai gates regressions,
//! criterion-style wall clock does not.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#![allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
// the group macro generates undocumented pub items; bench target only
#![allow(missing_docs)]

use algo_search::oracle::naive_lower_bound;
use algo_search::{exponential_search, lower_bound, partition_point};
use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use std::hint::black_box;

/// Fixed sorted input (0, 1, 2, ... 1023), built by iterator chain: no RNG.
fn sorted_input() -> Vec<f64> {
    (0u32..1024).map(f64::from).collect()
}

#[library_benchmark]
#[benches::fixed(sorted_input())]
fn bench_lower_bound(xs: Vec<f64>) -> usize {
    lower_bound(black_box(&xs), 683.5)
}

#[library_benchmark]
#[benches::fixed(sorted_input())]
fn bench_naive_lower_bound(xs: Vec<f64>) -> usize {
    naive_lower_bound(black_box(&xs), 683.5)
}

#[library_benchmark]
#[benches::fixed(sorted_input())]
fn bench_exponential_search(xs: Vec<f64>) -> Option<usize> {
    exponential_search(black_box(&xs), 683.0)
}

#[library_benchmark]
#[benches::fixed(1024, 1, 0)]
fn bench_partition_point(len: usize) -> usize {
    // virtual view: no slice materialized, the accessor is arithmetic
    partition_point(black_box(len), |i| black_box(i) >= 683)
}

library_benchmark_group!(
    name = bench_search;
    benchmarks = bench_lower_bound, bench_naive_lower_bound, bench_exponential_search, bench_partition_point
);
main!(library_benchmark_groups = bench_search);
