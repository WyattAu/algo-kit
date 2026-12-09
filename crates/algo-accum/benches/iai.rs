//! Deterministic counter benchmarks (ADR-0022): iai gates regressions,
//! criterion-style wall clock does not.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
#![allow(clippy::cast_sign_loss, clippy::cast_possible_wrap)]
// the group macro generates undocumented pub items; bench target only
#![allow(missing_docs)]

use algo_accum::oracle::naive_sum;
use algo_accum::{kahan_sum, neumaier_sum, Welford};
use iai_callgrind::{library_benchmark, library_benchmark_group, main};
use std::hint::black_box;

/// Alternating huge/small magnitudes: the case where naive summation loses
/// low-order bits and compensation earns its keep. Deterministic, no RNG.
fn mixed_input() -> Vec<f64> {
    (0..1024)
        .map(|i| {
            if i % 2 == 0 {
                1e12 + f64::from(i as u16)
            } else {
                1e-3 * f64::from((i % 7) as u16 + 1)
            }
        })
        .collect()
}

#[library_benchmark]
#[benches::mixed(mixed_input())]
fn bench_naive(xs: Vec<f64>) -> f64 {
    naive_sum(black_box(&xs).iter().copied())
}

#[library_benchmark]
#[benches::mixed(mixed_input())]
fn bench_kahan(xs: Vec<f64>) -> f64 {
    kahan_sum(black_box(&xs).iter().copied())
}

#[library_benchmark]
#[benches::mixed(mixed_input())]
fn bench_neumaier(xs: Vec<f64>) -> f64 {
    neumaier_sum(black_box(&xs).iter().copied())
}

#[library_benchmark]
#[benches::mixed(mixed_input())]
fn bench_welford(xs: Vec<f64>) -> f64 {
    let mut w = Welford::new();
    for x in black_box(&xs).iter().copied() {
        w.push(x);
    }
    w.mean()
}

library_benchmark_group!(
    name = bench_accumulators;
    benchmarks = bench_naive, bench_kahan, bench_neumaier, bench_welford
);
main!(library_benchmark_groups = bench_accumulators);
