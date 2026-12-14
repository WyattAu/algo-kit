//! Allocation budget for the search hot path (measurement standard MS-4,
//! audit 2026-12-09 wave 2): a representative sorted input is built and
//! searched inside the measured window; the committed
//! `alloc_budget.budget` is the ceiling.
//!
//! The counting allocator is probe-only: the library stays unsafe-free.

// wasmtime is run without a preopened dir and the budget file is read from
// disk (io-lanes 2026-12-13): native-only.
#![cfg(not(target_family = "wasm"))]
#![allow(unsafe_code)] // probe-only counting allocator; the library stays unsafe-free
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use algo_search::{exponential_search, lower_bound, upper_bound};

#[global_allocator]
static TRACKING: alloc_kit::Tracking = alloc_kit::Tracking;

#[test]
fn alloc_budget() {
    alloc_kit::reset();

    // measured window: representative sorted input + the search hot path
    let xs: Vec<f64> = (0..1024).map(|i| f64::from(i) * 0.5).collect();
    let mut hits = 0usize;
    for q in [0.0, 255.5, 511.0, 511.75] {
        hits += usize::from(exponential_search(&xs, q).is_some());
        hits += lower_bound(&xs, q);
        hits += upper_bound(&xs, q);
    }
    std::hint::black_box(hits);

    let snap = alloc_kit::snapshot();
    let path = std::path::Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/alloc_budget.budget"
    ));
    let budgets = alloc_kit::load_budget_file(path).expect("budget file loads");
    let (name, budget) = budgets
        .iter()
        .find(|(n, _)| n == "algo-search-hot")
        .expect("algo-search-hot entry");
    budget
        .check(name, snap)
        .unwrap_or_else(|v| panic!("{v}; snapshot {snap:?}"));
}
