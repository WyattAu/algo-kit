//! Naive reference forms: the forever-oracle. The rank is found by a
//! linear scan (`r` is the rank iff `r * den >= n * num`) — an
//! independent formulation of the ceil arithmetic, no multiply-add
//! trick, no clamping shortcuts. Do not optimize this module; do not
//! delete it.

/// Linear-scan nearest-rank index: the smallest `r in 1..=n` with
/// `r * den >= n * num`, or `None` for `n == 0` / `den == 0`. Matches
/// [`crate::nearest_rank_index`] including the clamp semantics
/// (`num == 0` -> index 0; any fraction past 1 -> index `n - 1`).
#[must_use]
pub fn naive_nearest_rank_index(n: usize, num: usize, den: usize) -> Option<usize> {
    if n == 0 || den == 0 {
        return None;
    }
    let target = n.checked_mul(num)?;
    let mut r = 1usize;
    loop {
        match r.checked_mul(den) {
            // the smallest rank whose scaled value reaches the target
            Some(scaled) if scaled >= target => return Some(r - 1),
            _ => {}
        }
        if r == n {
            // every rank below n fell short: the clamp puts the answer
            // at the maximum
            return Some(n - 1);
        }
        r += 1;
    }
}
