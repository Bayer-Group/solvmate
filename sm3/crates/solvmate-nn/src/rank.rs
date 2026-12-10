//! Weighted least-squares solubility ranker supporting pairwise differences,
//! model absolute anchors, and optional user-supplied experimental anchor measurements.

/// A pairwise relative solubility observation: `log_s[idx_b] - log_s[idx_a] ≈ delta_log_s`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairwiseObs {
    pub idx_a: usize,
    pub idx_b: usize,
    pub delta_log_s: f64,
    pub weight: f64,
}

/// An absolute solubility anchor: `log_s[idx] ≈ log_s` (from model or lab experiment).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnchorObs {
    pub idx: usize,
    pub log_s: f64,
    pub weight: f64,
}

/// Solves the weighted least-squares system combining pairwise relative predictions and
/// absolute anchors for `n` solvent conditions.
///
/// Minimizes:
///   `sum_k w_k * (s[b_k] - s[a_k] - delta_k)^2 + sum_j u_j * (s[i_j] - y_j)^2`
///
/// When `anchors` is empty (pure relative ranking), adds a zero-mean gauge constraint so the
/// solution is unique and centered at `0.0`.
///
/// Returns `None` if `n == 0` or the system is numerically singular.
#[must_use]
pub fn solve_least_squares(
    n: usize,
    pairs: &[PairwiseObs],
    anchors: &[AnchorObs],
) -> Option<Vec<f64>> {
    if n == 0 {
        return None;
    }

    // Build normal equations A * x = rhs where A = M^T W M (n x n symmetric) and rhs = M^T W y.
    let mut a = vec![0.0_f64; n * n];
    let mut rhs = vec![0.0_f64; n];

    for p in pairs {
        if p.idx_a >= n || p.idx_b >= n || p.idx_a == p.idx_b || p.weight <= 0.0 {
            continue;
        }
        let w = p.weight;
        a[p.idx_a * n + p.idx_a] += w;
        a[p.idx_b * n + p.idx_b] += w;
        a[p.idx_a * n + p.idx_b] -= w;
        a[p.idx_b * n + p.idx_a] -= w;
        rhs[p.idx_a] -= w * p.delta_log_s;
        rhs[p.idx_b] += w * p.delta_log_s;
    }

    let mut has_positive_anchor = false;
    for anc in anchors {
        if anc.idx >= n || anc.weight <= 0.0 {
            continue;
        }
        has_positive_anchor = true;
        a[anc.idx * n + anc.idx] += anc.weight;
        rhs[anc.idx] += anc.weight * anc.log_s;
    }

    if !has_positive_anchor {
        // Enforce sum_i s_i = 0 cleanly by adding (1/n) * 1 * 1^T to A (preserves relative diffs).
        #[allow(clippy::cast_precision_loss)]
        let gauge = 1.0_f64 / (n as f64);
        for v in &mut a {
            *v += gauge;
        }
    }

    // Tiny diagonal regularization prevents singularity on disconnected pairwise subgraphs.
    for i in 0..n {
        a[i * n + i] += 1e-12;
    }

    gaussian_elimination_solve(n, &mut a, &mut rhs)
}

/// Solves dense `n x n` linear system `a * x = b` via Gaussian elimination with partial pivoting.
fn gaussian_elimination_solve(n: usize, a: &mut [f64], b: &mut [f64]) -> Option<Vec<f64>> {
    for col in 0..n {
        // Find pivot row with largest absolute entry in `col`.
        let mut pivot_row = col;
        let mut max_abs = a[col * n + col].abs();
        for row in (col + 1)..n {
            let val = a[row * n + col].abs();
            if val > max_abs {
                max_abs = val;
                pivot_row = row;
            }
        }
        if max_abs < 1e-15 {
            return None;
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            b.swap(col, pivot_row);
        }

        let pivot = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    for row in (0..n).rev() {
        let mut sum = b[row];
        for col in (row + 1)..n {
            sum -= a[row * n + col] * x[col];
        }
        x[row] = sum / a[row * n + row];
    }
    Some(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_pairwise_matches_v2_doctest() {
        // Matches sm2/model.py doctest: true ordering [0, 1, 2, 3] -> centered [-1.5, -0.5, 0.5, 1.5]
        let truth = [0.0_f64, 1.0, 2.0, 3.0];
        let mut pairs = Vec::new();
        for a in 0..4 {
            for b in 0..4 {
                if a != b {
                    pairs.push(PairwiseObs {
                        idx_a: a,
                        idx_b: b,
                        delta_log_s: truth[b] - truth[a],
                        weight: 1.0,
                    });
                }
            }
        }
        let sol = solve_least_squares(4, &pairs, &[]).unwrap_or_default();
        assert_eq!(sol.len(), 4);
        for (got, expected) in sol.iter().zip([-1.5_f64, -0.5, 0.5, 1.5]) {
            assert!((got - expected).abs() < 1e-9, "got {got}, expected {expected}");
        }
    }

    #[test]
    fn experimental_anchor_shifts_entire_curve_accurately() {
        // Relative predictions say s[1] - s[0] = +1.0, s[2] - s[1] = +0.5;
        // user supplies ONE experimental anchor (s[0] = -2.0), calibrating the entire curve
        // without crystal-lattice offset bias from absolute predictions.
        let pairs = [
            PairwiseObs { idx_a: 0, idx_b: 1, delta_log_s: 1.0, weight: 1.0 },
            PairwiseObs { idx_a: 1, idx_b: 2, delta_log_s: 0.5, weight: 1.0 },
            PairwiseObs { idx_a: 0, idx_b: 2, delta_log_s: 1.5, weight: 1.0 },
        ];
        let anchors = [AnchorObs { idx: 0, log_s: -2.0, weight: 100.0 }];
        let sol = solve_least_squares(3, &pairs, &anchors).unwrap_or_default();
        assert!((sol[0] - (-2.0)).abs() < 1e-6, "sol={sol:?}");
        assert!((sol[1] - (-1.0)).abs() < 1e-6, "sol={sol:?}");
        assert!((sol[2] - (-0.5)).abs() < 1e-6, "sol={sol:?}");
    }
}
