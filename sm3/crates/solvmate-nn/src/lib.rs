//! Zero-dependency neural network & ranking core for Solvmate 3.0.
//!
//! All code is safe Rust except for the optional macOS `Accelerate.framework`
//! `cblas_sgemm` FFI hook (Phase 2), which explicitly opts into `unsafe_code`.
//!
//! Planned modules (Phases 2–3):
//! - `tensor`: Dense `f32` tensor + pure-Rust tiled GEMM + optional macOS AMX `cblas_sgemm`
//! - `autograd`: Arena-based reverse-mode autodiff engine (`Vec<Node>` + `TensorId`)
//! - `gnn`: Lean `GINEConv` / `D-MPNN` encoder + gated attention readout
//! - `model`: Siamese antisymmetric pairwise predictor + absolute solubility predictor
//! - `optim`: `AdamW`, gradient clipping, and deterministic `SplitMix64` PRNG
//! - `rank`: Least-squares solver with optional experimental solubility anchoring

/// Minimal placeholder dense matrix multiplication (safe Rust fallback for WASM & non-macOS).
///
/// Computes `out = lhs * rhs` for row-major matrices `lhs (rows x inner)` and `rhs (inner x cols)`.
/// Returns `None` if input slice lengths do not match the given dimensions.
#[must_use]
pub fn matmul_fallback(
    lhs: &[f32],
    rhs: &[f32],
    rows: usize,
    inner: usize,
    cols: usize,
) -> Option<Vec<f32>> {
    if lhs.len() != rows.checked_mul(inner)? || rhs.len() != inner.checked_mul(cols)? {
        return None;
    }
    let mut out = vec![0.0_f32; rows.checked_mul(cols)?];
    for row in 0..rows {
        for mid in 0..inner {
            let lhs_val = lhs[row * inner + mid];
            let rhs_row = &rhs[mid * cols..(mid + 1) * cols];
            let out_row = &mut out[row * cols..(row + 1) * cols];
            for col in 0..cols {
                out_row[col] += lhs_val * rhs_row[col];
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_2x2_identity() {
        let a = [1.0_f32, 2.0, 3.0, 4.0];
        let id = [1.0_f32, 0.0, 0.0, 1.0];
        let out = matmul_fallback(&a, &id, 2, 2, 2);
        assert_eq!(out.as_deref(), Some(a.as_slice()));
    }
}
