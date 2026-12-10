//! Dense `f32` matrix multiplication (GEMM):
//! - On macOS: calls Apple's built-in `Accelerate.framework` `cblas_sgemm` (AMX on Apple Silicon)
//!   with zero external Cargo dependencies.
//! - On WASM / Linux / Windows: uses a safe, cache-friendly pure-Rust fallback.

/// Row-major `CBLAS` layout constant.
#[cfg(target_os = "macos")]
const CBLAS_ROW_MAJOR: i32 = 101;
/// `CBLAS` no-transpose flag.
#[cfg(target_os = "macos")]
const CBLAS_NO_TRANS: i32 = 111;
/// `CBLAS` transpose flag.
#[cfg(target_os = "macos")]
const CBLAS_TRANS: i32 = 112;

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
}

/// Returns `true` when compiled with Apple `Accelerate.framework` (AMX) GEMM enabled.
#[must_use]
pub const fn using_accelerate() -> bool {
    cfg!(target_os = "macos")
}

/// Computes row-major `C = alpha * op(A) * op(B) + beta * C`.
///
/// Dimensions:
/// - `op(A)` is `(m x k)` (`A` is `(m x k)` if `!trans_a`, else `(k x m)`)
/// - `op(B)` is `(k x n)` (`B` is `(k x n)` if `!trans_b`, else `(n x k)`)
/// - `C` is `(m x n)`
///
/// Returns `false` if any slice length does not match the specified dimensions.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn gemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) -> bool {
    if m == 0 || n == 0 {
        return true;
    }
    let Some(a_len) = m.checked_mul(k) else {
        return false;
    };
    let Some(b_len) = k.checked_mul(n) else {
        return false;
    };
    let Some(c_len) = m.checked_mul(n) else {
        return false;
    };
    if a.len() != a_len || b.len() != b_len || c.len() != c_len {
        return false;
    }
    if k == 0 {
        if beta == 0.0 {
            c.fill(0.0);
        } else if (beta - 1.0).abs() > f32::EPSILON {
            for v in c.iter_mut() {
                *v *= beta;
            }
        }
        return true;
    }

    #[cfg(target_os = "macos")]
    {
        if let (Ok(mi), Ok(ni), Ok(ki), Ok(_), Ok(_), Ok(_)) = (
            i32::try_from(m),
            i32::try_from(n),
            i32::try_from(k),
            i32::try_from(a_len),
            i32::try_from(b_len),
            i32::try_from(c_len),
        ) {
            let lda = if trans_a { mi } else { ki };
            let ldb = if trans_b { ki } else { ni };
            let ldc = ni;
            let ta = if trans_a { CBLAS_TRANS } else { CBLAS_NO_TRANS };
            let tb = if trans_b { CBLAS_TRANS } else { CBLAS_NO_TRANS };
            // SAFETY: Slice lengths `a.len() == m * k`, `b.len() == k * n`, and `c.len() == m * n`
            // were validated above, and leading dimensions match row-major storage.
            #[allow(unsafe_code)]
            unsafe {
                cblas_sgemm(
                    CBLAS_ROW_MAJOR,
                    ta,
                    tb,
                    mi,
                    ni,
                    ki,
                    alpha,
                    a.as_ptr(),
                    lda,
                    b.as_ptr(),
                    ldb,
                    beta,
                    c.as_mut_ptr(),
                    ldc,
                );
            }
            return true;
        }
    }

    gemm_fallback(trans_a, trans_b, m, n, k, alpha, a, b, beta, c)
}

/// Pure-Rust safe GEMM fallback (`C = alpha * op(A) * op(B) + beta * C`).
///
/// Exposed publicly for WASM/non-macOS targets and for parity/speed benchmarking against AMX.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn gemm_fallback(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) -> bool {
    let Some(a_len) = m.checked_mul(k) else {
        return false;
    };
    let Some(b_len) = k.checked_mul(n) else {
        return false;
    };
    let Some(c_len) = m.checked_mul(n) else {
        return false;
    };
    if a.len() != a_len || b.len() != b_len || c.len() != c_len {
        return false;
    }

    if beta == 0.0 {
        c.fill(0.0);
    } else if (beta - 1.0).abs() > f32::EPSILON {
        for v in c.iter_mut() {
            *v *= beta;
        }
    }

    match (trans_a, trans_b) {
        (false, false) => {
            for row in 0..m {
                let c_row = &mut c[row * n..(row + 1) * n];
                for mid in 0..k {
                    let a_val = alpha * a[row * k + mid];
                    let b_row = &b[mid * n..(mid + 1) * n];
                    for col in 0..n {
                        c_row[col] += a_val * b_row[col];
                    }
                }
            }
        }
        (false, true) => {
            for row in 0..m {
                let a_row = &a[row * k..(row + 1) * k];
                let c_row = &mut c[row * n..(row + 1) * n];
                for col in 0..n {
                    let b_row = &b[col * k..(col + 1) * k];
                    let mut sum = 0.0_f32;
                    for mid in 0..k {
                        sum += a_row[mid] * b_row[mid];
                    }
                    c_row[col] += alpha * sum;
                }
            }
        }
        (true, false) => {
            for mid in 0..k {
                let a_row = &a[mid * m..(mid + 1) * m];
                let b_row = &b[mid * n..(mid + 1) * n];
                for row in 0..m {
                    let a_val = alpha * a_row[row];
                    let c_row = &mut c[row * n..(row + 1) * n];
                    for col in 0..n {
                        c_row[col] += a_val * b_row[col];
                    }
                }
            }
        }
        (true, true) => {
            for row in 0..m {
                let c_row = &mut c[row * n..(row + 1) * n];
                for col in 0..n {
                    let b_row = &b[col * k..(col + 1) * k];
                    let mut sum = 0.0_f32;
                    for mid in 0..k {
                        sum += a[mid * m + row] * b_row[mid];
                    }
                    c_row[col] += alpha * sum;
                }
            }
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    #[allow(clippy::many_single_char_names)]
    fn accelerate_matches_pure_rust_all_transpose_modes() {
        let mut rng = Rng::new(12345);
        let (m, n, k) = (17, 23, 19);
        let a: Vec<f32> = (0..m * k).map(|_| rng.uniform(1.0)).collect();
        let b: Vec<f32> = (0..k * n).map(|_| rng.uniform(1.0)).collect();
        let init: Vec<f32> = (0..m * n).map(|_| rng.uniform(1.0)).collect();

        for (ta, tb) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut c_fast = init.clone();
            let mut c_ref = init.clone();
            assert!(gemm(ta, tb, m, n, k, 1.5, &a, &b, 0.5, &mut c_fast));
            assert!(gemm_fallback(ta, tb, m, n, k, 1.5, &a, &b, 0.5, &mut c_ref));
            let max_diff = c_fast
                .iter()
                .zip(&c_ref)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "transpose=({ta},{tb}) max_diff={max_diff} exceeded 1e-4"
            );
        }
    }
}
