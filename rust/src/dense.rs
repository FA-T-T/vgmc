//! Small dense kernels on packed lower-triangular storage.
//!
//! Entry `(i, j)` with `i >= j` lives at `i * (i + 1) / 2 + j`, so every
//! row prefix is contiguous. Group covariance blocks are small (tens to a
//! few hundred terms), so cache-friendly scalar loops outperform calling a
//! general BLAS for each group while using half the memory of full storage.

use crate::dd::{acc_prod, acc_prod_dd, finish, two_sum, DD};

#[inline(always)]
pub fn tri(i: usize) -> usize {
    i * (i + 1) / 2
}

#[inline(always)]
pub fn pidx(i: usize, j: usize) -> usize {
    if i >= j {
        tri(i) + j
    } else {
        tri(j) + i
    }
}

#[inline(always)]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    // Four independent accumulators let the compiler vectorize the loop.
    let n = a.len().min(b.len());
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let chunks = n / 4;
    for c in 0..chunks {
        let i = 4 * c;
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for i in 4 * chunks..n {
        s0 += a[i] * b[i];
    }
    (s0 + s1) + (s2 + s3)
}

/// In-place Cholesky factorization of a packed symmetric matrix.
///
/// Returns `false` when a pivot is not strictly positive and finite.
pub fn cholesky(a: &mut [f64], k: usize) -> bool {
    for i in 0..k {
        let ri = tri(i);
        for j in 0..=i {
            let rj = tri(j);
            let s = a[ri + j] - dot(&a[ri..ri + j], &a[rj..rj + j]);
            if i == j {
                if !(s > 0.0) || !s.is_finite() {
                    return false;
                }
                a[ri + i] = s.sqrt();
            } else {
                a[ri + j] = s / a[rj + j];
            }
        }
    }
    true
}

/// Solve `L y = b` in place.
#[inline]
pub fn forward(l: &[f64], k: usize, b: &mut [f64]) {
    for i in 0..k {
        let ri = tri(i);
        let s = b[i] - dot(&l[ri..ri + i], &b[..i]);
        b[i] = s / l[ri + i];
    }
}

/// Solve `L^T x = b` in place.
#[inline]
pub fn backward(l: &[f64], k: usize, b: &mut [f64]) {
    for i in (0..k).rev() {
        let ri = tri(i);
        let x = b[i] / l[ri + i];
        b[i] = x;
        for p in 0..i {
            b[p] -= l[ri + p] * x;
        }
    }
}

/// Solve `(L L^T) x = b` in place.
#[inline]
pub fn cho_solve(l: &[f64], k: usize, b: &mut [f64]) {
    forward(l, k, b);
    backward(l, k, b);
}

/// Packed lower triangle of `(L L^T)^{-1}` from a packed Cholesky factor.
pub fn spd_inverse(l: &[f64], k: usize) -> Vec<f64> {
    // Columns of L^{-1} by forward substitution, stored packed by rows.
    let mut linv = vec![0.0; tri(k)];
    let mut y = vec![0.0; k];
    for j in 0..k {
        for i in j..k {
            let ri = tri(i);
            let delta = if i == j { 1.0 } else { 0.0 };
            let s = delta - dot(&l[ri + j..ri + i], &y[j..i]);
            y[i] = s / l[ri + i];
            linv[ri + j] = y[i];
        }
    }
    // W = L^{-T} L^{-1}: row p of L^{-1} adds an outer product to W[..=p].
    let mut w = vec![0.0; tri(k)];
    for p in 0..k {
        let rp = tri(p);
        let row = &linv[rp..rp + p + 1];
        for i in 0..=p {
            let v = row[i];
            if v == 0.0 {
                continue;
            }
            let ri = tri(i);
            for j in 0..=i {
                w[ri + j] += v * row[j];
            }
        }
    }
    w
}

/// Symmetric packed residual in twice-working precision:
/// `out = rhs - A x` with `A` binary64 and `x`, `rhs` double-double.
///
/// Each packed row contributes a register dot product (`y_i`) and a scatter
/// (`y_j`, `j < i`), so every stored entry is read once.
pub fn residual_dd(a: &[f64], k: usize, x: &[DD], rhs: &[DD], out: &mut [DD]) {
    let mut yh = vec![0.0f64; k];
    let mut yl = vec![0.0f64; k];
    for i in 0..k {
        let ri = tri(i);
        let (xh, xl) = (x[i].hi, x[i].lo);
        let (mut dh, mut dl) = (0.0f64, 0.0f64);
        for j in 0..i {
            let v = a[ri + j];
            acc_prod(&mut dh, &mut dl, v, x[j].hi);
            dl = v.mul_add(x[j].lo, dl);
            acc_prod(&mut yh[j], &mut yl[j], v, xh);
            yl[j] = v.mul_add(xl, yl[j]);
        }
        let v = a[ri + i];
        acc_prod(&mut dh, &mut dl, v, xh);
        dl = v.mul_add(xl, dl);
        let (s, f) = two_sum(yh[i], dh);
        yh[i] = s;
        yl[i] += f + dl;
    }
    for i in 0..k {
        out[i] = rhs[i] - finish(yh[i], yl[i]);
    }
}

/// Double-double quadratic form `x^T A x` for packed symmetric `A`.
pub fn quadratic_dd(a: &[f64], k: usize, x: &[DD]) -> DD {
    let mut total = DD::ZERO;
    for i in 0..k {
        let ri = tri(i);
        let (mut h, mut l) = (0.0f64, 0.0f64);
        for j in 0..i {
            acc_prod_dd(&mut h, &mut l, a[ri + j], 0.0, x[j].hi, x[j].lo);
        }
        let row = finish(h, l);
        total += x[i] * (row * 2.0 + x[i] * a[ri + i]);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed(m: &[Vec<f64>]) -> Vec<f64> {
        let k = m.len();
        let mut out = vec![0.0; tri(k)];
        for i in 0..k {
            for j in 0..=i {
                out[tri(i) + j] = m[i][j];
            }
        }
        out
    }

    #[test]
    fn inverse_and_solve_agree() {
        let m = vec![
            vec![4.0, 1.0, 0.5],
            vec![1.0, 3.0, 0.25],
            vec![0.5, 0.25, 2.0],
        ];
        let mut l = packed(&m);
        assert!(cholesky(&mut l, 3));
        let w = spd_inverse(&l, 3);
        let mut b = vec![1.0, -2.0, 0.5];
        let orig = b.clone();
        cho_solve(&l, 3, &mut b);
        for i in 0..3 {
            let mut s = 0.0;
            for j in 0..3 {
                s += w[pidx(i, j)] * orig[j];
            }
            assert!((s - b[i]).abs() < 1e-14);
            let mut r = 0.0;
            for j in 0..3 {
                r += m[i][j] * b[j];
            }
            assert!((r - orig[i]).abs() < 1e-14);
        }
    }

    #[test]
    fn rejects_indefinite() {
        let mut a = packed(&[vec![1.0, 2.0], vec![2.0, 1.0]]);
        assert!(!cholesky(&mut a, 2));
    }
}
