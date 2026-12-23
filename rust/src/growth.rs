//! Schur-guided QWC group growth with incremental Cholesky updates.
//!
//! The reference implementation refactors the whole group block and
//! re-whitens every extension option at each greedy step, costing
//! `O(k^3 + k^2 m)` per step and `O(K^4 + K^3 m)` per seed for a final group
//! size `K` and `m` options. Here the whitened cross covariances
//! `w_j = L^{-1} Sigma_{G,j}`, residual responses and Schur denominators are
//! updated in place when a term joins the group (a bordered Cholesky step),
//! so each step costs `O(k m)` and a seed costs `O(K^2 m)`. Compatibility is
//! tested on packed Pauli masks, so no `n x n` matrix is required.

use crate::dense::{self, tri};
use crate::pauli::PauliTable;
use crate::source::CovSource;
use crate::Failure;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Full,
    Diagonal,
}

pub struct Grown {
    pub seed: usize,
    pub support: Vec<usize>,
    pub basis: String,
    pub score: f64,
}

const UNAVAILABLE: &str = "Growth covariance entries are unavailable";
const NONPOSITIVE: &str = "Nonpositive Schur residual variance";

/// Embedded precision score `mu_S^T (Sigma_S + ridge I)^{-1} mu_S`.
pub fn score(
    source: &dyn CovSource,
    group: &[usize],
    mu: &[f64],
    ridge: f64,
) -> Result<f64, Failure> {
    let k = group.len();
    let mut l = source.block(group).map_err(Failure::Value)?;
    for a in 0..k {
        l[tri(a) + a] += ridge;
    }
    if !dense::cholesky(&mut l, k) {
        return Err(Failure::LinAlg("Matrix is not positive definite".into()));
    }
    let mut y: Vec<f64> = group.iter().map(|&i| mu[i]).collect();
    dense::forward(&l, k, &mut y);
    Ok(dense::dot(&y, &y))
}

/// Select the best option: largest value, lowest term index on ties.
#[inline]
fn select(values: impl Iterator<Item = (f64, usize)>) -> Option<(usize, usize)> {
    let mut best: Option<(f64, usize, usize)> = None;
    for (pos, (v, term)) in values.enumerate() {
        match best {
            None => best = Some((v, term, pos)),
            Some((bv, bt, _)) => {
                if v > bv || (v == bv && term < bt) || (bv.is_nan() && !v.is_nan()) {
                    best = Some((v, term, pos));
                }
            }
        }
    }
    best.map(|(_, term, pos)| (term, pos))
}

pub fn grow(
    seed: usize,
    table: &PauliTable,
    growth_mu: &[f64],
    scoring_mu: &[f64],
    source: &dyn CovSource,
    ridge: f64,
    mode: Mode,
) -> Result<Grown, Failure> {
    let n = table.n_terms;
    let mut group = vec![seed];
    let mut opts: Vec<usize> = (0..n)
        .filter(|&j| j != seed && table.compatible(seed, j))
        .collect();
    match mode {
        Mode::Diagonal => {
            let mut values: Vec<f64> = Vec::with_capacity(opts.len());
            for &j in &opts {
                let d = source.entry(j, j);
                if !d.is_finite() {
                    return Err(Failure::Value(crate::source::UNAVAILABLE.into()));
                }
                values.push(growth_mu[j] * growth_mu[j] / (d + ridge));
            }
            while let Some((t, pos)) = select(values.iter().cloned().zip(opts.iter().cloned())) {
                group.push(t);
                opts.remove(pos);
                values.remove(pos);
                let mut keep = 0;
                for p in 0..opts.len() {
                    if table.compatible(t, opts[p]) {
                        opts[keep] = opts[p];
                        values[keep] = values[p];
                        keep += 1;
                    }
                }
                opts.truncate(keep);
                values.truncate(keep);
            }
        }
        Mode::Full => {
            let d0 = source.entry(seed, seed) + ridge;
            if !d0.is_finite() {
                return Err(Failure::Value(UNAVAILABLE.into()));
            }
            if !(d0 > 0.0) {
                return Err(Failure::LinAlg("Matrix is not positive definite".into()));
            }
            // Packed rows of the group Cholesky factor and whitened response.
            let mut lrows: Vec<f64> = vec![d0.sqrt()];
            let mut wr: Vec<f64> = vec![growth_mu[seed] / lrows[0]];
            let m0 = opts.len();
            let mut stride = 8usize;
            let mut w = vec![0.0f64; m0 * stride];
            let mut resid = vec![0.0f64; m0];
            let mut den = vec![0.0f64; m0];
            for (p, &j) in opts.iter().enumerate() {
                let cross = source.entry(seed, j);
                let diag = source.entry(j, j);
                if !cross.is_finite() || !diag.is_finite() {
                    return Err(Failure::Value(UNAVAILABLE.into()));
                }
                let wj = cross / lrows[0];
                w[p * stride] = wj;
                resid[p] = growth_mu[j] - wr[0] * wj;
                den[p] = (diag + ridge) - wj * wj;
            }
            let mut k = 1usize;
            while !opts.is_empty() {
                if den.iter().any(|&d| !(d > 0.0)) {
                    return Err(Failure::Arithmetic(NONPOSITIVE.into()));
                }
                let (t, pt) = select(
                    resid
                        .iter()
                        .zip(&den)
                        .map(|(r, d)| r * r / d)
                        .zip(opts.iter().cloned()),
                )
                .expect("nonempty options");
                // Bordered Cholesky step: the new row is w_t and sqrt(den_t).
                let lkk = den[pt].sqrt();
                let row: Vec<f64> = w[pt * stride..pt * stride + k].to_vec();
                let wrk = resid[pt] / lkk;
                lrows.extend_from_slice(&row);
                lrows.push(lkk);
                wr.push(wrk);
                group.push(t);
                // Keep compatible options, compacting the per-option state.
                let mut keep = 0;
                for p in 0..opts.len() {
                    if p == pt || !table.compatible(t, opts[p]) {
                        continue;
                    }
                    if keep != p {
                        opts[keep] = opts[p];
                        resid[keep] = resid[p];
                        den[keep] = den[p];
                        w.copy_within(p * stride..p * stride + k, keep * stride);
                    }
                    keep += 1;
                }
                opts.truncate(keep);
                resid.truncate(keep);
                den.truncate(keep);
                if k + 1 > stride {
                    let new_stride = stride * 2;
                    let mut grown = vec![0.0f64; keep * new_stride];
                    for p in 0..keep {
                        grown[p * new_stride..p * new_stride + k]
                            .copy_from_slice(&w[p * stride..p * stride + k]);
                    }
                    w = grown;
                    stride = new_stride;
                }
                for p in 0..keep {
                    let j = opts[p];
                    let cross = source.entry(t, j);
                    if !cross.is_finite() {
                        return Err(Failure::Value(UNAVAILABLE.into()));
                    }
                    let wj = &mut w[p * stride..p * stride + k + 1];
                    let v = (cross - dense::dot(&row, &wj[..k])) / lkk;
                    wj[k] = v;
                    resid[p] -= wrk * v;
                    den[p] -= v * v;
                }
                k += 1;
            }
            debug_assert_eq!(lrows.len(), tri(k));
        }
    }
    let basis = table.group_basis(&group).expect("grown group is QWC");
    let full = table.complete(&basis, b'Z');
    let support = table.visible(&full);
    let value = score(source, &support, scoring_mu, ridge)?;
    Ok(Grown {
        seed,
        support,
        basis: table.basis_string(&full),
        score: value,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::DenseSource;

    /// Reference greedy step: refactor the augmented block for each option.
    fn reference_increment(
        m: &[f64],
        n: usize,
        group: &[usize],
        j: usize,
        mu: &[f64],
        ridge: f64,
    ) -> f64 {
        let src = DenseSource { m, n };
        let base = score(&src, group, mu, ridge).unwrap();
        let mut g = group.to_vec();
        g.push(j);
        score(&src, &g, mu, ridge).unwrap() - base
    }

    #[test]
    fn incremental_growth_matches_refactorization() {
        // All-Z words are mutually QWC; growth then orders all terms.
        let words: Vec<String> = ["ZII", "IZI", "IIZ", "ZZI", "IZZ", "ZIZ"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let table = PauliTable::new(&words).unwrap();
        let n = words.len();
        let mut state = 7u64;
        let mut rnd = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let b: Vec<f64> = (0..n * n).map(|_| rnd()).collect();
        let mut m = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut s = if i == j { 1.0 } else { 0.0 };
                for p in 0..n {
                    s += b[i * n + p] * b[j * n + p];
                }
                m[i * n + j] = s;
            }
        }
        let mu: Vec<f64> = (0..n).map(|_| rnd()).collect();
        let src = DenseSource { m: &m, n };
        let grown = grow(0, &table, &mu, &mu, &src, 1e-8, Mode::Full).unwrap();
        assert_eq!(grown.support, (0..n).collect::<Vec<_>>());
        // Replay the greedy order with explicit refactorization.
        let mut group = vec![0usize];
        let mut remaining: Vec<usize> = (1..n).collect();
        while !remaining.is_empty() {
            let mut best = (f64::NEG_INFINITY, usize::MAX, 0);
            for (p, &j) in remaining.iter().enumerate() {
                let v = reference_increment(&m, n, &group, j, &mu, 1e-8);
                if v > best.0 {
                    best = (v, j, p);
                }
            }
            group.push(best.1);
            remaining.remove(best.2);
        }
        let full = score(&src, &group, &mu, 1e-8).unwrap();
        assert!((full - grown.score).abs() < 1e-10 * full.abs().max(1.0));
    }
}
