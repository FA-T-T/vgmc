//! Matrix-free Jacobi-PCG precision solver with compact group-inverse factors.
//!
//! Absorbs the low-rank Pivoted-Cholesky Woodbury compression and packed
//! inverse Cholesky factor (`R_b = L_b^{-1}`, `B_b^{-1} = R_b^T R_b`) kernels
//! from Paper 1 (`vgmc_general.rs`) into `vgmc._rust`, enabling `Engine` to
//! auto-dispatch large or fill-heavy problems (`n > 4096`) without assembling
//! global precision or Cholesky matrices.

use std::sync::Arc;
use std::time::Instant;

use rayon::prelude::*;
use rayon::ThreadPool;

use crate::dd::DD;
use crate::dense::{self, pidx, tri};
use crate::engine::run;
use crate::Failure;

/// Compact SPD inverse representation of a regularized group block `B_b = Gamma_b + ridge I`.
pub enum GroupFactor {
    Empty,
    Scalar {
        term: u32,
        inv_val: f64,
    },
    SmallInv {
        terms: Vec<u32>,
        inv_b: Vec<f64>,
        diag_inv: Vec<f64>,
    },
    Woodbury {
        terms: Vec<u32>,
        rank: usize,
        l_mat: Vec<f64>,
        chol_w: Vec<f64>,
        ridge: f64,
        diag_inv: Vec<f64>,
    },
    /// Packed lower-triangular `R_b = L_b^{-1}` (`B_b^{-1} = R_b^T R_b`, TRMV without divisions).
    PackedRInv {
        terms: Vec<u32>,
        d: usize,
        r_packed: Vec<f64>,
        diag_inv: Vec<f64>,
    },
}

/// Try Pivoted Cholesky on unregularized packed `phys_blk` (`tri(d)`) up to `max_rank = d / 2`.
/// Aborts early at `step == 12.min(d / 4)` if the residual diagonal remains > `0.05 * init_max_d`.
fn try_pivoted_cholesky_packed(
    phys_blk: &[f64],
    d: usize,
    ridge: f64,
    max_rank: usize,
) -> Option<(Vec<f64>, usize)> {
    if d <= 16 || max_rank == 0 || ridge <= 0.0 {
        return None;
    }
    let mut diag: Vec<f64> = (0..d).map(|i| phys_blk[tri(i) + i].max(0.0)).collect();
    let init_max_d = diag.iter().copied().fold(0.0f64, f64::max);
    let early_check_step = 12usize.min(d / 4);
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(max_rank);

    for step in 0..max_rank {
        let mut piv = 0usize;
        let mut max_d = -1.0f64;
        for (i, &dv) in diag.iter().enumerate() {
            if dv > max_d {
                max_d = dv;
                piv = i;
            }
        }
        if max_d <= 1e-9 {
            let rank = cols.len();
            let mut l_mat = vec![0.0f64; d * rank];
            for t in 0..rank {
                for i in 0..d {
                    l_mat[i * rank + t] = cols[t][i];
                }
            }
            return Some((l_mat, rank));
        }
        if early_check_step > 0 && step == early_check_step && max_d > 0.05 * init_max_d {
            return None;
        }

        let inv_sqrt = 1.0 / max_d.sqrt();
        let mut col: Vec<f64> = (0..d).map(|i| phys_blk[pidx(i, piv)]).collect();
        for prev in &cols {
            let pv = prev[piv];
            if pv.abs() > 1e-18 {
                for i in 0..d {
                    col[i] -= pv * prev[i];
                }
            }
        }
        for i in 0..d {
            let v = col[i] * inv_sqrt;
            col[i] = v;
            diag[i] = (diag[i] - v * v).max(0.0);
        }
        diag[piv] = 0.0;
        cols.push(col);
    }

    let rem_max = diag.iter().copied().fold(0.0f64, f64::max);
    if rem_max <= 1e-9 {
        let rank = cols.len();
        let mut l_mat = vec![0.0f64; d * rank];
        for t in 0..rank {
            for i in 0..d {
                l_mat[i * rank + t] = cols[t][i];
            }
        }
        Some((l_mat, rank))
    } else {
        None
    }
}

impl GroupFactor {
    /// Compress an unregularized packed lower-triangular group block `phys_blk` + `ridge * I`.
    pub fn from_packed_block(
        terms_in: &[usize],
        phys_blk: &[f64],
        ridge: f64,
    ) -> Result<Self, Failure> {
        let d = terms_in.len();
        if phys_blk.len() != tri(d) {
            return Err(Failure::Value("Covariance block shape differs".into()));
        }
        if d == 0 {
            return Ok(GroupFactor::Empty);
        }
        if d == 1 {
            let val = phys_blk[0] + ridge;
            if !(val > 0.0) || !val.is_finite() {
                return Err(Failure::LinAlg("Matrix is not positive definite".into()));
            }
            return Ok(GroupFactor::Scalar {
                term: terms_in[0] as u32,
                inv_val: 1.0 / val,
            });
        }

        // Factor regularized block first to validate strict positive definiteness consistently with Engine::new.
        let mut l = phys_blk.to_vec();
        for a in 0..d {
            l[tri(a) + a] += ridge;
        }
        if !dense::cholesky(&mut l, d) {
            return Err(Failure::LinAlg("Matrix is not positive definite".into()));
        }

        let terms: Vec<u32> = terms_in.iter().map(|&t| t as u32).collect();
        if d <= 16 {
            let w_packed = dense::spd_inverse(&l, d);
            let mut inv_b = vec![0.0f64; d * d];
            let mut diag_inv = vec![0.0f64; d];
            for i in 0..d {
                diag_inv[i] = w_packed[tri(i) + i].max(0.0);
                for j in 0..=i {
                    let v = w_packed[tri(i) + j];
                    inv_b[i * d + j] = v;
                    inv_b[j * d + i] = v;
                }
            }
            return Ok(GroupFactor::SmallInv {
                terms,
                inv_b,
                diag_inv,
            });
        }

        // Adaptive low-rank Woodbury when exact rank <= d / 2.
        if let Some((l_mat, rank)) = try_pivoted_cholesky_packed(phys_blk, d, ridge, d / 2) {
            if rank == 0 {
                let inv_val = 1.0 / ridge;
                return Ok(GroupFactor::Woodbury {
                    terms,
                    rank: 0,
                    l_mat: Vec::new(),
                    chol_w: Vec::new(),
                    ridge,
                    diag_inv: vec![inv_val; d],
                });
            }
            let mut chol_w = vec![0.0f64; tri(rank)];
            for t in 0..rank {
                chol_w[tri(t) + t] = ridge;
            }
            for i in 0..d {
                let row = &l_mat[i * rank..(i + 1) * rank];
                for a in 0..rank {
                    let ra = row[a];
                    let ra_tri = tri(a);
                    for b in 0..=a {
                        chol_w[ra_tri + b] += ra * row[b];
                    }
                }
            }
            if !dense::cholesky(&mut chol_w, rank) {
                chol_w.fill(0.0);
                for t in 0..rank {
                    chol_w[tri(t) + t] = ridge + 1e-12;
                }
                for i in 0..d {
                    let row = &l_mat[i * rank..(i + 1) * rank];
                    for a in 0..rank {
                        let ra = row[a];
                        let ra_tri = tri(a);
                        for b in 0..=a {
                            chol_w[ra_tri + b] += ra * row[b];
                        }
                    }
                }
                if !dense::cholesky(&mut chol_w, rank) {
                    return Err(Failure::LinAlg("Matrix is not positive definite".into()));
                }
            }

            let inv_lam = 1.0 / ridge;
            let mut diag_inv = vec![0.0f64; d];
            let mut z = vec![0.0f64; rank];
            for i in 0..d {
                z.copy_from_slice(&l_mat[i * rank..(i + 1) * rank]);
                dense::forward(&chol_w, rank, &mut z);
                let norm2 = dense::dot(&z, &z);
                diag_inv[i] = ((1.0 - norm2).max(0.0)) * inv_lam;
            }
            return Ok(GroupFactor::Woodbury {
                terms,
                rank,
                l_mat,
                chol_w,
                ridge,
                diag_inv,
            });
        }

        // Packed lower-triangular inverse Cholesky factor R_b = L_b^{-1}.
        let mut r_packed = vec![0.0f64; tri(d)];
        let mut y = vec![0.0f64; d];
        let mut diag_inv = vec![0.0f64; d];
        for j in 0..d {
            for i in j..d {
                let ri = tri(i);
                let delta = if i == j { 1.0 } else { 0.0 };
                let s = delta - dense::dot(&l[ri + j..ri + i], &y[j..i]);
                let val = s / l[ri + i];
                y[i] = val;
                r_packed[ri + j] = val;
                diag_inv[j] += val * val;
            }
        }
        Ok(GroupFactor::PackedRInv {
            terms,
            d,
            r_packed,
            diag_inv,
        })
    }

    #[inline]
    pub fn apply_inv(
        &self,
        vec_full: &[f64],
        y_buf: &mut Vec<f64>,
        out_buf: &mut Vec<f64>,
        r_buf1: &mut Vec<f64>,
    ) {
        match self {
            GroupFactor::Empty => out_buf.clear(),
            GroupFactor::Scalar { term, inv_val } => {
                out_buf.clear();
                out_buf.push(vec_full[*term as usize] * (*inv_val));
            }
            GroupFactor::SmallInv { terms, inv_b, .. } => {
                let d = terms.len();
                y_buf.clear();
                for &ti in terms {
                    y_buf.push(vec_full[ti as usize]);
                }
                out_buf.resize(d, 0.0);
                for i in 0..d {
                    out_buf[i] = dense::dot(&inv_b[i * d..(i + 1) * d], y_buf);
                }
            }
            GroupFactor::Woodbury {
                terms,
                rank,
                l_mat,
                chol_w,
                ridge,
                ..
            } => {
                let d = terms.len();
                let inv_lam = 1.0 / (*ridge);
                if *rank == 0 {
                    out_buf.resize(d, 0.0);
                    for (i, &ti) in terms.iter().enumerate() {
                        out_buf[i] = vec_full[ti as usize] * inv_lam;
                    }
                    return;
                }
                let rk = *rank;
                r_buf1.resize(rk, 0.0);
                r_buf1.fill(0.0);
                for (i, &ti) in terms.iter().enumerate() {
                    let yv = vec_full[ti as usize];
                    if yv != 0.0 {
                        let row = &l_mat[i * rk..(i + 1) * rk];
                        for t in 0..rk {
                            r_buf1[t] += row[t] * yv;
                        }
                    }
                }
                dense::cho_solve(chol_w, rk, r_buf1);
                out_buf.resize(d, 0.0);
                for (i, &ti) in terms.iter().enumerate() {
                    let yv = vec_full[ti as usize];
                    let row = &l_mat[i * rk..(i + 1) * rk];
                    let dot = dense::dot(row, r_buf1);
                    out_buf[i] = inv_lam * (yv - dot);
                }
            }
            GroupFactor::PackedRInv {
                terms, d, r_packed, ..
            } => {
                let dim = *d;
                y_buf.clear();
                for &ti in terms {
                    y_buf.push(vec_full[ti as usize]);
                }
                r_buf1.resize(dim, 0.0);
                out_buf.resize(dim, 0.0);
                out_buf.fill(0.0);

                for i in 0..dim {
                    let row = &r_packed[tri(i)..][..=i];
                    r_buf1[i] = dense::dot(row, &y_buf[..=i]);
                }
                for i in 0..dim {
                    let zi = r_buf1[i];
                    if zi != 0.0 {
                        let row = &r_packed[tri(i)..][..=i];
                        for j in 0..=i {
                            out_buf[j] += row[j] * zi;
                        }
                    }
                }
            }
        }
    }

    #[inline]
    pub fn eval_score_only(
        &self,
        vec_full: &[f64],
        y_buf: &mut Vec<f64>,
        r_buf1: &mut Vec<f64>,
    ) -> f64 {
        match self {
            GroupFactor::Empty => 0.0,
            GroupFactor::Scalar { term, inv_val } => {
                let yv = vec_full[*term as usize];
                (yv * yv * (*inv_val)).max(0.0)
            }
            GroupFactor::SmallInv { terms, inv_b, .. } => {
                let d = terms.len();
                y_buf.clear();
                for &ti in terms {
                    y_buf.push(vec_full[ti as usize]);
                }
                let mut quad = 0.0f64;
                for i in 0..d {
                    quad += y_buf[i] * dense::dot(&inv_b[i * d..(i + 1) * d], y_buf);
                }
                quad.max(0.0)
            }
            GroupFactor::Woodbury {
                terms,
                rank,
                l_mat,
                chol_w,
                ridge,
                ..
            } => {
                let inv_lam = 1.0 / (*ridge);
                let mut y_norm2 = 0.0f64;
                if *rank == 0 {
                    for &ti in terms {
                        let yv = vec_full[ti as usize];
                        y_norm2 += yv * yv;
                    }
                    return (inv_lam * y_norm2).max(0.0);
                }
                let rk = *rank;
                r_buf1.resize(rk, 0.0);
                r_buf1.fill(0.0);
                for (i, &ti) in terms.iter().enumerate() {
                    let yv = vec_full[ti as usize];
                    if yv != 0.0 {
                        y_norm2 += yv * yv;
                        let row = &l_mat[i * rk..(i + 1) * rk];
                        for t in 0..rk {
                            r_buf1[t] += row[t] * yv;
                        }
                    }
                }
                dense::forward(chol_w, rk, r_buf1);
                let corr = dense::dot(r_buf1, r_buf1);
                (inv_lam * (y_norm2 - corr)).max(0.0)
            }
            GroupFactor::PackedRInv {
                terms, d, r_packed, ..
            } => {
                let dim = *d;
                y_buf.clear();
                for &ti in terms {
                    y_buf.push(vec_full[ti as usize]);
                }
                let mut quad = 0.0f64;
                for i in 0..dim {
                    let row = &r_packed[tri(i)..][..=i];
                    let zi = dense::dot(row, &y_buf[..=i]);
                    quad += zi * zi;
                }
                quad.max(0.0)
            }
        }
    }

    #[inline]
    fn scatter_add(&self, scale: f64, vals: &[f64], dst: &mut [f64]) {
        match self {
            GroupFactor::Empty => {}
            GroupFactor::Scalar { term, .. } => {
                dst[*term as usize] += scale * vals[0];
            }
            GroupFactor::SmallInv { terms, .. }
            | GroupFactor::Woodbury { terms, .. }
            | GroupFactor::PackedRInv { terms, .. } => {
                for (&ti, &v) in terms.iter().zip(vals.iter()) {
                    dst[ti as usize] += scale * v;
                }
            }
        }
    }

    #[inline]
    fn add_diag_inv(&self, scale: f64, dst: &mut [f64]) {
        match self {
            GroupFactor::Empty => {}
            GroupFactor::Scalar { term, inv_val } => {
                dst[*term as usize] += scale * (*inv_val);
            }
            GroupFactor::SmallInv {
                terms, diag_inv, ..
            }
            | GroupFactor::Woodbury {
                terms, diag_inv, ..
            }
            | GroupFactor::PackedRInv {
                terms, diag_inv, ..
            } => {
                for (&ti, &dv) in terms.iter().zip(diag_inv.iter()) {
                    dst[ti as usize] += scale * dv;
                }
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        use std::mem::size_of;
        match self {
            GroupFactor::Empty => 0,
            GroupFactor::Scalar { .. } => 0,
            GroupFactor::SmallInv {
                terms,
                inv_b,
                diag_inv,
            } => terms.len() * size_of::<u32>() + (inv_b.len() + diag_inv.len()) * size_of::<f64>(),
            GroupFactor::Woodbury {
                terms,
                l_mat,
                chol_w,
                diag_inv,
                ..
            } => {
                terms.len() * size_of::<u32>()
                    + (l_mat.len() + chol_w.len() + diag_inv.len()) * size_of::<f64>()
            }
            GroupFactor::PackedRInv {
                terms,
                r_packed,
                diag_inv,
                ..
            } => {
                terms.len() * size_of::<u32>()
                    + (r_packed.len() + diag_inv.len()) * size_of::<f64>()
            }
        }
    }

    fn factor_nnz(&self) -> usize {
        match self {
            GroupFactor::Empty => 0,
            GroupFactor::Scalar { .. } => 1,
            GroupFactor::SmallInv { inv_b, .. } => inv_b.len(),
            GroupFactor::Woodbury { l_mat, chol_w, .. } => l_mat.len() + chol_w.len(),
            GroupFactor::PackedRInv { r_packed, .. } => r_packed.len(),
        }
    }
}

/// Matrix-free precision operator and Jacobi-PCG solver.
pub struct MatrixFreeSolver {
    pub n: usize,
    pub factors: Vec<GroupFactor>,
}

impl MatrixFreeSolver {
    pub fn from_flat_phys(
        n: usize,
        groups: &[Vec<usize>],
        phys: &[f64],
        poff: &[usize],
        ridge: f64,
        pool: &Option<Arc<ThreadPool>>,
    ) -> Result<Self, Failure> {
        let build = |g: usize| {
            GroupFactor::from_packed_block(&groups[g], &phys[poff[g]..poff[g + 1]], ridge)
        };
        let factors: Vec<GroupFactor> = if pool.is_some() {
            run(pool, || {
                (0..groups.len())
                    .into_par_iter()
                    .map(build)
                    .collect::<Result<Vec<_>, _>>()
            })?
        } else {
            (0..groups.len())
                .map(build)
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(Self { n, factors })
    }

    pub fn new(
        n: usize,
        groups: &[Vec<usize>],
        phys_blocks: &[Vec<f64>],
        ridge: f64,
        pool: &Option<Arc<ThreadPool>>,
    ) -> Result<Self, Failure> {
        let build = |g: usize| GroupFactor::from_packed_block(&groups[g], &phys_blocks[g], ridge);
        let factors: Vec<GroupFactor> = if pool.is_some() {
            run(pool, || {
                (0..groups.len())
                    .into_par_iter()
                    .map(build)
                    .collect::<Result<Vec<_>, _>>()
            })?
        } else {
            (0..groups.len())
                .map(build)
                .collect::<Result<Vec<_>, _>>()?
        };
        Ok(Self { n, factors })
    }

    pub fn memory_bytes(&self) -> usize {
        use std::mem::size_of;
        self.factors.len() * size_of::<GroupFactor>()
            + self
                .factors
                .iter()
                .map(GroupFactor::memory_bytes)
                .sum::<usize>()
    }

    pub fn factor_nnz(&self) -> usize {
        self.factors.iter().map(GroupFactor::factor_nnz).sum()
    }

    pub fn apply_matvec(
        &self,
        a: &[f64],
        v: &[f64],
        out: &mut [f64],
        pool: &Option<Arc<ThreadPool>>,
    ) {
        let n = self.n;
        let active: Vec<usize> = (0..self.factors.len()).filter(|&g| a[g] > 0.0).collect();
        if pool.is_none() || active.len() < 64 {
            out.fill(0.0);
            let mut yb = Vec::new();
            let mut ob = Vec::new();
            let mut rb1 = Vec::new();
            for g in active {
                self.factors[g].apply_inv(v, &mut yb, &mut ob, &mut rb1);
                self.factors[g].scatter_add(a[g], &ob, out);
            }
            return;
        }
        let reduced = run(pool, || {
            let chunk_sz = (active.len() / (rayon::current_num_threads() * 2).max(1)).max(16);
            active
                .par_chunks(chunk_sz)
                .fold(
                    || vec![0.0f64; n],
                    |mut acc, chunk| {
                        let mut yb = Vec::new();
                        let mut ob = Vec::new();
                        let mut rb1 = Vec::new();
                        for &g in chunk {
                            self.factors[g].apply_inv(v, &mut yb, &mut ob, &mut rb1);
                            self.factors[g].scatter_add(a[g], &ob, &mut acc);
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![0.0f64; n],
                    |mut acc, b| {
                        for i in 0..n {
                            acc[i] += b[i];
                        }
                        acc
                    },
                )
        });
        out.copy_from_slice(&reduced);
    }

    pub fn diag_precond(&self, a: &[f64]) -> Vec<f64> {
        let mut d_k = vec![0.0f64; self.n];
        for (g, fac) in self.factors.iter().enumerate() {
            if a[g] > 0.0 {
                fac.add_diag_inv(a[g], &mut d_k);
            }
        }
        for v in &mut d_k {
            *v = if *v > 1e-15 { 1.0 / *v } else { 1.0 };
        }
        d_k
    }

    pub fn eval_scores(&self, mu: &[f64], pool: &Option<Arc<ThreadPool>>) -> Vec<f64> {
        let one = |fac: &GroupFactor| {
            let mut yb = Vec::new();
            let mut rb1 = Vec::new();
            fac.eval_score_only(mu, &mut yb, &mut rb1)
        };
        if pool.is_some() && self.factors.len() >= 64 {
            run(pool, || self.factors.par_iter().map(one).collect())
        } else {
            self.factors.iter().map(one).collect()
        }
    }

    /// Solve `K(a) mu = rhs` via warm-started Jacobi-preconditioned Conjugate Gradients.
    pub fn solve_pcg(
        &self,
        a: &[f64],
        rhs: &[f64],
        warm_mu: Option<&[DD]>,
        pool: &Option<Arc<ThreadPool>>,
    ) -> Result<(Vec<DD>, f64, usize, [f64; 3]), Failure> {
        let clock = Instant::now();
        let n = self.n;
        let inv_diag = self.diag_precond(a);
        let rhs_norm = dense::dot(rhs, rhs).sqrt();
        if rhs_norm == 0.0 {
            return Ok((vec![DD::ZERO; n], 0.0, 0, [0.0, 0.0, 0.0]));
        }

        let mut mu: Vec<f64> = match warm_mu {
            Some(prev) if prev.len() == n => prev.iter().map(|v| v.to_f64()).collect(),
            _ => (0..n).map(|i| inv_diag[i] * rhs[i]).collect(),
        };
        let mut kv = vec![0.0f64; n];
        let mut ap = vec![0.0f64; n];
        let mut r = vec![0.0f64; n];
        let mut z = vec![0.0f64; n];

        self.apply_matvec(a, &mu, &mut kv, pool);
        for i in 0..n {
            r[i] = rhs[i] - kv[i];
        }
        let mut r_norm = dense::dot(&r, &r).sqrt();
        // Reset poor warm-start on wild line-search trial allocations.
        if warm_mu.is_some() && r_norm > 2.0 * rhs_norm {
            for i in 0..n {
                mu[i] = inv_diag[i] * rhs[i];
            }
            self.apply_matvec(a, &mu, &mut kv, pool);
            for i in 0..n {
                r[i] = rhs[i] - kv[i];
            }
            r_norm = dense::dot(&r, &r).sqrt();
        }

        for i in 0..n {
            z[i] = inv_diag[i] * r[i];
        }
        let mut p = z.clone();
        let mut rz = dense::dot(&r, &z);
        let tol = (1e-9 * rhs_norm).max(1e-14);
        let max_steps = n.saturating_mul(4).clamp(2000, 6000);
        let mut steps = 0usize;

        while steps < max_steps && r_norm > tol {
            self.apply_matvec(a, &p, &mut ap, pool);
            let pap = dense::dot(&p, &ap);
            if !(pap > 1e-30) {
                break;
            }
            let alpha = rz / pap;
            for i in 0..n {
                mu[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
                z[i] = inv_diag[i] * r[i];
            }
            r_norm = dense::dot(&r, &r).sqrt();
            steps += 1;
            if r_norm <= tol {
                break;
            }
            let rz_new = dense::dot(&r, &z);
            let beta = rz_new / rz.max(1e-30);
            for i in 0..n {
                p[i] = z[i] + beta * p[i];
            }
            rz = rz_new;
        }

        let rel_err = r_norm / rhs_norm.max(f64::MIN_POSITIVE);
        if !rel_err.is_finite() || rel_err > 1e-5 {
            return Err(Failure::Arithmetic(format!(
                "Matrix-free PCG relative residual too large: {rel_err}"
            )));
        }
        let mu_dd: Vec<DD> = mu.into_iter().map(DD::new).collect();
        let elapsed = clock.elapsed().as_secs_f64();
        Ok((mu_dd, rel_err, steps, [0.0, elapsed, 0.0]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_rank1(v: &[f64]) -> Vec<f64> {
        let d = v.len();
        let mut p = vec![0.0; tri(d)];
        for i in 0..d {
            for j in 0..=i {
                p[tri(i) + j] = v[i] * v[j];
            }
        }
        p
    }

    #[test]
    fn factors_match_dense_inverse() {
        let d = 24usize;
        let v: Vec<f64> = (0..d)
            .map(|i| 0.3 * ((i + 1) as f64) / (d as f64))
            .collect();
        let phys_lr = pack_rank1(&v);
        let mut phys_fr = phys_lr.clone();
        for i in 0..d {
            phys_fr[tri(i) + i] += 0.5 + 0.05 * (i as f64);
        }

        let terms: Vec<usize> = (0..d).collect();
        let ridge = 1e-3;
        let fac_wb = GroupFactor::from_packed_block(&terms, &phys_lr, ridge).unwrap();
        assert!(matches!(fac_wb, GroupFactor::Woodbury { rank: 1, .. }));
        let fac_rinv = GroupFactor::from_packed_block(&terms, &phys_fr, ridge).unwrap();
        assert!(matches!(fac_rinv, GroupFactor::PackedRInv { .. }));

        let y: Vec<f64> = (0..d).map(|i| ((i as f64) - 5.0) * 0.1).collect();
        for (phys, fac) in [(&phys_lr, &fac_wb), (&phys_fr, &fac_rinv)] {
            let mut l = phys.clone();
            for i in 0..d {
                l[tri(i) + i] += ridge;
            }
            assert!(dense::cholesky(&mut l, d));
            let mut expected = y.clone();
            dense::cho_solve(&l, d, &mut expected);
            let exp_quad = dense::dot(&y, &expected);

            let (mut yb, mut ob, mut rb1) = (Vec::new(), Vec::new(), Vec::new());
            fac.apply_inv(&y, &mut yb, &mut ob, &mut rb1);
            for i in 0..d {
                assert!((ob[i] - expected[i]).abs() < 1e-10);
            }
            let score = fac.eval_score_only(&y, &mut yb, &mut rb1);
            assert!((score - exp_quad).abs() < 1e-10);
        }
    }

    #[test]
    fn solve_pcg_matches_direct() {
        let n = 6usize;
        let groups = vec![vec![0, 1, 2], vec![2, 3, 4], vec![4, 5, 0]];
        let a = vec![0.4, 0.35, 0.25];
        let rhs = vec![1.0, -0.5, 0.8, -0.2, 0.4, -0.9];
        let mut phys_blocks = Vec::new();
        for g in &groups {
            let d = g.len();
            let mut blk = vec![0.0; tri(d)];
            for i in 0..d {
                blk[tri(i) + i] = 1.5 + 0.1 * (g[i] as f64);
                for j in 0..i {
                    blk[tri(i) + j] = 0.2;
                }
            }
            phys_blocks.push(blk);
        }
        let mf = MatrixFreeSolver::new(n, &groups, &phys_blocks, 1e-3, &None).unwrap();
        let (mu_dd, err, _steps, _) = mf.solve_pcg(&a, &rhs, None, &None).unwrap();
        assert!(err < 1e-10);
        let mu: Vec<f64> = mu_dd.iter().map(|v| v.to_f64()).collect();
        let mut check = vec![0.0; n];
        mf.apply_matvec(&a, &mu, &mut check, &None);
        for i in 0..n {
            assert!((check[i] - rhs[i]).abs() < 1e-9);
        }
    }
}
