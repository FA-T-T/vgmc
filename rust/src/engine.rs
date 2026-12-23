//! Fixed-library precision assembly, refined linear solves and audits.
//!
//! The precision matrix `K(a) = sum_g a_g S_g^T W_g S_g` has a fixed sparsity
//! pattern (the union of group cliques). Preparation therefore performs:
//!
//! * one packed Cholesky factorization and inverse per group,
//! * one sort of the lower-triangular contributions into a CSC pattern with
//!   a gather table (each `K` entry knows which group blocks feed it), and
//! * one symbolic sparse Cholesky analysis with an AMD ordering.
//!
//! Each evaluation then costs one deterministic parallel gather
//! (`O(sum_g k_g^2 / 2)`), one numeric factorization that reuses the
//! symbolic analysis (supernodal sparse or dense, chosen by predicted
//! fill), and mixed-precision iterative refinement with double-double
//! residuals. Group scores use forward substitution with the stored group
//! factors, so no inverse-factor matrices are kept.

use std::sync::Arc;
use std::time::Instant;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::llt::factor::LltRegularization;
use faer::sparse::linalg::cholesky::{
    factorize_symbolic_cholesky, LltRef, SymbolicCholesky, SymmetricOrdering,
};
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};
use faer::{Conj, Mat, MatMut, Par, Side};
use rayon::prelude::*;
use rayon::ThreadPool;

use crate::dd::{acc_prod, acc_prod_dd, finish, two_sum, DD};
use crate::dense::{self, tri};
use crate::matrix_free::MatrixFreeSolver;
use crate::Failure;

pub struct Settings {
    pub ridge: f64,
    pub linear_refinements: usize,
    pub coefficient_refinements: usize,
    pub dual_safety_margin: f64,
    pub threads: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LinearChoice {
    Auto,
    Dense,
    Sparse,
    MatrixFree,
}

enum Linear {
    Dense,
    Sparse(Box<SymbolicCholesky<usize>>),
    MatrixFree(Box<MatrixFreeSolver>),
}

pub struct Engine {
    pub n: usize,
    pub ng: usize,
    pub c: Vec<f64>,
    pub offsets: Vec<usize>,
    pub idx: Vec<usize>,
    poff: Vec<usize>,
    phys: Vec<f64>,
    chol: Vec<f64>,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    diag_pos: Vec<usize>,
    contrib_ptr: Vec<usize>,
    contrib_group: Vec<u32>,
    contrib_val: Vec<f64>,
    linear: Linear,
    pub settings: Settings,
    pool: Option<Arc<ThreadPool>>,
    pub occupied: usize,
    pub assembly_nnz: usize,
    pub factor_nnz: usize,
    pub last_mu: Option<Vec<DD>>,
}

pub struct Evaluation {
    pub phi: f64,
    pub scores: Vec<f64>,
    pub gap: f64,
    pub backward_error: f64,
    pub refinements: usize,
    /// Seconds spent in assembly, factorization, refinement and scores.
    pub timings: [f64; 4],
}

pub struct Audit {
    pub mu: Vec<f64>,
    pub upper: f64,
    pub lower: f64,
    pub gap: f64,
    pub physical: f64,
    pub conservation_error: f64,
    pub repair_max: f64,
    pub x: Vec<f64>,
}

/// Numeric factorization of `K(a)` for one allocation.
enum Factor<'a> {
    Dense(Mat<f64>),
    Sparse {
        symbolic: &'a SymbolicCholesky<usize>,
        values: Vec<f64>,
    },
}

impl Engine {
    pub fn new(
        n: usize,
        c: Vec<f64>,
        groups: &[Vec<usize>],
        blocks: Vec<Vec<f64>>,
        settings: Settings,
        choice: LinearChoice,
        pool: Option<Arc<ThreadPool>>,
    ) -> Result<Self, Failure> {
        let ng = groups.len();
        let mut covered = vec![false; n];
        let mut offsets = Vec::with_capacity(ng + 1);
        let mut poff = Vec::with_capacity(ng + 1);
        let mut idx = Vec::new();
        offsets.push(0);
        poff.push(0);
        for (g, group) in groups.iter().enumerate() {
            if blocks[g].len() != tri(group.len()) {
                return Err(Failure::Value("Covariance block shape differs".into()));
            }
            for &i in group {
                covered[i] = true;
                idx.push(i);
            }
            offsets.push(idx.len());
            poff.push(poff[g] + tri(group.len()));
        }
        if covered.iter().any(|&v| !v) {
            return Err(Failure::Value(
                "Groups must cover every coefficient index".into(),
            ));
        }
        let ridge = settings.ridge;
        let total = poff[ng];
        let assembly_nnz: usize = groups.iter().map(|g| g.len() * g.len()).sum();
        let use_matrix_free_directly = choice == LinearChoice::MatrixFree
            || (choice == LinearChoice::Auto && n > 4096 && ridge >= 1e-5);
        if use_matrix_free_directly {
            let mut phys = Vec::with_capacity(total);
            for b in blocks {
                phys.extend(b);
            }
            let mf = MatrixFreeSolver::from_flat_phys(n, groups, &phys, &poff, ridge, &pool)?;
            let factor_nnz = mf.factor_nnz();
            return Ok(Engine {
                n,
                ng,
                c,
                offsets,
                idx,
                poff,
                phys,
                chol: Vec::new(),
                col_ptr: Vec::new(),
                row_idx: Vec::new(),
                diag_pos: Vec::new(),
                contrib_ptr: Vec::new(),
                contrib_group: Vec::new(),
                contrib_val: Vec::new(),
                linear: Linear::MatrixFree(Box::new(mf)),
                settings,
                pool,
                occupied: 0,
                assembly_nnz,
                factor_nnz,
                last_mu: None,
            });
        }

        // Factor regularized group blocks and form their inverses.
        let factor_group = |g: usize| -> Result<(Vec<f64>, Vec<f64>), Failure> {
            let k = groups[g].len();
            let mut l = blocks[g].clone();
            for a in 0..k {
                l[tri(a) + a] += ridge;
            }
            if !dense::cholesky(&mut l, k) {
                return Err(Failure::LinAlg("Matrix is not positive definite".into()));
            }
            let w = dense::spd_inverse(&l, k);
            Ok((l, w))
        };
        let factored: Vec<(Vec<f64>, Vec<f64>)> = if pool.is_some() {
            run(&pool, || {
                (0..ng)
                    .into_par_iter()
                    .map(factor_group)
                    .collect::<Result<Vec<_>, _>>()
            })?
        } else {
            (0..ng).map(factor_group).collect::<Result<Vec<_>, _>>()?
        };
        let total = poff[ng];
        let mut chol = Vec::with_capacity(total);
        let mut winv = Vec::with_capacity(total);
        for (l, w) in &factored {
            chol.extend_from_slice(l);
            winv.extend_from_slice(w);
        }
        drop(factored);
        let mut phys = Vec::with_capacity(total);
        for b in blocks {
            phys.extend(b);
        }
        // Lower-triangular contributions keyed by (column, row).
        let mut entries: Vec<(u64, u32, u32)> = Vec::with_capacity(total);
        for (g, group) in groups.iter().enumerate() {
            for (a, &i) in group.iter().enumerate() {
                for (b, &j) in group[..=a].iter().enumerate() {
                    let (row, col) = if i >= j { (i, j) } else { (j, i) };
                    let e = poff[g] + tri(a) + b;
                    entries.push(((col as u64) * (n as u64) + row as u64, g as u32, e as u32));
                }
            }
        }
        entries.par_sort_unstable();
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        let mut contrib_ptr = vec![0usize];
        let mut contrib_group = Vec::with_capacity(entries.len());
        let mut contrib_val = Vec::with_capacity(entries.len());
        let mut last = u64::MAX;
        for &(key, g, e) in &entries {
            if key != last {
                if last != u64::MAX {
                    contrib_ptr.push(contrib_group.len());
                }
                let col = (key / n as u64) as usize;
                col_ptr[col + 1] += 1;
                row_idx.push((key % n as u64) as usize);
                last = key;
            }
            contrib_group.push(g);
            contrib_val.push(winv[e as usize]);
        }
        contrib_ptr.push(contrib_group.len());
        drop(entries);
        drop(winv);
        for j in 0..n {
            col_ptr[j + 1] += col_ptr[j];
        }
        let nnz = row_idx.len();
        let diag_pos: Vec<usize> = (0..n).map(|j| col_ptr[j]).collect();
        let occupied = 2 * nnz - n;
        let assembly_nnz: usize = groups.iter().map(|g| g.len() * g.len()).sum();
        let dense_len = tri(n);
        let mut linear = Linear::Dense;
        let mut factor_nnz = dense_len;
        if choice != LinearChoice::Dense && (choice == LinearChoice::Sparse || n >= 128) {
            let pattern = SymbolicSparseColMatRef::new_checked(n, n, &col_ptr, None, &row_idx);
            let symbolic = factorize_symbolic_cholesky(
                pattern,
                Side::Lower,
                SymmetricOrdering::Amd,
                Default::default(),
            )
            .map_err(|e| Failure::Arithmetic(format!("Symbolic factorization: {e:?}")))?;
            let fill = symbolic.len_val();
            if choice == LinearChoice::Sparse || (fill as f64) < 0.35 * dense_len as f64 {
                if choice == LinearChoice::Auto && ridge >= 1e-5 && fill > 4_000_000 {
                    let mf =
                        MatrixFreeSolver::from_flat_phys(n, groups, &phys, &poff, ridge, &pool)?;
                    let mf_nnz = mf.factor_nnz();
                    return Ok(Engine {
                        n,
                        ng,
                        c,
                        offsets,
                        idx,
                        poff,
                        phys,
                        chol: Vec::new(),
                        col_ptr: Vec::new(),
                        row_idx: Vec::new(),
                        diag_pos: Vec::new(),
                        contrib_ptr: Vec::new(),
                        contrib_group: Vec::new(),
                        contrib_val: Vec::new(),
                        linear: Linear::MatrixFree(Box::new(mf)),
                        settings,
                        pool,
                        occupied: 0,
                        assembly_nnz,
                        factor_nnz: mf_nnz,
                        last_mu: None,
                    });
                }
                factor_nnz = fill;
                linear = Linear::Sparse(Box::new(symbolic));
            } else if choice == LinearChoice::Auto && ridge >= 1e-5 && dense_len > 4_000_000 {
                let mf = MatrixFreeSolver::from_flat_phys(n, groups, &phys, &poff, ridge, &pool)?;
                let mf_nnz = mf.factor_nnz();
                return Ok(Engine {
                    n,
                    ng,
                    c,
                    offsets,
                    idx,
                    poff,
                    phys,
                    chol: Vec::new(),
                    col_ptr: Vec::new(),
                    row_idx: Vec::new(),
                    diag_pos: Vec::new(),
                    contrib_ptr: Vec::new(),
                    contrib_group: Vec::new(),
                    contrib_val: Vec::new(),
                    linear: Linear::MatrixFree(Box::new(mf)),
                    settings,
                    pool,
                    occupied: 0,
                    assembly_nnz,
                    factor_nnz: mf_nnz,
                    last_mu: None,
                });
            }
        }
        Ok(Engine {
            n,
            ng,
            c,
            offsets,
            idx,
            poff,
            phys,
            chol,
            col_ptr,
            row_idx,
            diag_pos,
            contrib_ptr,
            contrib_group,
            contrib_val,
            linear,
            settings,
            pool,
            occupied,
            assembly_nnz,
            factor_nnz,
            last_mu: None,
        })
    }

    pub fn backend(&self) -> &'static str {
        match self.linear {
            Linear::Dense => "dense",
            Linear::Sparse(_) => "sparse",
            Linear::MatrixFree(_) => "matrix_free",
        }
    }

    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// Bytes held by the prepared problem (excluding transient workspaces).
    pub fn memory_bytes(&self) -> usize {
        use std::mem::size_of;
        let usizes = self.offsets.len()
            + self.idx.len()
            + self.poff.len()
            + self.col_ptr.len()
            + self.row_idx.len()
            + self.diag_pos.len()
            + self.contrib_ptr.len();
        let floats = self.c.len() + self.phys.len() + self.chol.len() + self.contrib_val.len();
        let extra = match &self.linear {
            Linear::Dense => 0,
            Linear::Sparse(s) => s.len_val() * size_of::<usize>(),
            Linear::MatrixFree(mf) => mf.memory_bytes(),
        };
        usizes * size_of::<usize>()
            + floats * size_of::<f64>()
            + self.contrib_group.len() * size_of::<u32>()
            + extra
    }

    /// Bytes of the per-evaluation numeric factor and assembled values.
    pub fn workspace_bytes(&self) -> usize {
        match &self.linear {
            Linear::MatrixFree(_) => self.n * 64,
            Linear::Dense | Linear::Sparse(_) => {
                self.factor_nnz * 8 + self.nnz() * 16 + self.n * 32
            }
        }
    }

    fn par(&self) -> Par {
        if self.settings.threads > 1 {
            Par::rayon(self.settings.threads)
        } else {
            Par::Seq
        }
    }

    /// Deterministic gather of `K(a)` entries in double-double.
    fn assemble(&self, a: &[f64]) -> Vec<DD> {
        let nnz = self.nnz();
        let mut kv = vec![DD::ZERO; nnz];
        let body = |(t, out): (usize, &mut DD)| {
            let (mut h, mut l) = (0.0f64, 0.0f64);
            for p in self.contrib_ptr[t]..self.contrib_ptr[t + 1] {
                acc_prod(
                    &mut h,
                    &mut l,
                    a[self.contrib_group[p] as usize],
                    self.contrib_val[p],
                );
            }
            *out = finish(h, l);
        };
        if self.pool.is_some() {
            run(&self.pool, || {
                kv.par_iter_mut()
                    .enumerate()
                    .with_min_len(4096)
                    .for_each(body)
            });
        } else {
            kv.iter_mut().enumerate().for_each(body);
        }
        kv
    }

    fn factor(&self, kv: &[DD]) -> Result<Factor<'_>, Failure> {
        let par = self.par();
        let n = self.n;
        match &self.linear {
            Linear::Dense => {
                let mut m = Mat::<f64>::zeros(n, n);
                for j in 0..n {
                    for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                        m[(self.row_idx[p], j)] = kv[p].hi;
                    }
                }
                let mut buf = MemBuffer::new(
                    faer::linalg::cholesky::llt::factor::cholesky_in_place_scratch::<f64>(
                        n,
                        par,
                        Default::default(),
                    ),
                );
                faer::linalg::cholesky::llt::factor::cholesky_in_place(
                    m.as_mut(),
                    LltRegularization::default(),
                    par,
                    MemStack::new(&mut buf),
                    Default::default(),
                )
                .map_err(|_| {
                    Failure::Arithmetic("Precision matrix is not positive definite".into())
                })?;
                Ok(Factor::Dense(m))
            }
            Linear::Sparse(symbolic) => {
                let values_hi: Vec<f64> = kv.iter().map(|v| v.hi).collect();
                let pattern =
                    SymbolicSparseColMatRef::new_checked(n, n, &self.col_ptr, None, &self.row_idx);
                let matrix = SparseColMatRef::new(pattern, &values_hi);
                let mut values = vec![0.0; symbolic.len_val()];
                let mut buf = MemBuffer::new(
                    symbolic.factorize_numeric_llt_scratch::<f64>(par, Default::default()),
                );
                symbolic
                    .factorize_numeric_llt(
                        &mut values,
                        matrix,
                        Side::Lower,
                        LltRegularization::default(),
                        par,
                        MemStack::new(&mut buf),
                        Default::default(),
                    )
                    .map_err(|_| {
                        Failure::Arithmetic("Precision matrix is not positive definite".into())
                    })?;
                Ok(Factor::Sparse { symbolic, values })
            }
            Linear::MatrixFree(_) => {
                unreachable!("MatrixFree precision_solve bypasses direct factorization")
            }
        }
    }

    fn solve(&self, factor: &Factor<'_>, rhs: &mut [f64]) {
        let par = self.par();
        let n = self.n;
        let col = MatMut::from_column_major_slice_mut(rhs, n, 1);
        match factor {
            Factor::Dense(l) => {
                let mut col = col;
                faer::linalg::triangular_solve::solve_lower_triangular_in_place(
                    l.as_ref(),
                    col.as_mut(),
                    par,
                );
                faer::linalg::triangular_solve::solve_upper_triangular_in_place(
                    l.as_ref().transpose(),
                    col.as_mut(),
                    par,
                );
            }
            Factor::Sparse { symbolic, values } => {
                let llt = LltRef::new(symbolic, values);
                let mut buf = MemBuffer::new(symbolic.solve_in_place_scratch::<f64>(1, par));
                llt.solve_in_place_with_conj(Conj::No, col, par, MemStack::new(&mut buf));
            }
        }
    }

    /// Symmetric residual `c - K mu` and componentwise backward error.
    ///
    /// The lower CSC pattern is traversed once: each column contributes a
    /// register dot product (upper triangle by symmetry) and a scatter
    /// (lower triangle), both with compensated accumulation.
    fn residual(&self, kv: &[DD], mu: &[DD], rhs: &[f64]) -> (Vec<DD>, f64) {
        let n = self.n;
        let mut yh = vec![0.0f64; n];
        let mut yl = vec![0.0f64; n];
        let mut scale = vec![0.0f64; n];
        for j in 0..n {
            let (mh, ml) = (mu[j].hi, mu[j].lo);
            let amj = mh.abs();
            let (mut dh, mut dl) = (0.0f64, 0.0f64);
            let mut ds = 0.0f64;
            for p in self.col_ptr[j]..self.col_ptr[j + 1] {
                let i = self.row_idx[p];
                let v = kv[p];
                let av = v.hi.abs();
                if i == j {
                    acc_prod_dd(&mut dh, &mut dl, v.hi, v.lo, mh, ml);
                    ds += av * amj;
                } else {
                    let mi = mu[i];
                    acc_prod_dd(&mut dh, &mut dl, v.hi, v.lo, mi.hi, mi.lo);
                    ds += av * mi.hi.abs();
                    acc_prod_dd(&mut yh[i], &mut yl[i], v.hi, v.lo, mh, ml);
                    scale[i] += av * amj;
                }
            }
            let (s, f) = two_sum(yh[j], dh);
            yh[j] = s;
            yl[j] += f + dl;
            scale[j] += ds;
        }
        let mut r = Vec::with_capacity(n);
        let mut error = 0.0f64;
        for i in 0..n {
            let ri = DD::new(rhs[i]) - finish(yh[i], yl[i]);
            let denom = scale[i] + rhs[i].abs() + f64::MIN_POSITIVE;
            let e = ri.to_f64().abs() / denom;
            if e.is_nan() {
                error = f64::NAN;
            } else if !error.is_nan() {
                error = error.max(e);
            }
            r.push(ri);
        }
        (r, error)
    }

    /// Solve `K(a) mu = c` with double-double iterative refinement or matrix-free PCG.
    fn precision_solve(&self, a: &[f64]) -> Result<(Vec<DD>, f64, usize, [f64; 3]), Failure> {
        if let Linear::MatrixFree(mf) = &self.linear {
            return mf.solve_pcg(a, &self.c, self.last_mu.as_deref(), &self.pool);
        }
        let clock = Instant::now();
        let kv = self.assemble(a);
        let t_assemble = clock.elapsed().as_secs_f64();
        let factor = self.factor(&kv)?;
        let t_factor = clock.elapsed().as_secs_f64() - t_assemble;
        let mut work = self.c.clone();
        self.solve(&factor, &mut work);
        let mut mu: Vec<DD> = work.iter().map(|&v| DD::new(v)).collect();
        let mut steps = 0;
        let mut error;
        loop {
            let (r, e) = self.residual(&kv, &mu, &self.c);
            error = e;
            let required = steps < self.settings.linear_refinements;
            let extra = steps < self.settings.linear_refinements + 8 && !(error <= 1e-15);
            if !(required || extra) {
                break;
            }
            for (w, v) in work.iter_mut().zip(&r) {
                *w = v.to_f64();
            }
            self.solve(&factor, &mut work);
            for (m, &d) in mu.iter_mut().zip(&work) {
                *m = m.add_f64(d);
            }
            steps += 1;
        }
        if !error.is_finite() || error > 1e-12 {
            return Err(Failure::Arithmetic(format!(
                "Linear backward error: {error}"
            )));
        }
        let t_refine = clock.elapsed().as_secs_f64() - t_assemble - t_factor;
        Ok((mu, error, steps, [t_assemble, t_factor, t_refine]))
    }

    fn group_scores(&self, mu: &[f64]) -> Vec<f64> {
        if let Linear::MatrixFree(mf) = &self.linear {
            return mf.eval_scores(mu, &self.pool);
        }
        let body = |g: usize| {
            let (lo, hi) = (self.offsets[g], self.offsets[g + 1]);
            let k = hi - lo;
            let mut y: Vec<f64> = self.idx[lo..hi].iter().map(|&i| mu[i]).collect();
            dense::forward(&self.chol[self.poff[g]..self.poff[g + 1]], k, &mut y);
            let mut s = DD::ZERO;
            for v in y {
                s = s.fma_f64(v, v);
            }
            s.to_f64()
        };
        if self.pool.is_some() {
            run(&self.pool, || {
                (0..self.ng).into_par_iter().map(body).collect()
            })
        } else {
            (0..self.ng).map(body).collect()
        }
    }

    pub fn evaluate(&mut self, a: &[f64]) -> Result<Evaluation, Failure> {
        let (mu, backward_error, refinements, times) = self.precision_solve(a)?;
        let clock = Instant::now();
        let mu_f: Vec<f64> = mu.iter().map(|v| v.to_f64()).collect();
        let scores = self.group_scores(&mu_f);
        let t_scores = clock.elapsed().as_secs_f64();
        let mut phi = DD::ZERO;
        for (m, &c) in mu.iter().zip(&self.c) {
            phi += *m * c;
        }
        let phi = phi.to_f64();
        self.last_mu = Some(mu);
        if !(phi > 0.0) || !phi.is_finite() || scores.iter().any(|s| !s.is_finite()) {
            return Err(Failure::Arithmetic(
                "Invalid allocation objective or score".into(),
            ));
        }
        let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        Ok(Evaluation {
            phi,
            gap: max / phi - 1.0,
            scores,
            backward_error,
            refinements,
            timings: [times[0], times[1], times[2], t_scores],
        })
    }

    /// Recover feasible coefficients and original-coordinate bounds.
    pub fn audit(&self, a: &[f64], dual: Option<Vec<DD>>) -> Result<Audit, Failure> {
        let dual = match dual {
            Some(d) => d,
            None => self.precision_solve(a)?.0,
        };
        if dual.len() != self.n || dual.iter().any(|v| !v.is_finite()) {
            return Err(Failure::Value(
                "Dual vector must match the finite term space".into(),
            ));
        }
        let ridge = self.settings.ridge;
        let refinements = self.settings.coefficient_refinements;
        // Local coefficient solves with double-double residual correction.
        let local = |g: usize| -> (Vec<DD>, DD) {
            let (lo, hi) = (self.offsets[g], self.offsets[g + 1]);
            let k = hi - lo;
            let mut block = self.phys[self.poff[g]..self.poff[g + 1]].to_vec();
            for p in 0..k {
                block[tri(p) + p] += ridge;
            }
            let local_chol;
            let l: &[f64] = if self.chol.is_empty() {
                let mut tmp = block.clone();
                let ok = dense::cholesky(&mut tmp, k);
                debug_assert!(ok, "Regularized block must be positive definite");
                local_chol = tmp;
                &local_chol
            } else {
                &self.chol[self.poff[g]..self.poff[g + 1]]
            };
            let rhs: Vec<DD> = self.idx[lo..hi].iter().map(|&i| dual[i]).collect();
            let mut work: Vec<f64> = rhs.iter().map(|v| v.to_f64()).collect();
            dense::cho_solve(l, k, &mut work);
            let mut x: Vec<DD> = work.iter().map(|&v| DD::new(v)).collect();
            let mut res = vec![DD::ZERO; k];
            for _ in 0..refinements {
                dense::residual_dd(&block, k, &x, &rhs, &mut res);
                for (w, r) in work.iter_mut().zip(&res) {
                    *w = r.to_f64();
                }
                dense::cho_solve(l, k, &mut work);
                for (xi, &d) in x.iter_mut().zip(&work) {
                    *xi = xi.add_f64(d);
                }
            }
            let mut score = DD::ZERO;
            for (r, xi) in rhs.iter().zip(&x) {
                score += *r * *xi;
            }
            let weight = a[g];
            (x.into_iter().map(|v| v * weight).collect(), score)
        };
        let solved: Vec<(Vec<DD>, DD)> = if self.pool.is_some() {
            run(&self.pool, || {
                (0..self.ng).into_par_iter().map(local).collect()
            })
        } else {
            (0..self.ng).map(local).collect()
        };
        let mut x: Vec<DD> = Vec::with_capacity(self.idx.len());
        let mut max_score = DD::new(f64::NEG_INFINITY);
        for (xs, score) in solved {
            x.extend(xs);
            if score.hi > max_score.hi || (score.hi == max_score.hi && score.lo > max_score.lo) {
                max_score = score;
            }
        }
        let mut total = vec![DD::ZERO; self.n];
        for (p, &i) in self.idx.iter().enumerate() {
            total[i] += x[p];
        }
        let correction: Vec<DD> = self
            .c
            .iter()
            .zip(&total)
            .map(|(&c, &t)| DD::new(c) - t)
            .collect();
        // Repair each term in its most sampled occurrence (first on ties).
        let mut best_weight = vec![f64::NEG_INFINITY; self.n];
        let mut position = vec![usize::MAX; self.n];
        for g in 0..self.ng {
            for p in self.offsets[g]..self.offsets[g + 1] {
                let i = self.idx[p];
                if a[g] > best_weight[i] {
                    best_weight[i] = a[g];
                    position[i] = p;
                }
            }
        }
        for i in 0..self.n {
            x[position[i]] += correction[i];
        }
        let mut upper = DD::ZERO;
        let mut physical = 0.0f64;
        for g in 0..self.ng {
            let (lo, hi) = (self.offsets[g], self.offsets[g + 1]);
            let k = hi - lo;
            let phys = &self.phys[self.poff[g]..self.poff[g + 1]];
            let mut block = phys.to_vec();
            for p in 0..k {
                block[tri(p) + p] += ridge;
            }
            let xs = &x[lo..hi];
            upper += dense::quadratic_dd(&block, k, xs).div_dd(DD::new(a[g]));
            let xf: Vec<f64> = xs.iter().map(|v| v.to_f64()).collect();
            physical += checked_quadratic(&xf, phys, k)? / a[g];
        }
        let c_any = self.c.iter().any(|&v| v != 0.0);
        let (lower, gap) = if !c_any {
            (DD::ZERO, 0.0)
        } else {
            let denominator = max_score.mul_f64(1.0 + self.settings.dual_safety_margin);
            if !(denominator.hi > 0.0) {
                return Err(Failure::Arithmetic(
                    "Dual score denominator is nonpositive".into(),
                ));
            }
            let mut cmu = DD::ZERO;
            for (d, &c) in dual.iter().zip(&self.c) {
                cmu += *d * c;
            }
            let lower = (cmu * cmu).div_dd(denominator);
            let gap = if lower.hi > 0.0 {
                (upper.div_dd(lower) - DD::new(1.0)).to_f64()
            } else {
                f64::INFINITY
            };
            (lower, gap)
        };
        let mut total = vec![DD::ZERO; self.n];
        for (p, &i) in self.idx.iter().enumerate() {
            total[i] += x[p];
        }
        let upper_f = upper.to_f64();
        if !upper_f.is_finite() || !physical.is_finite() {
            return Err(Failure::Arithmetic(
                "Estimator magnitude exceeds the numeric range".into(),
            ));
        }
        let conservation_error = total
            .iter()
            .zip(&self.c)
            .map(|(t, &c)| (*t - DD::new(c)).to_f64().abs())
            .fold(0.0, f64::max);
        let repair_max = correction
            .iter()
            .map(|v| v.to_f64().abs())
            .fold(0.0, f64::max);
        Ok(Audit {
            mu: dual.iter().map(|v| v.to_f64()).collect(),
            upper: upper_f,
            lower: lower.to_f64(),
            gap,
            physical,
            conservation_error,
            repair_max,
            x: x.iter().map(|v| v.to_f64()).collect(),
        })
    }

    #[allow(dead_code)]
    pub fn diag_positions(&self) -> &[usize] {
        &self.diag_pos
    }
}

/// `quadratic` from `covariance.py`: clamp roundoff-level negative values.
pub fn checked_quadratic(x: &[f64], a: &[f64], k: usize) -> Result<f64, Failure> {
    let mut value = 0.0;
    let mut scale = 0.0;
    let mut entry_scale = 1.0f64;
    for i in 0..k {
        let ri = tri(i);
        let (mut row, mut arow) = (0.0, 0.0);
        for j in 0..i {
            let v = a[ri + j];
            row += v * x[j];
            arow += v.abs() * x[j].abs();
            entry_scale = entry_scale.max(v.abs());
        }
        let d = a[ri + i];
        entry_scale = entry_scale.max(d.abs());
        value += x[i] * (2.0 * row + d * x[i]);
        scale += x[i].abs() * (2.0 * arow + d.abs() * x[i].abs());
    }
    if !value.is_finite() || !scale.is_finite() {
        return Err(Failure::Value(
            "Quadratic-form magnitude exceeds the numeric range".into(),
        ));
    }
    let l1: f64 = x.iter().map(|v| v.abs()).sum();
    let arithmetic = scale.max(l1 * l1 * entry_scale);
    let allowance = 64.0 * (k.max(1) as f64) * f64::EPSILON * arithmetic;
    if value < -allowance {
        return Err(Failure::Arithmetic(
            "Negative covariance quadratic form".into(),
        ));
    }
    Ok(value.max(0.0))
}

/// Run a closure inside an optional dedicated thread pool.
pub fn run<R: Send>(pool: &Option<Arc<ThreadPool>>, f: impl FnOnce() -> R + Send) -> R {
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}
