//! Python bindings for the VGMC Rust backend (`vgmc._rust`).
//!
//! Negated comparisons such as `!(x > 0.0)` are deliberate: they also
//! reject NaN, matching the reference checks. Numerical loops index several
//! parallel arrays, so explicit index ranges are clearer than zipped
//! iterators.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

pub mod dd;
pub mod dense;
pub mod engine;
pub mod growth;
pub mod matrix_free;
pub mod pauli;
pub mod source;
pub mod state;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyArithmeticError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rayon::prelude::*;
use rayon::ThreadPool;

use crate::dense::tri;
use crate::engine::{Engine, LinearChoice, Settings};
use crate::source::{CovSource, DenseSource, StateSource};

/// Error categories mirrored by the Python reference implementation.
#[derive(Debug)]
pub enum Failure {
    Value(String),
    Arithmetic(String),
    LinAlg(String),
}

impl Failure {
    fn into_py(self, py: Python<'_>) -> PyErr {
        match self {
            Failure::Value(m) => PyValueError::new_err(m),
            Failure::Arithmetic(m) => PyArithmeticError::new_err(m),
            Failure::LinAlg(m) => match py
                .import("numpy.linalg")
                .and_then(|module| module.getattr("LinAlgError"))
            {
                Ok(kind) => PyErr::from_type(kind.cast_into().expect("exception type"), m),
                Err(err) => err,
            },
        }
    }
}

fn pool_for(threads: usize) -> Option<Arc<ThreadPool>> {
    if threads <= 1 {
        return None;
    }
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<ThreadPool>>>> = OnceLock::new();
    let pools = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = pools.lock().unwrap();
    Some(
        guard
            .entry(threads)
            .or_insert_with(|| {
                Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .thread_name(|i| format!("vgmc-rust-{i}"))
                        .build()
                        .expect("thread pool"),
                )
            })
            .clone(),
    )
}

fn matrix_slice<'a>(matrix: &'a PyReadonlyArray2<'_, f64>, n: usize) -> PyResult<&'a [f64]> {
    if matrix.shape() != [n, n] {
        return Err(PyValueError::new_err(
            "Covariance and coefficient dimensions differ",
        ));
    }
    matrix
        .as_slice()
        .map_err(|_| PyValueError::new_err("Covariance matrix must be C-contiguous"))
}

fn check_group(group: &[usize], n: usize) -> PyResult<()> {
    if group.iter().any(|&i| i >= n) {
        return Err(PyValueError::new_err("Group index exceeds the term count"));
    }
    Ok(())
}

fn unpack<'py>(py: Python<'py>, packed: &[f64], k: usize, ridge: f64) -> Bound<'py, PyArray2<f64>> {
    let mut full = vec![0.0; k * k];
    for a in 0..k {
        for b in 0..=a {
            let v = packed[tri(a) + b];
            full[a * k + b] = v;
            full[b * k + a] = v;
        }
        full[a * k + a] += ridge;
    }
    PyArray1::from_vec(py, full)
        .reshape([k, k])
        .expect("square block")
}

fn tuple<'py>(py: Python<'py>, items: Vec<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, items)
}

// ---------------------------------------------------------------------------
// Pauli tables and grouping
// ---------------------------------------------------------------------------

#[pyclass(name = "PauliTable", frozen, module = "vgmc._rust")]
struct PyPauliTable {
    inner: pauli::PauliTable,
}

#[pymethods]
impl PyPauliTable {
    #[new]
    fn new(words: Vec<String>) -> PyResult<Self> {
        Ok(PyPauliTable {
            inner: pauli::PauliTable::new(&words).map_err(PyValueError::new_err)?,
        })
    }

    #[getter]
    fn n_terms(&self) -> usize {
        self.inner.n_terms
    }

    #[getter]
    fn n_qubits(&self) -> usize {
        self.inner.n_qubits
    }

    fn sorted_insertion(
        &self,
        py: Python<'_>,
        coefficients: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Vec<Vec<usize>>> {
        let c = coefficients.as_slice()?;
        if c.len() != self.inner.n_terms {
            return Err(PyValueError::new_err(
                "Coefficients must match Pauli word order",
            ));
        }
        let c = c.to_vec();
        Ok(py.detach(|| self.inner.sorted_insertion(&c)))
    }

    fn largest_first(&self, py: Python<'_>) -> Vec<Vec<usize>> {
        py.detach(|| self.inner.largest_first())
    }

    fn compatibility_matrix<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<bool>> {
        let n = self.inner.n_terms;
        let flat = py.detach(|| self.inner.compatibility_matrix());
        PyArray1::from_vec(py, flat)
            .reshape([n, n])
            .expect("square matrix")
    }

    fn is_qwc(&self, group: Vec<usize>) -> PyResult<bool> {
        check_group(&group, self.inner.n_terms)?;
        Ok(self.inner.group_basis(&group).is_some())
    }

    #[pyo3(signature = (group, unspecified_axis = "Z"))]
    fn basis_for(&self, group: Vec<usize>, unspecified_axis: &str) -> PyResult<String> {
        check_group(&group, self.inner.n_terms)?;
        let basis = self
            .inner
            .group_basis(&group)
            .ok_or_else(|| PyValueError::new_err("Group must be QWC"))?;
        let axis = unspecified_axis.as_bytes().first().copied().unwrap_or(b'Z');
        Ok(self.inner.basis_string(&self.inner.complete(&basis, axis)))
    }

    fn visible(&self, basis: &str) -> PyResult<Vec<usize>> {
        let parsed = self
            .inner
            .parse_basis(basis)
            .map_err(PyValueError::new_err)?;
        Ok(self.inner.visible(&parsed))
    }

    /// Visible supports of the Z-completed bases of QWC groups.
    fn completed_supports(
        &self,
        py: Python<'_>,
        groups: Vec<Vec<usize>>,
    ) -> PyResult<Vec<Vec<usize>>> {
        for g in &groups {
            check_group(g, self.inner.n_terms)?;
        }
        let result: Option<Vec<Vec<usize>>> = py.detach(|| {
            groups
                .par_iter()
                .map(|g| self.inner.completed_support(g).map(|(s, _)| s))
                .collect()
        });
        result.ok_or_else(|| PyValueError::new_err("Group must be QWC"))
    }

    /// Grow candidate groups from seeds, in parallel over `workers` threads.
    ///
    /// Returns `(seed, support, basis, score)` tuples in seed order.
    #[pyo3(signature = (seeds, growth_mu, scoring_mu, ridge, mode, workers, matrix = None, state = None))]
    #[allow(clippy::too_many_arguments)]
    fn grow<'py>(
        &self,
        py: Python<'py>,
        seeds: Vec<usize>,
        growth_mu: PyReadonlyArray1<'_, f64>,
        scoring_mu: PyReadonlyArray1<'_, f64>,
        ridge: f64,
        mode: &str,
        workers: usize,
        matrix: Option<PyReadonlyArray2<'_, f64>>,
        state: Option<Bound<'py, PyStateKernel>>,
    ) -> PyResult<Vec<Bound<'py, PyTuple>>> {
        let n = self.inner.n_terms;
        let (gmu, smu) = (growth_mu.as_slice()?, scoring_mu.as_slice()?);
        if gmu.len() != n || smu.len() != n {
            return Err(PyValueError::new_err("Growth response axes differ"));
        }
        check_group(&seeds, n)?;
        let mode = match mode {
            "full" => growth::Mode::Full,
            "diagonal" => growth::Mode::Diagonal,
            _ => {
                return Err(PyValueError::new_err(
                    "Growth mode must be full or diagonal",
                ))
            }
        };
        let table = &self.inner;
        let run = |source: &dyn CovSource| -> Vec<Result<growth::Grown, Failure>> {
            let one = |&s: &usize| growth::grow(s, table, gmu, smu, source, ridge, mode);
            match pool_for(workers) {
                Some(pool) => pool.install(|| seeds.par_iter().map(one).collect()),
                None => seeds.iter().map(one).collect(),
            }
        };
        let results = match (&matrix, &state) {
            (Some(m), None) => {
                let m = matrix_slice(m, n)?;
                py.detach(|| run(&DenseSource { m, n }))
            }
            (None, Some(s)) => {
                let kernel = s.get();
                if kernel.inner.n_terms() != n {
                    return Err(PyValueError::new_err(
                        "Seed or covariance term axis differs",
                    ));
                }
                py.detach(|| {
                    run(&StateSource {
                        state: &kernel.inner,
                        parallel: false,
                    })
                })
            }
            _ => {
                return Err(PyValueError::new_err(
                    "Exactly one covariance source is required",
                ))
            }
        };
        let mut out = Vec::with_capacity(results.len());
        for r in results {
            let g = r.map_err(|e| e.into_py(py))?;
            out.push(tuple(
                py,
                vec![
                    g.seed.into_pyobject(py)?.into_any(),
                    g.support.into_pyobject(py)?.into_any(),
                    g.basis.into_pyobject(py)?.into_any(),
                    g.score.into_pyobject(py)?.into_any(),
                ],
            )?);
        }
        Ok(out)
    }

    /// Embedded precision scores of several groups.
    #[pyo3(signature = (groups, mu, ridge, workers, matrix = None, state = None))]
    #[allow(clippy::too_many_arguments)]
    fn scores<'py>(
        &self,
        py: Python<'py>,
        groups: Vec<Vec<usize>>,
        mu: PyReadonlyArray1<'_, f64>,
        ridge: f64,
        workers: usize,
        matrix: Option<PyReadonlyArray2<'_, f64>>,
        state: Option<Bound<'py, PyStateKernel>>,
    ) -> PyResult<Vec<f64>> {
        let n = self.inner.n_terms;
        let mu = mu.as_slice()?;
        if mu.len() != n {
            return Err(PyValueError::new_err(
                "Response and covariance dimensions differ",
            ));
        }
        for g in &groups {
            check_group(g, n)?;
        }
        let run = |source: &dyn CovSource| -> Result<Vec<f64>, Failure> {
            let one = |g: &Vec<usize>| growth::score(source, g, mu, ridge);
            match pool_for(workers) {
                Some(pool) => pool.install(|| groups.par_iter().map(one).collect()),
                None => groups.iter().map(one).collect(),
            }
        };
        let result = match (&matrix, &state) {
            (Some(m), None) => {
                let m = matrix_slice(m, n)?;
                py.detach(|| run(&DenseSource { m, n }))
            }
            (None, Some(s)) => {
                let kernel = s.get();
                py.detach(|| {
                    run(&StateSource {
                        state: &kernel.inner,
                        parallel: false,
                    })
                })
            }
            _ => {
                return Err(PyValueError::new_err(
                    "Exactly one covariance source is required",
                ))
            }
        };
        result.map_err(|e| e.into_py(py))
    }
}

// ---------------------------------------------------------------------------
// Pure-state covariance kernel
// ---------------------------------------------------------------------------

#[pyclass(name = "StateKernel", frozen, module = "vgmc._rust")]
struct PyStateKernel {
    inner: state::StateCov,
}

#[pymethods]
impl PyStateKernel {
    #[new]
    fn new(
        words: Vec<String>,
        real: PyReadonlyArray1<'_, f64>,
        imag: PyReadonlyArray1<'_, f64>,
        cache_bytes: usize,
    ) -> PyResult<Self> {
        Ok(PyStateKernel {
            inner: state::StateCov::new(
                &words,
                real.as_slice()?.to_vec(),
                imag.as_slice()?.to_vec(),
                cache_bytes,
            )
            .map_err(PyValueError::new_err)?,
        })
    }

    #[getter]
    fn n_terms(&self) -> usize {
        self.inner.n_terms()
    }

    fn mean(&self, term: usize) -> PyResult<f64> {
        check_group(&[term], self.inner.n_terms())?;
        Ok(self.inner.mean(term))
    }

    /// Symmetric covariance block plus `ridge * I`.
    #[pyo3(signature = (group, ridge = 0.0))]
    fn block<'py>(
        &self,
        py: Python<'py>,
        group: Vec<usize>,
        ridge: f64,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        check_group(&group, self.inner.n_terms())?;
        let k = group.len();
        let packed = py.detach(|| self.inner.block_packed(&group, true));
        Ok(unpack(py, &packed, k, ridge))
    }
}

// ---------------------------------------------------------------------------
// Fixed-library precision engine
// ---------------------------------------------------------------------------

#[pyclass(name = "Engine", module = "vgmc._rust")]
struct PyEngine {
    inner: Engine,
}

fn vec_array<'py>(py: Python<'py>, v: Vec<f64>) -> Bound<'py, PyArray1<f64>> {
    PyArray1::from_vec(py, v)
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (
        c, groups, ridge, linear_refinements, coefficient_refinements,
        dual_safety_margin, threads, linear = "auto", matrix = None,
        state = None, blocks = None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        c: PyReadonlyArray1<'_, f64>,
        groups: Vec<Vec<usize>>,
        ridge: f64,
        linear_refinements: usize,
        coefficient_refinements: usize,
        dual_safety_margin: f64,
        threads: usize,
        linear: &str,
        matrix: Option<PyReadonlyArray2<'_, f64>>,
        state: Option<Bound<'_, PyStateKernel>>,
        blocks: Option<Vec<PyReadonlyArray2<'_, f64>>>,
    ) -> PyResult<Self> {
        let c = c.as_slice()?.to_vec();
        let n = c.len();
        for g in &groups {
            check_group(g, n)?;
        }
        let choice = match linear {
            "auto" => LinearChoice::Auto,
            "dense" => LinearChoice::Dense,
            "sparse" => LinearChoice::Sparse,
            "matrix_free" => LinearChoice::MatrixFree,
            _ => {
                return Err(PyValueError::new_err(
                    "Linear backend must be auto, dense, sparse or matrix_free",
                ))
            }
        };
        let pool = pool_for(threads);
        let refs: Vec<&[usize]> = groups.iter().map(|g| g.as_slice()).collect();
        let parallel = pool.is_some();
        let packed: Vec<Vec<f64>> = match (&matrix, &state, &blocks) {
            (Some(m), None, None) => {
                let m = matrix_slice(m, n)?;
                py.detach(|| {
                    engine::run(&pool, || {
                        source::gather_blocks(&DenseSource { m, n }, &refs, parallel)
                    })
                })
                .map_err(PyValueError::new_err)?
            }
            (None, Some(s), None) => {
                let kernel = s.get();
                py.detach(|| {
                    source::gather_blocks(
                        &StateSource {
                            state: &kernel.inner,
                            parallel: false,
                        },
                        &refs,
                        true,
                    )
                })
                .map_err(PyValueError::new_err)?
            }
            (None, None, Some(list)) => {
                if list.len() != groups.len() {
                    return Err(PyValueError::new_err(
                        "One covariance block per group is required",
                    ));
                }
                let mut out = Vec::with_capacity(list.len());
                for (b, g) in list.iter().zip(&groups) {
                    let k = g.len();
                    if b.shape() != [k, k] {
                        return Err(PyValueError::new_err("Covariance block shape differs"));
                    }
                    let view = b.as_array();
                    let mut p = vec![0.0; tri(k)];
                    for a in 0..k {
                        for q in 0..=a {
                            p[tri(a) + q] = view[[a, q]];
                        }
                    }
                    out.push(p);
                }
                out
            }
            _ => {
                return Err(PyValueError::new_err(
                    "Exactly one covariance source is required",
                ))
            }
        };
        let settings = Settings {
            ridge,
            linear_refinements,
            coefficient_refinements,
            dual_safety_margin,
            threads,
        };
        let inner = py
            .detach(|| Engine::new(n, c, &groups, packed, settings, choice, pool))
            .map_err(|e| e.into_py(py))?;
        Ok(PyEngine { inner })
    }

    #[getter]
    fn backend(&self) -> &'static str {
        self.inner.backend()
    }

    #[getter]
    fn occupied_entries(&self) -> usize {
        self.inner.occupied
    }

    #[getter]
    fn assembly_nnz(&self) -> usize {
        self.inner.assembly_nnz
    }

    #[getter]
    fn lower_nnz(&self) -> usize {
        self.inner.nnz()
    }

    #[getter]
    fn factor_nnz(&self) -> usize {
        self.inner.factor_nnz
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.inner.memory_bytes()
    }

    #[getter]
    fn workspace_bytes(&self) -> usize {
        self.inner.workspace_bytes()
    }

    /// Objective, group scores, approximate gap, dual vector and diagnostics.
    fn evaluate<'py>(
        &mut self,
        py: Python<'py>,
        a: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let a = a.as_slice()?.to_vec();
        if a.len() != self.inner.ng {
            return Err(PyValueError::new_err("Allocation must match the groups"));
        }
        let engine = &mut self.inner;
        let result = py
            .detach(|| engine.evaluate(&a))
            .map_err(|e| e.into_py(py))?;
        let mu: Vec<f64> = self
            .inner
            .last_mu
            .as_ref()
            .map(|m| m.iter().map(|v| v.to_f64()).collect())
            .unwrap_or_default();
        tuple(
            py,
            vec![
                result.phi.into_pyobject(py)?.into_any(),
                vec_array(py, result.scores).into_any(),
                result.gap.into_pyobject(py)?.into_any(),
                vec_array(py, mu).into_any(),
                result.backward_error.into_pyobject(py)?.into_any(),
                result.refinements.into_pyobject(py)?.into_any(),
                result.timings.to_vec().into_pyobject(py)?.into_any(),
            ],
        )
    }

    /// Audit an allocation using the last dual, a supplied dual or a solve.
    #[pyo3(signature = (a, use_last = false, mu = None))]
    fn audit<'py>(
        &self,
        py: Python<'py>,
        a: PyReadonlyArray1<'_, f64>,
        use_last: bool,
        mu: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let a = a.as_slice()?.to_vec();
        if a.len() != self.inner.ng {
            return Err(PyValueError::new_err("Allocation must match the groups"));
        }
        let dual = if use_last {
            self.inner.last_mu.clone()
        } else {
            match mu {
                Some(m) => Some(m.as_slice()?.iter().map(|&v| dd::DD::new(v)).collect()),
                None => None,
            }
        };
        let engine = &self.inner;
        let audit = py
            .detach(|| engine.audit(&a, dual))
            .map_err(|e| e.into_py(py))?;
        tuple(
            py,
            vec![
                vec_array(py, audit.mu).into_any(),
                audit.upper.into_pyobject(py)?.into_any(),
                audit.lower.into_pyobject(py)?.into_any(),
                audit.gap.into_pyobject(py)?.into_any(),
                audit.physical.into_pyobject(py)?.into_any(),
                audit.conservation_error.into_pyobject(py)?.into_any(),
                audit.repair_max.into_pyobject(py)?.into_any(),
                vec_array(py, audit.x).into_any(),
            ],
        )
    }
}

#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPauliTable>()?;
    m.add_class::<PyStateKernel>()?;
    m.add_class::<PyEngine>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
