# VGMC

**Variance-Guided Measurement Group Construction for Pauli Hamiltonians**

Reference implementation and experiment reproduction package for:
> **From optimization to construction: Expanding quantum measurement designs**
> Taotao Zhao, Qianjun Yao, Mengdi Sun, and He Li — [arXiv:2611.14986](https://arxiv.org/abs/2611.14986) (2026)

VGMC builds qubit-wise commuting (QWC) measurement libraries and jointly optimizes linear estimator coefficients and shot allocations for real Pauli Hamiltonians. Beyond optimizing weights on a fixed library, VGMC scores candidate QWC extensions by their Schur-complement variance reduction against the cost of reallocating shots from existing bases, greedily growing new groups and re-optimizing the full estimator. Classical optimization runs on CPU (Python reference kernels plus a compiled Rust backend, `vgmc._rust`); state preparation and circuit execution remain with the caller.

---

## Start Here

| If you want to… | Go to |
| --- | --- |
| Install the package and Rust extension | [Installation](#installation) |
| Design QWC measurements for your own Hamiltonian | [Quickstart](#quickstart) · [API Reference](docs/api.md) |
| Execute designs on PennyLane circuits | [PennyLane Integration](#pennylane-integration) · [Example Script](examples/pennylane_measurement.py) |
| Reproduce paper tables and figures (E1–E3) | [Reproducing the Paper Experiments](#reproducing-the-paper-experiments) · [Workflow Guide](docs/workflow.md) |
| Understand or benchmark the Rust backend | [Rust Numerical Backend](#rust-numerical-backend) · [Code Design](CODE_DESIGN.md) |
| Run tests, linters, or contribute changes | [CONTRIBUTING.md](CONTRIBUTING.md) |

---

## Installation

**Requirements:** Python **3.12** or **3.13** and a stable Rust toolchain (`rustup`, tested with Rust 1.95). The compiled extension `vgmc._rust` is built automatically via [maturin](https://www.maturin.rs).

### Recommended Setup (Library + Reproduction & Notebooks)

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
python -m pip install --no-deps -e .          # compiles vgmc._rust in release mode
```

Verify that the compiled Rust backend is active:

```sh
python -c "import vgmc; print(vgmc.get_backend())"   # expected: rust
```

### Core Package Only

If you only need the measurement-design API (`numpy`, `scipy`, `mpmath`, `threadpoolctl`):

```sh
python -m pip install .
```

### Optional Extras & Pinned Lockfiles

| Purpose | Optional extra (`pyproject.toml`) | Pinned lockfile |
| --- | --- | --- |
| E1–E3 reproduction, plotting, CVXPY/Clarabel SOCP, Jupyter notebooks | `experiments`, `notebooks` | `requirements.lock` |
| PennyLane operator conversion and tape execution | `pennylane` | `requirements-pennylane.lock` |
| External Tequila ICS baseline | `tequila` | `requirements-tequila.lock` |
| Testing, typing, formatting, Rust/wheel builds | `dev` | `requirements-dev.lock` |

---

## Quickstart

### Core Python API

```python
import numpy as np
from vgmc import Covariance, PauliHamiltonian, SolverConfig, design_measurements

# 1. Define a real Pauli Hamiltonian (identity term stored in `constant`)
h = PauliHamiltonian(("X", "Z"), [1.0, 2.0], constant=0.5)
cov = Covariance(np.eye(2))

# 2. Optimize a measurement design (set max_added > 0 to enable VGMC group growth)
design = design_measurements(h, cov, config=SolverConfig(ridge=0.0))

# 3. Allocate a finite shot budget and estimate energy from joint bitstrings
plan = design.allocate_shots(300)
samples = [np.zeros((n, h.n_qubits), dtype=int) for n in plan.counts]
energy = plan.estimate(samples)
expected_variance = plan.variance(cov)
```

For statevector simulations, pass `StateCovariance(h, state)` instead of a dense covariance matrix; for custom estimators or hardware-estimated blocks, wrap a callback with `CallableCovariance`.

**Core Data Contracts** (see [docs/api.md](docs/api.md) for full details):
- **Inputs:** `PauliHamiltonian(words, coefficients, constant=0.0, wire_order=None)` takes unique non-identity `IXYZ` strings of shape `(n_terms,)` (character `0` maps to `wire_order[0]` and the MSB of state vectors), real `float64` coefficients in caller energy units, an identity offset, and unique wire labels. Covariance is supplied in the same term order as a symmetric `(n_terms, n_terms)` array or any `CovarianceProvider`.
- **Outputs:** `MeasurementDesign` exposes read-only `groups`, local coefficient blocks `coefficients[g]` summing back to `hamiltonian.coefficients`, simplex weights `allocation`, and complete `XYZ` product `bases`. `ShotPlan` exposes integer `counts`, `estimate(samples)` accepting binary `(counts[g], n_qubits)` arrays per group, and `variance(covariance)` in squared energy units.

### PennyLane Integration

With `requirements-pennylane.lock` installed (targeting PennyLane 0.45.1), `vgmc.adapters.pennylane` converts PennyLane operators (`from_pennylane` / `to_pennylane`) and builds finite-shot `QuantumScript` measurement tapes (`make_tapes`) with explicit `X`/`Y` basis rotations:

```sh
python examples/pennylane_measurement.py
```

See [examples/pennylane_measurement.py](examples/pennylane_measurement.py) and the [PennyLane section of docs/api.md](docs/api.md#pennylane) for a complete two-wire workflow.

---

## Reproducing the Paper Experiments

The repository includes the five molecular benchmarks (`H2`, `LiH`, `BeH2`, `H2O`, `NH3`; Bravyi–Kitaev transform, Hartree units) and saved reference records in `data/` so all tables and figures can be regenerated quickly or recomputed from scratch.

| Experiment | Notebook & Config | Scope | Output |
| --- | --- | --- | --- |
| **E1** | [E1.ipynb](notebooks/E1.ipynb) · [E1.json](configs/E1.json) | Reference-state variance (`Ha²`) of LF, OGM, SI, ICS, SOCP, and VGMC under exact and CISD covariances (all 5 molecules). | Exact and CISD variance tables. |
| **E2** | [E2.ipynb](notebooks/E2.ipynb) · [E2.json](configs/E2.json) | Finite-shot energy RMSE (300 replicates, 2,000 bootstrap samples, 1.6 mHa reference) for frozen ICS, SOCP, and VGMC designs (`LiH`–`NH3`). | RMSE tables and plots. |
| **E3** | [E3.ipynb](notebooks/E3.ipynb) · [E3.json](configs/E3.json) | Group-growth ablations varying response updates and covariance (`VGMC`, `Frozen`, `Diag`, `Frozen+Diag`, plus 5-seed `Random` band; `LiH`–`NH3`). | Trajectory plots and endpoint tables. |

### Path A — Fast Reproduction from Supplied Records (Recommended First Step)

All commands run from the repository root. `reproduce` reads the supplied records in `data/` and exports CSV tables and PDF/PNG figures without running expensive optimizations (the E1–E3 notebooks default to the same fast path via `MODE = "analysis_only"`):

```sh
python -m vgmc reproduce E1 --output outputs/E1/report
python -m vgmc reproduce E2 --output outputs/E2/report
python -m vgmc reproduce E3 --output outputs/E3/report
```

### Path B — Fresh or Resumable Computation

Computing modes (`fresh` / `resume`) require explicit `--allow-compute` opt-in and maintain lock-protected run directories with atomic checkpoints:

```sh
# 1. Inspect planned tasks without writing files
python -m vgmc plan E1 --molecules H2 --covariances exact --methods SI SOCP VGMC --output outputs/E1/run-001

# 2. Run tasks (add --mode resume to continue an interrupted run)
python -m vgmc run E1 --molecules H2 --covariances exact --methods SI SOCP VGMC --output outputs/E1/run-001 --allow-compute

# 3. Check progress, analyze, and render tables/figures
python -m vgmc status E1 --output outputs/E1/run-001
python -m vgmc analyze E1 --run outputs/E1/run-001 --output outputs/E1/report
python -m vgmc render E1 --analysis outputs/E1/report/analysis --output outputs/E1/report
```

See [docs/workflow.md](docs/workflow.md) for all lifecycle modes (`fresh`, `resume`, `reuse`, `auto`) and checkpoint behavior, and [docs/sources.md](docs/sources.md) for molecular Hamiltonian provenance and baseline references.

---

## Rust Numerical Backend

The compiled extension `vgmc._rust` accelerates the numerical hot paths while keeping the public API, records, and checkpoints unchanged; the pure-Python implementation remains as the reference path. `auto` (default) uses Rust whenever the extension imports.

```python
import vgmc

vgmc.get_backend()                # 'rust' or 'python'
with vgmc.use_backend("python"):  # reference kernels, e.g. for cross-checks
    ...
```

- **Environment controls:** `VGMC_BACKEND=auto|rust|python` selects the backend per process; `VGMC_RUST_LINEAR=auto|dense|sparse` overrides the precision-solve strategy.
- **Threading & determinism:** `SolverConfig.threads` bounds the native threads of a fixed-library solve, and the `workers` argument of `expand` sets the native candidate-growth threads. Results are deterministic for any thread count.
- **Rust development:** Rebuild in place with `maturin develop --release`, and run native unit tests with `cargo test --release --manifest-path rust/Cargo.toml`.

### Benchmarks (Python Reference vs. Rust Backend)

Measured on the supplied molecular inputs (Apple M4, single thread unless noted; `python benchmarks/bench_backend.py`):

| Workload (Python → Rust) | LiH (630 terms) | BeH2 (665) | H2O (1085) | NH3 (3608) |
| --- | --- | --- | --- | --- |
| Default SI library (sort + completion) | 47 → 0.8 ms | 63 → 0.8 ms | 181 → 1.4 ms | 2.48 s → 6.7 ms |
| Preparation time; memory | 17 → 3.4 ms; 11.4 → 2.8 MiB | 27 → 6.2 ms; 21.8 → 5.0 MiB | 52 → 11 ms; 40.5 → 9.4 MiB | 353 → 90 ms; 258 → 57 MiB |
| Fixed-library solve (`groups`, uniform start) | 367 → 45 ms | 364 → 51 ms | 2.03 s `numerical_failure` → 174 ms converged | 8.11 → 1.37 s |
| Growth from every seed (1 / 10 threads) | 896 → 8.2 / 2.3 ms | 948 → 8.1 / 2.2 ms | 1.95 s → 17.5 / 4.4 ms | 10.0 s → 91 / 19 ms |
| Pure-state covariance, 60 blocks | 29 → 2.3 ms | 116 → 7.2 ms | 156 → 7.5 ms | 1.45 s → 30 ms |
| VGMC `expand` (8 workers) | `numerical_failure` → 0.60 s (64 added) | — | 6.99 → 1.63 s (102 added) | 38.2 → 9.9 s (272 added) |

Grown groups are identical for every seed, fixed-library upper bounds agree to about `1e-11` relative, and pure-state blocks agree to `1e-14` absolute. On Apple Silicon, NumPy `longdouble` is binary64 and the reference path stops at an unresolved boundary line search in the two marked cases; the Rust path, whose double-double refinement reaches backward errors near `1e-30`, converges.

<details>
<summary><strong>Kernel-by-kernel comparison (Python reference vs. Rust backend)</strong></summary>

| Kernel | Python reference | Rust backend |
| --- | --- | --- |
| Precision solve per evaluation | SuperLU/CG or dense Cholesky, `longdouble` refinement (binary64 on Apple Silicon/Windows) | One AMD symbolic analysis per library, supernodal numeric refactorization per evaluation (dense when predicted fill exceeds 35%), double-double refinement on every platform |
| Preparation memory | Full blocks, factors, inverse-factor features and `longdouble` copies | Packed triangles and a gather table: ~4.5× less memory |
| Candidate growth per seed | Refactor group block every step: `O(K⁴ + K³m)`, `O(n²)` compatibility matrix | Bordered Cholesky updates: `O(K²m)`, bit-packed Pauli masks with `O(n)` memory, GIL-free parallel seeds |
| QWC grouping (SI/LF) | Pairwise string checks: `O(n · Σ\|G\|)` | Accumulated group bases: `O(n · #groups)` mask operations |
| Pure-state covariance block | Gram products of `k` cached Pauli vectors: `O(k² 2^q)` | One Walsh–Hadamard transform in the group basis: `O(q 2^q + k²)` |

</details>

---

## Repository Layout & Documentation

| Path | Role |
| --- | --- |
| `src/vgmc/` | Python package: public API (`api.py`, `measurement.py`), covariance providers (`covariance.py`, `state.py`), fixed-library solver (`solver.py`), QWC grouping & Schur expansion (`grouping.py`, `candidates.py`, `certificates.py`, `expansion.py`), PennyLane adapter (`adapters/pennylane.py`), baselines (`baselines/`), and experiment CLI/workflow (`experiments.py`, `workflow.py`, `plots.py`, `__main__.py`). |
| `rust/` | Compiled Rust backend (`vgmc._rust`): precision engine, bordered Schur growth, bit-packed Pauli kernels, and Walsh–Hadamard pure-state covariance. |
| `configs/`, `data/` | E1–E3 experiment presets, molecular inputs (`H2`, `LiH`, `BeH2`, `H2O`, `NH3`), frozen designs, and saved reference tables/samples. |
| `notebooks/` | Interactive reproduction notebooks for [E1](notebooks/E1.ipynb), [E2](notebooks/E2.ipynb), and [E3](notebooks/E3.ipynb). |
| `examples/`, `benchmarks/`, `tests/` | [PennyLane example](examples/pennylane_measurement.py), [backend benchmark script](benchmarks/bench_backend.py), and pytest suite (including Rust/Python cross-checks). |
| `docs/` | Detailed documentation: [API Reference](docs/api.md), [Experiment Workflow](docs/workflow.md), and [Data & Baseline Sources](docs/sources.md). |

Additional guides: [CODE_DESIGN.md](CODE_DESIGN.md) (mathematical formulation and backend architecture) · [CONTRIBUTING.md](CONTRIBUTING.md) (testing, formatting, and linting) · [DATA_MANIFEST.json](DATA_MANIFEST.json) (dataset metadata and checksums).

---

## Citation

If you use VGMC or this repository in your research, please cite:

> Taotao Zhao, Qianjun Yao, Mengdi Sun, and He Li, *From optimization to construction: Expanding quantum measurement designs*, [arXiv:2611.14986](https://arxiv.org/abs/2611.14986) (2026).

```bibtex
@misc{zhao2026vgmc,
  title         = {From optimization to construction: Expanding quantum measurement designs},
  author        = {Taotao Zhao and Qianjun Yao and Mengdi Sun and He Li},
  year          = {2026},
  eprint        = {2611.14986},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2611.14986},
}
```

When using the supplied molecular Hamiltonians or comparing against the reproduced baselines (OGM, ICS, LF, SI), please also cite the upstream sources listed in [docs/sources.md](docs/sources.md).
