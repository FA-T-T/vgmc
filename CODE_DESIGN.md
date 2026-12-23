# Code Design

## Fixed-Library Formulation

`PauliHamiltonian` defines real coefficients $c$ over non-identity Pauli words $P_j$, an identity offset, and wire order. Each group $G_\alpha$ selects terms via indicator matrix $S_\alpha$, with physical covariance $\Sigma_\alpha$ and regularized design block $\Sigma_\alpha + \text{ridge}\cdot I$.

For simplex weights $a_\alpha > 0$:

```text
W_alpha = S_alpha.T @ inverse(Sigma_alpha + ridge * I) @ S_alpha
K(a)    = sum_alpha a_alpha * W_alpha
mu      = inverse(K(a)) @ c
x_alpha = a_alpha * inverse(Sigma_alpha + ridge * I) @ S_alpha @ mu
```

Optimization operates on positive simplex weights floored at `allocation_floor`. At audit time, any small numerical residual $c - \sum_\alpha S_\alpha^\top x_\alpha$ is added to the largest-weight occurrence of each term to maintain exact coefficient recovery. The model upper bound evaluates the regularized quadratic form on the recovered $x_\alpha$, the dual lower bound scales $(c^\top \mu)^2$ by the maximum group score with `dual_safety_margin`, and `physical_V` evaluates the recovered $x_\alpha$ against zero-ridge reference covariance. Integer shot plans (`ShotPlan`) reserve at least one shot for each nonzero block and allocate remaining shots by largest-remainder rounding.

## Candidate Expansion

Candidate construction (`expansion.py`, `candidates.py`) grows QWC groups from interleaved utility/index seeds by greedily maximizing Schur-complement score increments $\Delta = r^2 / d$, where $d$ is the best linear prediction residual variance using a shared Cholesky factorization of the current group. Completed product bases absorb all visible Hamiltonian terms. Finite-pool stopping (`certificates.py`) checks the remaining primal-dual gap relative to the initial library using eigenvalue and roundoff allowances (`group_score`, falling back to `mpmath` `mp_score` when needed).

## Numerical Execution & Persistence

- **Solver backends**: `Prepared` builds occupied-entry CSR precision patterns alongside local Cholesky factors. Problems with fewer than 256 terms or density above 0.25 use dense `CPUEvaluator`; larger sparse problems use `SparseEvaluator` with equilibrated SuperLU-preconditioned CG, `longdouble` iterative refinement, and backward-error fallback (`1e-12`). Unconstrained square-coordinate L-BFGS-B stages alternate with simplex boundary line search (`_boundary.py`) when near the boundary.
- **Covariance & adapters**: `StateCovariance` computes real centered-Pauli Gram blocks with a byte-bounded LRU cache. `CallableCovariance` wraps external block callbacks. `adapters/pennylane.py` converts operators to `PauliHamiltonian`, emits `QuantumScript` tapes with explicit `X`/`Y` basis rotations (`H` and `S†` + `H`), and reconstructs energy via `ShotPlan.estimate`.
- **Checkpoints & runs**: `CheckpointStore` writes two generations (`checkpoint.json` and `.previous.json`) via flushed temporary files and atomic `os.replace`, falling back to `.previous.json` on parse errors and rejecting mismatched structured input bindings. `RunStore` coordinates per-task JSON outputs (`tasks/{task}.json`) and `manifest.json` under an exclusive `fcntl.flock` lock. See [docs/workflow.md](docs/workflow.md) for lifecycle commands and [docs/sources.md](docs/sources.md) for data and baseline references.

## Rust Backend

`vgmc._rust` (crate in `rust/`, built by maturin) mirrors the reference numerics behind the same Python interfaces; `_backend.py` selects it (`auto`, `rust`, `python`) and `_rust_core.py` adapts it to the `Prepared`/`Evaluator` protocols, so `optimize` and `polish` drive either backend unchanged.

- **Precision engine** (`engine.rs`): group blocks are stored as packed lower triangles together with their Cholesky factors. Lower-triangular contributions of `a_g W_g` are sorted once into a CSC pattern with a gather table, so assembling `K(a)` is a deterministic, optionally parallel gather costing `O(sum_g k_g^2 / 2)`. One AMD symbolic analysis (faer) is reused by every numeric factorization; when the predicted fill exceeds 35% of the dense triangle (or `n < 128`), a dense Cholesky is used instead. The solution is refined in double-double: residuals are accumulated with error-free transformations, the dual vector is kept as `hi + lo`, and refinement continues past `linear_refinements` until the componentwise backward error falls below `1e-15` (failing above `1e-12`). Group scores use forward substitution with the stored factors, so no inverse-factor features are stored. Audits repeat the reference recovery, repair, model upper bound, dual lower bound and `quadratic` roundoff checks with double-double local refinement.
- **Growth** (`growth.rs`): the greedy Schur rule keeps, for every option `j`, the whitened cross covariance `w_j = L^{-1} Sigma_{G,j}`, its residual response and its Schur denominator. Admitting term `t` appends the bordered Cholesky row `(w_t, sqrt(d_t))` and updates each option with one dot product, giving `O(K^2 m)` work per seed instead of `O(K^4 + K^3 m)`. Ties resolve to the lowest index as in the reference. Seeds run on `workers` native threads with the GIL released.
- **Pauli kernels** (`pauli.rs`): words are packed into X/Z bit masks (64 qubits per word, any width). QWC tests are three mask operations; first-fit grouping tests a term against each group's accumulated basis, which is equivalent to testing every member. Visibility, completion and conflict degrees avoid the dense compatibility matrix.
- **Pure-state covariance** (`state.rs`): a QWC block rotates the state into the group's product basis once, applies a Walsh–Hadamard transform to the outcome distribution, and reads `Sigma_ij = F[s_i xor s_j] - F[s_i] F[s_j]`; transforms are cached in an LRU bounded by `cache_bytes`. Non-QWC pairs use a single-pass product expectation `Re<psi|P_i P_j|psi> - <P_i><P_j>`.

