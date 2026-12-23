"""Rust-backed fixed-library preparation, evaluation and audits.

:class:`RustPrepared` and :class:`RustEvaluator` implement the same
interfaces as :class:`vgmc._core.Prepared` and the CPU evaluators, so the
shared L-BFGS-B and simplex boundary stages drive either backend.
"""

from __future__ import annotations

from collections import deque
from time import perf_counter

import numpy as np

from ._backend import covariance_source, extension, linear_choice
from ._core import ExtendedArray, Problem
from ._records import AuditResult
from ._validation import FloatArray


class RustPrepared:
    """Prepare group factors and the precision pattern in Rust.

    Memory scales with packed group triangles, ``sum_g k_g (k_g + 1) / 2``,
    plus the lower precision pattern and its symbolic Cholesky factor. No
    global dense matrix is formed unless the predicted fill is high.
    """

    def __init__(self, problem: Problem) -> None:
        """Gather covariance blocks and build the Rust engine."""
        start = perf_counter()
        self.problem = problem
        self.n = len(problem.c)
        cfg = problem.config
        self.sizes = np.array([len(g) for g in problem.groups], dtype=int)
        self.offsets = np.r_[0, np.cumsum(self.sizes)].astype(np.int64)
        source = covariance_source(problem.covariance)
        if source is None:
            source = {
                "blocks": [
                    np.ascontiguousarray(
                        problem.covariance.block(group), dtype=np.float64
                    )
                    for group in problem.groups
                ]
            }
        self.engine = extension().Engine(
            np.ascontiguousarray(problem.c, dtype=np.float64),
            [list(map(int, g)) for g in problem.groups],
            float(cfg.ridge),
            int(cfg.linear_refinements),
            int(cfg.coefficient_refinements),
            float(cfg.dual_safety_margin),
            int(cfg.threads),
            linear_choice(),
            **source,
        )
        self.last_mu: FloatArray | None = None
        self.preparation_seconds = perf_counter() - start

    @property
    def backend(self) -> str:
        """Precision-solve strategy (dense, sparse, or matrix_free)."""
        return str(self.engine.backend)

    @property
    def occupied_entries(self) -> int:
        """Occupied entries of the symmetric precision matrix."""
        return int(self.engine.occupied_entries)

    @property
    def assembly_nnz(self) -> int:
        """Group-block contributions to the precision matrix."""
        return int(self.engine.assembly_nnz)

    @property
    def assembly_rows(self) -> int:
        """Rows of the occupied-entry assembly (occupied entries)."""
        return self.occupied_entries

    @property
    def factor_nnz(self) -> int:
        """Stored Cholesky factor entries of the precision matrix."""
        return int(self.engine.factor_nnz)

    def audit(
        self,
        allocation: FloatArray,
        mu: ExtendedArray | FloatArray | None = None,
    ) -> AuditResult:
        """Recover feasible coefficients and original-coordinate bounds.

        Args:
            allocation: Strictly positive numerical shot fractions.
            mu: Optional dual vector. Supplying the evaluator's current
                vector reuses its double-double solve.

        Returns:
            Coefficients, physical variance, model bounds and relative gap.

        Raises:
            ArithmeticError: Recovered numeric values are inconsistent.
        """
        start = perf_counter()
        a = np.asarray(allocation, dtype=float)
        if a.shape != self.problem.initial.shape or np.any(a <= 0):
            raise ValueError(
                "Audit allocation must match the positive support"
            )
        if not np.isfinite(a).all() or abs(a.sum() - 1) > 1e-10:
            raise ValueError("Audit allocation must sum to one")
        use_last = mu is not None and mu is self.last_mu
        dual = None
        if mu is not None and not use_last:
            dual = np.asarray(mu, dtype=np.float64)
            if dual.shape != (self.n,) or not np.isfinite(dual).all():
                raise ValueError(
                    "Dual vector must match the finite term space"
                )
        (
            values,
            upper,
            lower,
            gap,
            physical,
            conservation,
            repair,
            x,
        ) = self.engine.audit(np.ascontiguousarray(a), use_last, dual)
        return AuditResult(
            mu=values.tolist(),
            upper=float(upper),
            lower=float(lower),
            gap=float(gap),
            physical_variance=float(physical),
            conservation_error=float(conservation),
            repair_max=float(repair),
            allocation=a.tolist(),
            x=[
                x[lo:hi].tolist()
                for lo, hi in zip(
                    self.offsets[:-1], self.offsets[1:], strict=True
                )
            ],
            audit_seconds=perf_counter() - start,
            bound_kind="original_coordinate_primal_dual_check",
        )


class RustEvaluator:
    """Evaluate the allocation objective and group scores in Rust."""

    def __init__(self, prepared: RustPrepared) -> None:
        """Bind one prepared problem and initialize bounded diagnostics."""
        self.p = prepared
        self.calls = 0
        self.seconds = 0.0
        self.last_mu: FloatArray | None = None
        self.diagnostics: deque[dict[str, float | int]] = deque(maxlen=128)

    def evaluate(self, a: FloatArray) -> tuple[float, FloatArray, float]:
        """Return model objective, group scores and approximate gap."""
        start = perf_counter()
        self.calls += 1
        phi, scores, gap, mu, error, steps, timings = self.p.engine.evaluate(
            np.ascontiguousarray(a, dtype=np.float64)
        )
        self.last_mu = mu
        self.p.last_mu = mu
        self.seconds += perf_counter() - start
        assemble, factor, refine, score = timings
        self.diagnostics.append(
            {
                "backward_error": float(error),
                "refinements": int(steps),
                "assemble_seconds": assemble,
                "factor_seconds": factor,
                "refine_seconds": refine,
                "score_seconds": score,
            }
        )
        return float(phi), scores, float(gap)
