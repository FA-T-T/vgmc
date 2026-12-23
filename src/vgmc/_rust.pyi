"""Type stubs for the compiled Rust backend ``vgmc._rust``."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

__version__: str

FloatArray = NDArray[np.float64]

class PauliTable:
    """Bit-packed Pauli words with QWC grouping and growth kernels."""

    def __init__(self, words: Sequence[str]) -> None: ...
    @property
    def n_terms(self) -> int: ...
    @property
    def n_qubits(self) -> int: ...
    def sorted_insertion(
        self, coefficients: FloatArray
    ) -> list[list[int]]: ...
    def largest_first(self) -> list[list[int]]: ...
    def compatibility_matrix(self) -> NDArray[np.bool_]: ...
    def is_qwc(self, group: Sequence[int]) -> bool: ...
    def basis_for(
        self, group: Sequence[int], unspecified_axis: str = "Z"
    ) -> str: ...
    def visible(self, basis: str) -> list[int]: ...
    def completed_supports(
        self, groups: Sequence[Sequence[int]]
    ) -> list[list[int]]: ...
    def grow(
        self,
        seeds: Sequence[int],
        growth_mu: FloatArray,
        scoring_mu: FloatArray,
        ridge: float,
        mode: str,
        workers: int,
        matrix: FloatArray | None = None,
        state: StateKernel | None = None,
    ) -> list[tuple[int, list[int], str, float]]: ...
    def scores(
        self,
        groups: Sequence[Sequence[int]],
        mu: FloatArray,
        ridge: float,
        workers: int,
        matrix: FloatArray | None = None,
        state: StateKernel | None = None,
    ) -> list[float]: ...

class StateKernel:
    """Pure-state Pauli covariance via Walsh-Hadamard transforms."""

    def __init__(
        self,
        words: Sequence[str],
        real: FloatArray,
        imag: FloatArray,
        cache_bytes: int,
    ) -> None: ...
    @property
    def n_terms(self) -> int: ...
    def mean(self, term: int) -> float: ...
    def block(
        self, group: Sequence[int], ridge: float = 0.0
    ) -> FloatArray: ...

class Engine:
    """Fixed-library precision assembly, refined solves and audits."""

    def __init__(
        self,
        c: FloatArray,
        groups: Sequence[Sequence[int]],
        ridge: float,
        linear_refinements: int,
        coefficient_refinements: int,
        dual_safety_margin: float,
        threads: int,
        linear: str = "auto",
        matrix: FloatArray | None = None,
        state: StateKernel | None = None,
        blocks: Sequence[FloatArray] | None = None,
    ) -> None: ...
    @property
    def backend(self) -> str: ...
    @property
    def occupied_entries(self) -> int: ...
    @property
    def assembly_nnz(self) -> int: ...
    @property
    def lower_nnz(self) -> int: ...
    @property
    def factor_nnz(self) -> int: ...
    @property
    def memory_bytes(self) -> int: ...
    @property
    def workspace_bytes(self) -> int: ...
    def evaluate(
        self, a: FloatArray
    ) -> tuple[
        float, FloatArray, float, FloatArray, float, int, list[float]
    ]: ...
    def audit(
        self,
        a: FloatArray,
        use_last: bool = False,
        mu: FloatArray | None = None,
    ) -> tuple[
        FloatArray, float, float, float, float, float, float, FloatArray
    ]: ...
