"""Variance-guided measurement construction for Pauli Hamiltonians."""

from ._backend import get_backend, rust_available, set_backend, use_backend
from .api import design_measurements
from .config import ExpansionConfig, SamplingConfig, SolverConfig
from .covariance import CallableCovariance, Covariance, CovarianceProvider
from .expansion import expand
from .measurement import MeasurementDesign, PauliHamiltonian, ShotPlan
from .solver import solve
from .state import StateCovariance

__version__ = "1.0.0"
__all__ = [
    "CallableCovariance",
    "Covariance",
    "CovarianceProvider",
    "ExpansionConfig",
    "MeasurementDesign",
    "PauliHamiltonian",
    "SamplingConfig",
    "ShotPlan",
    "SolverConfig",
    "StateCovariance",
    "design_measurements",
    "expand",
    "get_backend",
    "rust_available",
    "set_backend",
    "solve",
    "use_backend",
]
