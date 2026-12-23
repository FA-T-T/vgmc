# Contributing

Install `requirements-dev.lock` and the package in editable mode. The codebase uses typed interfaces (`mypy`), Google-style docstrings, and 79-column Black/Ruff formatting.

```sh
python -m pip install -r requirements-dev.lock
python -m pip install --no-deps -e .   # or: maturin develop --release
cargo test --release --manifest-path rust/Cargo.toml
black --check src tests examples
ruff check src tests examples
mypy src
pytest -q tests --doctest-modules src/vgmc
```

Rust code follows `cargo fmt` and `cargo clippy`. `tests/test_backend.py` cross-checks every Rust kernel against the Python reference; run the suite with `VGMC_BACKEND=python` as well to exercise the reference path. The test suite covers analytic allocations, conic SOCP agreement, covariance and bitstring contracts, sparse assembly, checkpoint recovery, run lifecycles, and PennyLane tape execution.
