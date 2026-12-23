"""Agreement between the Rust backend and the Python reference kernels."""

from pathlib import Path

import numpy as np
import pytest

from vgmc import (
    CallableCovariance,
    Covariance,
    PauliHamiltonian,
    SolverConfig,
    StateCovariance,
    get_backend,
    rust_available,
    set_backend,
    solve,
    use_backend,
)
from vgmc._core import CPUEvaluator, Prepared, Problem
from vgmc.candidates import grow, group_scores, score, seed_order
from vgmc.grouping import (
    basis_for,
    compatibility_matrix,
    completed_supports,
    largest_first,
    sorted_insertion,
    visible,
)

pytestmark = pytest.mark.skipif(
    not rust_available(), reason="vgmc._rust extension is not built"
)


def random_words(rng: np.random.Generator, n: int, q: int) -> list[str]:
    words: set[str] = set()
    while len(words) < n:
        word = "".join(rng.choice(list("IIXYZZ"), size=q))
        if set(word) != {"I"}:
            words.add(word)
    return sorted(words)


def random_covariance(rng: np.random.Generator, n: int) -> np.ndarray:
    m = rng.normal(size=(n, n + 3))
    return m @ m.T / n + 0.1 * np.eye(n)


def random_library(words: list[str], c: np.ndarray) -> list[list[int]]:
    with use_backend("python"):
        native = sorted_insertion(words, c)
        return [visible(words, basis_for(words, g)) for g in native]


def run_both(function, *args, **kwargs):  # type: ignore[no-untyped-def]
    with use_backend("python"):
        reference = function(*args, **kwargs)
    with use_backend("rust"):
        accelerated = function(*args, **kwargs)
    return reference, accelerated


def test_backend_selection_and_errors() -> None:
    assert get_backend() in ("rust", "python")
    with use_backend("python"):
        assert get_backend() == "python"
    with pytest.raises(ValueError):
        set_backend("fortran")


def test_grouping_kernels_match_reference() -> None:
    rng = np.random.default_rng(3)
    words = random_words(rng, 120, 7)
    c = rng.normal(size=len(words))
    for function, args in [
        (sorted_insertion, (words, c)),
        (largest_first, (words,)),
    ]:
        reference, accelerated = run_both(function, *args)
        assert reference == accelerated
    reference, accelerated = run_both(compatibility_matrix, words)
    np.testing.assert_array_equal(reference, accelerated)
    groups = sorted_insertion(words, c)
    reference, accelerated = run_both(completed_supports, words, groups)
    assert reference == accelerated
    for axis in "XYZ":
        reference, accelerated = run_both(basis_for, words, groups[0], axis)
        assert reference == accelerated
    with use_backend("rust"), pytest.raises(ValueError):
        basis_for(["X", "Z"], [0, 1])


@pytest.mark.parametrize("linear", ["dense", "sparse"])
def test_fixed_library_solutions_agree(
    linear: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VGMC_RUST_LINEAR", linear)
    rng = np.random.default_rng(11)
    words = random_words(rng, 60, 6)
    c = rng.normal(size=len(words))
    covariance = random_covariance(rng, len(words))
    groups = random_library(words, c)
    config = SolverConfig(relative_gap=1e-7)
    reference, accelerated = run_both(
        solve, groups, c, covariance, config=config
    )
    assert reference["status"] == accelerated["status"] == "converged"
    assert accelerated["preparation"]["engine"] == "rust"
    assert accelerated["preparation"]["backend"] == linear
    assert accelerated["upper_bound"] == pytest.approx(
        reference["upper_bound"], rel=2e-7
    )
    assert accelerated["lower_bound"] <= reference["upper_bound"] * (1 + 1e-9)
    assert accelerated["conservation_error"] < 1e-12
    recovered = np.zeros_like(c)
    for group, x in zip(groups, accelerated["x"], strict=True):
        np.add.at(recovered, group, x)
    np.testing.assert_allclose(recovered, c, atol=1e-12)


def test_evaluation_and_audit_match_reference_at_fixed_allocation() -> None:
    from vgmc._rust_core import RustEvaluator, RustPrepared

    rng = np.random.default_rng(5)
    words = random_words(rng, 40, 5)
    c = rng.normal(size=len(words))
    provider = Covariance(random_covariance(rng, len(words)))
    groups = random_library(words, c)
    a = rng.uniform(0.2, 1.0, size=len(groups))
    a /= a.sum()
    problem = Problem(groups, c, provider, a, SolverConfig())
    reference = CPUEvaluator(Prepared(problem))
    accelerated = RustEvaluator(RustPrepared(problem))
    phi, scores, gap = reference.evaluate(a)
    phi_r, scores_r, gap_r = accelerated.evaluate(a)
    assert phi_r == pytest.approx(phi, rel=1e-12)
    np.testing.assert_allclose(scores_r, scores, rtol=1e-11)
    assert gap_r == pytest.approx(gap, rel=1e-9, abs=1e-12)
    audit = reference.p.audit(a, reference.last_mu)
    audit_r = accelerated.p.audit(a, accelerated.last_mu)
    for key in ("upper", "lower", "physical_variance"):
        assert audit_r[key] == pytest.approx(audit[key], rel=1e-11)
    for x, x_r in zip(audit["x"], audit_r["x"], strict=True):
        np.testing.assert_allclose(x_r, x, rtol=1e-9, atol=1e-12)
    fresh = accelerated.p.audit(a)
    assert fresh["upper"] == pytest.approx(audit_r["upper"], rel=1e-13)


def test_callback_provider_uses_supplied_blocks() -> None:
    rng = np.random.default_rng(8)
    matrix = random_covariance(rng, 12)
    provider = CallableCovariance(
        12, lambda g: matrix[np.ix_(g, g)], "callback-v1"
    )
    groups = [[0, 1, 2], [2, 3, 4, 5], [5, 6, 7], [8, 9], [9, 10, 11], [0]]
    c = rng.normal(size=12)
    reference, accelerated = run_both(solve, groups, c, provider)
    assert accelerated["upper_bound"] == pytest.approx(
        reference["upper_bound"], rel=1e-6
    )
    with use_backend("rust"):
        dense = solve(groups, c, matrix)
    assert dense["upper_bound"] == pytest.approx(
        accelerated["upper_bound"], rel=1e-9
    )


def test_nonpositive_blocks_raise_linalg_error() -> None:
    with use_backend("rust"), pytest.raises(np.linalg.LinAlgError):
        solve([[0, 1]], [1.0, 1.0], np.ones((2, 2)), ridge=0.0)


@pytest.mark.parametrize("mode", ["full", "diagonal"])
def test_candidate_growth_matches_reference(mode: str) -> None:
    rng = np.random.default_rng(19)
    words = random_words(rng, 80, 6)
    covariance = Covariance(random_covariance(rng, len(words)))
    mu = rng.normal(size=len(words))
    with use_backend("python"):
        matrix = compatibility_matrix(words)
    for seed in seed_order(mu, np.ones(len(words)))[:25]:
        reference, accelerated = run_both(
            grow, seed, words, mu, mu, covariance, matrix, 1e-8, mode
        )
        assert reference["group"] == accelerated["group"]
        assert reference["basis"] == accelerated["basis"]
        assert accelerated["score"] == pytest.approx(
            reference["score"], rel=1e-10
        )
    groups = [visible(words, basis_for(words, [i])) for i in range(10)]
    expected = [score(g, mu, covariance, 1e-8) for g in groups]
    with use_backend("rust"):
        actual = group_scores(words, groups, mu, covariance, 1e-8, 4)
    np.testing.assert_allclose(actual, expected, rtol=1e-11)


def test_state_covariance_blocks_match_reference() -> None:
    rng = np.random.default_rng(29)
    q = 6
    words = random_words(rng, 50, q)
    state = rng.normal(size=2**q) + 1j * rng.normal(size=2**q)
    state /= np.linalg.norm(state)
    h = PauliHamiltonian(words, rng.normal(size=len(words)))
    with use_backend("python"):
        library = random_library(words, np.asarray(h.coefficients))
    non_qwc = [0, 1, 2, 3, 4, 5]
    for group in library[:8] + [non_qwc]:
        reference, accelerated = run_both(
            StateCovariance(h, state).block, group, 1e-3
        )
        np.testing.assert_allclose(accelerated, reference, atol=1e-13)
    provider = StateCovariance(h, state)
    reference, accelerated = run_both(
        solve, library, np.asarray(h.coefficients), provider
    )
    assert accelerated["upper_bound"] == pytest.approx(
        reference["upper_bound"], rel=1e-6
    )


def test_molecular_library_agrees_across_backends() -> None:
    from vgmc.data import load_input

    root = Path(__file__).resolve().parents[1]
    data = load_input(root, "LiH")
    c = np.asarray(data["coefficients"])
    groups = data["library"]["si"]
    reference, accelerated = run_both(
        solve, groups, c, data["design_covariance"]
    )
    assert reference["status"] == accelerated["status"] == "converged"
    assert accelerated["upper_bound"] == pytest.approx(
        reference["upper_bound"], rel=2e-4
    )
    assert accelerated["physical_V"] == pytest.approx(
        reference["physical_V"], rel=2e-4
    )


def test_matrix_free_matches_direct_and_compresses_low_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vgmc.data import load_input

    root = Path(__file__).resolve().parents[1]
    data = load_input(root, "LiH")
    c = np.asarray(data["coefficients"])
    groups = data["library"]["groups"]
    cov = data["design_covariance"]
    cfg = SolverConfig(ridge=2e-4, relative_gap=1e-2)

    monkeypatch.setenv("VGMC_RUST_LINEAR", "dense")
    with use_backend("rust"):
        res_direct = solve(groups, c, cov, config=cfg)
    assert res_direct["preparation"]["backend"] == "dense"

    monkeypatch.setenv("VGMC_RUST_LINEAR", "matrix_free")
    with use_backend("rust"):
        res_mf = solve(groups, c, cov, config=cfg)
    assert res_mf["preparation"]["backend"] == "matrix_free"
    assert res_mf["status"] == "converged"
    assert res_mf["conservation_error"] < 1e-12
    assert res_mf["physical_V"] == pytest.approx(
        res_direct["physical_V"], rel=1e-4
    )
    assert res_mf["upper_bound"] == pytest.approx(
        res_direct["upper_bound"], rel=1e-4
    )

    # Auto mode stays on direct Cholesky+DD for small/ill-conditioned cases.
    monkeypatch.setenv("VGMC_RUST_LINEAR", "auto")
    with use_backend("rust"):
        res_auto = solve(
            groups,
            c,
            cov,
            config=SolverConfig(ridge=1e-8, relative_gap=1e-4),
        )
    assert res_auto["preparation"]["backend"] in ("dense", "sparse")
    assert res_auto["status"] == "converged"

    # Low-rank blocks (rank=1, d=24) must trigger Woodbury in matrix_free mode.
    rng = np.random.default_rng(7)
    n_lr = 40
    v_lr = rng.normal(size=n_lr)
    mat_lr = np.outer(v_lr, v_lr)
    groups_lr = [list(range(24)), list(range(16, 40))]
    c_lr = rng.normal(size=n_lr)
    monkeypatch.setenv("VGMC_RUST_LINEAR", "matrix_free")
    with use_backend("rust"):
        res_lr = solve(
            groups_lr,
            c_lr,
            mat_lr,
            config=SolverConfig(ridge=1e-3, relative_gap=1e-4),
        )
    monkeypatch.setenv("VGMC_RUST_LINEAR", "dense")
    with use_backend("rust"):
        res_lr_ref = solve(
            groups_lr,
            c_lr,
            mat_lr,
            config=SolverConfig(ridge=1e-3, relative_gap=1e-4),
        )
    assert res_lr["status"] == "converged"
    assert res_lr["physical_V"] == pytest.approx(
        res_lr_ref["physical_V"], rel=1e-5
    )
