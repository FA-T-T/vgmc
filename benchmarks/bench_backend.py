"""Benchmark the Rust backend against the Python reference kernels.

Run from the repository root after building the extension::

    python benchmarks/bench_backend.py --molecules LiH BeH2 H2O NH3

Each section times the same public entry point under ``use_backend``
("python" and "rust") on the supplied molecular inputs and reports the
agreement of the numerical results. Results are printed as Markdown and
optionally written to JSON with ``--json``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from vgmc import StateCovariance, PauliHamiltonian, solve, use_backend
from vgmc._core import Prepared, Problem
from vgmc._rust_core import RustPrepared
from vgmc.candidates import grow, grow_batch, seed_order
from vgmc.config import SolverConfig
from vgmc.data import load_input
from vgmc.grouping import compatibility_matrix, completed_supports
from vgmc.grouping import sorted_insertion

ROOT = Path(__file__).resolve().parents[1]


def timed(function: Any, *args: Any, **kwargs: Any) -> tuple[float, Any]:
    start = perf_counter()
    value = function(*args, **kwargs)
    return perf_counter() - start, value


def python_prepared_bytes(prepared: Prepared) -> int:
    total = sum(
        array.nbytes
        for array in (
            prepared.keys,
            prepared.indices,
            prepared.indptr,
            prepared.occurrences,
            prepared.owners,
        )
    )
    for matrix in (
        prepared.assembly,
        prepared.assembly_ld,
        prepared.sparse_features,
        prepared.features_ld,
    ):
        total += matrix.data.nbytes + matrix.indices.nbytes
        total += matrix.indptr.nbytes
    for blocks in (
        prepared.blocks,
        prepared.physical_blocks,
        prepared.factors,
    ):
        total += sum(block.nbytes for block in blocks)
    return int(total)


def library_section(data: dict[str, Any]) -> dict[str, Any]:
    words, c = data["words"], np.asarray(data["coefficients"])

    def build() -> list[list[int]]:
        return completed_supports(words, sorted_insertion(words, c))

    with use_backend("python"):
        t_py, ref = timed(build)
    with use_backend("rust"):
        t_rs, out = timed(build)
    return dict(python_s=t_py, rust_s=t_rs, identical=ref == out)


def prepare_section(data: dict[str, Any], library: str) -> dict[str, Any]:
    groups = data["library"][library]
    c = np.asarray(data["coefficients"])
    problem = Problem(
        groups,
        c,
        data["design_covariance"],
        np.full(len(groups), 1 / len(groups)),
        SolverConfig(),
    )
    t_py, py = timed(Prepared, problem)
    t_rs, rs = timed(RustPrepared, problem)
    return dict(
        python_s=t_py,
        rust_s=t_rs,
        python_bytes=python_prepared_bytes(py),
        rust_bytes=int(rs.engine.memory_bytes),
        rust_workspace_bytes=int(rs.engine.workspace_bytes),
        rust_backend=rs.backend,
        occupied=rs.occupied_entries,
        factor_nnz=rs.factor_nnz,
    )


def solve_section(data: dict[str, Any], library: str) -> dict[str, Any]:
    groups = data["library"][library]
    c = np.asarray(data["coefficients"])
    config = SolverConfig(max_evaluations=5000)
    out: dict[str, Any] = {}
    for backend in ("python", "rust"):
        with use_backend(backend):
            seconds, result = timed(
                solve, groups, c, data["design_covariance"], config=config
            )
        out[backend] = dict(
            seconds=seconds,
            status=result["status"],
            evaluations=result["evaluations"],
            upper=result["upper_bound"],
            gap=result["gap"],
            per_eval_ms=1e3 * seconds / max(1, result["evaluations"]),
        )
    return out


def growth_section(
    data: dict[str, Any], workers: int, seeds: int | None
) -> dict[str, Any]:
    words, c = data["words"], np.asarray(data["coefficients"])
    covariance = data["design_covariance"]
    with use_backend("rust"):
        mu = np.asarray(solve(data["library"]["groups"], c, covariance)["mu"])
    order = seed_order(mu, c)[:seeds]
    with use_backend("python"):
        t_matrix, matrix = timed(compatibility_matrix, words)
        start = perf_counter()
        reference = [
            grow(s, words, mu, mu, covariance, matrix, 1e-8) for s in order
        ]
        t_py = perf_counter() - start + t_matrix
    with use_backend("rust"):
        t_rs1, single = timed(
            grow_batch, order, words, mu, mu, covariance, 1e-8, "full", 1
        )
        t_rsn, multi = timed(
            grow_batch, order, words, mu, mu, covariance, 1e-8, "full", workers
        )
    same = sum(
        r["group"] == s["group"] == m["group"]
        for r, s, m in zip(reference, single, multi, strict=True)
    )
    score_error = max(
        abs(r["score"] - s["score"]) / max(abs(r["score"]), 1e-300)
        for r, s in zip(reference, single, strict=True)
    )
    return dict(
        seeds=len(order),
        python_s=t_py,
        rust_1_s=t_rs1,
        rust_n_s=t_rsn,
        workers=workers,
        identical_groups=same,
        max_score_rel_diff=score_error,
    )


def state_section(data: dict[str, Any], max_groups: int) -> dict[str, Any]:
    h = PauliHamiltonian(data["words"], data["coefficients"])
    groups = data["library"]["groups"][:max_groups]
    out: dict[str, Any] = {"groups": len(groups)}
    blocks: dict[str, list[np.ndarray]] = {}
    for backend in ("python", "rust"):
        with use_backend(backend):
            provider = StateCovariance(h, data["state"])
            seconds, values = timed(
                lambda p=provider: [p.block(g) for g in groups]
            )
        out[f"{backend}_s"] = seconds
        blocks[backend] = values
    out["max_abs_diff"] = max(
        float(np.max(abs(a - b)))
        for a, b in zip(blocks["python"], blocks["rust"], strict=True)
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--molecules", nargs="+", default=["LiH", "BeH2", "H2O", "NH3"]
    )
    parser.add_argument("--library", default="groups")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--seeds", type=int, default=None)
    parser.add_argument("--state-groups", type=int, default=60)
    parser.add_argument(
        "--sections",
        nargs="+",
        default=["library", "prepare", "solve", "growth", "state"],
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    report: dict[str, Any] = {}
    for molecule in args.molecules:
        data = load_input(ROOT, molecule)
        row: dict[str, Any] = dict(
            terms=len(data["words"]),
            qubits=len(data["words"][0]),
            groups=len(data["library"][args.library]),
        )
        if "library" in args.sections:
            row["library"] = library_section(data)
        if "prepare" in args.sections:
            row["prepare"] = prepare_section(data, args.library)
        if "solve" in args.sections:
            row["solve"] = solve_section(data, args.library)
        if "growth" in args.sections:
            row["growth"] = growth_section(data, args.workers, args.seeds)
        if "state" in args.sections:
            row["state"] = state_section(data, args.state_groups)
        report[molecule] = row
        print(json.dumps({molecule: row}, indent=1), flush=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
