# Experiment Workflow

The repository provides E1, E2, and E3 reproduction notebooks and CLI stages. `workflow.py` plans runs, `runtime.py` manages task outputs, and `plots.py` renders tables and figures from saved analysis JSON.

## Configuration

E1 uses `E1Config`, E2 uses `SamplingConfig`, and E3 uses `E3Config`, with nested `ExpansionConfig` and `SolverConfig` settings. Defaults come from dataclass definitions; `configs/E1.json`, `configs/E2.json`, and `configs/E3.json` supply experiment presets, which callers can override with explicit config objects or selection arguments. Invalid fields or ranges fail before computation begins.

`prepare_run(experiment, root, output, ...)` checks that required input files exist and returns an unopened `RunStore` plus the effective configuration without writing files. `RunStore` records the effective configuration, selections, and sorted task list in `identity.json`.

## Lifecycle

| Mode | Directory state | Action |
| --- | --- | --- |
| `fresh` | New explicit path. | Create `identity.json` and execute tasks. |
| `resume` | Matching incomplete run. | Skip completed tasks and continue compatible checkpoints. |
| `reuse` | Matching complete run. | Validate manifest and read completed task files. |
| `auto` | Absent, incomplete, or complete. | Select `fresh`, `resume`, or `reuse`. |

CLI computation requires `--allow-compute`, and `run_experiment` requires `allow_compute=True` for computing modes (`fresh` or `resume`). Analysis and rendering read recorded data and raise `FileNotFoundError` if inputs are absent.

A local POSIX file lock (`.coordinator.lock`) prevents concurrent writers in the same run directory. Completed tasks are written to `tasks/{task}.json`, and `manifest.json` lists all expected tasks upon completion. `status.json` tracks `running`, `interrupted`, `failed`, or `completed` states.

Checkpoints keep current and previous generations via atomic file replacement, falling back to `.previous.json` if the primary checkpoint fails to parse. Incompatible inputs raise `IdentityMismatchError`. VGMC checkpoints store the latest group library, solution, and trajectory; inner solver checkpoints warm-start fixed-library solves; E2 checkpoints store the group cursor, partial sums, analytic moments, and RNG states; and Random-trajectory checkpoints store the latest target endpoint and RNG state.

## Commands

Run from the repository root after installation:

```sh
python -m vgmc plan E1 --molecules H2 --covariances exact --methods SI SOCP VGMC --output outputs/E1/run-001
python -m vgmc run E1 --molecules H2 --covariances exact --methods SI SOCP VGMC --output outputs/E1/run-001 --allow-compute
python -m vgmc status E1 --output outputs/E1/run-001
python -m vgmc run E1 --molecules H2 --covariances exact --methods SI SOCP VGMC --output outputs/E1/run-001 --mode reuse
python -m vgmc analyze E1 --run outputs/E1/run-001 --output outputs/E1/report
python -m vgmc render E1 --analysis outputs/E1/report/analysis --output outputs/E1/report
python -m vgmc reproduce E1 --output outputs/E1/report
```

Adding `--mode resume --allow-compute` continues an incomplete matching run. `analyze` reads either a completed run or supplied records in `data/` (recomputing E2 bootstrap summaries) and writes `{experiment}-analysis.json`. `render` reads that analysis JSON and exports CSV tables and PDF/PNG figures.

## Supplied Data & Execution

The CPU solver selects dense or sparse precision solves based on term count and occupied matrix density, using NumPy `longdouble` for iterative refinement. Supplied datasets include E1 results (`data/E1/results.csv`), E2 replicate errors (`data/E2/samples.json.gz`), E3 trajectories (`data/E3/plotted_data.csv`), and molecular Hamiltonian constants (`data/hamiltonians.json`).
