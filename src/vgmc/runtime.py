"""Single-coordinator run lifecycle and committed task results."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

from .artifacts import (
    FileLock,
    canonical_json,
    read_json,
    safe_path,
    write_json,
)

RunMode = Literal["fresh", "reuse", "resume", "auto"]


@dataclass(frozen=True)
class RunDecision:
    """Selected lifecycle action and its input-based explanation."""

    action: str
    reason: str
    compute: bool


class RunStore:
    """Manage one immutable scientific run and its task commits.

    Args:
        path: Explicit new or existing run directory on local POSIX storage.
        scientific: Effective inputs, configuration and random-stream mapping.
        tasks: Unique expected task identifiers in canonical execution order.
        mode: ``fresh``, ``reuse``, ``resume`` or ``auto``.
        allow_compute: Explicit permission for fresh or resumed computation.

    Completion writes ``manifest.json`` after every task is committed. Reuse
    checks the manifest and reads committed task files. Resume skips committed
    tasks and continues compatible algorithm checkpoints.
    """

    def __init__(
        self,
        path: Path,
        scientific: dict[str, Any],
        tasks: list[str],
        *,
        mode: RunMode = "fresh",
        allow_compute: bool = False,
    ) -> None:
        """Freeze run configuration and the expected task set."""
        if mode not in ("fresh", "reuse", "resume", "auto"):
            raise ValueError("Unknown run mode")
        if len(tasks) != len(set(tasks)) or not tasks:
            raise ValueError("A run requires distinct task identities")
        if any(
            not isinstance(t, str)
            or not t
            or "/" in t
            or "\\" in t
            or t in (".", "..")
            for t in tasks
        ):
            raise ValueError("Task identifiers must be flat names")
        if path.is_symlink() or any(p.is_symlink() for p in path.parents):
            raise ValueError("Run paths must use ordinary components")
        self.path = path.resolve()
        self.scientific = dict(scientific)
        self.tasks = sorted(tasks)
        self.mode = mode
        self.allow_compute = allow_compute
        self.frozen = json.loads(
            canonical_json(
                dict(
                    schema=1,
                    scientific=scientific,
                    tasks=self.tasks,
                )
            )
        )
        self.scientific = json.loads(
            canonical_json(self.frozen["scientific"])
        )
        self._lock: FileLock | None = None
        self.decision: RunDecision | None = None

    def plan(self) -> RunDecision:
        """Select a mode without creating files or starting computation."""
        exists = self.path.exists()
        if self.mode == "fresh":
            if exists:
                raise FileExistsError(
                    "Fresh mode requires a new run directory"
                )
            return RunDecision("fresh", "new explicit run directory", True)
        if not exists:
            if self.mode == "auto":
                return RunDecision("fresh", "compatible run is absent", True)
            raise FileNotFoundError("Requested run directory is absent")
        frozen = read_json(safe_path(self.path, "identity.json"))
        if frozen != self.frozen:
            raise ValueError("Run inputs, task set or configuration changed")
        complete = safe_path(self.path, "manifest.json").exists()
        if self.mode == "reuse" or (self.mode == "auto" and complete):
            self._check_complete()
            return RunDecision("reuse", "completed task manifest", False)
        if complete:
            raise ValueError("A completed run is opened with reuse")
        return RunDecision("resume", "matching incomplete task set", True)

    def __enter__(self) -> RunStore:
        """Acquire the coordinator lock and enter the selected mode."""
        decision = self.plan()
        if decision.compute and not self.allow_compute:
            raise PermissionError(
                "Fresh and resumed runs require allow_compute"
            )
        if decision.action == "fresh":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.mkdir(exist_ok=False)
        self._lock = FileLock(safe_path(self.path, ".coordinator.lock"))
        self._lock.__enter__()
        try:
            if decision.action == "fresh":
                write_json(safe_path(self.path, "identity.json"), self.frozen)
            if decision.compute:
                self._state("running")
        except BaseException:
            self._lock.__exit__()
            self._lock = None
            raise
        self.decision = decision
        return self

    def __exit__(
        self, kind: object, error: object, traceback: object
    ) -> None:
        """Record interruption/failure and release the coordinator lock."""
        try:
            if self.decision and self.decision.compute:
                if kind is not None:
                    state = (
                        "interrupted"
                        if isinstance(error, (KeyboardInterrupt, TimeoutError))
                        else "failed"
                    )
                    self._state(state, str(error))
                elif not safe_path(self.path, "manifest.json").exists():
                    self._state("interrupted", "task set is incomplete")
        finally:
            if self._lock:
                self._lock.__exit__()
                self._lock = None

    def _state(self, status: str, detail: str = "") -> None:
        """Publish the advisory run status after task commits."""
        write_json(
            safe_path(self.path, "status.json"),
            dict(schema=1, status=status, detail=detail),
        )

    def _task_path(self, task: str) -> Path:
        """Map a declared task identifier to its run-relative JSON path."""
        if task not in self.tasks:
            raise ValueError("Task is outside the frozen task set")
        return safe_path(self.path, Path("tasks") / f"{task}.json")

    def read_task(self, task: str) -> dict[str, Any] | None:
        """Read a task commit after schema and identifier validation."""
        path = self._task_path(task)
        if not path.exists():
            return None
        envelope = read_json(path)
        if not isinstance(envelope, dict) or set(envelope) != {
            "schema",
            "task",
            "payload",
        }:
            raise ValueError("Task commit schema differs")
        if envelope["schema"] != 1 or envelope["task"] != task:
            raise ValueError("Task identifier or schema differs")
        if not isinstance(envelope["payload"], dict):
            raise ValueError("Task payload must be a JSON object")
        return envelope["payload"]

    def commit_task(self, task: str, payload: dict[str, Any]) -> None:
        """Publish a task once and reject conflicting repeated submissions."""
        if not self.decision or not self.decision.compute:
            raise PermissionError("Task commits require a computing lifecycle")
        previous = self.read_task(task)
        canonical_payload = json.loads(canonical_json(payload))
        if previous is not None:
            if previous != canonical_payload:
                raise ValueError(
                    "Repeated task submission contains different data"
                )
            return
        write_json(
            self._task_path(task),
            dict(schema=1, task=task, payload=canonical_payload),
        )

    def checkpoint_path(self, task: str) -> Path:
        """Return the algorithm checkpoint path for a declared task."""
        self._task_path(task)
        return safe_path(self.path, Path("checkpoints") / f"{task}.json")

    def complete(self) -> None:
        """Confirm all tasks exist and publish the completed task manifest."""
        if not self.decision or not self.decision.compute:
            raise PermissionError("Completion requires a computing lifecycle")
        for task in self.tasks:
            if self.read_task(task) is None:
                raise ValueError("Completion requires every frozen task")
        write_json(
            safe_path(self.path, "manifest.json"),
            dict(schema=1, tasks=self.tasks),
        )
        self._state("completed")

    def _check_complete(self) -> None:
        """Check that the completion manifest and all task files match."""
        manifest = read_json(safe_path(self.path, "manifest.json"))
        if (
            not isinstance(manifest, dict)
            or set(manifest) != {"schema", "tasks"}
            or manifest["schema"] != 1
            or manifest["tasks"] != self.tasks
        ):
            raise ValueError("Run manifest schema or task set differs")
        for task in self.tasks:
            if self.read_task(task) is None:
                raise ValueError("Committed task is missing")
