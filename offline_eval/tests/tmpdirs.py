"""Workspace-local temporary directories.

The system temp directory is not writable for child processes in this sandbox,
and the package tree itself has a restrictive ACL for plain Python processes.
The workspace root is writable, so use ``<workspace>/_offline_eval_tmp`` there.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path

_CANDIDATES = (
    Path(__file__).resolve().parent / "_tmp",
    Path(__file__).resolve().parents[3] / "_offline_eval_tmp",
)

_ROOT: Path | None = None


def _root() -> Path:
    global _ROOT
    if _ROOT is not None:
        return _ROOT
    last_error: OSError | None = None
    for candidate in _CANDIDATES:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / "_probe"
            probe.write_text("", encoding="utf-8")
            probe.unlink()
            _ROOT = candidate
            return candidate
        except OSError as exc:  # pragma: no cover - environment dependent
            last_error = exc
    raise RuntimeError(f"no writable temp directory: {last_error}") from last_error


def make_tmpdir(prefix: str = "case_") -> Path:
    root = _root()
    for _ in range(100):
        candidate = root / f"{prefix}{uuid.uuid4().hex[:12]}"
        try:
            candidate.mkdir()  # mode 0o700 (tempfile's choice) is not writable here
            return candidate
        except FileExistsError:  # pragma: no cover - astronomically unlikely
            continue
    raise RuntimeError(f"could not create a temp directory under {root}")


def cleanup_tmpdir(path: str | Path) -> None:
    shutil.rmtree(path, ignore_errors=True)
