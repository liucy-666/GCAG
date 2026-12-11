"""Independence check: the offline evaluation package must not import the study code.

Protocol requirement D6: scoring, normalization, filtering and aggregation modules
must be independent of ``lsda_gca`` (the code under evaluation).  They may read
scene/checklist data through paths and JSON only.  This module enforces the rule
with a static AST scan; it is run by the test suite and can be used directly::

    python -m offline_eval.independence            # check this package
    python -m offline_eval.independence path/to/pkg # check another directory

Exit code 0 = clean, 1 = violations found.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path
from typing import Iterable, Sequence

FORBIDDEN_MODULE = "lsda_gca"
FORBIDDEN_PATTERN = re.compile(r"^\s*(?:from|import)\s+lsda_gca\b", re.MULTILINE)


def default_root() -> Path:
    """Return the ``offline_eval`` package directory."""
    return Path(__file__).resolve().parent


def _iter_python_files(root: Path) -> Iterable[Path]:
    if root.is_file() and root.suffix == ".py":
        yield root
        return
    for path in sorted(root.rglob("*.py")):
        parents = path.relative_to(root).parts[:-1]
        if {"__pycache__", ".venv", "build"}.intersection(parents):
            continue
        yield path


def _collect_import_violations(path: Path) -> list[dict[str, object]]:
    violations: list[dict[str, object]] = []
    try:
        source = path.read_text(encoding="utf-8-sig")
    except OSError as exc:  # pragma: no cover - unreadable files are reported
        return [{"file": str(path), "line": 0, "module": "", "reason": f"unreadable: {exc}"}]
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [
            {
                "file": str(path),
                "line": int(getattr(exc, "lineno", 0) or 0),
                "module": "",
                "reason": f"syntax error: {exc.msg}",
            }
        ]
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name or ""
                if name == FORBIDDEN_MODULE or name.startswith(FORBIDDEN_MODULE + "."):
                    violations.append(
                        {"file": str(path), "line": node.lineno, "module": name, "reason": "import"}
                    )
        elif isinstance(node, ast.ImportFrom):
            name = node.module or ""
            # ``node.level > 0`` are package-internal relative imports and cannot
            # reach lsda_gca through the module name alone.
            if node.level == 0 and (name == FORBIDDEN_MODULE or name.startswith(FORBIDDEN_MODULE + ".")):
                violations.append(
                    {"file": str(path), "line": node.lineno, "module": name, "reason": "import_from"}
                )
    # Catch dynamically executed imports and import strings the AST scan misses.
    for match in FORBIDDEN_PATTERN.finditer(source):
        line = source.count("\n", 0, match.start()) + 1
        module = match.group(0).strip()
        if not any(v["line"] == line for v in violations):
            violations.append(
                {"file": str(path), "line": line, "module": module, "reason": "text_pattern"}
            )
    return violations


def find_violations(root: str | Path | None = None) -> list[dict[str, object]]:
    """Return a list of forbidden-import violations under ``root``."""
    base = Path(root).resolve() if root is not None else default_root()
    violations: list[dict[str, object]] = []
    for path in _iter_python_files(base):
        violations.extend(_collect_import_violations(path))
    violations.sort(key=lambda item: (str(item["file"]), int(item.get("line") or 0)))
    return violations


def check(root: str | Path | None = None) -> list[str]:
    """Return human-readable violation lines (empty list when the package is clean)."""
    messages = []
    for violation in find_violations(root):
        messages.append(
            f"{violation['file']}:{violation['line']}: forbidden import of "
            f"{violation.get('module') or 'lsda_gca'} ({violation.get('reason')})"
        )
    return messages


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m offline_eval.independence",
        description="Check that offline_eval does not import lsda_gca (protocol D6).",
    )
    parser.add_argument("path", nargs="?", default=None, help="package/directory to scan (default: offline_eval)")
    options = parser.parse_args(argv)
    root = Path(options.path).resolve() if options.path else default_root()
    if not root.exists():
        print(f"error: path does not exist: {root}", file=sys.stderr)
        return 2
    violations = find_violations(root)
    n_files = sum(1 for _ in _iter_python_files(root))
    if violations:
        for message in check(root):
            print(message, file=sys.stderr)
        print(f"independence: FAIL ({len(violations)} violation(s) in {n_files} file(s))", file=sys.stderr)
        return 1
    print(f"independence: OK ({n_files} file(s) scanned; no {FORBIDDEN_MODULE} imports)")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
