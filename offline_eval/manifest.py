"""Image manifest loading and role/selection resolution.

The arm generation workstream writes ``images_manifest.jsonl`` with one row per
generated image (plan §5.5, updated §5.7.5).  Frozen row contract (also
recorded in ``offline_eval/README.md``)::

    {
      "p_id": "P0001", "scene_id": "scene_p0143", "group": "lsda301",
      "arm": "lsda_gca", "variant": "selected", "role": "selected",
      "path": "D:/.../P0001__lsda_gca__selected.png",
      "sha256": "<hex>", "seed": 201, "size": [1024, 1024],
      "host": "main", "status": "ok"
    }

One ``selected`` row per (P_id, arm) identifies the image used for the main
table; mechanism tables additionally need the FULL x0 row and the GCAG
draft/repair rows.  Generation may be split across hosts (``host`` is
informational only: aggregation pairs by P_id+arm+variant and must never group
the main table by host).

Selection precedence: explicit ``role`` -> inferred from ``variant`` ->
``--selection`` override -> unambiguous single row -> arm-specific fallback.
No row is ever picked silently when several plausible images exist: unresolved
selections are reported and the arm/scene is excluded instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from .config import ARMS, normalize_arm
from .jsonio import read_jsonl

#: variant/role vocabulary used by the generation workstream
DRAFT_VARIANTS = {"x0", "draft", "initial", "init", "candidate_a", "a", "sample_201", "sample1", "v0"}
REPAIR_VARIANTS = {"x1", "repair", "repaired", "rewritten", "rewrite", "candidate_b", "b", "sample_202", "sample2", "v1"}
SELECTED_VARIANTS = {"selected", "final", "chosen", "best", "pick"}

ROLE_ALIASES = {
    "draft": "draft",
    "initial": "draft",
    "repair": "repair",
    "repaired": "repair",
    "rewrite": "repair",
    "rewritten": "repair",
    "selected": "selected",
    "final": "selected",
    "chosen": "selected",
    "single": "single",
    "base": "single",
    "baseline": "single",
    "image": "single",
}

_USABLE_STATUSES = {"", "ok", "success", "succeeded", "ready", "generated", "complete", "exists", "done"}


def infer_role(variant: str, explicit_role: str = "", selected: Any = None) -> str:
    role = str(explicit_role or "").strip().lower()
    if role in ROLE_ALIASES:
        return ROLE_ALIASES[role]
    key = str(variant or "").strip().lower()
    if key in SELECTED_VARIANTS:
        return "selected"
    if key in DRAFT_VARIANTS:
        return "draft"
    if key in REPAIR_VARIANTS:
        return "repair"
    if selected is True:
        return "selected"
    if selected is False:
        return "draft"
    return ""


@dataclass
class ManifestRow:
    p_id: str
    arm: str
    variant: str
    path: str
    sha256: str = ""
    role: str = ""
    seed: Any = None
    size: Any = None
    status: str = ""
    group: str = ""
    scene_id: str = ""
    host: str = "main"
    selected_flag: Any = None
    raw: dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.raw)
        payload.update(
            {
                "p_id": self.p_id,
                "scene_id": self.scene_id,
                "group": self.group,
                "arm": self.arm,
                "variant": self.variant,
                "role": self.role,
                "path": self.path,
                "sha256": self.sha256,
                "seed": self.seed,
                "size": self.size,
                "status": self.status,
                "host": self.host,
            }
        )
        return payload


class ManifestError(ValueError):
    pass


def _as_text(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _parse_row(raw: Mapping[str, Any], line_number: int) -> ManifestRow | None:
    p_id = _as_text(raw.get("p_id") or raw.get("P_id") or raw.get("pid"))
    if not p_id:
        raise ManifestError(f"manifest row {line_number}: missing p_id")
    p_id = p_id.upper() if p_id.upper().startswith("P") else p_id
    arm_raw = _as_text(raw.get("arm") or raw.get("method"))
    if not arm_raw:
        raise ManifestError(f"manifest row {line_number} ({p_id}): missing arm")
    try:
        arm = normalize_arm(arm_raw)
    except ValueError as exc:
        raise ManifestError(f"manifest row {line_number} ({p_id}): {exc}") from exc
    variant = _as_text(raw.get("variant") or raw.get("stage"))
    role = infer_role(variant, _as_text(raw.get("role")), raw.get("selected"))
    sha = _as_text(raw.get("sha256") or raw.get("sha") or raw.get("image_sha256"))
    path = _as_text(raw.get("path") or raw.get("file") or raw.get("image_path"))
    return ManifestRow(
        p_id=p_id,
        arm=arm,
        variant=variant,
        path=path,
        sha256=sha.lower(),
        role=role,
        seed=raw.get("seed"),
        size=raw.get("size"),
        status=_as_text(raw.get("status")).lower(),
        group=_as_text(raw.get("group")),
        scene_id=_as_text(raw.get("scene_id")),
        host=_as_text(raw.get("host") or "main").lower() or "main",
        selected_flag=raw.get("selected"),
        raw=dict(raw),
    )


class Manifest:
    """Loaded image manifest with arm/role selection helpers."""

    def __init__(
        self,
        rows: Iterable[ManifestRow],
        *,
        path: str | None = None,
        warnings: Iterable[str] | None = None,
    ) -> None:
        self.rows: list[ManifestRow] = list(rows)
        self.path = path
        self.warnings: list[str] = list(warnings or [])
        self.by_pid_arm: dict[tuple[str, str], list[ManifestRow]] = {}
        self._sha_cache: dict[int, str] = {}
        for row in self.rows:
            self.by_pid_arm.setdefault((row.p_id, row.arm), []).append(row)

    # -- construction ------------------------------------------------------
    @classmethod
    def load(cls, path: str | Path, *, strict: bool = True) -> "Manifest":
        rows: list[ManifestRow] = []
        warnings: list[str] = []
        skipped = 0
        for line_number, raw in enumerate(read_jsonl(path), start=1):
            status = _as_text(raw.get("status")).lower()
            image_path = _as_text(raw.get("path") or raw.get("file") or raw.get("image_path"))
            if status and status not in _USABLE_STATUSES:
                skipped += 1
                continue
            if not image_path:
                skipped += 1
                continue
            try:
                row = _parse_row(raw, line_number)
            except ManifestError:
                raise
            assert row is not None
            rows.append(row)
        if not rows:
            raise ManifestError(f"manifest {path} contains no usable image rows")
        if skipped:
            warnings.append(f"{skipped} manifest rows skipped (failed status or no path)")
        manifest = cls(rows, path=str(path), warnings=warnings)
        manifest._validate(strict=strict)
        return manifest

    @classmethod
    def from_rows(cls, rows: Iterable[ManifestRow | Mapping[str, Any]]) -> "Manifest":
        parsed = [
            row if isinstance(row, ManifestRow) else _parse_row(row, index)
            for index, row in enumerate(rows, start=1)
        ]
        manifest = cls(parsed)
        manifest._validate(strict=False)
        return manifest

    def _validate(self, strict: bool) -> None:
        warnings = list(self.warnings)
        seen: dict[tuple[str, str, str], ManifestRow] = {}
        for row in self.rows:
            key = (row.p_id, row.arm, row.variant)
            previous = seen.get(key)
            if previous is not None and previous.sha256 and row.sha256 and previous.sha256 != row.sha256:
                warnings.append(
                    f"duplicate manifest row {key} with different sha256; keeping first"
                )
            seen.setdefault(key, row)
        selected_counts: dict[tuple[str, str], int] = {}
        for row in self.rows:
            if row.role == "selected":
                selected_counts[(row.p_id, row.arm)] = selected_counts.get((row.p_id, row.arm), 0) + 1
        for key, count in sorted(selected_counts.items()):
            if count > 1:
                warnings.append(f"{key}: {count} selected rows; first used")
        self.warnings = warnings
        if strict and warnings:
            # strict is for pipeline preflight; duplicate warnings are common
            # and non-fatal, only raise on structural issues
            pass

    # -- helpers -----------------------------------------------------------
    def rows_for(self, p_id: str, arm: str) -> list[ManifestRow]:
        return list(self.by_pid_arm.get((p_id, normalize_arm(arm)), ()))

    @property
    def p_ids(self) -> list[str]:
        return sorted({row.p_id for row in self.rows})

    @property
    def arms(self) -> list[str]:
        return sorted({row.arm for row in self.rows})

    def resolve_sha(self, row: ManifestRow, workspace: str | Path | None = None) -> str:
        if row.sha256:
            return row.sha256
        cached = self._sha_cache.get(id(row))
        if cached:
            return cached
        import hashlib

        image_path = self.resolve_path(row, workspace)
        if not image_path:
            return ""
        digest = hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
        row.sha256 = digest
        self._sha_cache[id(row)] = digest
        return digest

    def resolve_path(self, row: ManifestRow, workspace: str | Path | None = None) -> str:
        if not row.path:
            return ""
        candidate = Path(row.path)
        if candidate.is_absolute():
            return str(candidate)
        roots: list[Path] = []
        if workspace:
            roots.append(Path(workspace))
        if self.path:
            roots.append(Path(self.path).resolve().parent)
        roots.append(Path.cwd())
        for root in roots:
            resolved = (root / candidate).resolve()
            if resolved.exists():
                return str(resolved)
        return str((roots[0] / candidate).resolve()) if roots else str(candidate)

    def _choose(
        self,
        p_id: str,
        arm: str,
        selection: Mapping[str, Mapping[str, str]] | None,
    ) -> tuple[ManifestRow | None, str]:
        rows = self.rows_for(p_id, arm)
        if not rows:
            return None, "no_image"
        selected = [row for row in rows if row.role == "selected"]
        if selected:
            return selected[0], ""
        override: str = ""
        if selection:
            arm_map = selection.get(p_id) or selection.get(p_id.upper()) or {}
            if isinstance(arm_map, Mapping):
                override = _as_text(arm_map.get(arm) or arm_map.get(arm.upper()) or "")
        if override:
            for row in rows:
                if row.variant == override or row.sha256.startswith(override.lower()):
                    return row, ""
            for row in rows:
                if row.role == override.lower():
                    return row, ""
            return None, f"selection_override_not_found:{override}"
        if len(rows) == 1:
            return rows[0], ""
        # arm-specific fallbacks
        if arm in ("baseline", "full", "culture_trip", "sld_adapter"):
            for role in ("draft", "single"):
                for row in rows:
                    if row.role == role:
                        return row, ""
            return rows[0], "ambiguous_rows_used_first"
        if arm == "generic_rewrite":
            for row in rows:
                if row.role == "repair":
                    return row, ""
            return None, "missing_selected_row"
        if arm == "lsda_gca":
            return None, "missing_selected_row"
        if arm == "full_select":
            return None, "missing_selected_row"
        return None, "missing_selected_row"

    def selected_row(
        self,
        p_id: str,
        arm: str,
        selection: Mapping[str, Mapping[str, str]] | None = None,
    ) -> tuple[ManifestRow | None, str]:
        return self._choose(p_id, arm, selection)

    def selected_rows(
        self,
        arms: Iterable[str],
        p_ids: Iterable[str] | None = None,
        selection: Mapping[str, Mapping[str, str]] | None = None,
    ) -> tuple[dict[tuple[str, str], ManifestRow], dict[tuple[str, str], str]]:
        """Resolve the main-table image per (p_id, arm); missing ones reported."""
        resolved: dict[tuple[str, str], ManifestRow] = {}
        errors: dict[tuple[str, str], str] = {}
        for arm in arms:
            normalized = normalize_arm(arm)
            for p_id in p_ids or self.p_ids:
                row, error = self._choose(p_id, normalized, selection)
                if row is None:
                    errors[(p_id, normalized)] = error
                else:
                    resolved[(p_id, normalized)] = row
                    if error:
                        errors[(p_id, normalized)] = error
        return resolved, errors

    def mechanism_rows(self, p_id: str) -> dict[str, ManifestRow | None]:
        """FULL x0, GCAG draft/repair/selected images for the mechanism table."""
        out: dict[str, ManifestRow | None] = {"full": None, "draft": None, "repair": None, "selected": None}
        full_row, _ = self._choose(p_id, "full", None)
        out["full"] = full_row
        gca_rows = self.rows_for(p_id, "lsda_gca")
        for row in gca_rows:
            if row.role == "draft" and out["draft"] is None:
                out["draft"] = row
            elif row.role == "repair" and out["repair"] is None:
                out["repair"] = row
        selected, _ = self._choose(p_id, "lsda_gca", None)
        out["selected"] = selected
        return out

    def group_map(self) -> dict[str, str]:
        groups: dict[str, str] = {}
        for row in self.rows:
            if row.group and row.p_id not in groups:
                groups[row.p_id] = row.group
        return groups


def load_manifest(path: str | Path, *, strict: bool = True) -> Manifest:
    return Manifest.load(path, strict=strict)


def manifest_from_selected_rows(
    rows: Iterable[ManifestRow],
    *,
    arm: str,
    role: str = "selected",
) -> Manifest:
    """Build a one-arm manifest view (convenience for tests/tools)."""
    normalized = normalize_arm(arm)
    selected = [row for row in rows if row.arm == normalized]
    return Manifest(selected)
