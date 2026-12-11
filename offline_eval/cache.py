"""Judge cache: one JSON file per observation slot, shared across methods.

Cache key (plan §4.4 / Appendix B, k=1 deviation D15)::

    sha256( image_bytes_sha256 | checklist_sha256
            | observer_config_sha256 | display_condition | item_id )

There is deliberately no repeat index and no arm/method component: identical
images are judged once and the result is shared by every arm that uses the
image, while any change to the checklist, observer configuration, display
normalization or item id automatically invalidates the entry.

Layout (``<judge_dir>`` is the ``--out`` of ``python -m offline_eval judge``)::

    judge/
      entries/<cache_key>.json     # one slot entry, atomic write, resumable
      images/<idx>.json            # per-image summary (arm/variant bookkeeping)
      judge_config.json            # frozen config + checklist sha + counts
      manifest_used.jsonl          # manifest rows actually considered
      missing.jsonl                # execution-missing slots (separate report)

The cache is safe under concurrent workers: entries have unique keys, each is
written atomically and a resumed run simply skips existing keys.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from .jsonio import iter_json_files, read_json, write_json_atomic

ENTRIES_DIRNAME = "entries"
IMAGES_DIRNAME = "images"
MISSING_FILENAME = "missing.jsonl"
CONFIG_FILENAME = "judge_config.json"
MANIFEST_FILENAME = "manifest_used.jsonl"


def make_cache_key(
    image_sha256: str,
    checklist_sha256: str,
    observer_config_sha256: str,
    display_condition: str,
    item_id: str,
) -> str:
    """Deterministic cache key exactly as frozen in plan Appendix B."""
    # ``|`` is not valid inside any of the components, so the concatenation is
    # unambiguous; the final sha256 keeps filenames safe on Windows.
    payload = "|".join(
        [
            str(image_sha256),
            str(checklist_sha256),
            str(observer_config_sha256),
            str(display_condition),
            str(item_id),
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def cache_key_version_prefix(version: str) -> str:
    """Informational only; the version is already part of the config sha."""
    return str(version)


class JudgeCache:
    """File-backed cache of judge entries."""

    def __init__(self, judge_dir: str | Path, *, create: bool = True) -> None:
        self.root = Path(judge_dir)
        self.entries_dir = self.root / ENTRIES_DIRNAME
        self.images_dir = self.root / IMAGES_DIRNAME
        if create:
            self.entries_dir.mkdir(parents=True, exist_ok=True)
            self.images_dir.mkdir(parents=True, exist_ok=True)
        self._memory: dict[str, dict[str, Any]] | None = None

    # -- single entries ----------------------------------------------------
    def path_for(self, key: str) -> Path:
        return self.entries_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.path_for(key)
        if not path.exists():
            return None
        try:
            payload = read_json(path)
        except (OSError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def has(self, key: str) -> bool:
        return self.path_for(key).exists()

    def put(self, entry: Mapping[str, Any]) -> Path:
        key = str(entry.get("key") or "")
        if not key:
            raise ValueError("cache entry has no key")
        return write_json_atomic(self.path_for(key), dict(entry), indent=None)

    # -- bulk --------------------------------------------------------------
    def load_all(self) -> dict[str, dict[str, Any]]:
        """Load every entry into memory (used by filter/aggregate/report)."""
        if self._memory is not None:
            return self._memory
        entries: dict[str, dict[str, Any]] = {}
        for path in iter_json_files(self.entries_dir):
            try:
                payload = read_json(path)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and payload.get("key"):
                entries[str(payload["key"])] = payload
        self._memory = entries
        return entries

    def invalidate_memory(self) -> None:
        self._memory = None

    def iter_entries(self) -> Iterator[dict[str, Any]]:
        yield from self.load_all().values()

    def count(self) -> int:
        return len(list(iter_json_files(self.entries_dir)))

    # -- image summaries ---------------------------------------------------
    def image_path(self, image_sha256: str) -> Path:
        return self.images_dir / f"{str(image_sha256)[:32]}.json"

    def put_image_summary(self, image_sha256: str, payload: Mapping[str, Any]) -> Path:
        data = dict(payload)
        data.setdefault("image_sha256", str(image_sha256))
        return write_json_atomic(self.image_path(image_sha256), data)

    def iter_image_summaries(self) -> Iterator[dict[str, Any]]:
        for path in iter_json_files(self.images_dir):
            try:
                payload = read_json(path)
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict):
                yield payload


def locate_entries(judge_dir: str | Path) -> Path:
    """Accept a judge dir, an ``entries/`` dir, or a plain dir of JSON files."""
    path = Path(judge_dir)
    if (path / ENTRIES_DIRNAME).is_dir():
        return path / ENTRIES_DIRNAME
    if path.name == ENTRIES_DIRNAME and path.is_dir():
        return path
    return path


def load_entries_any(judge_dir: str | Path) -> dict[str, dict[str, Any]]:
    """Load judge entries from a judge dir or a directory of entry JSON files."""
    entries_dir = locate_entries(judge_dir)
    entries: dict[str, dict[str, Any]] = {}
    for path in iter_json_files(entries_dir):
        try:
            payload = read_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            key = str(payload.get("key") or path.stem)
            payload.setdefault("key", key)
            entries[key] = payload
    return entries


def entries_by_image_item(entries: Mapping[str, Mapping[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Index cache entries by ``(image_sha256, item_id)`` for scoring."""
    index: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in entries.values():
        image_sha = str(entry.get("image_sha") or "")
        item_id = str(entry.get("item_id") or "")
        if image_sha and item_id:
            index[(image_sha, item_id)] = dict(entry)
    return index
