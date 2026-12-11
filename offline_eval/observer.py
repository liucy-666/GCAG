"""Offline observer (judge) client: GLM-5.3-flash, k=1 per slot, cached.

Protocol freeze (plan section 4, offline-vqa-spec section 5 with deviation D15):

* exactly ONE call per observation slot (k=1);
* temperature 0, fixed ``max_tokens``, one 1024-px PNG per image (display
  condition ``png1024``);
* cache key = sha256(image_bytes) | checklist_sha | observer_config_sha |
  display_condition | item_id, so identical images are shared across arms and
  any config change invalidates automatically;
* API keys only from ``--api-key-file`` or ``$GENLSDA_VLM_KEY``; they are
  rotated round-robin, never logged, and never stored in outputs;
* 429 rotates the key and retries, 5xx/timeouts get exponential backoff
  (<= ``MAX_RETRIES_5XX``), and a global rate limit caps calls/second;
* ``--mock`` produces deterministic, offline observer payloads (tests cost
  nothing) and ``--dry-run`` only plans/validates without any call or write.

Judge calls are moneyless in mock/dry-run mode.  All entry writes are atomic so
a long run is resumable and safe to parallelise with threads.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .cache import (
    CONFIG_FILENAME,
    MANIFEST_FILENAME,
    MISSING_FILENAME,
    JudgeCache,
    make_cache_key,
)
from .checklist import Checklist, ChecklistItem, load_checklist
from .config import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_BACKOFF_BASE,
    DEFAULT_BACKOFF_MAX,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_RATE_LIMIT_PER_SEC,
    DEFAULT_SEED,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_WORKERS,
    IMAGE_FORMAT,
    IMAGE_MAX_SIDE,
    K_PER_SLOT,
    MAX_RETRIES_5XX,
    MAX_TOKENS,
    OBSERVER_PROMPT_TEMPLATE,
    ObserverConfig,
)
from .jsonio import (
    append_jsonl,
    ensure_dir,
    read_jsonl,
    utc_now_iso,
    write_json_atomic,
    write_jsonl_atomic,
)
from .manifest import Manifest, ManifestRow, load_manifest
from .normalize import DIMENSION_TO_CATEGORY
from .score import NOT_SATISFIED, UNRESOLVED, classify_item

MOCK_PROFILES = ("mixed", "satisfied", "unresolved", "absent")


class ObserverError(RuntimeError):
    """Base error with a stable machine-readable ``code``."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(f"{code}: {message}")


class ObserverUnavailable(ObserverError):
    """The observer could not produce any judgement (retries exhausted)."""


# ---------------------------------------------------------------------------
# API keys (never logged, never persisted, never part of the cache key)
# ---------------------------------------------------------------------------
def mask_key(key: str) -> str:
    key = str(key or "")
    if len(key) <= 8:
        return "***"
    return f"{key[:4]}...{key[-4:]}"


def _split_keys(text: str) -> list[str]:
    return [part for part in re.split(r"[\s,;]+", str(text or "")) if part]


def load_api_keys(
    *,
    env_var: str = DEFAULT_API_KEY_ENV,
    key_file: str | Path | None = None,
    explicit: str | Sequence[str] | None = None,
) -> list[str]:
    """Load judge keys from an explicit value, a key file, or the environment.

    The file format is one key per line; blank lines and ``#`` comments are
    ignored.  Multiple keys may also be separated by commas/newlines.  Keys are
    de-duplicated in order and never echoed back in error messages.
    """
    values: list[str] = []
    if explicit:
        if isinstance(explicit, str):
            values.extend(_split_keys(explicit))
        else:
            for item in explicit:
                values.extend(_split_keys(str(item)))
    if not values and key_file:
        path = Path(key_file)
        if not path.exists():
            raise ObserverError("KEY_FILE_MISSING", f"API key file not found: {path}")
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            values.extend(_split_keys(line))
    if not values:
        import os

        values = _split_keys(os.environ.get(env_var, ""))
    seen: set[str] = set()
    keys: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            keys.append(value)
    if not keys:
        raise ObserverError(
            "NO_API_KEY",
            f"no judge API key: pass --api-key-file or set ${env_var}",
        )
    return keys


class KeyPool:
    """Thread-safe round-robin key rotation."""

    def __init__(self, keys: Sequence[str]) -> None:
        if not keys:
            raise ObserverError("NO_API_KEY", "key pool requires at least one key")
        self._keys = list(keys)
        self._lock = threading.Lock()
        self._index = 0

    def __len__(self) -> int:
        return len(self._keys)

    def next_key(self) -> str:
        with self._lock:
            key = self._keys[self._index % len(self._keys)]
            self._index += 1
            return key

    def rotate(self) -> None:
        with self._lock:
            self._index += 1

    def masked(self) -> list[str]:
        return [mask_key(key) for key in self._keys]


class RateLimiter:
    """Global cap of ``rate_per_sec`` calls per second (thread-safe)."""

    def __init__(
        self,
        rate_per_sec: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        rate = float(rate_per_sec or 0.0)
        self.interval = 1.0 / rate if rate > 0 else 0.0
        self._clock = clock
        self._sleep = sleep
        self._next_slot = 0.0
        self._lock = threading.Lock()

    def wait(self) -> float:
        if self.interval <= 0:
            return 0.0
        with self._lock:
            now = self._clock()
            scheduled = max(now, self._next_slot)
            self._next_slot = scheduled + self.interval
        delay = scheduled - self._clock()
        if delay > 0:
            self._sleep(delay)
            return delay
        return 0.0


# ---------------------------------------------------------------------------
# Prompt / request construction
# ---------------------------------------------------------------------------
def build_observation_questions(item: ChecklistItem) -> str:
    questions = [str(q).strip() for q in item.observation_questions if str(q).strip()]
    if not questions:
        dimension = item.dimension or "appearance"
        questions = [f"What is the visible {dimension} of the described instance?"]
    if len(questions) == 1:
        return questions[0]
    return "\n".join(f"{index}. {question}" for index, question in enumerate(questions, start=1))


def build_prompt(item: ChecklistItem) -> str:
    """Interpolate only the neutral locator and neutral observation questions."""
    return OBSERVER_PROMPT_TEMPLATE.replace(
        "{neutral_locator}", str(item.neutral_locator or "").strip()
    ).replace("{observation_questions}", build_observation_questions(item))


def build_request_payload(prompt: str, image_bytes: bytes, config: ObserverConfig) -> dict[str, Any]:
    encoded = base64.b64encode(image_bytes).decode("ascii")
    mime = "image/png" if config.image_format.lower() == "png" else f"image/{config.image_format}"
    return {
        "model": config.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "reasoning_effort": config.reasoning_effort,
        "stream": False,
    }


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_content(response_payload: Mapping[str, Any]) -> str:
    try:
        choice = response_payload["choices"][0]
        message = choice["message"]
        content = message.get("content")
    except (KeyError, IndexError, TypeError) as exc:  # pragma: no cover - defensive
        raise ObserverError("BAD_RESPONSE", "observer response has no choices[0].message.content") from exc
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    raise ObserverError("BAD_RESPONSE", "observer message content is not text")


def parse_observer_output(text: str) -> dict[str, Any] | None:
    """Best-effort extraction of the single JSON object from judge output."""
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None
    candidates = [raw]
    stripped = _FENCE_RE.sub("", raw).strip()
    if stripped and stripped != raw:
        candidates.append(stripped)
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, Mapping):
            return dict(parsed)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], Mapping):
            return dict(parsed[0])
    start = stripped.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escape = False
        for index in range(start, len(stripped)):
            char = stripped[index]
            if in_string:
                if escape:
                    escape = False
                elif char == "\\":
                    escape = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(stripped[start : index + 1])
                    except json.JSONDecodeError:
                        break
                    return dict(parsed) if isinstance(parsed, Mapping) else None
    return None


# ---------------------------------------------------------------------------
# Image preparation (display condition freeze: 1024 PNG)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PreparedImage:
    data: bytes
    sha256: str
    display_condition: str
    width: int | None = None
    height: int | None = None
    converted: bool = False
    source_format: str = ""


def prepare_image(source: str | Path | bytes, config: ObserverConfig) -> PreparedImage:
    """Read/re-encode one image deterministically for the frozen display condition.

    Generated images are already 1024 PNG, in which case the exact bytes are
    preserved (and hashed as-is).  Only oversized/non-PNG inputs are converted.
    """
    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
        source_name = "<bytes>"
    else:
        path = Path(source)
        if not path.exists():
            raise ObserverError("IMAGE_MISSING", f"image file not found: {path}")
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise ObserverError("IMAGE_UNREADABLE", f"cannot read image {path}: {exc}") from exc
        source_name = str(path)
    if not data:
        raise ObserverError("IMAGE_EMPTY", f"empty image: {source_name}")
    target_format = (config.image_format or IMAGE_FORMAT).lower()
    max_side = int(config.image_max_side or IMAGE_MAX_SIDE)
    raw_sha = hashlib.sha256(data).hexdigest()
    try:
        from PIL import Image  # type: ignore
    except Exception:  # pragma: no cover - PIL is expected but optional
        if target_format == "png":
            return PreparedImage(data, raw_sha, config.display_condition)
        raise ObserverError("PIL_MISSING", "an image conversion library is required for this format")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = (image.format or "").upper()
            width, height = image.size
            if (
                target_format == "png"
                and image_format == "PNG"
                and max(width, height) <= max_side
            ):
                return PreparedImage(
                    data,
                    raw_sha,
                    config.display_condition,
                    width=width,
                    height=height,
                    converted=False,
                    source_format=image_format,
                )
            converted = image.convert("RGB")
            if max(converted.size) > max_side:
                converted.thumbnail((max_side, max_side))
            buffer = io.BytesIO()
            converted.save(buffer, format="PNG")
            out = buffer.getvalue()
            return PreparedImage(
                out,
                hashlib.sha256(out).hexdigest(),
                config.display_condition,
                width=converted.size[0],
                height=converted.size[1],
                converted=True,
                source_format=image_format,
            )
    except ObserverError:
        raise
    except Exception as exc:
        raise ObserverError("IMAGE_UNREADABLE", f"cannot decode image {source_name}: {exc}") from exc


# ---------------------------------------------------------------------------
# Mock observer (deterministic, free, used by tests and pipeline smoke runs)
# ---------------------------------------------------------------------------
def _mock_digest(item: ChecklistItem, image_sha: str) -> int:
    blob = f"{item.item_id}|{image_sha or ''}".encode("utf-8")
    return int(hashlib.sha256(blob).hexdigest()[:12], 16)


def mock_observer_payload(
    item: ChecklistItem,
    image_sha: str = "",
    profile: str = "mixed",
) -> dict[str, Any]:
    """Deterministic plausible observer payload (no network, no cost)."""
    profile = (profile or "mixed").lower()
    if profile not in MOCK_PROFILES:
        raise ObserverError("BAD_MOCK_PROFILE", f"unknown mock profile {profile!r}")
    digest = _mock_digest(item, image_sha)
    state = "unique"
    visibility = "high"
    free_text = ""
    preferred_key = DIMENSION_TO_CATEGORY.get(str(item.dimension or "").lower(), "")
    facets: dict[str, list[str]] = {key: [] for key in ("colors", "materials", "patterns", "textures", "components")}
    variants = [str(v).strip() for v in item.accepted_visual_variants if str(v).strip()]

    if profile == "absent":
        state = "absent"
        visibility = "low"
    elif profile == "unresolved":
        state = "uncertain"
    elif profile == "satisfied":
        state = "unique"
    else:  # mixed
        roll = digest % 29
        if roll == 0:
            state = "absent"
            visibility = "low"
        elif roll in (1, 2):
            state = "uncertain"
        elif roll == 3:
            visibility = "low"
        elif roll == 4:
            free_text = ""
            state = "unique"
            visibility = "medium"
            facets = {key: [] for key in facets}

    if state == "unique" and visibility != "low":
        if item.kind == "cultural_feature":
            chosen: list[str] = []
            if variants:
                mode = str(item.variant_mode or "any_of").lower()
                if mode == "all_of" or profile == "satisfied":
                    chosen = list(variants)
                else:
                    chosen = [variants[digest % len(variants)]]
            if chosen:
                free_text = "; ".join(chosen)
                if preferred_key in facets:
                    facets[preferred_key].extend(chosen)
            elif item.visual_requirement:
                free_text = str(item.visual_requirement)
        elif item.kind == "presence":
            name = item.entity_id or "instance"
            free_text = f"{name} is visible"
            facets["components"].append(str(name))
        elif item.kind == "relation":
            participants = [str(p) for p in (item.participants if hasattr(item, "participants") else []) if str(p)]
            free_text = " and ".join(participants) + (" present" if participants else "")
            facets["components"].extend(participants[:2])
    observation = {**facets, "free_text": free_text}
    return {
        "instance_state": state,
        "instance_description": f"mock instance ({item.entity_id or item.item_id})",
        "observation": observation,
        "evidence": "mock evidence",
        "visibility": visibility,
    }


def mock_observer_output(item: ChecklistItem, image_sha: str = "", profile: str = "mixed") -> str:
    return json.dumps(mock_observer_payload(item, image_sha, profile), ensure_ascii=False)


# ---------------------------------------------------------------------------
# Judge client
# ---------------------------------------------------------------------------
def _http_post(
    endpoint: str,
    payload: Mapping[str, Any],
    key: str,
    timeout: float,
    opener: Callable[..., Any] | None,
) -> tuple[int, bytes]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {key}",
        },
        method="POST",
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(request, timeout=timeout) as response:
            return int(getattr(response, "status", 200) or 200), response.read()
    except urllib.error.HTTPError as exc:  # HTTP status errors still carry a body
        try:
            payload_bytes = exc.read()
        except Exception:
            payload_bytes = b""
        return int(exc.code), payload_bytes


class Judge:
    """One-call-per-slot observer with atomic caching and deterministic mock."""

    def __init__(
        self,
        config: ObserverConfig,
        cache: JudgeCache,
        *,
        keys: Sequence[str] | None = None,
        mock: bool = False,
        mock_profile: str = "mixed",
        rate_limit: float = DEFAULT_RATE_LIMIT_PER_SEC,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_max: float = DEFAULT_BACKOFF_MAX,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        opener: Callable[..., Any] | None = None,
        seed: int = DEFAULT_SEED,
        retry_missing: bool = True,
        cache_only: bool = False,
    ) -> None:
        self.config = config
        self.retry_missing = bool(retry_missing)
        self.cache_only = bool(cache_only)
        self.cache = cache
        self.mock = bool(mock)
        self.mock_profile = mock_profile
        self.timeout = float(timeout)
        self.max_attempts = max(1, int(max_attempts))
        self.backoff_base = float(backoff_base)
        self.backoff_max = float(backoff_max)
        self._sleep = sleep
        self._opener = opener
        self._rng = random.Random(seed)
        self._rng_lock = threading.Lock()
        self.key_pool = KeyPool(list(keys)) if (keys and not mock) else None
        if not mock and not self.cache_only and self.key_pool is None:
            raise ObserverError(
                "NO_API_KEY", "judge requires keys unless mock=True or cache_only=True"
            )
        self.rate_limiter = RateLimiter(rate_limit, clock=clock, sleep=sleep)
        self._memory: dict[str, dict[str, Any]] = {}
        self._memory_lock = threading.Lock()
        self.n_calls = 0
        self.n_cache_hits = 0
        self._stats_lock = threading.Lock()

    # -- cache -------------------------------------------------------------
    def _lookup(self, key: str) -> dict[str, Any] | None:
        with self._memory_lock:
            cached = self._memory.get(key)
        if cached is not None:
            return dict(cached)
        entry = self.cache.get(key)
        if entry is not None:
            with self._memory_lock:
                self._memory.setdefault(key, entry)
        return entry

    def _store(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._memory_lock:
            self._memory[entry["key"]] = entry
        try:
            self.cache.put(entry)
        except OSError:  # pragma: no cover - disk issues should not kill a run
            pass
        return entry

    # -- backoff -----------------------------------------------------------
    def _backoff_delay(self, attempt: int) -> float:
        base = self.backoff_base * (2 ** max(0, attempt - 1))
        with self._rng_lock:
            jitter = 0.5 + 0.5 * self._rng.random()
        return min(self.backoff_max, base * jitter)

    def _stats_incr(self, *, call: bool = False, hit: bool = False) -> None:
        with self._stats_lock:
            if call:
                self.n_calls += 1
            if hit:
                self.n_cache_hits += 1

    # -- API ---------------------------------------------------------------
    def _call_api(self, prompt: str, image_bytes: bytes) -> tuple[str, str, int]:
        assert self.key_pool is not None
        payload = build_request_payload(prompt, image_bytes, self.config)
        attempts = 0
        server_retries = 0
        auth_failures = 0
        last_error = ""
        while attempts < self.max_attempts:
            self.rate_limiter.wait()
            key = self.key_pool.next_key()
            attempts += 1
            self._stats_incr(call=True)
            try:
                status, body = _http_post(self.config.endpoint, payload, key, self.timeout, self._opener)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                status, body, last_error = None, b"", f"network error: {type(exc).__name__}"
            if status == 200:
                try:
                    response_payload = json.loads(body.decode("utf-8"))
                    raw = extract_content(response_payload)
                    model_returned = str(response_payload.get("model") or self.config.model)
                    return raw, model_returned, attempts
                except (json.JSONDecodeError, UnicodeDecodeError, ObserverError) as exc:
                    last_error = f"bad response body: {type(exc).__name__}"
                    self._sleep(self._backoff_delay(attempts))
                    continue
            snippet = body[:200].decode("utf-8", "replace") if body else ""
            if status == 429:
                # rate limited: rotate key and retry (counts against attempt cap)
                self.key_pool.rotate()
                self._sleep(self._backoff_delay(attempts))
                last_error = "http 429 (rate limited)"
                continue
            if status in (401, 403):
                self.key_pool.rotate()
                auth_failures += 1
                last_error = f"http {status} (auth rejected)"
                if auth_failures >= 2 * len(self.key_pool):
                    raise ObserverUnavailable("AUTH_FAILED", "all judge API keys were rejected")
                self._sleep(min(2.0, self._backoff_delay(attempts)))
                continue
            if status is None or status >= 500:
                server_retries += 1
                if server_retries > MAX_RETRIES_5XX:
                    raise ObserverUnavailable(
                        "SERVER_ERROR",
                        f"observer HTTP {status} after {server_retries - 1} retries: {snippet}",
                    )
                self._sleep(self._backoff_delay(server_retries))
                last_error = f"http {status}"
                continue
            raise ObserverUnavailable(
                "CLIENT_ERROR",
                f"observer returned HTTP {status}: {snippet}",
            )
        raise ObserverUnavailable("RETRY_EXHAUSTED", f"no judgement after {attempts} attempts: {last_error}")

    # -- slot --------------------------------------------------------------
    def judge_slot(
        self,
        *,
        p_id: str,
        scene_id: str,
        arm: str,
        item: ChecklistItem,
        prepared: PreparedImage,
        checklist_sha: str,
        retry_missing: bool | None = None,
    ) -> dict[str, Any]:
        """Judge exactly one observation slot (one call, cached)."""
        key = make_cache_key(
            prepared.sha256,
            checklist_sha,
            self.config.sha(),
            self.config.display_condition,
            item.item_id,
        )
        retry = self.retry_missing if retry_missing is None else bool(retry_missing)
        cached = self._lookup(key)
        if self.cache_only:
            # Zero-cost validation of manifest+cache: a hit is returned like a
            # normal cached entry, a miss is reported but never stored and never
            # turned into an API call (cost control; also used for rehearsals).
            if cached is not None:
                self._stats_incr(hit=True)
                entry = dict(cached)
                entry["cached"] = True
                return entry
            prompt = build_prompt(item)
            prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            return {
                "key": key,
                "p_id": p_id,
                "item_id": item.item_id,
                "scene_id": scene_id,
                "arm": arm,
                "image_sha": prepared.sha256,
                "display_condition": self.config.display_condition,
                "observer_config_sha": self.config.sha(),
                "checklist_sha": checklist_sha,
                "prompt_sha256": prompt_sha,
                "raw": "",
                "parsed": None,
                "status": "missing",
                "model_returned": "",
                "ts": utc_now_iso(),
                "attempts": 0,
                "mock": self.mock,
                "error_code": "CACHE_ONLY_MISS",
                "error": "cache-only mode: no cached entry for this slot (no API call made)",
                "eval": None,
                "cached": False,
            }
        if cached is not None and not (retry and cached.get("status") == "missing"):
            self._stats_incr(hit=True)
            entry = dict(cached)
            entry["cached"] = True
            return entry

        prompt = build_prompt(item)
        prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        raw = ""
        model_returned = ""
        attempts = 0
        status = "missing"
        parsed: dict[str, Any] | None = None
        eval_payload: dict[str, Any] | None = None
        error_code = ""
        error = ""
        if self.mock:
            raw = mock_observer_output(item, prepared.sha256, self.mock_profile)
            model_returned = "mock"
            parsed = parse_observer_output(raw)
            attempts = 0
            status = "ok"
        else:
            try:
                raw, model_returned, attempts = self._call_api(prompt, prepared.data)
            except ObserverError as exc:
                status = "missing"
                error_code = exc.code
                error = str(exc)
            if not error_code:
                parsed = parse_observer_output(raw)
                if parsed is None:
                    status = "unresolved"
                    error_code = "BAD_OUTPUT"
                    error = "observer output was not valid JSON"
                else:
                    status = "ok"
        if parsed is not None:
            eval_result = classify_item(item, parsed)
            eval_payload = eval_result.to_dict()
        entry = {
            "key": key,
            "p_id": p_id,
            "item_id": item.item_id,
            "scene_id": scene_id,
            "arm": arm,
            "image_sha": prepared.sha256,
            "display_condition": self.config.display_condition,
            "observer_config_sha": self.config.sha(),
            "checklist_sha": checklist_sha,
            "prompt_sha256": prompt_sha,
            "raw": raw,
            "parsed": parsed,
            "status": status,
            "model_returned": model_returned,
            "ts": utc_now_iso(),
            "attempts": attempts,
            "mock": self.mock,
            "error_code": error_code,
            "error": error,
            "eval": eval_payload,
        }
        entry["cached"] = False
        stored = self._store(entry)
        return dict(stored)


# ---------------------------------------------------------------------------
# Run orchestration (judge CLI backend)
# ---------------------------------------------------------------------------
@dataclass
class JudgeRunSummary:
    out_dir: str
    mock: bool
    dry_run: bool
    n_rows: int = 0
    n_images: int = 0
    n_slots: int = 0
    n_unique_slots: int = 0
    n_calls: int = 0
    n_cache_hits: int = 0
    n_cache_only_misses: int = 0
    n_ok: int = 0
    n_unresolved: int = 0
    n_missing: int = 0
    n_skipped: int = 0
    n_image_errors: int = 0
    n_selection_errors: int = 0
    arms: list[str] = field(default_factory=list)
    p_ids: list[str] = field(default_factory=list)
    observer_config_sha: str = ""
    checklist_sha: str = ""
    started_at: str = ""
    finished_at: str = ""
    duration_s: float = 0.0
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "out_dir": self.out_dir,
            "mock": self.mock,
            "dry_run": self.dry_run,
            "n_rows": self.n_rows,
            "n_images": self.n_images,
            "n_slots": self.n_slots,
            "n_unique_slots": self.n_unique_slots,
            "n_calls": self.n_calls,
            "n_cache_hits": self.n_cache_hits,
            "n_cache_only_misses": self.n_cache_only_misses,
            "n_ok": self.n_ok,
            "n_unresolved": self.n_unresolved,
            "n_missing": self.n_missing,
            "n_skipped": self.n_skipped,
            "n_image_errors": self.n_image_errors,
            "n_selection_errors": self.n_selection_errors,
            "arms": self.arms,
            "p_ids": self.p_ids,
            "observer_config_sha": self.observer_config_sha,
            "checklist_sha": self.checklist_sha,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "duration_s": self.duration_s,
            "errors": self.errors[:40],
        }


def _scene_items(checklist: Checklist, p_id: str) -> tuple[ChecklistItem, ...]:
    try:
        items = checklist.items_for_scene(p_id)
    except KeyError:
        return ()
    return tuple(items)


def _unique_key(prepared: PreparedImage, checklist_sha: str, config: ObserverConfig, item_id: str) -> str:
    return make_cache_key(
        prepared.sha256,
        checklist_sha,
        config.sha(),
        config.display_condition,
        item_id,
    )


def _judge_task(
    judge: Judge,
    row: ManifestRow,
    item: ChecklistItem,
    prepared: PreparedImage,
    checklist_sha: str,
) -> dict[str, Any]:
    return judge.judge_slot(
        p_id=row.p_id,
        scene_id=row.scene_id,
        arm=row.arm,
        item=item,
        prepared=prepared,
        checklist_sha=checklist_sha,
    )


def _run_tasks(
    tasks: Sequence[tuple[ManifestRow, ChecklistItem, PreparedImage]],
    judge: Judge,
    workers: int,
    checklist_sha: str,
) -> list[dict[str, Any]]:
    """Judge tasks in order; result[i] always corresponds to tasks[i]."""
    results: list[dict[str, Any]] = [
        {"status": "missing", "error_code": "NOT_RUN", "error": "task not executed", "cached": False}
        for _ in tasks
    ]
    if not tasks:
        return results
    if workers <= 1:
        for index, (row, item, prepared) in enumerate(tasks):
            results[index] = _judge_task(judge, row, item, prepared, checklist_sha)
        return results
    with ThreadPoolExecutor(max_workers=int(workers)) as pool:
        futures = {
            pool.submit(_judge_task, judge, row, item, prepared, checklist_sha): index
            for index, (row, item, prepared) in enumerate(tasks)
        }
        for future in as_completed(futures):
            index = futures[future]
            try:
                results[index] = future.result()
            except Exception as exc:  # pragma: no cover - defensive
                results[index] = {
                    "status": "missing",
                    "error_code": "TASK_ERROR",
                    "error": f"{type(exc).__name__}: {exc}",
                    "cached": False,
                }
    return results


def run_judge(
    manifest: str | Path | Manifest,
    checklist: str | Path | Checklist,
    out_dir: str | Path,
    *,
    config: ObserverConfig | None = None,
    api_key_file: str | Path | None = None,
    api_keys: Sequence[str] | None = None,
    mock: bool = False,
    mock_profile: str = "mixed",
    dry_run: bool = False,
    workers: int = DEFAULT_WORKERS,
    repeats: int = 1,
    rate_limit: float = DEFAULT_RATE_LIMIT_PER_SEC,
    arms: Sequence[str] | None = None,
    p_ids: Sequence[str] | None = None,
    limit: int | None = None,
    skip_absent_downstream: bool = True,
    retry_missing: bool = True,
    include_mechanism: bool = False,
    cache_only: bool = False,
    cache_dir: str | Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Judge every checklist slot for the selected image of each arm.

    Returns a JSON-serialisable summary and writes ``judge_config.json``,
    ``manifest_used.jsonl``, ``missing.jsonl`` and ``skipped.jsonl`` under
    ``out_dir`` (plus ``entries/`` and ``images/`` when not dry-run).
    """
    if int(repeats) != K_PER_SLOT:
        raise ObserverError("BAD_REPEATS", f"repeats must be 1 (k=1, D15); got {repeats}")
    observer_config = config or ObserverConfig()
    out_path = Path(out_dir)
    ensure_dir(out_path)
    manifest_obj = manifest if isinstance(manifest, Manifest) else load_manifest(manifest)
    checklist_obj = checklist if isinstance(checklist, Checklist) else load_checklist(checklist)
    # The judge cache key must pin the checklist *file* (raw bytes sha256, the
    # same value published in the ``.sha256`` sidecar) whenever we loaded it
    # from disk; the canonical-items sha is only a fallback for in-memory
    # payloads (tests / synthetic checklists).
    checklist_sha = checklist_obj.source_sha256 or checklist_obj.items_sha256
    cache_root = Path(cache_dir) if cache_dir else out_path
    cache = JudgeCache(cache_root, create=not dry_run)

    selected: dict[tuple[str, str], ManifestRow] = {}
    selection_errors: dict[tuple[str, str], str] = {}
    requested_arms = [str(arm) for arm in (arms or manifest_obj.arms)]
    requested_pids = [str(p).upper() for p in (p_ids or manifest_obj.p_ids)]
    selected, selection_errors = manifest_obj.selected_rows(requested_arms, requested_pids)
    if limit is not None:
        keep = set(requested_pids[: int(limit)])
        selected = {key: row for key, row in selected.items() if key[0] in keep}
        selection_errors = {key: err for key, err in selection_errors.items() if key[0] in keep}

    # (p_id, arm) pairs with no manifest row at all are arms that were never
    # run for that scene (e.g. the SLD adapter's 120-scene subset, or an arm
    # whose images are still in flight), not execution-missing slots.  They
    # are reported in skipped.jsonl as ``arm_not_run_no_image`` instead of
    # permanent missing.jsonl records (HF-20261113-11).
    not_run_pairs: list[tuple[str, str]] = []
    if selection_errors:
        _remaining_errors: dict[tuple[str, str], str] = {}
        for _pair, _error in selection_errors.items():
            if _error == "no_image":
                not_run_pairs.append(_pair)
            else:
                _remaining_errors[_pair] = _error
        selection_errors = _remaining_errors

    # Optional mechanism images (§4.3): GCAG draft + repair for repair-generated
    # scenes, so aggregate.py can compute raw repair gain and selection gain.
    mechanism_rows: list[ManifestRow] = []
    if include_mechanism:
        seen_mechanism: set[tuple[str, str, str]] = set()
        for p_id in requested_pids:
            if limit is not None and p_id not in set(requested_pids[: int(limit)]):
                continue
            try:
                mech = manifest_obj.mechanism_rows(p_id)
            except (KeyError, AttributeError):
                continue
            for label in ("draft", "repair"):
                row = mech.get(label)
                if row is None:
                    continue
                key = (row.p_id, row.arm, str(row.sha256 or row.variant or label))
                if key in seen_mechanism:
                    continue
                seen_mechanism.add(key)
                mechanism_rows.append(
                    replace(row, role=row.role or label, selected_flag=False)
                )

    # Main-table images are always recorded with the canonical "selected" role,
    # regardless of the variant role the manifest row came with.
    for row in selected.values():
        row.role = "selected"
        row.selected_flag = True
    summary = JudgeRunSummary(
        out_dir=str(out_path),
        mock=bool(mock),
        dry_run=bool(dry_run),
        arms=sorted({row.arm for row in selected.values()}),
        p_ids=sorted({row.p_id for row in selected.values()}),
        observer_config_sha=observer_config.sha(),
        checklist_sha=checklist_sha,
        started_at=utc_now_iso(),
        n_selection_errors=len(selection_errors),
    )
    for (p_id, arm), error in sorted(selection_errors.items()):
        summary.errors.append(f"{p_id}/{arm}: {error}")
    # Selection failures are execution-missing records too: report them in
    # missing.jsonl instead of silently dropping the (p_id, arm) pair.
    selection_missing: list[dict[str, Any]] = []
    for (p_id, arm), error in sorted(selection_errors.items()):
        code = str(error).split(":", 1)[0].strip() or "selection_error"
        selection_missing.append(
            {
                "p_id": p_id,
                "arm": arm,
                "scene_id": "",
                "item_id": "",
                "status": "missing",
                "error_code": code,
                "error": str(error),
            }
        )

    keys: list[str] | None = None
    if not mock and not cache_only:
        keys = list(api_keys) if api_keys else load_api_keys(key_file=api_key_file)
    judge = Judge(
        observer_config,
        cache,
        keys=keys,
        mock=mock,
        mock_profile=mock_profile,
        rate_limit=rate_limit,
        retry_missing=retry_missing,
        cache_only=cache_only,
    )

    # Prepare images, judge presence first, then skip explicitly-absent
    # downstream slots (recorded, never silently fabricated).
    prepared_rows: list[tuple[ManifestRow, PreparedImage]] = []
    image_errors: list[dict[str, Any]] = []
    image_summaries: dict[str, dict[str, Any]] = {}
    seen_images: set[str] = set()
    image_cache = cache
    if cache_only and not dry_run and Path(cache_root).resolve() != out_path.resolve():
        image_cache = JudgeCache(out_path, create=True)
    rows_to_prepare = [row for _, row in sorted(selected.items())] + list(mechanism_rows)
    for row in rows_to_prepare:
        p_id = row.p_id
        arm = row.arm
        image_path = manifest_obj.resolve_path(row)
        try:
            prepared = prepare_image(image_path or row.path, observer_config)
        except ObserverError as exc:
            image_errors.append(
                {
                    "p_id": p_id,
                    "arm": arm,
                    "path": image_path or row.path,
                    "error_code": exc.code,
                    "error": str(exc),
                }
            )
            continue
        row.sha256 = prepared.sha256
        row.size = row.size or [prepared.width, prepared.height]
        prepared_rows.append((row, prepared))
        if prepared.sha256 not in seen_images:
            seen_images.add(prepared.sha256)
            if not dry_run:
                image_cache.put_image_summary(
                    prepared.sha256,
                    {
                        "image_sha": prepared.sha256,
                        "display_condition": observer_config.display_condition,
                        "image_format": observer_config.image_format,
                        "image_max_side": observer_config.image_max_side,
                        "width": prepared.width,
                        "height": prepared.height,
                        "converted": prepared.converted,
                        "source_format": prepared.source_format,
                        "first_path": row.path,
                    },
                )
    summary.n_images = len(seen_images)
    summary.n_rows = len(rows_to_prepare)
    summary.n_image_errors = len(image_errors)

    items_by_row: dict[int, tuple[ChecklistItem, ...]] = {}
    row_items: list[tuple[ManifestRow, PreparedImage, tuple[ChecklistItem, ...]]] = []
    for row, prepared in prepared_rows:
        items = _scene_items(checklist_obj, row.p_id)
        if not items:
            summary.errors.append(f"{row.p_id}/{row.arm}: no checklist items for scene")
            continue
        row_items.append((row, prepared, items))
        summary.n_slots += len(items)

    # Phase 1: presence slots (needed for the skip policy).
    phase1_tasks: list[tuple[ManifestRow, ChecklistItem, PreparedImage]] = []
    phase2_tasks: list[tuple[ManifestRow, ChecklistItem, PreparedImage]] = []
    seen_keys: set[str] = set()
    for row, prepared, items in row_items:
        scene = checklist_obj.scene(row.p_id)
        for item in items:
            if item.kind == "presence":
                phase1_tasks.append((row, item, prepared))
    if dry_run:
        # plan without any call/write: phase 1 + all non-presence slots
        for row, prepared, items in row_items:
            for item in items:
                key = _unique_key(prepared, checklist_sha, observer_config, item.item_id)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
        summary.n_unique_slots = len(seen_keys)
        summary.finished_at = utc_now_iso()
        summary.n_missing = summary.n_image_errors
        plan = summary.to_dict()
        plan["selection_errors"] = [
            {"p_id": p_id, "arm": arm, "error": error}
            for (p_id, arm), error in sorted(selection_errors.items())
        ]
        plan["image_errors"] = image_errors
        plan["include_mechanism"] = bool(include_mechanism)
        write_json_atomic(out_path / "judge_plan.json", plan)
        write_jsonl_atomic(out_path / MISSING_FILENAME, list(image_errors) + list(selection_missing))
        write_jsonl_atomic(out_path / MANIFEST_FILENAME, [row.to_dict() for row, _ in prepared_rows])
        return plan

    if progress:
        progress(f"judge: phase 1 presence ({len(phase1_tasks)} slots)")
    phase1_unique: dict[str, tuple[ManifestRow, ChecklistItem, PreparedImage]] = {}
    for row, item, prepared in phase1_tasks:
        key = _unique_key(prepared, checklist_sha, observer_config, item.item_id)
        if key not in phase1_unique:
            phase1_unique[key] = (row, item, prepared)
    phase1_results = _run_tasks(list(phase1_unique.values()), judge, workers, checklist_sha)
    # Presence outcomes are keyed by (image_sha, presence item id): identical
    # image bytes are shared across arms, so the cache entry is shared too.
    presence_entries: dict[tuple[str, str], dict[str, Any]] = {}
    for index, (row, item, prepared) in enumerate(phase1_unique.values()):
        presence_entries[(prepared.sha256, item.item_id)] = phase1_results[index]

    skipped_records: list[dict[str, Any]] = []
    for _p_id, _arm in not_run_pairs:
        skipped_records.append(
            {
                "p_id": _p_id,
                "arm": _arm,
                "scene_id": "",
                "item_id": "",
                "reason": "arm_not_run_no_image",
            }
        )
    phase2_unique: dict[str, tuple[ManifestRow, ChecklistItem, PreparedImage]] = {}
    for row, prepared, items in row_items:
        scene = checklist_obj.scene(row.p_id)
        for item in items:
            if item.kind == "presence":
                continue
            if skip_absent_downstream:
                if item.kind == "cultural_feature":
                    presence_id = scene.presence_items.get(item.entity_id)
                    if presence_id and _presence_absent(presence_entries, prepared.sha256, presence_id):
                        skipped_records.append(
                            {
                                "p_id": row.p_id,
                                "arm": row.arm,
                                "scene_id": row.scene_id,
                                "item_id": item.item_id,
                                "reason": "presence_absent",
                                "presence_item_id": presence_id,
                                "image_sha": prepared.sha256,
                            }
                        )
                        continue
                elif item.kind == "relation":
                    absent_participant = ""
                    for participant in item.participants:
                        if _presence_absent(
                            presence_entries,
                            prepared.sha256,
                            scene.presence_items.get(participant),
                        ):
                            absent_participant = participant
                            break
                    if absent_participant:
                        skipped_records.append(
                            {
                                "p_id": row.p_id,
                                "arm": row.arm,
                                "scene_id": row.scene_id,
                                "item_id": item.item_id,
                                "reason": "participant_absent",
                                "participant_id": absent_participant,
                                "image_sha": prepared.sha256,
                            }
                        )
                        continue
            key = _unique_key(prepared, checklist_sha, observer_config, item.item_id)
            if key not in phase2_unique:
                phase2_unique[key] = (row, item, prepared)
    summary.n_skipped = len(skipped_records)

    if progress:
        progress(f"judge: phase 2 remaining slots ({len(phase2_unique)} unique)")
    phase2_results = _run_tasks(list(phase2_unique.values()), judge, workers, checklist_sha)

    all_results: list[dict[str, Any]] = list(phase1_results) + list(phase2_results)
    cached_count = sum(1 for entry in all_results if entry.get("cached"))
    summary.n_cache_hits = cached_count
    if cache_only:
        summary.n_cache_only_misses = sum(
            1 for entry in all_results if entry.get("error_code") == "CACHE_ONLY_MISS"
        )
        summary.n_calls = 0
    else:
        summary.n_calls = sum(1 for entry in all_results if not entry.get("cached"))
    for entry in all_results:
        status = str(entry.get("status") or "missing")
        if status == "ok":
            summary.n_ok += 1
        elif status == "unresolved":
            summary.n_unresolved += 1
        else:
            summary.n_missing += 1
    summary.n_unique_slots = len(phase1_unique) + len(phase2_unique)

    # Cache-only rehearsal: expose the returned cache hits through the judge
    # output directory so filter/aggregate/score can consume this output
    # without touching the production cache directory.
    if cache_only and not dry_run and Path(cache_root).resolve() != out_path.resolve():
        out_cache = JudgeCache(out_path, create=True)
        for entry in all_results:
            if entry.get("status") == "missing" or entry.get("error_code") == "CACHE_ONLY_MISS":
                continue
            key = entry.get("key")
            if key:
                out_cache.put(dict(entry))

    # Missing-slot log (judge missing + image missing keep separate reasons).
    missing_records: list[dict[str, Any]] = list(image_errors) + list(selection_missing)
    for entry, (row, item, prepared) in list(zip(phase1_results, phase1_unique.values())) + list(
        zip(phase2_results, phase2_unique.values())
    ):
        if entry.get("status") == "missing":
            missing_records.append(
                {
                    "p_id": row.p_id,
                    "arm": row.arm,
                    "scene_id": row.scene_id,
                    "item_id": item.item_id,
                    "image_sha": prepared.sha256,
                    "status": "missing",
                    "error_code": entry.get("error_code", ""),
                    "error": entry.get("error", ""),
                }
            )
    missing_records.sort(key=lambda record: (record.get("p_id", ""), record.get("arm", ""), record.get("item_id", "")))
    write_jsonl_atomic(out_path / MISSING_FILENAME, missing_records)
    write_jsonl_atomic(out_path / "skipped.jsonl", skipped_records)
    write_jsonl_atomic(out_path / MANIFEST_FILENAME, [row.to_dict() for row, _ in prepared_rows])

    summary.finished_at = utc_now_iso()
    try:
        from datetime import datetime

        started = datetime.fromisoformat(summary.started_at)
        finished = datetime.fromisoformat(summary.finished_at)
        summary.duration_s = round((finished - started).total_seconds(), 3)
    except ValueError:  # pragma: no cover - defensive
        summary.duration_s = 0.0
    config_payload = {
        "protocol": "gcag-offline-v1-k1",
        "model": observer_config.model,
        "endpoint": observer_config.endpoint,
        "temperature": observer_config.temperature,
        "max_tokens": observer_config.max_tokens,
        "reasoning_effort": observer_config.reasoning_effort,
        "prompt_version": observer_config.prompt_version,
        "display_condition": observer_config.display_condition,
        "image_format": observer_config.image_format,
        "image_max_side": observer_config.image_max_side,
        "k": observer_config.k,
        "cache_key_version": observer_config.cache_key_version,
        "observer_config_sha": observer_config.sha(),
        "checklist_sha256": checklist_obj.source_sha256,
        "checklist_items_sha256": checklist_obj.items_sha256,
        "mock": bool(mock),
        "mock_profile": mock_profile if mock else "",
        "skip_absent_downstream": bool(skip_absent_downstream),
        "include_mechanism": bool(include_mechanism),
        "cache_only": bool(cache_only),
        "cache_dir": str(cache_root),
        "workers": int(workers),
        "duration_s": summary.duration_s,
        "started_at": summary.started_at,
        "finished_at": summary.finished_at,
        "counts": {
            "slots": summary.n_slots,
            "unique_slots": summary.n_unique_slots,
            "calls": summary.n_calls,
            "cache_hits": summary.n_cache_hits,
            "ok": summary.n_ok,
            "unresolved": summary.n_unresolved,
            "missing": summary.n_missing,
            "skipped": summary.n_skipped,
            "cache_only_misses": summary.n_cache_only_misses,
        },
        "notes": [
            "k=1 per slot (deviation D15)",
            "one 1024-px PNG per image; identical images shared across arms",
            "keys are never stored in outputs",
        ],
    }
    write_json_atomic(out_path / CONFIG_FILENAME, config_payload)
    payload = summary.to_dict()
    payload["selection_errors"] = [
        {"p_id": p_id, "arm": arm, "error": error}
        for (p_id, arm), error in sorted(selection_errors.items())
    ]
    payload["image_errors"] = image_errors[:40]
    write_json_atomic(out_path / "judge_summary.json", payload)
    if progress:
        progress(f"judge: done (calls={summary.n_calls}, cached={summary.n_cache_hits}, missing={summary.n_missing})")
    return payload


def _presence_absent(
    presence_entries: Mapping[tuple[str, str], Mapping[str, Any]],
    image_sha: str,
    presence_item_id: str | None,
) -> bool:
    """True when the presence outcome for this image explicitly reports absence."""
    if not presence_item_id:
        return False
    entry = presence_entries.get((image_sha, presence_item_id)) or {}
    eval_payload = entry.get("eval") or {}
    return eval_payload.get("verdict") == NOT_SATISFIED and str(eval_payload.get("reason") or "") in (
        "explicit_absent",
        "instance_absent",
    )


def load_missing(judge_dir: str | Path) -> list[dict[str, Any]]:
    path = Path(judge_dir) / MISSING_FILENAME
    return read_jsonl(path) if path.exists() else []
