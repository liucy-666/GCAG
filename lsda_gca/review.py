"""Parallel visual requirement and structure review. SAM owns all localization.

No coordinates are requested, parsed or returned by the VLM. Question and
structure transport failures remain explicit and do not trigger mask fallbacks.
"""
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from pathlib import Path

from .io_utils import write_json, image_sha256

REVIEW_CACHE_VERSION = "reviewer-v6-rubric"
STRUCTURE_ID = "__structure__"
_ANSWERS = ("yes", "no", "uncertain")
_MAX_CALLS = 3
_LATENCY_TAIL = 5
# The structure call is the slow one (measured 163.7 s under the
# relstmt-v1 prompt); the question wave must not cut it off at the transport
# deadline.  ``timeout_s`` defaults to the evaluator's configured timeout.
_DEFAULT_TIMEOUT_S = 600


def _is_timeout(error):
    """True when an exception is a timeout rather than a malformed response."""
    if isinstance(error, TimeoutError):
        return True
    text = "%s: %s" % (type(error).__name__, error)
    return "timed out" in text.lower() or "timeout" in text.lower()


def _factory_timeout(client_factory):
    """Evaluator-configured request timeout, read from the client if exposed."""
    try:
        client = client_factory() if callable(client_factory) else client_factory
        value = getattr(client, "timeout", None)
        return int(value) if value else _DEFAULT_TIMEOUT_S
    except Exception:  # noqa: BLE001 - a missing client must not break setup
        return _DEFAULT_TIMEOUT_S


def _read_json(path, accept):
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(payload, dict) and accept(payload):
        return payload
    return None




def cache_key(image_sha, slot, model):
    material = "|".join([image_sha, slot, model, REVIEW_CACHE_VERSION])
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _model_of(client):
    for attr in ("model", "model_name"):
        value = getattr(client, attr, None)
        if value:
            return str(value)
    return "unknown"


def _parse_answer(rec):
    if not isinstance(rec, dict):
        raise ValueError("answer response must be a JSON object")
    answer = rec.get("answer")
    if not isinstance(answer, str) or answer.strip().lower() not in _ANSWERS:
        raise ValueError("answer must be yes|no|uncertain, got %r" % (answer,))
    evidence = rec.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("evidence must be a non-empty string")
    return answer.strip().lower(), evidence.strip()


def _parse_structure(rec, entity_ids):
    if not isinstance(rec, dict):
        raise ValueError("structure response must be a JSON object")
    structure_ok = rec.get("structure_ok")
    if type(structure_ok) is not bool:
        raise ValueError("structure_ok must be a boolean")
    evidence = rec.get("evidence")
    evidence = evidence.strip() if isinstance(evidence, str) else ""
    return structure_ok, evidence


def _question_prompt(scene, question):
    entities = [{"id": e.get("id"), "name": e.get("name"),
                 "placement": e.get("placement")} for e in scene["entities"]]
    payload = {"question": {k: v for k, v in question.items()
                            if k not in ("expected", "segment_ids")},
               "entities": entities,
               "relations": scene.get("relations", [])}
    return ("Judge ONE requirement about the image. The image is synthetic: "
            "entities are never labelled, so identify an entity by its "
            "characteristic appearance (shape, colour, material, pattern, "
            "components) and answer from visible evidence.\n"
            "Rules: answer \"yes\" when the required visual property is "
            "visible and consistent with the requirement; answer \"no\" when "
            "the object is visible but the property clearly contradicts the "
            "requirement, or the object is clearly absent; answer \"uncertain\" "
            "only when the object is too small, occluded or blurry to judge. "
            "Do NOT require a label, inscription, brand or provenance proof to "
            "accept an entity - consistency of appearance is sufficient, and "
            "generic cultural knowledge may be used to interpret the "
            "requirement.\n"
            "Return strict JSON {\"answer\":\"yes|no|uncertain\", "
            "\"evidence\":\"<=12 words\"}.\n"
            + json.dumps(payload, ensure_ascii=False))


def _structure_prompt(scene):
    payload = {'entities': scene['entities'], 'relations': scene.get('relations', [])}
    return ('Assess the whole scene structure: required entity count, layout and relationships. '
            'Return strict JSON {"structure_ok":true,"evidence":"one short observation"}. '
            'Do not return coordinates or bounding boxes.\n' + json.dumps(payload, ensure_ascii=False))


def _latency_sample(records):
    """Slowest and fastest few attempts, enough to see the endpoint's tail."""
    ordered = sorted(records, key=lambda r: (r["ms"], r["id"]))
    if len(ordered) <= 2 * _LATENCY_TAIL:
        return ordered
    return ordered[:_LATENCY_TAIL] + ordered[-_LATENCY_TAIL:]


class ParallelReviewer:
    """One VLM call per question, issued concurrently with the structure call."""

    def __init__(self, client_factory, *, max_workers=17,
                 timeout_s=None, structure_timeout_s=None, cache_root=None):
        self.client_factory = client_factory
        self.max_workers = int(max_workers)
        override = os.environ.get("GENLSDA_REVIEW_TIMEOUT_S")
        if timeout_s is None:
            timeout_s = int(override) if override else _factory_timeout(client_factory)
        self.timeout_s = max(1, int(timeout_s))
        structure_override = os.environ.get("GENLSDA_REVIEW_STRUCTURE_TIMEOUT_S")
        if structure_timeout_s is None:
            structure_timeout_s = (int(structure_override) if structure_override
                                   else max(self.timeout_s * 2, _DEFAULT_TIMEOUT_S))
        self.structure_timeout_s = max(1, int(structure_timeout_s))
        self.cache_root = Path(cache_root) if cache_root else None
        self._thread_local = threading.local()
        self._lock = threading.Lock()

    # -- clients -----------------------------------------------------------
    def _client(self):
        client = getattr(self._thread_local, "client", None)
        if client is None:
            factory = self.client_factory
            client = factory() if callable(factory) else factory
            if client is None:
                raise RuntimeError("client_factory returned no client")
            self._thread_local.client = client
        return client

    def _cache_dir(self):
        root = self.cache_root
        if root is None:
            override = os.environ.get("GENLSDA_REVIEW_CACHE")
            root = Path(override) if override else Path("_review_cache")
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        return root

    def _model(self):
        return _model_of(self._client())

    # -- cache + one slot --------------------------------------------------
    def _slot(self, image_sha, slot, accept, prompt):
        client = self._client()
        identity = self._model() + '|' + str(getattr(client, 'url', ''))
        prompt_slot = slot + '|' + hashlib.sha256(prompt.encode('utf-8')).hexdigest()
        path = self._cache_dir() / (cache_key(image_sha, prompt_slot, identity) + ".json")
        return _read_json(path, accept), path

    def _question_slot(self, scene, artifact, question, image_sha):
        qid = question["id"]
        prompt = _question_prompt(scene, question)
        cached, path = self._slot(image_sha, qid,
                                  lambda p: p.get("answer") in _ANSWERS
                                  and isinstance(p.get("evidence"), str), prompt)
        if cached is not None:
            return cached, "hit", {}
        last = ""
        provenance = {}
        for _ in range(_MAX_CALLS):
            try:
                rec, provenance = self._request(artifact, prompt)
                answer, evidence = _parse_answer(rec)
                payload = {"answer": answer, "evidence": evidence}
                write_json(path, payload)
                return payload, "miss", provenance
            except Exception as exc:  # noqa: BLE001 - per-question degradation
                last = "%s: %s" % (type(exc).__name__, exc)
        return {"answer": "uncertain", "evidence": ""}, "miss", {
            "failure": last or "unknown review failure", **provenance}

    def _structure_slot(self, scene, artifact, image_sha):
        entity_ids = [e["id"] for e in scene["entities"]]
        prompt = _structure_prompt(scene)
        cached, path = self._slot(
            image_sha, STRUCTURE_ID,
            lambda p: type(p.get("structure_ok")) is bool, prompt)
        if cached is not None:
            return cached, "hit", {}
        last = ""
        timed_out = False
        provenance = {}
        for _ in range(_MAX_CALLS):
            try:
                rec, provenance = self._request(artifact, prompt)
                structure_ok, evidence = _parse_structure(rec, entity_ids)
                payload = {"structure_ok": structure_ok, "evidence": evidence}
                write_json(path, payload)
                return payload, "miss", provenance
            except Exception as exc:  # noqa: BLE001 - recorded degradation
                last = "%s: %s" % (type(exc).__name__, exc)
                timed_out = timed_out or _is_timeout(exc)
        if timed_out:
            # Structure timeouts are recorded independently of SAM localization.
            return {"structure_ok": False, "evidence": "",
                    "timeout": True}, "miss", {
                "failure": last or "structure request timed out",
                "failure_reason": last or "structure request timed out",
                "timeout": True, **provenance}
        return {"structure_ok": False, "evidence": ""}, "miss", {
            "failure": last or "unknown review failure", **provenance}

    def _request(self, artifact, prompt):
        rec, provenance = self._client().request(prompt, [artifact["image_path"]])
        if not isinstance(rec, dict):
            raise ValueError("review response must be a JSON object")
        return rec, provenance or {}

    # -- call --------------------------------------------------------------
    def __call__(self, scene, artifact):
        image_sha = image_sha256(artifact)
        start = time.monotonic()
        counts = {"hits": 0, "misses": 0}
        failures = {}
        latencies = []
        env = {}
        tasks = [(question["id"], "question", question)
                 for question in scene["questions"]]
        tasks.append((STRUCTURE_ID, "structure", None))
        workers = max(1, min(self.max_workers, 50, len(tasks)))
        executor = ThreadPoolExecutor(max_workers=workers,
                                      thread_name_prefix="review")
        futures = {}
        try:
            for ident, kind, question in tasks:
                futures[executor.submit(self._timed_slot, kind, scene, artifact,
                                        question, image_sha, latencies)] = (ident, kind)
            question_futures = [future for future, (ident, _kind) in futures.items()
                                if ident != STRUCTURE_ID]
            structure_future = next(future for future, (ident, _kind)
                                    in futures.items() if ident == STRUCTURE_ID)
            # Questions keep the transport deadline; the structure
            # request gets its own, longer one (163.7 s observed against GLM).
            done, pending = wait(question_futures, timeout=self.timeout_s)
            results = {}
            for future in done:
                ident, kind = futures[future]
                try:
                    results[ident] = future.result()
                except Exception as exc:  # noqa: BLE001 - defensive
                    results[ident] = (self._failed(kind), "miss",
                                      {"failure": "%s: %s" % (type(exc).__name__, exc)})
            for future in pending:
                future.cancel()
                ident, kind = futures[future]
                results[ident] = (
                    self._failed(kind), "miss",
                    {"failure": "timeout after %ss" % self.timeout_s,
                     "timeout": True})

            structure_started = time.monotonic()
            remaining = max(0.0, self.structure_timeout_s
                            - (structure_started - start))
            s_done, s_pending = wait([structure_future], timeout=remaining)
            structure_secs = round(time.monotonic() - structure_started, 3)
            if s_pending:
                structure_future.cancel()
                reason = ("structure timeout after %ss"
                          % self.structure_timeout_s)
                structure_payload, structure_state, structure_provenance = (
                    {"structure_ok": False, "evidence": "",
                     "timeout": True}, "miss",
                    {"failure": reason, "failure_reason": reason,
                     "timeout": True, "secs": structure_secs})
            else:
                try:
                    (structure_payload, structure_state,
                     structure_provenance) = structure_future.result()
                except Exception as exc:  # noqa: BLE001 - defensive
                    structure_payload = self._failed("structure")
                    structure_state = "miss"
                    structure_provenance = {
                        "failure": "%s: %s" % (type(exc).__name__, exc),
                        "timeout": _is_timeout(exc)}
                structure_secs = round(float(
                    structure_provenance.get("secs") or structure_secs), 3)
            # One extra attempt after a timeout: the slow call is a tail event,
            # so a single retry usually recovers the structure judgment.
            if (structure_provenance.get("timeout")
                    or structure_payload.get("timeout")):
                retry_started = time.monotonic()
                (structure_payload, structure_state,
                 structure_provenance) = self._structure_slot(
                     scene, artifact, image_sha)
                retry_secs = round(time.monotonic() - retry_started, 3)
                structure_provenance = dict(structure_provenance or {})
                structure_provenance.setdefault("secs", retry_secs)
                structure_secs = round(structure_secs + retry_secs, 3)
            results[STRUCTURE_ID] = (structure_payload, structure_state,
                                     structure_provenance)
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

        answers, evidence = {}, {}
        structure_ok = False
        structure_state = "miss"
        structure_secs = 0.0
        structure_timeout = False
        per_question_secs = {}
        for question in sorted(scene["questions"], key=lambda q: q["id"]):
            payload, state, provenance = results[question["id"]]
            counts["hits" if state == "hit" else "misses"] += 1
            answers[question["id"]] = payload["answer"]
            evidence[question["id"]] = payload["evidence"]
            if provenance.get("secs") is not None:
                per_question_secs[question["id"]] = provenance["secs"]
            failure = (provenance or {}).get("failure")
            if failure:
                failures[question["id"]] = failure
            env.update({key: value for key, value in (provenance or {}).items()
                        if key in ("model", "returned_model", "endpoint",
                                   "usage", "temperature")})
        payload, structure_state, provenance = results[STRUCTURE_ID]
        counts["hits" if structure_state == "hit" else "misses"] += 1
        structure_ok = bool(payload.get("structure_ok"))
        structure_timeout = bool((provenance or {}).get("timeout")
                                 or payload.get("timeout"))
        evidence[STRUCTURE_ID] = payload.get("evidence", "")
        structure_secs = round(float((provenance or {}).get("secs") or 0.0), 3)
        failure = (provenance or {}).get("failure")
        if failure:
            failures[STRUCTURE_ID] = failure
        env.update({key: value for key, value in (provenance or {}).items()
                    if key in ("model", "returned_model", "endpoint",
                               "usage", "temperature")})
        n_timeouts = sum(1 for reason in failures.values()
                         if "timeout" in str(reason).lower())
        wall_ms = int((time.monotonic() - start) * 1000)
        provenance = {
            "mode": "parallel", "workers": workers,
            "model": env.get("model", "unknown"),
            "returned_model": env.get("returned_model"),
            "endpoint": env.get("endpoint"), "usage": env.get("usage", {}),
            "temperature": env.get("temperature", 0),
            "wall_ms": wall_ms, "secs": round(wall_ms / 1000.0, 3),
            "timeout_s": self.timeout_s,
            "structure_timeout_s": self.structure_timeout_s,
            "structure_secs": structure_secs,
            "structure_timeout": structure_timeout,
            "n_timeouts": n_timeouts,
            "per_question_secs": per_question_secs,
            "per_question_latency_ms": _latency_sample(latencies),
            "failures": failures,
            "cache": dict(counts),
            "structure": {"ok": structure_ok, "state": structure_state},
            "review_version": REVIEW_CACHE_VERSION,
            "cache_root": str(self._cache_dir()),
        }
        return {"answers": answers, "structure_ok": structure_ok,
                "evidence": evidence,
                "provenance": provenance}

    def _timed_slot(self, kind, scene, artifact, question, image_sha, latencies):
        started = time.monotonic()
        elapsed = 0.0
        try:
            if kind == "structure":
                payload, state, provenance = self._structure_slot(
                    scene, artifact, image_sha)
            else:
                payload, state, provenance = self._question_slot(
                    scene, artifact, question, image_sha)
        finally:
            elapsed = round((time.monotonic() - started) * 1000.0, 1)
            with self._lock:
                latencies.append({"id": question["id"] if question else STRUCTURE_ID,
                                  "ms": elapsed})
        provenance = dict(provenance or {})
        provenance["secs"] = round(elapsed / 1000.0, 3)
        if provenance.get("failure"):
            provenance.setdefault("failure_reason", provenance["failure"])
        return payload, state, provenance

    @staticmethod
    def _failed(kind):
        if kind == "structure":
            return {"structure_ok": False, "evidence": ""}
        return {"answer": "uncertain", "evidence": ""}


class VLMReviewer:
    def __init__(self, client): self.client = client

    def __call__(self, scene, artifact):
        questions = [{k:v for k,v in q.items() if k not in ('expected','segment_ids')} for q in scene['questions']]
        prompt = ('Evaluate only visible evidence. Answer every question yes/no/uncertain. '
                  'Also assess required entity count, layout, and spatial relationships. '
                  'Return JSON {"answers": {"question_id":"yes|no|uncertain"}, '
                  '"structure_ok":true, "evidence": {"question_id":"observation"}}. '
                  'Do not return coordinates or bounding boxes; SAM provides localization. Do not infer absent details from cultural familiarity.\n'+json.dumps(
                      {'entities':scene['entities'],'relations':scene.get('relations',[]),'questions':questions},ensure_ascii=False))
        last = None
        for attempt in range(3):
            hint = ('' if last is None else
                    '\nYour previous reply was rejected: '+str(last)+
                    ' Return a non-empty "evidence" string for EVERY question id, and a boolean "structure_ok".')
            rec, provenance = self.client.request(prompt+hint,[artifact['image_path']])
            try:
                if not isinstance(rec, dict): raise ValueError('Reviewer must return a JSON object')
                answers = rec.get('answers')
                if (not isinstance(answers, dict) or set(answers) != {q['id'] for q in scene['questions']}
                        or any(a not in ('yes', 'no', 'uncertain') for a in answers.values())):
                    raise ValueError('Complete valid answers required')
                if type(rec.get('structure_ok')) is not bool: raise ValueError('Missing structure assessment')
                evidence = rec.get('evidence',{})
                if set(evidence) != {q['id'] for q in scene['questions']} or any(
                        not isinstance(v,str) or not v.strip() for v in evidence.values()):
                    raise ValueError('Visible evidence required for every answer')
                return {'answers': rec['answers'], 'structure_ok': rec['structure_ok'],
                        'evidence': evidence, 'provenance': provenance}
            except ValueError as exc:
                last = exc
        raise last
