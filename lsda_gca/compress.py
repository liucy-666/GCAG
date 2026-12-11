"""Embedding-ranked extraction without identity, anchor or grammatical protection."""
from dataclasses import dataclass
import math
from typing import Protocol, Sequence

import numpy as np

from .text import TOKEN_RE, tokens, tidy, is_subsequence, multiset_retained


class CompressionInfeasible(Exception):
    def __init__(self, reason, detail=''):
        super().__init__(reason + (': ' + detail if detail else ''))
        self.reason, self.detail = reason, detail


class Embedder(Protocol):
    name: str
    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def retention_limits(text):
    """The highest six-decimal retention floor permitting a nonempty shortening."""
    n = len(tokens(text))
    return {'n_words': n, 'max_keep': math.floor((n - 1) / n * 1_000_000) / 1_000_000 if n > 1 else None}


def removal_budget(text, min_keep):
    if type(min_keep) not in (int, float) or not math.isfinite(min_keep) or not 0 < min_keep < 1:
        raise ValueError('Retention floor must be finite and in (0, 1)')
    n = len(tokens(text))
    if n < 2:
        raise CompressionInfeasible('text_too_short', str(n) + ' words')
    need = max(1, math.ceil(min_keep * n))
    budget = n - need
    if budget < 1:
        raise CompressionInfeasible('no_shortening_budget', 'budget=0')
    return n, need, budget


def shared_energy(units, siblings, directions=2):
    if siblings is None or len(siblings) < 3:
        return np.zeros(len(units))
    centered = siblings - siblings.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    rank = max(1, min(directions, len(siblings) - 1, len(vt), units.shape[1]))
    return ((units @ vt[:rank].T) ** 2).sum(axis=1)


def target_affinity(units, targets):
    return np.zeros(len(units)) if targets is None or not len(targets) else (units @ targets.T).max(axis=1)


@dataclass
class CompressResult:
    text: str
    provenance: dict


class VectorCompressor:
    """Every original word is removable; embeddings rank contiguous spans."""
    def __init__(self, embedder: Embedder):
        self.embedder = embedder

    def compress(self, text, *, siblings=(), min_keep=.7, focus_texts=()):
        n, need, budget = removal_budget(text, min_keep)
        words = list(TOKEN_RE.finditer(text))
        candidates = [(i, i + length) for length in range(1, budget + 1)
                      for i in range(n - length + 1)]
        phrases = [text[words[a].start():words[b - 1].end()] for a, b in candidates]
        embeds = np.asarray(self.embedder.encode(phrases))
        shared = np.asarray(self.embedder.encode(list(siblings))) if siblings else None
        focus = np.asarray(self.embedder.encode(list(focus_texts))) if focus_texts else None
        if embeds.ndim != 2 or len(embeds) != len(candidates) or not np.isfinite(embeds).all():
            raise ValueError('Invalid phrase embeddings')
        for other in (shared, focus):
            if other is not None and (other.ndim != 2 or other.shape[1] != embeds.shape[1]
                                      or not np.isfinite(other).all()):
                raise ValueError('Invalid context embeddings')
        shared_scores = shared_energy(embeds, shared)
        target_scores = target_affinity(embeds, focus)
        scores = shared_scores + target_scores
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), candidates[i][0], candidates[i][1]))
        removed, deleted = set(), []
        for i in order:
            a, b = candidates[i]
            positions = set(range(a, b))
            if positions & removed or len(positions) > budget - len(removed):
                continue
            removed.update(positions)
            deleted.append({'start': words[a].start(), 'end': words[b - 1].end(),
                'text': phrases[i], 'words': b - a, 'score': float(scores[i]),
                'shared_energy': float(shared_scores[i]), 'target_similarity': float(target_scores[i])})
            if len(removed) == budget:
                break
        pieces, end = [], 0
        for span in sorted(deleted, key=lambda d: d['start']):
            pieces.append(text[end:span['start']]); end = span['end']
        pieces.append(text[end:])
        result = tidy(''.join(pieces))
        if (not result or not is_subsequence(text, result) or len(tokens(result)) != need
                or multiset_retained(text, result) + 1e-12 < min_keep):
            raise CompressionInfeasible('invalid_extractive_result')
        return CompressResult(result, {
            'encoder': self.embedder.name, 'embedding': getattr(self.embedder, 'provenance', {'name': self.embedder.name}),
            'protection': 'none', 'scoring': 'shared_plus_target', 'min_keep': min_keep,
            'n_words': n, 'need': need, 'budget': budget, 'deleted': deleted,
            'retained': multiset_retained(text, result), 'n_candidates': len(candidates)})
