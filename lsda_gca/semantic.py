"""Pretrained embedding execution, with no hashing/LSA or LLM-text fallback."""
import numpy as np

from .compress import CompressionInfeasible, VectorCompressor


class SemanticCompressionRejected(ValueError):
    """Expected infeasible shortening; model/loading failures must propagate."""


class TransformerEmbedder:
    """MiniLM-compatible masked-mean pooling, as in the model's official card.

    Model loading failures are errors. No lexical fallback may masquerade as
    pretrained semantic compression. The instance caches embeddings on CPU.
    """
    name = 'pretrained_transformer'

    def __init__(self, model='sentence-transformers/all-MiniLM-L6-v2', *,
                 revision=None, local_files_only=True, max_length=256):
        import torch
        from transformers import AutoModel, AutoTokenizer
        if type(max_length) is not int or max_length < 8:
            raise ValueError('Embedding max_length must be an integer >= 8')
        self.tokenizer = AutoTokenizer.from_pretrained(
            model, revision=revision, local_files_only=local_files_only)
        self.model = AutoModel.from_pretrained(
            model, revision=revision, local_files_only=local_files_only).to('cpu').eval()
        self.max_length = max_length
        self.cache = {}
        self.provenance = {'name': self.name, 'model': str(model),
                           'revision': revision,
                           'resolved_revision': getattr(self.model.config, '_commit_hash', None),
                           'pooling': 'attention_masked_mean_l2', 'device': 'cpu',
                           'max_length': max_length, 'local_files_only': local_files_only}

    def encode(self, texts):
        import torch
        texts = list(texts)
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        for start in range(0, len(missing), 32):
            batch_text = missing[start:start + 32]
            batch = self.tokenizer(batch_text, padding=True, truncation=True,
                                   max_length=self.max_length, return_tensors='pt')
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
                mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
                vectors = torch.nn.functional.normalize(pooled, dim=-1).cpu().numpy()
            if not np.isfinite(vectors).all():
                raise ValueError('Non-finite pretrained embeddings')
            self.cache.update(zip(batch_text, vectors.astype(np.float64)))
        if not texts:
            return np.empty((0, self.model.config.hidden_size), dtype=np.float64)
        return np.stack([self.cache[t] for t in texts])


class SemanticEditor:
    """LLM picks entry and retention; embeddings pick admissible phrase deletions."""
    def __init__(self, *, model='sentence-transformers/all-MiniLM-L6-v2',
                 revision=None, local_files_only=True, max_length=256, compressor=None):
        self.settings = dict(model=model, revision=revision, local_files_only=local_files_only,
                             max_length=max_length)
        # Lazy: no failed/action-free scene loads a second neural model.
        self.compressor = compressor

    def __call__(self, scene, state, action):
        if action.get('kind') != 'compress':
            raise ValueError('Semantic editor accepts compress actions only')
        if self.compressor is None:
            self.compressor = VectorCompressor(embedder=TransformerEmbedder(**self.settings))
        segments = {s['id']: s for s in scene['segments']}
        seg = segments[action['segment_id']]
        owner = seg['entity_id']
        targets = set(action['target_entity_ids'])
        group = next(g for g in scene['groups'] if g['id'] == action['group_id'])
        current = state['values'].get(seg['id'], seg['text'])
        siblings, target_text = [], []
        for s in scene['segments']:
            if s['id'] not in state['active']:
                continue
            body = state['values'].get(s['id'], s['text'])
            if s['entity_id'] in targets:
                target_text.append(body)
            elif s['entity_id'] != owner and s['entity_id'] in group['members']:
                siblings.append(body)
        try:
            result = self.compressor.compress(
                current,
                siblings=siblings, min_keep=action['min_keep'],
                focus_texts=target_text + [action['question']])
        except CompressionInfeasible as exc:
            raise SemanticCompressionRejected('semantic_compression_infeasible: ' + str(exc)) from exc
        return {**action, 'text': result.text,
                'provenance': {**result.provenance, 'engine': 'embedding-extractive-unprotected-v1'}}
