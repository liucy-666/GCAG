"""Grounding-DINO prompts SAM; VLM coordinates are never consumed."""
import hashlib
import inspect
from pathlib import Path

import numpy as np

from .io_utils import file_hash, write_json
from .masks import _arbitrate


class SamSegmenter:
    """Lazy, local-first Grounded SAM. Detection boxes only prompt SAM internally."""
    def __init__(self, *, sam_model='facebook/sam-vit-base',
                 grounding_model='IDEA-Research/grounding-dino-tiny',
                 device='cpu', local_files_only=True, detection_threshold=.3,
                 text_threshold=.25, mask_threshold=.5):
        self.settings = dict(sam_model=sam_model, grounding_model=grounding_model,
                             device=device, local_files_only=local_files_only,
                             detection_threshold=detection_threshold,
                             text_threshold=text_threshold, mask_threshold=mask_threshold)
        self.loaded = False

    def _load(self):
        if self.loaded:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor
        cfg = self.settings
        opts = {'local_files_only': cfg['local_files_only']}
        self.det_processor = AutoProcessor.from_pretrained(cfg['grounding_model'], **opts)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(cfg['grounding_model'], **opts).to(cfg['device']).eval()
        self.sam_processor = SamProcessor.from_pretrained(cfg['sam_model'], **opts)
        self.sam = SamModel.from_pretrained(cfg['sam_model'], **opts).to(cfg['device']).eval()
        self.loaded = True

    def segment(self, image, entities):
        import torch
        from PIL import Image
        self._load()
        cfg = self.settings
        with Image.open(image) as im:
            rgb = im.convert('RGB')
        base = self.sam_processor(images=rgb, return_tensors='pt').to(cfg['device'])
        with torch.inference_mode():
            image_embeddings = self.sam.get_image_embeddings(base['pixel_values'])
        masks, details = {}, {}
        for entity in entities:
            eid = entity['id']
            query = entity.get('segmentation_query') or entity['name']
            inputs = self.det_processor(images=rgb, text=query.rstrip('.') + '.', return_tensors='pt').to(cfg['device'])
            with torch.inference_mode():
                outputs = self.detector(**inputs)
            process = self.det_processor.post_process_grounded_object_detection
            threshold_key = ('threshold' if 'threshold' in inspect.signature(process).parameters else 'box_threshold')
            result = process(outputs, inputs.input_ids, **{
                threshold_key: cfg['detection_threshold'], 'text_threshold': cfg['text_threshold'],
                'target_sizes': [(rgb.height, rgb.width)]})[0]
            scores = result['scores']
            if not len(scores):
                details[eid] = {'query': query, 'status': 'not_detected'}
                continue
            best = int(scores.argmax())
            box = result['boxes'][best].detach().cpu().tolist()
            prompt = self.sam_processor(images=rgb, input_boxes=[[box]], return_tensors='pt').to(cfg['device'])
            with torch.inference_mode():
                output = self.sam(image_embeddings=image_embeddings, input_boxes=prompt['input_boxes'], multimask_output=True)
            predicted = self.sam_processor.image_processor.post_process_masks(
                output.pred_masks.cpu(), prompt['original_sizes'].cpu(),
                prompt['reshaped_input_sizes'].cpu())[0][0]
            quality = output.iou_scores[0, 0].detach().cpu()
            index = int(quality.argmax())
            mask = predicted[index].numpy().astype(bool)
            valid = bool(mask.any()) and float(quality[index]) >= cfg['mask_threshold']
            details[eid] = {'query': query, 'status': 'segmented' if valid else 'sam_rejected',
                            'detection_score': float(scores[best]), 'sam_iou_score': float(quality[index])}
            if valid:
                masks[eid] = mask
        return masks, {'models': {**cfg,
                         'sam_revision': getattr(self.sam.config, '_commit_hash', None),
                         'grounding_revision': getattr(self.detector.config, '_commit_hash', None)},
                       'entities': details}


def segment_draft(scene, artifact, segmenter, out_dir):
    """Persist exclusive SAM masks once; attention and repair reuse these files."""
    from PIL import Image
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    image_sha = file_hash(artifact['image_path'])
    with Image.open(artifact['image_path']) as im:
        shape = (im.height, im.width)
    masks, provenance = segmenter.segment(artifact['image_path'], scene['entities'])
    known = {e['id'] for e in scene['entities']}
    if set(masks) - known:
        raise ValueError('SAM returned unknown entity ids')
    for eid, m in masks.items():
        a = np.asarray(m)
        if a.shape != shape or not np.isin(a, [0, 1]).all() or not a.any():
            raise ValueError('SAM must return nonempty binary source-size masks: ' + eid)
    records, overlap = {}, 0.
    if masks:
        order = [e['id'] for e in scene['entities'] if e['id'] in masks]
        exclusive, overlap = _arbitrate(masks, order)
        for eid, mask in zip(order, exclusive):
            if not mask.any():
                provenance.setdefault('entities', {}).setdefault(eid, {})['status'] = 'empty_after_arbitration'
                continue
            path = out / (hashlib.sha256(eid.encode()).hexdigest()[:20] + '.png')
            Image.fromarray(mask.astype('uint8') * 255).save(path)
            records[eid] = {'source': 'sam', 'path': str(path.resolve()), 'sha256': file_hash(path),
                            'image_sha256': image_sha, 'shape': list(shape)}
    record = {'source': 'sam', 'image_sha256': image_sha, 'entity_masks': records,
              'overlap_before_arbitration': overlap, 'provenance': provenance}
    write_json(out / 'segmentation.json', record)
    return records, record
