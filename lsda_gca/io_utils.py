"""Shared content hashes and atomic JSON I/O for inference and evaluation."""
import hashlib
import json
import os
import time
import uuid
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    checksum = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def image_sha256(artifact):
    declared = artifact.get('image_sha256')
    if declared:
        return str(declared)
    path = artifact.get('image_path')
    if not path:
        raise ValueError('artifact has neither image_sha256 nor image_path')
    return file_hash(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    """Unique temporary file + atomic replacement; bounded Windows lock retries."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp.%d.%s' % (os.getpid(), uuid.uuid4().hex))
    try:
        temp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding='utf-8')
        for attempt in range(4):
            try:
                os.replace(temp, path)
                break
            except PermissionError:
                if attempt == 3:
                    raise
                time.sleep(.01 * (attempt + 1))
    finally:
        if temp.exists():
            try:
                temp.unlink()
            except OSError:
                pass
