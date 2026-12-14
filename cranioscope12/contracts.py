"""Frozen task, geometry and artifact contracts for inference."""
import hashlib
import json
from pathlib import Path

BUNDLE_FORMAT = 'cranioscope12_whole_v1'
GEOMETRY = {'spacing_xyz_mm': [1.0, 1.0, 2.0], 'roi_zyx': [96, 256, 384]}
PROMPTS_PATH = Path(__file__).with_name('prompts.json')
TASKS = tuple(x['id'] for x in json.loads(PROMPTS_PATH.read_text(encoding='utf-8'))['diseases'])

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def verify_bundle(bundle):
    bundle = Path(bundle)
    info = json.loads((bundle / 'model.json').read_text(encoding='utf-8'))
    if info.get('format') != BUNDLE_FORMAT or info.get('tasks') != list(TASKS):
        raise ValueError('Incompatible bundle format or task order')
    if info.get('geometry') != GEOMETRY:
        raise ValueError('Incompatible image geometry')
    if sha256(bundle / 'weights.pt') != info.get('weights_sha256'):
        raise ValueError('Weight checksum mismatch')
    if sha256(PROMPTS_PATH) != info.get('prompts_sha256'):
        raise ValueError('Frozen prompt checksum mismatch')
    return info
