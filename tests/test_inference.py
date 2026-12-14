import importlib.util
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import nibabel as nib
import numpy as np
from cranioscope12.contracts import GEOMETRY, TASKS, verify_bundle
from cranioscope12.preprocess import model_grid, load_image

ROOT = Path(__file__).resolve().parents[1]

class InferenceTests(unittest.TestCase):
    def test_display_is_monotonic_and_does_not_turn_low_raw_score_high(self):
        from cranioscope12.scoring import reference_score_01, presentation
        self.assertEqual(reference_score_01(0), .5)
        self.assertIsNone(reference_score_01(None))
        self.assertAlmostEqual(reference_score_01(-.241409), .0308, places=3)
        self.assertEqual(reference_score_01(10000), 1.)
        self.assertEqual(reference_score_01(-10000), 0.)
        values=[-.4,-.2,0,.2,.4]
        self.assertEqual(sorted(map(reference_score_01, values)), list(map(reference_score_01, values)))
        self.assertFalse(presentation({'a':.2})['score_mapping']['calibrated'])
        with self.assertRaises(ValueError): reference_score_01(float('nan'))

    def test_frozen_bundle_and_task_order(self):
        info = json.loads((ROOT / 'weights/model.json').read_text(encoding='utf-8'))
        self.assertEqual(len(info['tasks']), 12)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            info = {**info, 'weights_sha256': hashlib.sha256(b'fixture-only').hexdigest()}
            (p / 'weights.pt').write_bytes(b'fixture-only')
            (p / 'model.json').write_text(json.dumps(info))
            self.assertEqual(len(verify_bundle(p)['tasks']), 12)
            changed = {**info, 'tasks': list(reversed(TASKS))}
            (p / 'model.json').write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'task order'):
                verify_bundle(p)
            (p / 'weights.pt').write_bytes(b'not the released weights')
            (p / 'model.json').write_text(json.dumps(info))
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verify_bundle(p)

    def test_real_zero_hu_differs_from_synthetic_padding(self):
        image, valid, _ = model_grid(np.zeros((1, 1, 1)), (2, 2, 2))
        self.assertAlmostEqual(float(image[valid][0]), 1 / 6)
        self.assertEqual(float(image[~valid].sum()), 0)

    def test_endpad_and_odd_crop_follow_frozen_contract(self):
        image, _, plan = model_grid(np.arange(9*7*5).reshape(9, 7, 5), (4, 6, 8))
        self.assertEqual(plan['start_zyx'], (0, 0, 0))
        self.assertEqual(image.shape, (1, 4, 6, 8))
        _, _, odd = model_grid(np.ones((9, 7, 5)), (3, 3, 3))
        self.assertEqual(odd['start_zyx'], (1, 2, 3))

    def test_invalid_geometry_and_normalized_input_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'ct.nii.gz'
            data = np.linspace(0, 1, 4*5*6, dtype=np.float32).reshape(4, 5, 6)
            nib.save(nib.Nifti1Image(data, np.diag([1, 1, 2, 1])), p)
            with self.assertRaisesRegex(ValueError, 'normalized'):
                load_image(p, GEOMETRY, 'resampled')

    def test_cli_failure_keeps_null_scores_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            output = Path(d) / 'out.json'
            cmd = [sys.executable, '-m', 'cranioscope12', 'infer', '--bundle', d,
                   '--image', 'missing.nii.gz', '--case-id', 'synthetic',
                   '--input-space', 'native', '--confirm-hu', '--output', str(output)]
            first = subprocess.run(cmd, cwd=ROOT, capture_output=True)
            self.assertNotEqual(first.returncode, 0)
            record = json.loads(output.read_text(encoding='utf-8'))
            self.assertEqual(record['status'], 'failed')
            self.assertEqual(list(record['scores']), list(TASKS))
            self.assertTrue(all(v is None for v in record['scores'].values()))
            before = output.read_bytes()
            subprocess.run(cmd, cwd=ROOT, capture_output=True)
            self.assertEqual(before, output.read_bytes())

    @unittest.skipUnless(importlib.util.find_spec('torch') and (ROOT / 'weights/weights.pt').is_file(), 'Download the weights and install PyTorch to run the real-weight check')
    def test_real_weight_strict_load_and_prompt_projection(self):
        import torch
        from cranioscope12.visual import WholeReferenceModel
        model = WholeReferenceModel()
        model.load_state_dict(torch.load(ROOT / 'weights/weights.pt', map_location='cpu', weights_only=True), strict=True)
        model.eval()
        self.assertEqual(tuple(model.prompt_columns.shape), (256, 12))
        features = torch.nn.functional.normalize(torch.arange(1, 257, dtype=torch.float32)[None], dim=-1)
        with patch.object(model, 'image_features', return_value=features), torch.no_grad():
            values = model(torch.zeros(1))
        self.assertEqual(tuple(values.shape), (1, 12))
        self.assertTrue(torch.isfinite(values).all())
        torch.testing.assert_close(values, features @ model.prompt_columns)

if __name__ == '__main__':
    unittest.main()
