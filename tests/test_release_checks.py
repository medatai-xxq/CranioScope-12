"""Regression checks for runtime use without a full distribution inventory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from verify_release import verify_release, verify_inventory
import smoke_infer
from cranioscope12.contracts import TASKS
from cranioscope12.scoring import presentation


class ReleaseCheckTests(unittest.TestCase):
    def fixture(self, root):
        bundle = root / 'weights'
        bundle.mkdir()
        weight = bundle / 'weights.pt'
        weight.write_bytes(b'fixture-only, not actual model weights')
        info = json.loads((ROOT / 'weights/model.json').read_text(encoding='utf-8'))
        info['weights_sha256'] = hashlib.sha256(weight.read_bytes()).hexdigest()
        (bundle / 'model.json').write_text(json.dumps(info), encoding='utf-8')
        return bundle

    def manifest(self, root):
        files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in root.rglob('*') if p.is_file()}
        (root / 'release_manifest.json').write_text(json.dumps({'files': files}), encoding='utf-8')

    def test_runtime_needs_no_manifest_examples_or_clean_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            (root / '.venv').mkdir()
            (root / '.venv/local.txt').write_text('local environment')
            (root / 'my-notes.txt').write_text('user notes')
            self.assertEqual(len(verify_release(root)[0]['tasks']), 12)
            (root / 'weights/weights.pt').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verify_release(root)

    def test_strict_checks_inventory_but_ignores_local_environment_and_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            self.manifest(root)
            for name in ('.venv', 'build', 'dist', '.vscode', 'outputs'):
                (root / name).mkdir()
                (root / name / 'local.txt').write_text('not a release asset')
            self.assertEqual(verify_release(root, strict=True)[1], 2)
            (root / 'weights/weights.pt').write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError, 'Changed release file'):
                verify_inventory(root)

    def test_code_check_accepts_absent_or_downloaded_external_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            self.manifest(root)
            path = root / 'release_manifest.json'
            manifest = json.loads(path.read_text(encoding='utf-8'))
            manifest['external_artifacts'] = {'weights/weights.pt': {'sha256': manifest['files'].pop('weights/weights.pt')}}
            path.write_text(json.dumps(manifest), encoding='utf-8')
            self.assertEqual(verify_release(root, strict=True)[1], 1)
            (root / 'weights/weights.pt').unlink()
            self.assertEqual(verify_release(root, strict=True)[1], 1)
            (root / 'weights/weights.pt').write_bytes(b'bad downloaded weight')
            self.assertEqual(verify_release(root, strict=True)[1], 1)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                verify_release(root)

    def test_strict_rejects_missing_and_unexpected_release_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            self.manifest(root)
            (root / 'unexpected.txt').write_text('extra distribution file')
            with self.assertRaisesRegex(ValueError, 'Unexpected/missing'):
                verify_inventory(root)
            (root / 'unexpected.txt').unlink()
            (root / 'weights/model.json').unlink()
            with self.assertRaisesRegex(ValueError, 'Unexpected/missing'):
                verify_inventory(root)

    def test_smoke_runs_inference_without_launching_full_release_verifier(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = self.fixture(root)
            image = root / 'input.nii.gz'
            image.write_bytes(b'fixture; inference is mocked in this test')
            out = root / 'result'
            raw = dict.fromkeys(TASKS, -0.2)
            record = {'status': 'scored', 'scores': raw, 'weights_sha256': 'fixture', **presentation(raw)}

            def inference(command, **kwargs):
                self.assertEqual(command[2:5], ['-m', 'cranioscope12', 'infer'])
                Path(command[command.index('--output') + 1]).write_text(json.dumps(record), encoding='utf-8')
                return subprocess.CompletedProcess(command, 0)

            argv = ['smoke_infer.py', '--image', str(image), '--bundle', str(bundle),
                    '--confirm-hu', '--device', 'cpu', '--output-dir', str(out)]
            with patch.object(sys, 'argv', argv), patch.object(smoke_infer.subprocess, 'run', side_effect=inference) as run:
                smoke_infer.main()
            self.assertEqual(run.call_count, 1)
            self.assertTrue(json.loads((out / 'completion.json').read_text(encoding='utf-8'))['passed'])


if __name__ == '__main__':
    unittest.main()
