"""Check a downloaded model, or use --strict to verify the GitHub code inventory."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cranioscope12.contracts import verify_bundle

# Local working files are not part of the distribution inventory.
LOCAL_DIRECTORIES = {
    '.git', '.venv', 'venv', '__pycache__', 'outputs', 'build', 'dist',
    '.idea', '.vscode', '.pytest_cache', '.mypy_cache', '.ruff_cache',
}


def local_file(relative):
    return any(part in LOCAL_DIRECTORIES or part.endswith('.egg-info')
               for part in relative.parts[:-1])


def verify_inventory(root):
    root = Path(root)
    manifest = json.loads((root / 'release_manifest.json').read_text(encoding='utf-8'))
    expected = set(manifest['files'])
    external = set(manifest.get('external_artifacts', {}))
    # Do not descend into virtual environments or build trees.
    actual = set()
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            relative = path.relative_to(root)
            if path.is_dir():
                if path.name not in LOCAL_DIRECTORIES and not path.name.endswith('.egg-info'):
                    pending.append(path)
            elif (path.is_file() and relative.as_posix() != 'release_manifest.json'
                  and relative.as_posix() not in external and not local_file(relative)):
                actual.add(relative.as_posix())
    if actual != expected:
        raise ValueError(f'Unexpected/missing release files: {sorted(actual ^ expected)}')
    for name, expected_digest in manifest['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts or '\\' in name:
            raise ValueError(f'Invalid release path: {name}')
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f'Release path escapes package: {name}')
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        if h.hexdigest() != expected_digest:
            raise ValueError(f'Changed release file: {name}')
    return len(expected)


def verify_release(root=ROOT, strict=False, bundle=None):
    root = Path(root)
    count = verify_inventory(root) if strict else None
    info = None if strict and bundle is None else verify_bundle(Path(bundle) if bundle is not None else root / 'weights')
    return info, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--strict', action='store_true', help='Check code/configuration hashes without requiring downloaded weights or CTs')
    parser.add_argument('--bundle', type=Path, help='Model bundle to check; defaults to weights/ outside strict mode')
    args = parser.parse_args()
    _, count = verify_release(strict=args.strict, bundle=args.bundle)
    if args.strict:
        print(f'CranioScope-12 GitHub code verified: {count} files.')
    else:
        print('CranioScope-12 model bundle verified.')


if __name__ == '__main__':
    main()
