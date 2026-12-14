"""Score one HU head CT with the fixed twelve-finding whole-image model."""
import argparse
import json
from pathlib import Path
from .contracts import GEOMETRY, TASKS, verify_bundle
from .scoring import presentation

def score(args):
    # Reserve a new output before expensive inference; never overwrite a prior result.
    with args.output.open('x', encoding='utf-8') as stream:
        result = {'case_id': args.case_id, 'model': 'CranioScope-12',
                  'branch': 'whole', 'score_type': 'signed_prompt_similarity',
                  'status': 'failed', 'scores': dict.fromkeys(TASKS)}
        try:
            info = verify_bundle(args.bundle)
            result['weights_sha256'] = info['weights_sha256']
            import torch
            from .visual import WholeReferenceModel, set_reference_numerics
            from .preprocess import load_image
            result['runtime'] = {**set_reference_numerics(), 'device': args.device}
            image, qc = load_image(args.image, GEOMETRY, args.input_space)
            result['input_qc'] = qc
            if any('requires' in warning for warning in qc['warnings']):
                raise ValueError('Input geometry requires brain coverage review')
            model = WholeReferenceModel()
            state = torch.load(args.bundle / 'weights.pt', map_location='cpu', weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval().to(args.device)
            with torch.no_grad():
                values = model(torch.from_numpy(image[None]).to(args.device)).cpu()
            if tuple(values.shape) != (1, len(TASKS)) or not torch.isfinite(values).all():
                raise ValueError('Invalid model score shape or nonfinite score')
            result.update(status='scored', scores=dict(zip(TASKS, values[0].tolist())))
        except Exception as error:
            # CLI boundary: keep a failed JSON for library-specific image/checkpoint
            # exceptions too. KeyboardInterrupt and SystemExit are not swallowed.
            result['error'] = f'{type(error).__name__}: {error}'
        result.update(presentation(result['scores']))
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    if result['status'] != 'scored':
        raise SystemExit(result['error'])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    infer = sub.add_parser('infer', help='Score one three-dimensional HU head CT')
    for field in ('bundle', 'image', 'output'):
        infer.add_argument('--' + field, type=Path, required=True)
    infer.add_argument('--case-id', required=True)
    infer.add_argument('--input-space', choices=('native', 'resampled'), required=True)
    infer.add_argument('--confirm-hu', action='store_true', required=True)
    infer.add_argument('--device', default='cpu')
    verify = sub.add_parser('verify', help='Verify artifact integrity without GPU inference')
    verify.add_argument('--bundle', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        info = verify_bundle(args.bundle)
        print(json.dumps({'verified': True, 'model': 'CranioScope-12',
                          'weights_sha256': info['weights_sha256'], 'tasks': info['tasks']}, indent=2))
    else:
        score(args)

if __name__ == '__main__':
    main()
