"""Run one CT using the existing environment; validate and print all twelve scores."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cranioscope12.contracts import TASKS, PROMPTS_PATH
from cranioscope12.scoring import reference_score_01

def validate_result(record):
    if record.get('status') != 'scored':
        raise ValueError(record.get('error', 'Inference did not produce scores'))
    raw = record.get('scores', {})
    reference = record.get('reference_scores_01', {})
    if list(raw) != list(TASKS) or list(reference) != list(TASKS):
        raise ValueError('Expected exactly twelve findings in the frozen order')
    for name in TASKS:
        a, b = raw[name], reference[name]
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in (a, b)):
            raise ValueError(f'Invalid score: {name}')
        if not 0 <= b <= 1 or not math.isclose(b, reference_score_01(a), abs_tol=1e-12, rel_tol=1e-12):
            raise ValueError(f'Invalid 0–1 mapping: {name}')
    return raw, reference

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--bundle', type=Path, default=ROOT/'weights')
    parser.add_argument('--case-id', default='example001')
    parser.add_argument('--input-space', choices=['native', 'resampled'], default='native')
    parser.add_argument('--confirm-hu', action='store_true', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    image = args.image.resolve(strict=True)
    bundle = args.bundle.resolve(strict=True)
    if args.output_dir:
        out = args.output_dir.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        parent=ROOT/'outputs';parent.mkdir(exist_ok=True)
        out=Path(tempfile.mkdtemp(prefix='single_ct_',dir=parent)).resolve()
    print('Python:', sys.executable, flush=True)
    print('Image:', image, flush=True)
    print('Output:', out, flush=True)
    # Does not install packages, download assets or import any historical project.
    # The inference CLI verifies the selected model bundle; no full-release inventory check.
    command=[sys.executable, '-B', '-m', 'cranioscope12', 'infer', '--bundle', str(bundle),
             '--image', str(image), '--case-id', args.case_id, '--input-space', args.input_space,
             '--confirm-hu', '--device', args.device, '--output', str(out/'scores.json')]
    process=subprocess.run(command,cwd=ROOT)
    record=json.loads((out/'scores.json').read_text(encoding='utf-8')) if (out/'scores.json').is_file() else {}
    if process.returncode or record.get('status')!='scored':
        print('INFERENCE_FAILED:', record.get('error', f'exit={process.returncode}; inspect preceding output'), flush=True)
        raise SystemExit(process.returncode or 1)
    raw, reference=validate_result(record)
    names={r['id']:r['name'] for r in json.loads(PROMPTS_PATH.read_text(encoding='utf-8'))['diseases']}
    with (out/'scores.csv').open('x',newline='',encoding='utf-8-sig') as stream:
        writer=csv.writer(stream);writer.writerow(['finding_id','finding_name','raw_score','reference_score_01'])
        print('\n项目 | 原始分数 | 0–1参考分数')
        for task in TASKS:
            writer.writerow([task,names[task],raw[task],reference[task]])
            print(f'{names[task]} | {raw[task]:.6f} | {reference[task]:.6f}')
    summary={'passed':True,'n_findings':len(TASKS),'weights_sha256':record['weights_sha256'],
             'input_image':str(image),'input_space':args.input_space,'device':args.device,
             'score_json':str(out/'scores.json'),'score_csv':str(out/'scores.csv'),
             'no_installation':True,'no_training':True,'clinical_accuracy_evaluated':False,
             'note':'Functional single-input inference check; 0–1 scores are uncalibrated references, not disease probabilities.'}
    (out/'completion.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('\nSINGLE_CT_INFERENCE_PASSED:',out/'completion.json',flush=True)

if __name__=='__main__':main()
