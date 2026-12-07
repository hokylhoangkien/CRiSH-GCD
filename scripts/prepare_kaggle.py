"""Stage the verified population-policy checkpoint for Kaggle; never uploads."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--owner', required=True, help='Your Kaggle username')
    parser.add_argument('--output', type=Path, default=ROOT / 'dist/kaggle-checkpoint')
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.owner):
        parser.error('Invalid Kaggle username')
    if args.output.exists():
        parser.error('Output exists; choose a new --output to preserve it')
    model = ROOT / 'checkpoints/shared-population-cars'
    receipt = ROOT / 'results/shared_checkpoint.json'
    record = json.loads(receipt.read_text())
    if (record['status'] != 'strict_load_and_cpu_forward_passed'
            or sha(model / 'backbone_best_ss_all.pt') != record['checkpoint_sha256']):
        raise ValueError('Checkpoint verification failed')
    provenance = json.loads((model / 'source-provenance.json').read_text())
    if sha(model / 'model-source.tar.gz') != provenance['archive_sha256']:
        raise ValueError('Original source archive hash mismatch')
    args.output.mkdir(parents=True)
    for name in ('backbone_best_ss_all.pt', 'config.json', 'evaluation_config.json',
                 'evaluation_best_ss_all.json', 'source-provenance.json'):
        shutil.copy2(model / name, args.output / name)
    shutil.copy2(model / 'model-source.tar.gz', args.output / 'model-source.tar.gz.bin')
    shutil.copy2(receipt, args.output / 'verification.json')
    shutil.copy2(ROOT / 'LICENSES/Apache-2.0.txt', args.output / 'Apache-2.0.txt')
    description = '''# CRiSH-GCD: Cars population-policy checkpoint

One DINOv2 ViT-B/14 register backbone, trained on Stanford Cars with a
population-policy controller and local repair disabled. This is NOT the
checkpoint behind the report's local CRiSH, CUB or Aircraft result rows.
Recorded All/Old/New: 82.60/92.25/77.94%; these are historical measurements,
not independent final-test results. Strict loading and a synthetic CPU forward
verify compatibility, not benchmark accuracy.

Code and data-access instructions: https://github.com/hokylhoangkien/CRiSH-GCD
Original training revision: 119d073e57b7d95d443e4dd1be32ae2594d821ba.
model-source.tar.gz.bin contains the original training source and license notices.
Kaggle otherwise expands archives automatically; rename this file to
model-source.tar.gz before extracting it. The bytes and recorded archive hash
are unchanged. dataset-metadata.json is consumed by Kaggle, not a download file.
No dataset images are redistributed. Preserve the bundled third-party terms;
this bundle does not assign a new CC license to external materials.

After following the repository's Linux CUDA environment and data setup, run:

```sh
bash scripts/train_selex.sh evaluate --baseline \\
  --config /path/to/download/evaluation_config.json \\
  --checkpoint /path/to/download/backbone_best_ss_all.pt
```

The flag disables controllers during evaluation; it does not identify the
training method as a baseline. evaluation_config.json is evaluation-only.
The backbone cannot restore optimizer/controller state for training resume.
Check SHA256SUMS before loading. See verification.json for verification scope.
'''
    (args.output / 'README.md').write_text(description)
    metadata = dict(title='CRiSH-GCD Cars Population Checkpoint',
                    id=args.owner + '/crish-gcd-cars-population-checkpoint',
                    subtitle='Verified DINOv2 backbone with original source and evaluation configuration',
                    description=description, licenses=[dict(name='other')])
    (args.output / 'dataset-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    files = sorted(p for p in args.output.iterdir() if p.is_file() and p.name != 'dataset-metadata.json')
    (args.output / 'SHA256SUMS').write_text(''.join(f'{sha(p)}  {p.name}\n' for p in files))
    print(json.dumps(dict(folder=str(args.output), dataset=metadata['id'],
                          uploaded=False, files=len(files) + 2)))


if __name__ == '__main__':
    main()
