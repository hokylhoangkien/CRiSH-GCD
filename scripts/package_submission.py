"""Package the report, portable source and supplied model without overwrites.

The outer package is a local coursework artifact, not a Git publication.
The model is explicitly identified as the separate Cars population variant.
"""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_release import build


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'dist/CO3133-submission')
    parser.add_argument('--model-dir',type=Path,default=ROOT/'checkpoints/shared-population-cars')
    parser.add_argument('--zip',action='store_true')
    args=parser.parse_args()
    if args.output.exists():raise SystemExit('Output exists; choose a new --output to preserve it')
    report=ROOT/'coursework/report'
    receipt=json.loads((report/'build/build_receipt.json').read_text())
    if receipt['status']!='passed' or sha(report/'report.pdf')!=receipt['pdf_sha256']:
        raise ValueError('Build and verify the report before packaging')
    for name, expected in receipt['source_sha256'].items():
        if sha(report/name) != expected:
            raise ValueError('Report source changed; rebuild PDF and Overleaf bundle: '+name)
    with zipfile.ZipFile(report/'report-source.zip') as bundle:
        for name, expected in {**receipt['source_sha256'], 'report.pdf': receipt['pdf_sha256']}.items():
            if hashlib.sha256(bundle.read(name)).hexdigest() != expected:
                raise ValueError('Overleaf bundle is stale; rerun package_report.py: '+name)
    model_receipt=json.loads((ROOT/'results/shared_checkpoint.json').read_text())
    model=args.model_dir/'backbone_best_ss_all.pt'
    if (model_receipt['status']!='strict_load_and_cpu_forward_passed'
            or sha(model)!=model_receipt['checkpoint_sha256']):
        raise ValueError('Supplied checkpoint has not passed verification')
    args.output.mkdir(parents=True)
    source_dir=args.output/'source-artifact'
    with redirect_stdout(io.StringIO()):source=build(source_dir)
    shutil.move(source,args.output/'source.tar.gz')
    shutil.rmtree(source_dir)
    shutil.copy2(report/'report.pdf',args.output/'report.pdf')
    shutil.copy2(report/'report-source.zip',args.output/'report-source.zip')
    target=args.output/'model';target.mkdir()
    for name in ('backbone_best_ss_all.pt','config.json','evaluation_config.json','evaluation_best_ss_all.json'):
        shutil.copy2(args.model_dir/name,target/name)
    for name in ('model-source.tar.gz','source-provenance.json'):
        if (args.model_dir/name).is_file():shutil.copy2(args.model_dir/name,target/name)
    shutil.copy2(ROOT/'results/shared_checkpoint.json',target/'verification.json')
    (args.output/'README.txt').write_text('''CO3133 — CRiSH-GCD

1. report.pdf: English Springer LNCS report.
2. report-source.zip: Overleaf; main file report.tex, pdfLaTeX.
3. source.tar.gz: portable SelEx/CRiSH source, configs, tests, licenses and evidence.
4. model/: one verified Cars population-policy backbone with its original config,
   evaluation-only config, paired recorded metrics and verification receipt.

Unpack source.tar.gz and follow its README for environment/data setup.
From the unpacked source directory, evaluate the supplied model on prepared Linux CUDA:
  bash scripts/train_selex.sh evaluate --baseline \
    --config ../model/evaluation_config.json \
    --checkpoint ../model/backbone_best_ss_all.pt
Here --baseline disables controllers only in evaluation. It does not relabel
this trained model as a baseline experiment. The original policy schema is
preserved in model/config.json. The evaluation-only config must not be used
for historical training/resume. No dataset accuracy was remeasured locally.

Model identity: Cars population-policy abstention, local repair disabled.
If present, model/model-source.tar.gz is the separate historical training
source with its own MODEL_SOURCE_GUIDE.txt; all 58 recorded module fingerprints
match its original revision. The primary source.tar.gz is the local method.
It is NOT the checkpoint of the local full CRiSH table, CUB or Aircraft.
Missing local-method model files, source-matched controls, direct image-level
inspection and independent final-test evidence are disclosed in the report.
The package is inspectable code and writing material, not certification that
all empirical requirements or a performance claim have been established.
''')
    manifest={str(p.relative_to(args.output)):sha(p) for p in args.output.rglob('*') if p.is_file()}
    (args.output/'SHA256SUMS').write_text(''.join(f'{value}  {name}\n' for name,value in sorted(manifest.items())))
    if args.zip:
        zip_path=args.output.with_suffix('.zip')
        if zip_path.exists():raise ValueError('ZIP target exists; preserved')
        with zipfile.ZipFile(zip_path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
            for p in sorted(args.output.rglob('*')):
                if p.is_file():z.write(p,args.output.name+'/'+str(p.relative_to(args.output)))
        with zipfile.ZipFile(zip_path) as z:
            if z.testzip() is not None:raise ValueError('Submission ZIP CRC failure')
        print(json.dumps(dict(package=str(args.output),zip=str(zip_path),sha256=sha(zip_path),bytes=zip_path.stat().st_size)))
    else:print(json.dumps(dict(package=str(args.output),files=len(manifest))))

if __name__=='__main__':main()
