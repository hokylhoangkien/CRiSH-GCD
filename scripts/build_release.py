"""Build the portable, SelEx-only coursework source archive with file hashes."""
import argparse
from datetime import datetime,timezone
import io
import json
from pathlib import Path
import sys
import tarfile
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from gcd_runtime.readiness import sha256
from selex_runtime.reference import verify_reference,SOURCE_ROOT


def release_files():
    files=[ROOT/n for n in ('README.md','NOTICE','.gitignore','.gitattributes') if (ROOT/n).is_file()]
    extensions={'gcd_runtime':{'.py'},'selex_runtime':{'.py'},'crish':{'.py'},'scripts':{'.py','.sh'},
                'tests':{'.py'},'configs':{'.json'},'environments':{'.txt'},'LICENSES':{'.txt'}}
    for folder,allowed in extensions.items():
        files.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in allowed and '__pycache__' not in p.parts)
    reference=json.loads((ROOT/'upstream/SelEx.SNAPSHOT.json').read_text())
    files.extend(SOURCE_ROOT/n for n in reference['files'])
    files.append(ROOT/'upstream/SelEx.SNAPSHOT.json')
    for p in (ROOT/'coursework/report').rglob('*'):
        relative=p.relative_to(ROOT/'coursework/report')
        if (p.is_file() and not any(part.startswith('.') or part=='__pycache__' for part in relative.parts)
                and relative.parts[0]!='build' and p.suffix in ('.py','.tex','.cls','.bst','.bib','.json','.csv','.jsonl','.txt','.md','.pdf','.png')):
            files.append(p)
    files.append(ROOT/'coursework/description.md')
    files.append(ROOT/'coursework/SUBMISSION.md')
    files.append(ROOT/'checkpoints/README.md')
    if (ROOT/'coursework/report/report-source.zip').is_file():files.append(ROOT/'coursework/report/report-source.zip')
    for name in ('results/coursework_validation.json','results/portable_validation.json','results/shared_checkpoint.json','results/kaggle_checkpoint.json'):
        if (ROOT/name).is_file():files.append(ROOT/name)
    return sorted(set(files))


def build(output):
    reference=verify_reference();files=release_files()
    release_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    prefix='crish-gcd-coursework-'+release_id
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    destination=output/(prefix+'.tar.gz')
    manifest=dict(release_id=release_id,reference=reference,baseline_families=['selex'],methods=['crish','baseline'],
        entrypoint='bash scripts/train_selex.sh',datasets=['scars','cub','aircraft'],
        optional_datasets=['cifar100','herbarium_19'],cuda_verified=False,
        hardware_validation='See run evidence and local CPU receipts; no new CUDA training performed',
        files={str(p.relative_to(ROOT)):sha256(p) for p in files})
    with tarfile.open(destination,'x:gz') as archive:
        for p in files:
            if p.is_symlink():raise ValueError('Symlink outside release contract')
            if p.suffix in ('.pt','.pth','.ckpt') or 'HypCD' in p.parts:raise ValueError('Unexpected model/HypCD payload')
            archive.add(p,arcname=prefix+'/'+str(p.relative_to(ROOT)),recursive=False)
        payload=(json.dumps(manifest,indent=2)+'\n').encode();info=tarfile.TarInfo(prefix+'/release_manifest.json');info.size=len(payload)
        archive.addfile(info,io.BytesIO(payload))
    digest=sha256(destination)
    destination.with_suffix(destination.suffix+'.sha256').write_text(digest+'  '+destination.name+'\n')
    print(json.dumps(dict(archive=str(destination),sha256=digest,release_id=release_id)))
    return destination

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'dist')
    build(parser.parse_args().output)
