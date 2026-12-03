"""Bounded, data-free SelEx/CRiSH CPU regression batches with run receipts."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from selex_runtime.reference import verify_reference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/local_smoke.json')
    parser.add_argument('--report',type=Path,default=ROOT/'results/local_validation.json')
    parser.add_argument('--code-only',action='store_true',help='Compatibility flag; PDF build has a separate report command')
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    if cfg['device']!='cpu' or cfg['full_training_enabled'] or cfg['pretrained_weights'] or cfg['dataset'] is not None:
        raise ValueError('Only weight-free, data-free CPU tests are permitted')
    bound=cfg['timeout_per_command_seconds']
    if type(bound) is not int or not 1<=bound<=60:raise ValueError('Command timeout must be 1..60 seconds')
    ref=verify_reference()
    if cfg['upstream_sha']!=ref['sha']:raise ValueError('Smoke source pin mismatch')
    run_id='selex-cpu-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]
    run=ROOT/'logs'/run_id;run.mkdir(parents=True)
    record=dict(run_id=run_id,status='running',timestamp_utc=datetime.now(timezone.utc).isoformat(),
                config=cfg,reference=ref,python=sys.version,platform=platform.platform(),
                cuda_verified=False,benchmark_metrics=None,manuscript_check='separate_report_build',
                commands=[],pytest=dict(tests=0,failures=0,errors=0,skipped=0))
    revision=subprocess.run(['git','rev-parse','HEAD'],cwd=ROOT,capture_output=True,text=True,timeout=10)
    record['git_sha']=revision.stdout.strip() if revision.returncode==0 else 'verified_source_archive'
    record['source_hashes']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('gcd_runtime','selex_runtime','crish','scripts','tests','configs')
        for p in (ROOT/folder).rglob('*') if p.is_file() and p.suffix in ('.py','.sh','.json')
        and '__pycache__' not in p.parts}
    record['log_path']=str((run/'smoke.log').relative_to(ROOT))
    record['libraries']={}
    for name in ('torch','torchvision','numpy','scipy','scikit-learn','pandas','Pillow','pytest'):
        try:record['libraries'][name]=version(name)
        except PackageNotFoundError:record['libraries'][name]='not_installed'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',SELEX_PYTHON=sys.executable)
    targets=sorted((ROOT/cfg['tests']).rglob('test_*.py')) if (ROOT/cfg['tests']).is_dir() else [ROOT/cfg['tests']]
    try:
        with (run/'smoke.log').open('w') as log:
            commands=[]
            for start in range(0,len(targets),5):
                xml=run/f'pytest-{start//5}.xml'
                commands.append(([sys.executable,'-m','pytest',*[str(p) for p in targets[start:start+5]],'-q','--tb=short','-o','cache_dir=.cache/pytest','--junitxml='+str(xml)],xml))
            commands.extend(([sys.executable,'scripts/check_integrity.py','--dataset',name],None) for name in ('scars','cub','aircraft'))
            commands.append(([sys.executable,'scripts/check_protocol.py'],None))
            for command,xml in commands:
                record['commands'].append([x.replace(str(ROOT),'.') for x in command])
                print('CHECK',len(record['commands']), ' '.join(record['commands'][-1][2:5]),flush=True)
                result=subprocess.run(command,cwd=ROOT,env=env,capture_output=True,text=True,timeout=bound)
                log.write(result.stdout+result.stderr);log.flush()
                if xml and xml.exists():
                    suites=ET.parse(xml).getroot().findall('testsuite')
                    for key in record['pytest']:record['pytest'][key]+=sum(int(s.get(key,0)) for s in suites)
                if result.returncode:
                    print((result.stdout+result.stderr)[-6000:],flush=True)
                    result.check_returncode()
            for folder in ('gcd_runtime','selex_runtime','crish','scripts','tests'):
                for p in (ROOT/folder).rglob('*.py'):ast.parse(p.read_text(),filename=str(p))
        record['status']='passed'
    except BaseException as exc:
        record.update(status='failed',error=repr(exc));raise
    finally:
        record['completed_utc']=datetime.now(timezone.utc).isoformat()
        (run/'metadata.json').write_text(json.dumps(record,indent=2)+'\n')
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(record,indent=2)+'\n')
        print(json.dumps(dict(status=record['status'],pytest=record['pytest'],receipt=str(args.report))),flush=True)

if __name__=='__main__':main()
