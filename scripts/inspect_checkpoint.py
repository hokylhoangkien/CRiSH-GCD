"""Safely materialize and verify the supplied backbone; no training or download.

Only a single named backbone and small JSON provenance files are read from the
archive. CPU verification uses weights_only=True, strict model loading and one
synthetic image. This is a compatibility check, not dataset evaluation.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'checkpoints/shared-population-cars')
    parser.add_argument('--receipt',type=Path,default=ROOT/'results/shared_checkpoint.json')
    parser.add_argument('--forward',action='store_true')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    documents={};weight=None
    with tarfile.open(args.archive,'r|gz') as archive:
        for member in archive:
            name=Path(member.name).name
            if not member.isfile():continue
            if name in ('config.json','metadata.json','evaluation_best_ss_all.json'):
                if name in documents:raise ValueError('Ambiguous archive provenance')
                documents[name]=json.load(archive.extractfile(member))
            if name=='backbone_best_ss_all.pt':
                if weight is not None:raise ValueError('Multiple backbone files')
                weight=args.output/name
                incoming=weight.with_suffix('.incoming')
                with archive.extractfile(member) as src,incoming.open('wb') as out:shutil.copyfileobj(src,out)
                if weight.exists() and digest(weight)!=digest(incoming):
                    incoming.unlink();raise ValueError('Different existing checkpoint preserved')
                incoming.replace(weight)
    if weight is None or set(documents)!=set(('config.json','metadata.json','evaluation_best_ss_all.json')):
        raise ValueError('Missing backbone or unambiguous provenance')
    cfg=documents['config.json'];evaluation=documents['evaluation_best_ss_all.json']
    if (evaluation.get('status')!='observed' or evaluation.get('unit')!='fraction'
            or evaluation.get('protocol')!='balanced_ss_kmeans_train_unlabeled'
            or evaluation.get('matching')!='hungarian_v2_global'
            or evaluation.get('seed')!=cfg['seed']):
        raise ValueError('Incompatible checkpoint evaluation provenance')
    if not all(math.isfinite(evaluation[k]) and 0<=evaluation[k]<=1
               for k in ('all_acc','old_acc','new_acc')):
        raise ValueError('Invalid recorded checkpoint accuracy')
    weighted=(evaluation['n_old']*evaluation['old_acc']+evaluation['n_new']*evaluation['new_acc'])/evaluation['n_unlabeled']
    if (evaluation['n_old']+evaluation['n_new']!=evaluation['n_unlabeled']
            or not math.isclose(weighted,evaluation['all_acc'],rel_tol=0,abs_tol=1e-10)):
        raise ValueError('Checkpoint All/Old/New counts do not agree')
    sha=digest(weight)
    if sha!=evaluation['checkpoint_sha256']:raise ValueError('Backbone hash does not match recorded evaluation')
    for name,data in documents.items():(args.output/name).write_text(json.dumps(data,indent=2)+'\n')
    # The supplied model used a newer population-policy training schema. Its
    # backbone can be evaluated without reconstructing that training policy.
    # Preserve the original config, and explicitly disable all controllers in
    # a separate evaluation-only config; feature/decoder settings stay intact.
    evaluation_config=dict(cfg,method='baseline',crish=dict(cfg['crish'],enabled=False),
        population_policy={'enabled':False},pair_reliability={'enabled':False})
    from selex_runtime.config import validate_config
    evaluation_config=validate_config(evaluation_config)
    evaluation_path=args.output/'evaluation_config.json'
    evaluation_path.write_text(json.dumps(evaluation_config,indent=2)+'\n')
    record=dict(status='hash_verified',run_id=documents['metadata.json']['run_id'],
        source_git_sha=documents['metadata.json']['git_sha'],dataset=cfg['dataset_name'],
        local_repair=cfg['crish']['enabled'],population_policy=cfg.get('population_policy',{}).get('enabled',False),
        checkpoint_sha256=sha,checkpoint_bytes=weight.stat().st_size,
        archive=args.archive.name,archive_sha256=digest(args.archive),
        config=cfg,recorded_evaluation=evaluation,synthetic_probe_not_benchmark=True,
        main_local_results_model=False,
        evaluation_config_sha256=digest(evaluation_path),
        evaluation_only_config='evaluation_config.json; controllers disabled, not a resume/training config')
    if args.forward:
        import os
        os.environ['XFORMERS_DISABLED']='1'
        import torch
        torch.set_num_threads(1)
        from selex_runtime.reference import configure_environment
        configure_environment(args.output,cfg)
        from models.vision_transformer2 import vit_base
        model=vit_base().eval()
        state=torch.load(weight,map_location='cpu',weights_only=True)
        model.load_state_dict(state,strict=True)
        with torch.no_grad():output=model(torch.zeros(1,3,224,224))
        assert output.shape==(1,768) and torch.isfinite(output).all()
        record.update(status='strict_load_and_cpu_forward_passed',shape=list(output.shape),torch=torch.__version__,
                      parameters=sum(p.numel() for p in model.parameters()),cuda_verified=False)
    args.receipt.parent.mkdir(parents=True,exist_ok=True)
    args.receipt.write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:record[k] for k in ('status','run_id','dataset','local_repair','population_policy','checkpoint_sha256','main_local_results_model')}))

if __name__=='__main__':main()
