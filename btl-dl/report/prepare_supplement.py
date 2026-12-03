"""Verify supplemental run archives and generate LNCS tables; never train.

Original three archives live in ../. Pass --archive-dir for the four newer
archives listed in SUPPLEMENTAL. Only small JSON evidence is copied into the
report. Later builds can use --from-evidence without the original archives.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
KEYS = ('all_acc', 'old_acc', 'new_acc')
PROTOCOL = 'balanced_ss_kmeans_train_unlabeled'
MATCHING = 'hungarian_v2_global'
ORIGINAL = (
    'cars-paper-light-20261115T112441Z-0ec6f014.tar.gz',
    'cub-results-20261116T002137Z-056eafad.zip',
    'aircraft-results-20261116T002008Z-ce74b2d9.zip',
)
SUPPLEMENTAL = tuple(f'{run}-results.tar.gz' for run in (
    '20261121T035635Z-84c5f6df', '20261121T050121Z-91680e01',
    '20261121T050349Z-51943184', '20261121T050445Z-ef5d7001'))
LEGACY_FULL = {'20261115T112441Z-0ec6f014', '20261116T002008Z-ce74b2d9',
               '20261116T002137Z-056eafad'}
LABELS = {'full': 'Full CRiSH', 'evidence_only': 'Evidence-only',
          'random_proposal': 'Random proposal', 'no_abstain': 'Without Abstain'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def wanted(name):
    p = Path(name)
    return p.name in ('config.json', 'metadata.json', 'evaluation.json') or (
        p.parent.name == 'evaluations' and p.name.startswith('epoch_') and p.suffix == '.json')


def read_archive(path):
    docs = {}
    if path.suffix == '.zip':
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if wanted(name):
                    docs[name] = json.loads(z.read(name))
    else:
        with tarfile.open(path, 'r|gz') as z:
            for m in z:
                if m.isfile() and wanted(m.name):
                    docs[m.name] = json.load(z.extractfile(m))
    def one(base):
        hits = [(n, v) for n, v in docs.items() if Path(n).name == base]
        if len(hits) != 1:
            raise ValueError(f'{path.name}: expected one {base}, got {len(hits)}')
        return hits[0]
    _, config = one('config.json')
    _, metadata = one('metadata.json')
    final_name, final = one('evaluation.json')
    variant = config.get('crish_ablation')
    if variant is None:
        if metadata['run_id'] not in LEGACY_FULL:
            raise ValueError('Unconfirmed legacy variant')
        variant = 'full'
    evaluations = {int(final['epoch_number']): dict(final, archive_member=final_name)}
    for name, row in docs.items():
        if Path(name).parent.name != 'evaluations':
            continue
        epoch = int(row['epoch_number'])
        if epoch in evaluations and any(row[k] != evaluations[epoch][k] for k in KEYS):
            raise ValueError(f'Conflicting metrics at epoch {epoch}')
        evaluations[epoch] = dict(row, archive_member=name)
    record = dict(archive=path.name, archive_sha256=sha(path), config=config,
                  metadata=metadata, variant=variant, final_epoch=int(final['epoch_number']),
                  evaluations=[evaluations[e] for e in sorted(evaluations)])
    validate(record)
    return record


def validate(r):
    config, meta = r['config'], r['metadata']
    assert meta['status'] == 'completed'
    assert r['final_epoch'] == config['epochs'] == 200
    seen = set()
    for row in r['evaluations']:
        e = row['epoch_number']
        assert e not in seen and 1 <= e <= config['epochs']
        seen.add(e)
        assert e == row['epoch'] + 1 and row['seed'] == config['seed']
        assert row['status'] == 'observed' and row['unit'] == 'fraction'
        assert row['protocol'] == PROTOCOL and row['matching'] == MATCHING
        assert row['ss_n_init'] == row['ss_max_iter'] == 10
        assert all(math.isfinite(row[k]) and 0 <= row[k] <= 1 for k in KEYS)
        assert row['n_unlabeled'] == row['n_old'] + row['n_new']
        weighted = sum(row[n]*row[a] for n, a in (('n_old','old_acc'),('n_new','new_acc')))/row['n_unlabeled']
        assert math.isclose(weighted, row['all_acc'], rel_tol=0, abs_tol=1e-10)
    assert r['final_epoch'] in seen


def endpoints(r):
    best = max(r['evaluations'], key=lambda e: (e['all_acc'], -e['epoch_number']))
    final = next(e for e in r['evaluations'] if e['epoch_number'] == r['final_epoch'])
    return final, best


def render(records):
    for r in records:
        validate(r)
    cars = {r['variant']: r for r in records if r['config']['dataset_name'] == 'scars'}
    order = ('full', 'no_abstain', 'evidence_only', 'random_proposal')
    assert set(cars) == set(order)
    cub = [r for r in records if r['config']['dataset_name'] == 'cub']
    assert sorted(r['config']['seed'] for r in cub) == [1, 2]
    base = cars['full']['config']
    diffs = {variant:{k:{'full':base.get(k),'variant':cars[variant]['config'].get(k)}
        for k in sorted(set(base)|set(cars[variant]['config']))
        if base.get(k) != cars[variant]['config'].get(k)} for variant in order}
    (HERE/'evidence/supplement/config_differences.json').write_text(json.dumps(diffs,indent=2)+'\n')
    os.environ.setdefault('MPLBACKEND','Agg')
    os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.mplcache'))
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
    fig, axes=plt.subplots(3,1,figsize=(6.6,7.1),sharex=True,constrained_layout=True)
    for variant,color in zip(order,('#245f9e','#bb7524','#168276','#9b4f91')):
        observations=cars[variant]['evaluations']
        for ax,key in zip(axes,KEYS):
            ax.plot([e['epoch_number'] for e in observations],[100*e[key] for e in observations],
                    label=LABELS[variant],color=color,linewidth=1.2)
    for ax,label in zip(axes,('All (%)','Old (%)','New (%)')):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    axes[0].legend(ncol=2,frameon=False,fontsize=8)
    axes[-1].set_xlabel('Training epoch')
    fig.savefig(HERE/'figures/cars_ablation_curves.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    output=io.StringIO()
    writer=csv.writer(output,lineterminator='\n')
    writer.writerow(['dataset','variant','seed','run_id','endpoint','epoch','All','Old','New','archive_sha256'])
    for r in records:
        for label,e in zip(('fixed_final','posthoc_best_all'),endpoints(r)):
            writer.writerow([r['config']['dataset_name'],r['variant'],r['config']['seed'],r['metadata']['run_id'],label,
                             e['epoch_number'],*[f'{100*e[k]:.8f}' for k in KEYS],r['archive_sha256']])
    (HERE/'evidence/supplement/endpoints.csv').write_text(output.getvalue())
    print(json.dumps(dict(status='passed',runs=len(records),verified_evaluations=sum(len(r['evaluations']) for r in records))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-dir',type=Path)
    parser.add_argument('--from-evidence',action='store_true')
    args=parser.parse_args()
    evidence=HERE/'evidence/supplement'
    evidence.mkdir(exist_ok=True)
    if args.from_evidence:
        manifest=json.loads((evidence/'manifest.json').read_text())
        records=[]
        for item in manifest['records']:
            p=evidence/item['file']
            assert sha(p)==item['sha256'], f'Changed evidence: {p.name}'
            records.append(json.loads(p.read_text()))
    else:
        if not args.archive_dir:
            parser.error('Pass --archive-dir or --from-evidence')
        inputs=[HERE.parent/p for p in ORIGINAL]+[args.archive_dir/p for p in SUPPLEMENTAL]
        records=[read_archive(p) for p in inputs]
        files=[]
        for r in records:
            p=evidence/(r['metadata']['run_id']+'.json')
            p.write_text(json.dumps(r,indent=2)+'\n')
            files.append(dict(file=p.name,sha256=sha(p)))
        manifest=dict(status='observed_archive_records',records=files,
                      best_all_uses_evaluation_labels=True,
                      scope='Metric/config verification; not an independent audit of training-time label access')
        (evidence/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    render(records)


if __name__=='__main__':
    main()
