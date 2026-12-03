"""Regenerate report evidence from the three supplied archives; never train.

Run from any directory with Python 3.9+ and matplotlib 3.7+.
Large repair logs are streamed; nothing is extracted onto input directories.
"""
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import tarfile
import zipfile

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent
os.environ.setdefault('MPLCONFIGDIR', str(HERE / '.mplcache'))
os.environ.setdefault('MPLBACKEND', 'Agg')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class Archive:
    def __init__(self, path):
        self.path = path
        if path.suffix == '.zip':
            self.archive = zipfile.ZipFile(path)
            self.names = [i.filename for i in self.archive.infolist() if not i.is_dir()]
            self.open = self.archive.open
        else:
            self.archive = tarfile.open(path)
            self.names = [i.name for i in self.archive if i.isfile()]
            self.open = self.archive.extractfile

    def member(self, basename):
        matches = [n for n in self.names if Path(n).name == basename]
        if len(matches) != 1:
            raise ValueError(f'{self.path.name}: expected unique {basename}: {matches}')
        return matches[0]

    def read(self, basename):
        with self.open(self.member(basename)) as f:
            return f.read()

    def obj(self, basename):
        return json.loads(self.read(basename))

    def records(self, basename):
        with self.open(self.member(basename)) as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def validate_accuracy(row, *, ss=False):
    assert row['status'] == 'observed' and row['unit'] == 'fraction'
    assert row['matching'] == 'hungarian_v2_global'
    if ss:
        assert row['protocol'] == 'balanced_ss_kmeans_train_unlabeled'
        assert row['ss_n_init'] == row['ss_max_iter'] == 10
    for k in ('all_acc', 'old_acc', 'new_acc'):
        assert math.isfinite(row[k]) and 0 <= row[k] <= 1
    n = row.get('n_unlabeled', row.get('n_samples'))
    assert n == row['n_old'] + row['n_new']
    expected = (row['n_old'] * row['old_acc'] + row['n_new'] * row['new_acc']) / n
    assert math.isclose(row['all_acc'], expected, abs_tol=1e-10, rel_tol=0)
    assert row['epoch_number'] == row['epoch'] + 1


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(filename, header, rows, columns):
    if filename not in ("dataset_counts.tex", "compute_results.tex"):
        return
    # The manuscript supplies captions and float placement; this file supplies data.
    text = '\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}' + columns + '@{}}\\toprule\n'
    text += header + r' \\ \midrule' + '\n'
    display={'Cars':'Stanford Cars','CUB':'CUB-200-2011','Aircraft':'FGVC-Aircraft'}
    rows=[[display.get(row[0],row[0]),*row[1:]] for row in rows]
    text += '\n'.join(' & '.join(map(str, row)) + r' \\' for row in rows)
    text += '\n\\bottomrule\\end{tabular*}\n'
    (HERE / 'generated' / filename).write_text(text)


def collect(path):
    a = Archive(path)
    c, m, ready, final = [a.obj(n) for n in
        ('config.json', 'metadata.json', 'readiness.json', 'evaluation.json')]
    dataset = {'scars': 'Cars', 'cub': 'CUB', 'aircraft': 'Aircraft'}[c['dataset_name']]
    assert m['status'] == 'completed' and c['seed'] == final['seed'] == 1
    assert c['epochs'] == final['epoch_number'] == 200
    assert c['method'] == 'crish' and c['crish']['max_accepted'] == 8
    assert not c['pair_reliability']['enabled'] and not c['population_policy']['enabled']
    validate_accuracy(final, ss=True)
    assert final['purpose'] == 'final' and not final['selected_using_evaluation_labels']
    history = list(a.records('epoch_metrics.jsonl'))
    assert len({r['epoch'] for r in history}) == len(history)
    for row in history:
        validate_accuracy(row, ss=True)
        assert row['purpose'] in ('monitor_only', 'final')
        assert row['n_unlabeled'] == final['n_unlabeled']
    history.sort(key=lambda r: r['epoch'])
    assert all(history[-1][k] == final[k] for k in ('all_acc', 'old_acc', 'new_acc'))
    training = list(a.records('metrics.jsonl'))
    assert len({r['epoch'] for r in training}) == len(training)
    assert all(math.isfinite(r['loss']) and r['steps'] > 0 for r in training)
    train_plain = list(a.records('train_plain_metrics.jsonl'))[-1]
    disjoint = list(a.records('test_metrics.jsonl'))[-1]
    validate_accuracy(train_plain)
    validate_accuracy(disjoint)
    assert train_plain['epoch'] == disjoint['epoch'] == 199
    refreshes, actions, stops = [], Counter(), Counter()
    for raw in a.records('crish.jsonl'):
        accepted = [d for d in raw.get('decisions', []) if d.get('status') == 'accepted']
        assert len(accepted) == raw['accepted']
        assert raw.get('applied_actions', len(accepted)) == len(accepted)
        actions.update(d['kind'] for d in accepted)
        stops[str(raw.get('stop_reason', raw.get('reason', 'unspecified')))] += 1
        dose = raw.get('dose', {})
        refreshes.append(dict(epoch=raw['epoch'], accepted=len(accepted),
            move=sum(d['kind'] == 'move' for d in accepted),
            abstain=sum(d['kind'] == 'abstain' for d in accepted),
            seconds=raw['seconds'], stop_reason=raw.get('stop_reason'),
            changed_ids=dose.get('changed_ids'),
            changed_labeled_ids=dose.get('changed_labeled_ids'),
            scored_actions=raw.get('scored_actions'),
            evidence_edges=raw.get('evidence_edges')))
    assert len({r['epoch'] for r in refreshes}) == len(refreshes)
    assert all(r['changed_labeled_ids'] in (None, 0) for r in refreshes)
    peak = max(history, key=lambda r: r['all_acc'])
    source_dir = HERE / 'evidence' / dataset.lower()
    source_dir.mkdir(parents=True, exist_ok=True)
    for basename in ('config.json', 'metadata.json', 'readiness.json', 'evaluation.json',
                     'environment.txt', 'epoch_metrics.jsonl', 'train_plain_metrics.jsonl',
                     'test_metrics.jsonl'):
        (source_dir / basename).write_bytes(a.read(basename))
    write_csv(source_dir / 'refreshes.csv', refreshes)
    # Verify observed source fingerprints, without rewriting any implementation.
    repo = HERE.parents[1]
    mismatches = [k for k, v in m['code_fingerprint'].items()
                  if not (repo / k).is_file() or digest(repo / k) != v]
    result = dict(dataset=dataset, archive=path.name, archive_sha256=digest(path),
        run_id=m['run_id'], git_sha=m['git_sha'], checkpoint_sha256=final['checkpoint_sha256'],
        final=final, peak=peak, train_plain=train_plain, disjoint=disjoint,
        config=c, readiness=ready,
        history_count=len(history), history_first_epoch=history[0]['epoch_number'],
        history_missing_epochs=[e + 1 for e in range(200) if e not in {r['epoch'] for r in history}],
        training_epochs_logged=len(training), training_first_epoch=min(r['epoch'] for r in training)+1,
        training_last_epoch=max(r['epoch'] for r in training)+1,
        epoch_loop_seconds_logged=sum(r['seconds'] for r in training),
        max_cuda_allocated_gib=max(r['peak_cuda_allocated_bytes'] for r in training)/2**30,
        refresh_count=len(refreshes), refresh_first_epoch=min(r['epoch'] for r in refreshes)+1,
        accepted_actions=sum(actions.values()), action_kinds=dict(actions),
        refresh_seconds_logged=sum(r['seconds'] for r in refreshes),
        refresh_max_seconds=max(r['seconds'] for r in refreshes),
        stop_reasons=dict(stops), fingerprint_differences=mismatches,
        model_checkpoints_in_archive=[n for n in a.names if Path(n).suffix in ('.pt','.pth','.ckpt')])
    a.archive.close()
    return result, history, training, refreshes


def main():
    for name in ('generated','figures','evidence'):
        (HERE/name).mkdir(exist_ok=True)
    paths=[next(INPUT.glob('cars-*.tar.gz')),next(INPUT.glob('cub-*.zip')),
           next(INPUT.glob('aircraft-*.zip'))]
    data=[collect(p) for p in paths]
    summaries=[r[0] for r in data]
    (HERE/'evidence/summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    table('main_results.tex','Dataset & All (\\%) & Old (\\%) & New (\\%)',
        [[s['dataset']]+[f"{100*s['final'][k]:.2f}" for k in ('all_acc','old_acc','new_acc')]
         for s in summaries],'lrrr')
    table('dataset_counts.tex',r'Dataset & $K_{\rm K}/K_{\rm N}$ & Labeled & Unlabeled & \shortstack[r]{Old/New\\in unlabeled}',
        [[s['dataset'],f"{s['readiness']['split']['known_count']}/{s['readiness']['split']['novel_count']}",
          s['readiness']['data_counts']['labeled'],s['final']['n_unlabeled'],
          f"{s['final']['n_old']}/{s['final']['n_new']}"] for s in summaries],'lrrrr')
    table('peak_results.tex',r'Dataset & Peak epoch & Peak All & Final All & Decline (pp)',
        [[s['dataset'],s['peak']['epoch_number'],f"{100*s['peak']['all_acc']:.2f}",
          f"{100*s['final']['all_acc']:.2f}",
          f"{100*(s['peak']['all_acc']-s['final']['all_acc']):.2f}"] for s in summaries],'lrrrr')
    table('decoder_results.tex',r'Dataset & SS All & Plain All & Plain Old & Plain New',
        [[s['dataset'],f"{100*s['final']['all_acc']:.2f}"]+
         [f"{100*s['train_plain'][k]:.2f}" for k in ('all_acc','old_acc','new_acc')]
         for s in summaries],'lrrrr')
    table('test_results.tex',r'Dataset & Test images & All & Old & New',
        [[s['dataset'],s['disjoint']['n_samples']]+
         [f"{100*s['disjoint'][k]:.2f}" for k in ('all_acc','old_acc','new_acc')]
         for s in summaries],'lrrrr')
    table('repair_results.tex',r'Dataset & Refresh logs & Move & Abstain & Repair time (s)',
        [[s['dataset'],s['refresh_count'],s['action_kinds'].get('move',0),
          s['action_kinds'].get('abstain',0),f"{s['refresh_seconds_logged']:.1f}"]
         for s in summaries],'lrrrr')
    table('compute_results.tex',r'Dataset & \shortstack[r]{Epochs\\logged} & \shortstack[r]{Epoch-loop\\sum (h)} & \shortstack[r]{Peak allocated\\memory (GiB)}',
        [[s['dataset'],f"{s['training_first_epoch']}--{s['training_last_epoch']}",
          f"{s['epoch_loop_seconds_logged']/3600:.2f}",f"{s['max_cuda_allocated_gib']:.2f}"]
         for s in summaries],'lrrr')
    write_csv(HERE/'evidence/main_results.csv',[
        dict(dataset=s['dataset'],run_id=s['run_id'],seed=1,epoch=200,
             All_percent=100*s['final']['all_acc'],Old_percent=100*s['final']['old_acc'],
             New_percent=100*s['final']['new_acc'],archive_sha256=s['archive_sha256'])
        for s in summaries])
    # Visuals are the code-aligned vector pipeline and supplemental policy curves.
    for s in summaries:
        print(json.dumps({k:s[k] for k in ('dataset','history_count','training_epochs_logged',
            'refresh_count','action_kinds','stop_reasons','fingerprint_differences')}))
    print('PASS: archive metric units, global matching, weighted All/Old/New, epoch IDs, final endpoint, accepted/applied counts and legal-label edit checks.')


if __name__ == '__main__':
    main()
