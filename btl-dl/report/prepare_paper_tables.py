"""Generate paper-style tables from verified records; rank within shown columns."""
import json
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
KEYS=('all_acc','old_acc','new_acc')


def marked(values, precision):
    rounded=[round(float(v),precision) for v in values]
    rank=sorted(set(rounded),reverse=True)
    result=[]
    for value in rounded:
        cell=f'{value:.{precision}f}'
        if value==rank[0]:cell=r'\textbf{'+cell+'}'
        elif len(rank)>1 and value==rank[1]:cell=r'\underline{'+cell+'}'
        result.append(cell)
    return result


def table(name,columns,header,rows):
    columns=columns.replace('@{}','').replace('|','')
    (HERE/'generated'/name).write_text('\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}'+columns+'@{}}\\toprule\n'+header+r' \\ \midrule'+'\n'+
        '\n'.join((r'\addlinespace[3pt]'+'\n' if name=='comparison.tex' and i>0 and row[0] else '')+' & '.join(map(str,row))+r' \\' for i,row in enumerate(rows))+'\n\\bottomrule\\end{tabular*}\n')


def main():
    manifest=json.loads((HERE/'evidence/supplement/manifest.json').read_text())
    import hashlib
    records=[]
    for item in manifest['records']:
        p=HERE/'evidence/supplement'/item['file']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
        records.append(json.loads(p.read_text()))
    def best(r):return max(r['evaluations'],key=lambda e:(e['all_acc'],-e['epoch_number']))
    def final(r):return next(e for e in r['evaluations'] if e['epoch_number']==r['final_epoch'])
    datasets=('cub','scars','aircraft')
    full=[]
    for dataset in datasets:
        group=[r for r in records if r['config']['dataset_name']==dataset and r['variant']=='full']
        full.extend(statistics.mean(100*best(r)[k] for r in group) for k in KEYS)
    sources=json.loads((HERE/'evidence/reported_baselines.json').read_text())
    labels=[s['label'] for s in sources]+[r'CRiSH-GCD (observed)']
    values=[s['values'] for s in sources]+[full]
    cells=list(zip(*(marked([v[i] for v in values],1) for i in range(9))))
    rows=[]
    for d,dataset in enumerate(('CUB-200-2011','Stanford Cars','FGVC-Aircraft')):
        for i,name in enumerate(labels):
            rows.append([dataset if i==0 else '',name,*cells[i][3*d:3*d+3]])
    table('comparison.tex','llrrr',r'Dataset & Method & All & Old & New',rows)
    cars={r['variant']:r for r in records if r['config']['dataset_name']=='scars'}
    order=('no_abstain','evidence_only','random_proposal','full')
    labels=(r'SelEx (Corrected, 2026)~\cite{selexcode}',
            'Without Abstain','Evidence-Only','Random Proposal','Full CRiSH-GCD')
    yes,no=r'\cmark',r'\xmark'
    components=[[no]*5,[yes,no,yes,yes,yes],[yes,yes,yes,no,no],
                ['R',yes,yes,yes,yes],[yes]*5]
    corrected=next(source for source in sources if source['label'].startswith('SelEx corrected'))
    values=[corrected['values'][3:6]]+[[100*best(cars[v])[k] for k in KEYS] for v in order]
    cells=list(zip(*(marked([row[i] for row in values],2) for i in range(3))))
    table('ablation.tex','lcccccrrr',r'Configuration & E & A & M & CF & C & All & Old & New',
          [[name,*c,*row] for name,c,row in zip(labels,components,cells)])
    order=('full','no_abstain','evidence_only','random_proposal')
    labels=('Full CRiSH-GCD','Without Abstain','Evidence-Only','Random Proposal')
    cells=list(zip(*(marked([100*final(cars[v])[k] for v in order],2) for k in KEYS)))
    table('completion_cars.tex','lrrr',r'Configuration & All & Old & New',[[name,*row] for name,row in zip(labels,cells)])
    cub=sorted([r for r in records if r['config']['dataset_name']=='cub'],key=lambda r:r['config']['seed'])
    rows=[[f"Seed {r['config']['seed']}",*[f'{100*best(r)[k]:.2f}' for k in KEYS]] for r in cub]
    rows.append(['Mean $\\pm$ sample std',*[f'${statistics.mean(100*best(r)[k] for r in cub):.2f}\\pm{statistics.stdev(100*best(r)[k] for r in cub):.2f}$' for k in KEYS]])
    table('cub_summary.tex','lrrr',r'Run & All & Old & New',rows)
    baseline=json.loads((HERE/'evidence/cars_selex_group_report.json').read_text())
    assert baseline['unit']=='percent' and baseline['dataset']=='Stanford Cars'
    selected=next(r for r in baseline['records'] if r['criterion']=='best_all')
    baseline_values=[selected[k] for k in KEYS]
    local_values=[100*best(cars['full'])[k] for k in KEYS]
    cells=list(zip(*(marked([baseline_values[i],local_values[i]],2) for i in range(3))))
    table('cars_baseline.tex','lrrr',r'Method & All & Old & New',
          [[name,*row] for name,row in zip(('SelEx (group run)','CRiSH-GCD'),cells)])
    summary=json.loads((HERE/'evidence/summary.json').read_text())
    print('Generated ranked comparison/ablation/completion tables and paired CUB summaries.')

if __name__=='__main__':main()
