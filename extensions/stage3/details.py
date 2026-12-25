"""Question-paired diagnostics for the completed run. No model calls."""
import csv
import numpy as np
from src.common import DATA, lines, read, sha
from .prepare import CFG, PLAN, RUNS
from .analyze import RESULTS, bootstrap, table

OUT = RESULTS / 'diagnostics'


def compute(summary):
    OUT.mkdir(exist_ok=True)
    selection = read(PLAN/'selection.json')
    pairs = {int(k): v for k,v in selection['pairs'].items()}
    names = [x['display'] for x in read(DATA/'mapping.json')]
    truth = list(lines(DATA/'test.jsonl'))
    y = np.array([r['label_id'] for r in truth])
    target = np.array([pairs.get(i,-1) for i in y])
    covered = target >= 0
    seeds = CFG['seeds']
    conditions = read(PLAN/'conditions.json')

    def preds(arm,seed,c='original'):
        path = RUNS/f'{arm}_s{seed}'/'eval'/'test'/c/'P'
        f = path/'preds.jsonl'
        assert sha(f) == read(path/'summary.json')['sha256']
        records = list(lines(f))
        assert all((r['id'],r['label_id']) == (t['id'],t['label_id'])
                   for r,t in zip(records,truth,strict=True))
        return np.array([r['pred'] for r in records])

    orig = {a:np.stack([preds(a,s) for s in seeds]) for a in summary['means']}
    for a,p in orig.items():
        assert abs(100*(p==y).mean()-summary['means'][a]['original'][0]) < 1e-6
    t,p = orig['T'],orig['Pair']
    diff = (p==y).astype(float)-(t==y)
    masks = (covered,~covered)
    intervals = bootstrap(y,[np.where(mask,diff.mean(0),np.nan) for mask in masks])
    subgroups = []
    for mask,(delta,lo,hi) in zip(masks,intervals,strict=True):
        subgroups.append(dict(classes=len(np.unique(y[mask])), n=int(mask.sum()),
            T=100*(t[:,mask]==y[mask]).mean(),Pair=100*(p[:,mask]==y[mask]).mean(),
            delta_pp=delta,lo=lo,hi=hi,net_correct=int(diff[:,mask].sum())))
    table(OUT/'subgroups.csv',subgroups)
    directed = []
    for i,j in sorted(pairs.items()):
        mask = y==i
        n0,n1 = (int((a[:,mask]==j).sum()) for a in (t,p))
        directed.append(dict(source=names[i],rival=names[j],support=selection['counts'][str(i)][str(j)],
                        T_errors=n0,Pair_errors=n1,avoided=n0-n1,net_correct=int(diff[:,mask].sum())))
    table(OUT/'directions.csv',directed)
    with (RESULTS/'metrics.csv').open(encoding='utf8') as f:
        metrics = list(csv.DictReader(f))
    acc = {(r['arm'],int(r['seed']),r['condition']):float(r['accuracy']) for r in metrics
           if r['split']=='test' and r['mode']=='P'}
    changes,old,example = [],[],[]
    assert truth[1]['id']=='test:00001' and y[1]==11
    assert truth[1]['text']=='I still have not received my new card, I ordered over a week ago.'
    for k,s in enumerate(seeds):
        both = (t[k]==y)&(orig['Remap'][k]==y)
        for arm in ('T','Remap'):
            assert orig[arm][k,1]==11
        for c in sorted(conditions):
            if c=='original': continue
            a,b = (acc[arm,s,c] for arm in ('T','Remap'))
            changes.append(dict(seed=s,condition=c,T=a,Remap=b,delta_pp=b-a))
            if c.startswith('code'):
                code = np.array(conditions[c]['code'])
                mask = both & (code[y]!=y)
                row = dict(seed=s,condition=c,n=int(mask.sum()))
                for arm in ('T','Remap'):
                    u = preds(arm,s,c)
                    assert np.all((u>=0)&(u<77)) and abs(100*(u==y).mean()-acc[arm,s,c])<1e-6
                    example.append(dict(id=truth[1]['id'],seed=s,arm=arm,condition=c,
                                        gold_code=int(code[11]+1),pred_code=int(code[u[1]]+1),
                                        intent=names[u[1]],correct=int(u[1]==11)))
                    row[arm+'_correct'] = int((mask & (u==y)).sum())
                    row[arm+'_old'] = int((mask & (code[u]==y)).sum())
                old.append(row)
    table(OUT/'perturbations.csv',changes)
    table(OUT/'old_code.csv',old)
    assert len(example)==18 and all(r['correct']==(r['arm']=='Remap') for r in example)
    assert [r['pred_code'] for r in example if r['seed']==42 and r['arm']=='T']==[18,31,40]
    assert [r['gold_code'] for r in example if r['seed']==42 and r['arm']=='T']==[8,30,46]
    table(OUT/'case_00001.csv',example)
    totals = {k:sum(r[k] for r in old) for k in old[0] if k not in ('seed','condition')}
    transitions = {k:sum(r[k] for r in summary['target_transitions'] if r['reference']=='T')
                   for k in ('target_errors','retained','fixed','shifted','new')}
    assert sum(r['avoided'] for r in directed)==transitions['fixed']+transitions['shifted']-transitions['new']
    return subgroups,directed,changes,totals,transitions
