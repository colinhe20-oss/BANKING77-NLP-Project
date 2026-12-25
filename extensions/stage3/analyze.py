"""Aggregate verified stage-3 records, keeping all seed and perturbation units."""
from collections import Counter
import csv, io
import numpy as np
from src.common import DATA, read, lines, save, write, sha
from .prepare import CFG, HERE, PLAN, RUNS, fingerprint
from .evaluate import fetch, schedule, folder_for
from .train import validate_training

RESULTS=HERE/'results'


def decomposition(rows,gold):
    y=gold
    result={}
    for k,l in zip('GRQ','RQP'):
        correct0=rows[k]==y
        correct1=rows[l]==y
        result[k+l]=dict(fix=int((~correct0 & correct1).sum()),breaks=int((correct0 & ~correct1).sum()),
                         net=int(correct1.sum()-correct0.sum()))
    assert sum(z['net'] for z in result.values())==int((rows['P']==y).sum()-(rows['G']==y).sum())
    return result


def flows(y,pred,hard):
    actual=np.isin(y,hard)
    inferred=np.isin(pred,hard)
    wrong=y!=pred
    def n(z): return int(z.sum())
    return dict(hard_to_other=n(actual & ~inferred),other_to_hard=n(~actual & inferred),
                hard_internal=n(actual & inferred & wrong),other_internal=n(~actual & ~inferred & wrong),
                hard_correct=n(actual & ~wrong),other_correct=n(~actual & ~wrong))


def stats(y,arr,pairs,hard):
    target=np.array([pairs.get(str(k),-1) for k in y])
    covered=target>=0
    assert covered.sum()==1320 and np.isin(y,hard).sum()==600
    mask=np.isin(y,hard)
    p=arr['P']
    correct=(p==y).astype(float)
    unit={'original':correct, 'pair_error':(p==target).astype(float),
          'hard':correct, 'other':correct}
    detail=flows(y,p,hard)
    for group in ['code','row']:
        q=np.stack([arr[group+str(i)] for i in range(1,4)])
        unit[group]=(q==y).mean(0)
        unit[group+'_drop']=correct-unit[group]
        unit[group+'_agreement']=(q==p).mean(0)
    masks=dict(pair_error=covered,hard=mask,other=~mask)
    scores={k:float(v[masks.get(k,slice(None))].mean())*100 for k,v in unit.items()}
    return detail,unit,scores,masks


def bootstrap(y,columns):
    """One set of sampled question IDs per replicate, shared across all models."""
    ids=np.argsort(y,kind='stable')
    assert np.all(np.bincount(y,minlength=77)==40)
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    x=np.column_stack(columns)[ids].reshape(77,40,-1)
    # A masked metric covers complete classes. Absent classes contribute zero.
    counts=np.isfinite(x).sum((0,1))
    assert (counts>0).all()
    x=np.nan_to_num(x).reshape(3080,-1)
    reps=[]
    for start in range(0,CFG['bootstrap'],100):
        n=min(100,CFG['bootstrap']-start)
        weights=rng.multinomial(40,[1/40]*40,size=(n,77)).reshape(n,3080)
        reps.append(weights@x/counts*100)
    intervals=np.percentile(np.vstack(reps),[2.5,97.5],axis=0)
    return np.column_stack([x.sum(0)/counts*100,intervals.T]).tolist()


def contrast(y,units,masks):
    comparisons={'Pair-Random':{'Pair':1,'Random':-1},'Pair-T':{'Pair':1,'T':-1},
                 'Pair-HN_C':{'Pair':1,'HN_C':-1},'Remap-T':{'Remap':1,'T':-1},
                 'Joint-Pair':{'PairRemap':1,'Pair':-1},'Joint-Remap':{'PairRemap':1,'Remap':-1},
                 'Joint-T':{'PairRemap':1,'T':-1},
                 'interaction':{'PairRemap':1,'Pair':-1,'Remap':-1,'T':1}}
    keys,columns=[],[]
    for label,weights in comparisons.items():
        for metric in units[('T',42)]:
            diff=np.mean([sum(w*units[(arm,s)][metric] for arm,w in weights.items())
                          for s in CFG['seeds']],axis=0)
            keys.append((label,metric))
            columns.append(np.where(masks.get(metric,True),diff,np.nan))
    return [dict(contrast=k,metric=m,delta_pp=v[0],lo=v[1],hi=v[2])
            for (k,m),v in zip(keys,bootstrap(y,columns),strict=True)]


def table(path,rows):
    f=io.StringIO()
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    write(path,f.getvalue())


def collect():
    seal=fingerprint()
    assert read(RUNS/'completed.json')['protocol']==seal
    selection=read(PLAN/'selection.json')
    pairs,hard=selection['pairs'],selection['hard']
    data={s:lines(DATA/f'{s}.jsonl') for s in ['validation','test']}
    y=np.array([r['label_id'] for r in data['test']])
    target=np.array([pairs.get(str(k),-1) for k in y])
    units,scores,modes,flows_table,stages,errors={},[],[],[],[],[]
    originals={}
    for seed in CFG['seeds']:
        for arm in CFG['arms']:
            root=RUNS/f'{arm}_s{seed}'
            info=validate_training(root,arm,seed,seal)
            arr={}
            for split,name,mode,m in schedule():
                rows=fetch(root,split,name,mode,m,seal,info['adapter_sha'],data[split])
                s=read(folder_for(root,split,name,mode)/'summary.json')
                v=s['metrics']
                audit=s.get('execution',{})
                backend=audit.get('backend','serial')
                runtime=sum(block['seconds'] for block in audit.get('blocks',[]))
                modes.append(dict(arm=arm,seed=seed,split=split,condition=name,mode=mode,
                    n=len(rows),accuracy=100*v['accuracy'],macro_f1=100*v['macro_f1'],ece=100*v['ece'],
                    mean_ms=v['latency_mean_ms'] if backend=='serial' else None,
                    p95_ms=v['p95_ms'] if backend=='serial' else None,device=s['device']['name'],
                    backend=backend,worker_ms_per_item=1000*runtime/len(rows) if runtime else None,
                    cross_max=audit.get('cross_max'),warm_error=audit.get('warm_error'),
                    guard_count=sum(len(b.get('guard',[])) for b in audit.get('blocks',[]))))
                if split!='test': continue
                arr[mode if name=='original' else name]=np.array([r['pred'] for r in rows])
                if (name,mode)==('original','P'):
                    arr['Q']=np.array([r['q_top'] for r in rows])
                    arr['R']=np.array([r['r'] for r in rows])
                    base=v
            detail,unit,score,masks=stats(y,arr,pairs,hard)
            units[arm,seed]=unit
            originals[arm,seed]=arr['P']
            scores.append(dict(arm=arm,seed=seed,**score,macro_f1=base['macro_f1']*100,ece=base['ece']*100))
            flows_table.append(dict(arm=arm,seed=seed,**detail))
            for segment,rec in decomposition(arr,y).items():
                stages.append(dict(arm=arm,seed=seed,segment=segment,**rec))
    assert len(modes)==180 and sum(x['n'] for x in modes)==479520
    for seed in CFG['seeds']:
        for ref in ('T','Random','HN_C'):
            p=originals['Pair',seed]
            r=originals[ref,seed]
            was=r==target
            errors.append(dict(seed=seed,reference=ref,target_errors=int(was.sum()),
                fixed=int((was & (p==y)).sum()),shifted=int((was & (p!=target) & (p!=y)).sum()),
                retained=int((was & (p==target)).sum()),new=int((~was & (p==target)).sum())))
    comparisons=contrast(y,units,masks)
    means={}
    for arm in CFG['arms']:
        means[arm]={}
        for k in list(scores[0])[2:]:
            vals=[r[k] for r in scores if r['arm']==arm]
            means[arm][k]=[float(np.mean(vals)),float(np.std(vals,ddof=1))]
    for name,rows in [('metrics',modes),('per_seed',scores),('flows',flows_table),('decisions',stages),
                      ('target_transitions',errors),('contrasts',comparisons)]:
        table(RESULTS/(name+'.csv'),rows)
    save(RESULTS/'summary.json',dict(protocol=seal,means=means,rows=scores,flows=flows_table,
         paired=comparisons,target_transitions=errors,decisions=stages,test_records=443520,validation_records=36000,
         tables={f.name:sha(f) for f in RESULTS.glob('*.csv')}))


if __name__=='__main__':
    collect()
