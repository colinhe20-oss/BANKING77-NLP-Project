"""Turn sealed predictions into reproducible tables. No model calls or tuning."""
from __future__ import annotations
from collections import Counter
import argparse,csv,math,io,json
import numpy as np
from src.common import ROOT,RESULTS,RUNS,DATA,CHECKS,ARMS,LOCKS,params,read,lines,save,write,sha,hashes,validate_hashes
from src.metrics import metrics,paired,paired_bootstrap

def export(path,rows,fields=None):
    buf=io.StringIO(newline='')
    cols=fields or list(rows[0])
    w=csv.DictWriter(buf,fieldnames=cols,lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    write(path,'\ufeff'+buf.getvalue())

def case(row,g,p,mapping,arm,reason,other=None):
    def label(i):
        return f"[{mapping[i]['code']}] {mapping[i]['label_name']}" if i>=0 else 'invalid'
    return dict(arm=arm,category=reason,id=row['id'],text=row['text'],truth=label(row['label_id']),
                G_raw=g['raw'],G=label(g['pred']),G_conf=g['conf'],R=label(p['r']),P=label(p['pred']),P_conf=p['conf'],
                Q=label(p['q_top']),T_P=label(other['pred']) if other else '',T_P_conf=other['conf'] if other else '')

def sample_cases(data,g,p,table,arm,other=None):
    # Selection occurs only after aggregate counts. Never select a new training run.
    result=[]
    def pick(reason,filt,key,comparison=None):
        idx=[i for i,row in enumerate(data) if filt(i,row['label_id'])]
        for i in sorted(idx,key=lambda j:(-key(j),data[j]['id']))[:2]:
            result.append(case(data[i],g[i],p[i],table,arm,reason,None if comparison is None else comparison[i]))
    pick('A_invalid_to_correct',lambda i,y:g[i]['pred']==-1 and p[i]['pred']==y,lambda i:p[i]['conf'])
    pick('B_wrong_to_correct',lambda i,y:g[i]['pred'] not in [-1,y] and p[i]['pred']==y,lambda i:p[i]['conf'])
    pick('C_correct_to_wrong',lambda i,y:g[i]['pred']==y and p[i]['pred']!=y,lambda i:p[i]['conf'])
    pick('high_confidence_P_error',lambda i,y:p[i]['pred']!=y,lambda i:p[i]['conf'])
    pick('high_confidence_G_error',lambda i,y:g[i]['pred']!=y,lambda i:g[i]['conf'])
    if other:
        pick('H_wins_vs_T',lambda i,y:p[i]['pred']==y and other[i]['pred']!=y,lambda i:p[i]['conf'],other)
        pick('H_loses_vs_T',lambda i,y:p[i]['pred']!=y and other[i]['pred']==y,lambda i:p[i]['conf'],other)
    return result

def aggregate(split):
    if split not in ['validation','test']:raise ValueError(split)
    if split=='test':
        validate_hashes(read(LOCKS/'test_protocol.json')['files'])
    check=read(CHECKS/f'recompute_{split}.json')
    assert check['passed'] and check['checker_sha256']==sha(ROOT/'analysis/independent.py')
    validate_hashes(check['files'])
    data=lines(DATA/(split+'.jsonl'))
    expected={r['id']:r['label_id'] for r in data}
    assert len(expected)==len(data)==(1000 if split=='validation' else 3080)
    table=read(DATA/'mapping.json')
    target=RESULTS/split
    target.mkdir(parents=True,exist_ok=True)
    cfg=params()
    main={};pairs={};cal=[];classwise=[];errors=[];decomp=[];rows=[];controls=[];token_mass=[];sample=[]
    comparison={}
    per_id=[{'id':r['id'],'text':r['text'],'label_id':r['label_id'],'label':r['label_name']} for r in data]
    for arm in ARMS:
        folder=RUNS/arm/split
        saved=read(folder/'summary.json')
        pred={mode:lines(folder/(mode+'.jsonl')) for mode in 'GP'}
        for mode,recs in pred.items():
            assert [r['id'] for r in recs]==list(expected)
            code=arm+'-'+mode
            stat=metrics(recs,expected,mode)
            assert stat==saved[mode]
            main[code]={k:v for k,v in stat.items() if k not in ['per_class_f1','confusion','bins']}
            for k in ['accuracy','macro_f1','ece','latency_mean_ms','valid_rate','p50_ms','p95_ms']:
                assert abs(stat[k]-check['results'][code][k])<2e-9
            rows.append(dict(run=code,beta=cfg['beta'].get(arm,''),n=stat['n'],correct=stat['correct'],accuracy_pct=100*stat['accuracy'],
                macro_f1_pct=100*stat['macro_f1'],ece_pct=100*stat['ece'],mean_ms=stat['latency_mean_ms'],p50_ms=stat['p50_ms'],
                p95_ms=stat['p95_ms'],valid_count=stat['valid'],valid_pct=100*stat['valid_rate'],
                accuracy_valid_pct=100*stat['valid_accuracy'] if stat['valid'] else '',mean_confidence_pct=100*stat['mean_confidence'],
                mean_generated_tokens=stat.get('mean_steps',''),sha256=sha(folder/(mode+'.jsonl'))))
            for row in stat['bins']:cal.append(dict(run=code,**row))
            for j,label in enumerate(table):
                cm=stat['confusion'][j]
                classwise.append(dict(run=code,**label,n=sum(cm),correct=cm[j],accuracy=cm[j]/sum(cm) if sum(cm) else '',
                    f1=stat['per_class_f1'][j],invalid=cm[-1]))
                for k,n in enumerate(cm):
                    if k!=j and n>0:
                        errors.append(dict(run=code,truth=label['label_name'],pred=table[k]['label_name'] if k<77 else 'invalid',count=n))
            for row,rec in zip(per_id,recs):
                row[code]=rec['pred'];row[code+'_conf']=rec['conf']
                if mode=='G':
                    row[arm+'-G_raw']=rec['raw']
                else:
                    row[arm+'-R']=rec['r'];row[arm+'-Q']=rec['q_top']
        g,p=pred['G'],pred['P']
        pairs[arm]=d=paired(g,p,expected)
        assert d==saved['pair']
        decomp.append(dict(arm=arm,n=d['n'],A=d['A'],B=d['B'],C=d['C'],net=d['net'],delta_pp=100*d['delta'],
            R_minus_G=d['r_minus_g'],P_minus_R=d['p_minus_r'],G_R_violations=len(d['g_r_violations']),
            G_correct=d['g_correct'],R_correct=d['r_correct'],P_correct=d['p_correct'],Q_correct=d['q_correct'],
            G_P_disagree_pct=100*d['g_p_disagreement'],P_Q_disagree_pct=100*d['p_q_disagreement']))
        common=d['common']
        controls.append(dict(arm=arm,n_valid=common['n'],G_ece_P_pct=100*common['G_ece_on_P'] if common['n'] else '',
                             P_ece_P_pct=100*common['P_ece_on_P'] if common['n'] else ''))
        token_mass.append(dict(arm=arm,n=d['n'],mean_legal_mass_first=d['mean_gold_m'][0],mean_legal_mass_second=d['mean_gold_m'][1],
                               mean_legal_mass_bracket=d['mean_gold_m'][2]))
        if split=='test':
            sample+=sample_cases(data,g,p,table,arm,comparison.get('T') if arm=='H' else None)
        if arm in ('T','H'):comparison[arm]=p
    out=dict(split=split,n=len(data),n_predictions=8*len(data),main=main,paired=pairs,train_seed=cfg['train_seed'],
        h_minus_s=main['H-P']['accuracy']-main['S-P']['accuracy'],h_minus_t=main['H-P']['accuracy']-main['T-P']['accuracy'])
    if split=='test':
        bs=paired_bootstrap(comparison['H'],comparison['T'],expected,cfg['bootstrap_seed'],cfg['bootstrap_samples'])
        # Independent vectorized check using resampling of signed per-ID differences.
        diffs=np.asarray([int(h['pred']==y)-int(t['pred']==y) for h,t,y in zip(comparison['H'],comparison['T'],expected.values())],np.int8)
        rng=np.random.default_rng(2026)
        vr=np.concatenate([rng.choice(diffs,(100,len(data)),replace=True).mean(1) for _ in range(100)])
        assert np.allclose(np.quantile(vr,[.025,.975]),[bs['lo'],bs['hi']],rtol=0,atol=1e-12)
        assert math.isclose(bs['delta'],out['h_minus_t'],abs_tol=1e-14)
        out['bootstrap']=bs
        stats=read(CHECKS/'test_data.json')
        out['overlap_counts']={k:len(v) for k,v in stats['overlaps'].items()}
        out['test_duplicates']=stats['duplicates']
        matched={r['id'] for r in stats['overlaps']['selected']}
        out['overlap_correct']={code:sum(row['id'] in matched and row[code]==row['label_id'] for row in per_id) for code in main}
        export(target/'cases.csv',sample)
        save(target/'cases.json',sample)
        save(target/'bootstrap.json',bs)
    save(target/'summary.json',out)
    export(target/'metrics.csv',rows)
    export(target/'decomposition.csv',decomp)
    export(target/'common_ece.csv',controls)
    export(target/'bins.csv',cal)
    export(target/'legal_mass.csv',token_mass)
    export(target/'class_metrics.csv',classwise)
    export(target/'confusions.csv',sorted(errors,key=lambda d:(d['run'],-d['count'],d['truth'],d['pred'])))
    export(target/'per_item.csv',per_id)
    print('verified',split,'predictions',out['n_predictions'])
    for name,res in main.items():
        print(f"{name} {res['correct']}/{res['n']} Acc={100*res['accuracy']:.3f} F1={100*res['macro_f1']:.3f} ECE={100*res['ece']:.3f} latency={res['latency_mean_ms']:.3f} valid={res['valid']}")
    if 'bootstrap' in out:print('paired bootstrap',out['bootstrap'])
    return out

if __name__=='__main__':
    assert __debug__
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['validation','test'])
    aggregate(ap.parse_args().split)
