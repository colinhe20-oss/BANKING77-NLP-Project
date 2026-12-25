"""Scoring without dropping invalid predictions or changing class denominators."""
from __future__ import annotations
import numpy as np
from .common import LABELS
from .data import parse_suffix

def ece(correct,confidence,bins=15):
    correct=np.asarray(correct,dtype=np.float64)
    c=np.asarray(confidence,dtype=np.float64)
    if not len(c) or c.shape!=correct.shape or not np.all(np.isfinite(c)&(c>=0)&(c<=1)):
        raise ValueError('bad ECE data')
    idx=np.minimum((c*bins).astype(int),bins-1)
    tab=[]
    total=0.
    for i in range(bins):
        mask=idx==i
        n=int(mask.sum())
        if not n:continue
        acc=float(correct[mask].mean())
        conf=float(c[mask].mean())
        total+=n*abs(acc-conf)
        tab.append(dict(bin=i,lower=i/bins,upper=(i+1)/bins,n=n,accuracy=acc,confidence=conf))
    return total/len(c),tab

def keyed(rows,expected):
    obj={r['id']:r for r in rows}
    if len(obj)!=len(rows) or len(expected)!=len(rows) or set(obj)!=set(expected):
        raise ValueError('duplicate, missing or unexpected IDs')
    if any(obj[i]['label_id'] != y for i,y in expected.items()):
        raise ValueError('ground truth mismatch')
    return [obj[i] for i in expected]

def macro_f1(y,p):
    cm=np.zeros((77,78),dtype=np.int64)
    np.add.at(cm,(y,np.where(p==-1,77,p)),1)
    den=cm.sum(1)+cm[:,:77].sum(0)
    f1=np.divide(2*cm.diagonal(),den,out=np.zeros(77,float),where=den>0)
    return float(f1.mean()),f1,cm

def metrics(rows,expected,mode):
    rows=keyed(rows,expected)
    if not rows or mode not in ('G','P'):
        raise ValueError(mode)
    y=np.array([r['label_id'] for r in rows])
    pred=np.array([r['pred'] for r in rows])
    conf=np.array([r['conf'] for r in rows])
    valid=pred!=-1
    if not np.all((y>=0)&(y<77)&(pred>=-1)&(pred<77)):
        raise ValueError('class ID range')
    if [r['valid'] for r in rows]!=valid.tolist():
        raise ValueError('invalid flag')
    if mode=='G':
        if not all(parse_suffix(r['raw'])==r['pred'] for r in rows):
            raise ValueError('G parse')
    else:
        distr=np.array([r['p'] for r in rows])
        if (distr.shape!=(len(rows),77) or not valid.all() or not np.all(distr>=0)
            or not np.allclose(distr.sum(1),1,rtol=0,atol=2e-5)
            or not np.array_equal(distr.argmax(1),pred) or not np.allclose(conf,distr.max(1),rtol=0,atol=1e-7)):
            raise ValueError('P probability mismatch')
    correct=pred==y
    macro,per_class,cm=macro_f1(y,pred)
    err,table=ece(correct,conf)
    times=np.array([r['latency_ms'] for r in rows])
    if not np.all(np.isfinite(times)&(times>0)):
        raise ValueError('latency')
    out=dict(n=len(rows),correct=int(correct.sum()),accuracy=float(correct.mean()),macro_f1=macro,ece=err,
        latency_mean_ms=float(times.mean()),p50_ms=float(np.percentile(times,50)),p95_ms=float(np.percentile(times,95)),
        valid=int(valid.sum()),valid_rate=float(valid.mean()),valid_accuracy=float(correct[valid].mean()) if valid.any() else None,
        mean_confidence=float(conf.mean()),bins=table,per_class_f1=per_class.tolist(),confusion=cm.tolist())
    if mode=='G':
        out['mean_steps']=float(np.mean([r['steps'] for r in rows]))
    return out

def paired(g,p,expected,strict=True):
    g=keyed(g,expected)
    p=keyed(p,expected)
    y=np.array(list(expected.values()))
    a,b,r,q=[np.array([x[key] for x in rec]) for rec,key in [(g,'pred'),(p,'pred'),(p,'r'),(p,'q_top')]]
    if not np.all((r>=0)&(r<77)&(q>=0)&(q<77)):
        raise ValueError('R or Q range')
    v=a!=-1
    cg,cp,cr,cq=(a==y,b==y,r==y,q==y)
    groups=[~v&cp,v&~cg&cp,cg&~cp]
    A,B,C=map(lambda x:int(x.sum()),groups)
    net=int(cp.sum()-cg.sum())
    rg=int(cr.sum()-cg.sum())
    pr=int(cp.sum()-cr.sum())
    violations=[x['id'] for x,flag in zip(g,v&(r!=a)) if flag]
    if violations and strict:
        raise ValueError(f'valid G must equal R: {len(violations)} cases {violations[:5]}')
    assert A+B-C==net==rg+pr
    m=np.array([item['gold_m'] for item in p])
    if m.shape!=(len(p),3) or not np.all((m>=0)&(m<=1+2e-5)):
        raise ValueError('m outside [0,1]')
    common={'n':int(v.sum()),'G_ece_on_P':None,'P_ece_on_P':None}
    if v.any():
        probs=np.array([item['p'] for item in p])
        common['G_ece_on_P']=ece(cg[v],probs[v,a[v]])[0]
        common['P_ece_on_P']=ece(cp[v],probs[v,b[v]])[0]
    return dict(n=len(y),A=A,B=B,C=C,net=net,delta=net/len(y),r_minus_g=rg,p_minus_r=pr,
        g_correct=int(cg.sum()),p_correct=int(cp.sum()),r_correct=int(cr.sum()),q_correct=int(cq.sum()),
        g_r_violations=violations,g_p_disagreement=float(np.mean(a!=b)),p_q_disagreement=float(np.mean(b!=q)),
        mean_gold_m=m.mean(0).tolist(),common=common)

def paired_bootstrap(a,b,truth,seed=2026,count=10000):
    """Accuracy(a)-accuracy(b), same sampled example indices in each replicate."""
    x=keyed(a,truth)
    y=keyed(b,truth)
    diff=np.array([int(u['pred']==t)-int(v['pred']==t) for u,v,t in zip(x,y,truth.values())],np.int8)
    rng=np.random.default_rng(seed)
    out=[]
    for offset in range(0,count,200):
        ix=rng.integers(0,len(x),size=(min(200,count-offset),len(x)))
        out.extend(diff[ix].mean(1))
    low,high=np.percentile(out,[2.5,97.5])
    return dict(seed=seed,n=len(x),replicates=count,delta=float(diff.mean()),lo=float(low),hi=float(high),
        wins=int((diff>0).sum()),losses=int((diff<0).sum()),ties=int((diff==0).sum()))
