"""Second implementation of the numerical checks. No imports from the training/evaluation package."""
from __future__ import annotations
import argparse, collections, hashlib, json, math, re, statistics, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as parquet
from sklearn.metrics import f1_score, accuracy_score
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
def load(path):return json.loads((ROOT/path).read_bytes())
def records(path):return [json.loads(line) for line in (ROOT/path).read_bytes().splitlines()]
def fingerprint(p):
    with (ROOT/p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def store(path,d):
    (ROOT/path).write_bytes((json.dumps(d,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n').encode())
def close(a,b,tol=1e-10):
    if not math.isclose(a,b,abs_tol=tol,rel_tol=0):
        raise AssertionError(f'{a} != {b}, tolerance {tol}')

def original(split):
    assert split in ['train','test']
    if split=='test':
        assert (ROOT/'locks/test_protocol.json').is_file()
    source=load('configs/sources.json')['dataset']
    name=f'data/{split}-00000-of-00001.parquet'
    path='data/raw/'+Path(name).name
    assert fingerprint(path)==source['files'][name]['sha256']
    table=parquet.read_table(ROOT/path)
    label=json.loads(table.schema.metadata[b'huggingface'])['info']['features']['label']['names']
    assert len(label)==77
    assert [(x['code'],x['label_id'],x['label_name'],x['display']) for x in load('data/mapping.json')]==[(f'{k+1:02}',k,v,v.replace('_',' ')) for k,v in enumerate(label)]
    return {f'{split}:{i:05d}':(y,txt) for i,(y,txt) in enumerate(zip(table['label'].to_pylist(),table['text'].to_pylist()))}

def group(s):return ' '.join(s.lower().split())

def audit_split(split):
    official=original('train')
    assert len(official)==10003
    train=records('data/train.jsonl')
    val=records('data/validation.jsonl')
    selected=records('data/selected.jsonl')
    assert len(train)==9003 and len(val)==1000
    assert len({r['id'] for r in train+val})==len(official)
    assert {group(x['text']) for x in train}.isdisjoint({group(x['text']) for x in val})
    assert len(selected)==load('locks/train_protocol.json')['n_train']
    if len(selected)==len(train):assert train==selected
    assert {r['label_id'] for r in selected}==set(range(77))
    for r in train+val:
        assert official[r['id']]==(r['label_id'],r['text'])
        assert hashlib.sha256(r['text'].encode()).hexdigest()==r['sha256']
    n_overlaps=None
    if split=='validation':
        truth={r['id']:official[r['id']][0] for r in val}
    else:
        t=original('test')
        assert len(t)==3080
        truth={i:v[0] for i,v in t.items()}
        assert [(x['id'],x['label_id'],x['text']) for x in records('data/test.jsonl')]==[(i,y,txt) for i,(y,txt) in t.items()]
        seen={group(x['text']) for x in selected}
        overlaps={i for i,(y,text) in t.items() if group(text) in seen}
        assert overlaps=={r['id'] for r in load('checks/test_data.json')['overlaps']['selected']}
        n_overlaps=len(overlaps)
    return truth,n_overlaps

def calibration(y,p,c):
    buckets=collections.defaultdict(list)
    for a,b,x in zip(y,p,c):
        assert 0<=x<=1
        bucket=14 if x==1 else int(x*15)
        buckets[bucket].append(int(a==b)-x)
    return sum(abs(math.fsum(vals)) for vals in buckets.values())/len(y)

def independent_scores(truth,rows):
    y=list(truth.values())
    p=[r['pred'] for r in rows]
    c=[r['conf'] for r in rows]
    time=[r['latency_ms'] for r in rows]
    valid=[i for i,t in enumerate(p) if t>=0]
    assert min(time)>0 and all(math.isfinite(t) for t in time)
    out=dict(n=len(y),correct=sum(a==b for a,b in zip(y,p)),accuracy=float(accuracy_score(y,p)),
        macro_f1=float(f1_score(y,p,average='macro',labels=list(range(77)),zero_division=0)),
        ece=float(calibration(y,p,c)),valid_rate=len(valid)/len(y),valid=len(valid),
        latency_mean_ms=statistics.fmean(time),p50_ms=statistics.median(time),
        p95_ms=statistics.quantiles(time,n=100,method='inclusive')[94],mean_confidence=statistics.fmean(c))
    if valid:out['valid_accuracy']=sum(y[i]==p[i] for i in valid)/len(valid)
    return out

def audit_g(rows):
    tok=Tokenizer.from_file(str(ROOT/'assets/qwen/tokenizer.json'))
    end=set(load('assets/qwen/generation_config.json')['eos_token_id'])
    for r in rows:
        ids=r['token_ids']
        raw=tok.decode(ids,skip_special_tokens=False)
        assert r['raw']==raw and len(ids)==r['steps']==len(r['token_log_p']) and 1<=len(ids)<=3
        match=re.fullmatch(r'(0[1-9]|[1-6][0-9]|7[0-7])\]',raw)
        assert r['valid']==bool(match)
        assert r['pred']==(int(match[1])-1 if match else -1)
        assert all(i not in end and ']' not in tok.decode([i],skip_special_tokens=False) for i in ids[:-1])
        assert r['stop']==('eos' if ids[-1] in end else 'bracket' if ']' in tok.decode(ids[-1:],skip_special_tokens=False) else 'limit')
        if r['stop']=='limit':assert len(ids)==3
        assert all(x<=1e-7 for x in r['token_log_p'])
        close(r['conf'],math.prod(math.exp(float(z)) for z in r['token_log_p']))
        assert r['conf_definition']=='generated_sequence_full_vocab'

def audit_p(rows):
    """Rederive complete paths using decimal labels alone, no tree implementation."""
    a=np.asarray([r['legal_log_p'] for r in rows],np.float64)
    assert a.shape==(len(rows),162) and np.isfinite(a).all() and a.max()<=1e-5
    first,second,closing=a[:,:8],a[:,8:85],a[:,85:]
    group_idx=np.arange(1,78)//10
    full=first[:,group_idx]+second+closing
    global_p=np.exp(full-full.max(1,keepdims=True))
    global_p/=global_p.sum(1,keepdims=True)
    m1=np.exp(first).sum(1)
    m2=np.stack([np.exp(second[:,group_idx==d]).sum(1) for d in range(8)],1)
    m3=np.exp(closing)
    assert max(m1.max(),m2.max(),m3.max())<=1.00003
    q=np.exp(first[:,group_idx])/m1[:,None]*np.exp(second)/m2[:,group_idx]
    ix=np.arange(len(rows))
    y=np.array([x['label_id'] for x in rows])
    expected_m=np.stack([m1,m2[ix,group_idx[y]],m3[ix,y]],1)
    raw_p=np.asarray([r['p'] for r in rows])
    raw_q=np.asarray([r['q'] for r in rows])
    raw_scores=np.asarray([r['scores'] for r in rows])
    assert raw_p.shape==raw_q.shape==raw_scores.shape==(len(rows),77)
    assert np.isfinite(raw_p).all() and raw_p.min()>=0 and raw_p.max()<=1
    assert np.max(abs(raw_p.sum(1)-1))<2e-5 and np.max(abs(raw_q.sum(1)-1))<2e-5
    r=np.where(group_idx[None,:]==first.argmax(1)[:,None],second,-np.inf).argmax(1)
    assert r.tolist()==[x['r'] for x in rows]
    assert raw_q.argmax(1).tolist()==[x['q_top'] for x in rows]
    assert raw_p.argmax(1).tolist()==[x['pred'] for x in rows] and all(x['valid'] for x in rows)
    assert all(x['conf_definition']=='chosen_class_77way_global' for x in rows)
    assert np.array_equal(raw_p.max(1),[r['conf'] for r in rows])
    errors={'max_P_discrepancy':float(np.max(abs(global_p-raw_p))),
        'max_Q_discrepancy':float(np.max(abs(q-raw_q))),
        'max_m_discrepancy':float(np.max(abs(expected_m-np.array([x['gold_m'] for x in rows])))),
        'max_log_score_discrepancy':float(np.max(abs(full-raw_scores)))}
    assert max(errors.values())<3e-5,errors
    # Check argmax sensitivity to re-summing stored FP32 edge scores in FP64.
    errors['higher_precision_argmax_changes_P']=int((global_p.argmax(1)!=raw_p.argmax(1)).sum())
    errors['higher_precision_argmax_changes_Q']=int((q.argmax(1)!=raw_q.argmax(1)).sum())
    return errors

def verify_learning(arms):
    cfg=load('configs/experiment.json')
    ids=[r['id'] for r in records('data/selected.jsonl')]
    expected_init=fingerprint('initial/adapter_model.safetensors')
    hashes=set(); schedules=[]; results={}
    for arm in arms:
        if arm=='B':continue
        path=f'runs/{arm}/'
        tr=load(path+'training.json')
        hist=records(path+'updates.jsonl')
        assert len(hist)==math.ceil(len(ids)/16)==563 and sum(t['n'] for t in hist)==len(ids)
        assert all(t['n']==len(t['ids'])==(16 if j<562 else 11) for j,t in enumerate(hist))
        assert [i for row in hist for i in row['ids']]==ids
        assert tr['init']==expected_init and tr['beta']=={'S':1,'T':0,'H':.25}[arm]
        assert tr['order']==fingerprint('data/selected.jsonl') and tr['seed']==42
        assert tr['protocol']==fingerprint('locks/train_protocol.json')
        assert tr['device']==load('locks/train_protocol.json')['device']
        schedules.append([r['lr'] for r in hist])
        assert all(t['step']==j and math.isfinite(t['grad_norm']) and t['grad_norm']>0 for j,t in enumerate(hist,1))
        assert all(math.isfinite(t['loss']) and all(0<=m<=1.00002 for m in t['gold_m']) for t in hist)
        e=max(abs(r['loss']-r['tree']-tr['beta']*r['legal']) for r in hist)
        assert e<2e-5
        ap=load(path+'adapter/adapter_config.json')
        for field in ['r','lora_alpha','lora_dropout','bias','task_type']:assert ap[field]==cfg['lora'][field]
        assert set(ap['target_modules'])=={'q_proj','v_proj'} and ap['revision']==load('configs/sources.json')['model']['revision']
        adapter=fingerprint(path+'adapter/adapter_model.safetensors')
        assert adapter!=expected_init and adapter not in hashes
        hashes.add(adapter)
        from safetensors import safe_open
        with safe_open(str(ROOT/(path+'adapter/adapter_model.safetensors')),framework='numpy') as data:
            assert len(data.keys())==112
            n_weights=0
            for k in data.keys():
                x=data.get_tensor(k)
                assert np.isfinite(x).all() and np.any(x!=0)
                n_weights+=x.size
            assert n_weights==1146880
        results[arm]=dict(updates=len(hist),n=len(ids),last_batch=hist[-1]['n'],adapter=adapter,init=expected_init,max_loss_identity_error=e)
    if schedules:assert all(x==schedules[0] for x in schedules)
    return results

def run(split,arms):
    truth,overlap=audit_split(split)
    suite=load('locks/train_protocol.json')
    for f,h in suite['files'].items():assert fingerprint(f)==h,f
    if split=='test':
        test=load('locks/test_protocol.json')
        for f,h in test['files'].items():assert fingerprint(f)==h,f
    info=dict(split=split,n_ids=len(truth),train_overlap=overlap,training=verify_learning(arms),results={},pair={},error_checks={},files={})
    for arm in arms:
        path=f'runs/{arm}/{split}/'
        summary=load(path+'summary.json')
        pred={}
        for mode in 'GP':
            name=arm+'-'+mode
            code=path+mode+'.jsonl'
            r=records(code)
            metadata=load(path+mode+'.protocol.json')
            assert metadata['device']==suite['device'] and metadata['warmup']==20 and metadata['batch_size']==1
            assert metadata['precision']=='float32' and not metadata['tf32'] and metadata['seal']==fingerprint('locks/'+('train' if split=='validation' else 'test')+'_protocol.json')
            expected_weight='assets/qwen/model.safetensors' if arm=='B' else f'runs/{arm}/adapter/adapter_model.safetensors'
            assert metadata['weight']==suite['files'].get(expected_weight,info['training'].get(arm,{}).get('adapter'))
            assert metadata['adapter']==('base' if arm=='B' else 'unmerged')
            assert metadata['arm']==arm and metadata['mode']==mode and metadata['split']==split
            assert metadata['run_id']==split+'-'+name
            assert all(v['run_id']==metadata['run_id'] for v in r)
            digest=fingerprint(code)
            assert digest==summary['sha256'][code]==load(path+mode+'.done.json')['sha256']
            info['files'][code]=digest
            assert [x['id'] for x in r]==list(truth) and [x['label_id'] for x in r]==list(truth.values())
            if mode=='G':audit_g(r)
            else:info['error_checks'][name]=audit_p(r)
            scores=independent_scores(truth,r)
            for k,v in scores.items():close(v,summary[mode][k],2e-9)
            info['results'][name]=scores
            pred[mode]=r
        A=B=C=rg=pr=0
        common_y=[];gp=[];pp=[];gc=[];pc=[]
        for g,p,(i,y) in zip(pred['G'],pred['P'],truth.items()):
            assert g['prefix_tokens']==p['prefix_tokens']
            if g['pred']>=0:
                assert g['pred']==p['r']
                common_y.append(y);gp.append(g['pred']);pp.append(p['pred'])
                gc.append(p['p'][g['pred']]);pc.append(p['conf'])
            rg+=(p['r']==y)-(g['pred']==y)
            pr+=(p['pred']==y)-(p['r']==y)
            if g['pred']==y and p['pred']!=y:C+=1
            if g['pred']!=y and p['pred']==y:
                if g['pred']<0:A+=1
                else:B+=1
        d=dict(A=A,B=B,C=C,net=A+B-C,r_minus_g=rg,p_minus_r=pr)
        for k,v in d.items():assert v==summary['pair'][k]
        assert d['net']==rg+pr==info['results'][arm+'-P']['correct']-info['results'][arm+'-G']['correct']
        common=summary['pair']['common']
        assert len(gp)==common['n']
        if gp:
            close(common['G_ece_on_P'],calibration(common_y,gp,gc))
            close(common['P_ece_on_P'],calibration(common_y,pp,pc))
        info['pair'][arm]=d
        print(arm,'verified',len(truth),'pairs',d,flush=True)
    info['n_predictions']=len(info['results'])*len(truth)
    info['passed']=True
    info['checker_sha256']=fingerprint('analysis/independent.py')
    suffix='' if arms=='BSTH' else '_'+arms
    store(f'checks/recompute_{split}{suffix}.json',info)
    return info

if __name__=='__main__':
    if not __debug__:raise RuntimeError('run without -O')
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['validation','test'])
    ap.add_argument('--arms',default='BSTH',choices=['B','BS','BST','BSTH'])
    args=ap.parse_args()
    print('PASS',run(args.split,args.arms)['n_predictions'])
