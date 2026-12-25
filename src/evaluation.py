"""Synchronized single-example ranking. Resume only at complete JSONL boundaries."""
import argparse, json, os, sys, time
from pathlib import Path
import torch
from .common import ROOT,CONFIG,DATA,CHECKS,LOCKS,RUNS,ARMS,params,lines,read,dump,save,write,sha,hashes,validate_hashes,now,announce
from .training import pilot_rows,run_arm
from .data import Prompt
from .model import cleanup,device_report,adapter_load,snapshot
from .metrics import metrics,paired
from .infer import Predictor
from .protocol import check_train_lock,check_arm

def ground(split):
    if split=='validation':
        src=DATA/'validation.jsonl'
        assert sha(src)==read(LOCKS/'train_protocol.json')['files']['data/validation.jsonl']
    elif split=='test':
        lock=read(LOCKS/'test_protocol.json')
        src=DATA/'test.jsonl'
        stats=read(CHECKS/'test_data.json')
        assert stats['test_protocol_sha256']==sha(LOCKS/'test_protocol.json') and stats['sha256']==sha(src)
    else:
        raise ValueError(split)
    rows=lines(src)
    expected={x['id']:x['label_id'] for x in rows}
    assert len(rows)==len(expected)==params()['n_'+split]
    return rows,expected

def identity(arm,split,mode,weight):
    cfg=params()
    seal=LOCKS/('test_protocol.json' if split=='test' else 'train_protocol.json')
    run_id=f'{split}-{arm}-{mode}'
    return dict(run_id=run_id,split=split,arm=arm,mode=mode,weight=weight,seal=sha(seal),device=device_report(),
        batch_size=1,precision=cfg['eval_precision'],tf32=cfg['eval_tf32'],warmup=cfg['warmup_examples'],cache='one question only',
        adapter='base' if arm=='B' else cfg['adapter_eval'],branch_chunk=cfg['branch_chunk'] if mode=='P' else None,
        confidence='generated_sequence_full_vocab' if mode=='G' else 'chosen_class_77way_global',
        timing='render+tokenize+H2D+prefill+decode_or_score+parse+D2H with CUDA synchronization; excludes diagnosis and I/O')

def previous_or_resume(dest,rows,ident):
    tmp=dest.with_suffix('.jsonl.working')
    existing=dest if dest.exists() else tmp
    if not existing.exists():return 0
    raw=existing.read_bytes()
    if raw and not raw.endswith(b'\n'):
        if dest.exists():raise RuntimeError('invalid sealed output')
        pos=raw.rfind(b'\n')+1
        existing.with_suffix(f'.torn_{time.time_ns()}').write_bytes(raw[pos:])
        raw=raw[:pos]
        tmp.write_bytes(raw)
    records=[json.loads(line) for line in raw.splitlines()]
    if len(records)>len(rows):raise RuntimeError('too many predictions')
    for t,r in zip(records,rows):
        assert (r['id'],r['label_id'],ident['run_id'])==(t['id'],t['label_id'],t['run_id'])
    if dest.exists():
        assert len(records)==len(rows)
    return len(records)

def evaluate_mode(engine,arm,split,mode,weight,rows):
    target=RUNS/arm/split
    target.mkdir(exist_ok=True,parents=True)
    ident=identity(arm,split,mode,weight)
    name=ident['run_id']
    save(target/(mode+'.protocol.json'),ident,immutable=True)
    dest=target/(mode+'.jsonl')
    tmp=dest.with_suffix('.jsonl.working')
    offset=previous_or_resume(dest,rows,ident)
    if dest.exists():
        announce(phase='prior',run=name,n=offset)
        return
    if offset==len(rows):
        tmp.replace(dest)
        return
    session=target/f'{mode}.start_{offset:04d}_{time.time_ns()}.json'
    save(session,dict(utc=now(),pid=os.getpid(),offset=offset,device=device_report()),immutable=True)
    warm=pilot_rows('warmup')
    assert len(warm)==ident['warmup']
    torch.cuda.reset_peak_memory_stats()
    for r in warm:engine.predict(r,mode)
    announce(phase='evaluate',run=name,warmup=len(warm),offset=offset,n=len(rows))
    started=time.perf_counter()
    ttot=0
    with tmp.open('a',encoding='utf-8',newline='\n') as f:
        for i in range(offset,len(rows)):
            rec=engine.predict(rows[i],mode)
            rec.update(run_id=name,conf_definition=ident['confidence'])
            f.write(dump(rec)+'\n')
            f.flush()
            ttot+=rec['latency_ms']
            if (i+1)%100==0 or i+1==len(rows) or i==offset:
                os.fsync(f.fileno())
                announce(phase='evaluate',run=name,done=i+1,n=len(rows),mean_ms=ttot/(i+1-offset),
                         peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    tmp.replace(dest)
    save(target/(mode+'.done.json'),dict(utc=now(),n=len(rows),offset=offset,weight=weight,sha256=sha(dest),
        wall_last_session_s=time.perf_counter()-started,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20),immutable=True)

def summarize(arm,split,weight,verify=False):
    rows,expected=ground(split)
    folder=RUNS/arm/split
    preds={};table={};brief={}
    for mode in 'GP':
        meta=read(folder/(mode+'.protocol.json'))
        assert meta==identity(arm,split,mode,weight)
        dest=folder/(mode+'.jsonl')
        if (folder/(mode+'.done.json')).exists():
            assert sha(dest)==read(folder/(mode+'.done.json'))['sha256']
        recs=lines(dest)
        assert all(r['run_id']==meta['run_id'] and r['conf_definition']==meta['confidence'] for r in recs)
        assert [r['id'] for r in recs]==list(expected)
        preds[mode]=recs
        table[mode]=metrics(recs,expected,mode)
        brief[mode]={k:table[mode][k] for k in ('n','correct','accuracy','macro_f1','ece','valid_rate','latency_mean_ms','p50_ms','p95_ms')}
    pair=paired(preds['G'],preds['P'],expected)
    table['pair']=pair
    brief['pair']=pair
    table['sha256']=hashes([folder/(mode+'.jsonl') for mode in 'GP'])
    if verify:
        prior=read(folder/'summary.json')
        if prior!=table:raise RuntimeError('summary mismatch on recomputation')
    else:
        save(folder/'summary.json',table,immutable=True)
    return brief

def assess(arm,split):
    lock=check_train_lock()
    weight=check_arm(arm,lock)
    if split=='test':
        seal=read(LOCKS/'test_protocol.json')
        validate_hashes(seal['files'])
        assert seal['weights'][arm]==weight
    elif (LOCKS/'test_protocol.json').exists():
        raise RuntimeError('validation sealed')
    rows,expected=ground(split)
    path=RUNS/arm/split
    if (path/'summary.json').exists():
        summarize(arm,split,weight,verify=True)
        announce(phase='verified_prior',arm=arm,split=split)
        return
    cleanup()
    model=adapter_load(None if arm=='B' else RUNS/arm/'adapter')
    assert str(next(model.parameters()).dtype)=='torch.'+params()['eval_precision']
    assert model.config._attn_implementation==params()['attention']
    engine=Predictor(model,Prompt(),params()['branch_chunk'])
    for mode in 'GP':
        evaluate_mode(engine,arm,split,mode,weight,rows)
    del engine,model
    cleanup()
    result=summarize(arm,split,weight)
    announce(phase='assessed',arm=arm,split=split,**{mode:result[mode] for mode in 'GP'})

def validation():
    check_train_lock()
    for arm in ARMS:
        if arm!='B' and not (RUNS/arm/'training.json').is_file():
            run_arm(arm)
        assess(arm,'validation')

def testing():
    seal=read(LOCKS/'test_protocol.json')
    validate_hashes(seal['files'])
    check_train_lock()
    for arm in ARMS:
        assess(arm,'test')

if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['validation','test'])
    args=parser.parse_args()
    if args.stage=='validation':validation()
    else:testing()
