"""R05 overfit check and R06 timings. No validation/test rows are used."""
import argparse, time, math, gc, os
from pathlib import Path
import numpy as np
import torch
from .common import ROOT, CHECKS, DATA, LOCKS, CONFIG, announce, now, save, save_lines, hashes, sha, read, params, validate_hashes
from .data import Prompt
from .model import initial, set_seed, adapter_load, store_adapter, cleanup, snapshot, device_report
from .training import Trainer, encoded, pilot_rows
from .infer import Predictor
from .metrics import metrics,paired

def require_reference():
    if (LOCKS/'train_protocol.json').exists():
        raise RuntimeError('formal run locked')
    audit=read(CHECKS/('R04_'+params().get('eval_precision',params()['precision'])+'.json'))
    assert audit['passed'] and len(audit['rows'])==3 and audit['device']==device_report()
    assert read(CHECKS/'teacher_forcing.json')['passed']
    validate_hashes(read(CHECKS/'R01.json')['files'])

def inspect_memory(model,prompt,rows,arm):
    model.eval()
    engine=Predictor(model,prompt,params()['branch_chunk'])
    records=[]
    for row in rows:
        g=engine.predict(row,'G')
        p=engine.predict(row,'P')
        assert not g['valid'] or g['pred']==p['r']
        records.append(dict(id=row['id'],label_id=row['label_id'],G=g['pred'],raw=g['raw'],Q=p['q_top'],
            P=p['pred'],R=p['r'],q=p['q'],p=p['p'],m=p['gold_m'],G_conf=g['conf']))
    key='G' if arm=='S' else 'Q'
    return dict(records=records,hits=sum(x[key]==x['label_id'] for x in records),target=key)

def memory(arm):
    require_reference()
    cfg=params()
    rows=pilot_rows('memory')
    assert len(rows)==len(set(x['label_id'] for x in rows))==8
    path=CHECKS/'memory'/arm
    path.mkdir(exist_ok=True,parents=True)
    if (path/'summary.json').is_file():
        saved=read(path/'summary.json')
        if not saved['passed'] or saved['device']!=device_report():
            raise RuntimeError('prior pilot is unresolved')
        validate_hashes(saved['files'])
        announce(phase='R05_prior',arm=arm,hits=saved['hits'])
        return
    prompt=Prompt()
    samples=encoded(rows,prompt)
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    init_model=adapter_load(initial())
    before=inspect_memory(init_model,prompt,rows,arm)
    del init_model
    cleanup()
    trainer=Trainer(arm,prompt)
    save(path/'before.json',before)
    set_seed(cfg['train_seed'])
    announce(phase='R05',arm=arm,step=0,hits=before['hits'],init=trainer.init_sha)
    N=cfg['max_toy_steps']
    records=[]
    for k in range(1,N+1):
        rec=trainer.update(samples,k,N)
        records.append(rec)
        if k in [1,2,5] or k%5==0 or k==N:
            save_lines(path/'updates.jsonl',records)
            announce(phase='R05',arm=arm,step=k,loss=rec['loss'],grad=rec['grad_norm'],s=rec['seconds'],m=rec['gold_m'],peak=rec['peak_MiB'])
    # All 311 base tensors in the pinned revision are BF16. Convert losslessly
    # to the common evaluation dtype only after the final optimizer update.
    trainer.model.to(dtype=getattr(torch,cfg['eval_precision']))
    after=inspect_memory(trainer.model,prompt,rows,arm)
    save(path/'after.json',after)
    store_adapter(trainer.model,path/'adapter')
    init_hash=trainer.init_sha
    del trainer
    cleanup()
    reloaded=adapter_load(path/'adapter')
    replay=inspect_memory(reloaded,prompt,rows,arm)
    save(path/'reloaded.json',replay)
    del reloaded
    cleanup()
    passed=(after==replay and np.mean([r['loss'] for r in records[-5:]])<np.mean([r['loss'] for r in records[:5]])
        and all(math.isfinite(r['grad_norm']) for r in records) and records[0]['grad_norm']>0 and after['hits']>=7)
    summary=dict(arm=arm,n=8,steps=N,beta=cfg['beta'][arm],target=after['target'],start_hits=before['hits'],hits=after['hits'],
        loss_first=records[0]['loss'],loss_last=records[-1]['loss'],identical_after_reload=after==replay,init=init_hash,
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,passed=bool(passed),device=device_report())
    announce(phase='R05_summary',**summary)
    save(path/'summary.json',dict(**summary,files=hashes([*path.glob('*.json'),*path.glob('*.jsonl'),*(path/'adapter').glob('*')])))
    if not passed:
        raise RuntimeError('memory check requires diagnosis')

def smoke_training(arm,prompt):
    cfg=params()
    warm=cfg['train_warmup_updates']
    count=cfg['train_measure_updates']
    total=warm+count
    rows=pilot_rows('speed')
    b=cfg['effective_batch']
    assert len(rows)==total*b
    samples=encoded(rows,prompt)
    # Include the longest real training example in a separate no-update memory check.
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    trainer=Trainer(arm,prompt)
    records=[]
    for k in range(total):
        rec=trainer.update(samples[k*b:(k+1)*b],k+1,math.ceil(cfg['train_options'][0]/b))
        records.append(rec)
        if k==0 or k==warm-1 or k+1==total or (k+1)%5==0:
            announce(phase='R06_train',arm=arm,step=k+1,seconds=rec['seconds'],peak=rec['peak_MiB'])
    save_lines(CHECKS/'speed'/f'{arm}.jsonl',records)
    seconds=[r['seconds'] for r in records[warm:]]
    report=dict(updates=count,warmup=warm,mean_s=float(np.mean(seconds)),p95_s=float(np.percentile(seconds,95)),
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20,init=trainer.init_sha)
    if arm=='S':
        from .training import logits_for
        from .common import lines
        row_id=read(CHECKS/'R01.json')['partition']['train']['lengths_including_suffix']['max_id']
        row=next(r for r in lines(DATA/'train.jsonl') if r['id']==row_id)
        trainer.optim.zero_grad(set_to_none=True)
        z,y=logits_for(trainer.model,prompt,encoded([row]*trainer.micro,prompt),trainer.device)
        obj,_=trainer.tree.loss(z,y,trainer.beta)
        obj.backward()
        assert obj.isfinite()
        report['longest_example_peak_MiB']=torch.cuda.max_memory_allocated()/2**20
        del z,y,obj
    del trainer
    cleanup()
    return report

def speed():
    require_reference()
    cfg=params()
    for arm in ['S','T']:
        res=read(CHECKS/'memory'/arm/'summary.json')
        assert res['passed'] and res['device']==device_report()
        validate_hashes(res['files'])
    prompt=Prompt()
    rows=pilot_rows('benchmark')
    warm=pilot_rows('warmup')
    assert len(rows)==128 and len(warm)==20 and not {r['id'] for r in rows}&{r['id'] for r in warm}
    expected={r['id']:r['label_id'] for r in rows}
    dev=snapshot()
    save(CHECKS/'environment_speed.json',dev)
    initial()
    model=adapter_load(ROOT/'initial',dtype=getattr(torch,cfg.get('eval_precision',cfg['precision'])))
    engine=Predictor(model,prompt,cfg['branch_chunk'])
    times={}; pred={}
    for mode in ['G','P']:
        torch.cuda.reset_peak_memory_stats()
        for row in warm:engine.predict(row,mode)
        batch=[engine.predict(row,mode) for row in rows]
        pred[mode]=batch
        result=metrics(batch,expected,mode)
        save_lines(CHECKS/'speed'/(mode+'.jsonl'),batch)
        times[mode]=dict(n=len(rows),warmup=len(warm),mean_ms=result['latency_mean_ms'],p50_ms=result['p50_ms'],p95_ms=result['p95_ms'],
            peak_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20,valid_rate=result['valid_rate'])
        announce(phase='R06_eval',mode=mode,**times[mode])
    pair=paired(pred['G'],pred['P'],expected)
    del model,engine
    cleanup()
    train={}
    for arm in 'STH':
        train[arm]=smoke_training(arm,prompt)
    a=max(r['mean_s'] for r in train.values())
    gp=times['G']['mean_ms']+times['P']['mean_ms']
    eval_hours=4*(cfg['n_validation']+cfg['n_test']+2*cfg['warmup_examples'])*gp/3600000
    budget=[]
    for n in cfg['train_options']:
        hours=3*math.ceil(n/cfg['effective_batch'])*a/3600
        budget.append(dict(n=n,updates=math.ceil(n/cfg['effective_batch']),train_h=hours,evaluation_h=eval_hours,total_with_margin_h=1.25*(hours+eval_hours)))
    out=dict(device=dev['device'],cfg=sha(CONFIG/'experiment.json'),benchmark_adapter='initial (unmerged)',eval=times,paired=pair,training=train,budget=budget,
        max_train_s=a,completed=now(),passed=True)
    save(CHECKS/'R06.json',out)
    announce(phase='R06_summary',**out)

if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['S','T','speed','all'])
    args=parser.parse_args()
    if args.stage in ('S','all'):memory('S')
    if args.stage in ('T','all'):memory('T')
    if args.stage in ('speed','all'):speed()
