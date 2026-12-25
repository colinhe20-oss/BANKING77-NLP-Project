"""Optional fast evaluation. Original training, labels and metrics are read-only."""
import os, sys, time, json, math, gc
from pathlib import Path
from src.common import DATA,lines,save,save_lines,read,sha,announce,now
from ..prepare import RUNS,HERE,CFG,fingerprint
from ..pipeline import exclusive,partition
from .batch import Batch,agree,torch,np
from .third_plan import QUEUE
from ..evaluate import (schedule,folder_for,collection,check_rows,fetch,summarize,
                        validate_training,adapter_load,device_report,cleanup,Prompt,
                        mapped_prompt,restore)
AUX=HERE/'cooperation'
DONOR='T_s42'
N=8

def single(p,r,mode):
    return p.predict(r,mode)

def measure(p,items,mode,width,foreign=None):
    start=time.perf_counter()
    out=[]
    for i in range(0,len(items),width):
        out.extend(p.batch(items[i:i+width],mode))
    elapsed=time.perf_counter()-start
    return out,elapsed

def classify(p,items,mode,m,source,serial=False):
    encoded=[dict(r,label_id=m['code'][r['label_id']]) for r in items]
    def run():
        worst=0.
        start=time.perf_counter()
        if serial:
            rows=[single(p,r,mode) for r in encoded]
            return rows,dict(kind='serial',seconds=time.perf_counter()-start)
        out,seconds=measure(p,encoded,mode,N)
        rows=[]
        risks=[]
        samples=[]
        for j,((row,risk),r) in enumerate(zip(out,encoded,strict=True)):
            if risk or j==0 or j==len(encoded)-1:
                ref=single(p,r,mode)
                if not risk:
                    samples.append(r['id'])
                    worst=max(worst,agree(row,ref))
                else:
                    risks.append(r['id'])
                row=ref
            rows.append(row)
        return rows,dict(kind='batch',batch=N,guard=risks,sample=samples,max_error=worst,
                         batch_seconds=seconds,seconds=time.perf_counter()-start)
    rows,audit=run()
    restored=[dict(restore(a,m),text_sha=r['sha256']) for a,r in zip(rows,items,strict=True)]
    check_rows(restored,items,m,mode)
    return restored,audit

def finish(path,ident,dev,rows,items,mode,m,audit):
    check_rows(rows,items,m,mode)
    stats=summarize(rows,items,mode,m)
    save(path/'identity.json',ident,immutable=True)
    save_lines(path/'preds.jsonl',rows)
    save(path/'summary.json',dict(identity=ident,device=dev,sha256=sha(path/'preds.jsonl'),
                                 metrics=stats,execution=audit))

def sample_indices(n):
    return sorted({j for i in range(0,n,100) for j in (i,min(i+99,n-1))})

def evaluate_run(folder,arm,seed,seal,dev,helper=False,overlap=False):
    global N
    N=32 if (dev['uuid']=='48947895-ee47-79b7-57e1-2536a3075724' and seal=='650201fa41f6fb9388bee5d44435418e0a3f34d9521f66f6508b28e6ef0151cb') else 8
    if overlap: assert N==32 and not helper and folder.parent==HERE/'parallel'
    info=validate_training(folder,arm,seed,seal)
    assert info['torch']==dev['torch']
    assert dev['uuid']==info['device']['uuid'] or (helper and folder.name in [DONOR,*QUEUE])
    cleanup()
    model=adapter_load(folder/'adapter')
    base=Prompt()
    warm=lines(DATA/'selected.jsonl')[:20]
    for split,name,mode,m in schedule():
        if overlap and name!='original': continue
        transfer=folder.name in [DONOR,*QUEUE] and name!='original'
        remote_dir=AUX/('returned' if folder.name==DONOR else 'return_'+folder.name)
        if helper and not transfer: continue
        items=lines(DATA/(split+'.jsonl'))
        path=folder_for(folder,split,name,mode)
        ident=collection(folder,split,name,mode,m,seal,info['adapter_sha'])
        if (path/'summary.json').is_file():
            fetch(folder,split,name,mode,m,seal,info['adapter_sha'],items)
            continue
        peer=HERE/'parallel'/folder.name
        cached=folder_for(peer,split,name,mode)/'summary.json'
        if not overlap and not helper and name=='original' and cached.is_file():
            try:
                rows=fetch(peer,split,name,mode,m,seal,info['adapter_sha'],items)
                report=read(cached)
                assert report['device']['uuid']==dev['uuid'] and report['execution']['overlap']
                finish(path,ident,dev,rows,items,mode,m,report['execution'])
                fetch(folder,split,name,mode,m,seal,info['adapter_sha'],items)
                announce(reused=folder.name,split=split,mode=mode)
                continue
            except Exception as e:
                announce(cache_rejected=str(e))
        pred=Batch(model,mapped_prompt(base,m))
        save(path/'identity.json',ident,immutable=True)
        def serial_item(r):
            return dict(restore(pred.predict(dict(r,label_id=m['code'][r['label_id']]),mode),m),
                        text_sha=r['sha256'])
        if transfer and not helper and (remote_dir/'ready.json').is_file():
            try:
                returned=remote_dir/folder.name
                rows=fetch(returned,split,name,mode,m,seal,info['adapter_sha'],items)
                foreign=read(folder_for(returned,split,name,mode)/'summary.json')
                assert foreign['device']['name'].endswith('RTX 3090')
                if folder.name in QUEUE:
                    assert foreign['device']['uuid']==read(HERE/'checks/third_device.json')['uuid']
                uncertain={uid for x in foreign['execution']['blocks'] for uid in x.get('guard',[])}
                worst=0.
                ids=set(sample_indices(len(rows))) | set(range(50,len(rows),100))
                for i,r in enumerate(items):
                    if i in ids or r['id'] in uncertain:
                        ref=serial_item(r)
                        worst=max(worst,agree(rows[i],ref))
                        rows[i]=ref
                audit=dict(foreign['execution'],cross_max=worst,cross_checks=len(ids),
                           reference_uuid=dev['uuid'],backend='cross_checked')
                finish(path,ident,foreign['device'],rows,items,mode,m,audit)
                announce(cross_ok=name,worst=worst,n=len(rows))
                continue
            except Exception as e:
                announce(cross_rejected=name,reason=str(e))
        # If any audit fails, discard this condition's fast outputs as a unit.
        fallback=None
        for serial in ((True,) if helper=='serial_only' else (False,True)):
            if helper is True and serial: raise RuntimeError('offload rejected')
            try:
                begin=time.perf_counter()
                if not serial:
                    encoded=[dict(r,label_id=m['code'][r['label_id']]) for r in warm]
                    pred.batch(encoded[:N],mode)
                    out,bt=measure(pred,encoded,mode,N)
                    before=time.perf_counter()
                    error=max(agree(x,pred.predict(r,mode)) for (x,_),r in zip(out,encoded,strict=True))
                    st=time.perf_counter()-before
                    announce(check=name,mode=mode,warmup_error=error,batch_s=bt,serial_s=st)
                    if bt>=st*0.95: raise ValueError('no measured speed benefit')
                else:
                    for r in warm: serial_item(r)
                rows=[];blocks=[]
                for i in range(0,len(items),100):
                    if overlap and (RUNS/'PairRemap_s44/identity.json').exists(): raise SystemExit(0)
                    subset=items[i:i+100]
                    part=path/('serial_cache' if serial else 'batch_cache')/f'{i}.json'
                    if not part.exists():
                        result,audit=classify(pred,subset,mode,m,folder,serial)
                        save(part,dict(rows=result,audit=audit,identity=ident))
                    entry=read(part)
                    assert entry['identity']==ident
                    check_rows(entry['rows'],subset,m,mode)
                    rows.extend(entry['rows'])
                    blocks.append(entry['audit'])
                    if i%500==0: announce(run=folder.name,mode=mode,condition=name,n=len(rows),
                                           elapsed=time.perf_counter()-begin,serial=serial)
                audit=dict(backend='serial' if serial else 'batch',blocks=blocks,fallback=fallback,overlap=overlap,
                           speedup=None if serial else st/bt,
                           warm_error=None if serial else error,elapsed=time.perf_counter()-begin,
                           latency='amortized FP32 batch times; serial reference rows timed individually')
                finish(path,ident,dev,rows,items,mode,m,audit)
                fetch(folder,split,name,mode,m,seal,info['adapter_sha'],items)
                break
            except Exception as e:
                if serial: raise
                fallback=str(e)
                announce(serial_fallback=name,reason=fallback)
                gc.collect()
                torch.cuda.empty_cache()
    del model

def main(role):
    assert __debug__ and role in ('4090','3090')
    torch.use_deterministic_algorithms(True)
    with exclusive():
        seal=fingerprint()
        dev=device_report()
        jobs=partition(role)
        ident=read(RUNS/'identity.json')
        assert ident['protocol']==seal and ident['uuid']==dev['uuid'] and ident['worker']==role
        assert ident['assigned']==[p.name for _,_,p in jobs]
        for a,s,p in jobs: validate_training(p,a,s,seal)
        # Handle ready transfers first. Leave pending transfers time to arrive.
        jobs.sort(key=lambda j: (j[2].name==DONOR, j[2].name in QUEUE and
                  not (AUX/('return_'+j[2].name)/'ready.json').exists()))
        attempted=False
        for i,(a,s,p) in enumerate(jobs):
            if role=='3090' and not attempted and (AUX/'offer/ready.json').is_file():
                attempted=True
                try:
                    remote=AUX/'offer'/DONOR
                    assert read(AUX/'offer/ready.json')['protocol']==seal
                    evaluate_run(remote,'T',42,seal,dev,True)
                    save(AUX/'offer/finished.json',dict(protocol=seal,device=dev))
                except Exception as e:
                    announce(offload_declined=str(e))
            announce(phase='evaluation',model=p.name,worker=role)
            evaluate_run(p,a,s,seal,dev)
            cleanup()
        save(RUNS/f'worker_{role}.json',dict(**ident,when=now(),jobs=len(jobs)))
        announce(phase='worker_complete',jobs=len(jobs))


if __name__=='__main__': main(sys.argv[1])
