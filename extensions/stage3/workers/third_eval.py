"""Evaluation-only third worker. No updates, no additional training seeds."""
import time
import torch
from src.common import read,save,announce,DATA,sha,lines,now
from src.model import device_report,adapter_load,cleanup
from src.data import Prompt
from ..pipeline import exclusive
from ..prepare import HERE,fingerprint
from ..train import validate_training
from .fast_eval import evaluate_run,AUX,measure
from .third_plan import QUEUE
from .batch import Batch,agree

def preflight(folder,dev):
    model=adapter_load(folder/'adapter')
    predictor=Batch(model,Prompt())
    sample=lines(DATA/'selected.jsonl')[:40]
    results={}
    for mode in ['P','G']:
        predictor.batch(sample[:8],mode)
        for r in sample[:4]:predictor.predict(r,mode)
        batch,bt=measure(predictor,sample,mode,8)
        start=time.perf_counter()
        refs=[predictor.predict(r,mode) for r in sample]
        st=time.perf_counter()-start
        diffs=[]
        errors=[]
        for (row,risk),ref in zip(batch,refs):
            try: diffs.append(agree(row,ref))
            except ValueError as exc: errors.append(str(exc))
        results[mode]=dict(n=len(sample),matches=sum(row['pred']==ref['pred'] for (row,risk),ref in zip(batch,refs)),
                           max_error=max(diffs,default=None),errors=errors,serial_s=st,batch_s=bt,
                           speedup=st/bt,critical=sum(int(risk) for _,risk in batch))
        announce(benchmark=mode,**results[mode])
    save(AUX/'benchmark.json',dict(device=dev,run=folder.name,metrics=results,utc=now()))
    return not results['P']['errors'] and results['P']['speedup']>1.053

def main():
    assert __debug__
    torch.use_deterministic_algorithms(True)
    with exclusive():
        dev=device_report()
        seal=fingerprint()
        permit=read(HERE/'checks/third_device.json')
        assert dev['uuid']==permit['uuid'] and dev['name']==permit['name'] and permit['protocol']==seal
        work=AUX/'offer'
        announce(only_evaluation=True,protocol=seal,queue=QUEUE,device=dev)
        pending=[r for r in QUEUE if not (work/f'done_{r}.json').exists()]
        started=time.monotonic()
        enabled=None
        while pending:
            available=[r for r in pending if (work/f'in_{r}.json').exists()]
            if not available:
                if time.monotonic()-started>6*3600: raise TimeoutError('no more checkpoints')
                time.sleep(30)
                continue
            run=available[0]
            stamp=read(work/f'in_{run}.json')
            assert stamp['protocol']==seal
            for key,digest in stamp['files'].items():
                assert key.startswith(run+'/') and (work/key).resolve().is_relative_to(work.resolve())
                assert sha(work/key)==digest
            arm,num=run.rsplit('_s',1)
            folder=work/run
            info=validate_training(folder,arm,int(num),seal)
            if enabled is None:
                try: enabled=preflight(folder,dev)
                except Exception as exc:
                    enabled=False
                    announce(preflight_failed=str(exc))
                cleanup()
            announce(phase='auxiliary_eval',model=run,adapter=info['adapter_sha'],batch_enabled=enabled)
            evaluate_run(folder,arm,int(num),seal,dev,'third' if enabled else 'serial_only')
            cleanup()
            save(work/f'done_{run}.json',dict(protocol=seal,device=dev,run=run,when=now()))
            pending.remove(run)
            announce(completed=run,remaining=len(pending))
        save(AUX/'complete.json',dict(assigned=QUEUE,device=dev,protocol=seal,when=now()))
if __name__=='__main__': main()
