"""Run only completed adapters' original conditions in a separate process and tree."""
import fcntl, os
from . import fast_eval as ev

def main():
    assert __debug__
    base=ev.HERE/'parallel'
    base.mkdir(exist_ok=True)
    with (base/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ev.torch.cuda.set_per_process_memory_fraction(.69)
        ev.torch.use_deterministic_algorithms(True)
        seal=ev.fingerprint()
        dev=ev.device_report()
        ident=ev.read(ev.RUNS/'identity.json')
        assert ident['worker']=='4090' and ident['protocol']==seal and ident['uuid']==dev['uuid']
        jobs=ev.partition('4090')
        assert ident['assigned']==[p.name for a,s,p in jobs]
        for a,s,p in jobs[:-1]:
            if (jobs[-1][2]/'identity.json').exists(): break
            while not (p/'training.json').exists():
                if (jobs[-1][2]/'identity.json').exists(): return
                ev.time.sleep(15)
            if (jobs[-1][2]/'identity.json').exists(): break
            ev.validate_training(p,a,s,seal)
            peer=base/p.name
            if all((ev.folder_for(peer,split,name,mode)/'summary.json').exists()
                   for split,name,mode,_ in ev.schedule() if name=='original'):
                continue
            (peer/'adapter').mkdir(parents=True,exist_ok=True)
            for rel in ('training.json','updates.jsonl','adapter/adapter_config.json','adapter/adapter_model.safetensors'):
                if not (peer/rel).exists(): os.link(p/rel,peer/rel)
                assert (p/rel).samefile(peer/rel)
            ev.evaluate_run(peer,a,s,seal,dev,overlap=True)
            ev.cleanup()
            ev.validate_training(p,a,s,seal)
            ev.announce(parallel_complete=p.name)

if __name__=='__main__': main()
