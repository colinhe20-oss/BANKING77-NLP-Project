"""Run on a free remote Linux GPU. Always address it by UUID."""
import argparse, os, subprocess, sys
from contextlib import contextmanager
from src.common import save, read, now, announce
from .prepare import HERE, CFG, RUNS, fingerprint


@contextmanager
def exclusive():
    if sys.platform!='linux' or not __debug__:
        raise RuntimeError('Remote Linux only. Do not disable assertions.')
    import fcntl
    uuid=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not uuid.startswith('GPU-') or ',' in uuid:
        raise RuntimeError('Select exactly one GPU by UUID')
    with (HERE/'.run.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        if uuid in active.split():
            raise RuntimeError('GPU already in use')
        yield


def partition(role):
    # Keep seed 42/43 intact. The four cells of the factorial experiment
    # are always measured on the same machine within each seed.
    if role not in ('all','4090','3090'):
        raise ValueError(role)
    jobs=[]
    for seed in CFG['seeds']:
        for arm in CFG['arms']:
            owner='4090' if seed==42 or (seed==44 and arm in ('T','Pair','Remap','PairRemap')) else '3090'
            if role in ('all',owner):
                jobs.append((arm,seed,RUNS/f'{arm}_s{seed}'))
    return jobs


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['pilot','train','eval','all'])
    ap.add_argument('--worker',choices=['all','4090','3090'],default='all')
    args=ap.parse_args()
    with exclusive():
        os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        import torch
        torch.use_deterministic_algorithms(True)
        from src.model import device_report,cleanup
        from .checks import gpu
        from .train import train,validate_training
        from .evaluate import evaluate
        seal=fingerprint()
        dev=device_report()
        if args.worker!='all' and not dev['name'].endswith('RTX '+args.worker):
            raise RuntimeError('worker GPU mismatch')
        stamp=HERE/'pilot'/seal[:12]/dev['uuid']/'passed.json'
        if args.action=='pilot':
            gpu(seal)
            return
        pilot=read(stamp)
        assert pilot['protocol']==seal and pilot['resume_verified'] and set(pilot['checks'])==set(CFG['arms'])
        assert pilot['device']['torch']==dev['torch']
        jobs=partition(args.worker)
        identity=dict(protocol=seal,gpu=dev['name'],torch=dev['torch'],uuid=dev['uuid'],
                      worker=args.worker,deterministic=True,assigned=[p.name for a,s,p in jobs])
        save(RUNS/'identity.json',identity,immutable=True)
        announce(**identity)
        for arm,seed,folder in jobs:
            if args.action!='eval':
                train(arm,seed,folder,seal)
            validate_training(folder,arm,seed,seal)
            cleanup()
            announce(phase='verified_training',run=folder.name)
        if args.action=='train':
            return
        for arm,seed,folder in jobs:
            evaluate(folder,arm,seed,seal)
            cleanup()
        marker='completed.json' if args.worker=='all' else 'worker_'+args.worker+'.json'
        save(RUNS/marker,dict(**identity,when=now(),jobs=len(jobs)))
        announce(phase='stage3_raw_complete' if args.worker=='all' else 'worker_complete',jobs=len(jobs))


if __name__=='__main__':
    main()
