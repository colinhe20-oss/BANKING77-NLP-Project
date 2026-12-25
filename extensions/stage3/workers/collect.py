"""Collect a single 18-run study from two disjoint workers. No GPU execution."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time

from src.common import ROOT, DATA, announce, lines, read, save, sha, now
from ..prepare import RUNS, fingerprint
from ..pipeline import partition

def ssh(host):
    name,port=host.rsplit(':',1)
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*',name) or not 0<int(port)<65536:
        raise ValueError('invalid destination')
    return ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12',
            '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','-p',port,name]


def command(host,folder,cmd):
    return ssh(host)+['cd '+shlex.quote(folder+'/extensions/stage3/runs')+' && '+cmd]


def download(host,folder,stage,files,offer=False):
    # A closed allowlist. Never extract remote links or unrelated project files.
    wanted=set(files)
    if not wanted:
        return
    cmd='tar -czf - -- '+shlex.join(sorted(wanted))
    if offer: cmd='cd ../cooperation/offer && '+cmd
    with subprocess.Popen(command(host,folder,cmd),stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout,mode='r|gz') as archive:
                for entry in archive:
                    if entry.name not in wanted or not entry.isfile() or entry.size>512*2**20:
                        raise ValueError(entry.name)
                    dest=stage/entry.name
                    assert dest.resolve().is_relative_to(stage.resolve()) and not dest.is_symlink()
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    part=dest.with_suffix(dest.suffix+'.incoming')
                    assert not part.is_symlink()
                    with archive.extractfile(entry) as f, part.open('wb') as out:
                        shutil.copyfileobj(f,out,2**20)
                    if part.stat().st_size!=entry.size:
                        raise IOError(entry.name)
                    part.replace(dest)
                    wanted.remove(entry.name)
            while proc.stdout.read(65536):
                pass
        finally:
            proc.stdout.close()
        if proc.wait()!=0 or wanted:
            raise IOError('incomplete transfer')


def copy_worker(role,host,folder,stage,seal):
    from ..evaluate import schedule,folder_for,fetch
    from ..train import validate_training
    jobs=partition(role)
    marker='worker_'+role+'.json'
    receipt=stage/marker
    if not receipt.exists():
        raw=subprocess.check_output(command(host,folder,
            'if test -s '+marker+'; then cat '+marker+'; else echo pending; fi'),timeout=60)
        if raw.strip()==b'pending':
            return False
        info=json.loads(raw)
    else:
        info=read(receipt)
    assert info['worker']==role and info['protocol']==seal and info['deterministic']
    assert info['assigned']==[p.name for a,s,p in jobs] and info['jobs']==len(jobs)
    assert info['gpu'].endswith('RTX '+role)
    truth={s:lines(DATA/(s+'.jsonl')) for s in ('test','validation')}
    for arm,seed,run in jobs:
        path=stage/run.name
        train_files=['training.json','identity.json','updates.jsonl','adapter/adapter_config.json',
                     'adapter/adapter_model.safetensors','adapter/README.md']
        files=[path/f for f in train_files]
        for split,name,mode,m in schedule():
            dest=folder_for(path,split,name,mode)
            files.extend(dest/f for f in ('identity.json','summary.json','preds.jsonl'))
        download(host,folder,stage,[f.relative_to(stage).as_posix() for f in files if not f.exists()])
        model=validate_training(path,arm,seed,seal)
        assert model['device']['uuid']==info['uuid'] and model['torch']==info['torch']
        n=0
        for split,name,mode,m in schedule():
            dest=folder_for(path,split,name,mode)
            summary=read(dest/'summary.json')
            if summary['device']['uuid']!=info['uuid']:
                audit=summary['execution']
                from .third_plan import QUEUE
                assert name!='original' and split=='test' and mode=='P'
                assert audit['backend']=='cross_checked' and audit['reference_uuid']==info['uuid']
                assert audit['cross_max']<=1e-4 and audit['cross_checks']>=62
                if run.name=='T_s42':
                    assert role=='4090' and summary['device']['uuid']==read(RUNS.parent/'checks/launch.json')['3090']['worker']['uuid']
                else:
                    third=read(RUNS.parent/'checks/third_device.json')
                    assert run.name in QUEUE and third['protocol']==seal and summary['device']['uuid']==third['uuid']
            assert read(dest/'identity.json')==summary['identity']
            n+=len(fetch(path,split,name,mode,m,seal,model['adapter_sha'],truth[split]))
        assert n==26640
        announce(verified=run.name,records=n,worker=role)
    save(receipt,info,immutable=True)
    return True

def main():
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES') not in ('','-1'):
        raise RuntimeError('Use CPU with assertions enabled')
    ap=argparse.ArgumentParser()
    ap.add_argument('--host4090',required=True)
    ap.add_argument('--host3090',required=True)
    ap.add_argument('--folder',required=True)
    ap.add_argument('--wait-hours',type=float,default=0.)
    args=ap.parse_args()
    if not re.fullmatch('banking77_stage3_[0-9a-f]{12}',args.folder):
        raise ValueError(args.folder)
    workers={'4090':args.host4090,'3090':args.host3090}
    assert len(set(workers.values()))==2
    one,two,full=[set(partition(r)) for r in ('4090','3090','all')]
    assert not one & two and one | two == full and len(full)==18
    seal=fingerprint()
    stage=ROOT/'.codex-tmp'/'stage3'/seal/'runs'
    assert stage.resolve().is_relative_to(ROOT.resolve()) and not stage.is_symlink()
    deadline=time.time()+3600*args.wait_hours
    ready=set()
    if not RUNS.exists():
        stage.mkdir(parents=True,exist_ok=True)
        while True:
            for role,host in workers.items():
                if role in ready:
                    continue
                try:
                    if copy_worker(role,host,args.folder,stage,seal):
                        ready.add(role)
                except (OSError,tarfile.TarError,subprocess.SubprocessError) as e:
                    announce(connection_or_transfer=str(e),worker=role)
            announce(collected=sorted(ready),pending=sorted(set(workers)-ready))
            if len(ready)==2:
                break
            if time.time()>=deadline:
                raise SystemExit('unfinished workers; rerun to continue')
            time.sleep(300)
        records=[read(stage/('worker_'+r+'.json')) for r in workers]
        assert len({r['uuid'] for r in records})==2 and len({r['torch'] for r in records})==1
        assert {p.name for p in stage.iterdir() if p.is_dir()}=={p.name for a,s,p in full}
        save(stage/'completed.json',dict(protocol=seal,when=now(),jobs=18,workers=records))
        if RUNS.exists() or RUNS.is_symlink() or not RUNS.resolve().is_relative_to(ROOT.resolve()):
            raise FileExistsError(RUNS)
        stage.rename(RUNS)
    receipt=read(RUNS/'completed.json')
    assert receipt['protocol']==seal and receipt['jobs']==18 and len(receipt['workers'])==2
    for module,flags in [('extensions.stage3.analyze',[]),('extensions.stage3.sync',[]),
                         ('extensions.stage3.verify',['--final','--update-manifest']),
                         ('analysis.verify_delivery',['--check'])]:
        subprocess.run([sys.executable,'-B','-m',module,*flags],cwd=ROOT,check=True)
    announce(phase='merged_and_verified',jobs=18,predictions=479520)


if __name__=='__main__':
    main()
