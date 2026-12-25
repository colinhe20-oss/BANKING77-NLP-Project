"""Wait for the original worker's final training receipt and evaluation-only phase."""
import os,sys,signal,time,subprocess
from pathlib import Path
from src.common import read,lines,announce,sha
from ..prepare import RUNS,fingerprint
from ..pipeline import partition


def identity(pid,role):
    f=Path('/proc')/str(pid)
    cmd=(f/'cmdline').read_bytes().split(b'\0')
    assert cmd[1:7]==[b'-B',b'-u',b'-m',b'extensions.stage3.pipeline',b'all',b'--worker']
    assert cmd[7]==role.encode() and (f/'cwd').resolve()==Path.cwd()
    return (f/'stat').read_text().split()[21]


def main(role,pid):
    assert __debug__
    jobs=partition(role)
    ident=read(RUNS/'identity.json')
    assert ident['worker']==role and ident['assigned']==[f.name for a,s,f in jobs]
    assert ident['protocol']==fingerprint()
    stamp=identity(pid,role)
    announce(waiting=role,pid=pid,only_after_training=True)
    first=jobs[0][2]/'eval/validation/original/G/identity.json'
    while not first.exists():
        time.sleep(5)
        assert identity(pid,role)==stamp
    # The existing all-in-one process has entered evaluate(), after all training jobs.
    from ..train import validate_training
    for a,s,p in jobs:
        info=validate_training(p,a,s,ident['protocol'])
        assert info['device']['uuid']==ident['uuid']
    assert read(first)['run']==jobs[0][2].name
    reports=[l for l in Path('official.log').read_text().splitlines() if '"phase":"verified_training"' in l]
    assert all(any('"run":"'+p.name+'"' in l for l in reports) for a,s,p in jobs)
    assert not (RUNS/f'worker_{role}.json').exists()
    assert identity(pid,role)==stamp
    announce(all_training_verified=len(jobs),handoff_from_evaluation=pid)
    os.kill(pid,signal.SIGTERM)
    while Path(f'/proc/{pid}').exists(): time.sleep(1)
    time.sleep(3)
    args=[sys.executable,'-B','-u','-m']
    result=subprocess.run(args+['extensions.stage3.workers.fast_eval',role])
    if result.returncode:
        announce(fallback='original evaluation',error=result.returncode)
        time.sleep(4)
        subprocess.run(args+['extensions.stage3.pipeline','eval','--worker',role],check=True)


if __name__=='__main__': main(sys.argv[1],int(sys.argv[2]))
