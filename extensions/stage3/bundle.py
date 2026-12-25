"""Stream a minimal frozen deployment to an empty remote folder over OpenSSH."""
import argparse, re, subprocess, tarfile
from src.common import ROOT, DATA, read
from .prepare import PLAN, HERE, fingerprint


def paths():
    files={ROOT/p for p in read(PLAN/'inputs.json')}
    files.update([ROOT/'extensions/__init__.py',ROOT/'requirements.txt',DATA/'tokens.json',
                  PLAN/'inputs.json',*HERE.glob('*.py')])
    files.update(HERE.glob('*.sh'))
    for f in sorted(files):
        if not f.is_file() or f.is_symlink() or not f.resolve().is_relative_to(ROOT):
            raise ValueError(f)
        yield f


def deploy(host,port,same_school):
    seal=fingerprint()
    files=list(paths())
    print('release',seal,'files',len(files),'bytes',sum(x.stat().st_size for x in files),flush=True)
    if not host:
        return
    if not re.fullmatch(r'[a-zA-Z0-9_][a-zA-Z0-9_.@-]*',host) or not 0<port<65536:
        raise ValueError('invalid SSH destination')
    if same_school and host!='zju-gpu-hkl':
        raise ValueError('wrong school host')
    root='banking77_stage3_'+seal[:12]
    cmd=f'umask 077 && mkdir {root} && cd {root} && '
    if same_school:
        cmd+='ln -s ../nlp_banking77/assets assets && ln -s ../nlp_banking77/.venv .venv && '
        files=[f for f in files if 'assets' not in f.relative_to(ROOT).parts]
    cmd+='tar -xf - && echo '+root
    ssh=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15']
    if port!=22:
        ssh.extend(['-p',str(port)])
    with subprocess.Popen(ssh+[host,cmd],stdin=subprocess.PIPE) as proc:
        with tarfile.open(mode='w|',fileobj=proc.stdin) as stream:
            for f in files:
                stream.add(f,arcname=f.relative_to(ROOT).as_posix(),recursive=False)
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError('deployment failed')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--host')
    ap.add_argument('--port',type=int,default=22)
    ap.add_argument('--school',action='store_true')
    args=ap.parse_args()
    deploy(args.host,args.port,args.school)
