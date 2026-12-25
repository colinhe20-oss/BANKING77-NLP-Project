"""Relay only the frozen adapter and the six perturbation outputs, via local CPU."""
import argparse,subprocess,time,tarfile
from pathlib import Path
from .collect import ssh,command,download
from src.common import ROOT,save,read,sha,announce
from ..prepare import fingerprint

def push(host,folder,base,names,target,seal,marker='ready.json'):
    dest=folder+'/extensions/stage3/cooperation/'+target
    save(base/'ready.json',dict(protocol=seal,files={k:sha(base/k) for k in names}))
    cmd=f'umask 077 && mkdir -p {dest} && cd {dest} && test ! -e {marker} && tar -xzf - && mv ready.tmp {marker}'
    with subprocess.Popen(ssh(host)+[cmd],stdin=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdin,mode='w|gz') as tar:
            for n in names:
                tar.add(base/n,arcname=n,recursive=False)
            tar.add(base/'ready.json',arcname='ready.tmp')
        proc.stdin.close()
        if proc.wait()!=0: raise RuntimeError('relay upload failed')


def main():
    import re
    ap=argparse.ArgumentParser()
    for arg in ['host4090','host3090','folder']: ap.add_argument('--'+arg,required=True)
    a=ap.parse_args()
    assert re.fullmatch('banking77_stage3_[0-9a-f]{12}',a.folder)
    seal=fingerprint()
    stage=ROOT/'.codex-tmp'/'stage3'/seal/'relay'
    src,dst=a.host4090,a.host3090
    def has(host,path):
        return subprocess.check_output(command(host,a.folder,'if test -s ../cooperation/'+path+'; then echo ok; fi'),timeout=50).strip()==b'ok'
    if not has(dst,'offer/ready.json'):
        names=['T_s42/'+f for f in ['training.json','identity.json','updates.jsonl','adapter/adapter_model.safetensors','adapter/adapter_config.json']]
        download(src,a.folder,stage,names)
        tr=read(stage/names[0])
        assert tr['protocol']==seal and sha(stage/names[3])==tr['adapter_sha']
        assert sha(stage/names[4])==tr['adapter_config'] and sha(stage/names[2])==tr['history_sha']
        push(dst,a.folder,stage,names,'offer',seal)
        announce(sent='T_s42',adapter=tr['adapter_sha'])
    if not has(dst,'offer/finished.json'): return False
    if has(src,'returned/ready.json'): return True
    base=stage/'results'
    names=[f'T_s42/eval/test/{n}{i}/P/{f}' for n in ['code','row'] for i in (1,2,3)
           for f in ['identity.json','summary.json','preds.jsonl']]
    download(dst,a.folder,base,names,offer=True)
    for n in names[1::3]:
        info=read(base/n)
        assert info['identity']['protocol']==seal
        assert info['sha256']==sha((base/n).with_name('preds.jsonl'))
    push(src,a.folder,base,names,'returned',seal)
    announce(relayed=18480)
    return True

if __name__=='__main__':
    for i in range(240):
        try:
            if main(): break
        except (OSError,subprocess.SubprocessError,tarfile.TarError,RuntimeError) as e:
            announce(retry=str(e))
        time.sleep(180)
