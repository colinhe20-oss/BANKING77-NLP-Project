"""Forward verified checkpoints and return perturbation predictions to their owners."""
import argparse,re,time,subprocess,tarfile
from .collect import ssh,command,download
from .relay import push
from .third_plan import QUEUE
from ..prepare import fingerprint,HERE
from ..pipeline import partition
from src.common import ROOT,read,sha,announce

def main():
    ap=argparse.ArgumentParser()
    for key in ('host4090','host3090','folder','third','remote'):
        ap.add_argument('--'+key,required=True)
    a=ap.parse_args()
    seal=fingerprint()
    assert all(re.fullmatch('banking77_stage3_[0-9a-f]{12}',f) for f in (a.folder,a.remote))
    owner={p.name:h for k,h in [('4090',a.host4090),('3090',a.host3090)] for _,_,p in partition(k)}
    assert len(set(QUEUE))==len(QUEUE) and 'T_s42' not in QUEUE
    root=ROOT/'.codex-tmp'/'stage3'/seal/'third'
    def scan(h,f):
        cmd="find . ../cooperation -maxdepth 3 -type f \\( -name training.json -o -name 'in_*.json' -o -name 'done_*.json' -o -name ready.json \\)"
        return set(subprocess.check_output(command(h,f,cmd),timeout=60,text=True).splitlines())
    for _ in range(650):
        try:
            gpu=scan(a.third,a.remote)
            hosts={h:scan(h,a.folder) for h in set(owner.values())}
            pending=[]
            for r in QUEUE:
                h=owner[r]
                if f'../cooperation/return_{r}/ready.json' in hosts[h]:continue
                pending.append(r)
                if f'../cooperation/offer/done_{r}.json' in gpu:
                    dest=root/'output'/r
                    files=[f'{r}/eval/test/{n}{i}/P/{f}' for n in ('code','row') for i in (1,2,3)
                           for f in ('identity.json','summary.json','preds.jsonl')]
                    download(a.third,a.remote,dest,files,offer=True)
                    for f in files[1::3]:
                        d=read(dest/f)
                        assert d['identity']['protocol']==seal and d['identity']['run']==r
                        assert d['device']['uuid']==read(HERE/'checks/third_device.json')['uuid']
                        assert sha((dest/f).with_name('preds.jsonl'))==d['sha256']
                    push(h,a.folder,dest,files,'return_'+r,seal)
                    announce(returned=r)
                elif f'../cooperation/offer/in_{r}.json' not in gpu and f'./{r}/training.json' in hosts[h]:
                    dest=root/'input'/r
                    files=[r+'/'+s for s in ('training.json','identity.json','updates.jsonl','adapter/adapter_model.safetensors','adapter/adapter_config.json')]
                    download(h,a.folder,dest,files)
                    t=read(dest/files[0])
                    assert t['protocol']==seal and t['steps']==563 and t['n']==9003
                    assert all(t[k]==sha(dest/f) for k,f in zip(('history_sha','adapter_sha','adapter_config'),files[2:]))
                    push(a.third,a.remote,dest,files,'offer',seal,'in_'+r+'.json')
                    announce(sent=r)
            if not pending:
                announce(all_returned=len(QUEUE))
                return
        except (OSError,tarfile.TarError,subprocess.SubprocessError,RuntimeError) as e:
            announce(retry=str(e))
        time.sleep(120)

if __name__=='__main__': main()
