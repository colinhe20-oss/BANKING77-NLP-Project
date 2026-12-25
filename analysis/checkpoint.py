"""Inspect the latest training checkpoint on CPU. Never resume or mutate the job."""
import argparse
from pathlib import Path
import os,json,hashlib
import torch

ROOT=Path(__file__).resolve().parents[1]
def get(p):return json.loads(p.read_bytes())
def check(a):
    folder=ROOT/'runs'/a
    f=folder/'resume.pt'
    state=torch.load(f,weights_only=True,map_location='cpu')
    step=state['step']
    meta=get(folder/'identity.json')
    assert state['identity']==meta
    assert state['identity']['protocol']==hashlib.sha256((ROOT/'locks/train_protocol.json').read_bytes()).hexdigest()
    assert state['identity']['order']==hashlib.sha256((ROOT/'data/selected.jsonl').read_bytes()).hexdigest()
    history=state['history']
    assert step==len(history)
    records=(folder/'updates.jsonl').read_bytes().splitlines()
    assert history==[json.loads(r) for r in records[:step]]
    assert sum(t['n'] for t in history)==min(16*step,9003)
    for k in ['python_rng','numpy_rng','torch_cpu','torch_gpu']: assert len(state[k])>0
    assert len(state['adapter'])==len(state['optimizer']['state'])==112
    assert all(torch.isfinite(p).all() for p in state['adapter'].values())
    assert all(float(v['step'])==step and torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() for v in state['optimizer']['state'].values())
    out=dict(arm=a,steps=step,examples=sum(t['n'] for t in history),adapters=112,optimizer_slots=112,
             matched_log=True,rng_state_present=True,weights_only_cpu_read=True)
    if step==meta['total']:
        from safetensors.torch import load_file
        disk=load_file(str(folder/'adapter/adapter_model.safetensors'),device='cpu')
        assert sorted(disk)==sorted(state['adapter'])
        assert all(torch.equal(v,disk[k]) for k,v in state['adapter'].items())
        out['equal_to_final_adapter']=True
    path=ROOT/'checks'/f'cpu_checkpoint_{a}_{step}.json'
    path.write_bytes((json.dumps(out,indent=2)+'\n').encode())
    print(json.dumps(out))
if __name__=='__main__':
    assert __debug__
    arg=argparse.ArgumentParser()
    arg.add_argument('arms',nargs='+',choices=['S','T','H'])
    for a in arg.parse_args().arms: check(a)
