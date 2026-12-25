"""Stage-3 GPU-only trainer. Pilot and official checkpoints never share paths."""
import random, time
import numpy as np
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from src.common import read, lines, sha, save, save_lines, announce, params, now
from src.model import adapter_load, store_adapter, set_seed, device_report, cleanup
from src.training import lr_for
from src.tree import Tree
from src.data import Prompt
from .prepare import CFG, PLAN, WEIGHT, init, order
from .mapping import encode_rows
from .losses import batch_loss


def checkpoint(path,model,opt,history,identity):
    state = np.random.get_state()
    tmp = path.with_suffix('.writing')
    torch.save(dict(identity=identity,history=history,adapter=get_peft_model_state_dict(model),
         optimizer=opt.state_dict(),python=random.getstate(),numpy=(state[0],state[1].tolist(),*state[2:]),
         cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state()),tmp)
    tmp.replace(path)


def restart(path,model,opt,identity):
    ck = torch.load(path,map_location='cpu',weights_only=True)
    if ck['identity'] != identity:
        raise ValueError('checkpoint protocol mismatch')
    res=set_peft_model_state_dict(model,ck['adapter'])
    assert not res.unexpected_keys and not any('lora_' in k for k in res.missing_keys)
    opt.load_state_dict(ck['optimizer'])
    random.setstate(ck['python'])
    ns=ck['numpy']
    np.random.set_state((ns[0],np.asarray(ns[1],np.uint32),*ns[2:]))
    torch.set_rng_state(ck['cpu'])
    torch.cuda.set_rng_state(ck['gpu'])
    return ck['history']


def validate_training(folder, arm, seed, seal):
    s=read(folder/'training.json')
    assert (s['arm'],s['seed'],s['protocol'])==(arm,seed,seal)
    assert s['steps']==563 and s['n']==9003
    assert s['adapter_sha']==sha(folder/'adapter/adapter_model.safetensors')
    assert s['adapter_config']==sha(folder/'adapter/adapter_config.json')
    assert s['history_sha']==sha(folder/'updates.jsonl')
    rows=lines(folder/'updates.jsonl')
    assert len(rows)==563 and len(rows[-1]['ids'])==11
    assert all(x['step']==i+1 and np.isfinite([x['loss'],x['norm']]).all() for i,x in enumerate(rows))
    assert [uid for x in rows for uid in x['ids']]==[r['id'] for r in lines(order(seed))]
    return s


def train(arm,seed,folder,seal,pilot_steps=0,stop_at=None):
    cfg=params()
    micro=CFG['micro']
    assert arm in CFG['arms'] and seed in CFG['seeds'] and micro in (1,2,4)
    assert bool(pilot_steps)==('pilot' in folder.parts)
    if (folder/'training.json').exists():
        if not pilot_steps:
            return validate_training(folder,arm,seed,seal)
        raise FileExistsError(folder)
    cleanup()
    dev=device_report()
    assert dev['bf16_supported']
    recipe=read(PLAN/f'seed_{seed}.json')
    prompt=Prompt()
    rows=lines(order(seed))
    if pilot_steps:
        rows=rows[:pilot_steps*16-5]
    samples=encode_rows(prompt,rows,recipe,arm,read(WEIGHT)['weights'])
    assert max(len(t)+3 for _,t,*_ in samples)<=cfg['sequence_cap']
    total=(len(samples)+15)//16
    identity=dict(protocol=seal,arm=arm,seed=seed,init=sha(init(seed)/'adapter_model.safetensors'),
                  order=sha(order(seed)),micro=micro,steps=total,gpu=dev['name'],torch=dev['torch'])
    save(folder/'identity.json',identity,immutable=True)
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    model=adapter_load(init(seed),trainable=True)
    tree=Tree(prompt.suffixes,device='cuda')
    trainable=[v for v in model.parameters() if v.requires_grad]
    opt=torch.optim.AdamW(trainable,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    path=folder/'resume.pt'
    history=restart(path,model,opt,identity) if path.exists() else []
    assert [i for row in history for i in row['ids']]==[r[0] for r in samples[:len(history)*16]]
    announce(phase='train',arm=arm,seed=seed,resume=len(history),total=total)
    for k in range(len(history),total):
        step=k+1
        start=time.perf_counter()
        batch=samples[16*k:16*step]
        lr=lr_for(step,563,cfg)
        for group in opt.param_groups:
            group['lr']=lr
        opt.zero_grad(set_to_none=True)
        stat=torch.zeros(3,device='cuda')
        for j in range(0,len(batch),micro):
            part=batch[j:j+micro]
            loss,aux=batch_loss(model,prompt,tree,part,'cuda')
            (loss*(len(part)/len(batch))).backward()
            stat[0]+=loss.detach()*len(part)
            stat[1:]+=aux.sum(0)
        norm=torch.nn.utils.clip_grad_norm_(trainable,cfg['max_grad_norm'],error_if_nonfinite=True)
        opt.step()
        vals=(stat/len(batch)).tolist()
        assert np.isfinite(vals).all()
        history.append(dict(step=step,lr=lr,ids=[r[0] for r in batch],loss=vals[0],tree=vals[1],
            margin=vals[2],norm=norm.item(),n_neg=sum(r[3]>=0 for r in batch),
            seconds=time.perf_counter()-start))
        if step%CFG['save_steps']==0 or step==total or step==stop_at:
            checkpoint(path,model,opt,history,identity)
            save_lines(folder/'updates.jsonl',history)
        if step==1 or step%25==0 or step==total:
            announce(arm=arm,seed=seed,step=step,loss=vals[0],peak_MiB=torch.cuda.max_memory_allocated()/2**20)
        if step==stop_at:
            return
    store_adapter(model,folder/'adapter')
    summary=dict(**identity,n=len(samples),completed=now(),device=dev,
        history_sha=sha(folder/'updates.jsonl'),adapter_sha=sha(folder/'adapter/adapter_model.safetensors'),
        adapter_config=sha(folder/'adapter/adapter_config.json'),peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        compute_s=sum(x['seconds'] for x in history),n_negative=sum(x['n_neg'] for x in history))
    save(folder/'training.json',summary,immutable=True)
    return summary
