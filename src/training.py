"""Training core shared by S, T and H. The only arm-specific parameter is beta."""
from __future__ import annotations
import contextlib, gc, json, math, os, random, sys, time
from pathlib import Path
import numpy as np
import torch
from .common import ROOT, DATA, CONFIG, CHECKS, LOCKS, RUNS, params, read, lines, save, dump, sha, sha_bytes, hashes, validate_hashes, announce, now
from .data import Prompt
from .tree import Tree
from .model import initial, adapter_load, store_adapter, set_seed, cleanup, device_report
from .infer import Predictor, synchronize

def pilot_rows(key):
    train={r['id']:r for r in lines(DATA/'train.jsonl')}
    return [train[i] for i in read(DATA/'pilot_ids.json')[key]]

def encoded(rows,prompt):
    result=[]
    for start in range(0,len(rows),128):
        part=rows[start:start+128]
        texts=[prompt.render(r['text']) for r in part]
        prefixes=prompt.tok(texts,add_special_tokens=False,truncation=False,return_attention_mask=False)['input_ids']
        for r,prefix in zip(part,prefixes):
            result.append((r['id'],prefix,r['label_id']))
    return result

def logits_for(model,prompt,batch,device):
    """Right-pad only after each target. Causality excludes all padding from loss."""
    width=prompt.max_new
    seqs=[p+prompt.suffixes[y][:-1] for _,p,y in batch]
    L=max(len(s) for s in seqs)
    assert L+1<=model.config.max_position_embeddings
    ids=torch.tensor([s+[prompt.tok.pad_token_id]*(L-len(s)) for s in seqs],dtype=torch.long,device=device)
    idx=torch.tensor([len(p)-1 for _,p,y in batch],dtype=torch.long,device=device)
    labels=torch.tensor([y for _,p,y in batch],dtype=torch.long,device=device)
    # PEFT has installed the trainable q_proj/v_proj modules inside this decoder.
    lm=model.get_base_model() if hasattr(model,'get_base_model') else model
    hidden=lm.model(input_ids=ids,use_cache=False,return_dict=True).last_hidden_state
    offsets=idx[:,None]+torch.arange(width,device=device)[None,:]
    needed=hidden[torch.arange(len(seqs),device=device)[:,None],offsets]
    return lm.lm_head(needed).float(),labels

def lr_for(step,total,cfg):
    """One-based update. Reach the peak at ceil(0.05*N), linearly decay to 0 after N."""
    warmup=math.ceil(cfg['warmup_ratio']*total)
    if step<=warmup:
        return cfg['learning_rate']*step/max(1,warmup)
    return cfg['learning_rate']*(total-step+1)/max(1,total-warmup+1)

class Trainer:
    def __init__(self,arm,prompt,device='cuda',micro=None):
        self.cfg=cfg=params()
        self.arm=arm
        self.beta=cfg['beta'][arm]
        self.device=torch.device(device)
        path=initial(device)
        self.model=adapter_load(path,trainable=True,device=device)
        self.prompt=prompt
        self.tree=Tree(prompt.suffixes,device)
        self.micro=micro or cfg['micro_batch']
        self.trainable=[p for p in self.model.parameters() if p.requires_grad]
        self.optim=torch.optim.AdamW(self.trainable,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        self.init_sha=sha(path/'adapter_model.safetensors')
        set_seed(cfg['train_seed'])

    def update(self,batch,step,total):
        self.model.train()
        lr=lr_for(step,total,self.cfg)
        for group in self.optim.param_groups:
            group['lr']=lr
        self.optim.zero_grad(set_to_none=True)
        acc=[]
        synchronize(self.device)
        start=time.perf_counter()
        for j in range(0,len(batch),self.micro):
            part=batch[j:j+self.micro]
            z,y=logits_for(self.model,self.prompt,part,self.device)
            loss,aux=self.tree.loss(z,y,self.beta)
            (loss*(len(part)/len(batch))).backward()
            acc.append(aux)
            del z,loss,aux
        norm=torch.nn.utils.clip_grad_norm_(self.trainable,self.cfg['max_grad_norm'],error_if_nonfinite=True)
        if step==1:
            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in self.trainable):
                raise RuntimeError('missing or nonfinite LoRA gradients')
            if not norm>0:
                raise RuntimeError('zero gradient')
            if any(p.grad is not None for p in self.model.parameters() if not p.requires_grad):
                raise RuntimeError('base model gradient')
        self.optim.step()
        stat=torch.cat(acc).mean(0).tolist()
        synchronize(self.device)
        seconds=time.perf_counter()-start
        return dict(step=step,n=len(batch),lr=lr,loss=stat[0],tree=stat[1],legal=stat[2],gold_m=stat[3:],
            grad_norm=float(norm),seconds=seconds,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
            reserved_MiB=torch.cuda.max_memory_reserved()/2**20,ids=[x[0] for x in batch])

    def checkpoint(self,path,step,identity,history):
        from peft import get_peft_model_state_dict
        # Only this program's own checkpoint is restored, using weights_only=True.
        state=dict(adapter={k:v.detach().cpu() for k,v in get_peft_model_state_dict(self.model).items()},
            optimizer=self.optim.state_dict(),step=step,identity=identity,history=history,torch_cpu=torch.get_rng_state(),
            torch_gpu=torch.cuda.get_rng_state(),python_rng=random.getstate(),
            numpy_rng=(lambda x: [x[0],x[1].tolist(),*x[2:]])(np.random.get_state()))
        tmp=path.with_suffix('.writing')
        torch.save(state,tmp)
        tmp.replace(path)

    def restore(self,path,identity):
        from peft import set_peft_model_state_dict
        state=torch.load(path,map_location='cpu',weights_only=True)
        if state['identity']!=identity:
            raise ValueError('incompatible checkpoint or training order')
        result=set_peft_model_state_dict(self.model,state['adapter'])
        if result.unexpected_keys or any('lora_' in k for k in result.missing_keys):
            raise ValueError('adapter key mismatch')
        self.optim.load_state_dict(state['optimizer'])
        random.setstate(state['python_rng'])
        n=state['numpy_rng']
        np.random.set_state((n[0],np.asarray(n[1],np.uint32),*n[2:]))
        torch.set_rng_state(state['torch_cpu'])
        torch.cuda.set_rng_state(state['torch_gpu'])
        assert state['step']==len(state['history'])
        return state['history']

def run_arm(arm):
    from .protocol import check_train_lock
    cfg=params()
    lock=check_train_lock()
    if (LOCKS/'test_protocol.json').exists():
        raise RuntimeError('training sealed')
    path=RUNS/arm
    path.mkdir(parents=True,exist_ok=True)
    if (path/'training.json').exists():
        raise RuntimeError(f'{arm} training already finished')
    rows=lines(DATA/'selected.jsonl')
    prompt=Prompt()
    samples=encoded(rows,prompt)
    b=cfg['effective_batch']
    total=math.ceil(len(samples)/b)
    assert total==lock['updates'] and len(samples)==lock['n_train']
    cleanup()
    torch.cuda.reset_peak_memory_stats()
    trainer=Trainer(arm,prompt)
    ident=dict(arm=arm,beta=trainer.beta,protocol=sha(LOCKS/'train_protocol.json'),init=trainer.init_sha,
        order=sha(DATA/'selected.jsonl'),total=total,seed=cfg['train_seed'],device=device_report())
    save(path/'identity.json',ident,immutable=True)
    ckpt=path/'resume.pt'
    history=trainer.restore(ckpt,ident) if ckpt.exists() else []
    log=path/'updates.jsonl'
    if log.exists():
        log.replace(path/f'updates_before_resume_{time.time_ns()}.jsonl')
    announce(phase='train',arm=arm,resume=len(history),total=total,init=trainer.init_sha)
    t0=time.perf_counter()
    with log.open('x',encoding='utf-8',newline='\n') as f:
        for rec in history:f.write(dump(rec)+'\n')
        for k in range(len(history),total):
            batch=samples[k*b:(k+1)*b]
            rec=trainer.update(batch,k+1,total)
            rec['utc']=now()
            history.append(rec)
            f.write(dump(rec)+'\n')
            f.flush()
            if (k+1)%25==0 or k+1==total:
                trainer.checkpoint(ckpt,k+1,ident,history)
            if k<3 or (k+1)%20==0 or k+1==total:
                recent=history[-20:]
                announce(phase='train',arm=arm,step=k+1,total=total,n=rec['n'],loss=np.mean([v['loss'] for v in recent]),
                    grad=rec['grad_norm'],s_per_update=np.mean([v['seconds'] for v in recent]),peak_MiB=rec['peak_MiB'])
    elapsed=time.perf_counter()-t0
    assert [i for h in history for i in h['ids']]==[r['id'] for r in rows]
    store_adapter(trainer.model,path/'adapter')
    summary=dict(**ident,files=hashes([*list((path/'adapter').glob('*')),log,path/'identity.json']),
        completed=now(),updates=len(history),n=sum(r['n'] for r in history),last_batch=history[-1]['n'],
        compute_s=sum(r['seconds'] for r in history),latest_wall_s=elapsed,peak_MiB=max(r['peak_MiB'] for r in history),
        mean_first20=float(np.mean([r['loss'] for r in history[:20]])),mean_last20=float(np.mean([r['loss'] for r in history[-20:]])))
    save(path/'training.json',summary,immutable=True)
    announce(phase='trained',arm=arm,updates=len(history),n=len(rows),peak_MiB=summary['peak_MiB'],time_s=summary['compute_s'])
    del trainer
    cleanup()
