"""Local checks run on CPU only. GPU pilots are restricted to Linux hosts."""
import os, sys, math, tempfile
from pathlib import Path
import torch
from src.common import DATA, read, lines, save, dump, sha, now
from src.tree import Tree
from src.data import Prompt
from .prepare import PLAN, HERE, CFG, IDS, IDENTITY, mapping, order, sample_map, WEIGHT
from .mapping import mapped_prompt, restore, encode_rows
from .losses import objective


def tiny_cpu():
    from types import SimpleNamespace
    from transformers import Qwen3Config,Qwen3ForCausalLM
    from peft import LoraConfig,get_peft_model
    from src.common import params
    from .losses import batch_loss
    torch.manual_seed(42)
    cfg=Qwen3Config(vocab_size=128,hidden_size=64,head_dim=16,intermediate_size=96,
        num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=512,
        attn_implementation='sdpa',tie_word_embeddings=False)
    net=get_peft_model(Qwen3ForCausalLM(cfg).float(),LoraConfig(**params()['lora']))
    net.train()
    net.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    net.config.use_cache=False
    prompt=SimpleNamespace(tok=SimpleNamespace(pad_token_id=0),max_new=3,
                           suffixes=[v['ids'] for v in read(DATA/'tokens.json')['suffixes']])
    tree=Tree(prompt.suffixes)
    batch=[('a',[6,11,26,7],2,3,1.),('b',[6,55,13],76,1,1.),('c',[91,6],12,-1,1.)]
    loss,aux=batch_loss(net,prompt,tree,batch,'cpu')
    loss.backward()
    grads=[p.grad for p in net.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.norm()) for g in grads)>0 and aux[2,1]==0
    assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
    return dict(source='synthetic_tiny_qwen3_cpu',lora_tensors=len(grads),finite=True)


def cpu():
    from .evaluate import summarize
    torch.set_num_threads(2)
    gen = torch.Generator().manual_seed(42)
    tree=Tree([[0,1,3],[0,2,3],[1,0,3]],'cpu')
    z=torch.randn(3,3,7,generator=gen,requires_grad=True)
    other=torch.randn(3,3,7,generator=gen,requires_grad=True)
    y=torch.tensor([0,1,2])
    c=torch.tensor([1,2,-1])
    w=torch.ones(3)
    def explicit(z,other):
        vals=[]
        for i,v in enumerate(y.tolist()):
            base=sum(torch.logsumexp(z[i,j,tree.children[tree.nodes[v,j]]],0)-z[i,j,k]
                     for j,k in enumerate(tree.paths[v]))
            if c[i]>=0:
                def score(x,a):
                    return sum(x[i,j].log_softmax(0)[k] for j,k in enumerate(tree.paths[a]))
                base=base+CFG['alpha']*torch.logaddexp(torch.tensor(0.),CFG['margin']+score(other,c[i])-score(z,v))
            vals.append(base)
        return torch.stack(vals).mean()
    a,aux=objective(tree,z,y,w,other,c)
    b=explicit(z,other)
    ga=torch.autograd.grad(a,(z,other))
    gb=torch.autograd.grad(b,(z,other))
    for u,v in [(a,b),*zip(ga,gb)]:
        torch.testing.assert_close(u,v,rtol=1e-5,atol=1e-5)
    assert ga[1][2].abs().max()==0 and aux[2,1]==0
    assert ga[0][0,1,1]<0 and ga[1][0,1,2]>0
    t=tree.loss(z,y,0.)[0]
    t0=objective(tree,z,y,w,other,c,alpha=0.)[0]
    torch.testing.assert_close(t,t0)
    torch.testing.assert_close(torch.autograd.grad(t,z)[0],torch.autograd.grad(t0,z)[0])
    prompt=Prompt()
    assert mapped_prompt(prompt,IDENTITY).render('test')==prompt.render('test')
    conditions=read(PLAN/'conditions.json')
    assert len(conditions)==7
    for name,m in conditions.items():
        assert mapping(m['code'],m['rows'])==m
        assert (m['code']==list(IDS)) == (not name.startswith('code'))
        assert (m['rows']==list(IDS)) == (not name.startswith('row'))
        for j in IDS:
            p=[float(i==j) for i in IDS]
            r=restore(dict(label_id=j,pred=j,p=p,q=p,scores=p,r=j,q_top=j,valid=True),m)
            k=m['inverse'][j]
            assert r['label_id']==r['pred']==r['q_top']==r['r']==k and r['p'][k]==r['q'][k]==r['scores'][k]==1
        assert restore(dict(label_id=3,pred=-1,valid=False),m)['pred']==-1
        tied=restore(dict(id='tie',label_id=0,pred=0,valid=True,conf=1/77,
                          p=[1/77]*77,latency_ms=1.),m)
        stats=summarize([tied],[tied],'P',m)
        y=m['inverse'][0]
        assert stats['confusion'][y][y]==stats['per_class_f1'][y]==1
    coverage={}
    for seed in CFG['seeds']:
        recipe=read(PLAN/f'seed_{seed}.json')
        rows=lines(order(seed))
        cases={}
        for row in rows:
            m=sample_map('PairRemap',recipe,row['id'])
            assert mapping(m['code'],m['rows'])==m
            assert m['rows']==list(IDS)
            cases.setdefault((m!=IDENTITY,str(row['label_id']) in recipe['pairs']),row)
        assert len(cases)==4
        assert len(recipe['maps'])==4502 and len(recipe['pairs'])==33
        weights=read(WEIGHT)['weights']
        selected=list(cases.values())
        for arm in CFG['arms']:
            batch=encode_rows(prompt,selected,recipe,arm,weights)
            for r,(uid,tok,y,neg,weight) in zip(selected,batch):
                m=sample_map(arm,recipe,uid)
                assert m['inverse'][y]==r['label_id'] and prompt.suffixes[y]==prompt.tokens(f'{y+1:02d}]')
                target=f"[{y+1:02d}] {prompt.mapping[r['label_id']]['display']}"
                assert target in prompt.tok.decode(tok,clean_up_tokenization_spaces=False)
                if neg>=0:
                    assert m['inverse'][neg]==recipe['random' if arm=='Random' else 'pairs'][str(r['label_id'])]
                assert weight==(weights[uid] if arm=='HN_C' else 1)
        coverage[seed]=sum(str(r['label_id']) in recipe['pairs'] for r in rows)
        assert coverage[seed]==4159
    summary=dict(device='cpu',pair_coverage=coverage,conditions=len(conditions),seeds=CFG['seeds'],
                 loss_abs=float((a-b).detach().abs()),grad_max=max(float((u-v).abs().max()) for u,v in zip(ga,gb)),
                 original_matches=True,inputs=sha(PLAN/'inputs.json'),tiny=tiny_cpu())
    print(dump(summary))
    return summary


def gpu(seal):
    if sys.platform!='linux' or not os.getenv('CUDA_VISIBLE_DEVICES','').startswith('GPU-'):
        raise RuntimeError('Pilot requires one explicitly selected remote Linux GPU UUID')
    from .train import train
    from src.model import device_report,cleanup,adapter_load
    from src.infer import Predictor
    import numpy as np
    from safetensors.torch import load_file
    from .evaluate import check_rows
    dev=device_report()
    pilot=HERE/'pilot'/seal[:12]/dev['uuid']
    pilot.mkdir(parents=True,exist_ok=True)
    cpu()
    checks={}
    with tempfile.TemporaryDirectory(dir=pilot) as tmp:
        root=Path(tmp)
        for arm in ['PairRemap','T','Random','HN_C','Pair','Remap']:
            n=13 if arm=='PairRemap' else 2
            result=train(arm,42,root/arm,seal,pilot_steps=n)
            records=lines(root/arm/'updates.jsonl')
            checks[arm]=dict(steps=n,peak_MiB=result['peak_MiB'],loss=records[-1]['loss'],
                             mean_step_s=float(np.mean([r['seconds'] for r in records[-10:]])))
            assert math.isfinite(checks[arm]['loss'])
            if arm=='PairRemap':
                resume=root/'resume'
                train(arm,42,resume,seal,pilot_steps=n,stop_at=5)
                train(arm,42,resume,seal,pilot_steps=n)
                history=lines(resume/'updates.jsonl')
                for x,y in zip(records,history,strict=True):
                    assert x['ids']==y['ids'] and x['lr']==y['lr']
                    np.testing.assert_allclose(x['loss'],y['loss'],atol=1e-5,rtol=1e-5)
                ref=load_file(root/arm/'adapter/adapter_model.safetensors')
                alt=load_file(resume/'adapter/adapter_model.safetensors')
                for k in ref:
                    torch.testing.assert_close(ref[k],alt[k],atol=1e-5,rtol=1e-5)
            cleanup()
            model=adapter_load(root/arm/'adapter')
            prompt=Prompt()
            r=lines(order(42))[0]
            for name,m in read(PLAN/'conditions.json').items():
                pred=Predictor(model,mapped_prompt(prompt,m))
                for mode in (['G','P'] if name=='original' else ['P']):
                    out=restore(pred.predict(dict(r,label_id=m['code'][r['label_id']]),mode),m)
                    check_rows([dict(out,text_sha=r['sha256'])],[r],m,mode)
                del pred
            del model
            cleanup()
    status=dict(device=dev,protocol=seal,checks=checks,resume_verified=True,utc=now())
    save(pilot/'passed.json',status)
    print(dump(status))


if __name__=='__main__':
    save(HERE/'checks/cpu.json',cpu())
