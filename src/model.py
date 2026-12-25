"""Model creation, initial LoRA identity, and reproducibility metadata."""
from __future__ import annotations
from pathlib import Path
import importlib.metadata as md
import random, os, platform, subprocess, sys, gc
import numpy as np
import torch
from .common import ROOT, CONFIG, MODEL, CHECKS, LOCKS, params, read, sha, save, hashes, validate_hashes, now

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def device_report():
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Expose exactly one selected GPU')
    props=torch.cuda.get_device_properties(0)
    return dict(host=platform.node(),name=props.name,uuid=str(props.uuid),total_MiB=props.total_memory/2**20,
        capability=list(torch.cuda.get_device_capability()),torch=str(torch.__version__),cuda=torch.version.cuda,
        driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],text=True).splitlines()[0],
        bf16_supported=torch.cuda.is_bf16_supported(),visible=os.environ.get('CUDA_VISIBLE_DEVICES','default'))

def snapshot():
    dev=device_report()
    info=dict(python=platform.python_version(),platform=platform.platform(),device=dev,
        packages={d.name:d.version for d in md.distributions() if d.name},
        native=subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,pstate,memory.total,memory.free,utilization.gpu,power.draw,power.limit,clocks.sm,driver_version','--format=csv'],text=True).splitlines(),
        torch_threads=torch.get_num_threads(),time=now())
    return info

def cleanup():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def base_model(device='cuda',dtype=None):
    from transformers import AutoModelForCausalLM
    cfg=params()
    dtype=dtype or getattr(torch,cfg['precision'])
    if str(device).startswith('cuda'):
        torch.backends.cuda.matmul.allow_tf32=cfg.get('eval_tf32',False)
    if dtype==torch.bfloat16 and str(device).startswith('cuda') and not torch.cuda.is_bf16_supported():
        raise RuntimeError('BF16 unsupported')
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=False,
        dtype=dtype,attn_implementation=cfg['attention'],use_safetensors=True)
    model.to(device)
    model.requires_grad_(False)
    model.eval()
    return model

def adapter_load(root,trainable=False,device='cuda',dtype=None):
    from peft import PeftModel
    if not trainable and dtype is None:
        dtype=getattr(torch,params()['eval_precision'])
    model=base_model(device,dtype)
    if root is not None:
        model=PeftModel.from_pretrained(model,str(root),is_trainable=trainable,local_files_only=True)
    if trainable:
        if params()['gradient_checkpointing']:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        model.config.use_cache=False
        model.train()
        train_names=[n for n,p in model.named_parameters() if p.requires_grad]
        assert len(train_names)==4*model.config.num_hidden_layers
        assert all('lora_' in n and any(s in n for s in ('.q_proj.','.v_proj.')) for n in train_names)
    else:
        model.eval()
        model.requires_grad_(False)
    return model

def initial(device='cuda'):
    from peft import LoraConfig, get_peft_model
    path=ROOT/'initial'
    stamp=CHECKS/'init.json'
    if stamp.exists():
        st=read(stamp)
        validate_hashes(st['files'])
        assert st['seed']==params()['train_seed'] and st['lora']==params()['lora']
        return path
    if (LOCKS/'train_protocol.json').exists():
        raise RuntimeError('missing initial adapter after freeze')
    cfg=params()
    set_seed(cfg['train_seed'])
    model=base_model(device)
    set_seed(cfg['train_seed'])
    model=get_peft_model(model,LoraConfig(**cfg['lora']))
    train={n:list(p.shape) for n,p in model.named_parameters() if p.requires_grad}
    assert len(train)==4*model.config.num_hidden_layers
    assert all('lora_' in n and any(k in n for k in ['.q_proj.','.v_proj.']) for n in train)
    assert all(torch.count_nonzero(p).item()==0 for n,p in model.named_parameters() if 'lora_B' in n)
    store_adapter(model,path)
    save(stamp,dict(lora=cfg['lora'],seed=cfg['train_seed'],files=hashes(path.glob('*')),trainable=train,
        trainable_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_count=sum(p.numel() for p in model.parameters()),dtype=str(next(model.parameters()).dtype)))
    del model
    cleanup()
    return path

def store_adapter(model,path):
    model.peft_config['default'].base_model_name_or_path=read(CONFIG/'sources.json')['model']['repo']
    model.peft_config['default'].revision=read(CONFIG/'sources.json')['model']['revision']
    model.save_pretrained(str(path),safe_serialization=True,save_embedding_layers=False)
    assert (path/'adapter_model.safetensors').is_file()
