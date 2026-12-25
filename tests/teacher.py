"""R02 supplemental: left shift and right padding, checked against full causal logits."""
import torch
from types import SimpleNamespace
from peft import LoraConfig,get_peft_model
from transformers import Qwen3Config,Qwen3ForCausalLM
from src.training import logits_for
from src.common import CHECKS, DATA, read, save, announce,params
from src.model import set_seed
from src.tree import Tree

def run():
    set_seed(42)
    torch.set_num_threads(2)
    cfg=Qwen3Config(vocab_size=128,hidden_size=64,head_dim=16,intermediate_size=128,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=1024,attn_implementation='sdpa',tie_word_embeddings=False)
    model=get_peft_model(Qwen3ForCausalLM(cfg).float(),LoraConfig(**params()['lora']))
    model.eval()
    prompt=SimpleNamespace(tok=SimpleNamespace(pad_token_id=0),max_new=3,suffixes=[v['ids'] for v in read(DATA/'tokens.json')['suffixes']])
    tree=Tree(prompt.suffixes)
    seqs=[('a',[81,76,52,94,4],0),('b',[25,75,11,7,2,66,3,90,12],76),('c',[11,67,1],11)]
    z,y=logits_for(model,prompt,seqs,'cpu')
    rows=[]
    for _,prefix,label in seqs:
        ids=torch.tensor([prefix+prompt.suffixes[label]])
        rows.append(model(input_ids=ids,use_cache=False).logits[0,len(prefix)-1:-1])
    ref=torch.stack(rows)
    err=(z-ref).abs().max().item()
    assert err<1e-5
    likelihood=-torch.log_softmax(ref,-1).gather(-1,tree.target[y].unsqueeze(-1)).squeeze(-1).sum(1).mean()
    loss,_=tree.loss(z,y,1.)
    assert abs((loss-likelihood).item())<1e-5
    weights=[v for v in model.parameters() if v.requires_grad]
    grad_ref=torch.autograd.grad(likelihood,weights)
    grad=torch.autograd.grad(loss,weights)
    gerr=max((u-v).abs().max().item() for u,v in zip(grad_ref,grad))
    assert gerr<1e-5 and sum(x.norm().item() for x in grad)>0
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    out=dict(source='synthetic_Qwen3_FP32_with_LoRA',max_logit_error=err,max_lora_grad_error=gerr,full_loss=likelihood.item(),batch_loss=loss.item(),passed=True)
    save(CHECKS/'teacher_forcing.json',out)
    announce(phase='teacher_forcing',**out)
if __name__=='__main__':run()
