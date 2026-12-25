"""Greedy generation and exact, full-vocabulary candidate scores for Qwen3.

P uses one long prefill. Its best legal first digit is evaluated as a single
decode just like G. All other live prefixes are packed into a tree attention
mask in groups of up to eight first-digit subtrees. A query sees the prompt,
its own ancestors and itself, never a sibling. Rotary positions are depths.
"""
from __future__ import annotations
import math, time
import torch
from .data import parse_suffix
from .tree import Tree

def synchronize(device):
    if torch.device(device).type=='cuda':
        torch.cuda.synchronize(device)

def strict_generation(prompt,ids,log_probs,reason):
    raw=prompt.tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    pred=parse_suffix(raw)
    if pred!=-1 and ids!=prompt.suffixes[pred]:
        raise RuntimeError('noncanonical tokenization of a valid answer')
    return dict(pred=pred,valid=pred!=-1,raw=raw,token_ids=ids,token_log_p=log_probs,
                conf=math.exp(sum(log_probs)),steps=len(ids),stop=reason)

def generate(model,prompt,prefix,device):
    x=torch.tensor([prefix],device=device)
    ids=[];logs=[];cache=None
    reason='limit'
    for _ in range(prompt.max_new):
        out=model(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=out.past_key_values
        z=out.logits[0,-1].float()
        value,tok=z.max(0)
        logp=value-z.logsumexp(0)
        idx,logp=torch.stack((tok.float(),logp)).tolist()
        idx=int(idx)
        ids.append(idx);logs.append(logp)
        if idx in prompt.stop_ids:
            reason='eos'
            break
        if ']' in prompt.tok.decode([idx],skip_special_tokens=False,clean_up_tokenization_spaces=False):
            reason='bracket'
            break
        x=tok.view(1,1)
    return strict_generation(prompt,ids,logs,reason)

class PackedScorer:
    def __init__(self,tree,dtype,chunk=8):
        self.tree=tree
        self.dtype=dtype
        self.device=tree.device
        assert tree.width==3 and all(len(c)==1 for n,c in zip(tree.prefixes,tree.children) if len(n)==2)
        self.roots=tree.children[0]
        assert chunk>0
        self.chunk=chunk
        self.first=torch.tensor(self.roots,dtype=torch.long,device=self.device)
        self.layout={first:self._make_layout(first) for first in self.roots}

    def _make_layout(self,first):
        layouts=[]
        # Position 0 in the tail key matrix denotes the one already cached digit.
        for start in range(0,len(self.roots),self.chunk):
            roots=set(self.roots[start:start+self.chunk])
            nodes=[n for n in self.tree.prefixes if n and n[0] in roots and n!=(first,)]
            keys=[(first,)]+nodes
            allowed=[[len(k)<=len(n) and k==n[:len(k)] for k in keys] for n in nodes]
            assert all(sum(b)==len(n) for b,n in zip(allowed,nodes))
            mask=torch.tensor(allowed,dtype=torch.bool,device=self.device)
            ids=torch.tensor([[n[-1] for n in nodes]],dtype=torch.long,device=self.device)
            offsets=torch.tensor([[len(n)-1 for n in nodes]],dtype=torch.long,device=self.device)
            index=torch.tensor([self.tree.index[n] for n in nodes],dtype=torch.long,device=self.device)
            layouts.append((ids,offsets,index,mask))
        return layouts

    def __call__(self,model,prefix):
        t=self.tree
        n=len(prefix)
        x=torch.tensor([prefix],device=self.device)
        pre=model(input_ids=x,use_cache=True,logits_to_keep=1)
        cache=pre.past_key_values
        root=pre.logits[0,-1]
        first_id=int(root.index_select(0,self.first).argmax().item())
        first=self.roots[first_id]
        single=model(input_ids=self.first[first_id:first_id+1].view(1,1),past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=single.past_key_values
        assert cache.get_seq_length()==n+1
        z=root.new_empty(t.n,root.shape[-1])
        z[0]=root
        z[t.index[(first,)]]=single.logits[0,-1]
        for part,(tokens,offsets,index,visible) in enumerate(self.layout[first]):
            if part:
                cache.crop(n+1)
            # 4-D additive mask is passed through the HF SDPA API unchanged.
            q=tokens.shape[-1]
            mask=torch.zeros(1,1,q,n+q+1,device=self.device,dtype=self.dtype)
            mask[0,0,:,n:].masked_fill_(~visible,torch.finfo(self.dtype).min)
            out=model(input_ids=tokens,past_key_values=cache,attention_mask=mask,
                      position_ids=n+offsets,use_cache=True,logits_to_keep=q)
            z.index_copy_(0,index,out.logits[0])
        edges=t.compact(z)
        scores,prob=t.global_probs(edges)
        return edges,scores,prob

def diagnostics(cpu_tree,edges,gold):
    q,r,ms=cpu_tree.diagnose(edges)
    assert abs(float(q.sum())-1)<2e-5
    return dict(q_top=int(q.argmax()),q=q.tolist(),r=r,gold_m=ms[gold].tolist(),
                legal_log_p=edges[cpu_tree.valid].tolist())

class Predictor:
    def __init__(self,model,prompt,chunk=8):
        self.model=model
        self.prompt=prompt
        self.device=next(model.parameters()).device
        self.tree=Tree(prompt.suffixes,self.device)
        self.cpu=Tree(prompt.suffixes)
        self.scorer=PackedScorer(self.tree,next(model.parameters()).dtype,chunk)
        self.limit=model.config.max_position_embeddings
    @torch.inference_mode()
    def predict(self,row,mode):
        if self.model.training or mode not in ('G','P'):
            raise RuntimeError('eval mode required')
        synchronize(self.device)
        start=time.perf_counter_ns()
        prefix=self.prompt.encode(row['text'])
        if len(prefix)+self.prompt.max_new>self.limit:
            raise ValueError('would truncate question')
        if mode=='G':
            ans=generate(self.model,self.prompt,prefix,self.device)
        else:
            edges,scores,probs=self.scorer(self.model,prefix)
            p=probs.cpu()
            e=edges.cpu()
            pred=int(p.argmax())
            ans=dict(pred=pred,valid=True,conf=float(p[pred]),p=p.tolist(),scores=scores.cpu().tolist())
        synchronize(self.device)
        latency=(time.perf_counter_ns()-start)/1e6
        # Only these post-timing diagnostics use ground truth.
        if mode=='P':
            ans.update(diagnostics(self.cpu,e,row['label_id']))
        return dict(id=row['id'],label_id=row['label_id'],prefix_tokens=len(prefix),latency_ms=latency,**ans)

@torch.inference_mode()
def reference(model,prefix,paths,device):
    """Slow reference for exactly three training questions. No cache or shared logits."""
    scores=[];steps=[]
    for path in paths:
        ids=torch.tensor([list(prefix)+list(path)],device=device)
        # Explicitly include the final token and discard its output logit.
        out=model(input_ids=ids,use_cache=False,logits_to_keep=len(path)+1)
        z=out.logits[0,:-1].float()
        y=ids[0,len(prefix):]
        logp=z.log_softmax(-1).gather(-1,y[:,None]).flatten()
        steps.append(logp)
        scores.append(logp.sum())
    scores=torch.stack(scores)
    return scores,torch.softmax(scores,0),torch.stack(steps)
