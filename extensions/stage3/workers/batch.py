"""FP32 batch inference with independent attention masks and serial reference checks."""
import time
import torch
import numpy as np
from src.infer import Predictor, strict_generation, diagnostics, synchronize

TOL=1e-4
MARGIN=1e-3

def agree(a,b):
    for k in ('id','prefix_tokens','label_id','pred','valid','raw','steps','stop','token_ids','r','q_top'):
        if a.get(k)!=b.get(k):
            raise ValueError(f"decision mismatch {a['id']} {k}")
    err=0.
    for k in ('conf','p','q','gold_m','legal_log_p','token_log_p'):
        if k not in a: continue
        x,y=np.asarray(a[k]),np.asarray(b[k])
        if k.endswith('log_p'): x,y=np.exp(x),np.exp(y)
        if x.shape!=y.shape or not np.isfinite(x-y).all():
            raise ValueError('invalid probabilities')
        err=max(err,float(np.max(np.abs(x-y))))
    if err>TOL: raise ValueError(f"probability error {err}")
    return err


class Batch(Predictor):
    @torch.inference_mode()
    def batch(self,rows,mode):
        assert not self.model.training and next(self.model.parameters()).dtype==torch.float32
        dev=self.device
        synchronize(dev)
        start=time.perf_counter()
        seq=[self.prompt.encode(r['text']) for r in rows]
        b=len(seq)
        n=max(map(len,seq))
        assert n+3<=self.limit and self.prompt.max_new==3
        ids=torch.tensor([[self.prompt.tok.pad_token_id]*(n-len(s))+s for s in seq],device=dev)
        lengths=torch.tensor(list(map(len,seq)),device=dev)
        pos=torch.arange(n,device=dev)[None,:]+lengths[:,None]-n
        mask=(pos>=0).long()
        out=self.model(input_ids=ids,attention_mask=mask,position_ids=pos.clamp_min(0),
                       use_cache=True,logits_to_keep=1)
        z=out.logits[:,0].float()
        cache=out.past_key_values
        def step(x,depth):
            valid=torch.cat((mask,mask.new_ones((b,depth))),dim=1)
            return self.model(input_ids=x[:,None],position_ids=lengths[:,None]+depth-1,
                              attention_mask=valid,past_key_values=cache,use_cache=True,logits_to_keep=1)
        if mode=='G':
            picks=[]
            for j in range(3):
                v,idx=z.max(-1)
                gap=z.topk(2,dim=-1).values
                picks.append(torch.stack((idx.float(),v-z.logsumexp(-1),gap[:,0]-gap[:,1]),-1))
                if j<2:
                    out=step(idx,j+1)
                    cache=out.past_key_values
                    z=out.logits[:,0].float()
            results=[]
            for row in torch.stack(picks,dim=1).tolist():
                tokens=[];logs=[];reason='limit';risk=False
                for tok,logp,gap in row:
                    tokens.append(int(tok));logs.append(logp)
                    risk |= gap<MARGIN
                    if tok in self.prompt.stop_ids:
                        reason='eos'
                        break
                    if ']' in self.prompt.tok.decode([int(tok)],skip_special_tokens=False,clean_up_tokenization_spaces=False):
                        reason='bracket'
                        break
                results.append((strict_generation(self.prompt,tokens,logs,reason),risk))
        else:
            assert mode=='P'
            t=self.tree
            first=self.scorer.first[z.index_select(1,self.scorer.first).argmax(1)]
            single=step(first,1)
            def compact(logits,indices):
                legal=t.legal[indices]
                return (logits.gather(-1,legal)-logits.logsumexp(-1,keepdim=True)).masked_fill(~t.valid[indices],-torch.inf)
            edge=z.new_empty(b,t.n,t.k)
            edge[:,0]=compact(z[:,None],torch.zeros(b,1,dtype=torch.long,device=dev))[:,0]
            roots=first.tolist()
            ri=torch.tensor([t.index[(x,)] for x in roots],device=dev)
            bi=torch.arange(b,device=dev)
            edge[bi,ri]=compact(single.logits,ri[:,None])[:,0]
            layouts=[self.scorer.layout[x] for x in roots]
            assert all(len(x)==1 for x in layouts)
            tokens,offsets,index,vis=zip(*(x[0] for x in layouts))
            tokens=torch.cat(tokens)
            q=tokens.shape[1]
            visible=torch.cat((mask[:,None,:].bool().expand(-1,q,-1),torch.stack(vis)),dim=-1)
            bias=z.new_zeros(visible.shape).masked_fill_(~visible,torch.finfo(z.dtype).min)
            other=self.model(input_ids=tokens,past_key_values=single.past_key_values,
                  attention_mask=bias[:,None],position_ids=lengths[:,None]+torch.cat(offsets),
                  use_cache=True,logits_to_keep=q)
            index=torch.stack(index)
            edge[bi[:,None],index]=compact(other.logits,index)
            results=[]
            for e in edge.cpu():
                scores,p=self.cpu.global_probs(e)
                pred=int(p.argmax())
                results.append((dict(pred=pred,valid=True,conf=float(p[pred]),p=p.tolist(),scores=scores.tolist()),False))
            edges=edge.cpu()
            for i,(a,_) in enumerate(results):
                a.update(diagnostics(self.cpu,edges[i],rows[i]['label_id']))
                def close(x):
                    best=sorted(x,reverse=True)
                    return best[0]-best[1]<MARGIN
                # Check all branching nodes, including the greedy R path.
                branch=edges[i,:1+len(self.scorer.roots)].topk(2,dim=-1).values
                risk=close(a['p']) or close(a['q']) or bool(((branch[:,0]-branch[:,1])<MARGIN).any())
                results[i]=(a,risk)
        synchronize(dev)
        per=(time.perf_counter()-start)*1000/b
        return [(dict(a,id=r['id'],label_id=r['label_id'],prefix_tokens=len(s),latency_ms=per),risk)
                for (a,risk),s,r in zip(results,seq,rows,strict=True)]
