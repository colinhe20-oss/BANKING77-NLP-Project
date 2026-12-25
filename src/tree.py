"""Shared prefix tree. Labels always follow the dataset ClassLabel order."""
from __future__ import annotations
import torch
import torch.nn.functional as F

class Tree:
    def __init__(self, suffixes, device='cpu'):
        paths=[tuple(seq) for seq in suffixes]
        if len(set(paths))!=len(paths) or len(set(map(len,paths)))!=1:
            raise ValueError('need distinct, equal-length, prefix-free token paths')
        self.paths=paths
        self.prefixes=sorted({p[:t] for p in paths for t in range(len(p))},key=lambda p:(len(p),p))
        self.index={p:i for i,p in enumerate(self.prefixes)}
        self.children=[sorted({p[len(n)] for p in paths if p[:len(n)]==n}) for n in self.prefixes]
        self.k=max(map(len,self.children))
        self.device=torch.device(device)
        def asint(rows):
            return torch.tensor(rows,device=self.device,dtype=torch.long)
        self.target=asint(paths)
        self.legal=asint([x+[0]*(self.k-len(x)) for x in self.children])
        self.valid=torch.arange(self.k,device=self.device)[None,:]<asint([len(x) for x in self.children])[:,None]
        self.nodes=asint([[self.index[p[:t]] for t in range(len(p))] for p in paths])
        self.edges=asint([[self.children[self.index[p[:t]]].index(p[t]) for t in range(len(p))] for p in paths])
        self.n=len(self.prefixes)
        self.num_classes=len(paths)
        self.width=len(paths[0])
        self.branch_count=len(self.children[0])

    def loss(self, logits, labels, beta):
        """Mean over examples of the SUM over supervised suffix positions."""
        z=logits.float()
        nodes=self.nodes[labels]
        targets=self.target[labels]
        if z.shape[:2]!=targets.shape or not 0<=beta<=1:
            raise ValueError('bad shape or beta')
        subset=z.gather(-1,self.legal[nodes]).masked_fill(~self.valid[nodes],float('-inf'))
        a=subset.logsumexp(-1)
        gold=z.gather(-1,targets.unsqueeze(-1)).squeeze(-1)
        # For T, full-vocabulary mass is only logged, with no gradient.
        b=(z.detach() if beta==0 else z).logsumexp(-1)
        tree=(a-gold).sum(-1)
        legal=(b-a).sum(-1)
        if beta==1:
            obj=F.cross_entropy(z.flatten(0,1),targets.flatten(),reduction='none').view_as(gold).sum(-1)
        elif beta==0:
            obj=tree
        else:
            obj=tree+beta*legal
        aux=torch.cat([torch.stack([obj,tree,legal],-1).detach(),(a-b).detach().exp()],dim=-1)
        return obj.mean(),aux

    def compact(self,node_logits):
        """Keep full-vocabulary log p only on legal outgoing edges."""
        z=node_logits.float()
        sel=z.gather(1,self.legal).masked_fill(~self.valid,-torch.inf)
        return sel-z.logsumexp(1,keepdim=True)

    def global_probs(self,edges):
        # float32 softmax over sums of full-vocabulary log probabilities
        scores=edges[self.nodes,self.edges].sum(-1)
        return scores,torch.softmax(scores,dim=0)

    def diagnose(self,edges):
        # No additional model calls. All diagnostics use the already observed edges.
        log_m=edges.logsumexp(-1)
        local=edges-log_m[:,None]
        log_q=local[self.nodes,self.edges].sum(-1)
        greedy_edges=edges.argmax(-1)
        matches=(greedy_edges[self.nodes]==self.edges).all(-1)
        r=matches.nonzero().flatten()
        assert r.numel()==1
        return log_q.exp(),int(r.item()),log_m[self.nodes].exp()

def decomposed(logits, labels, tree, beta):
    """Independent expression for testing both endpoints and gradients."""
    z=logits.float()
    nodes=tree.nodes[labels]
    legal=z.gather(-1,tree.legal[nodes]).masked_fill(~tree.valid[nodes],-torch.inf)
    a=legal.logsumexp(-1)
    b=z.logsumexp(-1)
    y=z.gather(-1,tree.target[labels].unsqueeze(-1)).squeeze(-1)
    return (a-y+beta*(b-a)).sum(-1).mean()
