"""Tree CE plus a full-suffix score margin, with matched branch dropout."""
import torch
from torch.nn import functional as F
from src.training import logits_for
from .prepare import CFG


def score(z, target):
    return F.log_softmax(z.float(),-1).gather(-1,target[...,None]).squeeze(-1).sum(-1)


def objective(tree,z,y,weights,neg_z=None,neg=None,alpha=None):
    z = z.float()
    nodes = tree.nodes[y]
    valid = tree.valid[nodes]
    legal = z.gather(-1,tree.legal[nodes]).masked_fill(~valid,-torch.inf)
    true = tree.target[y]
    main = (legal.logsumexp(-1)-z.gather(-1,true[...,None]).squeeze(-1)).sum(-1)
    penalty = torch.zeros_like(main)
    if neg_z is not None:
        gap = score(neg_z,tree.target[neg.clamp_min(0)])-score(z,true)
        penalty = torch.where(neg >= 0,F.softplus(gap+CFG['margin']),0.)
    loss = weights*main + (CFG['alpha'] if alpha is None else alpha)*penalty
    return loss.mean(),torch.stack([main.detach(),penalty.detach()],dim=-1)


def batch_loss(model,prompt,tree,batch,device):
    gold = [(uid,t,y) for uid,t,y,_,_ in batch]
    rivals = [c for _,_,_,c,_ in batch]
    weight = torch.tensor([w for *_,w in batch],device=device,dtype=torch.float32)
    neg_z = neg = None
    if max(rivals) >= 0:
        # Replay RNG for a shape-identical teacher-forced pass. The model's only
        # stochastic layers are LoRA dropouts. Positive path advances RNG once.
        other = [(uid,t,c if c>=0 else y) for uid,t,y,c,_ in batch]
        with torch.random.fork_rng(devices=[0] if str(device).startswith('cuda') else []):
            neg_z,_ = logits_for(model,prompt,other,device)
        neg = torch.tensor(rivals,device=device)
    z,y = logits_for(model,prompt,gold,device)
    return objective(tree,z,y,weight,neg_z,neg)
