"""R02 and R03. Only synthetic inputs and training-pool metadata."""
import math
import random
import numpy as np
import torch
import torch.nn.functional as F
from src.common import DATA, CHECKS, read, save, announce, validate_hashes
from src.data import parse_suffix
from src.tree import Tree, decomposed
from src.metrics import ece, metrics, paired, paired_bootstrap, keyed

def hand():
    # Tokens: 0,1,2,3=bracket,4=illegal
    tree=Tree([[0,1,3],[0,2,3],[1,0,3]])
    probs=torch.zeros(tree.n,5)
    probs[0,:2]=torch.tensor([.8,.2])
    probs[tree.index[(0,)],:]=torch.tensor([0.,.05,.2,0.,.75])
    probs[tree.index[(1,)],0]=1.
    probs[3:,3]=1.
    z=probs.log()
    edges=tree.compact(z)
    score,p=tree.global_probs(edges)
    q,r,m=tree.diagnose(edges)
    assert torch.allclose(score.exp(),torch.tensor([.04,.16,.20]))
    assert torch.allclose(p,torch.tensor([.10,.40,.50]))
    assert torch.allclose(q,torch.tensor([.16,.64,.20]))
    assert p.argmax()==2 and q.argmax()==1 and r==1 and torch.allclose(m[1],torch.tensor([1.,.25,1.]))
    losses={}
    for name,beta in [('T',0),('S',1),('H',.25)]:
        loss,aux=tree.loss(z[tree.nodes[1]][None],torch.tensor([1]),beta)
        assert abs(loss.item()-(-math.log(.64)-beta*math.log(.25)))<1e-6
        losses[name]=float(loss)
    return dict(raw=score.exp().tolist(),P=p.tolist(),Q=q.tolist(),R='02',m=m[1].tolist(),losses=losses)

def gradients():
    torch.manual_seed(42)
    tree=Tree([v['ids'] for v in read(DATA/'tokens.json')['suffixes']])
    assert tree.n==86 and sum(map(len,tree.children))==162
    assert sorted(map(len,tree.children[1:9]))==[8,9]+[10]*6
    labels=torch.tensor([0,8,9,11,69,76])
    z=torch.randn((len(labels),3,151936),requires_grad=True)
    full=F.cross_entropy(z.flatten(0,1),tree.target[labels].flatten(),reduction='sum')/len(labels)
    # Build an independent list of all class-path log probabilities for the gold-path nodes.
    local=[]
    for i,y in enumerate(labels.tolist()):
        seq=tree.paths[y]
        terms=[]
        for t in range(3):
            allowed=sorted(set(s[t] for s in tree.paths if s[:t]==seq[:t]))
            terms.append(-z[i,t,allowed].log_softmax(0)[allowed.index(seq[t])])
        local.append(sum(terms))
    tree_ref=torch.stack(local).mean()
    dist={}
    for beta in [0.,1.,.25]:
        obj,aux=tree.loss(z,labels,beta)
        decomp=decomposed(z,labels,tree,beta)
        ref=(1-beta)*tree_ref+beta*full
        grad=torch.autograd.grad(ref,z,retain_graph=True)[0]
        obtain=torch.autograd.grad(obj,z,retain_graph=True)[0]
        decomp_grad=torch.autograd.grad(decomp,z,retain_graph=True)[0]
        loss_err=max((obj-ref).detach().abs().item(),(decomp-ref).detach().abs().item())
        grad_err=max((obtain-grad).abs().max().item(),(decomp_grad-grad).abs().max().item())
        if beta==0:
            assert obtain[:,2,:].abs().sum()==0 and obtain[:,:,100:].abs().sum()==0
        if beta==1:
            assert obtain[:,2,:].abs().sum()>0
        assert grad.norm()>0 and loss_err<1.e-5 and grad_err<1.e-5,(beta,loss_err,grad_err)
        dist[str(beta)]=dict(loss=float(obj.detach()),ref=float(ref.detach()),max_loss_error=loss_err,max_grad_error=grad_err,grad_norm=float(obtain.norm()))
    return dist

def scoring():
    for code in ['01','09','10','12','70','77']:
        assert parse_suffix(code+']')==int(code)-1
    for code in ['','[12]','0]','1]','00]','78]','79]',' 12]','12] ','12]\n','12','１２]','<|im_end|>','12]done']:
        assert parse_suffix(code)==-1
    err,buckets=ece([1,0,1,0],[0,.2,1,.2])
    assert math.isclose(err,.35) and [b['bin'] for b in buckets]==[0,3,14] and buckets[-1]['n']==1
    y={'a':0,'b':1,'c':1,'d':2,'e':2}
    g=[];p=[]
    for (i,t),x,z,r in zip(y.items(),[-1,0,1,2,1],[0,1,0,2,1],[0,0,1,2,1]):
        base=dict(id=i,label_id=t,latency_ms=1.)
        g.append(dict(**base,raw='oops' if x<0 else f'{x+1:02d}]',pred=x,valid=x>=0,steps=3,conf=.2))
        prob=np.full(77,.2/76);prob[z]=.8
        p.append(dict(**base,pred=z,p=prob.tolist(),valid=True,conf=.8,r=r,q_top=z,gold_m=[1.,1.,1.]))
    s=metrics(g,y,'G');t=metrics(p,y,'P')
    assert s['accuracy']==.4 and s['valid_rate']==.8 and t['accuracy']==.6
    assert math.isclose(s['macro_f1'],(.5+2/3)/77) and s['confusion'][0][77]==1 and s['per_class_f1'][76]==0
    pair=paired(g,list(reversed(p)),y)
    assert [pair[v] for v in ['A','B','C','net','r_minus_g','p_minus_r']]==[1,1,1,1,1,0]
    assert pair['common']['n']==4 and abs(pair['common']['G_ece_on_P']-pair['common']['P_ece_on_P'])>1e-4
    for wrong in (g[:-1],g[:-1]+[g[0]],g+[g[0]],[dict(g[0],label_id=5),*g[1:]]):
        try: keyed(wrong,y)
        except ValueError:pass
        else:raise AssertionError('invalid ID table accepted')
    try: paired(g,[p[0],dict(p[1],r=4),*p[2:]],y)
    except ValueError:pass
    else:raise AssertionError('G/R violation accepted')
    bs=paired_bootstrap(p,g,y,count=100)
    assert bs['delta']==.2 and bs==paired_bootstrap(p,g,y,count=100)
    return dict(metrics_G={k:s[k] for k in ['n','accuracy','valid_rate','macro_f1','ece']},paired=pair,ece_fixture=err,bootstrap=bs)

if __name__=='__main__':
    assert __debug__, 'assertions required'
    validate_hashes(read(CHECKS/'R01.json')['files'])
    torch.set_num_threads(3)
    a=dict(hand=hand(),gradients=gradients(),passed=True,source='synthetic_FP32')
    save(CHECKS/'R02.json',a)
    announce(phase='R02',**a)
    b=dict(scoring=scoring(),passed=True,source='synthetic')
    save(CHECKS/'R03.json',b)
    announce(phase='R03',**b)
