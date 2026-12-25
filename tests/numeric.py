"""Isolate rounding differences on the SAME three predeclared training questions."""
import argparse
import torch
from .cache import compare
from src.common import params,CHECKS,DATA,read,save,announce,lines
from src.model import base_model,device_report
from src.data import Prompt
from src.tree import Tree

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['strict','math','math-strict','eager-strict'])
    args=parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    if 'strict' in args.mode:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    if 'math' in args.mode:
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    p=Prompt()
    tree=Tree(p.suffixes,'cuda')
    model=base_model(dtype=torch.bfloat16)
    if 'eager' in args.mode:
        model.set_attn_implementation('eager')
    examples={r['id']:r for r in lines(DATA/'train.jsonl')}
    items=[]
    for key in read(DATA/'pilot_ids.json')['reference']:
        tokens=p.encode(examples[key]['text'])
        row=compare(model,tree,tokens,params()['branch_chunk'])
        row['id']=key
        items.append(row)
        announce(phase='R04_diag',mode=args.mode,**{k:v for k,v in row.items() if not isinstance(v,list)})
    save(CHECKS/'diagnostics'/f'{args.mode}.json',dict(device=device_report(),mode=args.mode,rows=items))

if __name__=='__main__':run()
