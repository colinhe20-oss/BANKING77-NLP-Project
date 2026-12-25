"""R04 numerical acceptance: tiny FP32 and 3x77 real full-vocabulary paths."""
import argparse, time, json
import torch
from src.common import DATA, CHECKS, CONFIG, MODEL, ROOT, params, read, save, announce, sha, validate_hashes
from src.tree import Tree
from src.infer import Predictor,PackedScorer,reference
from src.model import set_seed, base_model, snapshot,cleanup
from src.data import Prompt
from src.common import lines

@torch.inference_mode()
def compare(model,tree,prefix,chunk):
    device=next(model.parameters()).device
    dtype=next(model.parameters()).dtype
    fast=PackedScorer(tree,dtype,chunk)
    s,p,steps=reference(model,prefix,tree.paths,device)
    e,t,v=fast(model,prefix)
    q,r,m=tree.diagnose(e)
    assert abs(float(v.sum())-1)<2e-5 and abs(float(q.sum())-1)<2e-5
    return dict(dtype=str(dtype),prefix_length=len(prefix),chunk=chunk,
        reference_top=int(p.argmax()),fast_top=int(v.argmax()),max_probability_error=float((p-v).abs().max()),
        max_score_error=float((s-t).abs().max()),max_step_logp_error=float((steps-e[tree.nodes,tree.edges]).abs().max()),
        reference_p=p.tolist(),fast_p=v.tolist(),reference_scores=s.tolist(),fast_scores=t.tolist(),q=q.tolist(),r=r)

def tiny():
    from transformers import Qwen3Config, Qwen3ForCausalLM
    set_seed(42)
    torch.set_num_threads(2)
    cfg=Qwen3Config(vocab_size=128,hidden_size=64,head_dim=16,intermediate_size=128,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,max_position_embeddings=1024,attn_implementation='sdpa',tie_word_embeddings=False)
    model=Qwen3ForCausalLM(cfg).float().eval()
    tree=Tree([v['ids'] for v in read(DATA/'tokens.json')['suffixes']])
    prefix=[19,21,26,55,82,3,91,21,3,66,65,23]
    for chunk in [4,8]:
        result=compare(model,tree,prefix,chunk)
        assert result['reference_top']==result['fast_top'] and result['max_probability_error']<1e-6
        assert result['max_step_logp_error']<1e-5
        save(CHECKS/f'R04_tiny_{chunk}.json',result)
        announce(phase='R04_tiny',**{k:v for k,v in result.items() if not isinstance(v,list)})

def real(dtype):
    validate_hashes(read(CHECKS/'R01.json')['files'])
    for k in ['R02','R03']:
        assert read(CHECKS/(k+'.json'))['passed']
    assert (CHECKS/'R04_tiny_8.json').is_file()
    assert sha(MODEL/'model.safetensors')==read(CONFIG/'sources.json')['model']['files']['model.safetensors']['sha256']
    info=snapshot()
    save(CHECKS/f'environment_{dtype}.json',info)
    announce(phase='R04_device',device=info['device'])
    torch.backends.cuda.matmul.allow_tf32=False
    model=base_model(dtype=getattr(torch,dtype))
    p=Prompt()
    engine=Predictor(model,p,params()['branch_chunk'])
    examples={r['id']:r for r in lines(DATA/'train.jsonl')}
    audits=[]
    for rowid in read(DATA/'pilot_ids.json')['reference']:
        example=examples[rowid]
        prefix=p.encode(example['text'])
        row=compare(model,engine.tree,prefix,params()['branch_chunk'])
        g=engine.predict(example,'G')
        row['id']=rowid
        row['g']=g
        row['passed']=row['max_probability_error']<=.005 and row['reference_top']==row['fast_top'] and (not g['valid'] or g['pred']==row['r'])
        audits.append(row)
        announce(phase='R04',**{k:v for k,v in row.items() if not isinstance(v,list)})
    out=dict(device=info['device'],dtype=dtype,passed=all(x['passed'] for x in audits),rows=audits,
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,model_sha256=sha(MODEL/'model.safetensors'))
    save(CHECKS/f'R04_{dtype}.json',out)
    if not out['passed']:
        raise RuntimeError('R04 tolerance or argmax failed. Investigate before training.')
    announce(phase='R04',passed=True,peak_MiB=out['peak_MiB'])

if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['tiny','real'])
    parser.add_argument('--dtype',choices=['bfloat16','float32','float16'],default=params()['eval_precision'])
    args=parser.parse_args()
    tiny() if args.phase=='tiny' else real(args.dtype)
