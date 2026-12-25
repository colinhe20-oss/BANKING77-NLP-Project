"""Identity-preserving BANKING77 split and exact Qwen3 chat prompt."""
from __future__ import annotations
from collections import Counter, defaultdict
from pathlib import Path
import argparse, math, random, json
import numpy as np
from .common import DATA, CONFIG, CHECKS, MODEL, LOCKS, LABELS, params, read, save, save_lines, lines, sha, sha_bytes, hashes, validate_hashes, announce, write

HEADER = ('Select the single banking intent that best matches the customer message.\n'
          'Reply only with the two-digit identifier in square brackets.\n\nOptions\n')
ANSWER = 'Best answer: ['

def norm(s):
    return ' '.join(s.lower().split())

def raw(split):
    import pyarrow.parquet as pq
    if split not in ('train','test'):
        raise ValueError(split)
    if split=='test' and not (LOCKS/'test_protocol.json').is_file():
        raise RuntimeError('Test split is locked')
    src=read(CONFIG/'sources.json')['dataset']
    name=f'data/{split}-00000-of-00001.parquet'
    p=DATA/'raw'/Path(name).name
    assert sha(p)==src['files'][name]['sha256']
    t=pq.read_table(p)
    feat=json.loads(t.schema.metadata[b'huggingface'])['info']['features']['label']
    labels=feat['names']
    assert feat['_type']=='ClassLabel' and len(labels)==len(set(labels))==77
    assert len(t)==(10003 if split=='train' else 3080)
    table=[dict(label_id=i, label_name=name, code=f'{i+1:02}', display=name.replace('_',' ')) for i,name in enumerate(labels)]
    assert len({r['display'] for r in table})==77
    rows=[]
    for i,r in enumerate(t.to_pylist()):
        y=r['label']
        text=r['text']
        assert isinstance(y,int) and y in LABELS and isinstance(text,str) and norm(text)
        rows.append(dict(id=f'{split}:{i:05d}', row=i, label_id=y, label_name=labels[y], text=text,
                         sha256=sha_bytes(text.encode()), group=sha_bytes(norm(text).encode())))
    assert set(r['label_id'] for r in rows)==set(LABELS)
    return rows,table

def group_audit(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['group']].append(r)
    dup=[[dict(id=r['id'],label_id=r['label_id']) for r in g] for g in groups.values() if len(g)>1]
    conflicts=[g for g in dup if len(set(r['label_id'] for r in g))>1]
    return dict(n=len(rows),unique_text=len(groups),duplicates=dup,label_conflicts=conflicts)

def stratify(rows,n,seed):
    """Largest remainders for class quotas. Keep each normalized text together."""
    rng=random.Random(seed)
    groups=defaultdict(dict)
    if group_audit(rows)['label_conflicts']:
        raise ValueError('cross-class duplicate needs explicit allocation')
    for r in rows:
        groups[r['label_id']].setdefault(r['group'],[]).append(r)
    counts=Counter(r['label_id'] for r in rows)
    quotas=[n*counts[i]//len(rows) for i in LABELS]
    for i in sorted(LABELS,key=lambda j:(-(n*counts[j]%len(rows)),j))[:n-sum(quotas)]:
        quotas[i]+=1
    keep=set()
    for i,q in enumerate(quotas):
        items=list(groups[i].items())
        rng.shuffle(items)
        for key,g in items:
            if len(g)<=q:
                keep.add(key)
                q-=len(g)
            if not q:
                break
        if q:
            raise RuntimeError(f'cannot fill quota for {i} without group split')
    sel=[r for r in rows if r['group'] in keep]
    rem=[r for r in rows if r['group'] not in keep]
    assert len(sel)==n and {r['group'] for r in sel}.isdisjoint(r['group'] for r in rem)
    assert set(r['label_id'] for r in sel)==set(r['label_id'] for r in rem)==set(LABELS)
    return sel,rem

def ordered(rows,seed):
    out=rows.copy()
    random.Random(seed).shuffle(out)
    return out

def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True, trust_remote_code=False, use_fast=True)

def parse_suffix(text):
    if len(text)==3 and text.endswith(']') and text[:2].isascii() and text[:2].isdigit() and 1<=int(text[:2])<=77:
        return int(text[:2])-1
    return -1

class Prompt:
    def __init__(self, tok=None, mapping=None):
        self.tok=get_tokenizer() if tok is None else tok
        self.mapping=mapping or read(DATA/'mapping.json')
        self.options=HEADER+'\n'.join(f"[{r['code']}] {r['display']}" for r in self.mapping)+'\n\nCustomer message\n'
        self.strings=[r['code']+']' for r in self.mapping]
        self.suffixes=[self.tokens(s) for s in self.strings]
        self.eos=read(MODEL/'generation_config.json')['eos_token_id']
        self.stop_ids=set(self.eos if isinstance(self.eos,list) else [self.eos])
        self.max_new=max(map(len,self.suffixes))
        assert len(set(map(tuple,self.suffixes)))==77
        assert all(r['label_id']==i==parse_suffix(self.strings[i]) for i,r in enumerate(self.mapping))
        assert all(not (len(t)<len(u) and t==u[:len(t)]) for t in self.suffixes for u in self.suffixes)
        assert self.max_new==3 and all(len(t)==3 and t[-1]==self.tokens(']')[0] for t in self.suffixes)
        assert all([self.tokens(c)[0] for c in s]==t for s,t in zip(self.strings,self.suffixes))
    def message(self,text):
        return [{'role':'user','content':self.options+text}]
    def render(self,text):
        return self.tok.apply_chat_template(self.message(text),tokenize=False,add_generation_prompt=True,enable_thinking=False)+ANSWER
    def tokens(self,s):
        return self.tok.encode(s,add_special_tokens=False)
    def encode(self,text):
        return self.tokens(self.render(text))
    def verify(self,text):
        prompt=self.render(text)
        prefix=self.tokens(prompt)
        assert prompt.count('<|im_start|>assistant')==1 and prompt.endswith(ANSWER)
        assert self.tok.decode(prefix,clean_up_tokenization_spaces=False)==prompt
        for s,t in zip(self.strings,self.suffixes):
            assert self.tokens(prompt+s)==prefix+t and self.tok.decode(t)==s
        return prompt,prefix

def length_stats(rows,prompt):
    lengths=[]
    for start in range(0,len(rows),128):
        chunk=rows[start:start+128]
        texts=[prompt.render(x['text']) for x in chunk]
        targets=[prompt.strings[x['label_id']] for x in chunk]
        toks=prompt.tok(texts+[s+t for s,t in zip(texts,targets)],add_special_tokens=False,truncation=False,return_attention_mask=False)['input_ids']
        for r,p,full in zip(chunk,toks[:len(chunk)],toks[len(chunk):]):
            assert full==p+prompt.suffixes[r['label_id']]
            lengths.append(len(full))
    stats={k:float(v) for k,v in zip(['min','p50','p90','p95','p99','max'],np.percentile(lengths,[0,50,90,95,99,100]))}
    stats['max_id']=rows[int(np.argmax(lengths))]['id']
    return stats

def prepare():
    if (LOCKS/'train_protocol.json').exists():
        raise RuntimeError('R06 already locked')
    cfg=params()
    rows,mapping=raw('train')
    val,train=stratify(rows,cfg['n_validation'],cfg['split_seed'])
    train=ordered(train,cfg['train_seed'])
    save(DATA/'mapping.json',mapping)
    save_lines(DATA/'train.jsonl',train)
    save_lines(DATA/'validation.jsonl',val)
    ref=train[:3]
    toy={}
    for r in train:
        toy.setdefault(r['label_id'],r)
        if len(toy)==8:break
    save(DATA/'pilot_ids.json',dict(reference=[r['id'] for r in ref],memory=[r['id'] for r in toy.values()],
        warmup=[r['id'] for r in train[:20]],benchmark=[r['id'] for r in train[20:148]],speed=[r['id'] for r in train[148:356]]))
    p=Prompt(mapping=mapping)
    for r in ref:
        p.verify(r['text'])
    rendered,prefix=p.verify(ref[0]['text'])
    write(DATA/'example_prompt.txt',rendered)
    save(DATA/'tokens.json',dict(id=ref[0]['id'],prefix_ids=prefix,prefix_utf8_hex=rendered.encode().hex(),
        suffixes=[dict(text=s,ids=t) for s,t in zip(p.strings,p.suffixes)],eos_ids=sorted(p.stop_ids),target=ref[0]['label_id']))
    stats=group_audit(rows)
    stats['partition']={}
    for name,part in [('train',train),('validation',val)]:
        stats['partition'][name]=dict(n=len(part),by_class=dict(sorted(Counter(r['label_id'] for r in part).items())),lengths_including_suffix=length_stats(part,p))
        announce(phase='R01',split=name,lengths=stats['partition'][name]['lengths_including_suffix'],n=len(part))
    stats['config']=dict(split_seed=cfg['split_seed'],order_seed=cfg['train_seed'],dataset_revision=read(CONFIG/'sources.json')['dataset']['revision'])
    stats['group_overlap']=len({r['group'] for r in train}&{r['group'] for r in val})
    stats['context_checked']=dict(all_suffixes=len(ref)*77,all_gold=len(rows))
    stats['files']=hashes([DATA/n for n in ('mapping.json','train.jsonl','validation.jsonl','pilot_ids.json','tokens.json','example_prompt.txt')])
    assert not stats['group_overlap'] and max(v['lengths_including_suffix']['max'] for v in stats['partition'].values())<=cfg['sequence_cap']
    save(CHECKS/'R01.json',stats)
    announce(phase='R01',unique=stats['unique_text'],duplicates=len(stats['duplicates']),conflicts=len(stats['label_conflicts']),files=stats['files'])

def prepare_test():
    lock=read(LOCKS/'test_protocol.json')
    validate_hashes(lock['files'])
    rows,mapping=raw('test')
    assert read(DATA/'mapping.json')==mapping
    pools={k:lines(DATA/(k+'.jsonl')) for k in ['selected','validation','train']}
    stats=group_audit(rows)
    stats['by_class']=dict(Counter(x['label_id'] for x in rows))
    stats['overlaps']={}
    for name,part in pools.items():
        index=defaultdict(list)
        for r in part:index[r['group']].append(r)
        stats['overlaps'][name]=[dict(id=r['id'],label_id=r['label_id'],matches=[(m['id'],m['label_id']) for m in index[r['group']]]) for r in rows if r['group'] in index]
    stats['lengths_including_suffix']=length_stats(rows,Prompt())
    save_lines(DATA/'test.jsonl',rows,immutable=True)
    stats['sha256']=sha(DATA/'test.jsonl')
    stats['test_protocol_sha256']=sha(LOCKS/'test_protocol.json')
    save(CHECKS/'test_data.json',stats,immutable=True)
    announce(phase='R12_data',n=len(rows),overlaps={k:len(v) for k,v in stats['overlaps'].items()},sha256=stats['sha256'])

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['train','test'])
    prepare() if parser.parse_args().split=='train' else prepare_test()
