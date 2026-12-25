"""Semantic evaluation with independent, atomic 100-question blocks."""
import numpy as np
from src.common import lines, read, save, save_lines, DATA, sha, announce, sha_bytes, dump
from src.data import Prompt
from src.model import adapter_load, cleanup, device_report
from src.infer import Predictor
from src.metrics import metrics
from .mapping import mapped_prompt, restore
from .prepare import PLAN, CFG, IDENTITY
from .train import validate_training


def schedule():
    for split in ('validation','test'):
        for name,m in read(PLAN/'conditions.json').items():
            if name!='original' and split=='validation':
                continue
            for mode in (('G','P') if name=='original' else ('P',)):
                yield split,name,mode,m


def folder_for(folder,split,name,mode):
    return folder/'eval'/split/name/mode


def collection(folder,split,name,mode,m,seal,adapter):
    return dict(protocol=seal,adapter_sha=adapter,split=split,condition=name,mode=mode,
                mapping_sha=sha_bytes(dump(m).encode()),run=folder.name)


def check_rows(rows,truth,m,mode):
    if len(rows)!=len(truth):
        raise ValueError('incomplete block')
    for r,t in zip(rows,truth,strict=True):
        y=t['label_id']
        assert (r['id'],r['text_sha'],r['label_id'],r['gold_code'])==(t['id'],t['sha256'],y,m['code'][y])
        assert r['pred_code']==(m['code'][r['pred']] if r['valid'] else -1)
        if mode=='P':
            assert len(r['p'])==len(r['q'])==len(r['scores'])==77
            assert 0<=r['r']<77 and 0<=r['q_top']<77 and abs(sum(r['q'])-1)<2e-5
            assert r['q'][r['q_top']]==max(r['q'])
            assert len(r['gold_m'])==3 and all(0<=x<=1.00002 for x in r['gold_m'])


def summarize(rows,items,mode,m=IDENTITY):
    # Validate argmax in code order, including exact ties, with unmodified probabilities.
    code=m['code']
    expected={r['id']:code[r['label_id']] for r in items}
    if code==IDENTITY['code']:
        return metrics(rows,expected,mode)
    assert mode=='P'
    coded=[dict(r,label_id=r['gold_code'],pred=r['pred_code'],
                p=[r['p'][y] for y in m['inverse']]) for r in rows]
    stats=metrics(coded,expected,mode)
    stats['confusion']=np.asarray(stats['confusion'])[np.ix_(code,code+[77])].tolist()
    stats['per_class_f1']=[stats['per_class_f1'][j] for j in code]
    stats['macro_f1']=float(np.mean(stats['per_class_f1']))
    return stats


def fetch(folder,split,name,mode,m,seal,adapter,truth):
    dest=folder_for(folder,split,name,mode)
    s=read(dest/'summary.json')
    assert s['identity']==collection(folder,split,name,mode,m,seal,adapter)
    assert sha(dest/'preds.jsonl')==s['sha256']
    rows=lines(dest/'preds.jsonl')
    check_rows(rows,truth,m,mode)
    assert summarize(rows,truth,mode,m)==s['metrics']
    return rows


def evaluate(folder,arm,seed,seal):
    info=validate_training(folder,arm,seed,seal)
    adapter=info['adapter_sha']
    cleanup()
    dev=device_report()
    assert info['gpu']==dev['name'] and info['torch']==dev['torch']
    prompts=Prompt()
    model=None
    warm=lines(DATA/'selected.jsonl')[:20]
    data={s:lines(DATA/f'{s}.jsonl') for s in ['validation','test']}
    for split,name,mode,m in schedule():
        items=data[split]
        dest=folder_for(folder,split,name,mode)
        ident=collection(folder,split,name,mode,m,seal,adapter)
        if (dest/'summary.json').exists():
            fetch(folder,split,name,mode,m,seal,adapter,items)
            continue
        save(dest/'identity.json',ident,immutable=True)
        if model is None:
            model=adapter_load(folder/'adapter')
        predictor=Predictor(model,mapped_prompt(prompts,m))
        def predict(r):
            encoded=dict(r,label_id=m['code'][r['label_id']])
            ans=restore(predictor.predict(encoded,mode),m)
            return dict(ans,text_sha=r['sha256'])
        for t in warm:
            predict(t)
        rows=[]
        width=CFG['eval_flush']
        for i in range(0,len(items),width):
            p=dest/'blocks'/f'{i:05d}.jsonl'
            subset=items[i:i+width]
            if not p.exists():
                save_lines(p,[predict(x) for x in subset],immutable=True)
            block=lines(p)
            check_rows(block,subset,m,mode)
            rows.extend(block)
            if i%500==0:
                announce(run=folder.name,split=split,condition=name,mode=mode,n=len(rows))
        stats=summarize(rows,items,mode,m)
        save_lines(dest/'preds.jsonl',rows,immutable=True)
        save(dest/'summary.json',dict(identity=ident,device=dev,sha256=sha(dest/'preds.jsonl'),metrics=stats),immutable=True)
        fetch(folder,split,name,mode,m,seal,adapter,items)
        # Remove only this collection's verified transient shards.
        for i in range(0,len(items),width):
            p=dest/'blocks'/f'{i:05d}.jsonl'
            if not p.is_symlink() and lines(p)==rows[i:i+width]:
                p.unlink()
        announce(phase='eval_done',run=folder.name,split=split,condition=name,mode=mode,n=len(rows))
