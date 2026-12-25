"""Immutable, hash-verified R06 and R11 manifests. Test is inaccessible before R11."""
import argparse, math, os, sys
from pathlib import Path
import numpy as np
from .common import ROOT, CONFIG, CHECKS, LOCKS, DATA, RUNS, MODEL, LABELS, ARMS, read, lines, sha, save, save_lines, hashes, validate_hashes, params, now, announce
from .data import stratify,ordered
from .model import device_report

def freeze_training(hours):
    dst=LOCKS/'train_protocol.json'
    if dst.exists() or any(RUNS.iterdir()):
        raise RuntimeError('R06 already frozen or runs exist')
    cfg=params()
    r1=read(CHECKS/'R01.json')
    speed=read(CHECKS/'R06.json')
    dev=device_report()
    assert speed['device']==dev and speed['cfg']==sha(CONFIG/'experiment.json') and speed['passed']
    assert speed['eval']['P']['n']==speed['eval']['G']['n']==128 and not speed['paired']['g_r_violations']
    assert all(speed['training'][arm]['updates']>=10 for arm in 'STH')
    assert r1['group_overlap']==0 and r1['partition']['train']['n']==9003 and r1['partition']['validation']['n']==1000
    validate_hashes(r1['files'])
    init=read(CHECKS/'init.json')
    validate_hashes(init['files'])
    ih=sha(ROOT/'initial/adapter_model.safetensors')
    for name in ['R02','R03','teacher_forcing']:
        assert read(CHECKS/f'{name}.json')['passed']
    r4=read(CHECKS/f"R04_{cfg['eval_precision']}.json")
    assert r4['passed'] and r4['device']==dev
    assert [r['id'] for r in r4['rows']]==read(DATA/'pilot_ids.json')['reference']
    assert all(r['max_probability_error']<=.005 and r['reference_top']==r['fast_top'] for r in r4['rows'])
    assert r4['model_sha256']==read(CONFIG/'sources.json')['model']['files']['model.safetensors']['sha256']
    assert cfg['beta']=={'S':1.,'T':0.,'H':.25} and cfg['epochs']==1 and cfg['effective_batch']==16
    assert cfg['eval_batch_size']==1 and cfg['warmup_examples']==20 and cfg['extensions']==[]
    assert cfg['train_seed']==42 and cfg['split_seed']==2026 and cfg['ece_bins']==15
    assert all(speed['training'][arm]['init']==ih for arm in 'STH')
    for arm in 'ST':
        mem=read(CHECKS/'memory'/arm/'summary.json')
        validate_hashes(mem['files'])
        assert mem['device']==dev and mem['init']==ih and mem['passed'] and mem['hits']>=7 and mem['identical_after_reload']
    candidates=[r for r in speed['budget'] if r['total_with_margin_h']<=hours]
    if not candidates:
        raise RuntimeError('no predeclared size fits')
    budget=max(candidates,key=lambda r:r['n'])
    n=budget['n']
    pool=lines(DATA/'train.jsonl')
    rows=pool if len(pool)==n else ordered(stratify(pool,n,cfg['split_seed'])[0],cfg['train_seed'])
    assert set(r['label_id'] for r in rows)==set(LABELS)
    assert not {r['group'] for r in rows}&{r['group'] for r in lines(DATA/'validation.jsonl')}
    save_lines(DATA/'selected.jsonl',rows,immutable=True)
    required=[*(ROOT/'src').glob('*.py'),*(ROOT/'tests').glob('*.py'),*(ROOT/'scripts').glob('*.py'),
        *CONFIG.glob('*.json'),ROOT/'requirements.txt',*MODEL.glob('*'),*DATA.glob('*.json*'),DATA/'example_prompt.txt',
        *(DATA/'raw').glob('train-*.parquet'),*(ROOT/'initial').glob('*'),*CHECKS.glob('*.json'),
        *(CHECKS/'speed').glob('*.jsonl'),*(CHECKS/'memory').glob('*/summary.json')]
    files=hashes(required)
    assert files['assets/qwen/model.safetensors']==r4['model_sha256']
    assert not (DATA/'test.jsonl').exists() and not list((DATA/'raw').glob('test-*'))
    stamp=dict(timestamp=now(),command='python -m src.protocol train --hours '+str(hours),device=dev,config=cfg,
        sources=read(CONFIG/'sources.json'),n_train=n,updates=budget['updates'],n_validation=cfg['n_validation'],n_test=cfg['n_test'],
        initial_sha256=ih,net_gpu_hours=hours,budget=budget,files=files,init_source='same initial adapter for each independent one-epoch run',
        evaluation='FP32 after BF16 failed the fixed 3x77 cache equivalence tolerance; BF16 base tensors cast losslessly. All 8 rows use the same SDPA, batch=1 and 20 training warmups.',
        timing='CUDA synchronized before rendering and after parsing and CPU transfer. No cross-question cache. Diagnostic replay and disk I/O are outside.',
        training='sum over 3 suffix tokens, mean over actual update size incl last, right padding after last supervised position; warmup ceil(5%); decay to zero after last step',
        test_data_downloaded=False)
    save(dst,stamp,immutable=True)
    announce(phase='R06_lock',n=n,budget=budget,files=len(files),sha256=sha(dst))

def check_train_lock(device=True):
    lock=read(LOCKS/'train_protocol.json')
    validate_hashes(lock['files'])
    assert params()==lock['config']
    if device and device_report()!=lock['device']:
        raise RuntimeError('device changed')
    return lock

def check_arm(arm,lock):
    if arm=='B':
        return lock['files']['assets/qwen/model.safetensors']
    path=RUNS/arm
    meta=read(path/'training.json')
    validate_hashes(meta['files'])
    history=lines(path/'updates.jsonl')
    assert meta['arm']==arm and meta['beta']==lock['config']['beta'][arm]
    assert meta['updates']==len(history)==lock['updates'] and meta['n']==lock['n_train']
    assert meta['protocol']==sha(LOCKS/'train_protocol.json') and meta['init']==lock['initial_sha256']
    assert meta['device']==lock['device'] and meta['seed']==lock['config']['train_seed']
    assert meta['order']==sha(DATA/'selected.jsonl')
    assert [r['step'] for r in history]==list(range(1,len(history)+1))
    assert [i for r in history for i in r['ids']]==[r['id'] for r in lines(DATA/'selected.jsonl')]
    assert all(math.isfinite(r['loss']) and math.isfinite(r['grad_norm']) for r in history)
    return sha(path/'adapter/adapter_model.safetensors')

def freeze_test():
    from .evaluation import summarize
    dst=LOCKS/'test_protocol.json'
    if dst.exists():
        raise RuntimeError('test already frozen')
    lock=check_train_lock()
    required=[LOCKS/'train_protocol.json',ROOT/'scripts/fetch.py']
    adapters={};valid={}
    assert not (DATA/'test.jsonl').exists() and not list((DATA/'raw').glob('test-*'))
    for arm in ARMS:
        p=RUNS/arm
        adapters[arm]=check_arm(arm,lock)
        if arm!='B':
            required.extend([p/'training.json',p/'identity.json',p/'updates.jsonl',*(p/'adapter').glob('*')])
        q=p/'validation'
        valid[arm]=summarize(arm,'validation',adapters[arm],verify=True)
        required.extend(q.glob('*.json*'))
    assert len(set(adapters.values()))==4
    files=hashes(required)
    stamp=dict(timestamp=now(),test_data_downloaded=False,device=lock['device'],files=files,weights=adapters,
        n_validation_records=8*lock['n_validation'],n_test_questions=lock['n_test'],n_test_records=8*lock['n_test'],
        methods=list(ARMS),decision=['G','P'],diagnostics=['R','Q'],chosen_checkpoint='single epoch final',
        decision_protocol=lock['config'],extra_runs=[],validation_review=valid,
        acceptance='all four weight identities and eight validation rows checked before any test data retrieval')
    save(dst,stamp,immutable=True)
    announce(phase='R11_lock',files=len(files),sha256=sha(dst),n_validation=stamp['n_validation_records'])

if __name__=='__main__':
    assert __debug__
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['train','test'])
    parser.add_argument('--hours',type=float)
    args=parser.parse_args()
    if args.stage=='train':
        if args.hours is None or args.hours<=0:raise ValueError('explicit --hours required')
        freeze_training(args.hours)
    else:freeze_test()
