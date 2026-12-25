"""Final artifact inventory, links, consistency and integrity checks. Read-only with --check."""
from __future__ import annotations
import argparse,csv,hashlib,json,re,os
from collections import Counter
from pathlib import Path
from datetime import datetime,timezone
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
MAN=ROOT/'ARTIFACTS.sha256'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def get(p):return json.loads((ROOT/p).read_bytes())
def rows(p):
    with (ROOT/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def verify_exports(split,per):
    """Check the user-facing CSVs against complete raw records, including wrong answers."""
    base='results/'+split+'/'
    expected=[json.loads(t) for t in (ROOT/f'data/{split}.jsonl').read_bytes().splitlines()]
    assert [(x['id'],x['label_name'],str(x['label_id']),x['text']) for x in expected]==[
        (r['id'],r['label'],r['label_id'],r['text']) for r in per]
    names={m['label_id']:m['label_name'] for m in get('data/mapping.json')}
    names[-1]='invalid'
    class_counts=rows(base+'class_metrics.csv')
    confusions=rows(base+'confusions.csv')
    paired=rows(base+'decomposition.csv')
    for a in 'BSTH':
        for m in 'GP':
            code=f'{a}-{m}'
            folder=ROOT/'runs'/a/split
            truth=Counter()
            correct=Counter()
            mistakes=Counter()
            with (folder/(m+'.jsonl')).open(encoding='utf-8') as f:
                for line,flat in zip(f,per,strict=True):
                    r=json.loads(line)
                    assert r['id']==flat['id'] and r['label_id']==int(flat['label_id'])
                    assert r['pred']==int(flat[code]) and r['conf']==float(flat[code+'_conf'])
                    if m=='G':assert r['raw']==flat[code+'_raw']
                    else:assert (r['r'],r['q_top'])==(int(flat[a+'-R']),int(flat[a+'-Q']))
                    y=names[r['label_id']]
                    truth[y]+=1
                    if r['pred']==r['label_id']:correct[y]+=1
                    else:mistakes[y,names[r['pred']]]+=1
            group=[x for x in class_counts if x['run']==code]
            assert len(group)==77 and {x['label_name'] for x in group}==set(truth)
            for x in group:
                name=x['label_name']
                assert (int(x['n']),int(x['correct']),int(x['invalid']))==(
                    truth[name],correct[name],mistakes[name,'invalid'])
            errors=[x for x in confusions if x['run']==code]
            assert len(errors)==len(mistakes)
            assert {(r['truth'],r['pred']):int(r['count']) for r in errors}==dict(mistakes)
        row,=[x for x in paired if x['arm']==a]
        for method in 'GRPQ':
            assert int(row[method+'_correct'])==sum(r['label_id']==r[a+'-'+method] for r in per)
        for name in ['A','B','C','net','R_minus_G','P_minus_R']:
            assert int(row[name])==get(f'runs/{a}/{split}/summary.json')['pair'][name if name in 'ABC' else name.lower()]
    if split=='test':
        examples=get('results/test/cases.json')
        as_csv=rows(base+'cases.csv')
        assert as_csv==[{k:str(v) for k,v in case.items()} for case in examples]
        indexed={r['id']:r for r in per}
        def name(i):
            return f'[{i+1:02d}] {names[i]}' if i>=0 else 'invalid'
        assert max(Counter((c['arm'],c['category']) for c in examples).values())<=2
        for case in examples:
            flat=indexed[case['id']]
            assert case['truth']==name(int(flat['label_id'])) and case['text']==flat['text']
            for method in 'GRPQ':
                col=case['arm']+'-'+method
                assert case[method]==name(int(flat[col]))
                if method in 'GP':assert case[method+'_conf']==float(flat[col+'_conf'])
            assert case['G_raw']==flat[case['arm']+'-G_raw']
            if case['T_P']:
                assert case['T_P']==name(int(flat['T-P'])) and case['T_P_conf']==float(flat['T-P_conf'])

def verify_findings():
    """Regression checks for the hand-written interpretation of this archived run only."""
    per=rows('results/test/per_item.csv')
    s,t,h=('S-P','T-P','H-P')
    hits={m:{r['id'] for r in per if r[m]==r['label_id']} for m in (s,t,h)}
    assert [len(hits[m]) for m in (s,t,h)]==[2445,2459,2445]
    assert len(hits[h]-hits[t])==44 and len(hits[t]-hits[h])==58
    assert len(hits[h]-hits[s])==len(hits[s]-hits[h])==55
    assert sum(r[h]!=r[s] for r in per)==190
    assert sum(r[s]!=r[h] and r['label_id'] not in (r[s],r[h]) for r in per)==80
    assert [sum(r[a+'-P']!=r[a+'-Q'] for r in per) for a in 'BSTH']==[11,0,0,1]
    diff,=[json.loads(x) for x in (ROOT/'runs/H/test/P.jsonl').read_bytes().splitlines()
            if json.loads(x)['id']=='test:01367']
    assert [diff[k]+1 for k in ('pred','q_top','label_id')]==[34,73,30]
    assert [round(100*diff[k][i],4) for k in ('p','q') for i in (33,72)]==[11.8930,11.8899,11.8422,11.8881]
    b={int(r['bin']):r for r in rows('results/test/bins.csv') if r['run']==h}
    assert int(b[14]['n'])==1395 and round(float(b[14]['accuracy'])*1395)==1370
    assert int(b[4]['n'])==81 and [round(float(b[4][k])*100,2) for k in ('confidence','accuracy')]==[30.09,17.28]
    conf={(r['run'],r['truth'],r['pred']):int(r['count']) for r in rows('results/test/confusions.csv')}
    assert [conf[m,'card_delivery_estimate','card_arrival'] for m in (s,t,h)]==[16,16,15]
    assert all(r['id'] in hits[m] for r in get('checks/test_data.json')['overlaps']['selected'] for m in (s,t,h))
    assert len(get('checks/test_data.json')['overlaps']['selected'])==7

def subjects():
    skip={'.venv','.cache','.git','.codex-tmp','__pycache__','node_modules','.aris'}
    for path,dirs,files in os.walk(ROOT):
        dirs[:]=[d for d in dirs if d not in skip and not d.startswith('torchinductor_')]
        for f in files:
            p=Path(path)/f
            if p!=MAN and p.suffix!='.pyc':
                assert not p.is_symlink() and p.resolve().is_relative_to(ROOT)
                yield p

def verify_extensions_and_report():
    """Verify Stage-2 extension outputs, full test KL audit, figures, and report exports."""
    ext=ROOT/'extensions'
    if not ext.is_dir():return
    assert not list((ext/'runs').rglob('*.working')) and not list((ext/'runs').rglob('*.writing'))
    assert not list((ext/'results').rglob('*.working')) and not list((ext/'results').rglob('*.writing'))
    s2=get('extensions/results/summary.json')
    expected_arms={'B','S_s42','T_s42','H_s42','S_s43','T_s43','H_s43','S_s44','T_s44','H_s44',
                   'KL005','KL020','KL050','HN_M','HN_F','HN_C'}
    assert {r['arm'] for r in s2['rows']}==expected_arms
    assert all(s2['multiseed'][m]['n_seeds']==3 for m in 'STH')
    cal=get('extensions/results/calibration.json')
    assert len(cal)==16
    bq_re=get('extensions/results/boolq_B_recheck.json')
    assert bq_re['n_unique']==1000 and bq_re['matching_prior_rows_except_timing']==551
    kl_sum=get('extensions/results/kl_full_test/summary.json')
    kl_ver=get('extensions/results/kl_full_test/verification.json')
    assert kl_ver['verified'] and kl_ver['records']==9*3080 and kl_ver['n_classes']==77
    assert len(kl_sum)==9
    for arm,info in kl_sum.items():
        assert info['n']==3080 and info['n_classes']==77
        assert sha(ROOT/info['records'])==info['records_sha256']
    for rel in ['extensions/results/figures/stage2_boolq','extensions/results/figures/stage2_kl_pareto',
                'extensions/results/figures/stage2_hard_negatives','extensions/results/figures/stage2_multiseed',
                'report/figures/method_prefix_tree','report/figures/method_loss_unified']:
        fig=ROOT/rel
        with Image.open(fig.with_suffix('.png')) as im:
            assert im.width>1800 and im.height>700 and min(im.info['dpi'])>=299
            im.verify()
        pdf=fig.with_suffix('.pdf').read_bytes()
        assert pdf.startswith(b'%PDF') and b'%%EOF' in pdf[-1024:] and len(pdf)>10000
    for rdoc in ['report/REPORT_DRAFT.md','report/NLP_Project_Report.docx','report/NLP_Project_Report.txt','report/VIDEO_SCRIPT.md']:
        assert (ROOT/rdoc).is_file() and (ROOT/rdoc).stat().st_size>1000,rdoc
    txt_lines=(ROOT/'report/NLP_Project_Report.txt').read_text(encoding='utf-8').splitlines()
    assert 'text' not in [ln.strip() for ln in txt_lines],'stray code fence label in NLP_Project_Report.txt'

def verify():
    for source in get('logs/course_before.json'):
        candidates=[
            ROOT/'2026fall大作业选题及要求'/source['Name'],
            ROOT/source['Name'],
            ROOT.parent/'2026fall大作业选题及要求'/source['Name'],
            ROOT.parent/source['Name'],
        ]
        found=next((c for c in candidates if c.is_file()),None)
        if found is None and source['Name'].endswith('.pptx'):continue
        assert found is not None and sha(found)==source['Hash'].lower(),source['Name']
    for lock in ['train','analysis','test']:
        m=get(f'locks/{lock}_protocol.json')
        for p,h in m['files'].items():assert sha(ROOT/p)==h,p
    assert get('locks/test_protocol.json')['test_data_downloaded']==False
    assert get('checks/test_data.json')['test_protocol_sha256']==sha(ROOT/'locks/test_protocol.json')
    assert get('checks/test_data.json')['sha256']==sha(ROOT/'data/test.jsonl')
    assert get('logs/r11.log')['sha256']==sha(ROOT/'locks/test_protocol.json')
    assert sha(ROOT/'locks/analysis_protocol.json') in (ROOT/'logs/seal_analysis.log').read_text(encoding='utf-8-sig')
    assert get('logs/test_data.log')['sha256']==sha(ROOT/'data/test.jsonl')
    stamps=[get('locks/train_protocol.json')['timestamp'],get('locks/analysis_protocol.json')['utc'],
            get('locks/test_protocol.json')['timestamp'],get('logs/test_data.log')['utc'],
            get('logs/r12_test.meta.json')['started']]
    dates=[datetime.fromisoformat(x) for x in stamps]
    assert all(t<u for t,u in zip(dates,dates[1:]))
    total=0
    for split,n in [('validation',1000),('test',3080)]:
        base='results/'+split+'/'
        independent=get(f'checks/recompute_{split}.json')
        assert independent['passed'] and independent['n_predictions']==8*n
        assert independent['checker_sha256']==sha(ROOT/'analysis/independent.py')
        for f,h in independent['files'].items():assert sha(ROOT/f)==h,f
        data=get(base+'summary.json')
        assert data['n']==n and data['n_predictions']==8*n
        total+=8*n
        per=rows(base+'per_item.csv')
        assert len(per)==len({r['id'] for r in per})==n
        verify_exports(split,per)
        assert len(rows(base+'class_metrics.csv'))==77*8
        weights={'B','S','T','H'}
        assert set(data['paired'])==weights
        main=rows(base+'metrics.csv')
        assert len(main)==8
        md=(ROOT/base/'RESULTS.md').read_text(encoding='utf-8')
        for item in main:
            code=item['run']
            ref=independent['results'][code]
            a,m=code.split('-')
            assert f'[{code}](../../runs/{a}/{split}/{m}.jsonl)' in md
            assert int(item['n'])==n and int(item['correct'])==ref['correct']
            assert int(item['correct'])==sum(x['label_id']==x[code] for x in per)
            assert int(item['valid_count'])==sum(x[code]!='-1' for x in per)
            assert sum(int(x['n']) for x in rows(base+'bins.csv') if x['run']==code)==n
            for k1,k2 in [('accuracy_pct','accuracy'),('macro_f1_pct','macro_f1'),('ece_pct','ece'),('valid_pct','valid_rate'),('mean_ms','latency_mean_ms'),('p50_ms','p50_ms'),('p95_ms','p95_ms')]:
                factor=100 if k1.endswith('_pct') else 1
                assert abs(float(item[k1])-factor*ref[k2])<1e-7
            assert sha(ROOT/f'runs/{a}/{split}/{m}.jsonl')==item['sha256']
            rel=get(f'runs/{a}/{split}/{m}.protocol.json')
            assert rel['precision']=='float32' and not rel['tf32'] and rel['batch_size']==1
            assert rel['device']==get('locks/train_protocol.json')['device']
        for d in data['paired'].values():
            assert not d['g_r_violations'] and d['A']+d['B']-d['C']==d['net']==d['r_minus_g']+d['p_minus_r']
        for key in ['ablation','decomposition','reliability']+(['training'] if split=='test' else []):
            fig=ROOT/base/'figures'/key
            with Image.open(fig.with_suffix('.png')) as im:
                assert im.width>2000 and im.height>1300 and min(im.info['dpi'])>=299
                im.verify()
            pdf=fig.with_suffix('.pdf').read_bytes()
            assert pdf.startswith(b'%PDF') and b'%%EOF' in pdf[-1024:] and len(pdf)>10000
    bs=get('results/test/bootstrap.json')
    assert bs['seed']==2026 and bs['replicates']==10000 and bs['wins']+bs['losses']+bs['ties']==3080
    assert abs((bs['wins']-bs['losses'])/3080-bs['delta'])<1e-12
    for a in 'STH':
        cp=get(f'checks/cpu_checkpoint_{a}_563.json')
        assert cp['equal_to_final_adapter'] and cp['examples']==9003
    verify_findings()
    verify_extensions_and_report()
    docs=['README.md','EXPERIMENT_TRACKER.md','results/test/RESULTS.md','results/validation/RESULTS.md','results/test/FINDINGS.md']
    for extra_doc in ['checks/audit/EXPERIMENT_AUDIT.md','report/REPORT_DRAFT.md','report/VIDEO_SCRIPT.md']:
        if (ROOT/extra_doc).is_file():docs.append(extra_doc)
    for doc in docs:
        p=ROOT/doc
        for url in re.findall(r'\]\(([^)\s]+)\)',p.read_text(encoding='utf-8')):
            if url.startswith(('https://','http://','#')):continue
            assert (p.parent/url).resolve().exists() or (ROOT/url).resolve().exists(),(doc,url)
    assert not list((ROOT/'runs').rglob('*.working')) and not list((ROOT/'runs').rglob('*.writing'))
    print('verified course files, 3 seals, Stage-1 & Stage-2 results, figures, report exports, and',len(docs),'Markdown documents')
    return total

def write_manifest():
    n=verify()
    summary=dict(measured_predictions=n,test_records=24640,validation_records=8000,official_test_questions=3080,
        completed_at=datetime.now(timezone.utc).isoformat(),passed=True,
        included='Source, environment records, input files, logs, seals, adapter and optimizer checkpoints, predictions, result tables and figures',
        excluded='Virtual environment, runtime and interpreter caches, git metadata, reviewer traces, this inventory file')
    (ROOT/'checks/delivery.json').write_bytes((json.dumps(summary,indent=2)+'\n').encode())
    entries=[sha(p)+'  '+p.relative_to(ROOT).as_posix() for p in sorted(subjects())]
    MAN.write_bytes(('\n'.join(entries)+'\n').encode())
    print('wrote',len(entries),'SHA256 entries')

def check_manifest():
    entries=MAN.read_text(encoding='utf-8').splitlines()
    files={}
    for row in entries:
        h,f=row.split('  ',1)
        assert f not in files
        files[f]=h
    for f,h in files.items():
        p=ROOT/f
        assert p.is_file() and p.resolve().is_relative_to(ROOT) and sha(p)==h,f
    print('SHA256 verified',len(files),'files')
    extra=sorted({p.relative_to(ROOT).as_posix() for p in subjects()}-set(files))
    if extra:print('additional untracked artifacts',extra)

if __name__=='__main__':
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    if p.parse_args().check:verify()
    else:write_manifest()
    check_manifest()
