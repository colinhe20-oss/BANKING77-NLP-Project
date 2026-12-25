"""Check content and artifacts without treating a pending run as completed."""
from pathlib import Path
import argparse,re
from PIL import Image
from src.common import ROOT, read, sha, write
from .prepare import HERE, PLAN, CFG, fingerprint
from .sync import REPORT, CHECK, status, export_check


def verify(require_final=False):
    assert __debug__
    label,done=status()
    if require_final and not done:
        raise RuntimeError('GPU run or statistical aggregation still pending')
    if export_check(label)!=read(CHECK):
        raise RuntimeError('export certificate stale')
    names=['method_prefix_tree','method_loss_unified','method_stage3']
    if done: names.extend(['stage3_results','stage3_pair','stage3_joint'])
    for name in names:
        f=REPORT/'figures'/name
        with Image.open(f.with_suffix('.png')) as im:
            assert im.width>1800 and im.height>700 and min(im.info['dpi'])>=299
            im.verify()
        pdf=f.with_suffix('.pdf').read_bytes()
        assert pdf.startswith(b'%PDF') and b'%%EOF' in pdf[-1024:]
    for doc in [HERE/'README.md',ROOT/'README.md',ROOT/'EXPERIMENT_TRACKER.md',REPORT/'REPORT_DRAFT.md']:
        for path in re.findall(r'\]\(([^)\s]+)\)',doc.read_text(encoding='utf-8')):
            if path.startswith(('http://','https://','#')): continue
            assert (doc.parent/path).exists() or (ROOT/path).exists(),(doc,path)
    print(label,'protocol',fingerprint(),'verified',len(names),'diagram pairs')


def update_manifest():
    from analysis.verify_delivery import MAN, subjects, verify as old_verify
    old_verify()
    old={p:h for h,p in (l.split('  ',1) for l in MAN.read_text(encoding='utf8').splitlines())}
    permitted={'README.md','EXPERIMENT_TRACKER.md','analysis/tracker.py',
               'report/build_docx.py','report/build_method_figures.py','report/REPORT_DRAFT.md','report/VIDEO_SCRIPT.md',
               'report/NLP_Project_Report.docx','report/NLP_Project_Report.txt'}
    permitted.update('report/figures/'+fig+'.'+ext for ext in ['png','pdf']
                     for fig in ['method_stage3','method_prefix_tree','method_loss_unified','stage3_results','stage3_pair','stage3_joint'])
    new={p.relative_to(ROOT).as_posix():sha(p) for p in sorted(subjects())}
    assert not old.keys()-new.keys(), 'existing file missing'
    changed={k for k,v in new.items() if old.get(k)!=v}
    unexpected={k for k in changed if k not in permitted and not k.startswith('extensions/stage3/')}
    if unexpected: raise ValueError(sorted(unexpected))
    unfinished=sorted(k for k in changed if k.endswith(('.working','.partial','.writing','.lock')))
    if unfinished: raise ValueError(('unfinished outputs',unfinished))
    print('changed', sorted(changed & old.keys()),'added',len(new)-len(old),'untouched',len(old)-len(changed & old.keys()))
    if changed:
        write(MAN,''.join(v+'  '+k+'\n' for k,v in new.items()))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--final',action='store_true')
    ap.add_argument('--update-manifest',action='store_true')
    args=ap.parse_args()
    verify(args.final)
    if args.update_manifest: update_manifest()
