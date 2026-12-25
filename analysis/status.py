"""Read-only progress except an optional GPU telemetry append, no model imports."""
from pathlib import Path
import time, json, argparse, subprocess, os, datetime
ROOT=Path(__file__).resolve().parents[1]
def last_record(p):
    with p.open('rb') as f:
        f.seek(0,2)
        f.seek(max(0,f.tell()-32768))
        content=f.read()
    lines=content.splitlines(keepends=True)
    for line in reversed(lines):
        if line.endswith(b'\n'):
            try:return json.loads(line)
            except (ValueError,UnicodeDecodeError):continue
    return {}
def count(path):
    if not path.exists():return 0
    with path.open('rb') as f:return sum(chunk.count(b'\n') for chunk in iter(lambda:f.read(2**20),b''))
def snapshot(append=False):
    stamp=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    logs=ROOT/'logs'
    fields='name,pstate,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.free,clocks.sm,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown'
    d={'time':stamp}
    try:
        proc=subprocess.run(['nvidia-smi','--query-gpu='+fields,'--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=7,check=True)
        d.update(dict(zip(fields.split(','),proc.stdout.strip().split(', '))))
    except Exception as exc:d['gpu_query_error']=str(exc)
    stats={}
    for arm in 'BSTH':
        base=ROOT/'runs'/arm
        if not base.exists(): continue
        rows={}
        u=base/'updates.jsonl'
        if u.exists():
            entry=last_record(u)
            rows['updates']=entry.get('step',0)
            rows['loss']=entry.get('loss')
            rows['s']=entry.get('seconds')
            rows['checkpoint_at']=int((base/'resume.pt').stat().st_mtime) if (base/'resume.pt').exists() else None
        for split in ['validation','test']:
            folder=base/split
            if folder.exists():
                for mode in 'GP':
                    p=folder/(mode+'.jsonl')
                    rows[split+mode]=count(p if p.exists() else folder/(mode+'.jsonl.working'))
        stats[arm]=rows
    d['progress']=stats
    print(json.dumps(d,ensure_ascii=False))
    if append:
        with (logs/'telemetry.jsonl').open('a',encoding='utf-8',newline='\n') as f:f.write(json.dumps(d,ensure_ascii=False)+'\n')
    latest=sorted(logs.glob('*.meta.json'),key=lambda p:p.stat().st_mtime)
    if latest:
        k=latest[-1].name.split('.')[0]
        for ext in ['log','err']:
            p=logs/(k+'.'+ext)
            if not p.exists():continue
            if ext=='log':
                print(k,'log age (s)',round(time.time()-p.stat().st_mtime,1),str(last_record(p))[:700])
            elif p.stat().st_size:
                print('stderr tail',p.read_text(encoding='utf-8',errors='replace')[-1000:])
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--append',action='store_true')
    snapshot(ap.parse_args().append)
