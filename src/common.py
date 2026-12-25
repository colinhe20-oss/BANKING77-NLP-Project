from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os, sys

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'assets/qwen'
DATA = ROOT / 'data'
CHECKS = ROOT / 'checks'
RUNS = ROOT / 'runs'
LOCKS = ROOT / 'locks'
CONFIG = ROOT / 'configs'
RESULTS = ROOT / 'results'
LABELS = range(77)
ARMS = ('B', 'S', 'T', 'H')

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def hashes(paths):
    return {str(p.relative_to(ROOT).as_posix()):sha(p) for p in sorted(paths) if p.is_file()}

def validate_hashes(files):
    for name,expected in files.items():
        if not (ROOT/name).is_file() or sha(ROOT/name) != expected:
            raise ValueError(f'file mismatch: {name}')

def dump(obj, pretty=False):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2 if pretty else None, separators=None if pretty else (',',':'))

def write(path, text, immutable=False):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    b=text.encode('utf-8')
    if immutable and path.exists():
        if path.read_bytes() != b:
            raise RuntimeError(f'locked: {path}')
        return
    tmp=path.with_name(path.name+f'.{os.getpid()}.partial')
    tmp.write_bytes(b)
    tmp.replace(path)

def save(path, obj, **kw):
    write(path, dump(obj,True)+'\n', **kw)

def save_lines(path, rows, **kw):
    write(path, ''.join(dump(x)+'\n' for x in rows),**kw)

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def lines(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(s) for s in f]

def announce(**kw):
    print(dump(dict(utc=now(),**kw)),flush=True)

def params():
    return read(CONFIG/'experiment.json')
