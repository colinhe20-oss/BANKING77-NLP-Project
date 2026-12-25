"""Fetch exact Hugging Face files. Do not retrieve test questions before R11."""
from pathlib import Path
import argparse, concurrent.futures, hashlib, json, os, time
import requests

ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / 'configs/sources.json').read_text(encoding='utf-8'))

def verify(path, spec):
    if not path.is_file() or path.stat().st_size != spec['size']:
        return False
    sha = hashlib.sha256() if spec['sha256'] else hashlib.sha1(f"blob {spec['size']}\0".encode())
    with path.open('rb') as f:
        for block in iter(lambda: f.read(2**20), b''):
            sha.update(block)
    return sha.hexdigest() == (spec['sha256'] or spec['git'])

def get(kind_name, endpoints):
    kind, name = kind_name
    item = INDEX[kind]
    spec = item['files'][name]
    path = ROOT/('assets/qwen' if kind == 'model' else 'data/raw')/Path(name).name
    path.parent.mkdir(exist_ok=True, parents=True)
    if verify(path, spec):
        print(f'ALREADY VERIFIED {name}', flush=True)
        return
    if path.exists():
        raise ValueError(f'Refusing to overwrite unverified file: {path}')
    urlpath = ('datasets/' if kind == 'dataset' else '') + item['repo'] + '/resolve/' + item['revision'] + '/' + name
    tmp = path.with_suffix(path.suffix+'.partial')
    for endpoint in endpoints:
        for n in range(2):
            try:
                start = tmp.stat().st_size if tmp.exists() else 0
                if start == spec['size'] and verify(tmp, spec):
                    tmp.replace(path)
                    return
                headers = {'Range': f'bytes={start}-'} if 0 < start < spec['size'] else {}
                tic = time.monotonic()
                with requests.get(endpoint+'/'+urlpath, stream=True, headers=headers, timeout=(12,90)) as res:
                    if res.status_code not in [200,206]:
                        raise RuntimeError(f'HTTP {res.status_code}')
                    if res.status_code == 206 and not res.headers.get('Content-Range','').startswith(f'bytes {start}-'):
                        raise ValueError('bad range')
                    with tmp.open('ab' if res.status_code == 206 else 'wb') as f:
                        for block in res.iter_content(chunk_size=2**20):
                            f.write(block)
                            if f.tell()//2**20 % 100 == 0 and len(block)==2**20:
                                print(f'{name} {f.tell()}/{spec["size"]}', flush=True)
                if not verify(tmp, spec):
                    raise ValueError(f'file check failed, {tmp.stat().st_size}/{spec["size"]} bytes')
                tmp.replace(path)
                print(f'VERIFIED {endpoint} {name} {spec["size"]} bytes {time.monotonic()-tic:.2f} s', flush=True)
                return
            except Exception as e:
                print(f'Attempt {n+1} {name} {endpoint} {type(e).__name__} {str(e).split("?")[0][:140]}',flush=True)
    raise RuntimeError(f'download failed for {name}')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('items', nargs='+', choices=['tokenizer','model','train','test'])
    ap.add_argument('--endpoint', action='append')
    opts=ap.parse_args()
    jobs=[]
    if 'test' in opts.items:
        if not (ROOT/'locks/test_protocol.json').is_file():
            raise SystemExit('test locked until R11')
    for kind,item in INDEX.items():
        for name in item['files']:
            group = ('model' if name.endswith('safetensors') else 'tokenizer') if kind=='model' else name.split('/')[-1].split('-')[0]
            if group in opts.items:
                jobs.append((kind,name))
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda x:get(x,opts.endpoint or ['https://huggingface.co']), jobs))
