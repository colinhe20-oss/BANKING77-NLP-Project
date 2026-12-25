"""Run pip only inside this project's venv with a verified disposable temp directory."""
import os, pathlib, subprocess, sys, tempfile, uuid, shutil, runpy
P = pathlib.Path
root = P(__file__).resolve().parents[1]
if P(sys.prefix).resolve() != root/'.venv' or sys.prefix == sys.base_prefix:
    raise RuntimeError('run with .venv/bin/python')

def check(path):
    if path == P.cwd().resolve() or path.is_symlink():
        raise RuntimeError('unsafe temp location')
    probe = path / ('probe-' + uuid.uuid4().hex)
    with probe.open('xb') as f:
        f.write(b'preflight')
    try:
        if probe.read_bytes() != b'preflight':
            raise OSError('readback')
    finally:
        probe.unlink()
    if probe.exists():
        raise OSError('delete failed')
if __name__ == '__main__':
    if len(sys.argv)>1 and sys.argv[1] == '--child':
        tmp = P(tempfile.gettempdir()).resolve()
        if any(tmp != P(os.environ[key]) for key in ['TEMP','TMP','TMPDIR','TASK_PIP_TMP']):
            raise RuntimeError('temp fallback')
        check(tmp)
        print('PIP_TEMP_PREFLIGHT_OK',tmp,flush=True)
        sys.argv = ['pip','--no-cache-dir','install','--disable-pip-version-check',*sys.argv[2:]]
        runpy.run_module('pip', run_name='__main__')
    else:
        try:
            base = P(tempfile.gettempdir()).resolve()
            check(base)
        except (RuntimeError,OSError):
            base = root/'.codex-tmp/pip'
            base.mkdir(exist_ok=True,parents=True)
            if base.resolve() != base:
                raise RuntimeError('link in temp path')
            check(base)
        key = 'banking77-pip-' + uuid.uuid4().hex
        tmp = base/key
        tmp.mkdir(mode=0o700)
        try:
            env = dict(os.environ, **{k:str(tmp) for k in ['TEMP','TMP','TMPDIR','TASK_PIP_TMP']})
            subprocess.run([sys.executable,'-B',__file__,'--child',*sys.argv[1:]],check=True,env=env)
        finally:
            if tmp.resolve() != base/key or tmp.is_symlink() or any(p.is_symlink() for p in tmp.rglob('*')):
                raise RuntimeError('refuse unsafe cleanup')
            shutil.rmtree(tmp)
