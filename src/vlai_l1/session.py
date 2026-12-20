"""Finite-lived vision process shared by sequential batches on this workstation."""
from pathlib import Path
import os,sys,subprocess,time,json
base=Path(__file__).resolve().parent
q=base/'queue'
q.mkdir(mode=0o700,exist_ok=True)
env=os.environ.copy()
env.pop("PYTHONPATH",None)
env.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
proc=subprocess.Popen([str(base.parent/'venv-pi05/bin/python'),'-u',str(base/'vision.py')],env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
until=time.time()+900
try:
    while time.time()<until and not (q/'stop').is_file():
        if proc.poll()!=None: raise RuntimeError('vision quit')
        for f in list(q.glob('*.request')):
            req=json.loads(f.read_text())
            if base not in Path(req['out']).resolve().parents: raise ValueError('invalid path')
            proc.stdin.write(json.dumps(req)+'\n')
            proc.stdin.flush()
            for line in proc.stdout:
                if line.startswith('GATE '):
                    print(f,line[-150:])
                    tmp=f.with_suffix('.tmp')
                    tmp.write_text(line[5:])
                    f.unlink()
                    tmp.rename(f.with_suffix('.response'))
                    break
            until=time.time()+600
        time.sleep(.06)
finally:
    proc.stdin.close()
    proc.wait(timeout=60)

