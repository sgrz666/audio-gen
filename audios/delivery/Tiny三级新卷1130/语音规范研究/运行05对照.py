from pathlib import Path
import subprocess, sys, json, hashlib, os
p=Path(__file__).resolve().parent
root=p.parents[2]
out=p/'Ming05首次生成'
out.mkdir(exist_ok=True)
for key,role,text in json.loads((p/'双模型共用三音色输入.json').read_text(encoding='utf-8-sig')):
    dest=out/(key+'.wav')
    receipt=dest.with_suffix('.json')
    if receipt.exists() and dest.exists():
        r=json.loads(receipt.read_text(encoding='utf8'))
        if r['text']==text and r['role']==role and r['sha256']==hashlib.sha256(dest.read_bytes()).hexdigest():
            continue
    with (out/(key+'.log')).open('wb') as log:
        subprocess.run([sys.executable,str(root/'app/ming_segment.py'),role,text,str(dest)],cwd=root,env=dict(os.environ,PYTHONUTF8='1'),stdout=log,stderr=subprocess.STDOUT,check=True)
    print(key,flush=True)
