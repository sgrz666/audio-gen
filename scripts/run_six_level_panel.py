"""Run the preselected six-level first-take panel and retain the inputs and output hashes."""
import csv, hashlib, json, subprocess, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
d=root/'research/public_hsk/整卷留出验收'
out=d/'首轮36条';out.mkdir(exist_ok=True)
rows=list(csv.DictReader((d/'六等级待测文本.csv').open(encoding='utf-8-sig')))
assert len(rows)==12 and all(sum(r['等级']==str(i) for r in rows)==2 for i in range(1,7))
cases=[]
for row in rows:
 text=row['待核原稿'].replace('太湖县保护曲子系','太湖县保护曲子戏')
 for role in 'ABC':
  cases.append([row['片段']+'_'+role,role,text])
payload=json.dumps(cases,ensure_ascii=False,indent=2)
manifest=out/'题本.json'
if manifest.exists() and manifest.read_text(encoding='utf8')!=payload:raise RuntimeError('题本发生变化')
manifest.write_text(payload,encoding='utf8')
for label,role,text in cases:
 wav=out/(label+'.wav');meta=wav.with_suffix('.json')
 if wav.exists() and meta.exists():
  r=json.loads(meta.read_text(encoding='utf8'))
  if (r['role'],r['text'],r['seed'],r['sha256'])==(role,text,17,hashlib.sha256(wav.read_bytes()).hexdigest()):continue
  raise RuntimeError('已有结果校验失败：'+label)
 with (out/(label+'.log')).open('ab') as log:
  subprocess.run([str(root/'.venv-ming/Scripts/python.exe'),str(root/'app/ming_segment.py'),role,text,str(wav),'--seed','17'],cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
 print(label,flush=True)
subprocess.run([sys.executable,str(root/'research/public_hsk/整段留出验证/二次识别.py'),str(out)],cwd=root,check=True)
