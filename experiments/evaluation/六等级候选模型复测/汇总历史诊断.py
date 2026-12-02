from pathlib import Path
import csv,json,hashlib
d=Path(__file__).resolve().parent
base=d.parent/'cloud/pro6000/evaluation/monday'
rows=[]
def norm(text):
 for x,y in [('2026','二零二六'),('11','十一'),('21','二十一'),('9','九'),('38','三十八')]:text=text.replace(x,y)
 return ''.join(c for c in text if c.isalnum())
for i in (1,2,3):
 path=d/('Drama3与Ming历史同题识别'+('' if i==1 else f'_ref{i}')+'.csv')
 items=list(csv.DictReader(path.open(encoding='utf-8-sig')))
 assert len({r['题段_种子'] for r in items})==36
 dirs=[base/f'{m}_ref_{i}' for m in ['fish_drama3','ming05']]
 refs=[json.loads((p/'config.json').read_text(encoding='utf8'))['reference']['sha256'] for p in dirs]
 assert refs[0]==refs[1]
 for p in dirs:
  for l in (p/'attempts.jsonl').read_text(encoding='utf8').splitlines():
   a=json.loads(l);assert hashlib.sha256((p/a['audio']).read_bytes()).hexdigest()==a['audio_sha256']
 for r in items:
  t=norm(r['原稿'])
  rows.append([i,r['题段_种子'],r['原稿'],r['Drama转写'],r['Ming转写'],norm(r['Drama转写'])==t,norm(r['Ming转写'])==t])
with (d/'三参考历史诊断全表.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['历史参考编号','题段种子','原文','Drama转写','Ming转写','Drama读法规范后匹配','Ming读法规范后匹配']);w.writerows(rows)
for i in (1,2,3):
 rr=[r for r in rows if r[0]==i];print(i,sum(r[-2] for r in rr),sum(r[-1] for r in rr))
for r in rows:
 if not all(r[-2:]):print(r[:2],r[3:5])
