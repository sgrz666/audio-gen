from pathlib import Path
import csv,json,statistics
d=Path(__file__).resolve().parent
base=d/'cloud1129'
def csv_rows(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
asrs=csv_rows(base/'云端候选逐段识别.csv')
prev=csv_rows(d.parent/'kitten2_cpu/同题机器核查.csv')
spk=csv_rows(base/'目标音色相似度.csv')
cross=csv_rows(base/'目标音色相似度_ERes2Net.csv')
models={'Ming微调':'Ming 0.5B 项目微调','Kitten':'KittenTTS 2','drama':'Drama 3','audio8':'Audio8 Realistic Air','breeze':'Breeze TTS 2','tiny':'Ming Tiny 原版'}
with (base/'六模型同题汇总.csv').open('w',encoding='utf-8-sig',newline='') as h:
 w=csv.writer(h);w.writerow(['模型','题段数','SenseVoice全文一致','CAMPPlus目标余弦中位数','CAMPPlus三选一命中','ERes2Net目标余弦中位数','ERes2Net三选一命中'])
 for m,label in models.items():
  if m in ('Ming微调','Kitten'):
   k='Ming全文匹配' if m=='Ming微调' else 'Kitten全文匹配'
   match=sum(r[k]=='True' for r in prev);n=len(prev)
  else:
   rows=[r for r in asrs if r['模型']==m];match=sum(r['全文一致']=='True' for r in rows);n=len(rows)
  scores=[]
  for data in (spk,cross):
   rows=[r for r in data if r['模型']==m]
   assert n==len(rows)==30 and len({r['题段'] for r in rows})==30
   scores.extend([round(statistics.median(float(r['目标余弦']) for r in rows),3),sum(r['目标角色']==r['三选一最近参考'] for r in rows)])
  w.writerow([label,n,match,*scores])
