"""Summarize the completed long-form first takes without treating ASR as listening approval."""
from pathlib import Path
import json,csv,time
p=Path('research/public_hsk/整卷留出验收/时长压力')
while not (p/'C_分段22.json').is_file():time.sleep(30)
for _ in range(60):
 scores=json.loads((p/'逐段首轮识别.json').read_text(encoding='utf8'))
 if len(scores)>=69:break
 time.sleep(10)
with (p/'时长验收结果.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['音色','模式','应有段数','已评分','有效跨度秒','全文匹配段数','末八字匹配段数','时长门槛','质量结论'])
 for role in 'ABC':
  for kind,names in [('连续单次',[role+'_单次']),('逐题分段',[f'{role}_分段{i:02}' for i in range(1,23)])]:
   ok=[scores.get(k,{}) for k in names];ok=[r for r in ok if r.get('status')=='scored'];s=sum(r['spoken_span'] for r in ok)
   band='未完成' if len(ok)!=len(names) else '未达合格' if s<253.86 else '合格线' if s<381 else '优秀线以上'
   w.writerow([role,kind,len(names),len(ok),round(s,3),sum(r['exact'] for r in ok),sum(r['last8'] for r in ok),band,'未通过时长' if band=='未达合格' else '待逐段内容与人工听审'])
