import csv,json,time
from pathlib import Path
p=Path(__file__).resolve().parent
src=Path("evaluation/六等级候选模型复测/核查新增录音.py");env={"__file__":str(src)};exec(src.read_text(encoding='utf8').split('base=Path(__file__)')[0],env)
cases=[json.loads(l) for l in Path("delivery/云端保全与集中训练/tiny_holdout.jsonl").read_text(encoding='utf8').splitlines()]
with (p/'同题转写.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['题段','参考文本','机器转写','字面一致'])
 for r in cases:
  if r['group']=='historical_paper':continue
  case=r['case_id'];wav=p/(case+'.wav')
  while not (p/'results.jsonl').exists() or not any(json.loads(l)['case_id']==case for l in (p/'results.jsonl').read_text(encoding='utf8').splitlines() if l.endswith('}')):time.sleep(5)
  a=env['transcribe'](wav);w.writerow([case,r['text'],a,env['norm'](a)==env['norm'](r['text'])]);f.flush()
