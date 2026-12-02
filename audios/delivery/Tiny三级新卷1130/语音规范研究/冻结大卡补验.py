from pathlib import Path
import json
p=Path(__file__).resolve().parent
read=lambda f:json.loads(f.read_text(encoding='utf-8-sig'))
cases=read(p/'双模型共用三音色输入.json')
old=read(p.parent/'三类问题回归题本.json')
critical={r[1] for r in read(p.parent/'三类问题验收词位.json') if r[0]=='原卷回归'}
extra=[r for r in old if r[2] in critical]
tasks=[[f'{k}_base17',r,t,17,'base'] for k,r,t in cases]
tasks += [[f'{k}_s{s}',r,t,s,'adapted'] for k,r,t in cases+extra for s in (29,43)]
assert len(extra)==9 and len(tasks)==126
(p/'大卡集中补验126段.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf8')
