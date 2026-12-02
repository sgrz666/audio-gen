import csv,json,re,hashlib,sys
from pathlib import Path
p=Path(__file__).resolve().parent
root=p.parents[1]; template=root/'research/HSK3.0三级'
def write(name,data): (p/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
tasks=[];groups={};sheet={}
def add(group,role,text):
 key=f's{len(tasks)+1:03}';tasks.append([key,role,text]);groups.setdefault(group,[]).append(key)
for q,line in enumerate((p/'新编题文.txt').read_text(encoding='utf-8-sig').splitlines(),1):
 a=line.split('|');dialog=a if q<=10 else a[:-3]
 for i,t in enumerate(dialog): add(str(q),'AB'[(q+i)%2],t)
 if q>10:
  add(str(q),'C',a[-3]);sheet[q]=[a[-2].split('/'),a[-1]]
add('shared','A','上个星期，我们班到村里看望一位老师。他退休以后，每周三都给村里的孩子讲故事。那天，他请我们把带来的旧书放在窗边的书架上，说孩子们放学后就能来借。')
add('29','C','老师每周三给孩子们做什么？');sheet[29]=[['教唱歌','讲故事','画地图'],'B']
add('30','C','我们把旧书放在哪里了？');sheet[30]=[['门口的桌上','讲台下面','窗边的书架上'],'C']
events=json.loads((template/'正题播放顺序.json').read_text(encoding='utf8'))['事件']
gaps={str(x['题号']):float(x['观测间隔秒']) for x in csv.DictReader((template/'重播前间隔.csv').open(encoding='utf-8-sig'))}
order=[]
for e in events:
 ids=e['题号'];g='shared' if len(ids)>1 else str(ids[0]);keys=groups[g]
 for i,k in enumerate(keys):
  gap=0.4 if i<len(keys)-1 else (gaps.get(str(ids),2) if e['遍次']==1 and len(ids)==1 and ids[0]<=28 else 5)
  order.append(dict(key=k,questions=ids,repeat=e['遍次'],pause=gap))
assert {q for e in order for q in e['questions']}==set(range(1,31))
assert all(sum(e['key']==k for e in order)==2 for k,_,_ in tasks)
norm=lambda s:''.join(c for c in s if c.isalnum())
sources=[root/'audit/experimental_adaptation_native/manifest.jsonl',root/'delivery/云端保全与集中训练/tiny_holdout.jsonl',root/'evaluation/六等级候选模型复测/cloud1129/cases.jsonl']
baseline={norm(json.loads(l)['text']) for f in sources for l in f.read_text(encoding='utf-8-sig').splitlines()}
assert not [k for k,_,s in tasks if norm(s) in baseline]
write('题本.json',tasks);write('播放清单.json',order);write('第11至30题卷面选项及答案.json',sheet)
for name in ['题本.json','播放清单.json','第11至30题卷面选项及答案.json']:
 print(name,hashlib.sha256((p/name).read_bytes()).hexdigest())
print(len(tasks),len(order),len(baseline))
