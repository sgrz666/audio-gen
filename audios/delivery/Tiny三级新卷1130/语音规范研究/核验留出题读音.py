"""Compare pypinyin contextual predictions with predeclared surface readings in the target clauses."""
import csv
from pathlib import Path
from pypinyin import pinyin, Style
p=Path(__file__).resolve().parent
# (target substring, character offset, expected reading)
targets={
'L1a':[('只拿',0,'zhǐ')],'L1b':[('一只',1,'zhī')],
'L2a':[('倒了',0,'dào')],'L2b':[('倒了',0,'dǎo')],
'L3a':[('还得',0,'hái'),('还得',1,'děi'),('明天还',2,'huán')],
'L3b':[('还得',0,'hái'),('还得',1,'děi')],
'L5b':[('不要求',0,'bù'),('不要求',1,'yāo'),('不要求',2,'qiú')],
'L6a':[('还得',0,'hái'),('还得',1,'děi'),('还给',0,'huán')],
'L6b':[('测量',1,'liáng')]}
with (p/'跨难度留出诊断题.csv').open(encoding='utf-8-sig') as f: cases=list(csv.DictReader(f))
rows=[]
for case in cases:
    key=case['编号']; lead=case['前文']; clause=case['合成文本']
    for phrase,offset,gold in targets.get(key,[]):
        assert clause.count(phrase)==1
        i=clause.index(phrase)+offset
        def predict(s,i):return pinyin(s,style=Style.TONE,errors=lambda x:list(x))[i][0]
        short=predict(clause,i); full=predict(lead+clause,len(lead)+i)
        rows.append([key,clause,i,clause[i],gold,short,full,full==gold])
with (p/'留出题文本读音基线.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['编号','目标句','从零起字位','字','预定读音','单句工具预测','带前文工具预测','带前文命中']);w.writerows(rows)
print(len(rows),sum(r[-1] for r in rows),[(r[0],r[3],r[4],r[6]) for r in rows if not r[-1]],sum(r[5]!=r[6] for r in rows))
