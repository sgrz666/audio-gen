import csv,json,sys
from pathlib import Path
from pypinyin import pinyin,Style
from pypinyin.constants import PINYIN_DICT
p=Path(__file__).resolve().parent
paper=Path(sys.argv[1]) if len(sys.argv)>1 else p.parent/'题本.json'
rows=json.loads(paper.read_text(encoding='utf-8-sig'))
lex={chr(cp):sorted(set(v.split(','))) for cp,v in PINYIN_DICT.items() if ',' in v}
with (p/'字库多读音候选.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['字','候选读音（含罕读）']);w.writerows((c,' / '.join(v)) for c,v in lex.items() if len(v)>1)
events=json.loads((p.parent/'播放清单.json').read_text(encoding='utf8')) if paper.resolve()==(p.parent/'题本.json').resolve() else []
group={e['key']:e['questions'] for e in events}
hits=[]; unknown=set()
for i,(key,role,text) in enumerate(rows):
 guess=pinyin(text,style=Style.TONE,errors=lambda chars:list(chars))
 assert len(guess)==len(text)
 for j,ch in enumerate(text):
  if '\u3400'<=ch<='\u9fff' and ord(ch) not in PINYIN_DICT:unknown.add(ch)
  if ch not in lex:continue
  prev=rows[i-1] if i else None
  context=prev[2] if prev and set(group.get(key,[]))&set(group.get(prev[0],[])) else ''
  hits.append([key,role,j,ch,' / '.join(lex[ch]),guess[j][0],context,text,'huán' if (key=='s040' and text.startswith('星期五以前还就行') and j==5) else '', '用户听核确认归还义' if key=='s040' and ch=='还' and text.startswith('星期五以前还就行') else '候选，未逐项定音'])
with (p/'三级卷多音字逐位置.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['题段','角色','位置从0起','字','字库候选','单句工具建议','同题前轮','本轮','已确认读音','证据状态']);w.writerows(hits)
print(sum(len(v)>1 for v in lex.values()),len(set(h[3] for h in hits)),len(hits),sorted(unknown))
