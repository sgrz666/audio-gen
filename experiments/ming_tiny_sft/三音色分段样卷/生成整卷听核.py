import json,wave,html
from pathlib import Path
p=Path(__file__).resolve().parent
rows=json.loads((p/'tiny_training_1129.json').read_text(encoding='utf8'))['timeline']
assert len(rows)==32
parts=[]
with wave.open(str(p/'tiny_training_1129.wav')) as full:
 rate=full.getframerate()
 for i,r in enumerate(rows):
  q=i//2+1
  assert r['case_id']==f'paper{q:02}_{i%2+1}' and full.tell()==round(rate*r['start'])
  f=p.parent/'本轮训练与验证成果/tiny_training_1129/holdout_sft'/(r['case_id']+'.wav')
  with wave.open(str(f)) as src:
   n=src.getnframes();assert n==round(rate*r['seconds']) and full.readframes(n)==src.readframes(n)
  gap=round(rate*(.5 if i%2==0 else 2));assert full.readframes(gap)==bytes(2*gap)
  if i%2==0:parts.append(f'<section data-q="{q}"><h2>第 {q} 题</h2>')
  parts.append(f'<button data-start="{r["start"]}">播放{"材料" if i%2==0 else "设问与选项"}</button> <b>播音员 {r["category"]}</b><p>{html.escape(r["text"])}</p>')
  if i%2:
   parts.append('<label>本题结论 <select><option>未听核</option><option>可直接采用</option><option>需局部修复</option><option>需重新生成</option></select></label><p>'+''.join(f'<label><input type="checkbox" value="{s}">{s}</label> ' for s in ['漏字或截断','错音或变调','杂音或尖啸','音量跳变','角色衔接','停连或重音'])+'</p><textarea placeholder="记录具体字词或播放时间"></textarea></section>')
 assert full.tell()==full.getnframes()
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>三音色整卷听核</title><style>body{max-width:800px;margin:24px auto;padding:0 16px;font:16px/1.65 system-ui;color:#19363d;background:#f2f6f5}header,section{background:white;padding:16px;margin:14px 0;border-radius:12px}header{position:sticky;top:0;box-shadow:0 2px 8px #bac9c6}audio,textarea{width:100%}button,select{font:inherit}label{display:inline-block}h2{font-size:19px}</style><h1>三音色整卷听核</h1><p>Tiny 输出投影微调版 · 16 题 · 7 分 24.72 秒。可连续播放，也可按题跳转。请留意材料与设问间的衔接，以及最后一个选项是否完整。</p><header><audio id="aud" controls preload="metadata" src="tiny_training_1129.wav"></audio><span id="status"></span> <button id="download">导出听核反馈</button></header>"""+''.join(parts)+"""<script>
const key='hh2-tiny-paper16-v1',sections=[...document.querySelectorAll('section')],aud=document.getElementById('aud');let records={};try{records=JSON.parse(localStorage.getItem(key)||'{}')}catch{}
function count(){document.getElementById('status').textContent='已评价 '+Object.values(records).filter(x=>x.result!=='未听核').length+'/16 题'}
for(const s of sections){const id=s.dataset.q,sel=s.querySelector('select'),txt=s.querySelector('textarea'),checks=[...s.querySelectorAll('input')],r=records[id];if(r){sel.value=r.result;txt.value=r.note;checks.forEach(c=>c.checked=r.issues.includes(c.value))}s.oninput=()=>{records[id]={result:sel.value,issues:checks.filter(c=>c.checked).map(c=>c.value),note:txt.value};try{localStorage.setItem(key,JSON.stringify(records))}catch{}count()};for(const b of s.querySelectorAll('button'))b.onclick=()=>{aud.currentTime=Number(b.dataset.start);aud.play()}}
count();document.getElementById('download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({protocol:key,records},null,2)],{type:'application/json'}));a.download='Tiny三音色整卷听核反馈.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)}
</script></html>"""
(p/'整卷听核.html').write_text(page,encoding='utf8')
print('verified 32 PCM segments, 32 pauses and full timeline')
