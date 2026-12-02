import json,wave,time,html
from pathlib import Path
p=Path('research/public_hsk/整卷留出验收/时长压力/三音色真题式样卷');tasks=json.loads((p/'题本.json').read_text(encoding='utf8'))
for k,r,t in tasks:
 while not (p/(r+'_'+k+'.json')).exists():time.sleep(5)
 records=json.loads((p/(r+'_'+k+'.json')).read_text(encoding='utf8'))
 if records['status']!='generated':raise RuntimeError(records)
timeline=[];cursor=0
with wave.open(str(p/'三音色样卷.wav'),'wb') as out:
 for i,(k,r,t) in enumerate(tasks):
  with wave.open(str(p/(r+'_'+k+'.wav'))) as src:
   if i==0:out.setparams(src.getparams());rate=src.getframerate()
   assert rate==src.getframerate()
   data=src.readframes(src.getnframes());out.writeframes(data);dur=src.getnframes()/rate
  timeline.append(dict(start=cursor,seconds=dur,role=r,text=t));cursor+=dur
  gap=.5 if i%2==0 else 2.
  out.writeframes(bytes(round(gap*rate)*2));cursor+=gap
(p/'播放时间线.json').write_text(json.dumps(timeline,ensure_ascii=False,indent=2),encoding='utf8')
body=['<!doctype html><meta charset=utf-8><title>三音色真题式样卷</title><style>body{max-width:820px;margin:30px auto;font:18px/1.7 system-ui}audio{width:100%}</style><h1>三音色真题式样卷</h1><p>十六道自编题。A、B 交替读材料，C 读题号、设问及甲乙丙选项。材料到设问留白半秒，题间两秒。各题播放一次。</p><audio controls src="三音色样卷.wav"></audio>']
for row in timeline:body.append(f'<p>{row["start"]:.1f} 秒 · {row["role"]}　{html.escape(row["text"])}</p>')
body.append("""<p>角色区分、衔接和音量<input id="review" placeholder="反馈具体题号和听感"></p><button onclick="save()">导出评价</button><script>function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({feedback:document.getElementById('review').value})],{type:'application/json'}));a.download='三音色长样卷听审.json';a.click()}</script>""")
(p/'试听.html').write_text(''.join(body),encoding='utf8')
print(cursor)
