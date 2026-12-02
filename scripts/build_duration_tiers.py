import time,json,wave,html
from pathlib import Path
p=Path('research/public_hsk/整卷留出验收/时长压力');items=json.loads((p/'自编含选项压力稿.json').read_text(encoding='utf8'))
outputs={}
while True:
 try:checks=json.loads((p/'逐段首轮识别.json').read_text(encoding='utf8'))
 except (FileNotFoundError,ValueError):time.sleep(3);continue
 for role in 'ABC':
  secs=0;index=[]
  for i in range(1,23):
   name=f'{role}_分段{i:02}'
   if name not in checks:break
   index.append(name);secs+=checks[name]['spoken_span']
   for label,threshold in [('合格线',253.86),('优秀线',381),('全稿',0)]:
    key=role+'_'+label
    if key in outputs or secs<threshold or (label=='全稿' and i!=22):continue
    with wave.open(str(p/(key+'.wav')),'wb') as dest:
     for n in index:
      with wave.open(str(p/(n+'.wav'))) as src:
       if n==index[0]:dest.setparams(src.getparams())
       dest.writeframes(src.readframes(src.getnframes()))
    outputs[key]=dict(items=i,spoken_seconds=round(secs,3),quality='待审')
    (p/'分档实测.json').write_text(json.dumps(outputs,ensure_ascii=False,indent=2),encoding='utf8')
    sections=['<!doctype html><meta charset=utf-8><title>分档时长试听</title><style>body{max-width:800px;margin:30px auto;font:18px/1.6 system-ui}audio{width:100%}</style><h1>分段组题时长实测</h1><p>各档为同一次生成的连续前缀，逐题含三项选项，未加模板留白。档名只表示时长线；内容和音质待审。</p>']
    for k,v in outputs.items():
     sections.append(f'<h2>{k} · {v["spoken_seconds"]} 秒有效跨度</h2><audio controls preload="none" src="{k}.wav"></audio><details><summary>查看 {v["items"]} 道题原稿</summary>'+''.join('<p>'+html.escape(t)+'</p>' for t in items[:v['items']])+'</details>')
    (p/'分档试听.html').write_text(''.join(sections),encoding='utf8')
 if all(role+'_全稿' in outputs for role in 'ABC'):break
 time.sleep(20)
