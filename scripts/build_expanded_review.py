"""Create a complete, selectable non-blind review page, preserving missingness."""
import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'evaluation/cloud/pro6000/evaluation/expanded_20261113'
jobs=json.loads((P/'queue.json').read_text(encoding='utf-8'));cases=[json.loads(x) for x in (P/'cases.jsonl').read_text(encoding='utf-8').splitlines()]
data=[]
for job in jobs:
    rows=[json.loads(x) for x in (P/job['output']/'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
    for row in rows:
        if row['runtime_status']=='generated':
            path=P/job['output']/row['audio'];assert hashlib.sha256(path.read_bytes()).hexdigest()==row['audio_sha256']
            row['url']=job['output']+'/'+row['audio']
    data.append({'name':job['name'],'rows':rows})
payload=json.dumps({'cases':cases,'models':data},ensure_ascii=False).replace('<','\\u003c')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>60 条开发集：同参考六模型听审</title>
<style>body{font:16px/1.6 system-ui;max-width:1100px;margin:32px auto;padding:0 18px}select{font-size:16px;padding:8px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:16px}article{border:1px solid #ccd4dd;border-radius:8px;padding:16px}audio{width:100%}.note{background:#eef4fa;padding:14px}</style>
<h1>同一开发参考音频 · 六模型对照</h1><p class="note">60 条文本 × 3 个种子 × 6 个配置，共 1,080 条。全部样音待人工听审。本页非盲测，不代表质量排名；参考音频身份与转写尚待确认。原始采样率和声道保留，未做响度归一化。整句耗时不能代替首包延迟。</p>
<label>文本 <select id="case"></select></label> <label>种子 <select id="seed"><option>17</option><option>29</option><option>43</option></select></label><h2 id="text"></h2><main id="cards"></main>
<script>const data=PAYLOAD;const c=document.getElementById('case'),s=document.getElementById('seed');for(const x of data.cases){let o=document.createElement('option');o.value=x.case_id;o.textContent=x.case_id+' · '+x.category;c.append(o)}function render(){document.getElementById('text').textContent=data.cases.find(x=>x.case_id===c.value).text;const cards=document.getElementById('cards');cards.replaceChildren();for(const m of data.models){const r=m.rows.find(x=>x.case_id===c.value&&x.seed===Number(s.value));let a=document.createElement('article'),h=document.createElement('h3');h.textContent=m.name;a.append(h);if(r&&r.url){let p=document.createElement('audio');p.controls=true;p.preload='none';p.src=r.url;a.append(p);let t=document.createElement('p');t.textContent='生成 '+r.generation_seconds.toFixed(2)+'s · 音频 '+r.duration_s.toFixed(2)+'s · 待听审';a.append(t)}else a.append('缺失或运行失败');cards.append(a)}}c.onchange=s.onchange=render;render();</script></html>'''.replace('PAYLOAD',payload)
(P/'comparison.html').write_text(page,encoding='utf-8')
print(json.dumps({'audio_links':sum(len(x['rows']) for x in data),'path':str(P/'comparison.html'),'visual_review':'not performed'}))
