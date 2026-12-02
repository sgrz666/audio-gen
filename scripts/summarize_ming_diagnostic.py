"""Summarize paired diagnostic without treating ASR agreement as quality acceptance."""
import collections,hashlib,json,html
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'evaluation/cloud/pro6000/evaluation/ming_diagnostic_20261113'
old=R/'evaluation/cloud/pro6000/evaluation/expanded_20261113/ming05_ref_1'
previous={(r['case_id'],r['seed']):r for r in map(json.loads,(old/'attempts.jsonl').read_text(encoding='utf-8').splitlines())}
data={};summary={}
for name in ['clone_raw','clone_split','clone_no_spk','builtin_raw']:
    d=P/name
    if not (d/'attempts.jsonl').exists():continue
    rows=[json.loads(x) for x in (d/'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
    asr={(x['case_id'],x['seed']):x for x in map(json.loads,(d/'asr_transcripts.jsonl').read_text(encoding='utf-8').splitlines())} if (d/'asr_transcripts.jsonl').exists() else {}
    for row in rows:
        if row['runtime_status']=='generated':assert hashlib.sha256((d/row['audio']).read_bytes()).hexdigest()==row['audio_sha256']
        row['asr_text']=asr.get((row['case_id'],row['seed']),{}).get('asr_text','待转写')
    data[name]=rows
    summary[name]={'attempts':len(rows),'generated':sum(x['runtime_status']=='generated' for x in rows),'failed':sum(x['runtime_status']=='failed' for x in rows),'termination_counts':dict(collections.Counter(t['termination'] for x in rows for t in x.get('stop_trace',[]))),'max_pcm_error':max((x.get('pcm_max_error',0) for x in rows),default=None),'asr_counts':json.loads((d/'asr_screening.json').read_text(encoding='utf-8'))['summary']['counts'] if (d/'asr_screening.json').exists() else None}
    if name=='clone_raw':summary[name]['identical_sha_to_original']=sum(x.get('audio_sha256')==previous.get((x['case_id'],x['seed']),{}).get('audio_sha256') for x in rows)
(P/'summary.json').write_text(json.dumps({'scope':'Post-feedback developer diagnostic; ASR is unverified. Same-seed raw repeat and three pipeline controls. Human quality evaluation required.','conditions':summary},ensure_ascii=False,indent=2),encoding='utf-8')
payload=json.dumps(data,ensure_ascii=False).replace('<','\\u003c')
page='''<!doctype html><meta charset="utf-8"><title>Ming 故障诊断对照</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:28px auto;padding:0 16px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:16px}article{border:1px solid #ccd;padding:12px}audio{width:100%}select{font-size:16px}</style><h1>Ming 故障诊断</h1><p>先比较 D052/43、D056/17、D056/29，再听 D001/17 的杂音。四条件声线可能不同。ASR 匹配不等于杂音、颤音、拼接停顿已修复；保持原始响度，不做降噪修饰。</p><select id="case"></select> <select id="seed"><option>17</option><option>29</option><option>43</option></select><h2 id="text"></h2><main id="cards"></main><script>const data=PAYLOAD,labels={clone_raw:'原配置复现',clone_split:'官方切分',clone_no_spk:'保留音频提示，关闭额外声纹嵌入',builtin_raw:'内置音色基线（不同声线）'};let c=document.getElementById('case'),s=document.getElementById('seed');for(const id of [...new Set(Object.values(data).flat().map(x=>x.case_id))]){let o=document.createElement('option');o.value=o.textContent=id;c.append(o)}function render(){let cards=document.getElementById('cards');cards.replaceChildren();for(const [name,rows] of Object.entries(data)){let r=rows.find(x=>x.case_id===c.value&&x.seed==s.value),a=document.createElement('article'),h=document.createElement('h3');h.textContent=labels[name];a.append(h);if(r&&r.runtime_status==='generated'){document.getElementById('text').textContent=r.text;let au=document.createElement('audio');au.controls=true;au.preload='none';au.src=name+'/'+r.audio;a.append(au);let p=document.createElement('p');p.textContent='机器转写：'+r.asr_text;a.append(p);let t=document.createElement('p');t.textContent='时长 '+r.duration_s.toFixed(2)+'s；分段停止步数 '+r.stop_trace.map(x=>x.steps).join(', ');a.append(t);let l=document.createElement('a');l.href=name+'/'+r.float_audio;l.textContent='原始浮点音频';a.append(l)}else a.append('未完成或失败');cards.append(a)}}c.onchange=s.onchange=render;render();</script>'''.replace('PAYLOAD',payload)
(P/'comparison.html').write_text(page,encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))
