import json,time,re,wave,html,hashlib
from pathlib import Path
b=Path('research/public_hsk/整卷留出验收/时长压力/三音色真题式样卷');p=b/'局部修复_20261118';d=p/'共因诊断'
def ready(path,n):
 try:return len(json.loads(path.read_text(encoding='utf8')))==n
 except (FileNotFoundError,json.JSONDecodeError):return False
while not ready(p/'机器核查.json',33) or not ready(d/'机器核查.json',54):time.sleep(5)
rep=json.loads((p/'机器核查.json').read_text(encoding='utf8'));diag=json.loads((d/'机器核查.json').read_text(encoding='utf8'))
cn={i:('十' if i==10 else ('十'+['','一','二','三','四','五','六','七','八','九'][i-10] if i<20 else '二十二' if i==22 else '三十')) for i in list(range(10,17))+[22,30]}
def norm(s):
 s=re.sub(r'<\|.*?\|>','',s);s=re.sub(r'第(\d+)题',lambda m:'第'+cn.get(int(m[1]),m[1])+'题',s)
 return re.sub(r'[^\u4e00-\u9fff0-9]','',s)
for row in rep+diag:row['normalized_exact']=norm(row['text'])==norm(row['asr'])
(p/'全部核查_题号归一化.json').write_text(json.dumps(rep+diag,ensure_ascii=False,indent=2),encoding='utf8')
lookup={x['name']:x for x in rep};selected={};selection=[]
for case in ['A_09_材料','B_08_材料','C_12_设问选项','C_13_设问选项','C_14_设问选项']:
 order=[29,17,43] if case=='B_08_材料' else [17,29,43]
 candidates=[lookup[f'{case}_s{s}'] for s in order]
 pick=next((x for x in candidates if x['normalized_exact']),candidates[0]);folder=p
 if not pick['normalized_exact']:
  alternatives=[x for x in diag if x['name'].startswith(case+'_adapt_cfg1_') and x['normalized_exact']]
  if alternatives:pick=alternatives[0];folder=d
 selected[case]=folder/(pick['name']+'.wav');selection.append(dict(case=case,selected=selected[case].relative_to(p).with_suffix('').as_posix(),machine_exact=pick['normalized_exact'],selection_rule='先用原种子顺序筛选；若均不匹配则取CFG1首个匹配候选，待听审',human_status='pending'))
(p/'候选选择.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2),encoding='utf8')
tasks=json.loads((b/'题本.json').read_text(encoding='utf8'));timeline=[];pos=0.;segment_seconds=0
with wave.open(str(p/'三音色修复候选整卷.wav'),'wb') as out:
 for idx,(k,r,t) in enumerate(tasks):
  key=r+'_'+k;f=selected.get(key,b/(key+'.wav'))
  with wave.open(str(f)) as w:
   if idx==0:out.setparams(w.getparams());sr=w.getframerate()
   assert w.getframerate()==sr and w.getsampwidth()==2 and w.getnchannels()==1
   duration=w.getnframes()/sr;out.writeframes(w.readframes(w.getnframes()))
  timeline.append(dict(question=idx//2+1,role=r,start=pos,seconds=duration,source=str(f),replaced=key in selected));pos+=duration;segment_seconds+=duration
  gap=.5 if idx%2==0 else 2.;out.writeframes(bytes(round(gap*sr)*2));pos+=gap
(p/'修复候选时间线.json').write_text(json.dumps(timeline,ensure_ascii=False,indent=2),encoding='utf8')
parts=['<!doctype html><meta charset="utf-8"><title>三音色局部修复与共因诊断</title><style>body{max-width:1050px;margin:24px auto;padding:16px;font:17px/1.7 system-ui;color:#173047}section{border:1px solid #ccd;padding:16px;margin:14px 0}audio{width:100%}textarea{width:95%}label{display:block}button{padding:10px}summary{cursor:pointer}</style><h1>三音色局部修复与共因诊断</h1><p>所有音频未经降噪或变速。候选尚未通过人耳验收。先听下面5组局部对照，再决定是否需要听整卷。机器文字匹配不代表没有短促音、尖啸或颤音。</p>']
parts.append(f'<h2>候选整卷（待复听）</h2><p>全长 {pos:.2f} 秒，片段合计 {segment_seconds:.2f} 秒，额外停顿40秒。替换第9题材料、第8题材料、第12—14题设问选项，其余保持原始PCM。</p><audio controls preload="none" src="三音色修复候选整卷.wav"></audio>')
metrics={'目标问题':['未评价','已解决','有所改善但仍有问题','仍存在','更差'],'文字完整性':['未评价','正确完整','误读','缺字或截断','重复或多字'],'噪声':['未评价','无明显噪声','轻微可接受','尖啸','电流声或其他明显杂音'],'题号十字':['不适用或未评价','清楚自然','仍过短','漏读或错读'],'可用性':['未评价','可直接使用','需修改','不可使用']}
for sel in selection:
 case=sel['case'];parts.append(f'<section data-case="{case}"><h2>{case}</h2><p>原版</p><audio controls preload="none" src="../{case}.wav"></audio><p>修复候选 {sel["selected"]}；机器文字匹配：{sel["machine_exact"]}</p><audio controls preload="none" src="{sel["selected"]}.wav"></audio>')
 for label,options in metrics.items():parts.append('<label>'+label+' <select data-metric="'+label+'">'+''.join('<option>'+v+'</option>' for v in options)+'</select></label>')
 parts.append('<textarea placeholder="实际听到的字词、尖啸位置、音色或其他变化"></textarea><details><summary>查看三个种子的全部结果</summary>')
 for seed in [17,29,43]:
  row=lookup[f'{case}_s{seed}'];parts.append(f'<p>seed {seed} · {row["seconds"]:.2f}秒<br>识别：{html.escape(row["asr"])}</p><audio controls preload="none" src="{row["name"]}.wav"></audio>')
 parts.append('</details></section>')
parts.append('<h2>尖啸定位核对</h2><p>原反馈填第七题，207秒位于第八题材料；两处原始截取如下，未滤波。</p><p>原卷204—209秒</p><audio controls preload="none" src="尖啸报告位置_204至209秒.wav"></audio><p>原卷第七题</p><audio controls preload="none" src="第七题原段.wav"></audio><h2>共因诊断原始对照</h2><p>base_cfg2为基座，adapt_cfg1为微调版CFG1；微调版CFG2在上面的33条修复样音中。新句覆盖三音色、22/30题号、两种否定结构。下表是机器初筛，不是最终听感排名。</p>')
for folder,rows in [('',rep),('共因诊断/',diag)]:
 parts.append('<details><summary>'+('局部33条' if not folder else '诊断54条')+'</summary>')
 for row in rows:parts.append(f'<p>{row["name"]} · 文字匹配 {row["normalized_exact"]}<br>{html.escape(row["text"])}<br>识别：{html.escape(row["asr"])}</p><audio controls preload="none" src="{folder}{row["name"]}.wav"></audio>')
 parts.append('</details>')
parts.append('''<button onclick="save()">导出本轮反馈</button><script>function save(){let rows=[...document.querySelectorAll('section[data-case]')].map(s=>({case:s.dataset.case,ratings:Object.fromEntries([...s.querySelectorAll('select')].map(x=>[x.dataset.metric,x.value])),note:s.querySelector('textarea').value}));let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({test:'三音色局部修复与共因诊断',date:new Date().toISOString(),rows},null,2)],{type:'application/json'}));a.download='三音色局部修复反馈.json';a.click()}</script>''')
(p/'修复与诊断试听.html').write_text(''.join(parts),encoding='utf8')
summary={'repair_generated':33,'diagnostic_generated':54,'repair_asr_exact':sum(x['normalized_exact'] for x in rep),'diagnostic_asr_exact':sum(x['normalized_exact'] for x in diag),'all_hashes_verified':all(x['sha256_verified'] for x in rep+diag),'fullscale_samples':sum(x['fullscale_samples'] for x in rep+diag),'candidate_seconds':pos,'candidate_segment_seconds':segment_seconds,'candidate_sha256':hashlib.sha256((p/'三音色修复候选整卷.wav').read_bytes()).hexdigest(),'human_review':'pending'}
(p/'批次汇总.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8');print(summary)
