import json,time,html
from pathlib import Path
p=Path('research/public_hsk/整卷留出验收/时长压力/三音色真题式样卷')
while not (p/'播放时间线.json').exists():time.sleep(5)
rows=json.loads((p/'播放时间线.json').read_text(encoding='utf8'))
parts=['<!doctype html><meta charset="utf-8"><title>三音色分段样卷听审</title><style>body{max-width:960px;margin:30px auto;padding:16px;font:17px/1.7 system-ui;background:#fafafa;color:#172638}audio,textarea{width:100%}section{background:white;padding:18px;margin:14px 0;border:1px solid #ddd;border-radius:8px}label{display:block}select{margin:5px;padding:5px}button{padding:9px;margin:5px}#player{position:sticky;top:0;background:#fff;padding:12px}</style><h1>三音色分段样卷听审</h1><p>16 道自编题，采用材料—设问—选项的考试形式。A、B 交替读材料，C 读题号、设问和选项。本卷验证三音色组题效果，不代表已经完成全部六等级验收。题间空白不计入有效语音时长。</p><div id="player"><audio id="audio" controls src="三音色样卷.wav"></audio><button onclick="save()">导出听审反馈</button></div>']
metrics={'内容完整性':['未评价','正确完整','错字或多字','缺字或截断','重复字词'],'杂音':['未评价','无明显杂音','轻微不影响理解','明显电流声或噪声','其他杂音'],'自然度':['未评价','自然','轻微颤音或变调','明显颤音或变调','语速不合适'],'角色区分':['未评价','角色清楚','角色容易混淆'],'音量与衔接':['未评价','平稳自然','音量跳变','切换过急','停顿过长'],'可用性':['未评价','可直接用于听力题','需修改后使用','无法使用']}
for i in range(16):
 pair=rows[2*i:2*i+2];parts.append(f'<section data-q="{i+1}"><h2>第 {i+1} 题</h2><button onclick="audio.currentTime={pair[0]["start"]};audio.play()">从本题播放</button>')
 for row in pair:parts.append(f'<p><b>{row["role"]} · {row["start"]:.1f} 秒</b> {html.escape(row["text"])}</p>')
 for label,opts in metrics.items():parts.append('<label>'+label+'<select data-metric="'+label+'">'+''.join('<option>'+o+'</option>' for o in opts)+'</select></label>')
 parts.append('<textarea placeholder="具体问题：播音员、字词、时间点；也请区分像原声与是否适合作为考试录音。"></textarea></section>')
parts.append('''<script>function save(){const rows=[...document.querySelectorAll('section')].map(s=>({question:Number(s.dataset.q),ratings:Object.fromEntries([...s.querySelectorAll('select')].map(x=>[x.dataset.metric,x.value])),note:s.querySelector('textarea').value}));const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({test:'三音色真题式样卷',date:new Date().toISOString(),rows},null,2)],{type:'application/json'}));a.download='三音色长样卷听审.json';a.click()}document.addEventListener('change',()=>{localStorage.setItem('threeVoiceLongReview',JSON.stringify([...document.querySelectorAll('select,textarea')].map(x=>x.value)))});try{JSON.parse(localStorage.getItem('threeVoiceLongReview')||'[]').forEach((v,i)=>{document.querySelectorAll('select,textarea')[i].value=v})}catch(e){}</script>''')
(p/'试听.html').write_text(''.join(parts),encoding='utf8')
print('Detailed review page ready')
