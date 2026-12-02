"""Build a short blinded follow-up for machine-selected outliers."""
import base64,csv,html,json,random
from pathlib import Path
d=Path(__file__).resolve().parent
base=d/'cloud1129';rng=random.Random(1129)
def table(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
scores={(r['模型'],r['题段']):float(r['目标余弦']) for r in table(base/'目标音色相似度.csv')}
rec=table(base/'云端候选逐段识别.csv')
ming=next(Path('research/public_hsk').rglob('六等级24题首次验收/题本.json')).parent
def distance(a,b):
 a=''.join(c for c in a if c.isalnum())
 b=''.join(c for c in b if c.isalnum())
 last=list(range(len(b)+1))
 for i,c in enumerate(a,1):
  cur=[i]
  for j,k in enumerate(b,1):cur.append(min(last[j]+1,cur[-1]+1,last[j-1]+(c!=k)))
  last=cur
 return last[-1]
chosen=[]
for model in ('drama','audio8','breeze','tiny'):
 rs=[r for r in rec if r['模型']==model]
 assert len(rs)==30
 focus={'tiny':'L4Q3_1_C_s17','drama':'L6Q4_1_C_s17','audio8':'L3Q1_1_A_s17','breeze':'L6Q2_1_A_s17'}[model]
 first=next(r for r in rs if r['题段']==focus)
 second=min((r for r in rs if r!=first),key=lambda r:scores[model,r['题段']])
 chosen.extend([first,second])
rng.shuffle(chosen);keys=[];cards=[]
for i,r in enumerate(chosen,1):
 model=r['模型'];key=r['题段']
 candidate=next((base/model).rglob(r['音频']+'.wav'))
 pair=[('Ming 0.5B 项目微调',ming/(key+'.wav')),(model,candidate)]
 rng.shuffle(pair)
 keys.append(dict(组=i,题段=key,甲=pair[0][0],乙=pair[1][0]))
 def player(label,p):
  data=base64.b64encode(p.read_bytes()).decode()
  return f'<label>{label}<audio controls preload="none" src="data:audio/wav;base64,{data}"></audio></label>'
 cards.append(f'<section><h2>第{i}组 · {key.split("_")[0]}</h2><p>{html.escape(r["原文"])}</p>'+''.join(player(label,p) for label,(_,p) in zip('甲乙',pair))+'<p>考试可用性 <select><option>待听</option><option>甲乙均可用</option><option>仅甲可用</option><option>仅乙可用</option><option>均需修复</option></select></p><input placeholder="记录错字、截断、噪声或停连，以及出现位置"></section>')
page="""<!doctype html><meta charset=utf-8><title>六等级模型重点复听</title><style>body{max-width:860px;margin:40px auto;background:#fafafa;font:17px/1.5 system-ui;color:#172936}section{background:white;border:1px solid #ddd;border-radius:10px;padding:16px;margin:16px 0}h2{font-size:18px}label{display:inline-grid;margin-right:16px}select,input,button{font:inherit}input{width:95%}</style><h1>六等级模型重点复听</h1><p>8组配对，按转写差异或音色分数选取，用于定位疑点。每组可拖动进度条反复听。</p><button id="export">导出听审意见</button>"""+''.join(cards)+"""<script>
const sections=[...document.querySelectorAll('section')],key='hsk1129-four-v1';
const read=()=>sections.map((s,i)=>({组:i+1,考试可用性:s.querySelector('select').value,意见:s.querySelector('input').value}));
let old=[];try{old=JSON.parse(localStorage.getItem(key)||'[]')}catch{}
sections.forEach((s,i)=>{if(old[i]){s.querySelector('select').value=old[i].考试可用性;s.querySelector('input').value=old[i].意见} s.oninput=()=>{try{localStorage.setItem(key,JSON.stringify(read()))}catch{}}});
document.getElementById('export').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(read(),null,2)],{type:'application/json'}));a.download='四模型重点听审.json';a.click()};
document.addEventListener('play',e=>{if(e.target.tagName==='AUDIO')document.querySelectorAll('audio').forEach(x=>{if(x!==e.target&&!x.paused)x.pause()})},true);
</script>"""
(base/'重点复听.html').write_text(page,encoding='utf8')
(base/'重点复听编码.json').write_text(json.dumps(keys,ensure_ascii=False,indent=2),encoding='utf8')

