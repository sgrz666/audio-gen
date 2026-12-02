"""Build an offline listening page from available, hash-verified 0.5B clips."""
from pathlib import Path
import csv, hashlib, html, json, wave
p=Path(__file__).resolve().parent
tasks=json.loads((p/'双模型共用三音色输入.json').read_text(encoding='utf-8-sig'))
with (p/'跨难度留出诊断题.csv').open(encoding='utf-8-sig') as f:
    targets={row['编号']:row['验收目标'] for row in csv.DictReader(f)}
cards=[]; metrics=[]
for key,role,text in sorted(tasks):
    wav=p/'Ming05首次生成'/(key+'.wav')
    receipt=wav.with_suffix('.json')
    if not receipt.exists(): continue
    r=json.loads(receipt.read_text(encoding='utf8'))
    assert (r['role'],r['text'],r['sha256'])==(role,text,hashlib.sha256(wav.read_bytes()).hexdigest())
    with wave.open(str(wav),'rb') as f:
        sec=f.getnframes()/f.getframerate()
        assert sec>0 and f.getnchannels()==1
    metrics.append([key,role,round(sec,3),r['budget_reached'],r['sha256']])
    cards.append(f'<section><h2>{key} · 音色 {role}</h2><p>{html.escape(text)}</p><audio controls preload="none" src="{wav.relative_to(p).as_posix()}"></audio><p>重点听辨：{html.escape(targets[key.split("_")[0]])}</p>')
    for dim in ['读音','重音','停连','完整性','杂音']:
        cards.append(f'<label>{dim} <select id="{key}_{dim}"><option>未评</option><option>通过</option><option>有问题</option><option>难以判断</option></select></label> ')
    cards.append(f'<p><input id="{key}_note" placeholder="记录听到的字词或异常位置"></p></section>')
with (p/'05生成核验.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['片段','音色','秒','触及生成上限','SHA256']);w.writerows(metrics)
page='''<!doctype html><meta charset=utf-8><title>0.5B 留出题听核</title><style>body{font:17px/1.6 system-ui;color:#19344c;max-width:850px;margin:30px auto}section{border-top:1px solid #bbb}audio,input{width:100%}</style><h1>0.5B 留出题听核</h1>'''+f'<p>已核验音频 {len(metrics)} / {len(tasks)}。按目标句评价，上文用于判断词义和重音。</p>'+''.join(cards)+'''<button onclick="save()">导出反馈</button><script>const fields=[...document.querySelectorAll("input,select")];const cacheKey="ming05-holdout-word-review-v1";try{const prior=JSON.parse(localStorage.getItem(cacheKey)||"{}");for(const x of fields){if(x.id in prior)x.value=prior[x.id];x.addEventListener("input",()=>{prior[x.id]=x.value;localStorage.setItem(cacheKey,JSON.stringify(prior))})}}catch(e){}function save(){const data=Object.fromEntries(fields.map(x=>[x.id,x.value]));const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));a.download="05留出题反馈.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}</script>'''
(p/'05留出题听核.html').write_text(page,encoding='utf8')
print(len(metrics))

