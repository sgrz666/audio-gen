"""Build paired listening review only from two complete batches with matching inputs."""
import csv, hashlib, html, json, random, wave
from pathlib import Path
p=Path(__file__).resolve().parent
tiny=p/'Tiny首次生成'
jobs=json.loads((p/'双模型共用三音色输入.json').read_text(encoding='utf-8-sig'))
timeline=json.loads((tiny/'播放时间线.json').read_text(encoding='utf8'))
assert [(r['id'],r['role'],r['text']) for r in timeline]==[tuple(j) for j in jobs]
dest=p/'双模型盲听';dest.mkdir(exist_ok=True)
with (p/'跨难度留出诊断题.csv').open(encoding='utf-8-sig') as f:
    expected={r['编号']:r['验收目标'] for r in csv.DictReader(f)}
rng=random.Random(1130)
order=list(range(len(jobs)));rng.shuffle(order)
flips=[False,True]*(len(jobs)//2);rng.shuffle(flips)
rows=[];cards=[]
with wave.open(str(tiny/'三音色样卷.wav'),'rb') as source:
    sr=source.getframerate()
    for idx,i in enumerate(order,1):
        key,role,text=jobs[i]; t=timeline[i]; a=round(t['start']*sr); n=round(t['seconds']*sr)
        assert n>0 and a+n<=source.getnframes()
        source.setpos(a); pcm=source.readframes(n)
        small=p/'Ming05首次生成'/(key+'.wav')
        if not small.with_suffix('.json').exists():continue
        receipt=json.loads(small.with_suffix('.json').read_text(encoding='utf8'))
        assert receipt['text']==text and receipt['role']==role and hashlib.sha256(small.read_bytes()).hexdigest()==receipt['sha256']
        cards.append(f'<section><h2>第 {idx} 组 · 音色 {role}</h2><p>{html.escape(text)}</p><p>{html.escape(expected[key.split("_")[0]])}</p>')
        for j,label in enumerate(('甲','乙')):
            file=dest/f'{idx:02d}_{label}.wav';is_tiny=bool(j)^flips[idx-1]
            if is_tiny:
                with wave.open(str(file),'wb') as w:w.setparams(source.getparams());w.writeframes(pcm)
            else:file.write_bytes(small.read_bytes())
            rows.append([idx,label,key,'Tiny' if is_tiny else '0.5B',hashlib.sha256(file.read_bytes()).hexdigest()])
            cards.append(f'<p>{label} <audio controls preload="none" src="{file.name}"></audio></p>')
            for field in ['读音','重音','停连','完整性','杂音']:
                cards.append(f'<label>{field}<select id="{idx}_{label}_{field}"><option>未评</option><option>通过</option><option>有问题</option><option>难以判断</option></select></label> ')
            cards.append(f'<p><input id="{idx}_{label}_note" placeholder="具体听到的问题"></p>')
        cards.append('</section>')
with (p/'双模型盲听编码.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['组','版本','片段','模型','sha256']);w.writerows(rows)
page='<!doctype html><meta charset=utf-8><title>双模型同题盲听</title><style>body{max-width:800px;margin:auto;font:17px/1.6 system-ui}audio{width:90%}section{border-top:1px solid #bbb}</style><h1>双模型同题盲听</h1>'+''.join(cards)
page+='''<button onclick="save()">导出反馈</button><script>const fields=[...document.querySelectorAll('input,select')];try{const id='holdout1130paired-v1';const prior=JSON.parse(localStorage.getItem(id)||'{}');for(const x of fields){if(x.id in prior)x.value=prior[x.id];x.addEventListener('input',()=>{prior[x.id]=x.value;localStorage.setItem(id,JSON.stringify(prior))})}}catch(e){}function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.fromEntries([...document.querySelectorAll('input,select')].map(i=>[i.id,i.value])),null,2)]));a.download='双模型留出题反馈.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}</script>'''
(dest/'听审.html').write_text(page,encoding='utf8')

