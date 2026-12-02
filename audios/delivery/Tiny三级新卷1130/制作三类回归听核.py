from pathlib import Path
import json,wave,html
p=Path(__file__).resolve().parent
out=p/'regression1130'; audio=out/'tiny'
targets={t:(cat,goal) for cat,t,goal in json.loads((p/'三类问题验收词位.json').read_text(encoding='utf8'))}
rows=json.loads((audio/'播放时间线.json').read_text(encoding='utf8'))
assert len(rows)==45
cards=[]
with wave.open(str(audio/'三音色样卷.wav'),'rb') as w:
    sr=w.getframerate()
    for r in sorted(rows,key=lambda r:(r['text'],r['role'])):
        key=r['id']; cat,goal=targets[r['text']];a=round(r['start']*sr);n=round(r['seconds']*sr)
        assert 0<=a<a+n<=w.getnframes();w.setpos(a)
        with wave.open(str(out/(key+'.wav')),'wb') as clip:clip.setparams(w.getparams());clip.writeframes(w.readframes(n))
        cards.append(f'<section><b>{html.escape(cat)} · 音色 {r["role"]}</b><p>{html.escape(r["text"])}</p><audio controls preload="none" src="{key}.wav"></audio><p>听辨位置：{html.escape(goal)}</p>')
        for dim in ['读音','断句','完整性','杂音']:
            cards.append(f'{dim} <select id="{key}_{dim}"><option>未评</option><option>通过</option><option>有问题</option><option>难以判断</option></select> ')
        cards.append(f'<p><input id="{key}_note" placeholder="异常字词或位置"></p></section>')
page='<!doctype html><meta charset=utf-8><title>Tiny 三类问题回归</title><style>body{max-width:800px;margin:30px auto;font:17px/1.6 system-ui}audio,input{width:100%}section{padding:12px 0;border-top:1px solid #bbb}</style><h1>Tiny 三类问题回归</h1>'+''.join(cards)+'''<button onclick="save()">导出反馈</button><script>let fs=[...document.querySelectorAll('input,select')];try{let k='tiny1130-regression-v1',p=JSON.parse(localStorage.getItem(k)||'{}');fs.forEach(f=>{if(f.id in p)f.value=p[f.id];f.oninput=()=>{p[f.id]=f.value;localStorage.setItem(k,JSON.stringify(p))}})}catch(e){}function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.fromEntries(fs.map(f=>[f.id,f.value])),null,2)]));a.download='Tiny三类问题回归反馈.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}</script>'''
(out/'听核.html').write_text(page,encoding='utf8')
