"""Create randomized within-item comparisons, with a separate decoding key."""
from pathlib import Path
import csv,json,wave,random,html
p=Path(__file__).resolve().parent
base=p/'stability126'
assert (base/'本地验收.json').exists()
out=base/'听核';out.mkdir(exist_ok=True)
cases={}
def add(folder,extra):
    timeline=json.loads((folder/'播放时间线.json').read_text(encoding='utf8'))
    with wave.open(str(folder/'三音色样卷.wav'),'rb') as src:
        sr=src.getframerate()
        for r in timeline:
            key=r['id']
            if extra:key=key.rsplit('_',1)[0]
            if key not in keep:continue
            start=round(sr*r['start']);n=round(sr*r['seconds'])
            src.setpos(start);pcm=src.readframes(n)
            cases.setdefault(key,[]).append((r.get('variant','adapted'),r.get('seed',17),r['role'],r['text'],sr,pcm))
keep={row[0].rsplit('_',1)[0] for row in json.loads((p/'大卡集中补验126段.json').read_text(encoding='utf8'))}
add(p/'Tiny首次生成',False);add(p.parent/'regression1130/tiny',False);add(base/'tiny',True)
assert len(cases)==45 and sum(map(len,cases.values()))==171
rng=random.Random(12617);cards=[];codes=[]
for i,key in enumerate(sorted(cases),1):
    vs=cases[key];rng.shuffle(vs)
    assert len({v[3] for v in vs})==1
    cards.append(f'<section><b>第 {i} 组 · 音色 {vs[0][2]}</b><p>{html.escape(vs[0][3])}</p>')
    for j,(variant,seed,role,text,sr,pcm) in enumerate(vs):
        lab='甲乙丙丁'[j];ref=f'{i:02d}_{lab}'
        with wave.open(str(out/(ref+'.wav')),'wb') as w:w.setparams((1,2,sr,0,'NONE','not compressed'));w.writeframes(pcm)
        codes.append([ref,key,role,variant,seed])
        cards.append(f'<p>{lab} <audio controls preload="none" src="{ref}.wav"></audio></p>')
        for dim in ['读音','重音','断句','完整性','音质']:
            cards.append(f'{dim} <select id="{ref}_{dim}"><option>未评</option><option>通过</option><option>有问题</option><option>难以判断</option></select> ')
        cards.append(f'<p><input id="{ref}_note" placeholder="记录具体位置"></p>')
    cards.append('</section>')
with (base/'盲听编码.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['版本','题目','音色','配置','种子']);w.writerows(codes)
page='<!doctype html><meta charset=utf-8><title>Tiny 微调与跨种子复听</title><style>body{max-width:800px;margin:30px auto;font:17px/1.6 system-ui}audio{width:85%}section{border-top:1px solid #bbb;padding:15px 0}input{width:95%}</style><h1>Tiny 微调与跨种子复听</h1><p>同一组使用相同文本和参考音色。可分次评价并导出。</p>'+''.join(cards)+'''<button onclick="save()">导出反馈</button><script>const fs=[...document.querySelectorAll('input,select')];try{const k='tiny126v1',v=JSON.parse(localStorage.getItem(k)||'{}');for(const f of fs){if(f.id in v)f.value=v[f.id];f.oninput=()=>{v[f.id]=f.value;localStorage.setItem(k,JSON.stringify(v))}}}catch(e){}function save(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.fromEntries(fs.map(f=>[f.id,f.value])),null,2)]));a.download='Tiny补验反馈.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}</script>'''
(out/'听核.html').write_text(page,encoding='utf8')
