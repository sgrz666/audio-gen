from pathlib import Path
import csv,json,wave,html,hashlib
from itertools import groupby
p=Path(__file__).resolve().parent
d=p.parent
def read(name):
    return json.loads((d/name).read_text(encoding="utf-8-sig"))
def save(name,cols,rows):
    with (p/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(cols);w.writerows(rows)
times={i['id']:i for i in read('首次生成/播放时间线.json')}
questions={i['key']:i['questions'] for i in read('播放清单.json')}
feedback=read('Tiny三级新卷首次听核.json')['records']
with (p/'三级卷优先核验词位.csv').open(encoding='utf-8-sig') as f: targets=list(csv.DictReader(f))
out=p/'词位片段';out.mkdir(exist_ok=True)
cards=[];evidence=[]
with wave.open(str(d/'首次生成/三音色样卷.wav'),'rb') as src:
    rate=src.getframerate()
    for key,group in groupby(targets,key=lambda r:r['题段']):
        rows=list(group);t=times[key];ns=questions[key];prev=times.get('s%03d'%(int(key[1:])-1))
        begin=prev['start'] if prev and questions[prev['id']]==ns else t['start']
        start=round(begin*rate);end=round((t['start']+t['seconds'])*rate)
        assert 0<=start<end<=src.getnframes()
        src.setpos(start);data=src.readframes(end-start)
        dest=out/(key+'.wav')
        with wave.open(str(dest),'wb') as f:
            f.setparams(src.getparams());f.writeframes(data)
        with wave.open(str(dest),'rb') as f: assert f.getnframes()==end-start
        rec=feedback[str(ns[0])]
        cards.append(f'<section><h2>第{ns[0]}题 · {key}</h2><p>{html.escape(t["text"])}</p><audio controls preload="none" src="词位片段/{key}.wav"></audio>')
        for r in rows:
            known=key=='s040' and r['字']=='还'
            status='原卷已确认错读' if known else '原听审未单列该词位'
            evidence.append([key,ns[0],r['位置从0起'],r['字'],r['上下文参考'],rec['result'],rec['note'],status,dest.name])
            uid=key+'-'+r['位置从0起']
            cards.append(f"<label>{r['字']}（{r['上下文参考']}） <select id='{uid}'><option>未评</option><option>读音正确</option><option>读音有误</option><option>听不清</option></select></label>")
        cards.append('</section>')
save('原卷词位证据.csv',['题段','题号','字位置','字','参考读音','原整题结论','原整题备注','词位证据','片段'],evidence)
page='''<!doctype html><meta charset=utf-8><title>三级卷词位复听</title><style>body{max-width:760px;margin:36px auto;font:18px/1.6 system-ui;color:#19344c}section{border-top:1px solid #abc;padding:12px}label{display:block}audio{width:100%}button,select{padding:6px}</style><h1>三级卷词位复听</h1><p>播放原卷片段，按原句中目标字的位置评价。需要上文时，音频会先播放同题上一话轮。结果可导出。</p>'''+''.join(cards)+'''<button onclick="downloadReview()">导出词位反馈</button><script>function downloadReview(){const records=Object.fromEntries(Array.from(document.querySelectorAll('select'),s=>[s.id,s.value]));const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify({protocol:'tiny1130-word-review-v1',records},null,2)],{type:'application/json'}));a.download='三级卷词位反馈.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}</script>'''
(p/'三级卷词位复听.html').write_text(page,encoding='utf8')
print(len(cards),len(evidence),len(list(out.glob('*.wav'))))
