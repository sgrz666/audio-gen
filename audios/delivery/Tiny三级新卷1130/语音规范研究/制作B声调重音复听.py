from pathlib import Path
import wave
p=Path(__file__).resolve().parent
out=p/'音色B重点复听';out.mkdir(exist_ok=True)
# Keep the entire answer, including its lead-in and final release.
for key,start,name in [('L4a_B',2.74,'甲'),('L4b_B',2.44,'乙')]:
    with wave.open(str(p/'Ming05首次生成'/(key+'.wav')),'rb') as src:
        src.setpos(round(start*src.getframerate()))
        with wave.open(str(out/(name+'.wav')),'wb') as w:w.setparams(src.getparams());w.writeframes(src.readframes(src.getnframes()-src.tell()))
page='''<!doctype html><meta charset=utf-8><title>音色 B 重点复听</title><style>body{max-width:750px;margin:36px auto;font:18px/1.7 system-ui}audio{width:100%}section{margin:20px 0}select,button{padding:6px}</style><h1>音色 B 重点复听</h1><h2>同一句答话强调了什么？</h2><p>两段答话都是“是小林星期五来取”。先只听答话，记录听到的重点。</p>'''
for n in ['甲','乙']:
    page+=f'<section>{n}<audio controls src="{n}.wav"></audio><select id="{n}"><option>未评</option><option>小林</option><option>星期五</option><option>两处都有强调</option><option>听不出明显重点</option></select></section>'
page+='''<h2>两个“倒”分别读什么声调？</h2>'''
for k in ['L2a_B','L2b_B']:
    page+=f'<section><audio controls src="../Ming05首次生成/{k}.wav"></audio>听第二句话中的“倒” <select id="{k}"><option>未评</option><option>dào</option><option>dǎo</option><option>其他或难以分辨</option></select></section>'
page+='''<button onclick="save()">导出反馈</button><script>function save(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.fromEntries([...document.querySelectorAll('select')].map(x=>[x.id,x.value])),null,2)]));a.download='音色B重点复听.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}</script>'''
(out/'听核.html').write_text(page,encoding='utf8')

