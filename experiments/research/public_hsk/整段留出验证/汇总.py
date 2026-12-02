import json,wave,html
from pathlib import Path
from difflib import SequenceMatcher
d=Path(__file__).resolve().parent
base=json.loads((d/'逐段核查.json').read_text(encoding='utf8'))
cross=json.loads((d/'第二识别器.json').read_text(encoding='utf8'))
fixed=json.loads((d/'扩大预算对照/第二识别器.json').read_text(encoding='utf8'))['独白']
with wave.open(str(d/'扩大预算对照/独白.wav')) as w:t=w.getnframes()/w.getframerate()
p=['<!doctype html><meta charset=utf-8><title>长段句尾核查</title><style>body{max-width:800px;margin:36px auto;padding:12px;font:18px/1.65 system-ui}audio,textarea{width:100%}button,select{padding:6px}section{margin-bottom:30px}</style><h1>长段句尾核查</h1><p>重点听通知最后的“把座位留给等候的读者”，以及对话最后的“等我”。可以拖到句末，也可以直接点“听最后五秒”。</p>']
def block(label,src,text):
 i=len(p)
 p.append(f'<section><h2>{label}</h2><p>{html.escape(text)}</p><audio id="a{i}" controls preload="metadata" src="{src}"></audio><button onclick="tail(document.getElementById(\'a{i}\'))">听最后五秒</button> <select data-label="{label}"><option>待评</option><option>完整自然</option><option>漏字或截断</option><option>字读全，但有颤音或杂音</option><option>音色或语调异常</option><option>其他（请备注）</option></select><textarea data-label="{label}备注" placeholder="可记录听到的最后几个字或异常位置"></textarea></section>')
block('通知 · 原设置','独白.wav',base[0]['text'])
block('通知 · 扩大生成预算','扩大预算对照/独白.wav',base[0]['text'])
block('问路 · 双人对话','完整对话.wav',' '.join(r['role']+'：'+r['text'] for r in base[1:]))
p.append("""<button onclick="save()">导出听审反馈</button><script>function tail(a){if(Number.isFinite(a.duration)){a.currentTime=Math.max(0,a.duration-5);a.play()}else{a.addEventListener('loadedmetadata',()=>tail(a),{once:true});a.load()}}function save(){const j=Object.fromEntries([...document.querySelectorAll('[data-label]')].map(e=>[e.dataset.label,e.value]));const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(j,null,2)],{type:'application/json'}));a.download='整段首次生成听审.json';a.click()}</script>""")
(d/'整段核查.html').write_text(''.join(p),encoding='utf8')
print('扩大预算',t,fixed)
for r in base:print(r['label'],r['seconds'],r['differences'],cross[r['label']])
