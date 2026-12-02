import csv,html,json,random,time,os
from pathlib import Path
p=Path(__file__).resolve().parent
root=p.parents[1];ming=root/"delivery/云端保全与集中训练/本轮训练与验证成果/tiny_training_1129/holdout_sft"
while True:
 with (p/"同题转写.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
 if len(rows)==18:break
 time.sleep(10)
parts=['<!doctype html><meta charset=utf-8><style>body{max-width:880px;margin:28px auto;font:17px/1.65 system-ui}section{border-top:1px solid #999}audio{vertical-align:middle}</style><h1>18组中文同题对照</h1>'];key={}
for r in rows:
 case=r['题段'];order=[('VibeVoice',p/(case+'.wav')),('Ming Tiny',ming/(case+'.wav'))];random.Random(case+'1130').shuffle(order);key[case]=[name for name,_ in order]
 parts.append('<section data-id="'+case+'"><h3>'+case+'</h3><p>'+html.escape(r['参考文本'])+'</p>')
 for label,(_,file) in zip('甲乙',order):
  assert file.exists();parts.append('<p>'+label+' <audio controls preload="none" src="'+Path(os.path.relpath(file,p)).as_posix()+'"></audio></p>')
 parts.append('<select><option>未评价</option><option>两者均可用</option><option>仅甲可用</option><option>仅乙可用</option><option>都需修复</option></select> <input placeholder="具体字词、语气或音色"></section>')
parts.append("""<button id=b>导出评价</button><script>const k='vibe-ming-1130',r=JSON.parse(localStorage.getItem(k)||'{}');document.querySelectorAll('section').forEach(s=>{let i=s.dataset.id,v=s.querySelector('select'),n=s.querySelector('input');if(r[i])[v.value,n.value]=r[i];s.oninput=()=>{r[i]=[v.value,n.value];localStorage.setItem(k,JSON.stringify(r))}});b.onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(r)]));a.download='VibeVoice同题反馈.json';a.click()}</script>""")
(p/'同题盲听.html').write_text(''.join(parts),encoding='utf8');(p/'解盲.json').write_text(json.dumps(key,ensure_ascii=False),encoding='utf8')
