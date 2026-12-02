import json,wave,math,html
from pathlib import Path
from scipy.io import wavfile
from scipy.signal import resample_poly
import numpy as np
d=Path(__file__).resolve().parent;base=d.parent;m=json.loads((base/'Ming整卷清单.json').read_text(encoding='utf8'));old=base/'ming_cpu';target={'s002':'第1题 · “还有”之后换气','s013':'第7题 · “越下越大”连读','s077':'第29–30题 · 末句尖啸','s120':'第三部分提示语 · “如”的尾音'}
def combine(paths,out,gap,endpad):
 vals=[wavfile.read(p) for p in paths];sr=vals[0][0];assert all(r==sr and a.dtype==np.int16 for r,a in vals);wavfile.write(out,sr,np.concatenate([vals[0][1],np.zeros(round(gap*sr),np.int16),vals[1][1],np.zeros(round(endpad*sr),np.int16)]))
ex=next(k for k,v in m['assets'].items() if v==['C','例如'])
combine([d/'s077a.wav',d/'s077b.wav'],d/'s077.wav',.22,0)
combine([d/'s120.wav',old/(ex+'.wav')],d/'s120_full.wav',.24,.12)
paths={k:d/('s120_full.wav' if k=='s120' else k+'.wav') for k in target}
pos=0;loc={k:[] for k in target}
with wave.open(str(d/'三级修订卷.wav'),'wb') as w:
 w.setparams((1,2,48000,0,'NONE','not compressed'))
 for event in m['timeline']:
  n=round(event['pre_gap_s']*48000);w.writeframes(b'\0\0'*n);pos+=n
  for i,k in enumerate(event['clips']):
   if i:w.writeframes(b'\0\0'*9600);pos+=9600
   sr,v=wavfile.read(paths.get(k,old/(k+'.wav')));g=math.gcd(sr,48000);a=np.clip(np.rint(resample_poly(v.astype(float),48000//g,sr//g)),-32768,32767).astype('<i2');w.writeframes(a.tobytes())
   if k in loc:loc[k].append((pos/48000,(pos+len(a))/48000))
   pos+=len(a)
assert sum(map(len,loc.values()))==7
cards=[]
for k,title in target.items():
 buttons=' '.join(f'<button onclick="contextAt({max(0,start-2):.3f},{end+2:.3f})">卷内第{i+1}处</button>' for i,(start,end) in enumerate(loc[k]))
 cards.append(f'<section data-k="{k}"><h2>{title}</h2><p>{html.escape(m["assets"][k][1])}</p><label>修前 <audio controls preload="none" src="../ming_cpu/{k}.wav"></audio></label><label>修后 <audio controls preload="none" src="{paths[k].name}"></audio></label><p>{buttons}</p><select><option value="">选择复听结果</option><option>修复通过</option><option>仍有原问题</option><option>出现其他问题</option><option>不确定</option></select> <input placeholder="实际听感或时间点"></section>')
page="""<!doctype html><meta charset=utf-8><title>三级分卷局部修复复听</title><style>body{max-width:920px;margin:30px auto;background:#f5f8f7;color:#163d3d;font:17px/1.55 system-ui}header,section{background:white;padding:18px;margin:12px;border-radius:10px}header{position:sticky;top:0}label{display:inline-block;margin-right:10px}audio{vertical-align:middle}button,input,select{padding:6px;font:inherit}button{cursor:pointer}</style><h1>三级分卷 · 四处局部修复复听</h1><header>修订整卷 <audio id="full" controls src="三级修订卷.wav"></audio> <button onclick="saveFile()">导出反馈 JSON</button></header>"""+''.join(cards)+"""<script>let stop=null;const a=document.querySelector('#full'),key='hsk3-localfix-v1';function contextAt(t,e){stop=e;a.currentTime=t;a.play()}a.ontimeupdate=()=>{if(stop!==null&&a.currentTime>=stop){a.pause();stop=null}};document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(x=>{if(x!==e.target)x.pause()}),true);let data={};try{data=JSON.parse(localStorage.getItem(key)||'{}')}catch{};for(const s of document.querySelectorAll('section')){const k=s.dataset.k,v=s.querySelector('select'),n=s.querySelector('input');v.value=data[k]?.verdict||'';n.value=data[k]?.notes||'';s.oninput=()=>{data[k]={verdict:v.value,notes:n.value};try{localStorage.setItem(key,JSON.stringify(data))}catch{}}}function saveFile(){let u=URL.createObjectURL(new Blob([JSON.stringify({卷名:'三级修订卷',反馈:data},null,2)],{type:'application/json'})),l=document.createElement('a');l.href=u;l.download='三级局部修复复听反馈.json';l.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}</script>"""
(d/'四处修复复听.html').write_text(page,encoding='utf8');print(pos/48000)
