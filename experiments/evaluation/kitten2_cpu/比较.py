import base64,csv,json,hashlib,random,os,html,statistics,wave,sys,ctypes
from pathlib import Path
from scipy.io import wavfile
from scipy.signal import resample_poly
import numpy as np,math
d=Path('evaluation/kitten2_cpu');root=Path.cwd(); pkg=root/'.local_packages';sys.path.insert(0,str(pkg));dll=os.add_dll_directory(str(pkg/'onnxruntime/capi'));ort=ctypes.WinDLL(str(pkg/'onnxruntime/capi/onnxruntime.dll'));import sherpa_onnx
m=next(Path('models/asr').glob('*/model.int8.onnx'));rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(m),tokens=str(m.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
p=next(Path('research/public_hsk').rglob('六等级24题首次验收/题本.json'));cases=json.loads(p.read_text(encoding='utf8'));rows=[];cards=[];rt=[];mapping={};order=[0,1]*15;random.Random(2911).shuffle(order)
def norm(t):return ''.join(c for c in t if c.isalnum()).lower()
for (label,role,t),swap in zip(cases,order):
 aud=[p.parent/(label+'.wav'),d/(label+'.wav')];meta=json.loads(aud[1].with_suffix('.json').read_text(encoding='utf8'));assert meta['text']==t and meta['sha256']==hashlib.sha256(aud[1].read_bytes()).hexdigest();rt.append(meta['seconds']/meta['duration']);trans=[]
 for f in aud:
  sr,x=wavfile.read(f);g=math.gcd(sr,16000);st=rec.create_stream();st.accept_waveform(16000,resample_poly(x.astype('f')/32768,16000//g,sr//g));rec.decode_stream(st);trans.append(st.result.text)
 rows.append([label,t,*trans,*[norm(x)==norm(t) for x in trans],rt[-1]])
 mapping[label]=['Ming','Kitten'][swap];players=''
 for j in [swap,1-swap]:
  # Hide model paths from the visible page.
  players+='<audio controls preload="none" src="'+'data:audio/wav;base64,'+base64.b64encode(aud[j].read_bytes()).decode()+'"></audio>'
 cards.append(f'<section data-id="{label}"><h3>{label}　{html.escape(t)}</h3>甲、乙依次播放<br>{players}<p>考试可用性 <select><option></option><option>两者均可用</option><option>仅甲可用</option><option>仅乙可用</option><option>均需修复</option></select> <input placeholder="错字、颤音、截断或其他听感"></p></section>')
(d/'盲听编码.json').write_text(json.dumps(mapping),encoding='utf8')
with (d/'同题机器核查.csv').open('w',encoding='utf-8-sig',newline='') as f:w=csv.writer(f);w.writerow(['题段','原稿','Ming转写','Kitten转写','Ming全文匹配','Kitten全文匹配','Kitten整句RTF']);w.writerows(rows)
(d/'同题盲听.html').write_text('<meta charset=utf-8><title>六等级同题盲听</title><style>body{max-width:900px;margin:auto;font:17px/1.6 system-ui}section{border-bottom:1px solid #ccc;padding:10px}button,select,input{font:inherit}</style><h1>六等级同题盲听</h1><p>24题，30个播读片段。每段的甲乙顺序单独分配。</p><button onclick="save()">导出反馈 JSON</button>'+''.join(cards)+"""<script>let k='kitten-ab-v1',data=JSON.parse(localStorage.getItem(k)||'{}');for(let s of document.querySelectorAll('section')){let id=s.dataset.id,a=s.querySelector('select'),b=s.querySelector('input');[a.value,b.value]=data[id]||['',''];s.oninput=()=>{data[id]=[a.value,b.value];localStorage.setItem(k,JSON.stringify(data))}}function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)]));a.download='六等级双模型盲听反馈.json';a.click()}document.addEventListener('play',e=>document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()}),true)</script>""",encoding='utf8')
print(len(rows),sum(x[-3] for x in rows),sum(x[-2] for x in rows),statistics.median(rt))
from 盲听播放 import enhance
enhance()
