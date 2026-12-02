"""Locate each occurrence in exact-match ASR, keeping enough context to hear the syllable."""
import csv,ctypes,hashlib,json,math,os,sys,wave
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
p=Path(__file__).resolve().parent
pkg=Path.cwd()/'.local_packages';sys.path.insert(0,str(pkg))
dll=os.add_dll_directory(str(pkg/'onnxruntime/capi'))
ort=ctypes.WinDLL(str(pkg/'onnxruntime/capi/onnxruntime.dll'))
import sherpa_onnx
model=next(Path('models/asr').glob('*/model.int8.onnx'))
rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model),tokens=str(model.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
out=p/'还字定位';out.mkdir(exist_ok=True)
expected={'L3a':['hái','huán'],'L3b':['hái'],'L6a':['hái','huán']}
rows=[]
for key,role,utterance in json.loads((p/'双模型共用三音色输入.json').read_text(encoding='utf-8-sig')):
    case=key.split('_')[0]
    if case not in expected:continue
    path=p/'Ming05首次生成'/(key+'.wav')
    if not path.with_suffix('.json').exists():continue
    receipt=json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
    assert receipt['text']==utterance and receipt['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    with wave.open(str(path),'rb') as w:
        sr=w.getframerate();assert w.getnchannels()==1 and w.getsampwidth()==2
        data=w.readframes(w.getnframes());samples=np.frombuffer(data,'<i2')
    g=math.gcd(sr,16000)
    s=rec.create_stream();s.accept_waveform(16000,resample_poly(samples.astype('f')/32768,16000//g,sr//g));rec.decode_stream(s)
    tok=list(s.result.tokens);ts=list(s.result.timestamps)
    if ''.join(tok)!=''.join(ch for ch in utterance if ch.isalnum()) or len(ts)!=len(tok):
        rows.append([key,'','','','','转写有异，待定位','']);continue
    idx=[i for i,c in enumerate(tok) if c=='还'];assert len(idx)==len(expected[case])
    for j,i in enumerate(idx):
        a=float(ts[i]);b=float(ts[i+1]) if i+1<len(tok) else len(samples)/sr
        fname=f'{key}_{j+1}.wav'
        left=max(0,round((a-.23)*sr));right=min(len(samples),round((b+.23)*sr))
        with wave.open(str(out/fname),'wb') as w:w.setparams((1,2,sr,0,'NONE','not compressed'));w.writeframes(data[2*left:2*right])
        rows.append([key,j+1,expected[case][j],round(a,2),round(b,2),'已定位，待判音',fname])
with (out/'词位.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['片段','第几个还','参考读音','定位秒','下个字起点或文件末秒','状态','局部音频']);w.writerows(rows)
page=['<!doctype html><meta charset=utf-8><title>还字逐位置核听</title><style>body{max-width:800px;margin:36px auto;font:17px/1.7 system-ui}audio{vertical-align:middle}section{border-top:1px solid #ccc;padding:10px 0}</style><h1>“还”字逐位置核听</h1><p>先听整句，再听带少量邻音的片段。逐处选实际听到的读音。</p>']
for key,role,utterance in json.loads((p/'双模型共用三音色输入.json').read_text(encoding='utf-8-sig')):
    rr=[r for r in rows if r[0]==key]
    if not rr:continue
    page.append(f'<section><b>{key}　{utterance}</b><p>整句 <audio controls preload="none" src="../Ming05首次生成/{key}.wav"></audio></p>')
    for _,j,_,_,_,status,name in rr:
        if not name:page.append(status);continue
        page.append(f'<p>第 {j} 个“还” <audio controls preload="none" src="{name}"></audio> <select id="{key}_{j}"><option>未评</option><option>hái（孩）</option><option>huán（环）</option><option>其他或听不清</option></select></p>')
    page.append('</section>')
page.append('''<button onclick="save()">导出反馈</button><script>function save(){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.fromEntries([...document.querySelectorAll('select')].map(x=>[x.id,x.value])),null,2)]));a.download='还字逐位置反馈.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}</script>''')
(out/'听核.html').write_text(''.join(page),encoding='utf8')
