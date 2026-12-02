import csv,ctypes,os,sys,wave,math
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly,find_peaks
p=Path(__file__).resolve().parent
pkg=Path.cwd()/'.local_packages';sys.path.insert(0,str(pkg))
dll=os.add_dll_directory(str(pkg/'onnxruntime/capi'));ort=ctypes.WinDLL(str(pkg/'onnxruntime/capi/onnxruntime.dll'))
import sherpa_onnx
m=next(Path('models/asr').glob('*/model.int8.onnx'))
rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(m),tokens=str(m.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
rows=[]
for path in sorted((p/'Ming05首次生成').glob('L[124]*.wav')):
    sr,x=wavfile.read(path);x=x.astype(float)/32768
    y=resample_poly(x,16000//math.gcd(sr,16000),sr//math.gcd(sr,16000)).astype('f')
    s=rec.create_stream();s.accept_waveform(16000,y);rec.decode_stream(s)
    tokens=list(s.result.tokens);ts=list(s.result.timestamps)
    print(path.stem,repr(tokens),ts,flush=True)
    if len(tokens)!=len(ts):continue
    target=['只'] if path.stem.startswith('L1') else ['倒','到'] if path.stem.startswith('L2') else ['小林','星期五']
    for word in target:
        hits=[i for i in range(len(tokens)-len(word)+1) if ''.join(tokens[i:i+len(word)])==word]
        if not hits:continue
        i=hits[-1]
        if not path.stem.startswith('L1') and i<len(tokens)//2:continue
        a=ts[i];b=ts[i+len(word)] if i+len(word)<len(ts) else len(x)/sr
        if b<=a:continue
        f0=[]
        for sec in np.arange(a+.015,b-.012,.01):
            mid=round(sec*16000);z=y[mid-320:mid+320].astype(float);z-=z.mean()
            if np.sqrt(np.mean(z*z))<.009:continue
            corr=np.correlate(z,z,'full')[len(z)-1:]
            lag=np.arange(40,207)
            power=np.cumsum(np.r_[0,z*z])
            cc=corr[lag]/np.maximum(1e-9,np.sqrt(power[len(z)-lag]*(power[-1]-power[lag])))
            peaks=find_peaks(cc,height=.65)[0]
            if len(peaks):
                high=max(cc[peaks]);k=next(k for k in peaks if cc[k]>=high*.96)
                f0.append((sec,16000/lag[k]))
        def med(lo,hi):
            values=[f for t,f in f0 if lo<=(t-a)/(b-a)<hi]
            return round(float(np.median(values)),1) if len(values)>=2 else ''
        rms=np.sqrt(np.mean(x[round(a*sr):round(b*sr)]**2))
        rows.append([path.stem,word,round(a,3),round(b,3),round(b-a,3),len(f0),med(0,.33),med(.33,.67),med(.67,1),round(20*np.log10(max(rms,1e-9)),1)])
with (p/'倒与重音声学初筛.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['片段','识别词','ASR起点秒','下词起点秒','间距秒','可测基频帧','前段Hz','中段Hz','后段Hz','区间RMS_dBFS']);w.writerows(rows)

