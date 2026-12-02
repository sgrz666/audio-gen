"""Test sensitivity of the local pitch estimate to one ASR timestamp step."""
from pathlib import Path
import csv
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly, find_peaks
from math import gcd
p=Path(__file__).resolve().parent
with (p/'倒与重音声学初筛.csv').open(encoding='utf-8-sig') as f:
    intervals=list(csv.DictReader(f))
rows=[]
for r in intervals:
    if not r['片段'].startswith('L2'):continue
    sr,x=wavfile.read(p/'Ming05首次生成'/(r['片段']+'.wav'))
    y=resample_poly(x.astype(float)/32768,16000//gcd(sr,16000),sr//gcd(sr,16000))
    for shift in [-.06,0,.06]:
        a=float(r['ASR起点秒'])+shift;b=float(r['下词起点秒'])+shift
        bins=[[],[],[]]
        for t in np.arange(a+.015,b-.012,.01):
            center=round(t*16000)
            z=y[center-320:center+320].copy();z-=z.mean()
            if np.sqrt(np.mean(z*z))<.009:continue
            lags=np.arange(40,207);energy=np.r_[0,np.cumsum(z*z)]
            c=np.correlate(z,z,'full')[639:][lags]/np.maximum(1e-9,np.sqrt(energy[len(z)-lags]*(energy[-1]-energy[lags])))
            pk=find_peaks(c,height=.65)[0]
            if pk.size:
                lag=lags[next(j for j in pk if c[j]>=.96*c[pk].max())]
                bins[min(2,int(3*(t-a)/(b-a)))].append(16000/lag)
        rows.append([r['片段'],round(1000*shift),*[len(v) for v in bins],*[round(np.median(v),1) if len(v)>=2 else '' for v in bins]])
with (p/'倒字定位敏感性.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f);w.writerow(['片段','整体偏移毫秒','前帧','中帧','后帧','前Hz','中Hz','后Hz']);w.writerows(rows)
