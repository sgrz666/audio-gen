from pathlib import Path
import csv,wave
import numpy as np
d=Path(__file__).resolve().parent
def audio(path):
 with wave.open(str(path)) as f:
  assert f.getsampwidth()==2 and f.getnchannels()==1
  return f.getframerate(),np.frombuffer(f.readframes(f.getnframes()),dtype='<i2')/32768
def dbfs(x):return round(float(10*np.log10(np.mean(x*x)+1e-12)),1)
prev=d.parent/'整段留出验证'
groups=[('通知17',prev/'独白.wav',prev/'扩大预算对照/独白.wav')]
groups += [(f'天气{s}',d/f'A_{s}_512.wav',d/f'A_{s}_768.wav') for s in (29,43)]
with (d/'配对声学测量.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['样本','原预算时长秒','扩大预算时长秒','增加秒','原预算末50ms电平dBFS','扩大预算末50ms电平dBFS','前10秒逐采样相同比例'])
 for name,p,q in groups:
  if not p.is_file() or not q.is_file():continue
  sr,x=audio(p);sr2,y=audio(q);assert sr==sr2
  size=min(10*sr,len(x),len(y))
  w.writerow([name,round(len(x)/sr,3),round(len(y)/sr,3),round((len(y)-len(x))/sr,3),dbfs(x[-sr//20:]),dbfs(y[-sr//20:]),round(np.mean(x[:size]==y[:size]),5)])
