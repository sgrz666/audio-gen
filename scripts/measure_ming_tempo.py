"""CPU tempo pilot; acoustic boundary estimates require listening before acceptance."""
from pathlib import Path
import csv,json,subprocess
import numpy as np
from scipy.io import wavfile
root=Path.cwd();p=root/'research/public_hsk/整段留出验证';q=root/'app/examples/ming_abc'
dest=root/'research/public_hsk/三音色语速初测';dest.mkdir(exist_ok=True)
rows=json.loads((p/'题本.json').read_text(encoding='utf8'))
cases=[(r,t,p/(label+'.wav')) for label,r,t in rows if label in ('对话1','对话2')]
cases.append(('C',json.loads((q/'提示.json').read_text(encoding='utf8'))['text'],q/'提示.wav'))
import sys
sys.path.insert(0,str(root/'app'))
from exam_tempo import speech_span,apply_tempo
with (dest/'语速工程初测.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['音色','原稿','规范化字数','原片段发声跨度秒','目标字每分','变速系数','输出首声秒','输出末声秒','估计字每分','相对误差百分数'])
 for role,text,path in cases:
  n=sum('\u4e00'<=ch<='\u9fff' for ch in text)
  span,*_=speech_span(path)
  for target in (180,240,300):
   out=dest/f'{role}_{target}.wav'
   m=apply_tempo(path,out,text,target);rate=m['estimated_cpm']
   w.writerow([role,text,n,round(span,3),target,round(m['tempo_factor'],5),round(m['first_sound_estimate_s'],3),round(m['last_sound_estimate_s'],3),round(rate,2),round(abs(rate-target)/target*100,2)])
