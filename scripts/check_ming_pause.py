from pathlib import Path
import json,csv
import numpy as np
from scipy.io import wavfile
p=Path('research/public_hsk/整段留出验证')
d=Path('research/public_hsk/三音色语速初测')
rows=json.loads((p/'逐段核查.json').read_text(encoding='utf8'))
with (d/'指定停顿实测.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['音色','位置','原词间对齐估计ms','新增ms','调整后词间估计ms','插入位置秒','原声音采样保持一致'])
 for case,last in [('对话1','站'),('对话2','走')]:
  r=next(r for r in rows if r['label']==case);words=r['words'];i=next(i for i,word in enumerate(words) if word[2].strip('，,。')==last)
  t1,t2=words[i][1],words[i+1][0];sr,x=wavfile.read(p/(case+'.wav'))
  left,right=round(t1*sr),round(t2*sr);window=round(.02*sr)
  assert right-left>2*window
  centers=range(left+window,right-window,window//2)
  center=min(centers,key=lambda j:np.mean(x[j-window//2:j+window//2].astype(float)**2))
  ix=center-window//2+int(np.argmin(np.abs(x[center-window//2:center+window//2].astype(float))))
  for ms in (200,500):
   gap=round(ms*sr/1000);y=np.concatenate([x[:ix],np.zeros(gap,dtype=x.dtype),x[ix:]])
   assert np.array_equal(x,np.concatenate([y[:ix],y[ix+gap:]]))
   wavfile.write(d/f'{case}_加停顿{ms}.wav',sr,y)
   w.writerow([r['role'],words[i][2]+'|'+words[i+1][2],round((t2-t1)*1000),ms,round((t2-t1)*1000+gap/sr*1000),round(ix/sr,4),True])
