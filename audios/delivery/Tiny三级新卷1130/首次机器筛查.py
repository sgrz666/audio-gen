import csv,json,tempfile,time,wave
from pathlib import Path
import numpy as np
src=Path("evaluation/六等级候选模型复测/核查新增录音.py")
env={"__file__":str(src)};exec(src.read_text(encoding="utf8").split("base=Path(__file__)")[0],env)
p=Path(__file__).resolve().parent
while not (p/"本地验收.json").exists():time.sleep(10)
d=p/"首次生成"
with wave.open(str(d/"三音色样卷.wav")) as w,(p/"首次输出机器筛查.csv").open("w",encoding="utf-8-sig",newline="") as out,tempfile.TemporaryDirectory() as td:
 sr=w.getframerate();csvout=csv.writer(out);csvout.writerow(["段","角色","原文","机器转写","字面一致","峰值","削顶采样数","近静音最长秒","高频占比最大值"])
 for r in json.loads((d/"播放时间线.json").read_text(encoding="utf8")):
  w.setpos(round(sr*r['start']));pcm=w.readframes(round(sr*r['seconds']));path=Path(td)/'clip.wav'
  with wave.open(str(path),'wb') as f:f.setparams((1,2,sr,0,'NONE','not compressed'));f.writeframes(pcm)
  a=np.frombuffer(pcm,dtype='<i2').astype(float);asr=env['transcribe'](path);hop=sr//20
  blocks=a[:len(a)//hop*hop].reshape(-1,hop);rms=np.sqrt(np.mean(blocks**2,axis=1));run=best=0
  for quiet in rms<30:
   run=run+1 if quiet else 0;best=max(best,run)
  powers=abs(np.fft.rfft(blocks*np.hanning(hop),axis=1))**2
  ratios=powers[:,np.fft.rfftfreq(hop,1/sr)>6500].sum(1)/np.maximum(1,powers.sum(1))
  csvout.writerow([r['id'],r['role'],r['text'],asr,env['norm'](r['text'])==env['norm'](asr),max(abs(a)),sum(abs(a)>=32767),round(best*hop/sr,2),round(max(ratios[rms>300],default=0),3)])
