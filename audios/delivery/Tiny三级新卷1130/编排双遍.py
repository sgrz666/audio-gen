import json,sys,wave
from pathlib import Path
p=Path(__file__).resolve().parent;run=Path(sys.argv[1])
read=lambda f:json.loads(f.read_text(encoding='utf8'))
rows={r['id']:r for r in read(run/'播放时间线.json')}
with wave.open(str(run/'三音色样卷.wav')) as src,wave.open(str(run/'三级正题双遍.wav'),'wb') as dst:
 dst.setparams(src.getparams());sr=src.getframerate();timeline=[]
 for e in read(p/'播放清单.json'):
  r=rows[e['key']];n=round(r['seconds']*sr);src.setpos(round(r['start']*sr))
  audio=src.readframes(n);assert len(audio)==2*n
  timeline.append(dict(**e,start=dst.tell()/sr,role=r['role'],text=r['text']))
  dst.writeframes(audio);dst.writeframes(bytes(2*round(sr*e['pause'])))
(run/'双遍定位.json').write_text(json.dumps(timeline,ensure_ascii=False,indent=2),encoding='utf8')
