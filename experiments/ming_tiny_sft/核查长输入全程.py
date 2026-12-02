import json,tempfile,difflib
from pathlib import Path
import numpy as np
from scipy.io import wavfile
src=Path("evaluation/六等级候选模型复测/核查新增录音.py")
env={"__file__":str(src)};exec(src.read_text(encoding="utf8").split("base=Path(__file__)")[0],env)
p=Path(__file__).resolve().parent;d=p/"本轮训练与验证成果/tiny_training_1129/single_request"
report=[]
for line in (d/"single_request_results.jsonl").read_text(encoding="utf8").splitlines():
 r=json.loads(line);sr,x=wavfile.read(d/("single_"+str(r["target_seconds"])+".wav"));chunks=[]
 with tempfile.TemporaryDirectory() as td:
  for t in range(0,len(x),sr*15):
   a=x[t:t+sr*15];f=Path(td)/"window.wav";wavfile.write(f,sr,a)
   chunks.append(dict(start=t/sr,peak=int(abs(a.astype(float)).max()),asr=env["transcribe"](f)))
 actual=env["norm"]("".join(c["asr"] for c in chunks));ref=env["norm"](r["text"])
 report.append(dict(target=r["target_seconds"],reference=ref,recognized=actual,windows=chunks))
(p/"单次长输入全程分窗核查.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
for r in report:print(r["target"],len(r["reference"]),len(r["recognized"]),[(c["start"],c["peak"],c["asr"][:12]) for c in r["windows"] if c["asr"]][:10],sum(c["peak"]==0 for c in r["windows"]))
