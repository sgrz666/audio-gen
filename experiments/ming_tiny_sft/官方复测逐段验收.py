import json,tempfile,time
from pathlib import Path
from scipy.io import wavfile
from difflib import SequenceMatcher
src=Path("evaluation/六等级候选模型复测/核查新增录音.py")
env={"__file__":str(src)};exec(src.read_text(encoding="utf8").split("base=Path(__file__)")[0],env)
p=Path(__file__).resolve().parent
for arm in ["official_frontend_replay","split_only_replay"]:
 folder=p/arm;manifest=folder/"single_request_results.jsonl"
 while not manifest.exists():time.sleep(10)
 report=[]
 for line in manifest.read_text(encoding="utf8").splitlines():
  r=json.loads(line);sr,x=wavfile.read(folder/("single_"+str(r["target_seconds"])+".wav"));t=0;strings=[]
  with tempfile.TemporaryDirectory() as td:
   path=Path(td)/"piece.wav"
   for segment in r["fragment_status"]:
    end=t+round(sr*segment["seconds"]);wavfile.write(path,sr,x[t:end]);strings.append(env["transcribe"](path));t=end
  assert t==len(x)
  target=env["norm"](r["text"]);actual=env["norm"]("".join(strings))
  report.append(dict(target_seconds=r["target_seconds"],seconds=r["seconds"],parts=len(strings),stopped=r["stopped"],reference=target,transcript=actual,ratio=SequenceMatcher(None,target,actual,autojunk=False).ratio(),ending=target[-8:] in actual[-25:],by_segment=strings))
 (folder/"片段机器验收.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
 print(arm,[(r['parts'],r['ratio'],r['ending']) for r in report],flush=True)

