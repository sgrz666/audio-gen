import json,wave
from pathlib import Path
p=Path(__file__).resolve().parent
rows=[r for l in (p/"tiny_holdout.jsonl").read_text(encoding="utf8").splitlines() if (r:=json.loads(l))["group"]=="historical_paper"]
rows.sort(key=lambda r:r["case_id"])
assert len(rows)==32 and [r["case_id"] for r in rows]==[f"paper{i:02d}_{j}" for i in range(1,17) for j in (1,2)]
out=p/"三音色分段样卷";out.mkdir(exist_ok=True)
for family in ["tiny_training_1129","tiny_lora_1129"]:
    timeline=[];clock=0;spoken=0
    with wave.open(str(out/(family+".wav")),"wb") as dest:
        for i,r in enumerate(rows):
            with wave.open(str(p/"本轮训练与验证成果"/family/"holdout_sft"/(r["case_id"]+".wav"))) as src:
                if not i:dest.setparams(src.getparams())
                assert src.getframerate()==dest.getframerate() and src.getsampwidth()==2 and src.getnchannels()==1
                frames=src.getnframes();rate=src.getframerate();dest.writeframes(src.readframes(frames))
                pause=.5 if i%2==0 else 2.
                timeline.append(dict(**r,start=clock,seconds=frames/rate))
                dest.writeframes(bytes(round(rate*pause)*2));spoken+=frames/rate;clock+=frames/rate+pause
    (out/(family+".json")).write_text(json.dumps(dict(total=clock,segments=spoken,pauses=clock-spoken,timeline=timeline),ensure_ascii=False,indent=2),encoding="utf8")
    print(family,round(spoken,2),round(clock,2))

