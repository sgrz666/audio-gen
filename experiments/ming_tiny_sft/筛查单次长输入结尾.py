"""Screen the ends of single-request outputs without exposing blind-listening assignments."""
import json, tempfile
from pathlib import Path
from scipy.io import wavfile
project=Path.cwd()
source=project/"evaluation/六等级候选模型复测/核查新增录音.py"
env={"__file__":str(source)}
exec(source.read_text(encoding="utf8").split("base=Path(__file__)")[0],env)
here=Path(__file__).resolve().parent
folder=here/"本轮训练与验证成果/tiny_training_1129/single_request"
results=[]
for line in (folder/"single_request_results.jsonl").read_text(encoding="utf8").splitlines():
    row=json.loads(line)
    rate,audio=wavfile.read(folder/("single_"+str(row["target_seconds"])+".wav"))
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/"tail.wav"
        wavfile.write(path,rate,audio[-rate*16:])
        decoded=env["transcribe"](path)
    expected=row["text"].rstrip("。！？")
    results.append(dict(target=row["target_seconds"],seconds=row["seconds"],expected_ending=expected[-35:],asr_last_16_seconds=decoded,matched_last_8=env["norm"](expected)[-8:] in env["norm"](decoded)))
(here/"长输入末尾机器筛查.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
