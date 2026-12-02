import csv,json
from pathlib import Path
source=Path("evaluation/六等级候选模型复测/核查新增录音.py")
env={"__file__":str(source)}
exec(source.read_text(encoding="utf8").split("base=Path(__file__)")[0],env)
here=Path(__file__).resolve().parent
root=here/"本轮训练与验证成果"
cases={r["case_id"]:r["text"] for line in (here/"tiny_holdout.jsonl").read_text(encoding="utf8").splitlines() if (r:=json.loads(line))["group"]!="historical_paper"}
with (here/"四版本同题机器转写.csv").open("w",encoding="utf-8-sig",newline="") as stream:
    writer=csv.writer(stream);writer.writerow(["条件","题段","目标文本","机器转写","归一化全文一致"])
    for family,condition in [("tiny_training_1129","holdout_base"),("tiny_training_1129","ming05_holdout"),("tiny_training_1129","holdout_sft"),("tiny_lora_1129","holdout_sft")]:
        for case,target in cases.items():
            text=env["transcribe"](root/family/condition/(case+".wav"))
            writer.writerow([family+"/"+condition,case,target,text,env["norm"](target)==env["norm"](text)])
            stream.flush()
