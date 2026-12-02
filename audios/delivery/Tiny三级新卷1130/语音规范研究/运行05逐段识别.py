import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

p = Path(__file__).resolve().parent
src = Path("evaluation/六等级候选模型复测/核查新增录音.py")
env = {"__file__": str(src)}
exec(src.read_text(encoding="utf8").split("base=Path(__file__)")[0], env)
jobs = json.loads((p/"双模型共用三音色输入.json").read_text(encoding="utf-8-sig"))
out = p/"05逐段机器转写.csv"
fields = ["编号","音色","原文","识别结果","字面一致","SHA256"]
records = {}
if out.exists():
    with out.open(encoding="utf-8-sig",newline="") as f:
        records = {r["编号"]:r for r in csv.DictReader(f)}
for key,role,text in jobs:
    clip = p/"Ming05首次生成"/(key+".wav")
    receipt = clip.with_suffix(".json")
    while not receipt.exists():
        time.sleep(5)
    r = json.loads(receipt.read_text(encoding="utf8"))
    digest = hashlib.sha256(clip.read_bytes()).hexdigest()
    assert (r["sha256"],r["text"],r["role"]) == (digest,text,role)
    old = records.get(key,{})
    if (old.get("SHA256"),old.get("原文"),old.get("音色")) == (digest,text,role):
        continue
    transcript = env["transcribe"](clip)
    records[key] = dict(zip(fields,[key,role,text,transcript,env["norm"](text)==env["norm"](transcript),digest]))
    tmp = out.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records.values())
    os.replace(tmp,out)
    subprocess.run([sys.executable,str(p/"生成05听核页.py")],check=True)
