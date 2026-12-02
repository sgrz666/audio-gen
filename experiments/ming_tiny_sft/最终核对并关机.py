"""Final source reconciliation; power off only after explicit evidence gates pass."""
import gzip
import hashlib
import importlib.util
import json
import os
import posixpath
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("archive", here / "流式归档.py")
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)
tmp = "/root/autodl-tmp/hh2"
shared = "/root/autodl-fs/hh2"
remote = archive.remote
def count(path):
    return int(remote("find "+path+" -maxdepth 1 -type f -name '*.wav' | wc -l"))

def wait(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)
    time.sleep(45)

def capture_inventory():
    dest = here / "end_inventory.jsonl.gz"
    with dest.with_suffix(".partial").open("wb") as fout:
        subprocess.run(archive.ssh+["set -o pipefail; /root/miniconda3/bin/python /tmp/hh2_inventory1129.py | gzip -1"],stdout=fout,check=True)
    dest.with_suffix(".partial").replace(dest)
    return dest

counts={"tiny_training_1129/holdout_base":18,"tiny_training_1129/holdout_sft":50,"tiny_training_1129/ming05_holdout":18}
for folder in ["tiny_training_1129","tiny_lora_1129"]:
    for role in "ABC":
        counts[folder+"/"+role]=sum(json.loads(line)["category"]==role for line in remote("cat "+tmp+"/cloud1129/cases.jsonl").splitlines())
counts["tiny_lora_1129/holdout_sft"]=50
while True:
    actual={k:count(tmp+"/"+k) for k in counts}
    if actual==counts and remote("cd "+tmp+" && test -f tiny_training_1129/single_request/single_request_results.jsonl && wc -l < tiny_training_1129/single_request/single_request_results.jsonl || true")=="3" and remote("test -s "+tmp+"/tiny_training_1129/恢复续训验证.json && echo yes || true")=="yes":
        if not remote("nvidia-smi --query-compute-apps=pid --format=csv,noheader").strip():
            break
    wait(actual)
# Back up the final state of all mutable run files in full.
for folder in ["tiny_training_1129","tiny_lora_1129"]:
    files=remote("cd "+tmp+" && find "+folder+" -type f -print | wc -l")
    if int(files)<30:raise RuntimeError(folder)
    listing="/tmp/hh2_final_"+folder
    remote("cd "+tmp+" && find "+folder+" -print0 > "+listing+".all && find "+folder+" -type f -print0 > "+listing)
    archive.save((tmp,"final_"+folder,listing))
archive.save(("/root/miniconda3/bin","python3.12"))
(here/"新增实验结束.flag").touch()
model_count=sum(len(archive.children(root+"/models")) for root in [tmp,shared])
while True:
    receipts=list(archive.out.glob("*.receipt.json"))
    partial=list(archive.out.glob("*.partial"))
    if not partial and len(list(archive.out.glob("*.public-and-custom.json")))>=model_count and (archive.out/"root_autodl-tmp__hh2_recovery1129.receipt.json").exists():
        break
    wait(f"receipts={len(receipts)} partial={len(partial)}")
def load(path):
    with gzip.open(path,"rt",encoding="utf8") as stream:
        return {(r["root"],r["path"]):r for line in stream if (r:=json.loads(line))["kind"]!="dir"}
initial=load(here/"start_inventory.jsonl.gz")
end=load(capture_inventory())
public=set()
for p in archive.out.glob("*.public-and-custom.json"):
    doc=json.loads(p.read_text(encoding="utf8"))
    public.update(posixpath.join(doc["root"],f["path"]) for f in doc["excluded"])
def index():
    subprocess.run([sys.executable,str(here/"归档覆盖核验.py"),"--once"],check=True)
def missing(changes):
    with sqlite3.connect(here/"归档覆盖.sqlite3") as db:
        members={}
        for path,kind,size,link in db.execute("select path,kind,size,link from members"):
            members.setdefault(path,set()).add((kind,size,link))
    tasks={tmp:[],shared:[]}
    for (root,rel),r in end.items():
        path=posixpath.join(root,rel)
        if path in public:continue
        records=members.get(path,())
        present=any((k=="hard" and r["kind"]=="file") or (k==r["kind"] and (l==r["target"] if k=="link" else s==r["size"])) for k,s,l in records)
        changed=initial.get((root,rel),{}).get("mtime_ns")!=r["mtime_ns"]
        if not present or (changes and changed):tasks[root].append(rel)
    return tasks
index()
for root,paths in missing(True).items():
    if not paths:continue
    label="reconciled_"+str(time.time_ns())
    listing="/tmp/"+label
    subprocess.run(archive.ssh+["cat > "+listing],input=b"".join(p.encode()+b"\0" for p in paths),check=True)
    archive.save((root,label,listing))
index()
uncovered=missing(False)
if any(uncovered.values()):raise RuntimeError({k:v[:10] for k,v in uncovered.items()})
if remote("nvidia-smi --query-compute-apps=pid --format=csv,noheader").strip():raise RuntimeError("GPU still active")
report=dict(wav_counts=actual,source_files_and_links=len(end),public_exclusion_paths=len(public),uncovered=uncovered,archive_receipts=len(list(archive.out.glob("*.receipt.json"))))
(here/"最终保全验收.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
(here/"传输任务结束.flag").touch()
while not (here/"本轮训练成果逐文件恢复校验.json").exists():
    wait("等待逐文件恢复校验")
if "--poweroff" in sys.argv:
    subprocess.run(archive.ssh+["sync && shutdown -h +1"],check=True)
    print("Scheduled shutdown in one minute",flush=True)



