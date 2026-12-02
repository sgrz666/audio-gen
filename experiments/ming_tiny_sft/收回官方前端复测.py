import hashlib,json,subprocess,time
from pathlib import Path
d=Path(__file__).resolve().parent
key=str(Path.home()/".ssh/autodl_hh2_rsa");host="root@gpu-host.example.invalid"
ssh=["ssh","-o","ConnectTimeout=12","-i",key,"-p","51616",host]
root="/root/autodl-tmp/hh2"
for name,num in [("official_frontend_replay",3),("split_only_replay",1)]:
 folder=d/name;folder.mkdir(exist_ok=True);remote=root+"/tiny_training_1129/"+name
 while True:
  raw=subprocess.check_output(ssh+["cat "+remote+"/single_request_results.jsonl 2>/dev/null || true"])
  records=[json.loads(x) for x in raw.splitlines()]
  if any("error" in r for r in records):raise RuntimeError(str(records)[-2200:])
  for r in records:
   fn="single_"+str(r["target_seconds"])+".wav";local=folder/fn
   if not local.exists():
    temp=local.with_suffix(".partial")
    subprocess.run(["scp","-q","-i",key,"-P","51616",host+":"+remote+"/"+fn,str(temp)],check=True)
    assert hashlib.sha256(temp.read_bytes()).hexdigest()==r["sha256"];temp.replace(local)
  if len(records)==num:
   (folder/"single_request_results.jsonl").write_bytes(raw);break
  time.sleep(30)
for f in ["official_replay.log","split_only_replay.log"]:
 subprocess.run(["scp","-q","-i",key,"-P","51616",host+":"+root+"/"+f,str(d/f)],check=True)
print("verified local results",flush=True)
if not subprocess.check_output(ssh+["nvidia-smi --query-compute-apps=pid --format=csv,noheader"]).strip():
 subprocess.run(ssh+["sync && shutdown -h +1"],check=True)
