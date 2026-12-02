"""Copy immutable new samples and capture changing checkpoints by revision."""
import hashlib
import importlib.util
import json
import subprocess
import time
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("backup", here / "流式归档.py")
backup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backup)
root = "/root/autodl-tmp/hh2"
statefile = here / "新增实验归档状态.json"
state = json.loads(statefile.read_text()) if statefile.exists() else {}
while True:
    cmd = ("cd " + root + " && find . -maxdepth 1 -type f -name '*1129*' -printf '%P|%s|%T@\\n' && "
           "find tiny_training_1129 tiny_lora_1129 -type f ! -name '*.tmp' -mmin +1 -printf '%p|%s|%T@\\n'")
    snapshot = {}
    for line in backup.remote(cmd).splitlines():
        path, size, stamp = line.rsplit("|", 2)
        snapshot[path] = [size, stamp]
    changed = sorted(p for p in snapshot if state.get(p) != snapshot[p])
    if changed:
        selection = b"".join(p.encode() + b"\0" for p in changed)
        label = "experiment_" + str(time.time_ns())
        remote_list = "/tmp/" + label + ".list"
        subprocess.run(backup.ssh + ["cat > " + remote_list], input=selection, check=True)
        backup.save((root, label, remote_list))
        state.update({p: snapshot[p] for p in changed})
        temp = statefile.with_suffix(".tmp")
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(statefile)
    if (here / "新增实验结束.flag").exists():
        break
    time.sleep(60)
