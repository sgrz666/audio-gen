from pathlib import Path
import time,json,subprocess,sys
base=Path('/root/autodl-tmp/hh2/cloud1129')
w=Path('/root/autodl-fs/hh2/models/BreezeBlue__Breeze-TTS-2')
files=[(w/r['path'],r['size']) for r in json.loads((base/'breeze-files.json').read_text()) if r['type']=='file']
for i in range(180):
 if all(p.exists() and p.stat().st_size==sz for p,sz in files):break
 time.sleep(5)
else:raise TimeoutError('Breeze download incomplete')
cmd=[str(base.parent/'env-qwen/bin/python'),'-u',str(base/'breeze_runtime/breeze_batch.py'),str(w),'--text','probe','--seed','17']
subprocess.run(cmd,check=True)
