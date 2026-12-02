import json,shutil,os
from pathlib import Path
S=Path('/dev/shm/hh2');S.mkdir(exist_ok=True);B=Path('/root/autodl-fs/hh2/results/experimental_adaptation');mapping={}
for model in ['qwen17','audio8']:
 dest=S/'results'/model;dest.mkdir(parents=True,exist_ok=True);link=B/model
 assert not link.exists(),str(link)
 link.symlink_to(dest,target_is_directory=True);mapping[str(link)]=str(dest)
(B/'volatile_scratch_mapping.json').write_text(json.dumps({'mapping':mapping,'warning':'RAM scratch; not durable. Local verified backup required before shutdown. Public base weights remain shared storage.'},indent=2));print(mapping)
