from pathlib import Path
import csv,json,time
from faster_whisper import WhisperModel
d=Path(__file__).parent
p=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*/model.bin')).parent
m=WhisperModel(str(p),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
seen=set()
with (d/'ABC重点第二识别器.jsonl').open('w',encoding='utf8') as f:
 while True:
  rows=list(csv.DictReader((d/'ABC逐条实测.csv').open(encoding='utf-8-sig')))
  keys={(r['role'],r['case'],r['seed']) for r in rows if r['exact']=='0'} 
  for r in rows:
   path=r['path']
   if path in seen or (r['role'],r['case'],r['seed']) not in keys:continue
   segments,_=m.transcribe(str(d/path),language='zh',beam_size=3,vad_filter=False,condition_on_previous_text=False)
   f.write(json.dumps(dict(path=path,whisper=''.join(x.text for x in segments)),ensure_ascii=False)+'\n');f.flush();seen.add(path)
  if len(rows)==144:break
  time.sleep(4)
