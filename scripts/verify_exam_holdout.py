from pathlib import Path
import csv,re,html
from faster_whisper import WhisperModel
p=Path('research/public_hsk/整卷留出验收')
rows=list(csv.DictReader((p/'六等级待测文本.csv').open(encoding='utf-8-sig')))
m=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*/model.bin')).parent
model=WhisperModel(str(m),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
clean=lambda t: ''.join(c for c in t if c.isalnum())
elements=['<!doctype html><meta charset=utf-8><title>六等级试题原音复核</title><style>body{max-width:800px;margin:32px auto;font:17px/1.7 system-ui}audio{width:100%}</style><h1>六等级试题原音与原稿</h1>']
with (p/'原音第二次转写.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['题号','原稿','Whisper转写','忽略标点一致'])
 for r in rows:
  file='原音/'+r['片段']+'.wav';s,_=model.transcribe(str(p/file),language='zh',beam_size=3,condition_on_previous_text=False,initial_prompt='请用简体中文记录普通话。')
  text=''.join(x.text for x in s);exact=clean(text)==clean(r['待核原稿']);w.writerow([r['片段'],r['待核原稿'],text,exact]);f.flush()
  elements.append(f'<h2>{r["片段"]}</h2><p>{html.escape(r["待核原稿"])}</p><audio controls preload="none" src="{file}"></audio><p>第二识别器：{html.escape(text)}</p>')
  print(r['片段'],exact,text,flush=True)
(p/'六等级原音复核.html').write_text(''.join(elements),encoding='utf8')
