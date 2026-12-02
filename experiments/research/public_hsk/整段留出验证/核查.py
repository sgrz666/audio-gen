from pathlib import Path
import csv,json,wave,time,html,re
from difflib import SequenceMatcher
from faster_whisper import WhisperModel
d=Path(__file__).resolve().parent
p=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*/model.bin')).parent
model=WhisperModel(str(p),device='cpu',compute_type='int8',cpu_threads=3,local_files_only=True)
rows=[]
for label,role,text in json.loads((d/'题本.json').read_text(encoding='utf8')):
 wav=d/(label+'.wav')
 for _ in range(300):
  if wav.exists() and wav.stat().st_size>44:break
  time.sleep(2)
 with wave.open(str(wav)) as w:duration=w.getnframes()/w.getframerate()
 seg,_=model.transcribe(str(wav),beam_size=3,language='zh',condition_on_previous_text=False,word_timestamps=True,initial_prompt='以下是普通话听力材料。请用简体中文记录。')
 words=[(x.start,x.end,x.word) for s in seg for x in s.words]
 tr=''.join(x[2] for x in words)
 clean=lambda s: ''.join(c for c in s if c.isalnum())
 target,heard=clean(text),clean(tr)
 changes=[(op,target[i:j],heard[k:l]) for op,i,j,k,l in SequenceMatcher(None,target,heard,autojunk=False).get_opcodes() if op!='equal']
 rows.append(dict(label=label,role=role,seconds=round(duration,2),text=text,asr=tr,differences=changes,words=words))
 (d/'逐段核查.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
 print(label,duration,tr,changes,flush=True)
with wave.open(str(d/'对话1.wav')) as first:
 fmt=first.getparams()
 with wave.open(str(d/'完整对话.wav'),'wb') as out:
  out.setparams(fmt)
  for n in (1,2,3):
   with wave.open(str(d/f'对话{n}.wav')) as turn:
    assert turn.getparams()[:3]==fmt[:3]
    if n>1:out.writeframes(bytes(round(fmt.framerate*.4)*fmt.sampwidth*fmt.nchannels))
    out.writeframes(turn.readframes(turn.getnframes()))
parts=['<!doctype html><meta charset=utf-8><title>整段首次生成核查</title><style>body{max-width:840px;margin:40px auto;font:18px/1.7 system-ui}audio{width:100%}</style><h1>整段首次生成核查</h1><h2>完整对话</h2><audio controls src="完整对话.wav"></audio>']
for r in rows:
 parts.append(f'<h2>{r["label"]} · {r["role"]} · {r["seconds"]} 秒</h2><p>{html.escape(r["text"])}</p><audio controls src="{r["label"]}.wav"></audio><details><summary>查看机器转写</summary>{html.escape(r["asr"])}</details>')
(d/'整段核查.html').write_text(''.join(parts),encoding='utf8')
