import csv,html,json,sys,wave,time
from pathlib import Path
from difflib import SequenceMatcher
from faster_whisper import WhisperModel
sys.path.insert(0,str(Path.cwd()/'scripts'))
from verify_speakers import sherpa_onnx,np
d=Path(__file__).resolve().parent
cases=json.loads((d/'题本.json').read_text(encoding='utf8'))
p=next(Path('models/asr').glob('*/model.int8.onnx'))
sense=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(p),tokens=str(p.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
p=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*/model.bin')).parent
whisper=WhisperModel(str(p),device='cpu',compute_type='int8',cpu_threads=2,local_files_only=True)
clean=lambda s: ''.join(c for c in s if c.isalnum())
rows=[]
for name,role,text in cases:
 path=d/(name+'.wav')
 while not path.exists(): time.sleep(5)
 with wave.open(str(path)) as w:
  sr=w.getframerate();x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
 st=sense.create_stream();st.accept_waveform(sr,x);sense.decode_stream(st)
 seg,_=whisper.transcribe(str(path),language='zh',beam_size=3,condition_on_previous_text=False,initial_prompt='以下是普通话听力材料。请用简体中文记录。')
 a=st.result.text;b=''.join(s.text for s in seg); row={'样本':name,'时长':round(len(x)/sr,2),'原稿':text,'SenseVoice':a,'Whisper':b}
 for model,tr in [('SenseVoice',a),('Whisper',b)]:
  t,h=clean(text),clean(tr)
  row[model+'差异']=[(op,t[i:j],h[k:l]) for op,i,j,k,l in SequenceMatcher(None,t,h,autojunk=False).get_opcodes() if op!='equal']
 rows.append(row)
 (d/'逐条结果.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
 print(name,row['时长'],row['SenseVoice差异'],row['Whisper差异'],flush=True)
parts=['<!doctype html><meta charset=utf-8><title>长段跨种子听审</title><style>body{max-width:780px;margin:32px auto;padding:12px;font:18px/1.6 system-ui}audio,textarea{width:100%}button,select{padding:5px}</style><h1>长段跨种子听审</h1><p>'+html.escape(text)+'</p>']
for i,idx in enumerate([1,2,0,3],1):
 r=rows[idx];name=r['样本'];parts.append(f'<h2>样本 {i}</h2><audio controls preload="metadata" id="a{i}" src="{name}.wav"></audio> <button onclick="tail(a{i})">听最后五秒</button>')
 for dim,opts in [('开头','自然清楚 可辨但短促 听不到嗯 不确定'),('结尾内容','读全 漏字或截断 不确定'),('尾部音质','干净 杂音 颤音 变调 多项异常 不确定')]:
  parts.append(f'<label>{dim} <select data-k="{i}{dim}"><option>待评</option>'+''.join(f'<option>{o}</option>' for o in opts.split())+'</select></label> ')
 parts.append(f'<textarea data-k="{i}备注" placeholder="其他听感或异常位置"></textarea>')
parts.append("""<button onclick="save()">导出反馈</button><script>function tail(a){if(isFinite(a.duration)){a.currentTime=Math.max(0,a.duration-5);a.play()}else{a.addEventListener('loadedmetadata',()=>tail(a),{once:true});a.load()}}function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.fromEntries([...document.querySelectorAll('[data-k]')].map(x=>[x.dataset.k,x.value])),null,2)],{type:'application/json'}));a.download='长段跨种子反馈.json';a.click()}</script>""")
(d/'长段跨种子听审.html').write_text(''.join(parts),encoding='utf8')
