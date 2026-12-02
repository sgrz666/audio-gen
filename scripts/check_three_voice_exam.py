import sys,json,wave,time,re,hashlib
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'scripts'))
from verify_speakers import sherpa_onnx,np
p=Path('research/public_hsk/整卷留出验收/时长压力/三音色真题式样卷')
m=next(Path('models/asr').glob('*/model.int8.onnx'))
r=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(m),tokens=str(m.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
rows=[]
for k,role,text in json.loads((p/'题本.json').read_text(encoding='utf8')):
 receipt=p/(role+'_'+k+'.json')
 while not receipt.exists():time.sleep(5)
 rec=json.loads(receipt.read_text(encoding='utf8'))
 if rec['status']!='generated': rows.append(rec);continue
 f=p/(role+'_'+k+'.wav')
 with wave.open(str(f)) as w:sr=w.getframerate();x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype('float32')/32768
 s=r.create_stream();s.accept_waveform(sr,x);r.decode_stream(s)
 norm=lambda s:re.sub(r'[^\u4e00-\u9fff0-9]','',re.sub(r'<\|.*?\|>','',s))
 rows.append(dict(name=rec['name'],text=text,asr=s.result.text,exact=norm(text)==norm(s.result.text),seconds=len(x)/sr,peak=float(np.max(np.abs(x))),fullscale_samples=int(np.sum(np.abs(x)>=.9999)),sha256_verified=hashlib.sha256(f.read_bytes()).hexdigest()==rec['sha256']))
 (p/'机器核查.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
print('ASR completed',len(rows))
