from pathlib import Path
import sys,csv,json,wave
p=Path('research/public_hsk/整卷留出验收')
sys.path.insert(0,str(Path.cwd()/'scripts'))
from verify_speakers import sherpa_onnx,np
model=next(Path('models/asr').glob('*/model.int8.onnx'))
rec=sherpa_onnx.OfflineRecognizer.from_sense_voice(model=str(model),tokens=str(model.parent/'tokens.txt'),num_threads=2,provider='cpu',language='zh',use_itn=False)
with (p/'历史留出首轮机器核查.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['题号','音色','原稿','SenseVoice','全文一致'])
 for row in csv.DictReader((p/'历史留出首轮清单.csv').open(encoding='utf-8-sig')):
  with wave.open(row['音频']) as a:rate=a.getframerate();sig=np.frombuffer(a.readframes(a.getnframes()),dtype='<i2').astype('float32')/32768
  st=rec.create_stream();st.accept_waveform(rate,sig);rec.decode_stream(st);s=st.result.text;norm=lambda t:''.join(c for c in t if c.isalnum())
  w.writerow([row['片段'],row['音色'],row['原稿'],s,int(norm(s)==norm(row['原稿']))]);f.flush()
