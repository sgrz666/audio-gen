from pathlib import Path
import json,csv,re,html
import numpy as np
from scipy.io import wavfile
from difflib import SequenceMatcher
from faster_whisper import WhisperModel
p=Path('research/public_hsk/整卷留出验收');d=p/'时长压力'
m=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*/model.bin')).parent
model=WhisperModel(str(m),device='cpu',compute_type='int8',cpu_threads=3,local_files_only=True)
norm=lambda s: ''.join(c for c in s if c.isalnum())
items=json.loads((d/'自编含选项压力稿.json').read_text(encoding='utf8'))
def edges(x,sr):
 n=round(sr*.01);z=x[:len(x)//n*n].reshape(-1,n);db=10*np.log10(np.mean(z*z,axis=1)+1e-12)
 idx=np.flatnonzero(db>max(-55,np.percentile(db,95)-34));return idx[0]*n/sr,(idx[-1]+1)*n/sr
def check(path,text):
 sr,x=wavfile.read(path);x=x.astype(np.float32)/32768;start,end=edges(x,sr)
 seg,_=model.transcribe(str(path),language='zh',beam_size=3,vad_filter=False,condition_on_previous_text=False,initial_prompt='以下是普通话听力材料。请用简体中文记录。')
 tr=''.join(s.text for s in seg);a,b=norm(text),norm(tr)
 dif=[(op,a[i:j],b[k:l]) for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if op!='equal']
 return dict(file=path.name,span=round(end-start,3),text=text,transcript=tr,differences=dif)
if __name__=='__main__':
 import sys
 if sys.argv[-1]=='panel':
  folder=p/'GPU首次验证';cases=json.loads((p/'首轮36条/题本.json').read_text(encoding='utf8'));pairs=[(folder/(k+'.wav'),t) for k,r,t in cases]
 else:
  folder=d;pairs=[(d/(r+'_'+kind+'.wav'),''.join(items)) for r in 'ABC' for kind in ('单次','完整题组')]
 results=[]
 for path,txt in pairs:
  if path.exists():results.append(check(path,txt))
 (folder/'逐条Whisper质检.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
 body=['<!doctype html><meta charset=utf-8><title>六等级与时长听审</title><style>body{max-width:850px;margin:30px auto;font:18px/1.65 system-ui}audio{width:100%}</style><h1>首次输出听审</h1>']
 for r in results:
  f=r['file'];body.append(f'<h2>{f}</h2><p>{html.escape(r["text"])}</p><audio controls preload="none" src="{f}"></audio><details><summary>机器转写与疑点</summary>{html.escape(str(r["differences"]))}</details><label>听审 <select data-k="{f}"><option>待评</option><option>完整自然</option><option>缺字、错读或截断</option><option>音色或音质异常</option><option>节奏或选项边界异常</option></select></label> <input data-k="{f}备注" placeholder="时间与具体问题">')
 body.append("""<button onclick="save()">导出反馈</button><script>function save(){let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(Object.fromEntries([...document.querySelectorAll('[data-k]')].map(e=>[e.dataset.k,e.value])),null,2)]));a.download='验收听审.json';a.click()}</script>""")
 (folder/'听审.html').write_text(''.join(body),encoding='utf8')

