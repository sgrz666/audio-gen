import json,hashlib,subprocess,time,wave,random
from pathlib import Path
d=Path(__file__).resolve().parent;key=str(Path.home()/".ssh/autodl_hh2_rsa");h="root@gpu-host.example.invalid";root="/root/autodl-tmp/hh2"
ssh=["ssh","-o","ConnectTimeout=10","-i",key,"-p","51616",h]
def rem(c):return subprocess.check_output(ssh+["cd "+root+" && "+c]).decode().strip()
while not rem("test -s tones7run.sha256 && echo ok || true"):time.sleep(15)
for line in rem("cat tones7run.sha256").splitlines():
 digest,name=line.split(None,1);f=d/Path(name).name
 subprocess.run(["scp","-q","-i",key,"-P","51616",h+":"+root+"/"+name,str(f)],check=True)
 assert hashlib.sha256(f.read_bytes()).hexdigest()==digest
rows=json.loads((d/"播放时间线.json").read_text(encoding='utf8'));assert len(rows)==21
random.Random(1130).shuffle(rows)
page=["<!doctype html><meta charset=utf-8><title>七种情绪听辨</title><style>body{max-width:800px;margin:25px auto;font:17px/1.8 system-ui}audio{vertical-align:middle}section{padding:12px;border-bottom:1px solid #bbb}</style><h1>三音色情绪听辨</h1><p>每条都是同一句话。先选听到的情绪，再评价语气是否适合考试。</p>"]
with wave.open(str(d/"三音色样卷.wav")) as src:
 sr=src.getframerate()
 for i,r in enumerate(rows,1):
  f=d/f'clip{i:02}.wav';src.setpos(round(sr*r['start']))
  with wave.open(str(f),'wb') as dst:dst.setparams(src.getparams());dst.writeframes(src.readframes(round(sr*r['seconds'])))
  page.append(f"<section>样音 {i} · 音色 {r['role']} <audio controls preload='none' src='{f.name}'></audio><br><select>"+''.join('<option>'+s+'</option>' for s in ['未评价','中性','高兴','悲伤','愤怒','惊讶','恐惧','厌恶','无法辨认'])+"</select> <select><option>未评价</option><option>自然可用</option><option>太平淡</option><option>过于夸张</option><option>声音失真</option></select></section>")
(d/'解盲.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf8')
page.append("""<button id=b>导出反馈</button><script>const k='tone1130',ss=[...document.querySelectorAll('section')],r=JSON.parse(localStorage.getItem(k)||'{}');ss.forEach((s,i)=>{let x=s.querySelectorAll('select');if(r[i+1])x.forEach((v,j)=>v.value=r[i+1][j]);s.onchange=()=>{r[i+1]=[...x].map(v=>v.value);localStorage.setItem(k,JSON.stringify(r))}});b.onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(r)]));a.download='七种情绪听辨反馈.json';a.click()}</script>""")
(d/"七种情绪听辨.html").write_text(''.join(page),encoding='utf8')
while not (d.parent/"本地验收.json").exists():time.sleep(5)
if not rem("nvidia-smi --query-compute-apps=pid --format=csv,noheader"):rem("sync && shutdown -h +1")
