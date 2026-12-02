import hashlib,json,subprocess,time,wave,html
from pathlib import Path
p=Path(__file__).resolve().parent; host="root@gpu-host.example.invalid"; key=str(Path.home()/".ssh/autodl_hh2_rsa")
remote="/root/autodl-tmp/hh2/paper1130"
ssh=["ssh","-o","ConnectTimeout=45","-i",key,"-p","51616",host]
def check(cmd):
 for i in range(5):
  try:return subprocess.check_output(ssh+[cmd]).decode().strip()
  except subprocess.CalledProcessError:
   if i==4:raise
   time.sleep(3)
while check("test -s "+remote+"/SHA256SUMS && echo yes || true")!="yes":time.sleep(30)
dest=p/"首次生成";dest.mkdir(exist_ok=True)
for line in check("cd "+remote+" && sha256sum 首次生成/* run.log").splitlines():
 digest,rel=line.split(None,1);file=p/rel;tmp=file.with_suffix(".partial")
 subprocess.run(["scp","-q","-i",key,"-P","51616",host+":"+remote+"/"+rel,str(tmp)],check=True)
 with tmp.open("rb") as f:assert hashlib.file_digest(f,"sha256").hexdigest()==digest
 tmp.replace(file)
def read(path):return json.loads(path.read_text(encoding="utf8"))
rows=read(dest/"播放时间线.json"); events=read(dest/"双遍定位.json");tasks=read(p/"题本.json"); expected=read(p/"播放清单.json")
assert [(r['id'],r['role'],r['text']) for r in rows]==list(map(tuple,tasks)) and len(rows)==85
with wave.open(str(dest/"三级正题双遍.wav")) as wav,wave.open(str(dest/"三音色样卷.wav")) as orig:
 sr=wav.getframerate();assert sr==orig.getframerate() and len(events)==len(expected)==170
 lookup={r['id']:r for r in rows}
 for e,ex in zip(events,expected):
  assert all(e[k]==v for k,v in ex.items());r=lookup[e['key']];n=round(r['seconds']*sr)
  assert wav.tell()==round(e['start']*sr);orig.setpos(round(r['start']*sr));assert wav.readframes(n)==orig.readframes(n)
  gap=round(sr*e['pause']);assert wav.readframes(gap)==bytes(2*gap)
 assert wav.tell()==wav.getnframes();seconds=wav.tell()/sr
page=["<!doctype html><meta charset=utf-8><title>Tiny 三级首次输出听核</title><style>body{max-width:850px;margin:30px auto;font:17px/1.6 system-ui}header{position:sticky;top:0;background:white;padding:10px}audio{width:100%}section{border-top:1px solid #ccc;padding:10px}textarea{width:96%}</style><h1>三级 30 题首次输出听核</h1><header><audio id=a controls src='首次生成/三级正题双遍.wav'></audio><button id=exp>导出听核反馈</button></header>"]
for q in range(1,31):
 selected=[e for e in events if q in e['questions']];page.append(f"<section data-q='{q}'><h2>第 {q} 题</h2>")
 for rep in [1,2]:
  t=next(e['start'] for e in selected if e['repeat']==rep);page.append(f"<button onclick='a.currentTime={t};a.play()'>播放第{rep}遍</button>")
 for e in selected:
  if e['repeat']==1:page.append("<p>"+e['role']+"　"+html.escape(e['text'])+"</p>")
 page.append("<select><option>未听</option><option>可直接采用</option><option>需局部修复</option><option>需重新生成</option></select><textarea placeholder='请记下字词、杂音或衔接问题'></textarea></section>")
page.append("""<script>const key='tiny1130-review-v1';let r=JSON.parse(localStorage.getItem(key)||'{}');document.querySelectorAll('section').forEach(s=>{let q=s.dataset.q,v=s.querySelector('select'),n=s.querySelector('textarea');if(r[q]){v.value=r[q].result;n.value=r[q].note}s.oninput=()=>{r[q]={result:v.value,note:n.value};localStorage.setItem(key,JSON.stringify(r))}});exp.onclick=()=>{let b=document.createElement('a');b.href=URL.createObjectURL(new Blob([JSON.stringify({protocol:key,records:r},null,2)]));b.download='Tiny三级新卷首次听核.json';b.click()}</script>""")
(p/"三级新卷听核.html").write_text(''.join(page),encoding="utf8")
(p/"本地验收.json").write_text(json.dumps(dict(segments=len(rows),events=len(events),seconds=seconds,pcm_verified=True)),encoding="utf8")
while not (p/"情绪对照/七种情绪听辨.html").exists():time.sleep(2)
if not check("nvidia-smi --query-compute-apps=pid --format=csv,noheader"):check("sync && shutdown -h +1")
print(seconds,flush=True)

