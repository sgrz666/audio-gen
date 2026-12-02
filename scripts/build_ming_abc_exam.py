"""Build a paired three-voice exam and verify every repeated position after editing one turn."""
from pathlib import Path
import hashlib,html,json,sys,wave
from math import gcd
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
from app.exam_pipeline import parse_manuscript,make_plan,compose,file_hash
P=R/'app/examples/ming_abc'
previous=R/'research/public_hsk/整段留出验证'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,data):p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def fresh(name):
 p=P/(name+'.wav');r=read(p.with_suffix('.json'));assert file_hash(p)==r['sha256']
 return r['text'],(p,r['role'],r['cache_limit'])
bank=dict(fresh(n) for n in ['提示','改句','C长段'])
for label,role,text in read(previous/'题本.json'):
 if label.startswith('对话'):bank[text]=(previous/(label+'.wav'),role,512)
prompt=read((P/'提示.json'))['text'];short=read(P/'改句.json')['text'];long=read(P/'C长段.json')['text']
dialog=[text for label,_,text in read(previous/'题本.json') if label.startswith('对话')]
template={'name':'提示一次，每题两遍','section_order':['听力'],'sections':{'听力':{'question_repeats':2,'turn_gap_ms':400,'repeat_gap_ms':2000,'question_gap_ms':3000,'prompt_gap_ms':1000}}}
voices={'男':'A','女':'B','旁白':'C'}
model={'name':'Ming-3.0-tts-0.5b','revision':'project-local-ABC','adapter_sha256':{r:file_hash(R/f'research/public_hsk/首尾缺字修复/{r}_best.pt') for r in 'ABC'}}
def render(label,last):
 turns=[prompt,*dialog[:2],last,long];loc=['听力/prompt','听力/1/1','听力/1/2','听力/1/3','听力/2/1']
 manuscript=f'部分：听力\n提示：{prompt}\n题号：1\n男：{turns[1]}\n女：{turns[2]}\n男：{last}\n题号：2\n旁白：{long}'
 controls={k:{'seed':17,'MAX_CACHE_LEN':bank[t][2],'prompt_terminal_punctuation':True} for k,t in zip(loc,turns)}
 plan=make_plan(parse_manuscript(manuscript),template,voices,model,controls)
 index={};cache=P/'48k';cache.mkdir(exist_ok=True)
 for seg in plan['segments']:
  req=seg['request'];src,role,_=bank[req['text']];assert role==req['voice']
  h=file_hash(src);dest=cache/(h+'.wav')
  if not dest.exists():
   fs,x=wavfile.read(src);assert x.dtype==np.int16 and x.ndim==1
   g=gcd(fs,48000);y=resample_poly(x.astype(float),48000//g,fs//g)
   wavfile.write(dest,48000,np.clip(np.rint(y),-32768,32767).astype('<i2'))
  index[seg['key']]={'path':str(dest),'sha256':file_hash(dest),'source_sha256':h,'source':str(src.relative_to(R)),'request':req}
 save(P/(label+'计划.json'),plan)
 (P/(label+'文稿.txt')).write_text(manuscript,encoding='utf8')
 return compose(plan,index,P/(label+'.wav'))
orig=render('原卷',dialog[-1]);edit=render('改后卷',short)
def pcm(r):
 with wave.open(r['output']) as w:
  chunks={}
  for e in r['timeline']:
   key=(e.get('location',e.get('reason')),e.get('play'),e['start_frame'])
   w.setpos(e['start_frame']);chunks[key]=hashlib.sha256(w.readframes(e['frames'])).hexdigest()
 return list(chunks.values())
changes=[];a=pcm(orig);b=pcm(edit);assert len(a)==len(b)
for i,(x,y) in enumerate(zip(orig['timeline'],edit['timeline'])):
 assert (x['type'],x.get('location'),x.get('play'))==(y['type'],y.get('location'),y.get('play'))
 different=a[i]!=b[i];expected=x.get('location')=='听力/1/3';assert different==expected
 if different:changes.append([x['location'],x['play']])
assert len(changes)==2
save(P/'局部替换核验.json',{'changed':changes,'audio_positions':sum(e['type']=='audio' for e in orig['timeline']),'segments':len(orig['audio_sources']),'before_seconds':orig['duration_seconds'],'after_seconds':edit['duration_seconds'],'all_other_pcm_equal':True})
save(P/'模板.json',template)
(P/'样卷.html').write_text(f"""<!doctype html><html lang=zh><meta charset=utf-8><title>三音色听力样卷</title><style>body{{max-width:800px;margin:40px auto;padding:16px;font:18px/1.7 system-ui;color:#243d46}}audio{{width:100%}}details{{margin:14px 0}}</style><h1>问路对话与校园参观通知</h1><p>两道题各播放两遍，开头提示播放一次。音色 C 播报提示与通知，A 和 B 分别承担对话中的两个角色。</p><h2>样卷</h2><audio controls src="原卷.wav"></audio><ol><li>怎么从车站走到书店？</li><li>校园参观改到什么时候、在哪里集合？</li></ol><details><summary>参考答案</summary>从南门出去，过邮局，在第二个路口右转。校园参观改在星期六上午，九点以前到学校南门集合。</details><h2>修改第一题最后一句</h2><p>{html.escape(short)}两遍播放都使用新录音。</p><audio controls src="改后卷.wav"></audio><details><summary>查看修改前的文稿</summary><pre style="white-space:pre-wrap">{html.escape((P/'原卷文稿.txt').read_text(encoding='utf8'))}</pre></details><a href="局部替换核验.json">逐位置校验结果</a> · <a href="改后卷.wav" download>下载修改后的样卷</a></html>""",encoding='utf8')
page=P/'样卷.html'
fields={'A、B、C 的区分度':['清楚','有两个角色容易混淆','无法分辨'],'对话轮次衔接':['自然','间隔偏短','间隔偏长','音量跳变'],'C 的末句':['完整自然','内容完整但有杂音','尾音变弱或截断','其他'],'两遍播放和题间留白':['合适','偏短','偏长'],'第一题的新末句':['完整自然','读音异常','与前一句不衔接','其他']}
form='<section><h2>整卷听审</h2>'+''.join('<p><label>'+k+' <select data-key="'+k+'"><option>待评</option>'+''.join('<option>'+v+'</option>' for v in options)+'</select></label></p>' for k,options in fields.items())+'<p><textarea data-key="备注" placeholder="可记录题号、时间和具体听感"></textarea></p><button onclick="feedback()">导出评价</button></section>'
form+='''<script>function feedback(){let data=Object.fromEntries([...document.querySelectorAll('[data-key]')].map(e=>[e.dataset.key,e.value]));let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='三音色样卷听审.json';a.click()}</script>'''
page.write_text(page.read_text(encoding='utf8').replace('</html>',form+'</html>'),encoding='utf8')
print(changes,orig['duration_seconds'],edit['duration_seconds'])
