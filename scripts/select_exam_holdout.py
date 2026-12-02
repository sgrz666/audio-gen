from pathlib import Path
import json,csv,hashlib
from difflib import SequenceMatcher
p=Path('audit/training_readiness')
rows=[json.loads(line) for line in (p/'candidate_manifest.jsonl').read_text(encoding='utf8').splitlines()]
past=[json.loads(line) for line in Path('audit/experimental_adaptation_native/manifest.jsonl').read_text(encoding='utf8').splitlines()]
norm=lambda t: ''.join(c for c in t.lower() if c.isalnum())
known={norm(r['text']) for r in past}
pastid={r['sample_id'] for r in past}; pastwav={r['original_sha256'] for r in past}
known.update(norm(r['text_original_unverified']) for r in rows if r['draft_split']!='test')
known.discard('')
def novel(t):
 for s in known:
  if min(len(t),len(s))/max(len(t),len(s))<.8:continue
  if SequenceMatcher(None,t,s,autojunk=False).ratio()>=.90:return False
 return True
selected=[]
for level in range(1,7):
 options=[]
 for r in rows:
  t=norm(r['text_original_unverified'])
  if r['level']!=level or r['draft_split']!='test' or r['sample_id'] in pastid or r['original_audio_sha256'] in pastwav:continue
  if r['technical_flags'] or r['timing_flags'] or any('cross_split' in b for b in r['blockers']):continue
  if len(t)<6 or t in known or r['asr_status']!='normalized_match_unverified':continue
  options.append(r)
 options.sort(key=lambda r:(len(norm(r['text_original_unverified'])),r['sample_id']))
 for subset in (options[:max(1,len(options)//2)],options[len(options)//2:]):
  for r in sorted(subset,key=lambda x:hashlib.sha256(('sample-exam-probe-v1|'+x['sample_id']).encode()).digest()):
   t=norm(r['text_original_unverified'])
   if t in known or not novel(t):continue
   selected.append([level,r['exam_key'],r['sample_id'],r['original_audio_sha256'],r['text_original_unverified'],len(t)])
   known.add(t);break
d=Path('research/public_hsk/整卷留出验收');d.mkdir(exist_ok=True)
with (d/'六等级待测文本.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['等级','试卷','片段','原音SHA256','待核原稿','规范化字符数']);w.writerows(selected)
print([(r[0],r[2],r[-1]) for r in selected])
