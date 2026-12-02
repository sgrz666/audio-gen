import json,statistics,collections
from pathlib import Path
root=Path('/root/autodl-tmp/hh2/evaluation/monday/moss_realtime_stream_repeat_audit');rows=[json.loads(x) for x in (root/'stream_attempts.jsonl').read_text().splitlines()];groups=collections.defaultdict(list)
for r in rows:groups[r['phase']].append(r)
result={}
for phase,group in groups.items():
 if 'repeat_pass' not in phase:continue
 first=[r['first_pcm_seconds'] for r in group if r['runtime_status']=='generated'];rtf=[r['generation_seconds']/r['duration_s'] for r in group if r['runtime_status']=='generated']
 result[phase]={'n':len(group),'complete_36':len(group)==36,'first_pcm_median':statistics.median(first),'first_pcm_max':max(first),'rtf_median':statistics.median(rtf),'rtf_max':max(rtf),'rtf_above_1':sum(x>1 for x in rtf),'outliers_over_1sec_first_pcm':[{'case_id':r['case_id'],'seed':r['seed'],'first_pcm_seconds':r['first_pcm_seconds']} for r in group if r.get('first_pcm_seconds',0)>1]}
(root/'repeat_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
