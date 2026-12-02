import json,statistics,math
from pathlib import Path
root=Path('/root/autodl-tmp/hh2/evaluation/monday');result={}
def pct(values,p):
 a=sorted(values);z=(len(a)-1)*p;i=int(z);return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(z-i)
for path in sorted(root.glob('*/stream_attempts.jsonl')):
 rows=[json.loads(x) for x in path.read_text().splitlines()];warm=[x for x in rows if x.get('phase')=='warm_measurement' and x.get('runtime_status')=='generated']
 if not warm:continue
 summary={'warm_generated':len(warm),'warm_failed':sum(x.get('phase')=='warm_measurement' and x.get('runtime_status')=='failed' for x in rows),'complete_36':len(warm)==36,'boundary':'in-process CPU PCM; excludes network/playback; diagnostic, not production SLA'}
 for key in ['first_pcm_seconds','first_100ms_pcm_seconds']:
  values=[x[key] for x in warm if x.get(key) is not None]
  if values:summary[key]={'median':statistics.median(values),'p95_linear':pct(values,.95),'max':max(values)}
 rtf=[x['generation_seconds']/x['duration_s'] for x in warm];summary['rtf']={'median':statistics.median(rtf),'p95_linear':pct(rtf,.95),'max':max(rtf),'above_1':sum(x>1 for x in rtf)}
 summary['peak_allocated_GiB']=max(x['peak_cuda_bytes'] for x in warm)/1024**3
 result[path.parent.name]=summary
(root/'stream_runtime_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
