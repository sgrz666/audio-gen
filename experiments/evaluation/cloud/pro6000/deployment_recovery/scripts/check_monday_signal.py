"""Signal diagnostics only: never infer pronunciation or perceived quality."""
import hashlib,json,math,wave,datetime,argparse
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--run-dir',default='evaluation/monday/voxcpm2');args=parser.parse_args()
O=(R/args.run_dir).resolve();assert O.is_relative_to(R)
rows=[json.loads(x) for x in (O/'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
results=[]
for r in rows:
    if r['runtime_status']!='generated':continue
    p=O/r['audio'];assert hashlib.sha256(p.read_bytes()).hexdigest()==r['audio_sha256']
    with wave.open(str(p)) as w:
        assert w.getsampwidth()==2 and w.getnchannels()==1
        sr=w.getframerate();pcm=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2')
    x=pcm.astype(np.float64)/32768.0
    rms=float(np.sqrt(np.mean(x*x)))
    results.append({'case_id':r['case_id'],'seed':r['seed'],'audio':r['audio'],
        'sample_rate':sr,'samples':len(x),'rms_dbfs':20*math.log10(rms) if rms else None,
        'peak_absolute_pcm':float(np.abs(x).max()),'dc_offset':float(x.mean()),
        'full_scale_sample_count':int(np.count_nonzero((pcm==32767)|(pcm==-32768))),
        'pre_encoding_peak_absolute':r['peak_absolute'],
        'pre_encoding_peak_exceeds_pcm_range':r['peak_absolute']>1.0,
        'all_zero':not bool(np.any(pcm))})
out={'snapshot_at':datetime.datetime.now().astimezone().isoformat(),
     'scope':'PCM waveform checks; full-scale samples alone do not prove audible clipping. No speech, pronunciation, identity or naturalness verdict.',
     'checked':len(results),'all_zero_files':sum(x['all_zero'] for x in results),
     'files_with_full_scale_samples':sum(x['full_scale_sample_count']>0 for x in results),
     'files_exceeding_pcm_range_before_encoding':sum(x['pre_encoding_peak_exceeds_pcm_range'] for x in results),
     'files':results}
(O/'signal_checks.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='files'},ensure_ascii=False))
