"""Read-only ZIP/PCM audit. Run from project root: python scripts/audit_data.py."""
import pathlib,zipfile,json,hashlib,io,wave,collections
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
out=ROOT/'audit';out.mkdir(exist_ok=True)
rows=[];archives=[];groups=collections.defaultdict(list)
for p in sorted((ROOT/'data').rglob('*.zip')):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 with zipfile.ZipFile(p) as z:
  bad=z.testzip()
  archives.append(dict(path=str(p.relative_to(ROOT)),sha256=h.hexdigest(),crc_bad_member=bad))
  for name in z.namelist():
   if not name.endswith('/metadata/samples.jsonl'):continue
   prefix=name.rsplit('/metadata/',1)[0]+'/'
   for line in z.read(name).decode('utf-8-sig').splitlines():
    m=json.loads(line);r=dict(m);r['archive']=str(p.relative_to(ROOT));r['checks']=[]
    try:
     b=z.read(prefix+m['audio_path']);digest=hashlib.sha256(b).hexdigest();r['computed_sha256']=digest
     if digest!=m.get('audio_sha256'):r['checks'].append('sha256_mismatch')
     t=z.read(prefix+m['text_path']).decode('utf-8-sig').strip()
     if t!=m['text'].strip():r['checks'].append('text_mismatch')
     with wave.open(io.BytesIO(b)) as w:
      rate,ch,width,n=w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getnframes();pcm=w.readframes(n)
     r['decoded_duration_s']=n/rate
     if len(pcm)!=n*ch*width:r['checks'].append('truncated_pcm')
     if (rate,ch,width*8)!=(m['sample_rate_hz'],m['channels'],m['sample_width_bits']):r['checks'].append('header_mismatch')
     if abs(n/rate-m['duration_s'])>1/rate:r['checks'].append('duration_mismatch')
     if width==2:
      a=np.frombuffer(pcm,dtype='<i2').astype(np.int32)
      r['peak_absolute']=int(np.max(np.abs(a))) if len(a) else 0
      r['full_scale_fraction']=float(np.mean((a==-32768)|(a==32767))) if len(a) else None
      if not len(a) or not np.any(a):r['checks'].append('empty_or_all_zero')
     groups[digest].append(m['sample_id'])
    except Exception as e:r['checks'].append(type(e).__name__+': '+str(e))
    r['training_ready']=False
    r['release_blockers']=['text_not_independently_verified','speaker_identity_not_independently_verified','split_not_frozen']
    rows.append(r)
 print(p.name,len(rows),flush=True)
with (out/'manifest.jsonl').open('w',encoding='utf-8') as f:
 for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
summary=dict(archives=archives,samples=len(rows),technical_issue_samples=sum(bool(r['checks']) for r in rows),issues=dict(collections.Counter(x for r in rows for x in r['checks'])),decoded_hours=sum(r.get('decoded_duration_s',0) for r in rows)/3600,exact_duplicate_groups=[v for v in groups.values() if len(v)>1],training_ready=0,limitations=['No listening or phonetic verification','Exact hashes do not detect near duplicates','No speaker identity confirmation'])
(out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['archives','exact_duplicate_groups']},ensure_ascii=False),flush=True)
