"""Select long, cross-exam reference candidates without promoting identity labels."""
import csv, hashlib, html, json, zipfile
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
S=R/'audit/speaker_verification'
O=R/'evaluation/long_reference_candidates'
O.mkdir(parents=True,exist_ok=True)
meta={r['sample_id']:r for r in map(json.loads,(R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines())}
with (S/'cluster_sensitivity.csv').open(encoding='utf-8-sig') as f: clusters=list(csv.DictReader(f))
profiles=json.loads((S/'cluster_profiles.json').read_text(encoding='utf-8'))
selected=[]; cards=[]
for p in profiles:
    center=np.load(S/'embeddings'/(p['center']+'.npz'))['embedding']
    candidates=[]
    for c in clusters:
        if c['distance_0.4']!=p['cluster']:continue
        m=meta[c['sample_id']]
        if m['checks'] or m['text_review_status']=='unreliable_placeholder':continue
        with np.load(S/'embeddings'/(m['sample_id']+'.npz')) as z:
            duration=float(z['duration']);score=float(z['embedding']@center)
        if 6<=duration<=15:candidates.append((score,m,duration))
    exams=set()
    for score,m,duration in sorted(candidates,key=lambda x:-x[0]):
        if m['exam_key'] in exams:continue
        exams.add(m['exam_key'])
        sid=m['sample_id']
        with zipfile.ZipFile(R/m['archive']) as z:
            names=[n for n in z.namelist() if n.endswith('/'+sid+'.wav')]
            assert len(names)==1
            raw=z.read(names[0])
        assert hashlib.sha256(raw).hexdigest()==m['computed_sha256']
        (O/(sid+'.wav')).write_bytes(raw)
        rec={'sample_id':sid,'candidate_cluster':p['cluster'],'original_role':m['global_speaker_id'],'exam':m['exam_key'],'speech_duration_s':duration,'similarity_to_cluster_representative':score,'text':m['text'],'audio_sha256':m['computed_sha256'],'identity_confirmed':False,'text_verified':False,'training_ready':False}
        selected.append(rec)
        cards.append(f'<h2>候选簇 {p["cluster"]} · {sid}</h2><audio controls preload="none" src="{sid}.wav"></audio><p>{html.escape(m["text"])}</p><p>有效语音 {duration:.2f} 秒；身份与文本待核验。</p>')
        if len(exams)==3:break
(O/'candidates.json').write_text(json.dumps(selected,ensure_ascii=False,indent=2),encoding='utf-8')
(O/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>较长参考候选</title><style>body{max-width:850px;margin:auto;font-family:sans-serif}audio{width:100%}</style><h1>每个主要簇三个跨卷参考候选</h1><p>机器选择；不是已确认身份。原始音频未变速、未降噪。不能仅凭同簇认定同人。</p>'+''.join(cards),encoding='utf-8')
with (S/'review_decisions.csv').open(encoding='utf-8-sig') as f: decisions=list(csv.DictReader(f))
status={'candidate_count':len(selected),'distinct_exams_by_cluster':{p['cluster']:len({r['exam'] for r in selected if r['candidate_cluster']==p['cluster']}) for p in profiles},'human_identity_entries':sum(bool(r['confirmed_speaker_id'].strip()) for r in decisions),'all_audio_hashes_verified':True}
(O/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
print(json.dumps(status))
