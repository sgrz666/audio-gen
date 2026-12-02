import json,hashlib,datetime
from pathlib import Path
D=Path('research/experimental_adaptation_20261113');O=D/'evaluation';O.mkdir(exist_ok=True)
assert not (O/'protocol.json').exists()
source=Path('evaluation/cloud/pro6000/evaluation/expanded_20261113/cases.jsonl');dev={r['case_id']:r for r in map(json.loads,source.read_text(encoding='utf8').splitlines())};chosen=['D002','D022','D044','D047','D048','D051','D052','D056','D058','D060'];counts={}
for c in ['0','1','2']:
 rows=[{'case_id':r['sample_id'],'text':r['text'],'category':'held_out_exam_test','source_sample_id':r['sample_id']} for r in map(json.loads,(D/f'cluster_{c}_test.jsonl').read_text(encoding='utf8').splitlines())]
 rows += [dict(dev[k],category='previously_exposed_diagnostic') for k in chosen]
 out=O/f'cluster_{c}_cases.jsonl';out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8');counts[c]={'cases':len(rows),'sha256':hashlib.sha256(out.read_bytes()).hexdigest()}
p={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'clusters':counts,'seeds':[17,29,43],'states':['base','adapted'],'reference':'fixed training-only reference in adaptation protocol; native source for Ming/Qwen/Audio8, official16k encoder input for Vox','test_selection':'held-out test never used for checkpoint selection','diagnostics':'Previously exposed cases reported separately; not unseen generalization','inference':'Identical native decoding options before/after; raw unsplit text; no postprocessing. Runtime during shared GPU activity is not isolated latency benchmark. Separate isolated timing follows.','human_quality':'unreviewed; ASR and speaker similarity are proxy measurements, not final acceptance','trained_models':'eligible models only; retain failed and untrained baselines'}
(O/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf8');(O/'protocol.sha256').write_text(hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest());print(counts)
