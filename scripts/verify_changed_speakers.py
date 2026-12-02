"""Second-encoder verification of changed assignments, without identity promotion."""
import csv,ctypes,hashlib,io,json,re,sys,wave,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'.local_packages'))
if sys.platform=='win32':ctypes.WinDLL(str(R/'.local_packages/onnxruntime/capi/onnxruntime.dll'))
import numpy as np
import sherpa_onnx
from scipy.signal import resample_poly
O=R/'audit/multireference';C=O/'eres2net_cache';C.mkdir(exist_ok=True)
meta={r['sample_id']:r for r in map(json.loads,(R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines())}
with (O/'matches.csv').open(encoding='utf-8-sig') as f: changed=[r for r in csv.DictReader(f) if r['candidate_role']!=r['old_anchor_role']]
refs=json.loads((O/'references.json').read_text(encoding='utf-8'))
old=json.loads((R/'audit/speaker_verification/summary.json').read_text(encoding='utf-8'))
ids=list(dict.fromkeys([r['sample_id'] for r in refs]+old['anchors']+[r['sample_id'] for r in changed]))
model=R/'models/speaker/eres2net_base.onnx';mh=hashlib.sha256(model.read_bytes()).hexdigest()
extractor=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model),num_threads=2,provider='cpu'))
vectors={};archives={}
for k,sid in enumerate(ids):
    m=meta[sid];key=hashlib.sha256(json.dumps([mh,m['computed_sha256'],m.get('speech_start_in_clip_s'),m.get('speech_end_in_clip_s'),'resample_poly_160_441_v1']).encode()).hexdigest();cache=C/(key+'.npy')
    if cache.exists():v=np.load(cache)
    else:
        if m['archive'] not in archives:
            z=zipfile.ZipFile(R/m['archive']);archives[m['archive']]=(z,{Path(n).stem:n for n in z.namelist() if n.endswith('.wav')})
        z,names=archives[m['archive']];raw=z.read(names[sid]);assert hashlib.sha256(raw).hexdigest()==m['computed_sha256']
        with wave.open(io.BytesIO(raw)) as w:
            sr=w.getframerate();assert sr==44100 and w.getnchannels()==1 and w.getsampwidth()==2
            x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768
        a=max(0,float(m.get('speech_start_in_clip_s') or 0));b=min(len(x)/sr,float(m.get('speech_end_in_clip_s') or len(x)/sr))
        x=resample_poly(x[int(a*sr):int(b*sr)],160,441)
        st=extractor.create_stream();st.accept_waveform(sample_rate=16000,waveform=x);st.input_finished()
        v=np.asarray(extractor.compute(st));v/=np.linalg.norm(v);assert np.isfinite(v).all();np.save(cache,v)
    vectors[sid]=v
    if (k+1)%25==0:print(f'{k+1}/{len(ids)}',flush=True)
for z,_ in archives.values():z.close()
def norm(t):return re.sub(r'[^\w]','',t).lower()
roles={'1':'MALE','0':'FEMALE','2':'NARRATOR'}
results=[]
for r in changed:
    sid=r['sample_id'];v=vectors[sid];scores=[]
    for cluster in roles:
        eligible=[q['sample_id'] for q in refs if q['candidate_cluster']==cluster and norm(meta[q['sample_id']]['text'])!=norm(meta[sid]['text']) and meta[q['sample_id']]['computed_sha256']!=meta[sid]['computed_sha256']]
        assert eligible
        proto=np.mean([vectors[s] for s in eligible],axis=0);proto/=np.linalg.norm(proto);scores.append(float(v@proto))
    order=np.argsort(-np.array(scores));label=list(roles.values())[order[0]]
    oldscores=[float(v@vectors[s]) for s in old['anchors']];oldlabel=old['anchor_labels'][int(np.argmax(oldscores))]
    agree=label==r['candidate_role']
    results.append({'sample_id':sid,'cam_old':r['old_anchor_role'],'cam_multi':r['candidate_role'],'eres_old':oldlabel,'eres_multi':label,'multi_models_agree':agree,'eres_multi_cosine':scores[order[0]],'eres_multi_margin':scores[order[0]]-scores[order[1]],'priority':'model_disagreement' if not agree else 'changed_but_models_agree','identity_confirmed':False,'training_ready':False})
results.sort(key=lambda r:(r['multi_models_agree'],r['eres_multi_margin']))
with (O/'changed_cross_model.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
summary={'changed_samples':len(results),'multi_reference_agreements':sum(r['multi_models_agree'] for r in results),'multi_reference_disagreements':sum(not r['multi_models_agree'] for r in results),'eres_also_changes':sum(r['eres_old']!=r['eres_multi'] for r in results),'model_sha256':mh,'accuracy_measured':False}
(O/'changed_cross_model_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
lines=['# 归属变化项双模型核验（2026-11-12）','','对全部 270 条变化项实际运行 ERes2Net，并分别采用旧锚点与新多段参考。两模型共用未经人工确认的参考，所以一致不等于正确。','','```json',json.dumps(summary,indent=2),'```','','changed_cross_model.csv 已优先排列模型分歧项，再按 ERes2Net 第一、第二候选差值由小到大排序。分数不是身份概率，阈值尚未校准。','','后续先审核 model_disagreement 项；一致变化项仍须按时长、试卷和角色抽查，不能自动改成真值。原标签未覆盖，training_ready 均为 false。']
(O/'变化项核验报告.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(summary),flush=True)
