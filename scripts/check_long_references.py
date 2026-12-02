"""Compare nine proposed references with two encoders; no identity adjudication."""
import csv,ctypes,hashlib,json,sys,wave
from pathlib import Path
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'.local_packages'))
if sys.platform=='win32':ctypes.WinDLL(str(R/'.local_packages/onnxruntime/capi/onnxruntime.dll'))
import numpy as np
import sherpa_onnx
from scipy.signal import resample_poly
O=R/'evaluation/long_reference_candidates'
S=R/'audit/speaker_verification'
refs=json.loads((O/'candidates.json').read_text(encoding='utf-8'))
meta={r['sample_id']:r for r in map(json.loads,(R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines())}
summary=json.loads((S/'summary.json').read_text(encoding='utf-8'))
ids=[r['sample_id'] for r in refs]+summary['anchors']
cam=np.stack([np.load(S/'embeddings'/(s+'.npz'))['embedding'] for s in ids])
model=R/'models/speaker/eres2net_base.onnx'
extractor=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model),num_threads=2,provider='cpu'))
vectors=[]
for sid in ids:
    p=O/(sid+'.wav')
    if not p.exists():p=S/'review_audio'/(sid+'.wav')
    m=meta[sid]
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m['computed_sha256']
    with wave.open(str(p)) as w:
        sr=w.getframerate();assert sr==44100 and w.getnchannels()==1 and w.getsampwidth()==2
        x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768
    a=max(0,float(m.get('speech_start_in_clip_s') or 0));b=min(len(x)/sr,float(m.get('speech_end_in_clip_s') or len(x)/sr))
    x=resample_poly(x[int(a*sr):int(b*sr)],160,441)
    stream=extractor.create_stream();stream.accept_waveform(sample_rate=16000,waveform=x);stream.input_finished()
    v=np.asarray(extractor.compute(stream));v/=np.linalg.norm(v);vectors.append(v)
    print('computed '+sid,flush=True)
eres=np.stack(vectors)
assert np.isfinite(cam).all() and np.isfinite(eres).all()
pairs=[]
for i in range(9):
    for j in range(i+1,9):
        pairs.append({'sample_a':ids[i],'sample_b':ids[j],'same_candidate_cluster':refs[i]['candidate_cluster']==refs[j]['candidate_cluster'],'campplus_cosine':float(cam[i]@cam[j]),'eres2net_cosine':float(eres[i]@eres[j])})
with (O/'pairwise_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
matches=[]
for i in range(9):
    rec={'sample_id':ids[i],'candidate_cluster':refs[i]['candidate_cluster']}
    for name,X in [('campplus',cam),('eres2net',eres)]:
        scores=X[i]@X[9:].T;k=int(np.argmax(scores))
        rec[name+'_nearest_anchor']=summary['anchor_labels'][k]
        rec[name+'_similarity']=float(scores[k])
    matches.append(rec)
stats={}
for name in ['campplus','eres2net']:
    key=name+'_cosine'
    within=[p[key] for p in pairs if p['same_candidate_cluster']]
    between=[p[key] for p in pairs if not p['same_candidate_cluster']]
    stats[name]={'within_min':min(within),'within_max':max(within),'between_min':min(between),'between_max':max(between),'observed_gap':min(within)-max(between)}
result={'candidates':9,'within_pairs':9,'between_pairs':27,'statistics':stats,'anchor_matches':matches,'anchor_assignment_agreements':sum(r['campplus_nearest_anchor']==r['eres2net_nearest_anchor'] for r in matches),'eres2net_model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'identity_confirmed':False,'limitations':['Selected for CAM++ similarity: separation is selection-biased.','Neither model provides identity ground truth.','Old anchors are short; reference text remains unverified.']}
(O/'dual_model_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 较长参考候选交叉检查（2026-11-12）','','九段候选已经双模型计算；以下是定向选样结果，不是准确率或独立测试。','','| 模型 | 同簇最小相似度 | 跨簇最大相似度 | 差值 |','|---|---:|---:|---:|']
for name,s in stats.items():lines.append(f'| {name} | {s["within_min"]:.4f} | {s["between_max"]:.4f} | {s["observed_gap"]:.4f} |')
lines+=['',f'与旧锚点的最近身份判断：两模型一致 {result["anchor_assignment_agreements"]}/9。','', '共检查 9 对同簇、27 对跨簇组合。候选按 CAM++ 相似度选取，因此其分离程度存在选择偏差；第二模型也不能替代身份真值。','', '后续先确认九段是否单人、同簇是否同人，并校对参考文本。确认之前可以用于标明“身份未确认”的开发冒烟实验，不能作为正式说话人相似度基准或训练身份标签。','', '[试听九段](index.html) · [逐对分数](pairwise_checks.csv) · [完整结果](dual_model_checks.json)']
(O/'交叉检查报告.md').write_text('\n'.join(lines),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False),flush=True)
