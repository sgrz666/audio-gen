"""Independent CAM++ screening; predictions are not identity ground truth."""
import csv, ctypes, hashlib, io, json, sys, time, wave, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.local_packages'))
if sys.platform == 'win32':
    ctypes.WinDLL(str(ROOT/'.local_packages/onnxruntime/capi/onnxruntime.dll'))
import numpy as np
import sherpa_onnx
from scipy.signal import resample_poly
from sklearn.cluster import AgglomerativeClustering

def main():
    out = ROOT / 'audit/speaker_verification'
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(s) for s in (ROOT/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    model = ROOT/'models/speaker/campplus.onnx'
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
    extractor = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=2, provider='cpu'))
    archives = {}
    vectors, lengths = [], []
    cache = out/'embeddings'
    cache.mkdir(exist_ok=True)
    started = time.time()
    for i, r in enumerate(rows):
        if len(sys.argv)>1 and i%int(sys.argv[2])!=int(sys.argv[1]):
            continue
        dest = cache/(r['sample_id']+'.npz')
        if dest.exists():
            with np.load(dest) as saved:
                if str(saved['model_hash']) != model_hash or str(saved['audio_hash']) != r['computed_sha256']:
                    raise ValueError('Stale embedding cache')
                v, duration = saved['embedding'], float(saved['duration'])
        else:
            archive = r['archive']
            if archive not in archives:
                z = zipfile.ZipFile(ROOT/archive)
                archives[archive] = (z, {Path(n).stem:n for n in z.namelist() if n.endswith('.wav')})
            z, names = archives[archive]
            raw = z.read(names[r['sample_id']])
            if hashlib.sha256(raw).hexdigest() != r['computed_sha256']:
                raise ValueError('Audio checksum mismatch')
            with wave.open(io.BytesIO(raw)) as wav:
                assert wav.getnchannels()==1 and wav.getsampwidth()==2
                sr = wav.getframerate()
                assert sr == 44100, 'Resampling ratio expects audited 44.1 kHz input'
                samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').astype(np.float32)/32768
            # Existing segmentation bounds only trim boundary silence; not independently verified VAD.
            start = max(0, float(r.get('speech_start_in_clip_s') or 0))
            end = min(len(samples)/sr, float(r.get('speech_end_in_clip_s') or len(samples)/sr))
            if end <= start:
                raise ValueError('Invalid speech bounds')
            samples = resample_poly(samples[int(start*sr):int(end*sr)], 160, 441)
            duration = len(samples)/16000
            stream = extractor.create_stream()
            stream.accept_waveform(sample_rate=16000, waveform=samples)
            stream.input_finished()
            if not extractor.is_ready(stream):
                raise ValueError('Insufficient audio: '+r['sample_id'])
            v = np.asarray(extractor.compute(stream), dtype=np.float32)
            v /= np.linalg.norm(v)
            np.savez(dest, embedding=v, duration=duration, model_hash=model_hash, audio_hash=r['computed_sha256'])
        vectors.append(v)
        lengths.append(duration)
        if (i+1)%100==0:
            print(f'{i+1}/{len(rows)} embeddings; {time.time()-started:.1f}s', flush=True)
    for z, _ in archives.values():
        z.close()
    if len(sys.argv)>1:
        print('Shard complete',flush=True)
        return
    X = np.stack(vectors)
    anchors = [i for i,r in enumerate(rows) if r['speaker_assignment_status']=='user_confirmed']
    labels = [rows[i]['global_speaker_id'] for i in anchors]
    scores = X @ X[anchors].T
    order = np.argsort(-scores, axis=1)
    records = []
    for i,r in enumerate(rows):
        best, second = order[i,:2]
        score, margin = float(scores[i,best]), float(scores[i,best]-scores[i,second])
        reasons = []
        if lengths[i]<2: reasons.append('short_audio')
        if score<0.60: reasons.append('weak_anchor_match')
        if margin<0.15: reasons.append('small_margin')
        if labels[best]!=r['global_speaker_id']: reasons.append('original_label_disagreement')
        records.append(dict(sample_id=r['sample_id'], exam_key=r['exam_key'], original_label=r['global_speaker_id'], nearest_anchor_label=labels[best], similarity=round(score,6), margin=round(margin,6), analyzed_duration_s=round(lengths[i],3), review_reasons=';'.join(reasons), screening_status='review' if reasons else 'provisional_match', training_ready=False))
    with (out/'anchor_matches.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    # Sensitivity analysis, no fixed speaker count. Only >=3s samples; exact duplicates excluded.
    seen=set(); selected=[]
    for i,r in enumerate(rows):
        if lengths[i]>=3 and r['computed_sha256'] not in seen:
            selected.append(i); seen.add(r['computed_sha256'])
    cluster_summary={}
    cluster_records=[{'sample_id':rows[i]['sample_id']} for i in selected]
    for threshold in (0.30,0.40,0.50):
        clusters=AgglomerativeClustering(n_clusters=None,metric='cosine',linkage='average',distance_threshold=threshold).fit_predict(X[selected])
        sizes=np.bincount(clusters)
        cluster_summary[str(threshold)]={'clusters':len(sizes),'clusters_at_least_10':int((sizes>=10).sum()),'largest_sizes':sorted(sizes.tolist(),reverse=True)[:20]}
        for rec,c in zip(cluster_records,clusters): rec['distance_'+str(threshold)]=int(c)
    with (out/'cluster_sensitivity.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(cluster_records[0]));w.writeheader();w.writerows(cluster_records)
    summary={'model':'3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx','model_sha256':model_hash,'runtime_version':sherpa_onnx.__version__,'samples':len(rows),'anchors':[rows[i]['sample_id'] for i in anchors],'anchor_labels':labels,'anchor_pairwise_cosine':(X[anchors]@X[anchors].T).tolist(),'provisional_matches':sum(r['screening_status']=='provisional_match' for r in records),'review':sum(r['screening_status']=='review' for r in records),'original_label_disagreements':sum('original_label_disagreement' in r['review_reasons'] for r in records),'cluster_samples':len(selected),'cluster_sensitivity':cluster_summary,'thresholds_calibrated':False,'identity_accuracy_measured':False,'limitations':['Anchors inherit prior metadata confirmation, not independently reverified.','Cosine scores are not probabilities. Thresholds are screening heuristics.','Clusters are not verified real speaker counts.','No overlap detection or within-clip speaker diarization performed.'],'elapsed_seconds':time.time()-started}
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__': main()
