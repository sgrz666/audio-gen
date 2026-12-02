"""Second-architecture check on a deliberately selected subset, not an accuracy test."""
import csv, hashlib, json, wave
from verify_speakers import ROOT, np, sherpa_onnx, resample_poly

def main():
    out=ROOT/'audit/speaker_verification'
    selected=json.loads((out/'review_selection.json').read_text(encoding='utf-8'))
    manifest={r['sample_id']:r for r in map(json.loads,(ROOT/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines())}
    model=ROOT/'models/speaker/eres2net_base.onnx'
    extractor=sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model),num_threads=2,provider='cpu'))
    vectors=[]
    for r in selected:
        meta=manifest[r['sample_id']]
        audio=out/'review_audio'/(r['sample_id']+'.wav')
        assert hashlib.sha256(audio.read_bytes()).hexdigest()==meta['computed_sha256']
        with wave.open(str(audio)) as w:
            sr=w.getframerate();assert sr==44100
            samples=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768
        a=max(0,float(meta.get('speech_start_in_clip_s') or 0));b=min(len(samples)/sr,float(meta.get('speech_end_in_clip_s') or len(samples)/sr))
        samples=resample_poly(samples[int(a*sr):int(b*sr)],160,441)
        stream=extractor.create_stream();stream.accept_waveform(sample_rate=16000,waveform=samples);stream.input_finished()
        v=np.asarray(extractor.compute(stream));v/=np.linalg.norm(v);vectors.append(v)
    X=np.stack(vectors)
    anchors=[i for i,r in enumerate(selected) if manifest[r['sample_id']]['speaker_assignment_status']=='user_confirmed']
    labels=[manifest[selected[i]['sample_id']]['global_speaker_id'] for i in anchors]
    scores=X@X[anchors].T
    results=[]
    for i,r in enumerate(selected):
        order=np.argsort(-scores[i]); best,second=order[:2]
        results.append({'sample_id':r['sample_id'],'selection_reason':r['selection_reason'],'campplus_nearest':r['nearest_anchor_label'],'eres2net_nearest':labels[best],'models_agree':r['nearest_anchor_label']==labels[best],'eres2net_similarity':float(scores[i,best]),'eres2net_margin':float(scores[i,best]-scores[i,second]),'is_anchor':i in anchors})
    with (out/'cross_model_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    nonanchors=[r for r in results if not r['is_anchor']]
    summary={'model':model.name,'model_sha256':hashlib.sha256(model.read_bytes()).hexdigest(),'selected_samples':len(results),'nonanchor_samples':len(nonanchors),'nonanchor_agreements':sum(r['models_agree'] for r in nonanchors),'nonanchor_disagreements':sum(not r['models_agree'] for r in nonanchors),'accuracy_measured':False,'note':'Targeted review subset; agreement is not correctness. Shared short anchors remain a limitation. Scores from different architectures are not calibrated against each other.'}
    (out/'cross_model_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary))

if __name__=='__main__':main()
