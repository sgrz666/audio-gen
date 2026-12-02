"""Build a compact review set from completed machine screening, without adjudication."""
import csv, html, json, random, zipfile
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'audit/speaker_verification'

def main():
    rows=[json.loads(s) for s in (ROOT/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    lookup={r['sample_id']:r for r in rows}
    with (OUT/'anchor_matches.csv').open(encoding='utf-8-sig') as f: matches=list(csv.DictReader(f))
    match={r['sample_id']:r for r in matches}
    with (OUT/'cluster_sensitivity.csv').open(encoding='utf-8-sig') as f: clustering=list(csv.DictReader(f))
    groups=defaultdict(list)
    for r in clustering: groups[r['distance_0.4']].append(r['sample_id'])
    selected=defaultdict(list)
    profiles=[]
    for c,ids in sorted(groups.items(),key=lambda p:-len(p[1])):
        X=np.stack([np.load(OUT/'embeddings'/(s+'.npz'))['embedding'] for s in ids])
        centroid=X.mean(axis=0); centroid/=np.linalg.norm(centroid)
        ranking=np.argsort(-(X@centroid))
        center=ids[ranking[0]]
        alternate=next((ids[j] for j in ranking if lookup[ids[j]]['exam_key']!=lookup[center]['exam_key']),None)
        profiles.append({'cluster':c,'samples':len(ids),'original_labels':dict(Counter(lookup[s]['global_speaker_id'] for s in ids)),'exams':dict(Counter(lookup[s]['exam_key'] for s in ids)),'center':center,'other_exam_representative':alternate,'mean_cosine_to_centroid':float((X@centroid).mean())})
        if len(profiles)<=12:
            selected[center].append('major_cluster_'+c+'_center')
            if alternate: selected[alternate].append('major_cluster_'+c+'_other_exam')
    strict_groups=defaultdict(list)
    for r in clustering: strict_groups[r['distance_0.3']].append(r['sample_id'])
    for c,ids in strict_groups.items():
        if len(ids)<10: continue
        X=np.stack([np.load(OUT/'embeddings'/(s+'.npz'))['embedding'] for s in ids])
        centroid=X.mean(axis=0);centroid/=np.linalg.norm(centroid)
        selected[ids[int(np.argmax(X@centroid))]].append('strict_cluster_'+c+'_center')
    for r in rows:
        if r['speaker_assignment_status']=='user_confirmed': selected[r['sample_id']].append('existing_anchor')
    disagreements=[r for r in matches if 'original_label_disagreement' in r['review_reasons'] and float(r['analyzed_duration_s'])>=3]
    for r in sorted(disagreements,key=lambda r:-float(r['margin']))[:20]: selected[r['sample_id']].append('strong_label_disagreement')
    weak=[r for r in matches if 'weak_anchor_match' in r['review_reasons'] and float(r['analyzed_duration_s'])>=3]
    for r in sorted(weak,key=lambda r:float(r['similarity']))[:12]: selected[r['sample_id']].append('weak_anchor_match')
    passed=[r for r in matches if r['screening_status']=='provisional_match']
    for r in random.Random(20261111).sample(passed,min(12,len(passed))): selected[r['sample_id']].append('random_provisional_audit')
    audio=OUT/'review_audio';audio.mkdir(exist_ok=True)
    archives={}; records=[]; cards=[]
    for sid,reasons in selected.items():
        r=lookup[sid]
        if r['archive'] not in archives:
            z=zipfile.ZipFile(ROOT/r['archive']);archives[r['archive']]=(z,{Path(n).stem:n for n in z.namelist() if n.endswith('.wav')})
        z,names=archives[r['archive']]
        dest=audio/(sid+'.wav');dest.write_bytes(z.read(names[sid]))
        rec={'sample_id':sid,'selection_reason':';'.join(reasons),'original_label':r['global_speaker_id'],'nearest_anchor_label':match[sid]['nearest_anchor_label'],'similarity':match[sid]['similarity'],'margin':match[sid]['margin'],'confirmed_speaker_id':'','single_speaker_confirmed':'','reviewer':'','notes':''}
        records.append(rec)
        cards.append('<article><h3>'+html.escape(sid)+'</h3><p>'+html.escape('; '.join(reasons))+'</p><audio controls preload="none" src="review_audio/'+sid+'.wav"></audio><p>'+html.escape(r['text'])+'</p><details><summary>机器结果（听后再展开）</summary><pre>'+html.escape(json.dumps(rec,ensure_ascii=False,indent=2))+'</pre></details></article>')
    for z,_ in archives.values():z.close()
    review=OUT/'review_decisions.csv'
    # Never overwrite human decisions on a rerun.
    if review.exists():
        with review.open(encoding='utf-8-sig') as f: existing=list(csv.DictReader(f))
        previous_ids={r['sample_id'] for r in existing}
        with review.open('a',encoding='utf-8',newline='') as f:
            csv.DictWriter(f,fieldnames=list(records[0])).writerows(r for r in records if r['sample_id'] not in previous_ids)
    else:
        with review.open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    (OUT/'cluster_profiles.json').write_text(json.dumps(profiles,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'review_selection.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>声纹复核</title><style>body{max-width:900px;margin:auto;font-family:sans-serif}article{border-top:1px solid #ccc;padding:12px}audio{width:100%}</style><h1>声纹筛查代表样本</h1><p>先听声音，再展开机器结果；正式结论填写 review_decisions.csv。未填写即未确认。此样本是定向复核，不可直接计算全库准确率。</p>'+''.join(cards),encoding='utf-8')
    print(json.dumps({'review_samples':len(records),'cluster_profiles':len(profiles),'selection_reason_counts':dict(Counter(reason for reasons in selected.values() for reason in reasons))},ensure_ascii=False))

if __name__=='__main__': main()
