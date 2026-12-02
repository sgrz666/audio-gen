"""Exploratory multi-reference matching, with text diversity and explicit exclusions."""
import csv,hashlib,json,re,zipfile
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1];S=R/'audit/speaker_verification';O=R/'audit/multireference'
O.mkdir(exist_ok=True)
rows=[json.loads(s) for s in (R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
ids={r['sample_id']:i for i,r in enumerate(rows)}
def norm(t):return re.sub(r'[^\w]','',t).lower()
X=[];dur=[]
for i,r in enumerate(rows):
    with np.load(S/'embeddings'/(r['sample_id']+'.npz')) as z:X.append(z['embedding']);dur.append(float(z['duration']))
    if (i+1)%1000==0:print('loaded',i+1,flush=True)
X=np.stack(X)
with (S/'cluster_sensitivity.csv').open(encoding='utf-8-sig') as f: clusters={r['sample_id']:r['distance_0.4'] for r in csv.DictReader(f)}
profiles=json.loads((S/'cluster_profiles.json').read_text(encoding='utf-8'))
refs=[];groups=[]
for p in profiles:
    ranked=np.argsort(-(X@X[ids[p['center']]]));chosen=[];texts=set();exams=set()
    for i in ranked:
        r=rows[i];t=norm(r['text'])
        if clusters.get(r['sample_id'])!=p['cluster'] or not 6<=dur[i]<=15:continue
        if r['sample_id']=='HSK4-4_Q40_U04' or r['checks'] or r['text_review_status']=='unreliable_placeholder':continue
        if t in texts or r['exam_key'] in exams:continue
        chosen.append(int(i));texts.add(t);exams.add(r['exam_key'])
        if len(chosen)==3:break
    assert len(chosen)==3
    groups.append((p['cluster'],chosen))
    for i in chosen:
        r=rows[i]
        with zipfile.ZipFile(R/r['archive']) as z:
            names=[n for n in z.namelist() if n.endswith('/'+r['sample_id']+'.wav')];assert len(names)==1
            raw=z.read(names[0]);assert hashlib.sha256(raw).hexdigest()==r['computed_sha256']
        (O/(r['sample_id']+'.wav')).write_bytes(raw)
        refs.append({'sample_id':r['sample_id'],'candidate_cluster':p['cluster'],'text':r['text'],'duration':dur[i],'identity_confirmed':False})
with (S/'anchor_matches.csv').open(encoding='utf-8-sig') as f: old={r['sample_id']:r for r in csv.DictReader(f)}
role={'1':'MALE','0':'FEMALE','2':'NARRATOR'}
results=[]
for i,r in enumerate(rows):
    scores=[]
    for c,selected in groups:
        eligible=[j for j in selected if norm(rows[j]['text'])!=norm(r['text']) and rows[j]['computed_sha256']!=r['computed_sha256']]
        v=X[eligible].mean(axis=0);v/=np.linalg.norm(v);scores.append(float(X[i]@v))
    order=np.argsort(-np.array(scores));best,second=order[:2];cluster=groups[best][0];prediction=role[cluster]
    reasons=[]
    if dur[i]<2:reasons.append('short')
    if scores[best]<.60:reasons.append('low_score')
    margin=scores[best]-scores[second]
    if margin<.15:reasons.append('small_margin')
    if prediction!=old[r['sample_id']]['nearest_anchor_label']:reasons.append('changed_from_short_anchor')
    results.append({'sample_id':r['sample_id'],'candidate_cluster':cluster,'candidate_role':prediction,'cosine':scores[best],'margin':margin,'old_anchor_role':old[r['sample_id']]['nearest_anchor_label'],'review_reasons':';'.join(reasons),'identity_confirmed':False,'training_ready':False})
with (O/'matches.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
(O/'references.json').write_text(json.dumps(refs,ensure_ascii=False,indent=2),encoding='utf-8')
stats={'samples':len(results),'reference_count':len(refs),'changed_from_short_anchor':sum(r['candidate_role']!=r['old_anchor_role'] for r in results),'without_screening_flags':sum(not r['review_reasons'] for r in results),'identity_accuracy_measured':False}
(O/'summary.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
lines=['# 多参考匹配探索（2026-11-12）','','发现前一版三个旁白候选的转写完全相同，跨卷不代表内容独立。本版改为每簇三段不同文本、不同试卷的参考，并排除双模型分歧项 HSK4-4_Q40_U04。相同文本过滤不能排除所有音频近重复。','','对每条目标，排除与其相同规范化文本或完全相同音频哈希的参考，再平均其余单位声纹向量进行匹配。候选基于同一 CAM++ 聚类选取，存在循环选择偏差；分数改善不是准确率改善。','','```json',json.dumps(stats,ensure_ascii=False,indent=2),'```','','未将任何机器结果提升为正式身份或训练真值。0.60/0.15 阈值未校准，多参考与单参考分数不应直接比较。参考文本仍须听音校对。','','[参考清单](references.json) · [逐条结果](matches.csv)']
(O/'报告.md').write_text('\n'.join(lines),encoding='utf-8');print(json.dumps(stats),flush=True)
