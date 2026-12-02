"""Small identity review entry and provisional corpus inventory, never training labels."""
import csv,html,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'audit/speaker_verification'
manifest={x['sample_id']:x for x in map(json.loads,(R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines())}
profiles=json.loads((P/'cluster_profiles.json').read_text(encoding='utf-8'))
clusters=list(csv.DictReader((P/'cluster_sensitivity.csv').open(encoding='utf-8-sig')))
matches={x['sample_id']:x for x in csv.DictReader((P/'anchor_matches.csv').open(encoding='utf-8-sig'))}
decisions=list(csv.DictReader((P/'review_decisions.csv').open(encoding='utf-8-sig')))
inventory=[];cards=[];selected=[]
for profile in profiles:
    cid=profile['cluster'];eligible=[];seen=set()
    for c in clusters:
        if c['distance_0.4']!=cid:continue
        x=manifest[c['sample_id']];m=matches[c['sample_id']]
        if not (3<=x['decoded_duration_s']<=15) or x['checks'] or m['screening_status']!='provisional_match':continue
        if x['computed_sha256'] in seen:continue
        seen.add(x['computed_sha256']);eligible.append(x)
    inventory.append({'cluster':cid,'candidate_clips':len(eligible),'candidate_minutes':sum(x['decoded_duration_s'] for x in eligible)/60,'exams':len({x['exam_key'] for x in eligible}),'confirmed_training_minutes':0,'identity_confirmed':False,'sample_ids':[x['sample_id'] for x in eligible]})
    cards.append(f'<h2>候选簇 {html.escape(cid)}：两段跨卷代表音频</h2><p>需判断这两段是否为同一人、是否愿意将其作为目标播音员。簇编号不是身份真值。</p>')
    for field in ['center','other_exam_representative']:
        sid=profile[field];x=manifest[sid];wav=P/'review_audio'/f'{sid}.wav';assert wav.exists()
        # Review copies may retain original encoding; bind their actual bytes without asserting equality to source.
        selected.append({'sample_id':sid,'cluster':cid,'role':field,'text_unverified':x['text'],'review_wav_sha256':hashlib.sha256(wav.read_bytes()).hexdigest(),'audio':str(wav.relative_to(P))})
        cards.append(f'<article><h3>{html.escape(sid)}</h3><p>自动转写，待校对：{html.escape(x["text"])}</p><audio controls preload="none" src="review_audio/{sid}.wav"></audio></article>')
summary={'purpose':'Provisional review inventory only. Existing CAM++ provisional_match and 3–15s/technical-check filters; threshold0.4 clusters are not confirmed identities. Exact duplicate hashes removed per cluster; near duplicates and final exam split not reviewed.','manual_identity_rows_filled':sum(bool(x.get('confirmed_speaker_id','').strip()) for x in decisions),'inventory':inventory,'starter_review':selected}
(P/'starter_pack.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
(P/'starter_review.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>三组候选声音：六段起始审核</title><style>body{font:16px/1.7 system-ui;max-width:900px;margin:30px auto;padding:0 18px}article{border-top:1px solid #ccc;padding:12px}audio{width:100%}</style><h1>先确认候选声音：6 段</h1><p>这是已有 270 段复核集的简短入口。仅听这六段不足以确认全库身份，但可以先确认三组候选是否合适、每组跨卷是否一致。未确认的切片不会改成可训练。</p>'+''.join(cards)+'<p><a href="review.html">完整声纹复核集</a></p></html>',encoding='utf-8')
print(json.dumps({'manual_identity_rows_filled':summary['manual_identity_rows_filled'],'inventory':[{k:v for k,v in x.items() if k!='sample_ids'} for x in inventory],'starter_clips':len(selected)}))
