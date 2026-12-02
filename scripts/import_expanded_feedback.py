"""Import user feedback with exact source bytes and sample hashes; preserve raw ASR."""
import hashlib,json,sys,subprocess,html
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'evaluation/cloud/pro6000/evaluation/expanded_20261113'
src=Path(sys.argv[1]);raw=src.read_bytes();payload=json.loads(raw)
assert payload['protocol']=='expanded_20261113'
digest=hashlib.sha256(raw).hexdigest();dest=P/'human_feedback_sources';dest.mkdir(exist_ok=True)
(dest/(digest+'.json')).write_bytes(raw)
jobs={x['name']:x for x in json.loads((P/'queue.json').read_text(encoding='utf-8'))}
groups={};allrows=[]
for key,v in payload['feedback'].items():
    model,case,seed=key.split('/');seed=int(seed);assert v['verdict'] in ['correct','incorrect','uncertain','pending']
    records=[json.loads(x) for x in (P/jobs[model]['output']/'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
    match=[x for x in records if x['case_id']==case and x['seed']==seed];assert len(match)==1
    audio=match[0];assert hashlib.sha256((P/jobs[model]['output']/audio['audio']).read_bytes()).hexdigest()==audio['audio_sha256']
    note=v.get('notes','');noise='杂音' in note
    r={'case_id':case,'seed':seed,'model':model,'verdict':v['verdict'],'notes_original':note,'audio_quality_issue_reported':noise,'audio_sha256':audio['audio_sha256'],'source_sha256':digest,'reviewed_at':payload['reviewed_at'],'description':('用户确认内容错误：' if v['verdict']=='incorrect' else '用户认为内容读对；' if v['verdict']=='correct' else '待确认：')+note}
    if (model,case,seed) in [('ming','D052',43),('ming','D056',17),('ming','D056',29)]:
        r['chat_supplement_original']='17感觉是杂音，29和43是漏掉尾句，而且杂音严重，感觉是被掐掉了，不是自然未读'
        r['chat_mapping']='Mapped to the three named samples in the preceding question; original wording preserved separately from file verdict.'
        r['audio_quality_issue_reported']=True
        r['description']+='；聊天补充：有杂音，尾部听感像截断（主观听感，原因未确定）' if seed!=17 else '；聊天补充：感觉是杂音；漏句判定来自导出文件'
    groups.setdefault(model,[]).append(r);allrows.append(r)
for model,rows in groups.items():
    d=P/jobs[model]['output'];f=d/'human_review_feedback.json';old=json.loads(f.read_text(encoding='utf-8')) if f.exists() else {'feedback':[]}
    combined={(x['case_id'],x['seed']):x for x in old['feedback']}
    for x in rows:combined[(x['case_id'],x['seed'])]=x
    result={'reviewed_clip_count':sum(x['verdict']!='pending' for x in combined.values()),'all_clips_reviewed':False,'scope':'Targeted discrepancy review, not random sample; content and audio quality separate.','feedback':list(combined.values())}
    f.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    subprocess.run([sys.executable,str(R/'scripts/build_asr_screening.py'),'--run-dir',str(d.relative_to(R))],check=True,stdout=subprocess.DEVNULL)
summary={'source_sha256':digest,'reviewed':len(allrows),'content_incorrect':sum(x['verdict']=='incorrect' for x in allrows),'content_correct':sum(x['verdict']=='correct' for x in allrows),'audio_quality_issue_reported':sum(x['audio_quality_issue_reported'] for x in allrows),'scope':'Targeted 10 clips; do not extrapolate error rate to 1080 or rank models.','feedback':allrows}
(P/'human_review_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
parts=[]
for x in allrows:
    url=jobs[x['model']]['output']+f'/{x["case_id"]}_seed{x["seed"]}.wav'
    parts.append(f'<article><h2>{x["model"]} / {x["case_id"]} / {x["seed"]}</h2><p>{html.escape(x["description"])}</p><audio controls preload="none" src="{url}"></audio></article>')
(P/'reviewed_results.html').write_text('<!doctype html><meta charset="utf-8"><title>已导入听审结论</title><style>body{font:16px/1.7 system-ui;max-width:900px;margin:30px auto}article{border-top:1px solid #ccc}audio{width:100%}</style><h1>已导入听审结论</h1><p>10条定向审核：7条内容错误，3条内容读对。其中4条另有杂音反馈。非随机抽样，不能推算整体错误率；像被截断是听感记录，不是已定位的软件原因。</p>'+''.join(parts),encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k!='feedback'}))
