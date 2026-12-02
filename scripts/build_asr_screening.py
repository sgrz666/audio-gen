"""Exploratory discrepancy triage, not a frozen CER evaluation."""
import json,html,unicodedata,datetime,hashlib,argparse
from pathlib import Path
R=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--run-dir',default='evaluation/monday/voxcpm2');args=parser.parse_args()
O=(R/args.run_dir).resolve();assert O.is_relative_to(R)
rows=[json.loads(x) for x in (O/'asr_transcripts.jsonl').read_text(encoding='utf-8').splitlines()]
feedback_path=O/'human_review_feedback.json'
feedback=json.loads(feedback_path.read_text(encoding='utf-8'))['feedback'] if feedback_path.exists() else []
confirmed={(x['case_id'],x['seed']):x for x in feedback}
def strip_punctuation(s):
    return ''.join(c for c in s if not c.isspace() and not unicodedata.category(c).startswith('P'))
groups={'text_discrepancy':[],'numeric_reference_review':[],'punctuation_only_match':[],'asr_failed':[]}
for r in rows:
    assert hashlib.sha256((O/r['audio']).read_bytes()).hexdigest()==r['audio_sha256']
    if r['status']!='transcribed_unverified':key='asr_failed'
    elif any(c.isdigit() for c in r['text']):key='numeric_reference_review'
    elif strip_punctuation(r['text'])==strip_punctuation(r['asr_text']):key='punctuation_only_match'
    else:key='text_discrepancy'
    groups[key].append(r)
summary={'snapshot_at':datetime.datetime.now().astimezone().isoformat(),'transcripts':len(rows),
         'counts':{k:len(v) for k,v in groups.items()},
         'scope':'Exploratory triage defined after first ASR inspection, not preregistered CER. Only whitespace and Unicode punctuation removed; numeric source text routed to review. Matches do not verify pronunciation or naturalness; discrepancies do not prove TTS error.'}
summary['user_confirmed_issue_clips']=sum(x.get('verdict','incorrect')=='incorrect' or x.get('audio_quality_issue_reported',False) for x in confirmed.values())
summary['user_confirmed_content_error_clips']=sum(x.get('verdict','incorrect')=='incorrect' for x in confirmed.values())
review_data=json.loads(feedback_path.read_text(encoding='utf-8')) if feedback_path.exists() else {}
summary['human_reviewed_clips']=review_data.get('reviewed_clip_count',len(confirmed))
summary['remaining_clips_not_human_reviewed']=len(rows)-summary['human_reviewed_clips']
(O/'asr_screening.json').write_text(json.dumps({'summary':summary,'groups':groups,'human_feedback':feedback},ensure_ascii=False,indent=2),encoding='utf-8')
labels={'text_discrepancy':'优先听审：文本差异','numeric_reference_review':'数字口语读法待核对','punctuation_only_match':'去标点后匹配：仍非质量验收','asr_failed':'识别运行失败'}
parts=[]
for key,items in groups.items():
    parts.append('<h2>'+labels[key]+'（'+str(len(items))+'）</h2>')
    for r in items:
        if (r['case_id'],r['seed']) in confirmed:
            parts.append('<p><strong>用户听审确认：'+html.escape(confirmed[(r['case_id'],r['seed'])]['description'])+'</strong></p>')
        elif review_data.get('all_clips_reviewed'):
            parts.append('<p>用户整批听审：未报告此样本存在内容错误；不是正式普通话评分。</p>')
        parts.append('<article><h3>'+html.escape(r['case_id'])+' / seed '+str(r['seed'])+'</h3><p>输入：'+html.escape(r['text'])+'</p><p>机器转写：'+html.escape(r.get('asr_text',r.get('error','')))+'</p><audio controls preload="none" src="'+html.escape(r['audio'])+'"></audio></article>')
(O/'asr_screening.html').write_text('<!doctype html><meta charset="utf-8"><title>内容差异初筛</title><style>body{max-width:950px;margin:30px auto;font-family:sans-serif;line-height:1.7}article{border-top:1px solid #ccc;padding:12px}audio{width:100%}</style><h1>机器转写初筛：全部已识别样音</h1><p>差异需听审，匹配不能证明声调或自然度正确。数字文本单列，不计算 CER。本页为探索性问题定位，不是盲测评分。</p>'+''.join(parts),encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False))
