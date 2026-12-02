"""Post-ASR triage by explicit orthographic equivalences; no acoustic verdict."""
import difflib,hashlib,html,json,unicodedata
from collections import Counter
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=R/'evaluation/cloud/pro6000/evaluation/expanded_20261113'
raw=(P/'priority_listening_queue.json').read_bytes();rows=json.loads(raw)
jobs={j['name']:j for j in json.loads((P/'queue.json').read_text(encoding='utf-8'))}
def norm(s):return ''.join(c for c in s if not c.isspace() and not unicodedata.category(c).startswith('P'))
same={('她','他'),('道','到')};tone={('书','树'),('又','有')}
for r in rows:
    a,b=norm(r['text']),norm(r['asr_text'])
    changes=[(a[i:j],b[k:l]) for tag,i,j,k,l in difflib.SequenceMatcher(None,a,b,autojunk=False).get_opcodes() if tag!='equal']
    r['text_changes']=changes
    r['review_group']='same_pronunciation_spelling' if all(x in same for x in changes) else 'tone_review' if all(x in tone for x in changes) else 'content_review'
    r['audio_url']=jobs[r['model']]['output']+'/'+r['audio']
    assert hashlib.sha256((P/r['audio_url']).read_bytes()).hexdigest()==r['audio_sha256']
counts=dict(Counter(r['review_group'] for r in rows))
out={'source_sha256':hashlib.sha256(raw).hexdigest(),'method':'Post-hoc explicit pairs only, punctuation removed. Original raw ASR preserved. Same-pronunciation spelling is not audible lexical substitution evidence; no group constitutes human validation.','counts':counts,'rows':rows}
(P/'grouped_differences.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
priority=sorted([r for r in rows if r['review_group']!='same_pronunciation_spelling'],key=lambda r:(r['review_group']=='tone_review',r['model'],r['case_id'],r['seed']))
cards=[]
for i,r in enumerate(priority,1):
    ident=f"{r['model']}/{r['case_id']}/{r['seed']}"
    cards.append(f'<article><h2>{i}. {html.escape(ident)}</h2><p>输入：{html.escape(r["text"])}</p><p>机器转写（未核实）：{html.escape(r["asr_text"])}</p><p>字形差异：{html.escape(str(r["text_changes"]))}</p><audio controls preload="none" src="{r["audio_url"]}"></audio><p><label>听审结果 <select data-id="{ident}"><option value="pending">待听审</option><option value="correct">听起来正确，ASR 差异</option><option value="incorrect">确认音频错误</option><option value="uncertain">无法确定</option></select></label></p><textarea data-note="{ident}" placeholder="听到的字词、漏读或声调；不要仅照抄 ASR"></textarea></article>')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>10 条重点听审</title><style>body{font:16px/1.7 system-ui;max-width:900px;margin:30px auto;padding:0 18px}article{border-top:1px solid #ccd;padding:14px 0}audio,textarea{width:100%}select,button{font-size:16px;padding:8px}textarea{min-height:55px}.note{background:#eef4fa;padding:12px}</style><h1>优先听审：10 条</h1><p class="note">原始 35 条差异中，25 条仅涉及“她/他”“道/到”；此处保留另外 7 条内容差异、3 条声调差异。机器转写可能出错，请以实际听到的声音判断。这是问题定位页，不是盲测或模型排名。</p><p>选择结果会暂存在当前浏览器；请点击导出保存 JSON。不会自动传回项目，也不会覆盖此前听审意见。</p><button id="export">导出听审记录</button><p><a href="comparison.html">六模型完整对照</a> · <a href="triage_overview.html">原始初筛</a></p>CARDS<script>
const key='hh2-expanded-review-v1';let saved={};try{saved=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}for(const el of document.querySelectorAll('[data-id],[data-note]')){let id=el.dataset.id||el.dataset.note;let field=el.dataset.id?'verdict':'notes';el.value=saved[id]?.[field]||el.value;el.onchange=()=>{saved[id]??={};saved[id][field]=el.value;try{localStorage.setItem(key,JSON.stringify(saved))}catch(e){}}}document.getElementById('export').onclick=()=>{let b=new Blob([JSON.stringify({protocol:'expanded_20261113',reviewed_at:new Date().toISOString(),feedback:saved},null,2)],{type:'application/json'});let u=URL.createObjectURL(b),a=document.createElement('a');a.href=u;a.download='expanded_listening_feedback.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};</script></html>'''.replace('CARDS',''.join(cards))
(P/'priority_review.html').write_text(page,encoding='utf-8')
print(json.dumps({'counts':counts,'priority_audio_links_verified':len(priority)}))
