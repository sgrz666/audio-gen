"""Exercise exam composition with archived generated audio; never label this as fresh synthesis."""
import sys,json,html
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from app.exam_pipeline import parse_manuscript,make_plan,compose,file_hash
P=R/'evaluation/cloud/pro6000/evaluation/expanded_20261113/voxcpm2_optimized_ref_1';O=R/'app/examples';O.mkdir(exist_ok=True)
rows={x['case_id']:x for x in map(json.loads,(P/'attempts.jsonl').read_text(encoding='utf-8').splitlines()) if x.get('seed')==17 and x['runtime_status']=='generated'}
ids=['D037','D007','D008'];text='部分：演示\n提示：'+rows[ids[0]]['text']+'\n题号：1\n男：'+rows[ids[1]]['text']+'\n女：'+rows[ids[2]]['text']
template={'name':'两遍播放与固定提示示例','section_order':['演示'],'sections':{'演示':{'question_repeats':2,'turn_gap_ms':300,'repeat_gap_ms':2000,'question_gap_ms':3000,'prompt_gap_ms':1000}}}
config=json.loads((P/'config.json').read_text(encoding='utf-8'));model={'name':config['model_source']['repo'],'revision':config['model_source']['revision'],'archived_run_config_sha256':file_hash(P/'config.json')};voices={x:'archived_development_reference_1' for x in ['男','女','旁白']};plan=make_plan(parse_manuscript(text),template,voices,model,{'default':{'seed':17,'mode':'archived_audio_only'}})
index={}
for seg in plan['segments']:
 r=next(x for x in rows.values() if x['text']==seg['request']['text']);p=P/r['audio'];assert file_hash(p)==r['audio_sha256'];index[seg['key']]={'path':str(p),'sha256':r['audio_sha256'],'request':seg['request'],'source_attempt':r,'quality_review_status':'pending'}
receipt=compose(plan,index,O/'archived_exam_demo.wav')
(O/'manuscript.txt').write_text(text,encoding='utf-8');(O/'template.json').write_text(json.dumps(template,ensure_ascii=False,indent=2),encoding='utf-8');(O/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8');(O/'audio_index.json').write_text(json.dumps(index,ensure_ascii=False,indent=2),encoding='utf-8')
tr=[]
for x in receipt['timeline']:
 name=x.get('location',x.get('reason'));tr.append(f'<tr><td>{html.escape(name)}</td><td>{x["type"]}</td><td>{x["start_frame"]/48000:.3f}</td><td>{x["frames"]/48000:.3f}</td><td>{x.get("play","")}</td></tr>')
(O/'demo.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>归档音频组卷工程演示</title><style>body{font:17px/1.7 system-ui;max-width:1000px;margin:30px auto;padding:0 20px;color:#18212b}audio{width:100%}td,th{padding:8px;border-bottom:1px solid #ddd}table{border-collapse:collapse;width:100%}.note{padding:15px;background:#fff3d5}pre{white-space:pre-wrap}</style><h1>归档音频组卷工程演示</h1><p class="note">使用已保存的VoxCPM2开发样音验证播放顺序、复用与间隔，不是本次重新合成。三个文稿角色暂时都映射同一个开发参考声线，不代表三人适配完成。内容与音质仍待正式验收。</p><audio controls src="archived_exam_demo.wav"></audio><p>提示一次，题目两遍；总时长 '+str(receipt['duration_seconds'])+' 秒。输出为48kHz单声道PCM16。</p><h2>文稿</h2><pre>'+html.escape(text)+'</pre><h2>实际导出时间线</h2><table><tr><th>位置/间隔</th><th>类型</th><th>起点/秒</th><th>时长/秒</th><th>播放次数序号</th></tr>'+''.join(tr)+'</table><p><a href="template.json">模板</a> · <a href="plan.json">组卷计划</a> · <a href="archived_exam_demo.receipt.json">导出校验与来源</a></p></html>',encoding='utf-8');print(json.dumps({'duration':receipt['duration_seconds'],'frames':receipt['frames'],'sha256':receipt['sha256'],'segments':len(plan['segments']),'audio_occurrences':sum(x['type']=='audio' for x in plan['timeline'])}))
