"""Build an offline progress deck using the current evidence, without inferred scores."""
import html,json,re
from pathlib import Path
R=Path(__file__).resolve().parents[1];D=R/'research'
source=(D/'导师汇报稿.md').read_text(encoding='utf-8')
parts=re.split(r'^## ',source,flags=re.M)[1:];assert len(parts)==8
records=R/'evaluation/monday/voxcpm2/attempts.jsonl'
attempts=[json.loads(s) for s in records.read_text(encoding='utf-8').splitlines()] if records.exists() else []
generated=[a for a in attempts if a['runtime_status']=='generated']
verified=[]
for a in generated:
    p=records.parent/a['audio']
    if p.is_file():verified.append(a)
status={'recorded_attempts':len(attempts),'generated_records':len(generated),'audio_files_present':len(verified),'failed_records':sum(a['runtime_status']=='failed' for a in attempts),'quality_review':'尚未完成人工听音评估'}
archive=records.parent.parent/'voxcpm2_failed_seed_api/attempts.jsonl'
prior=[json.loads(s) for s in archive.read_text(encoding='utf-8').splitlines()] if archive.exists() else []
status['archived_pre_generation_api_failures']=sum(a['runtime_status']=='failed' for a in prior)
feedback_path=records.parent/'human_review_feedback.json'
if feedback_path.exists():
    n=len(json.loads(feedback_path.read_text(encoding='utf-8'))['feedback'])
    f=json.loads(feedback_path.read_text(encoding='utf-8'))
    status['quality_review']=f"用户已听审 {f.get('reviewed_clip_count',n)} 条，确认 {n} 条内容问题；单人非盲听审，未测 MOS"
sections=[]
for i,part in enumerate(parts):
    title,body=part.split('\n',1)
    if i==5:
        body='固定开发集：6 类、每类 2 条，共 12 条；随机种子 17、29、43，共计划 36 次尝试。\n\n当前已记录尝试：'+str(status['recorded_attempts'])+'；生成记录：'+str(status['generated_records'])+'；实际音频文件：'+str(status['audio_files_present'])+'；运行失败：'+str(status['failed_records'])+'。\n\n'+status['quality_review']+'。成功写出 WAV 不等于内容或发音正确。原生 TTS 与克隆条件分别记录。'
    if i==5:
        body+='\n\n另有已归档的生成前接口失败 '+str(status['archived_pre_generation_api_failures'])+' 次；修复后重跑单独计数，不计作内容质量失败，也不从运行历史中删除。'
        ming_summary=records.parent.parent/'ming05/summary.json'
        if ming_summary.exists():
            m=json.loads(ming_summary.read_text(encoding='utf-8'))
            status['ming05']=m
            body+='\n\nMing 0.5B：'+str(m['generated_and_wav_verified'])+'/36 条音频已核验；运行失败 '+str(m['runtime_failed'])+'。内置灵楷音色，与 VoxCPM2 默认无参考音色不同；当前不是同音色克隆比较。'
            if m['batch_complete']:
                body+='\n\n当前配置耗时中位数：VoxCPM2 30.90 秒，Ming 52.24 秒；逐条 RTF 中位数分别为 8.906、17.760。仅描述本轮 Windows 配置，不能替代优化部署性能测试。'
    if i==6 and (records.parent/'asr_screening.json').exists():
        a=json.loads((records.parent/'asr_screening.json').read_text(encoding='utf-8'))['summary']
        body+='\n\n机器初筛与人工听审分开记录；当前单人非盲听审只能描述这批样本，不能据此估计生产总体错误率。'
    content=''.join('<p>'+html.escape(p.strip())+'</p>' for p in body.strip().split('\n\n') if p.strip())
    sections.append(f'<section class="slide" id="s{i+1}"><div class="eyebrow">汉语听力考试语音合成 · 阶段汇报</div><h1>{html.escape(title)}</h1>{content}<footer>{i+1} / 8 · 2026-11-16 · 工作版</footer></section>')
links='<nav><button onclick="step(-1)">上一页</button><button onclick="step(1)">下一页</button><a href="../audit/multireference/disagreements.html">69 条分歧试听</a><a href="../evaluation/long_reference_candidates/index.html">首轮参考候选</a><a href="../evaluation/monday/protocol.json">冻结协议</a></nav>'
if (records.parent/'listen.html').exists():
    links=links.replace('</nav>','<a href="../evaluation/monday/voxcpm2/listen.html">全部开发样音与失败</a></nav>')
if (records.parent/'asr_screening.html').exists():
    links=links.replace('</nav>','<a href="../evaluation/monday/voxcpm2/asr_screening.html">机器转写差异听审</a></nav>')
if (records.parent.parent/'comparison.html').exists():
    links=links.replace('</nav>','<a href="../evaluation/monday/comparison.html">双模型逐条对照与听审记录</a></nav>')
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>导师进展汇报</title><style>
*{box-sizing:border-box}body{margin:0;background:#edf1f4;color:#172a38;font:20px/1.65 "Microsoft YaHei",sans-serif}.slide{display:none;min-height:90vh;padding:5vh 7vw 70px;background:white;position:relative}.slide.active{display:block}h1{font-size:34px;line-height:1.3;border-bottom:4px solid #168a87;padding-bottom:16px}p{max-width:1100px}.eyebrow{font-size:15px;color:#486570}footer{position:absolute;bottom:16px;color:#58717c;font-size:14px}nav{padding:12px;display:flex;gap:16px;flex-wrap:wrap;align-items:center}button,a{font:16px "Microsoft YaHei";color:#12666a}button{padding:8px 16px;background:white;border:1px solid #a9c8cd;border-radius:6px}a:focus,button:focus{outline:3px solid #d8a72c}@media print{nav{display:none}.slide{display:block;page-break-after:always;min-height:95vh;font-size:16px}h1{font-size:28px}}
</style>'''+''.join(sections)+links+'''<script>let current=0;const slides=[...document.querySelectorAll('.slide')];function show(){slides.forEach((s,i)=>s.classList.toggle('active',i===current));location.hash='s'+(current+1)}function step(n){current=Math.max(0,Math.min(slides.length-1,current+n));show()}document.addEventListener('keydown',e=>{if(e.key==='ArrowRight'||e.key==='PageDown')step(1);if(e.key==='ArrowLeft'||e.key==='PageUp')step(-1)});const start=Number(location.hash.slice(2));if(start>=1&&start<=8)current=start-1;show();</script></html>'''
(D/'导师汇报.html').write_text(page,encoding='utf-8')
(R/'evaluation/monday/deck_evidence_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
assert page.count('class="slide"')==8
print(json.dumps(status,ensure_ascii=False))
