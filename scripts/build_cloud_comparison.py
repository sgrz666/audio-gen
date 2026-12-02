"""Build a non-blind listening page from completed cloud runs only."""
import html
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
base=root/'evaluation/cloud/pro6000'
runs=base/'evaluation/monday'
names={'qwen17':'Qwen3-TTS 1.7B / Vivian','ming05':'Ming 0.5B / 灵楷','m5_custom':'M5-TTS / 内置音色 1','moss_realtime':'MOSS Realtime / 无参考'}
available=[]
for d in sorted(runs.iterdir()):
    if d.is_dir() and (d/'summary.json').exists():
        summary=json.loads((d/'summary.json').read_text(encoding='utf-8'))
        rows=[json.loads(x) for x in (d/'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
        available.append((d,summary,{(x['case_id'],x['seed']):x for x in rows}))
esc=html.escape
parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>云端 TTS 对照听审</title><style>body{font:16px/1.6 system-ui;margin:28px;color:#17212b;background:#fff}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{border:1px solid #d9e0e7;padding:12px;text-align:left;vertical-align:top}audio{width:100%;min-width:220px}small{color:#526171}.note{background:#eef5fa;padding:16px}h2{margin-top:35px}</style><h1>RTX PRO 6000 云端对照听审</h1>',
'<p class="note">同一张 GPU、同一组 12 条文本 × 3 个种子。各模型使用不同内置音色或原生条件，尚不是同一说话人的克隆比较。本页非盲听，全部新样音尚待人工审核。ASR 匹配不等于发音正确。以下耗时为整句生成，未测流式首音频；部署期间存在后台下载，最终服务性能须在隔离负载下复测。</p>',
'<table><tr><th>模型 / 条件</th><th>已验证输出</th><th>生成耗时中位数</th><th>RTF 中位数</th><th>机器筛查</th></tr>']
for d,s,rows in available:
    rel=d.relative_to(base).as_posix()
    link=f'<a href="{rel}/asr_screening.html">转写差异</a>' if (d/'asr_screening.html').exists() else '待完成'
    parts.append(f'<tr><td>{esc(names.get(d.name,d.name))}</td><td>{s["generated_and_wav_verified"]}/{s["planned"]}</td><td>{s["median_generation_seconds"]:.3f} 秒</td><td>{s["median_rtf"]:.3f}</td><td>{link}</td></tr>')
parts.append('</table>')
count=0
for case in map(json.loads,(runs/'cases.jsonl').read_text(encoding='utf-8').splitlines()):
    parts.append(f'<h2>{esc(case["case_id"])}：{esc(case["text"])}</h2><table><tr><th>种子</th>')
    parts.extend(f'<th>{esc(names.get(d.name,d.name))}</th>' for d,_,_ in available)
    parts.append('</tr>')
    for seed in [17,29,43]:
        parts.append(f'<tr><td>{seed}</td>')
        for d,_,rows in available:
            r=rows.get((case['case_id'],seed))
            if r and r.get('runtime_status')=='generated':
                wav=d/r['audio'];assert wav.is_file()
                count+=1
                parts.append(f'<td><audio controls preload="none" src="{wav.relative_to(base).as_posix()}"></audio><br><small>生成 {r["generation_seconds"]:.2f}s；音频 {r["duration_s"]:.2f}s；待听审</small></td>')
            else:
                parts.append('<td>缺失或运行失败，未计为成功</td>')
        parts.append('</tr>')
    parts.append('</table>')
parts.append('</html>')
(base/'comparison.html').write_text('\n'.join(parts),encoding='utf-8')
print(json.dumps({'models':len(available),'audio_links_verified':count,'html':str(base/'comparison.html'),'visual_review':'not performed'},ensure_ascii=False))
