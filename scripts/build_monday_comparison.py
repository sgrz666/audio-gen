"""Build an explicitly non-blind, incomplete-aware diagnostic comparison."""
import datetime
import hashlib
import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evaluation/monday'
protocol = json.loads((OUT / 'ming05/protocol.json').read_text(encoding='utf-8'))
assert hashlib.sha256((OUT / 'cases.jsonl').read_bytes()).hexdigest() == protocol['case_sha256']
cases = {r['case_id']: r for r in map(json.loads, (OUT / 'cases.jsonl').read_text(encoding='utf-8').splitlines())}
models = [('voxcpm2', 'VoxCPM2'), ('ming05', 'Ming 0.5B / 灵楷')]
snapshot = {'created_at': datetime.datetime.now().astimezone().isoformat(), 'models': {}}
records = {}
transcripts = {}
feedback = {}
full_review = {}
for folder, label in models:
    run = OUT / folder
    rows = [json.loads(line) for line in (run / 'attempts.jsonl').read_text(encoding='utf-8').splitlines()]
    keyed = {(r['case_id'], r['seed']): r for r in rows}
    assert len(keyed) == len(rows), 'Duplicate attempts need explicit resolution'
    for key, row in keyed.items():
        assert key[0] in protocol['case_ids'] and key[1] in protocol['seeds']
        assert row['text'] == cases[key[0]]['text']
        if row['runtime_status'] == 'generated':
            audio = (run / row['audio']).resolve()
            assert audio.is_relative_to(run.resolve())
            assert hashlib.sha256(audio.read_bytes()).hexdigest() == row['audio_sha256']
    records[folder] = keyed
    path = run / 'asr_transcripts.jsonl'
    transcripts[folder] = {(r['case_id'], r['seed']): r for r in map(json.loads, path.read_text(encoding='utf-8').splitlines())} if path.exists() else {}
    for key, row in transcripts[folder].items():
        assert row['audio_sha256'] == keyed[key]['audio_sha256']
    path = run / 'human_review_feedback.json'
    feedback[folder] = {(r['case_id'], r['seed']): r for r in json.loads(path.read_text(encoding='utf-8'))['feedback']} if path.exists() else {}
    full_review[folder] = json.loads(path.read_text(encoding='utf-8')).get('all_clips_reviewed',False) if path.exists() else False
    snapshot['models'][folder] = {'attempted': len(rows), 'planned': protocol['attempts'], 'generated': sum(r['runtime_status'] == 'generated' for r in rows), 'transcribed': len(transcripts[folder]), 'user_confirmed_issues': len(feedback[folder])}

escape = html.escape
parts = ['<!doctype html><meta charset="utf-8"><title>固定文本双模型诊断对照</title>',
         '<style>body{max-width:1150px;margin:30px auto;font-family:sans-serif;line-height:1.7;padding:15px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:24px}article{border-top:1px solid #aaa;padding:16px 0}audio{width:100%}.issue{color:#9d2424}@media(max-width:700px){.pair{grid-template-columns:1fr}}</style>',
         '<h1>固定文本双模型诊断对照</h1><p>这是带模型标签的问题定位页，不是盲测或质量排名。Ming 使用内置灵楷音色，VoxCPM2 使用默认无参考音色；音色、采样率、推理实现不同。相同种子编号不代表相同随机轨迹。未生成、未转写与未听审分别显示。</p>',
         '<p>机器转写匹配不能证明发音和自然度合格；两条已确认错误不代表整体错误率。保留所有固定文本及种子，不按结果挑选样音。</p>',
         '<p>试听后可记录内容审核结果并导出 CSV。新记录仅作为待合并意见，不覆盖已有反馈或机器转写；页面刷新前请导出。</p><label>审核人：<input id="reviewer" placeholder="姓名或代号"></label> <button id="export" type="button">导出本页听审意见</button><span id="export-status" role="status"></span>',
         '<p>快照：' + escape(snapshot['created_at']) + '</p>']
for case_id in protocol['case_ids']:
    for seed in protocol['seeds']:
        key = (case_id, seed)
        parts.append('<article><h2>' + escape(case_id) + ' / seed ' + str(seed) + '</h2><p>输入：' + escape(cases[case_id]['text']) + '</p><div class="pair">')
        for folder, label in models:
            row = records[folder].get(key)
            parts.append('<section><h3>' + escape(label) + '</h3>')
            if row is None:
                parts.append('<p>尚无运行记录</p>')
            elif row['runtime_status'] != 'generated':
                parts.append('<p>运行失败，详见本模型 attempts.jsonl。</p>')
            else:
                parts.append('<audio controls preload="none" src="' + escape(folder + '/' + row['audio'], quote=True) + '"></audio>')
                asr = transcripts[folder].get(key)
                parts.append('<p>机器转写：' + escape(asr.get('asr_text', '识别失败') if asr else '尚未转写') + '</p>')
                review = feedback[folder].get(key)
                parts.append('<p class="issue">' + escape('用户听审确认：' + review['description'] if review else ('用户整批听审：未报告此样本有内容错误；非正式普通话评分' if full_review[folder] else '尚未人工听审')) + '</p>')
                parts.append('<div class="review" data-model="' + folder + '" data-case="' + case_id + '" data-seed="' + str(seed) + '" data-hash="' + row['audio_sha256'] + '"><label>本次内容听审：<select><option value="">未审核</option><option value="no_content_error_heard">未听出内容错误</option><option value="content_error_heard">听到内容错误</option><option value="uncertain">无法确定</option></select></label><br><label>具体字词、位置及其他意见：<input class="notes" style="width:95%"></label></div>')
            parts.append('</section>')
        parts.append('</div></article>')
parts.append('''<script>
document.getElementById('export').addEventListener('click', () => {
  const stamp = new Date().toISOString();
  const reviewer = document.getElementById('reviewer').value.trim();
  const rows = [['model','case_id','seed','audio_sha256','content_review','notes','reviewer','recorded_at_utc']];
  document.querySelectorAll('.review').forEach(el => {
    const decision = el.querySelector('select').value;
    const notes = el.querySelector('.notes').value.trim();
    if (decision || notes) rows.push([el.dataset.model,el.dataset.case,el.dataset.seed,el.dataset.hash,decision,notes,reviewer,stamp]);
  });
  const status = document.getElementById('export-status');
  if (rows.length === 1) { status.textContent = ' 尚无新听审意见。'; return; }
  // Prevent spreadsheet formula execution in reviewer-provided text.
  const quote = value => '"' + (/^[=+@-]/.test(value) ? "'" + value : value).replaceAll('"','""') + '"';
  const csv = '\\uFEFF' + rows.map(row => row.map(quote).join(',')).join('\\r\\n');
  const url = URL.createObjectURL(new Blob([csv], {type:'text/csv;charset=utf-8'}));
  const link = document.createElement('a'); link.href = url; link.download = 'tts_listening_feedback.csv'; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  status.textContent = ' 已导出 ' + (rows.length-1) + ' 条意见；原始实验记录未改动。';
});
</script>''')
(OUT / 'comparison.html').write_text(''.join(parts), encoding='utf-8')
(OUT / 'comparison_snapshot.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(snapshot, ensure_ascii=False))
