import json,html
from pathlib import Path
p=Path(__file__).resolve().parent
out=["<!doctype html><meta charset=utf-8><title>Tiny 长稿复听</title><style>body{max-width:850px;margin:35px auto;font:18px/1.65 system-ui}audio{width:100%}summary{cursor:pointer}</style><h1>Tiny 长稿复听</h1>"]
for arm,title in [('official_frontend_replay','官方默认前端'),('split_only_replay','保留原解码参数，恢复文本切分')]:
 for row in json.loads((p/arm/'片段机器验收.json').read_text(encoding='utf8')):
  t=row['target_seconds']
  if not t:continue
  out.append(f"<h2>{title} · 目标 {t} 秒</h2><audio controls preload='metadata' src='{arm}/single_{t}.wav'></audio><p>预期结尾：{html.escape(row['reference'][-40:])}<br>机器转写结尾：{html.escape(row['transcript'][-40:])}</p><details><summary>查看逐片段转写</summary><ol>"+''.join('<li>'+html.escape(x)+'</li>' for x in row['by_segment'])+'</ol></details>')
(p/'官方前端长稿复听.html').write_text(''.join(out),encoding='utf8')
