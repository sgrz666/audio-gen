"""Read UTF-8 case text locally on Linux; avoid Windows SSH command encoding."""
import json,subprocess
from pathlib import Path
root=Path('/root/autodl-tmp/hh2')
case=next(c for c in map(json.loads,(root/'evaluation/monday/cases.jsonl').read_text(encoding='utf-8').splitlines()) if c['case_id']=='D022')
out=root/'evaluation/monday/fish_drama3_smoke_utf8';out.mkdir(parents=True,exist_ok=True)
(out/'input.json').write_text(json.dumps({'case':case,'seed':17,'purpose':'deployment smoke only; not formal latency'},ensure_ascii=False))
subprocess.run([str(root/'env-fish/bin/python'),'-u','fish_speech/models/text2semantic/inference.py','--checkpoint-path','/root/autodl-fs/hh2/models/fishaudio__drama-3','--text',case['text'],'--device','cuda:0','--seed','17','--single-chunk','--output',str(out/'D022_seed17.wav'),'--output-dir',str(out)],cwd=root/'external/fish-speech',check=True)
