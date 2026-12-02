"""Run official Audio8 batch CLI; keep its raw timings and seed semantics explicit."""
import hashlib,json,subprocess
from pathlib import Path
root=Path('/root/autodl-tmp/hh2');out=root/'cloud1129/audio8';out.mkdir(exist_ok=True)
weights='/root/autodl-fs/hh2/models/Edge0__Audio8-TTS-Realistic-Air'
records=[json.loads(l) for l in (out.parent/'cases.jsonl').read_text().splitlines()]
refs={r['role']:r for r in json.loads((out.parent/'cloud_reference_manifest.json').read_text())}
for seed in [17]:
    inp=out/'input.jsonl'
    inp.write_text(''.join(json.dumps(dict(id=r['case_id'],text=r['text'],reference_audio=str(out.parent/refs[r['category']]['audio']),reference_text=refs[r['category']]['text']))+'\n' for r in records))
    cmd=[str(root/'env-audio8/bin/python'),'-u','audio8_tts_infer.py','--model',weights,'--input-jsonl',str(inp),'--output-dir',str(out/f'seed{seed}'),'--batch-size','1','--seed',str(seed),'--device','cuda','--dtype','bfloat16']
    subprocess.run(cmd,cwd=root/'external/Audio8_TTS',check=True)
