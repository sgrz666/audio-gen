"""Run official Audio8 batch CLI; keep its raw timings and seed semantics explicit."""
import hashlib,json,subprocess
from pathlib import Path
root=Path('/root/autodl-tmp/hh2');out=root/'evaluation/monday/audio8_ref1';out.mkdir(exist_ok=True)
cases=[json.loads(s) for s in (root/'evaluation/monday/cases.jsonl').read_text().splitlines()]
weights='/root/autodl-fs/hh2/models/Edge0__Audio8-TTS-Realistic-Air'
assert Path(weights,'hh2_verified.json').exists()
refdir=Path('/root/autodl-fs/hh2/references')
ref=json.loads((refdir/'cloud_reference_manifest.json').read_text())[0]
refpath=refdir/ref['audio']
assert hashlib.sha256(refpath.read_bytes()).hexdigest()==ref['sha256']
(out/'condition.json').write_text(json.dumps({'model':weights,'source':json.loads(Path(weights,'hh2_source.json').read_text()),'seeds':[17,29,43],'reference':ref,'condition':'fixed development reference 1; identity/transcript unverified; official CLI batch size 1; seed initialized once per 12-case batch, not reset per item','timing_boundary':'official raw CLI metrics; not directly comparable until timing boundary audited','runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},indent=2))
for seed in [17,29,43]:
    inp=out/f'input_seed{seed}.jsonl'
    inp.write_text(''.join(json.dumps({'id':f'{c["case_id"]}_seed{seed}','text':c['text'],'reference_audio':str(refpath),'reference_text':ref['text']},ensure_ascii=False)+'\n' for c in cases))
    cmd=[str(root/'env-audio8/bin/python'),'-u','audio8_tts_infer.py','--model',weights,'--input-jsonl',str(inp),'--output-dir',str(out/f'seed{seed}'),'--batch-size','1','--seed',str(seed),'--device','cuda','--dtype','bfloat16']
    subprocess.run(cmd,cwd=root/'external/Audio8_TTS',check=True)
