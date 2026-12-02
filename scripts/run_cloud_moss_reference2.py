"""Native-condition diagnostic for additional pinned TTS candidates.

All attempts are retained. Native voice conditions are not identity-matched.
This full-waveform diagnostic does not measure streaming TTFA.
"""
import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import transformers

parser = argparse.ArgumentParser()
parser.add_argument('--model', choices=['m5_custom', 'moss_realtime'], required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
out = root / 'evaluation/monday' / (args.model + '_ref2')
out.mkdir(parents=True, exist_ok=True)
shared = Path('/root/autodl-fs/hh2/models')
cases_path = root / 'evaluation/monday/cases.jsonl'
ref = json.loads(Path('/root/autodl-fs/hh2/references/cloud_reference_manifest.json').read_text())[1]
ref_path = Path('/root/autodl-fs/hh2/references') / ref['audio']

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def verified_model(repo):
    path = shared / repo.replace('/', '__')
    receipts = json.loads((path / 'hh2_verified.json').read_text())
    for item in receipts:
        assert digest(path / item['file']) == item['sha256'], item['file']
    return path, json.loads((path / 'hh2_source.json').read_text())

repo_name = 'M5-TTS' if args.model == 'm5_custom' else 'MOSS-TTS'
code = root / 'external' / repo_name
revision = subprocess.check_output(['git', '-C', str(code), 'rev-parse', 'HEAD'], text=True).strip()
assert not subprocess.check_output(['git', '-C', str(code), 'status', '--porcelain', '--untracked-files=no'], text=True).strip()
protocol = {
    'reference': ref, 'reference_sha256': digest(ref_path), 'case_sha256': digest(cases_path), 'seeds': [17, 29, 43], 'attempts': 36,
    'attention': 'sdpa', 'device': 'cuda:0', 'dtype': 'bfloat16',
    'streaming': False, 'compile': False, 'code_revision': revision,
    'condition': 'fixed built-in speaker 1' if args.model == 'm5_custom' else 'fixed development reference; identity/transcript not human-verified',
    'generation': ({'speaker_id': 1, 'lang': 'Chinese', 'temperature': 0.9, 'topk': 10, 'max_audio_length_ms': 40000}
                   if args.model == 'm5_custom' else
                   {'max_length': 5000, 'temperature': 0.8, 'top_p': 0.6, 'top_k': 30, 'do_sample': True, 'repetition_penalty': 1.1, 'repetition_window': 50}),
    'boundary': 'Native diagnostic only; not matched identity or streaming performance; SDPA alternative is separately labelled.'
}
pp = out / 'protocol.json'
if pp.exists():
    assert json.loads(pp.read_text()) == protocol
else:
    pp.write_text(json.dumps(protocol, indent=2))
try:
    if args.model == 'm5_custom':
        model_path, source = verified_model('ASLP-lab/M5-TTS-50M-CustomVoice')
        codec_path, codec_source = verified_model('ASLP-lab/M5-TTS-Audio-Tokenizer')
        sys.path.insert(0, str(code))
        from inference import M5TTS
        start = time.perf_counter()
        model = M5TTS.from_pretrained(str(model_path), codec=str(codec_path), device='cuda', local_files_only=True, attention='sdpa')
        sample_rate = model.sample_rate
        def generate(text):
            return model.infer(text, **protocol['generation']).detach().float().cpu().numpy().reshape(-1)
    else:
        model_path, source = verified_model('OpenMOSS-Team/MOSS-TTS-Realtime')
        codec_path, codec_source = verified_model('OpenMOSS-Team/MOSS-Audio-Tokenizer')
        sys.path.insert(0, str(code / 'moss_tts_realtime'))
        from transformers import AutoTokenizer, AutoModel
        from mossttsrealtime.modeling_mossttsrealtime import MossTTSRealtime
        from inferencer import MossTTSRealtimeInference
        start = time.perf_counter()
        model = MossTTSRealtime.from_pretrained(str(model_path), attn_implementation='sdpa', torch_dtype=torch.bfloat16, local_files_only=True).to('cuda').eval()
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        codec = AutoModel.from_pretrained(str(codec_path), trust_remote_code=True, local_files_only=True).eval().to('cuda')
        sample_rate = 24000
        inference = MossTTSRealtimeInference(model, tokenizer, max_length=5000, codec=codec, codec_sample_rate=sample_rate, codec_encode_kwargs={'chunk_duration': 8})
        def generate(text):
            result = inference.generate(text=[text], reference_audio_path=[str(ref_path)], device='cuda', **protocol['generation'])
            assert len(result) == 1
            tokens = torch.tensor(result[0], device='cuda')
            return codec.decode(tokens.permute(1, 0), chunk_duration=8)['audio'][0].detach().float().cpu().numpy().reshape(-1)
    torch.cuda.synchronize()
    (out / 'load.json').write_text(json.dumps({'seconds':time.perf_counter()-start, 'sample_rate':sample_rate}))
    (out / 'config.json').write_text(json.dumps({'source':source, 'codec_source':codec_source, 'python':platform.python_version(), 'torch':torch.__version__, 'transformers':transformers.__version__, 'gpu':torch.cuda.get_device_name(), 'runner_sha256':digest(Path(__file__)), 'protocol_sha256':digest(pp)}, indent=2))
except Exception:
    (out / 'load_failure.txt').write_text(traceback.format_exc())
    raise
records = out / 'attempts.jsonl'
done = {(x['case_id'],x['seed']) for x in map(json.loads, records.read_text().splitlines())} if records.exists() else set()
for case in map(json.loads, cases_path.read_text(encoding='utf-8').splitlines()):
    for seed in protocol['seeds']:
        if (case['case_id'], seed) in done:
            continue
        row = {key:case[key] for key in ['case_id','text','category']}
        row.update(seed=seed, audio=f'{case["case_id"]}_seed{seed}.wav', quality_review_status='pending')
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start=time.perf_counter()
        try:
            with torch.inference_mode():
                audio = np.asarray(generate(case['text']))
            torch.cuda.synchronize(); elapsed=time.perf_counter()-start
            assert audio.ndim==1 and audio.size and np.isfinite(audio).all()
            sf.write(out / row['audio'], audio, sample_rate, subtype='PCM_16')
            row.update(runtime_status='generated', generation_seconds=elapsed, duration_s=len(audio)/sample_rate, peak_absolute=float(np.abs(audio).max()), peak_cuda_bytes=torch.cuda.max_memory_allocated(), audio_sha256=digest(out/row['audio']))
        except Exception:
            row.update(runtime_status='failed', elapsed_seconds=time.perf_counter()-start, error=traceback.format_exc())
        with records.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
        print(json.dumps(row,ensure_ascii=True),flush=True)
