"""CPU-only fixed-reference benchmark for the existing six-level listening set."""
import ast
import csv
import hashlib
import json
import os
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
from kittenml import KittenTTS
import soundfile as sf
import torch

root = Path(__file__).resolve().parents[1]
source = next((root / "research/public_hsk").rglob("六等级24题首次验收/题本.json"))
cases = json.loads(source.read_text(encoding="utf8"))
refs = next(ast.literal_eval(n.value) for n in ast.parse((root / "app/ming_segment.py").read_text(encoding="utf8")).body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id=="REFERENCES" for t in n.targets))
out = root / "evaluation/kitten2_cpu"
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
model = KittenTTS("KittenML/kitten-tts-2", device="cpu")
for label, role, text in cases:
    wav = out / (label + ".wav")
    meta = wav.with_suffix(".json")
    if meta.exists() and wav.exists() and json.loads(meta.read_text(encoding="utf8"))["sha256"] == hashlib.sha256(wav.read_bytes()).hexdigest():
        continue
    ref, transcript = refs[role]
    reference = root / "audit/experimental_adaptation_native/audio" / (ref + ".wav")
    torch.manual_seed(17)
    started = time.perf_counter()
    audio = model.generate(text, reference=str(reference), reference_text=transcript)
    elapsed = time.perf_counter() - started
    sf.write(wav, audio, model.sample_rate)
    meta.write_text(json.dumps(dict(role=role,text=text,reference=ref,seed=17,device="cpu",seconds=elapsed,duration=len(audio)/model.sample_rate,sha256=hashlib.sha256(wav.read_bytes()).hexdigest()),ensure_ascii=False),encoding="utf8")
