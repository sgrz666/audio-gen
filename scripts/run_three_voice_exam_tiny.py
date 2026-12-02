"""Generate a three-voice Tiny exam from the project's ordered 题本.json."""
import argparse
import hashlib
import json
import sys
import tempfile
import wave
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("paper", type=Path)
parser.add_argument("output", type=Path, help="New directory for this edition")
parser.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/hh2"))
parser.add_argument("--weights", type=Path, default=Path("/root/autodl-fs/hh2/models/inclusionAI__Ming-3.0-tts-tiny"))
parser.add_argument("--check-paper", action="store_true")
parser.add_argument("--tones", type=Path, help="JSON mapping from segment ID to Chinese tone")
args = parser.parse_args()
tasks = json.loads(args.paper.read_text(encoding="utf-8-sig"))
if not tasks or any(len(row)!=3 or row[1] not in ("A","B","C") or not row[2].strip() for row in tasks):
    parser.error("Expected ordered [id, role, text] rows")
if len({row[0] for row in tasks}) != len(tasks):
    parser.error("Duplicate segment IDs")
tones = json.loads(args.tones.read_text(encoding="utf-8-sig")) if args.tones else {}
if not isinstance(tones, dict) or not set(tones).issubset({r[0] for r in tasks}):
    parser.error("Unknown segment ID in tones")
if any(not isinstance(t,str) or not t.strip() for t in tones.values()):
    parser.error("Expected a nonempty tone description")
if any(t not in {"中性","悲伤","愤怒","高兴","惊讶","恐惧","厌恶"} for t in tones.values()):
    parser.error("Use one of the seven documented emotion labels")
if args.check_paper:
    print(len(tasks), "segments", sorted({row[1] for row in tasks}))
    sys.exit(0)
if args.output.exists():
    parser.error("Choose a new output directory")
import numpy as np
import torch
import pynini
import inflect
sys.path.insert(0, str(args.root/"external/Ming-3.0-tts"))
from ming_tiny.api import MingTinyTTS

base = args.root/"cloud1129"
refs = {r["role"]:r for r in json.loads((base/"cloud_reference_manifest.json").read_text())}
api = MingTinyTTS.from_pretrained(str(args.weights), device="cuda:0", dtype="bf16", text_normalization=True)
head = api.engine.model.flowloss.cfm.model.final_layer.linear.float()
states = {}
for role in {row[1] for row in tasks}:
    state = torch.load(args.root/"tiny_training_1129"/role/"candidate.pt", map_location="cpu", weights_only=True)
    if state["role"] != role or hashlib.sha256((base/refs[role]["audio"]).read_bytes()).hexdigest()!=refs[role]["sha256"]:
        raise ValueError("Role or reference mismatch: "+role)
    states[role] = state["head"]
args.output.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
    stage = Path(tmp)/"paper"
    stage.mkdir()
    timeline = []
    with wave.open(str(stage/"三音色样卷.wav"), "wb") as audio, torch.inference_mode():
        sr = api.sample_rate
        audio.setparams((1,2,sr,0,"NONE","not compressed"))
        for i,(key,role,text) in enumerate(tasks):
            head.load_state_dict(states[role])
            ref = refs[role]
            tone = tones.get(key)
            if tone in {"中性","悲伤","愤怒","高兴","惊讶","恐惧","厌恶"}:
                control = dict(task="emotion",emotion=tone)
            else:
                control = dict(task="seed",prompt_text=ref["text"],target_language="Chinese")
            result = api.generate(**control,text=text,prompt_wav=str(base/ref["audio"]),
                                  seed=17,raw_text=False,max_length=24,trim_silence=False)
            parts = getattr(result,"segments",None) or [result]
            buffers = []
            boundaries = []
            for part in parts:
                raw = part.waveform.detach().float().cpu().numpy().reshape(-1)
                if not raw.size or not np.isfinite(raw).all() or not part.stopped:
                    raise RuntimeError(f"Invalid or unfinished segment: {key}")
                # Only remove samples that would encode to zero in this PCM16 file.
                audible = np.flatnonzero(np.rint(raw * 32768))
                if not audible.size:
                    raise RuntimeError(f"Silent fragment: {key}")
                stop = min(len(raw), int(audible[-1]) + 1 + round(sr * 0.15))
                boundaries.append(dict(raw_samples=len(raw), kept_samples=stop,
                                       start_sample=sum(len(b) for b in buffers)))
                buffers.append(raw[:stop])
            x = np.concatenate(buffers)
            timeline.append(dict(id=key, role=role, text=text, tone=tone, task=control["task"], start=audio.tell()/sr, seconds=x.size/sr, fragments=len(parts), boundaries=boundaries))
            audio.writeframes(np.clip(np.rint(x*32768),-32768,32767).astype("<i2").tobytes())
            audio.writeframes(bytes(2*round(sr*(0.5 if i%2==0 else 2))))
    (stage/"播放时间线.json").write_text(json.dumps(timeline,ensure_ascii=False,indent=2),encoding="utf8")
    stage.rename(args.output)

