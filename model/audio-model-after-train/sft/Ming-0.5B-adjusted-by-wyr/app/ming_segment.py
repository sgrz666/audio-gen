"""Generate one Ming 0.5B exam segment on CPU with the project's fixed voice adapter."""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/Ming-3.0-tts"))
from ming_tts import MingTTS

REFERENCES = {
    "A": ("HSK4-1_Q01_U03", "不好意思,房间有点乱,我昨天刚搬过来,还没来得及收拾。"),
    "B": ("HSK5-3_Q13_U02", "这个演员把小说里的人物演活了简直跟我心目中的女主角一模一样。"),
    "C": ("HSK6-3_Q16_U01", "第二部分第十六到三十题请选出正确答案现在开始第十六到二十题。"),
}

def read_audio(path, **kwargs):
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(samples.T.copy()), rate

def apply_adapter(model, role):
    path = ROOT / "research/public_hsk/首尾缺字修复" / f"{role}_best.pt"
    saved = torch.load(path, map_location="cpu", weights_only=False)
    params = saved["trainable"]
    cfg = saved["config"]["lora"]
    weights = dict(model.named_parameters())
    with torch.no_grad():
        for key, value in params.items():
            if ".lora_B." in key:
                continue
            if ".lora_A." in key:
                target = key.split(".lora_A.")[0].replace("model.base_model.model.", "model.", 1) + ".weight"
                weight = weights[target]
                update = params[key.replace(".lora_A.", ".lora_B.")].float() @ value.float()
                weight.copy_(weight.float() + update.to(weight.device) * (cfg["lora_alpha"] / cfg["r"]))
            else:
                weights[key].copy_(value)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=list(REFERENCES))
    parser.add_argument("text")
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if not args.text.strip():
        parser.error("请输入片段文本")
    torch.set_num_threads(4)
    torchaudio.load = read_audio
    model = MingTTS(str(ROOT / "models/Ming-3.0-tts-0.5b"), device="cpu", text_normalization=False)
    extractor = model.spkemb_extractor
    def speaker(samples):
        with torch.autocast("cpu", enabled=False):
            return extractor(samples.float())
    model.spkemb_extractor = speaker
    apply_adapter(model.model, args.role)
    implementation = sys.modules[type(model.model).__module__]
    implementation.MAX_CACHE_LEN = 768
    progress = implementation.tqdm
    steps = {}
    def track(iterable, *a, **kw):
        steps["available"] = len(iterable)
        for step in progress(iterable, *a, **kw):
            steps["used"] = step + 1
            yield step
    implementation.tqdm = track
    sample_id, transcript = REFERENCES[args.role]
    reference = str(ROOT / "audit/experimental_adaptation_native/audio" / (sample_id + ".wav"))
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        model.prepare_prompt(reference, True)
        torch.manual_seed(args.seed)
        signal = model.synthesize(task="TTS", text=args.text, language_id="Chinese",
            prompt_wav_path=reference, prompt_text=transcript, use_spk_emb=True,
            raw_text=True, trim_silence=False, cfg=2., sigma=.25, temperature=0., max_decode_steps=1000)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".partial.wav")
    sf.write(tmp, signal.detach().float().numpy().ravel(), model.sample_rate)
    tmp.replace(args.output)
    receipt = dict(role=args.role, text=args.text, seed=args.seed, reference=sample_id,
        cache_limit=768, steps=steps, budget_reached=steps.get("used",0)>=steps.get("available",1001),
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_suffix(".json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding="utf8")

if __name__ == "__main__":
    main()

