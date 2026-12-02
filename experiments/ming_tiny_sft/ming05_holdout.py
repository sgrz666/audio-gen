"""Generate one Ming 0.5B exam segment on CPU with the project's fixed voice adapter."""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path


import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = Path('/root/autodl-tmp/hh2')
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
    path = Path('/root/autodl-fs/hh2/results/experimental_adaptation/ming05')/('cluster_'+{'A':'1','B':'0','C':'2'}[role])/'best.pt'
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


out=ROOT/'tiny_training_1129/ming05_holdout';out.mkdir(exist_ok=True)
cases=[json.loads(l) for l in (ROOT/'tiny_holdout.jsonl').read_text().splitlines()]
torchaudio.load=read_audio
for role,(sid,reftext) in REFERENCES.items():
    model=MingTTS(str(ROOT/'models/Ming-3.0-tts-0.5b'),device='cuda',text_normalization=False)
    apply_adapter(model.model,role)
    implementation=sys.modules[type(model.model).__module__];implementation.MAX_CACHE_LEN=768
    ref=str(ROOT/'cloud1129'/(sid+'.wav'))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        random.seed(17);np.random.seed(17);torch.manual_seed(17)
        model.prepare_prompt(ref,True)
        for r in cases:
            if r['category']!=role or r['group']=='historical_paper':continue
            path=out/(r['case_id']+'.wav')
            if path.exists():continue
            torch.manual_seed(r['seed']);torch.cuda.manual_seed_all(r['seed'])
            signal=model.synthesize(task='TTS',text=r['text'],language_id='Chinese',prompt_wav_path=ref,prompt_text=reftext,use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000)
            x=signal.detach().float().cpu().numpy().ravel();assert x.size and np.isfinite(x).all()
            sf.write(str(path)+'.tmp',x,model.sample_rate,format='WAV');os.replace(str(path)+'.tmp',path)
            with (out/'run.jsonl').open('a') as f:f.write(json.dumps(dict(**r,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))+'\n')
    del model;torch.cuda.empty_cache()
