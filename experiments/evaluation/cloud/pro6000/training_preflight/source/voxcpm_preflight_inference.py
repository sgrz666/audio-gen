"""Verify saved engineering adapter loading and inference, not adaptation quality."""
import hashlib,json,time
from pathlib import Path
import numpy as np,soundfile as sf,torch
from safetensors.torch import load_file
from voxcpm import VoxCPM
from voxcpm.model.voxcpm2 import LoRAConfig
P=Path('/root/autodl-fs/hh2/results/voxcpm_training_preflight')
assert json.loads((P/'resume_report.json').read_text())['status']=='completed'
checkpoint=P/'checkpoints/latest';cfg=json.loads((checkpoint/'lora_config.json').read_text())['lora_config']
engine=VoxCPM.from_pretrained('/root/autodl-fs/hh2/models/openbmb__VoxCPM2',load_denoiser=False,optimize=False,lora_config=LoRAConfig(**cfg))
loaded,skipped=engine.load_lora(str(checkpoint));assert loaded and not skipped
saved=load_file(str(checkpoint/'lora_weights.safetensors'));actual=engine.tts_model.state_dict()
for key,tensor in saved.items():assert key in actual and torch.equal(actual[key].detach().cpu(),tensor.to(dtype=actual[key].dtype))
torch.manual_seed(17);np.random.seed(17);start=time.perf_counter()
wav=engine.generate(text='这是训练链路验证，不代表音色适配已经完成。',cfg_value=2.,inference_timesteps=10)
assert len(wav)>0 and np.isfinite(wav).all();sf.write(P/'engineering_load_check.wav',wav,engine.tts_model.sample_rate)
report={'status':'completed','loaded_keys':len(loaded),'skipped_keys':len(skipped),'saved_tensors_verified':len(saved),'duration_s':len(wav)/engine.tts_model.sample_rate,'generation_seconds':time.perf_counter()-start,'audio_sha256':hashlib.sha256((P/'engineering_load_check.wav').read_bytes()).hexdigest(),'scope':'Engineering adapter load/inference only; not a trained speaker or quality evaluation'}
(P/'inference_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
