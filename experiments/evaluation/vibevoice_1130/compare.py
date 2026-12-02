from pathlib import Path
import json,os,sys,time
p=Path(__file__).resolve().parent
sys.path.insert(0,str(p/'scheduler_deps'))
# Use the project's installed Transformers with native VibeVoice support.
os.environ['HF_HOME']=str(p/'cache')
os.environ.setdefault('HF_ENDPOINT','https://hf-mirror.com')
from transformers import AutoProcessor,AutoModelForTextToWaveform,set_seed
import torch
torch.set_num_threads(4)
model_id='vibevoice/VibeVoice-1.5B-hf'
proc=AutoProcessor.from_pretrained(model_id)
model=AutoModelForTextToWaveform.from_pretrained(model_id,dtype=torch.bfloat16).eval()
root=p.parents[1]
refs={r['role']:r for r in json.loads((root/'evaluation/六等级候选模型复测/cloud1129/cloud_reference_manifest.json').read_text(encoding='utf8'))}
cases=[json.loads(s) for s in (root/'delivery/云端保全与集中训练/tiny_holdout.jsonl').read_text(encoding='utf8').splitlines()]
for case in cases:
 if case['group']=='historical_paper':continue
 out=p/(case['case_id']+'.wav')
 if out.exists():continue
 path=root/'audit/experimental_adaptation_native/audio'/refs[case['category']]['audio']
 assert path.is_file()
 req=[{'role':'0','content':[{'type':'text','text':case['text']},{'type':'audio','url':str(path)}]}]
 set_seed(case['seed'])
 prompt=proc.apply_chat_template(req,tokenize=False,add_generation_prompt=True)
 import soundfile as sf, math
 from scipy.signal import resample_poly
 x,sr=sf.read(path,dtype="float32");target=proc.feature_extractor.sampling_rate
 if x.ndim==2:x=x.mean(axis=1)
 g=math.gcd(sr,target);x=resample_poly(x,target//g,sr//g)
 inputs=proc(text=[prompt],audio=[x],return_tensors="pt",sampling_rate=target).to(model.device,model.dtype)
 t=time.monotonic()
 with torch.inference_mode():audio=model.generate(**inputs,max_new_tokens=700)
 proc.save_audio(audio,str(out))
 with (p/'results.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(dict(**case,elapsed=time.monotonic()-t),ensure_ascii=False)+'\n')



