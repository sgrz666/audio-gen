import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
root=Path('/root/autodl-tmp/hh2');base=root/'cloud1129';out=root/'tiny_training_1129'
sys.path.insert(0,str(root/'external/Ming-3.0-tts'))
from ming_tiny.api import MingTinyTTS
weights='/root/autodl-fs/hh2/models/inclusionAI__Ming-3.0-tts-tiny'
api=MingTinyTTS.from_pretrained(weights,device='cuda:0',dtype='bf16',moe_backend='auto',runtime_state_dtype='auto',text_normalization=False)
head=api.engine.model.flowloss.cfm.model.final_layer.linear
initial={k:v.detach().clone() for k,v in head.state_dict().items()}
refs={r['role']:r for r in json.loads((base/'cloud_reference_manifest.json').read_text())}
rows=list(map(json.loads,(root/'tiny_holdout.jsonl').read_text().splitlines()))

import traceback
folder=out/'split_only_replay'
folder.mkdir(exist_ok=True)
role='A'
head.float().load_state_dict(torch.load(out/role/'candidate.pt',weights_only=True)['head'])
ref=refs[role]
short=next(r['text'] for r in rows if r['category']==role and r['group']!='historical_paper')
paper=[r for r in rows if r['group']=='historical_paper']
# Per-segment durations come from the same checkpoint and fixed seed.
prior={r['case_id']:r for r in map(json.loads,(out/'holdout_sft/run.jsonl').read_text().splitlines())}
for limit in [253.86]:
    picked=[]; nominal=0.
    if limit:
        for i in range(256):
            row=paper[i%len(paper)]
            picked.append(row['text'])
            nominal+=prior[row['case_id']]['seconds']
            if nominal>=limit:break
    text=''.join(picked) if limit else short
    record=dict(role=role,text=text,seed=17,target_seconds=limit,segment_duration_estimate=nominal,
                input_segments=len(picked) if limit else 1,decode_budget=6000)
    try:
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
        result=api.generate(task='seed',text=text,prompt_wav=str(base/ref['audio']),prompt_text=ref['text'],
            target_language='Chinese',seed=17,raw_text=False,trim_silence=False,max_length=24,cfg_scale=2.,sigma=.25,temperature=0.,flow_steps=10,max_decode_steps=6000,
            )
        torch.cuda.synchronize();elapsed=time.monotonic()-start
        y=result.waveform.detach().float().cpu().reshape(-1).numpy()
        assert np.isfinite(y).all() and len(y)
        path=folder/('single_'+str(limit)+'.wav')
        sf.write(str(path)+'.tmp',y,api.sample_rate,format='WAV',subtype='PCM_16');Path(str(path)+'.tmp').replace(path)
        record['fragment_status']=[dict(stopped=bool(part.stopped),seconds=part.waveform.shape[-1]/api.sample_rate) for part in (getattr(result,'segments',None) or [result])]
        record.update(stopped=bool(result.stopped), fragment_count=len(getattr(result,'segments',None) or [result]),seconds=len(y)/api.sample_rate,elapsed=elapsed,peak_bytes=torch.cuda.max_memory_allocated(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    except Exception:
        record['error']=traceback.format_exc();torch.cuda.empty_cache()
    with (folder/'single_request_results.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(record,ensure_ascii=False)+'\n')



