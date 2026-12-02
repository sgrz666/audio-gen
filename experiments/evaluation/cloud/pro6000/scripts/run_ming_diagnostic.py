"""Bounded paired diagnostic; keep original outputs and instrument stopping without changing it."""
import hashlib,json,os,random,shutil,sys,time,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'external/Ming-3.0-tts'))
import numpy as np
import soundfile as sf
import torch
from ming_tts import MingTTS
P=R/'evaluation/ming_diagnostic_20261113';P.mkdir(exist_ok=True)
S=Path('/root/autodl-fs/hh2/results/ming_diagnostic_20261113');S.mkdir(parents=True,exist_ok=True)
raw=(R/'evaluation/expanded_20261113/cases.jsonl').read_bytes()
cases=[x for x in map(json.loads,raw.decode().splitlines()) if x['case_id']=='D001' or 51<=int(x['case_id'][1:])<=60]
refs=json.loads(Path('/root/autodl-fs/hh2/references/cloud_reference_manifest.json').read_text());ref=refs[0]
rp=Path('/root/autodl-fs/hh2/references')/ref['audio'];assert hashlib.sha256(rp.read_bytes()).hexdigest()==ref['sha256']
conditions=['clone_raw','clone_split','clone_no_spk','builtin_raw']
protocol={'cases':[x['case_id'] for x in cases],'seeds':[17,29,43],'conditions':conditions,'planned':len(cases)*3*4,'reference':ref,'case_source_sha256':hashlib.sha256(raw).hexdigest(),'cfg':2.,'sigma':.25,'temperature':0.,'max_decode_steps':1000,'trim_silence':False,'text_normalization':False,'split_max_length':24,'purpose':'Post-feedback development diagnostic, not independent validation. Split changes official frontend pipeline; no-spk retains acoustic prompt.','runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'shutdown_automatically':False}
pf=P/'protocol.json'
if pf.exists():assert json.loads(pf.read_text())==protocol
else:pf.write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
shutil.copy2(pf,S/pf.name)
model=MingTTS(str(R/'models/Ming-3.0-tts-0.5b'),device='cuda:0',text_normalization=False)
original=model.model.sample;trace=[]
def traced_sample(*args,**kwargs):
    n=0;stopped=False;frames=0
    for latent,stop in original(*args,**kwargs):
        n+=1;frames+=latent.shape[1];stopped=bool(stop)
        yield latent,stop
    trace.append({'steps':n,'latent_frames':frames,'stop_head_triggered':stopped,'termination':'stop_head' if stopped else 'decode_budget_or_max_steps','text':kwargs.get('text'),'max_decode_steps':kwargs.get('max_decode_steps')})
model.model.sample=traced_sample
for cond in conditions:
    d=P/cond;d.mkdir(exist_ok=True);sd=S/cond;sd.mkdir(exist_ok=True)
    (d/'config.json').write_text(json.dumps({**protocol,'condition':cond},ensure_ascii=False,indent=2));shutil.copy2(d/'config.json',sd/'config.json')
    records=d/'attempts.jsonl';done=set()
    if records.exists():done={(x['case_id'],x['seed']) for x in map(json.loads,records.read_text().splitlines())}
    for case in cases:
        for seed in protocol['seeds']:
            if (case['case_id'],seed) in done:continue
            trace.clear();name=f'{case["case_id"]}_seed{seed}.wav';rec={'case_id':case['case_id'],'text':case['text'],'category':case['category'],'seed':seed,'condition':cond,'audio':name,'quality_review_status':'pending'}
            kw={'task':'TTS','language_id':'Chinese','prompt_wav_path':str(rp),'prompt_text':ref['text'],'use_spk_emb':cond!='clone_no_spk'}
            if cond=='builtin_raw':kw={'task':'IP','controls':{'ip':'灵楷'},'use_zero_spk_emb':True}
            random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
            start=time.perf_counter()
            try:
                wav=model.synthesize(text=case['text'],raw_text=cond!='clone_split',max_length=24,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000,**kw).detach().float().cpu().numpy().reshape(-1)
                torch.cuda.synchronize();assert len(wav) and np.isfinite(wav).all()
                sf.write(d/name,wav,model.sample_rate,subtype='PCM_16');floatname=name.replace('.wav','_float.wav');sf.write(d/floatname,wav,model.sample_rate,subtype='FLOAT')
                decoded,sr=sf.read(d/name,dtype='float32');rawdecoded,_=sf.read(d/floatname,dtype='float32')
                assert len(decoded)==len(wav)==len(rawdecoded) and np.array_equal(wav,rawdecoded)
                rec.update(runtime_status='generated',generation_seconds=time.perf_counter()-start,duration_s=len(wav)/sr,stop_trace=list(trace),audio_sha256=hashlib.sha256((d/name).read_bytes()).hexdigest(),float_audio=floatname,float_sha256=hashlib.sha256((d/floatname).read_bytes()).hexdigest(),peak_absolute=float(np.abs(wav).max()),pcm_max_error=float(np.max(np.abs(decoded-wav))))
                for f in [name,floatname]:shutil.copy2(d/f,sd/f)
            except Exception:rec.update(runtime_status='failed',error=traceback.format_exc(),stop_trace=list(trace))
            with records.open('a') as f:f.write(json.dumps(rec,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
            shutil.copy2(records,sd/records.name)
            print(json.dumps(rec,ensure_ascii=False),flush=True)
            if rec['runtime_status']=='failed':break
        else:continue
        break
(P/'completed.json').write_text(json.dumps({'finished_unix':time.time(),'conditions':conditions,'quality_pending':True}));shutil.copy2(P/'completed.json',S/'completed.json')
