"""Experimental Tiny supervised acoustic-head tuning; no changes to the base checkpoint."""
import hashlib,json,os,random,sys,time
from pathlib import Path
import torch
import soundfile as sf
root=Path('/root/autodl-tmp/hh2')
base=root/'cloud1129'
out=root/'tiny_lora_1129'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'external/Ming-3.0-tts'))
from ming_tiny.api import MingTinyTTS
weights=Path('/root/autodl-fs/hh2/models/inclusionAI__Ming-3.0-tts-tiny')
api=MingTinyTTS.from_pretrained(str(weights),device='cuda:0',dtype='bf16',moe_backend='auto',runtime_state_dtype='auto',text_normalization=False)
net=api.engine.model.eval()
net.requires_grad_(False)
head=net.flowloss.cfm.model.final_layer.linear
head.float().requires_grad_(True)
torch.manual_seed(1129)
cond_proj=net.flowloss.cfm.model.c_embedder.cond_embedder
down=torch.nn.Linear(cond_proj.in_features,8,bias=False,device='cuda',dtype=torch.float32)
up=torch.nn.Linear(8,cond_proj.out_features,bias=False,device='cuda',dtype=torch.float32)
torch.nn.init.zeros_(up.weight)
def low_rank_condition(module,args,result):
    return result+up(down(args[0].float())).to(result.dtype)
cond_proj.register_forward_hook(low_rank_condition)
head=torch.nn.ModuleDict({'output':head,'down':down,'up':up})
initial={k:v.detach().clone() for k,v in head.state_dict().items()}
refs={r['role']:r for r in map(dict,json.loads((base/'cloud_reference_manifest.json').read_text()))}
data=list(map(json.loads,(root/'data/experimental_adaptation_native/manifest.jsonl').read_text().splitlines()))
cases=list(map(json.loads,(base/'cases.jsonl').read_text().splitlines()))
patch=int(net.config.tts_config['patch_size'])
history=int(net.config.tts_config['history_size'])
class PrefixReady(Exception):pass
def features(row,role):
    ref=refs[role];capture={}
    def save_prompt(module,args):capture['prompt']=args[0].reshape(-1,args[0].shape[-1])
    def intercept(module,args,kwargs):
        capture['prefix']=kwargs['inputs_embeds']
        raise PrefixReady
    a=net.linear_proj_audio.register_forward_pre_hook(save_prompt)
    b=net.model.register_forward_pre_hook(intercept,with_kwargs=True)
    try:
        try:api.generate(task='seed',text=row['text'],prompt_wav=str(base/ref['audio']),prompt_text=ref['text'],target_language='Chinese',seed=17,raw_text=True)
        except PrefixReady:pass
    finally:a.remove();b.remove()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        path=Path(row['audio']);assert hashlib.sha256(path.read_bytes()).hexdigest()==row['original_sha256']
        x=api.engine.extract_prompt_waveform(str(path)).cuda()
        latent,_=net.audio.encode_latent(x,torch.tensor([x.size(1)],device='cuda'))
        # Prompt alignment may pad the waveform. Exclude frames beyond the original duration.
        frames=min(latent.shape[1],int(__import__('math').ceil(row['duration_s']*api.sample_rate/net.audio.config.enc_kwargs['input_dim']/(net.audio.config.patch_size if net.audio.config.patch_size>0 else 1))))
        target=latent.reshape(-1,patch,latent.size(-1))
        n=(frames+patch-1)//patch
        target=target[:n]
        prefix=capture['prefix']
        embeds=torch.cat([prefix,net.linear_proj_audio(target[:-1]).reshape(1,n-1,-1)],dim=1) if n>1 else prefix
        hidden=net.model.model(inputs_embeds=embeds,use_cache=False,return_dict=True).last_hidden_state
        cond=hidden[0,prefix.size(1)-1:][:,None].contiguous()
        h=latent.new_zeros(history,latent.size(-1))
        prompt=capture.get('prompt')
        if prompt is not None:
            amount=min(history,len(prompt));h[-amount:]=prompt[-amount:]
        past=torch.cat([h,target.reshape(-1,latent.size(-1))[:-patch]])
        histories=past.unfold(0,history,patch).permute(0,2,1).contiguous()
        mask=(torch.arange(n*patch,device='cuda')<frames).reshape(n,patch)
        return cond.detach(),target.detach(),histories.detach(),mask
def objective(features,seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    c,t,h,m=features
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return net.flowloss.cfm(cond=c,target=t,latent_history=h,mask=m,patch_size=patch)
def checkpoint(path,obj):
    tmp=path.with_suffix('.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def generate(folder,role):
    ref=refs[role]
    for c in cases:
        if c['category']!=role:continue
        wav=folder/(c['case_id']+'.wav')
        if wav.exists():continue
        result=api.generate(task='seed',text=c['text'],prompt_wav=str(base/ref['audio']),prompt_text=ref['text'],target_language='Chinese',seed=17,raw_text=True,trim_silence=False,cfg_scale=2.,sigma=.25,temperature=0.,flow_steps=10,max_decode_steps=1000)
        y=result.waveform.detach().float().cpu().reshape(-1)
        assert y.numel() and torch.isfinite(y).all()
        sf.write(str(wav)+'.tmp',y.numpy(),api.sample_rate,format='WAV',subtype='PCM_16');os.replace(str(wav)+'.tmp',wav)
for role,cluster in [('B','0'),('C','2'),('A','1')]:
    folder=out/role;folder.mkdir(exist_ok=True)
    head.load_state_dict(initial)
    if '--evaluate' in sys.argv:
        saved=torch.load(folder/'candidate.pt',weights_only=True)
        head.load_state_dict(saved['head']);generate(folder,role);continue
    opt=torch.optim.AdamW(head.parameters(),lr=1e-5,weight_decay=0)
    subset=[r for r in data if str(r['cluster'])==cluster and r['sample_id'] not in {Path(ref['audio']).stem for ref in refs.values()}]
    train=sorted((r for r in subset if r['split']=='train'),key=lambda r:r['sample_id']);random.Random(1129).shuffle(train)
    valid=[features(r,role) for r in subset if r['split']=='validation']
    def validate():
        with torch.no_grad():return sum(float(objective(f,7000+i)) for i,f in enumerate(valid))/len(valid)
    best=float('inf');step=0;state=folder/'resume.pt'
    if state.exists():
        saved=torch.load(state,weights_only=True);head.load_state_dict(saved['head']);opt.load_state_dict(saved['optimizer']);step=saved['step'];best=saved['best']
    else:
        print('BASE',role,len(train),validate(),flush=True)
    for i,r in enumerate(train[step:],step+1):
        opt.zero_grad(set_to_none=True);loss=objective(features(r,role),8700+i);loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);assert torch.isfinite(loss) and grad>0
        opt.step()
        if i%10==0 or i==1:print('STEP',role,i,len(train),float(loss),float(grad),flush=True)
        if i in (max(1,len(train)//2),len(train)):
            v=validate()
            if v<best:
                best=v;checkpoint(folder/'candidate.pt',dict(head=head.state_dict(),step=i,validation_loss=v,role=role,base_revision='4715ef5a2f02901f75687d538b6920fd0dd11e6b',module='output plus rank8 residual on flowloss.cfm.model.c_embedder.cond_embedder'))
            print('VALID',role,i,v,flush=True)
        if i%25==0 or i==len(train) or i==1:
            checkpoint(state,dict(head=head.state_dict(),optimizer=opt.state_dict(),step=i,best=best))
