"""Experimental Tiny supervised acoustic-head tuning; no changes to the base checkpoint."""
import hashlib,json,os,random,sys,time
from pathlib import Path
import torch
import soundfile as sf
root=Path('/root/autodl-tmp/hh2')
base=root/'cloud1129'
out=root/'tiny_training_1129'
out.mkdir(exist_ok=True)
sys.path.insert(0,str(root/'external/Ming-3.0-tts'))
from ming_tiny.api import MingTinyTTS
weights=Path('/root/autodl-fs/hh2/models/inclusionAI__Ming-3.0-tts-tiny')
api=MingTinyTTS.from_pretrained(str(weights),device='cuda:0',dtype='bf16',moe_backend='auto',runtime_state_dtype='auto',text_normalization=False)
net=api.engine.model.eval()
net.requires_grad_(False)
head=net.flowloss.cfm.model.final_layer.linear
head.float().requires_grad_(True)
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

results=[]
for role,cluster in [('B','0'),('C','2'),('A','1')]:
    path=out/role/'resume.pt'
    saved=torch.load(path,weights_only=True)
    row=next(r for r in data if r['split']=='train' and r['cluster']==cluster and r['sample_id']!=Path(refs[role]['audio']).stem)
    feat=features(row,role)
    copies=[]
    for _ in range(2):
        state=torch.load(path,weights_only=True)
        head.load_state_dict(state['head']);opt=torch.optim.AdamW(head.parameters(),lr=1e-5,weight_decay=0)
        opt.load_state_dict(state['optimizer']);opt.zero_grad(set_to_none=True)
        loss=objective(feat,91129);loss.backward();grad=torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True);opt.step()
        copies.append({k:v.detach().cpu().clone() for k,v in head.state_dict().items()})
    assert all(torch.equal(v,copies[1][k]) for k,v in copies[0].items())
    delta=max((v-saved['head'][k].cpu()).abs().max().item() for k,v in copies[0].items())
    assert delta>0
    results.append(dict(role=role,resumed_step=saved['step']+1,loss=float(loss.detach()),grad=float(grad),max_abs_update=delta,two_reloads_equal=True))
(out/'恢复续训验证.json').write_text(json.dumps(results,indent=2))
