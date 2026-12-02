from pathlib import Path
import sys,os,json
os.environ['CUDA_VISIBLE_DEVICES']=''
root=Path.cwd();d=Path(__file__).parent
sys.path.insert(0,str(root/'external/Ming-3.0-tts'))
import torch,soundfile as sf
from ming_tts import MingTTS
torch.set_num_threads(4)
m=MingTTS(str(root/'models/Ming-3.0-tts-0.5b'),device='cpu',text_normalization=False)
ref=str(root/'audit/experimental_adaptation_native/audio/HSK5-3_Q13_U02.wav')
import tarfile,hashlib,shutil,torchaudio
archive=Path(r"C:/Users/dragoncat/.codex/visualizations/2026/11/11/01a1c948-0318-7181-bfff-c3b515fcd6b5/emergency_backup/trained_models/ming05_cluster0_verified.tar.gz")
cache=d/'B_best.pt'
if not cache.exists():
 with tarfile.open(archive) as tar:
  member=next(t for t in tar if Path(t.name).name=='best.pt')
  with cache.open('wb') as dest:shutil.copyfileobj(tar.extractfile(member),dest)
assert hashlib.file_digest(cache.open('rb'),'sha256').hexdigest()=='d8ae04dc2df63ce889d0a1eac0c4eb30c4802314f1a07ffb006079b868470a96'
saved=torch.load(cache,map_location='cpu',weights_only=False);params=saved['trainable'];cfg=saved['config']['lora'];weights=dict(m.model.named_parameters());seen=set()
with torch.no_grad():
 for k,t in params.items():
  if k in seen:continue
  if '.lora_B.' in k:continue
  if '.lora_A.' in k:
   kb=k.replace('.lora_A.','.lora_B.');target=k.split('.lora_A.')[0].replace('model.base_model.model.','model.',1)+'.weight';w=weights[target];w.copy_(w.float()+(params[kb].float()@t.float())*(cfg['lora_alpha']/cfg['r']));seen.add(kb)
  else:weights[k].copy_(t)
  seen.add(k)
assert seen==set(params)
del saved,params,weights
def load_wav(path,**kwargs):
 x,sr=sf.read(path,dtype='float32',always_2d=True);return torch.from_numpy(x.T.copy()),sr
torchaudio.load=load_wav
original_spk=m.spkemb_extractor
def speaker(x):
 with torch.autocast("cpu",enabled=False): return original_spk(x.float())
m.spkemb_extractor=speaker
# Fixed tests for a boundary between the reference transcript and the next utterance.
for variant,text,seed in [('边界','啊,忘在抽屉里了多亏你提醒我,不然就糟了',29),('边界','啊,忘在抽屉里了多亏你提醒我,不然就糟了',43),('新题啊','啊，车到了。',29),('新题嗯','嗯，我知道了。',43),('新题喂','喂，你听得清吗？',29),('新题小','小李今天值班。',43),('普通句','明天九点集合。',29)]:
  torch.manual_seed(17);
  with torch.autocast("cpu",dtype=torch.bfloat16): m.prepare_prompt(ref,True)
  torch.manual_seed(seed)
  with torch.autocast("cpu",dtype=torch.bfloat16): a=m.synthesize(task='TTS',text=text,language_id='Chinese',prompt_wav_path=ref,prompt_text='这个演员把小说里的人物演活了简直跟我心目中的女主角一模一样。',use_spk_emb=True,raw_text=True,trim_silence=False,cfg=2.,sigma=.25,temperature=0.,max_decode_steps=1000)
  sf.write(d/f'微调CPU_{variant}_{seed}.wav',a.detach().float().numpy().ravel(),m.sample_rate)



