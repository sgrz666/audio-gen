from pathlib import Path
import os,sys,json,tarfile,shutil,subprocess
root=Path.cwd();d=Path(__file__).resolve().parent
r=Path(r'C:/Users/dragoncat/.codex/visualizations/2026/11/11/01a1c948-0318-7181-bfff-c3b515fcd6b5/emergency_backup')
if len(sys.argv)==1:
 for role in ['C','A','B']:subprocess.run([sys.executable,__file__,role],check=True)
 raise SystemExit
role=sys.argv[1];k={'A':1,'B':0,'C':2}[role]
prefix=r/f'trained_models/ming05_cluster{k}_verified';manifest=json.loads(Path(str(prefix)+'.json').read_text())['manifest']['files'];expected=next(x['sha256'] for x in manifest if Path(x['path']).name=='best.pt')
ck=d/(role+'_best.pt')
if not ck.exists():
 with tarfile.open(str(prefix)+'.tar.gz') as z:
  entry=next(i for i in z if Path(i.name).name=='best.pt')
  with ck.open('wb') as out:shutil.copyfileobj(z.extractfile(entry),out)
ref=json.loads((r/f'adaptation_evaluation/ming05/cluster_{k}/adapted/config.json').read_text(encoding='utf8'))['reference'];rp=root/'audit/experimental_adaptation_native/audio'/(ref['sample_id']+'.wav')
import hashlib
h=hashlib.sha256(rp.read_bytes()).hexdigest()
import torch,torchaudio,soundfile as sf
torch.set_num_threads(2)
def load(path,**kw):
 x,sr=sf.read(path,dtype='float32',always_2d=True);return torch.from_numpy(x.T.copy()),sr
torchaudio.load=load;sys.path.insert(0,str(root/'.tools/ming-sft-local'))
s=(d/'验证首次生成_GPU.py').read_text(encoding='utf-8-sig')
s=s.replace('d8ae04dc2df63ce889d0a1eac0c4eb30c4802314f1a07ffb006079b868470a96',expected).replace('b3897638c2174e333a7a9cac7ee0aebb61ed1e331c7915bb4dd874548b02e8b0',h)
s=s.replace("ref='这个演员把小说里的人物演活了简直跟我心目中的女主角一模一样'","ref="+repr(ref['text'].removesuffix('。')))
s=s.replace('for i,t in enumerate(cases):',"cases.append('小女儿今年几岁?')\nfor i,t in enumerate(cases):"+("\n if i!=7:continue" if role=='B' else ''))
sys.argv=['verify','--repo',str(root/'external/Ming-3.0-tts'),'--model',str(root/'models/Ming-3.0-tts-0.5b'),'--checkpoint',str(ck),'--reference',str(rp),'--output',str(d/('首次验证_'+role))]
exec(compile(s,'role_experiment','exec'))
