from pathlib import Path
import sys,runpy
import torch,soundfile as sf,torchaudio
root=Path.cwd();d=Path(__file__).parent
sys.path.insert(0,str(root/'.tools/ming-sft-local'))
def load(path,**kw):
 x,sr=sf.read(path,dtype='float32',always_2d=True)
 return torch.from_numpy(x.T.copy()),sr
torchaudio.load=load
sys.argv=['verify','--repo',str(root/'external/Ming-3.0-tts'),'--model',str(root/'models/Ming-3.0-tts-0.5b'),'--checkpoint',str(d/'B_best.pt'),'--reference',str(root/'audit/experimental_adaptation_native/audio/HSK5-3_Q13_U02.wav'),'--output',str(d/'本机边界42')]
runpy.run_path(str(d/'验证首次生成_GPU.py'),run_name='__main__')
