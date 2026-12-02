from huggingface_hub import HfApi
import json
api=HfApi()
for repo in ['OpenMOSS-Team/MOSS-TTS-v1.5','OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5','OpenMOSS-Team/MOSS-Audio-Tokenizer-v2','Qwen/Qwen3-TTS-12Hz-1.7B-Base']:
 try:
  info=api.model_info(repo,files_metadata=True)
  print(json.dumps({'repo':repo,'revision':info.sha,'GB':sum(x.size or 0 for x in info.siblings)/1e9}),flush=True)
 except Exception as e: print(type(e).__name__,str(e)[:200],flush=True)
