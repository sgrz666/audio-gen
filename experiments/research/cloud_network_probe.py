import requests,time,json
url='https://hf-mirror.com/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/resolve/0c0e3051f131929182e2c023b9537f8b1c68adfe/model.safetensors'
s=requests.Session();s.trust_env=False;t=time.monotonic()
try:
 r=s.get(url,headers={'Range':'bytes=0-1048575'},timeout=(10,20),stream=True)
 b=next(r.iter_content(1048576));print(json.dumps({'status':r.status_code,'bytes':len(b),'seconds':time.monotonic()-t,'content_range':r.headers.get('Content-Range')}));r.close()
except Exception as e: print(type(e).__name__,str(e)[:150])
