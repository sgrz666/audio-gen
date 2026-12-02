"""Resample audited source WAVs on CPU for candidate emotion labels, preserving originals."""
import hashlib,io,json,sys,tarfile,wave,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'.local_packages'))
import numpy as np
from scipy.signal import resample_poly
from math import gcd
P=R/'audit/emotion_inputs';P.mkdir(exist_ok=True);(P/'audio').mkdir(exist_ok=True)
rows=[json.loads(x) for x in (R/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines()];out=[]
for archive in sorted({x['archive'] for x in rows}):
    with zipfile.ZipFile(R/archive) as z:
        lookup={}
        for name in z.namelist():
            if name.endswith('/metadata/samples.jsonl'):
                prefix=name.rsplit('/metadata/',1)[0]+'/'
                for x in map(json.loads,z.read(name).decode('utf-8-sig').splitlines()):lookup[x['sample_id']]=prefix+x['audio_path']
        for row in [x for x in rows if x['archive']==archive]:
            dest=P/'audio'/(row['sample_id']+'.wav');data=z.read(lookup[row['sample_id']]);assert hashlib.sha256(data).hexdigest()==row['computed_sha256']
            if not dest.exists():
                with wave.open(io.BytesIO(data)) as w:
                    sr=w.getframerate();ch=w.getnchannels();assert w.getsampwidth()==2
                    x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(np.float32)/32768
                if ch>1:x=x.reshape(-1,ch).mean(axis=1)
                g=gcd(sr,16000);y=resample_poly(x,16000//g,sr//g);pcm=np.clip(np.rint(y*32768),-32768,32767).astype('<i2')
                with wave.open(str(dest),'wb') as w:w.setnchannels(1);w.setsampwidth(2);w.setframerate(16000);w.writeframes(pcm.tobytes())
            with wave.open(str(dest)) as w:duration=w.getnframes()/w.getframerate()
            out.append({'sample_id':row['sample_id'],'exam_key':row['exam_key'],'level':row['level'],'audio':'audio/'+dest.name,'input_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'original_sha256':row['computed_sha256'],'duration_s':duration,'original_technical_checks':row['checks'],'short_utterance_review':duration<2,'label_status':'candidate_only','training_ready':False})
    print(json.dumps({'prepared':len(out),'total':len(rows)}),flush=True)
(P/'manifest.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in out),encoding='utf-8')
(P/'preprocessing.json').write_text(json.dumps({'input_manifest_sha256':hashlib.sha256((R/'audit/manifest.jsonl').read_bytes()).hexdigest(),'samples':len(out),'sample_rate':16000,'channels':1,'pcm_bits':16,'resampler':'scipy.signal.resample_poly','boundary':'Full source clip, no denoise/trim; emotion labels are candidates only'},indent=2),encoding='utf-8')
target=P.parent/'emotion_inputs.tar.gz'
with tarfile.open(target,'w:gz') as tar:tar.add(P,arcname='emotion_inputs')
receipt={'archive':str(target),'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'samples':len(out)}
target.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print(json.dumps(receipt),flush=True)
