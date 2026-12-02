"""Select a same-model take with two complete matching transcripts; otherwise hold."""
from pathlib import Path
from collections import defaultdict,Counter
import json,csv,hashlib,shutil,sys,wave
def norm(text):
    return ''.join(c.lower() for c in text if c.isalnum())
def choose(takes):
    for x in sorted(takes,key=lambda x:x['seed']):
        ref=norm(x['intended_text'])
        if ref and all(norm(x.get(field) or '')==ref for field in ('qwen_transcript','sensevoice_transcript')):
            return x
def run(root,out):
    groups=defaultdict(list)
    for line in (root/'independent_review/records.jsonl').read_text(encoding='utf8').splitlines():
        x=json.loads(line)
        if x['category']=='held_out_exam_test' and (x['model_condition'],x['state']) in [('ming05','adapted'),('mingtiny','base')]:
            groups[x['model_condition'],x['cluster'],x['case_id']].append(x)
    counts=Counter()
    with (out/'筛选记录.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['模型','声簇','题目','双转写匹配的首选样音','状态'])
        for (m,c,i),takes in sorted(groups.items()):
            v=choose(takes);status='待听审' if v else '保留待排查';counts[m,status]+=1
            w.writerow([m,c,i,v['path'] if v else '',status])
            if (m,i) in [('ming05','HSK5-2_Q12_U03'),('mingtiny','HSK6-4_Q26_U12')] and v:
                p=root/v['path'];assert hashlib.sha256(p.read_bytes()).hexdigest()==v['audio_sha256']
                shutil.copyfile(p,out/(m+'_'+p.name))
                for x in sorted(takes,key=lambda x:x['seed']):
                    import scipy.io.wavfile as wav
                    sr,a=wav.read(root/x['path']);print(m,x['seed'],round(len(a)/sr,2))
    print(counts)
if __name__=='__main__':run(Path(sys.argv[1]),Path(__file__).parent)
