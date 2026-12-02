import base64,hashlib,io,json,random,tarfile,time,wave,sys
from pathlib import Path
p=Path(__file__).resolve().parent
project=p.parents[1]
out=p/'原实例归档'
rows=[r for l in (p/'tiny_holdout.jsonl').read_text(encoding='utf8').splitlines() if (r:=json.loads(l))['group']!='historical_paper']
families=['tiny_training_1129/holdout_base','tiny_training_1129/ming05_holdout','tiny_training_1129/holdout_sft','tiny_lora_1129/holdout_sft']
wanted={f+"/"+r['case_id']+'.wav' for r in rows for f in families}
clips={};seen=set()
def encode(b):
    with wave.open(io.BytesIO(b)) as w:assert w.getnframes()>0 and w.getsampwidth()==2
    return 'data:audio/wav;base64,'+base64.b64encode(b).decode()
refs={}
for r in json.loads((project/'evaluation/六等级候选模型复测/cloud1129/cloud_reference_manifest.json').read_text(encoding='utf8')):
    b=(project/'audit/experimental_adaptation_native/audio'/r['audio']).read_bytes()
    assert hashlib.sha256(b).hexdigest()==r['sha256']
    refs[r['role']]=encode(b)
last=-1
while True:
    for receipt in sorted(out.glob('*.receipt.json')):
        if receipt in seen or not any(tag in receipt.name for tag in ['__experiment_','__final_tiny']):continue
        archive=receipt.with_name(receipt.name.replace('.receipt.json','.tar.gz'))
        with archive.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==json.loads(receipt.read_text())['sha256']
        with tarfile.open(archive,'r|gz') as t:
            for m in t:
                if m.name in wanted and m.isfile():clips[m.name]=encode(t.extractfile(m).read())
        seen.add(receipt)
    page=[];lookup={}
    for r in rows:
        rid=r['case_id'];order=families.copy();random.Random('1129-'+rid).shuffle(order)
        paths=[f+'/'+rid+'.wav' for f in order]
        if all(n in clips for n in paths):
            page.append(dict(id=rid,text=r['text'],role=r['category'],seed=r['seed'],clips=[clips[n] for n in paths]))
            lookup[rid]=dict(zip('甲乙丙丁',order))
    if len(page)!=last:
        dest=p/'四版本同题听核.html'
        html=(p/'听核模板.html').read_text(encoding='utf-8-sig').replace('__PAYLOAD__',json.dumps(dict(rows=page,refs=refs),ensure_ascii=True))
        stage=dest.with_suffix('.tmp');stage.write_text(html,encoding='utf8');stage.replace(dest)
        (p/'四版本听核解盲.json').write_text(json.dumps(lookup,indent=2,ensure_ascii=False),encoding='utf8')
        last=len(page);print("ready",last,flush=True)
    if last==len(rows) or '--once' in sys.argv:break
    time.sleep(30)
