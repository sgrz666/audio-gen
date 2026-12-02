import pathlib,json,zipfile,hashlib,html,csv,collections
root=pathlib.Path(__file__).resolve().parents[1];out=root/'evaluation';(out/'references').mkdir(parents=True,exist_ok=True)
rows=[json.loads(x) for x in (root/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
selected=[];seen=set()
for label in ['NARRATOR','MALE','FEMALE','SPK_04','UNRESOLVED']:
 for level in range(1,7):
  candidates=[r for r in rows if r['global_speaker_id']==label and r['level']==level and not r['checks'] and 5<=r['decoded_duration_s']<=18 and r['text_review_status']!='unreliable_placeholder']
  candidates.sort(key=lambda r:(bool(r['flags']),-(r.get('speaker_margin') or 0),r['sample_id']))
  for r in candidates:
   if r['computed_sha256'] in seen:continue
   seen.add(r['computed_sha256']);selected.append(r);break
cards=[];manifest=[]
for i,r in enumerate(selected,1):
 rid=f'R{i:03d}';rel=f'references/{rid}.wav'
 with zipfile.ZipFile(root/r['archive']) as z:
  names=[n for n in z.namelist() if n.endswith('/'+r['audio_path'])]
  assert len(names)==1
  b=z.read(names[0]);assert hashlib.sha256(b).hexdigest()==r['computed_sha256'];(out/rel).write_bytes(b)
 item=dict(reference_id=rid,audio=rel,source_sample_id=r['sample_id'],source_archive=r['archive'],exam=r['exam_key'],level=r['level'],candidate_label=r['global_speaker_id'],source_text=r['text'],sha256=r['computed_sha256'],duration_s=r['decoded_duration_s'],source_flags=r['flags'],identity_status='unconfirmed',transcript_status='unreviewed',approved=False)
 manifest.append(item)
 cards.append(f'<article><h2>{rid} · 候选 {html.escape(r["global_speaker_id"])} · 等级{r["level"]}</h2><p>{html.escape(r["sample_id"])}</p><audio controls preload="none" src="{rel}"></audio><p>{html.escape(r["text"])}</p><p>原标记：{html.escape(str(r["flags"]))}；身份与文本均未独立核实</p><textarea placeholder="试听备注（页面刷新不保存，请填写审核CSV）"></textarea></article>')
(out/'reference_candidates.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
(out/'reference_review.html').write_text('<!doctype html><html lang="zh"><meta charset="utf-8"><title>参考声音候选审核</title><style>body{max-width:960px;margin:32px auto;font:17px sans-serif;background:#fff;color:#222}article{border:1px solid #ccc;padding:18px;margin:18px 0}audio,textarea{width:100%}textarea{height:60px}</style><h1>参考音频候选：尚未确认身份</h1><p>从原包复制，未降噪、未变速。角色标签不是人物身份。按跨卷同人、文本正确、边界完整、单人清晰四项试听；最终结果写入 reference_review.csv。以下不是合成结果，也不是质量已通过的参考池。</p>'+''.join(cards)+'</html>',encoding='utf-8')
with (out/'reference_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['reference_id','source_sample_id','candidate_label','confirmed_identity','transcript_correct','corrected_transcript','single_speaker','boundary_complete','noise_acceptable','approved','reviewer','notes'])
 for r in manifest:w.writerow([r['reference_id'],r['source_sample_id'],r['candidate_label']]+['']*9)
print('reference_candidates',len(manifest))
