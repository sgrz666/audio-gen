"""Build an auditable review queue, never infer approval from missing flags."""
import pathlib,json,csv
root=pathlib.Path(__file__).resolve().parents[1]
rows=[json.loads(l) for l in (root/'audit/manifest.jsonl').read_text(encoding='utf-8').splitlines()]
with (root/'audit/review_queue.csv').open('w',encoding='utf-8-sig',newline='') as f:
 fields=['priority','sample_id','archive','audio_path','text','text_review_status','speaker_assignment_status','global_speaker_id','checks','reviewer','corrected_text','confirmed_speaker_id','review_notes']
 writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
 for r in sorted(rows,key=lambda r:(0 if r['checks'] else 1 if r['text_review_status']=='unreliable_placeholder' else 2 if r['text_review_status']=='needs_review' else 3 if r['speaker_assignment_status']=='needs_review' else 4,r['sample_id'])):
  d={k:r.get(k,'') for k in fields};d['priority']=0 if r['checks'] else 1 if r['text_review_status']=='unreliable_placeholder' else 2 if r['text_review_status']=='needs_review' else 3 if r['speaker_assignment_status']=='needs_review' else 4
  d['checks']=';'.join(r['checks']);writer.writerow(d)
print('review_queue',len(rows))
