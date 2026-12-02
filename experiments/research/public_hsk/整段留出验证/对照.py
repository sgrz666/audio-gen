from pathlib import Path
import sys
here=Path(__file__).resolve().parent
out=here/'扩大预算对照'
out.mkdir(exist_ok=True)
s=(here/'生成.py').read_text(encoding='utf-8-sig')
s=s.replace("d=Path(__file__).resolve().parent","d=Path(__file__).resolve().parent")
s=s.replace("(d/'题本.json').write_text","texts=texts[:1]\n(out/'题本.json').write_text")
s=s.replace("('B',0),('A',1)","('B',0)")
s=s.replace(' orig=m.spkemb_extractor',""" mod=sys.modules[type(m.model).__module__]
 assert mod.MAX_CACHE_LEN==512
 mod.MAX_CACHE_LEN=768
 print('budget 512 -> 768',mod.__file__,flush=True)
 orig=m.spkemb_extractor""")
s=s.replace("sf.write(d/(label+'.wav')","sf.write(out/(label+'.wav')")
exec(compile(s,'controlled_generation','exec'))
