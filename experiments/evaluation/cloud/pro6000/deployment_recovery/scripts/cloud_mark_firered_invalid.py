from pathlib import Path
import json
p=Path('/root/autodl-tmp/hh2/evaluation/monday/firered_base_sdpa_ref_1')
(p/'protocol_invalid.json').write_text(json.dumps({'reason':'generate default seed=1234 overrides external seed; stopped; output excluded from frozen-seed comparison','replacement':'firered_base_sdpa_ref_1_retry1'}))
(p/'load_failure.txt').write_text('Controller stopped after discovering API seed override; see protocol_invalid.json. Not a model load failure.')
