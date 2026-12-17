from pathlib import Path
import json
catalog=json.loads(Path(__file__).with_suffix('.json').read_text())
PARTS={k:(p,set(tags)) for k,(p,tags) in catalog['parts'].items()}
FEATURES=catalog['features']
PRIOR=catalog['prior']
DEFECTS=catalog['defects']
EXTRA=catalog.get('extra',{})
