"""Pick the smallest first-panel pass before the independent confirmation run."""
import csv,hashlib,json
from pathlib import Path
rows=list(csv.DictReader(open('results/summary.csv')))
passes=[r for r in rows if r['tag']!='base' and r['pass_screen']=='1']
if not passes:raise RuntimeError('No compressed model passes initial screen')
winner=min(passes,key=lambda r:int(r['bytes']))
tag=winner['tag']
recipe=Path('recipes/'+tag+'.json')
record=dict(tag=tag,recipe_sha256=hashlib.sha256(recipe.read_bytes()).hexdigest(),
            candidates=[r['tag'] for r in rows],passes=[r['tag'] for r in passes],
            selection='Minimum GGUF bytes among initial screen passes')
p=Path('results/locked.json')
if p.exists():raise FileExistsError(p)
p.write_text(json.dumps(record,indent=2)+'\n')
print(tag)
