"""Recover JSON payloads directly from the three saved data-bearing reports."""
from pathlib import Path
import csv
import json

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT/'reports'
OUT=ROOT/'results'

def extract(name,prefix):
    text=(REPORTS/name).read_text(encoding='utf8')
    assert text.count(prefix)==1
    return json.JSONDecoder().raw_decode(text.split(prefix,1)[1])[0]

def main():
    for source,needle,cached in [
        ('Gemma-E2B-Stack.html','const D=','stack.json'),
        ('Gemma-E2B-10pct.html','const data=','ten-percent.json'),
    ]:
        payload=extract(source,needle)
        assert payload==json.loads((OUT/cached).read_text(encoding='utf8')), source
        print(source, len(payload), 'top-level keys verified')
    grid=extract('Gemma-E2B-Results.html','const D=')
    with (OUT/'fixed-width-grid.csv').open(encoding='utf8',newline='') as f:
        rows=list(csv.reader(f))[1:]
    assert len(rows)==len(grid)==507
    for row,point in zip(rows,grid):
        assert row[0]==point[0] and list(map(float,row[1:]))==point[1:]
    print('Verified all 507 design points')

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    main()
