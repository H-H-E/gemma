from common import *
groups={k:read('specialist/'+k+'.tsv') for k in ('train','val','test','test-controls')}
assert len(set(r['prompt'].casefold().strip() for rows in groups.values() for r in rows))==sum(map(len,groups.values()))
roots=[r['word'].casefold() for tag,g in groups.items() if tag!='test-controls' for r in g]
assert len(set(roots))==len(roots)==104 and 'banana' not in roots
old={r['prompt'].strip().casefold() for path in ['blind1/prompts.tsv','blind2/prompts.tsv','synthetic/train_chat.tsv',CP/'confirm/chat.tsv'] for r in read(path)}
for tag,g in groups.items():
    assert all(r['prompt'].strip().casefold() not in old and '\n' not in r['prompt'] for r in g)
def write(k,g):
    Path('work/'+k+'.prompts').write_text(''.join(r['prompt']+'\n' for r in g))
write('tune',groups['train']+groups['val'])
write('exam',groups['test']+groups['test-controls'])
write('seen',read(CP/'confirm/chat.tsv'))
print('Distinct prompts, distinct pronunciation targets across training, validation and test.')
