import json,csv,re
from pathlib import Path
from collections import defaultdict
p=Path('outputs')
r=json.loads((p/'report.json').read_text())
a=json.loads((p/'benchmark.json').read_text())
assert r['n_scored']==sum(s['scored'] for s in r['source_audit'])>0
blocks=defaultdict(list)
for x in r['curves']:
    blocks[x['host'],x['clock']].append(x['hour'])
    if 'positive' in x:
        assert min(x['positive'],x['negative'],x['neutral'])>=0
        assert abs(sum(x[k] for k in ['positive','negative','neutral'])-1)<.00005
        assert x['n_scored']>=x['authors']>=r['minimum_distinct_accounts_per_hour']
        assert x['complete_dates']>=2
    else: assert 'n_scored' not in x
assert all(sorted(v)==list(range(24)) for v in blocks.values())
assert all(sum(map(sum,a[m]['confusion']))==a[m]['n'] for m in ('xlmt','vader'))
assert a['xlmt']['n']==a['vader']['n']
assert len(list(csv.DictReader((p/'hourly.csv').open())))==len(r['curves'])
doc=(p/'index.html').read_text()
assert str(f"{r['n_scored']:,}") in doc and "not human mood" in doc
assert not re.search(r'"(?:author|text|ts|p)"\s*:',(p/'report.json').read_text())
print('Verified counts, 24-hour coverage schema, share sums, suppression, benchmark totals and aggregate-only release.')
