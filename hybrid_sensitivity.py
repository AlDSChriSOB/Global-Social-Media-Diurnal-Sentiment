"""Disclosure-controlled prediction agreement on unlabelled English pilot data."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from analyze import MIN_AUTHORS,window,zone
from collect import ts
def run(private,scores,out):
    dates={}
    for p in private.glob('*.audit'):
        d=json.loads(p.read_text())
        if d['oldest_seen'] and d['zone']:
            dates[d['host']]=(d['zone'],window(max(ts(d['oldest_seen']),ts(d['requested_start'])),min(ts(d['newest_seen']),ts(d['requested_end'])),zone(d['zone'])))
    bins=defaultdict(list)
    for line in scores.read_text().splitlines():
        r=json.loads(line)
        if r['host'] not in dates:continue
        name,days=dates[r['host']]
        d=ts(r['ts']).astimezone(zone(name))
        if d.date().isoformat() in days:bins[r['host'],d.hour//4*4].append(r)
    rows=[]
    for (host,h),val in sorted(bins.items()):
        if len({v['author'] for v in val})<MIN_AUTHORS:continue
        w=[v['weight'] for v in val]
        rates={m:[round(float(np.average([v[m]==i for v in val],weights=w)),5) for i in range(3)] for m in ['xlmt','stack','fusion']}
        agreement={m:round(float(np.average([v[m]==v['xlmt'] for v in val],weights=w)),5) for m in ['stack','fusion']}
        rows.append({'community':host,'reference_zone':dates[host][0],'band_start':h,'n_scored':len(val),'negative_neutral_positive':rates,'agreement_with_xlmt':agreement})
    out.write_text(json.dumps({'scope':'Unlabelled agreement on contemporary English posts, not accuracy. Complete reference-clock dates only.', 'rows':rows},indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for n in ['scores','private','out']: a.add_argument('--'+n,type=Path,required=True)
    p=a.parse_args();run(p.private,p.scores,p.out)
