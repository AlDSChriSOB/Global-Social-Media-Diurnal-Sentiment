"""Aggregate private predictions into disclosure-controlled outputs."""
import argparse,json,hashlib,html,csv
from pathlib import Path
from datetime import timedelta,timezone
from zoneinfo import ZoneInfo
from collections import defaultdict
import numpy as np
from collect import ts

MIN_AUTHORS=15
TUNED={'ar','en','fr','de','hi','it','pt','es'}
def zone(name):return ZoneInfo(name) if name else timezone.utc
def window(start,end,z):
    d=start.astimezone(z)
    d=d.replace(hour=0,minute=0,second=0,microsecond=0)
    if d.astimezone(timezone.utc)<start:d+=timedelta(days=1)
    out=[]
    while (d+timedelta(days=1)).astimezone(timezone.utc)<=end:
        out.append(d.date().isoformat());d+=timedelta(days=1)
    return out
def summarise(rows,seed,days):
    unique=len({r['author'] for r in rows})
    if unique<MIN_AUTHORS:return None
    n=len(rows); w=np.array([r['weight'] for r in rows]);y=np.array([r['y'] for r in rows])
    rates=np.bincount(y,weights=w,minlength=3)/w.sum();vrows=[r for r in rows if r['v'] is not None];v=None
    if len({r['author'] for r in vrows})>=MIN_AUTHORS:
        v=np.average([r['y']==r['v'] for r in vrows],weights=[r['weight'] for r in vrows])
    conf=[r for r in rows if max(r['p'])>=.65]
    confident=None
    if len({r['author'] for r in conf})>=MIN_AUTHORS:
        confident=np.bincount([r['y'] for r in conf],weights=[r['weight'] for r in conf],minlength=3)/sum(r['weight'] for r in conf)
    bounds=None
    if len(days)>=7 and len({r['date'] for r in rows})>=6:
        daily=np.zeros((len(days),3))
        for r in rows:daily[days.index(r['date']),r['y']]+=r['weight']
        rng=np.random.default_rng(seed);b=daily[rng.integers(len(days),size=(1000,len(days)))].sum(1);b=b[b.sum(1)>0]
        bounds=np.round(np.quantile(b/b.sum(1,keepdims=True),[.025,.975],axis=0),5).T.tolist()
    return {'n_scored':n,'authors':unique,'weighted_n':round(float(w.sum()),1),'negative':round(float(rates[0]),5),'neutral':round(float(rates[1]),5),'positive':round(float(rates[2]),5),'date_block_interval':bounds,'high_confidence_shares':None if confident is None else np.round(confident,5).tolist(),'english_vader_agreement':None if v is None else round(float(v),5)}
def run(private,scores,out,model):
    out.mkdir(exist_ok=True,parents=True)
    source_audits=[json.loads(f.read_text()) for f in sorted(private.glob('*.audit'))]
    posts=defaultdict(list)
    for line in scores.read_text().splitlines():
        r=json.loads(line);posts[r['host']].append(r)
    curves=[]; peaks=[]; blocks=[]; utc_pooled=defaultdict(list); qualified={};scored=0
    for audit in source_audits:
        host=audit['host'];rows=posts[host];scored+=len(rows)
        audit['scored']=len(rows)
        audit['languages_scored']=sorted({r['lang'] for r in rows})
        if not rows or not audit['oldest_seen']:continue
        t0=max(ts(audit['requested_start']),ts(audit['oldest_seen']))
        t1=min(ts(audit['requested_end']),ts(audit['newest_seen']))
        for clock,name in [('UTC',''),('Reference local',audit['zone'])]:
            if clock!='UTC' and not name:continue
            days=window(t0,t1,zone(name))
            by_hour=defaultdict(list)
            # The timestamp window, not activity in each hour, determines completeness.
            for r in rows:
                if r['lang'] not in TUNED:continue
                d=ts(r['ts']).astimezone(zone(name))
                date=d.date().isoformat()
                if date in days:by_hour[d.hour].append(r|{'date':date})
            vals=[]
            for h in range(24):
                summary=summarise(by_hour[h],seed=100+h,days=days) if len(days)>=2 else None
                vals.append(summary)
                curves.append({'host':host,'label':audit['label'],'clock':clock,'zone':name or 'UTC','hour':h,'complete_dates':len(days),**(summary or {})})
            for a in range(0,24,4):
                allrows=[r for h in range(a,a+4) for r in by_hour[h]]
                for kind,rr in [('all days',allrows),('weekday',[r for r in allrows if ts(r['date']+'T00:00:00Z').weekday()<5]),('weekend',[r for r in allrows if ts(r['date']+'T00:00:00Z').weekday()>=5])]:
                    q=summarise(rr,seed=100+a,days=days if kind=='all days' else []) if len({r['date'] for r in rr})>=2 else None
                    blocks.append({'host':host,'clock':clock,'zone':name or 'UTC','band_start':a,'day_type':kind,**(q or {})})
            if len(days)>=5 and all(v is not None for v in vals):
                for k,sent in [(0,'negative'),(2,'positive')]:
                    best=max(range(24), key=lambda i:vals[i][sent])
                    leave_out=[]
                    for omitted in days:
                        hrs=[]
                        for h in range(24):
                            x=[a for a in by_hour[h] if a['date']!=omitted]
                            if len({a['author'] for a in x})<MIN_AUTHORS: break
                            hrs.append(sum(a['weight']*(a['y']==k) for a in x)/sum(a['weight'] for a in x))
                        if len(hrs)==24:leave_out.append(max(range(24),key=lambda h:hrs[h]))
                    peaks.append({'host':host,'clock':clock,'zone':name or 'UTC','sentiment':sent,'hour':best,'share':vals[best][sent],'eligible_leave_one_day_out_runs':len(leave_out),'repeat_peak_runs':leave_out.count(best),'alternate_peak_hours':sorted(set(leave_out))})
            if clock=='UTC' and len(days)>=2 and sum(v is not None for v in vals)>=18:
                qualified[host]=len(days)
                for h,k in enumerate(vals):
                    if k:utc_pooled[h].append(k)
    equal=[]
    # Keep the contributing host set fixed at every published hour.
    for h in range(24):
        v=utc_pooled[h]
        equal.append({'hour':h,'hosts':len(v),**({c:round(float(np.mean([a[c] for a in v])),5) for c in ['negative','neutral','positive']} if len(v)==len(qualified) and len(v)>=2 else {})})
    result={'scope':'Recent public Mastodon posts; account language is declared, not independently detected; community time zones are reference clocks, not author locations.', 'source_audit':source_audits,'n_scored':scored,'minimum_distinct_accounts_per_hour':MIN_AUTHORS,'pooled_utc_equal_community_hours':equal,'pooled_utc_community_complete_date_counts':qualified,'curves':curves,'four_hour_blocks':blocks,'peak_sensitivity':peaks,'model_sha256':hashlib.file_digest(model.open('rb'),'sha256').hexdigest()}
    (out/'report.json').write_text(json.dumps(result,indent=2))
    cols=['host','label','clock','zone','hour','complete_dates','n_scored','authors','weighted_n','negative','neutral','positive','date_block_interval','high_confidence_shares','english_vader_agreement']
    with (out/'hourly.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,cols);w.writeheader();w.writerows(curves)
    dashboard(out,result)
    return result
def dashboard(out,r):
    entries=[]
    by=defaultdict(list)
    for row in r['curves']:by[row['host'],row['clock'],row['zone']].append(row)
    for (host,clock,z), d in by.items():
        n=sum('positive' in row for row in d)
        if not n:continue
        pts=[]
        for row in d:
            if 'positive' in row:
                pts.append(f"<tr><th>{row['hour']:02d}:00</th><td>{row['n_scored']}</td><td>{row['negative']:.1%}</td><td>{row['neutral']:.1%}</td><td>{row['positive']:.1%}</td></tr>")
            else:pts.append(f"<tr><th>{row['hour']:02d}:00</th><td colspan='4'>Withheld: sparse data</td></tr>")
        svg=['<svg viewBox="0 0 530 176" role="img" aria-label="Predicted positive and negative sentiment shares by hour"><path d="M35 10V145H515 M35 77H515" stroke="#8b9bb1" fill="none"/><text x="0" y="14">100%</text><text x="8" y="82">50%</text><text x="15" y="147">0</text>']
        for hour in [0,6,12,18,23]:svg.append(f'<text x="{32+hour*20}" y="163">{hour:02d}</text>')
        for field,color in [('positive','#0879ab'),('negative','#b13d45')]:
            prev=None
            for row in d:
                if field not in row:prev=None;continue
                x,y=35+row['hour']*20,145-135*row[field]
                if prev:svg.append(f'<line x1="{prev[0]}" y1="{prev[1]}" x2="{x}" y2="{y}" stroke="{color}" stroke-width="2"/>')
                svg.append(f'<circle cx="{x}" cy="{y}" r="2.4" fill="{color}"/>');prev=(x,y)
        svg.append('</svg>')
        entries.append(f'<section><h2>{html.escape(host)} · {html.escape(clock)} ({html.escape(z)})</h2><p>{d[0]["complete_dates"]} complete dates; {n}/24 reportable hours. <span style="color:#0879ab">Positive</span> · <span style="color:#b13d45">Negative</span></p>{"".join(svg)}<details><summary>Hourly table</summary><table><thead><tr><th>Hour</th><th>Scored</th><th>Negative</th><th>Neutral</th><th>Positive</th></tr></thead><tbody>{"".join(pts)}</tbody></table></details></section>')
    flow=''.join(f"<li>{html.escape(s['host'])}: {s['scored']:,} scored ({html.escape(s['status'])})</li>" for s in r['source_audit'])
    doc=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Daily social-media sentiment</title><style>body{{font:17px/1.55 system-ui;margin:auto;max-width:840px;padding:24px;background:#eef3f8;color:#153047}}section{{background:white;padding:16px;margin:18px 0;border-radius:12px}}table{{border-collapse:collapse;width:100%;font-size:.85rem}}td,th{{padding:4px;border-bottom:1px solid #ddd;text-align:left}}svg{{width:100%;fill:#153047;font-size:10px}}.note{{border-left:4px solid #0879ab;padding:8px 16px;background:white}}</style><h1>What time of day are posts more positive or negative?</h1><p class="note">{html.escape(r['scope'])} Model labels are not human mood or diagnoses. The sample does not represent the global population.</p><h2>Collection audit</h2><p>{r['n_scored']:,} posts scored before complete-date and validated-language exclusions.</p><ul>{flow}</ul><p>Hourly estimates use only complete dates with at least {MIN_AUTHORS} distinct accounts per displayed bin. Missing points are withheld, not zero. These curves are exploratory.</p>{''.join(entries) or '<p>No cohorts cleared the reporting minimum.</p>'}</html>'''
    tb=''.join(f"<tr><th>{html.escape(b['host'])}</th><td>{html.escape(b['zone'])}</td><td>{b['band_start']:02d}:00–{b['band_start']+3:02d}:59</td><td>{b['n_scored']}</td><td>{b['positive']:.1%}</td><td>{b['negative']:.1%}</td></tr>" for b in r['four_hour_blocks'] if b['day_type']=='all days' and 'positive' in b)
    if tb: doc=doc.replace('</html>', '<section><h2>Four-hour fallback</h2><p>These wider bands pool nearby hours while preserving the same disclosure threshold.</p><details><summary>Four-hour band table</summary><table><tr><th>Community</th><th>Clock</th><th>Hours</th><th>Scored</th><th>Positive</th><th>Negative</th></tr>'+tb+'</table></details></section></html>')
    (out/'index.html').write_text(doc)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--private',type=Path,required=True);p.add_argument('--scores',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('outputs'));p.add_argument('--model',type=Path,default=Path('model/model.onnx'));a=p.parse_args();r=run(a.private,a.scores,a.out,a.model)
    print(json.dumps({'scored':r['n_scored'],'qualified':r['pooled_utc_community_complete_date_counts'],'reported_rows':sum('positive' in i for i in r['curves'])}))
