"""Exploratory forward-chaining test of time alone, using model labels (not ground truth)."""
from pathlib import Path
import argparse,json
from collections import defaultdict
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from analyze import TUNED, window, zone
from collect import ts

def run(private,scores,out):
    audits={a['host']:a for p in private.glob('*.audit') for a in [json.loads(p.read_text())]}
    groups=defaultdict(list)
    for line in scores.read_text().splitlines():
        d=json.loads(line); a=audits.get(d['host'])
        if not a or not a['zone'] or d['lang'] not in TUNED:continue
        z=zone(a['zone']); date=ts(d['ts']).astimezone(z)
        groups[d['host']].append((date.date().isoformat(),date.hour,d['weight'],d['y'],date.weekday()>=5))
    result={}
    for h,records in sorted(groups.items()):
        a=audits[h];z=zone(a['zone'])
        dates=window(max(ts(a['requested_start']),ts(a['oldest_seen'])),min(ts(a['requested_end']),ts(a['newest_seen'])),z)
        if len(dates)<6:continue
        def matrix(r):
            ang=np.array([v[1] for v in r])*np.pi/12
            return np.column_stack([np.sin(ang),np.cos(ang),np.sin(2*ang),np.cos(2*ang),[v[4] for v in r]]),np.array([v[3] for v in r]),np.array([v[2] for v in r])
        folds=[]
        for i,day in enumerate(dates[4:],4):
            train=[r for r in records if r[0] in dates[:i]]; test=[r for r in records if r[0]==day]
            if len(train)<100 or len(test)<30:continue
            x,y,w=matrix(train);xx,t,ww=matrix(test)
            if len(np.unique(y))<3:continue
            base=(np.bincount(y,weights=w,minlength=3)+1)/(w.sum()+3)
            constant=np.broadcast_to(base,(len(t),3))
            est=LogisticRegression(C=1.,max_iter=250).fit(x,y,sample_weight=w)
            pred=est.predict_proba(xx)
            folds.append({'date':day,'n_scored':len(test),'weight':float(ww.sum()),'no_hour_log_loss':log_loss(t,constant,labels=[0,1,2],sample_weight=ww),'cyclic_log_loss':log_loss(t,pred,labels=[0,1,2],sample_weight=ww)})
        if len(folds)>=2:result[h]={'reference_zone':a['zone'],'folds':folds,'weighted_log_loss_delta_cyclic_minus_no_hour':float(np.average([x['cyclic_log_loss']-x['no_hour_log_loss'] for x in folds],weights=[x['weight'] for x in folds]))}
    out.write_text(json.dumps({'scope':'Exploratory out-of-time prediction of model-assigned sentiment labels, not a validated real-world forecast. Baseline predicts the historical class mix; cyclic model adds harmonics and weekend. No statistical superiority claim on these few days.','results':result},indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    for n in ['scores','private','out']:a.add_argument('--'+n,type=Path,required=True)
    p=a.parse_args();run(p.private,p.scores,p.out)
