"""English benchmark and frozen hybrid application; no target-platform training."""
from pathlib import Path
import argparse,hashlib,json, re
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.pipeline import FeatureUnion,make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score,accuracy_score,log_loss,confusion_matrix
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from score import Model,batches,sample

def read_splits(root):
    taken=set(); out={}
    for name in ['train','val','test']:
        x=(root/f'{name}_text.txt').read_text().splitlines()
        y=list(map(int,(root/f'{name}_labels.txt').read_text().splitlines()))
        if len(x)!=len(y) or not x:raise ValueError(name)
        xx=[]; yy=[]
        for t,label in zip(x,y):
            k=hashlib.sha256(re.sub(r'\s+',' ',t.casefold().strip()).encode()).hexdigest()
            if k in taken:continue
            taken.add(k); xx.append(t);yy.append(label)
        out[name]=(xx,np.array(yy),len(x)-len(xx))
    return out
def lex(analyzer,txt):
    return np.array([[d[i] for i in ['neg','neu','pos','compound']] for d in map(analyzer.polarity_scores,txt)])
def soften(p,t):
    a=np.exp(np.log(np.maximum(p,1e-8))/t);return a/a.sum(1,keepdims=True)
def features(a,b,v):return np.column_stack([np.log(np.clip(a,1e-7,1)),np.log(np.clip(b,1e-7,1)),v])
def metrics(y,p):
    yh=p.argmax(1); p=p/p.sum(1,keepdims=True)
    return dict(n=len(y),accuracy=accuracy_score(y,yh),macro_f1=f1_score(y,yh,average='macro'),log_loss=log_loss(y,p,labels=[0,1,2]),brier=float(np.mean(np.sum((p-np.eye(3)[y])**2,axis=1))),confusion=confusion_matrix(y,yh,labels=[0,1,2]).tolist())
def delta_ci(y,a,b):
    rng=np.random.default_rng(20261203);out=[]
    groups=[np.flatnonzero(y==i) for i in range(3)]
    for _ in range(500):
        j=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        out.append(f1_score(y[j],a[j],average='macro')-f1_score(y[j],b[j],average='macro'))
    return np.quantile(out,[.025,.975]).tolist()
def main():
    q=argparse.ArgumentParser();q.add_argument('--benchmark',type=Path,required=True);q.add_argument('--model',type=Path,default=Path('model'));q.add_argument('--out',type=Path,required=True);q.add_argument('--private',type=Path);q.add_argument('--english-out',type=Path);q.add_argument('--hosts',nargs='+');args=q.parse_args()
    d=read_splits(args.benchmark); xtr,ytr,_=d['train'];xv,yv,_=d['val'];xt,yt,_=d['test']
    sparse=make_pipeline(FeatureUnion([('word',TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=65000,sublinear_tf=True)),('char',TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=4,max_features=85000,sublinear_tf=True))]),LogisticRegression(C=3,max_iter=350))
    sparse.fit(xtr,ytr); print('sparse model fit',len(xtr),flush=True)
    model=Model(args.model);va=SentimentIntensityAnalyzer()
    xv_x=np.concatenate([model.score(chunk) for chunk in batches(xv,32)])
    xv_s=sparse.predict_proba(xv);xv_v=lex(va,xv)
    temp=[minimize_scalar(lambda t:log_loss(yv,soften(p,t),labels=[0,1,2]),bounds=(.4,3.),method='bounded').x for p in [xv_x,xv_s]]
    c0,c1=[soften(p,t) for p,t in zip([xv_x,xv_s],temp)]
    weight=max(np.linspace(0,1,21),key=lambda w:f1_score(yv,(w*c0+(1-w)*c1).argmax(1),average='macro'))
    stack=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=7,min_samples_leaf=45,l2_regularization=1.,random_state=17)
    stack.fit(features(c0,c1,xv_v),yv)
    ablation=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=7,min_samples_leaf=45,l2_regularization=1.,random_state=17)
    ablation.fit(features(c0,c1,np.zeros_like(xv_v)),yv)
    print('fusion fit',len(xv),flush=True)
    raw=np.concatenate([model.score(chunk) for chunk in batches(xt,32)])
    px=soften(raw,temp[0]); ps=soften(sparse.predict_proba(xt),temp[1]);v=lex(va,xt)
    observed={'xlmt':px,'sparse_word_char':ps,'hybrid_late_fusion':weight*px+(1-weight)*ps,'hybrid_nonlinear_stack':stack.predict_proba(features(px,ps,v)),'stack_no_vader':ablation.predict_proba(features(px,ps,np.zeros_like(v)))}
    metrics_out={n:metrics(yt,p) for n,p in observed.items()}
    comp={n:delta_ci(yt,observed[n].argmax(1),px.argmax(1)) for n in ['hybrid_late_fusion','hybrid_nonlinear_stack']}
    w={k:len(x) for k,(x,y,drop) in d.items()}
    m={'dataset':'TweetEval English sentiment; pretraining/fine-tuning overlap cannot be ruled out for frozen XLM-T','split_sizes':w,'exact_duplicates_removed':{k:v[2] for k,v in d.items()},'temperatures':[float(t) for t in temp],'xlmt_late_fusion_weight':float(weight),'metrics':metrics_out,'paired_macro_f1_delta_vs_xlmt_ci95':comp}
    m['selection_note']='Both hybrids are reported with a fixed held-out test; validation is reused for fitting the stack. No model is promoted to primary Mastodon inference without target-platform validation.'
    if args.private and args.english_out:
        items=[r for r in sample(args.private,22,args.hosts) if r['lang']=='en']
        with args.english_out.open('w') as g:
            for batch in batches(items,32):
                texts=[r['text'] for r in batch]; x=soften(model.score(texts),temp[0]); s=soften(sparse.predict_proba(texts),temp[1]);z=lex(va,texts)
                h=stack.predict_proba(features(x,s,z)); f=weight*x+(1-weight)*s
                for d,a,b,c in zip(batch,x,h,f):
                    g.write(json.dumps({k:d[k] for k in ['host','ts','author','weight']} | {'xlmt':int(a.argmax()),'stack':int(b.argmax()),'fusion':int(c.argmax())})+'\n')
        m['english_pilot_n']=len(items)
    args.out.write_text(json.dumps(m,indent=2))
    print(json.dumps(m),flush=True)
if __name__=='__main__':main()
