"""Score ephemeral text, emit a private numeric file. Never export this file."""
import argparse,json,hashlib,re,random
from collections import defaultdict
from pathlib import Path
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def preprocess(t):
    return re.sub(r'https?://\S+', 'http', re.sub(r'(?<!\w)@[\w.\-]+','@user',t))
class Model:
    def __init__(self,path):
        self.tokenizer=Tokenizer.from_file(str(path/'tokenizer.json'))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=1,pad_token='<pad>')
        opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(path/'model.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
        cfg=json.loads((path/'config.json').read_text())
        assert [cfg['id2label'][str(i)] for i in range(3)]==['negative','neutral','positive']
    def score(self,texts):
        enc=self.tokenizer.encode_batch([preprocess(t) for t in texts])
        inputs={'input_ids':np.array([e.ids for e in enc],np.int64),'attention_mask':np.array([e.attention_mask for e in enc],np.int64)}
        x=self.model.run(['logits'],inputs)[0];ex=np.exp(x-x.max(axis=1,keepdims=True));return ex/ex.sum(axis=1,keepdims=True)
def vader(a,t):
    s=a.polarity_scores(t)['compound'];return 2 if s>=.05 else 0 if s<=-.05 else 1
def sample(private, cap, hosts=None):
    grouped=defaultdict(list); repeats=set()
    for src in sorted(private.glob('*.jsonl')):
        if hosts and src.stem not in hosts:continue
        for line in src.read_text().splitlines():
            d=json.loads(line)
            if 'text' not in d:continue
            key=(d['host'],d['author'],d['ts'][:10],d['text'].casefold())
            if key in repeats:continue
            repeats.add(key);grouped[d['host'],d['ts'][:13]].append(d)
    for key,rows in sorted(grouped.items()):
        rng=random.Random(int(hashlib.sha256(repr(key).encode()).hexdigest()[:12],16))
        out=rng.sample(rows,min(cap,len(rows)))
        for row in out:row['weight']=len(rows)/len(out)
        yield from out
def batches(rows,n):
    for a in range(0,len(rows),n): yield rows[a:a+n]
def main():
    p=argparse.ArgumentParser();p.add_argument('--private',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--model',type=Path,default=Path('model'));p.add_argument('--benchmark',type=Path);p.add_argument('--cap',type=int,default=22);p.add_argument("--hosts",nargs="+");a=p.parse_args()
    model=Model(a.model); va=SentimentIntensityAnalyzer()
    if a.benchmark:
        from sklearn.metrics import f1_score,accuracy_score,confusion_matrix
        texts=(a.benchmark/'test_text.txt').read_text().splitlines()
        gold=list(map(int,(a.benchmark/'test_labels.txt').read_text().splitlines()))
        assert len(gold)==len(texts)>0
        pred=np.concatenate([model.score(batch).argmax(axis=1) for batch in batches(texts,32)])
        bas=[vader(va,t) for t in texts]
        def metrics(x): return dict(n=len(gold),accuracy=accuracy_score(gold,x),macro_f1=f1_score(gold,x,average='macro'),confusion=confusion_matrix(gold,x,labels=[0,1,2]).tolist())
        a.out.write_text(json.dumps({'source':'TweetEval sentiment English test set; possible development overlap; not current Mastodon validation','xlmt':metrics(pred),'vader':metrics(bas)},indent=2))
    else:
        data=list(sample(a.private,a.cap,a.hosts))
        with a.out.open('w') as f:
            for batch in batches(data,32):
                scores=model.score([x['text'] for x in batch])
                for d,pv in zip(batch,scores):
                    t=d.pop('text');d['p']=[round(float(x),6) for x in pv];d['y']=int(pv.argmax());d['v']=vader(va,t) if d['lang']=='en' else None
                    f.write(json.dumps(d)+'\n')
                f.flush()
        print(len(data))
if __name__=='__main__':main()
