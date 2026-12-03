"""Fetch public local Mastodon timeline samples. Private workdir only, not for distribution."""
import argparse, concurrent.futures as cb, datetime as dt, hashlib, html, json, os, re, time, urllib.error, urllib.parse, urllib.request
from pathlib import Path
from html.parser import HTMLParser
ROOT=Path(__file__).resolve().parent
class Text(HTMLParser):
    def __init__(self):
        super().__init__(); self.parts=[]
    def handle_data(self,x): self.parts.append(x)
    def handle_starttag(self,t,a):
        if t in {"br","p","li"}: self.parts.append(" ")
def clean(value):
    p=Text(); p.feed(value or '')
    t=re.sub(r"https?://\S+","http",''.join(p.parts))
    t=re.sub(r"(?<!\w)@[\w.\-]+(?:@[\w.\-]+)?","@user",t)
    return re.sub(r"\s+"," ",t).strip()
def ts(x): return dt.datetime.fromisoformat(x.replace("Z","+00:00"))
def collect(host, config, args, salt):
    label, zone, languages=config
    out=args.private/(host+".jsonl")
    audit={"host":host,"label":label,"zone":zone,"requested_start":args.start,"requested_end":args.end,"pages":0,"seen":0,"eligible":0,"oldest_seen":None,"newest_seen":None,"status":"page_cap"}
    start,end=ts(args.start),ts(args.end); seen=set(); cursor=None
    with out.open('w') as f:
        for i in range(args.pages):
            p={'local':'true','limit':40}
            if cursor: p['max_id']=cursor
            req=urllib.request.Request('https://'+host+'/api/v1/timelines/public?'+urllib.parse.urlencode(p),headers={'Accept':'application/json','User-Agent':'DiurnalSentimentResearch/1.0 (public timeline aggregate analysis)'})
            try:
                with urllib.request.urlopen(req,timeout=18) as resp:
                    batch=json.load(resp); remaining=resp.headers.get('X-RateLimit-Remaining')
            except urllib.error.HTTPError as e:
                audit['status']=f'http_{e.code}';break
            except (OSError,ValueError) as e:
                audit['status']=type(e).__name__;break
            if not isinstance(batch,list) or not batch:
                audit['status']='empty_or_nonlist';break
            audit['pages']+=1
            for x in batch:
                id=x.get('id')
                if not id or id in seen: continue
                seen.add(id); audit['seen']+=1
                created=x.get('created_at')
                if not created: continue
                d=ts(created)
                audit['oldest_seen']=min(created,audit['oldest_seen'] or created)
                audit['newest_seen']=max(created,audit['newest_seen'] or created)
                a=x.get('account') or {}; lng=x.get('language')
                if not start<=d<end or lng not in languages or x.get('reblog') or x.get('visibility')!='public' or x.get('sensitive') or x.get('spoiler_text') or a.get('bot') or not a.get('id'):continue
                t=clean(x.get('content'))
                if len(t)<8 or t in ('http','@user'): continue
                f.write(json.dumps({'host':host,'ts':created,'lang':lng,'text':t,'author':hashlib.blake2b((host+':'+a['id']).encode(),key=salt,digest_size=12).hexdigest()},ensure_ascii=False)+'\n')
                audit['eligible']+=1
            f.flush()
            if audit['oldest_seen'] and ts(audit['oldest_seen'])<start:
                audit['status']='start_reached';break
            nxt=batch[-1].get('id')
            if not nxt or nxt==cursor:
                audit['status']='cursor_stalled';break
            if remaining and int(remaining)<=2:
                audit['status']='rate_guard';break
            cursor=nxt
            time.sleep(0.18)
    (args.private/(host+'.audit')).write_text(json.dumps(audit))
    return audit
def main():
    p=argparse.ArgumentParser();p.add_argument('--start',required=True);p.add_argument('--end',required=True);p.add_argument('--private',type=Path,required=True);p.add_argument('--pages',type=int,default=100);p.add_argument('--hosts',nargs='+');a=p.parse_args()
    if not 1<=a.pages<=120 or ts(a.start)>=ts(a.end):p.error('invalid window or page cap')
    a.private.mkdir(mode=0o700,parents=True,exist_ok=True);os.chmod(a.private,0o700)
    salt=os.urandom(32);cfg=json.loads((ROOT/'sources.json').read_text())
    with cb.ThreadPoolExecutor(max_workers=5) as ex:
        for future in cb.as_completed([ex.submit(collect,h,cfg[h],a,salt) for h in (a.hosts or cfg)]):
            print(json.dumps(future.result(),ensure_ascii=False),flush=True)
if __name__=='__main__':main()
