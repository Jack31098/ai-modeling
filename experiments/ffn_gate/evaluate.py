"""FP32, byte-aligned teacher forcing. Cache each test prediction once per checkpoint."""
from .path import Engine,torch,OUT,CACHE,SAVE,N,PREFIX,batch_ids,measures,tick,write,sha,RUN
from .train import read,lock
from .wiki import wiki
from .pairs import pairs,audit
from .align import aligned
import json,hashlib,random

FIELDS=["kl","nll","agreement","next_kl","next_nll","margin"]
def variants():
    report=json.loads((OUT/"training.json").read_text("utf8"))
    v={"teacher":("teacher",None),"raw":("raw",None),"B":("B",None)}
    for label,r in report["levels"].items():
        p=SAVE/(label+".pt")
        assert sha(p)==r["checkpoint_sha256"]
        ck=read(p)
        assert ck["n"]==r["windows"] and ck["run"]==report["config"]
        for k in ("gate","order","shuffle"):
            v[label+"_"+k]=(k,ck["theta"]["order" if k=="shuffle" else k].detach())
    return v

def score(y,ref,truth,alt):
    lp=y.double().log_softmax(-1)
    correct=lp.gather(-1,truth[...,None])[:,0,0]
    first=(ref[:,0].exp()*(ref[:,0]-lp[:,0])).sum(-1)
    margin=correct-lp[:,0].gather(-1,alt[:,None]).squeeze(-1) if alt is not None else correct*0
    extra=torch.stack([first,-correct,margin],-1)
    assert extra.isfinite().all()
    return [a+b for a,b in zip(measures(y,ref,truth),extra.tolist())]

def tests(e):
    for key,seq in (("G",e.split),("W",list(wiki()))):
        yield key,[dict(doc=doc,offset=off,prefix=b,sha=hashlib.sha256(b).hexdigest()) for p,doc,off,b in seq if p=="test"]
    yield "pairs",pairs()
    fixed=aligned()
    if fixed:
        yield "aligned",fixed

@torch.no_grad()
def run():
    start=tick()
    e=Engine()
    settings=variants()
    report=dict(run=RUN,fields=FIELDS,training=sha(OUT/"training.json"),variants=list(settings),
                setup=tick()-start,sets={},timings={})
    for name,rows in tests(e):
        pair=name in ("pairs","aligned")
        report["sets"][name]=[]
        for i in range(0,len(rows),8):
            chunk=rows[i:i+8]
            ids=torch.tensor([list(r["prefix"]) for r in chunk],device="cuda",dtype=torch.long)
            out=[{**{k:v for k,v in r.items() if k!="prefix"},"scores":{}} for r in chunk]
            key=hashlib.sha256("".join(d["sha"] for d in out).encode()).hexdigest()
            part=CACHE/f"score-{name}-{i}.json"
            if part.exists():
                cache=json.loads(part.read_text("utf8"))
                assert cache["key"]==key and cache["training"]==report["training"]
                report["sets"][name].extend(cache["out"])
                report["timings"][part.stem]=cache["time"]
                continue
            t=tick()
            state=e.encode(ids)
            timing=dict(encode=tick()-t)
            for o,n in zip(out,state[2].tolist()):
                o["groups"]=n
            if pair:
                truth=torch.tensor([[r["y"]] for r in chunk],device="cuda")
                alt=torch.tensor([r["alt"] for r in chunk],device="cuda")
                for o,item in zip(out,audit(state,chunk)):
                    o["routing"]=item
                    assert item["covered"]
            else:
                truth=ids[:,PREFIX:]
                alt=None
            for name_k,(kind,theta) in settings.items():
                t=tick()
                scores=e.forward(state,kind,theta)
                timing[name_k]=tick()-t
                if kind=="teacher":
                    ref=scores.double().log_softmax(-1)
                for row,values in zip(out,score(scores,ref,truth,alt)):
                    row["scores"][name_k]=values
            report["sets"][name].extend(out)
            report["timings"][part.stem]=timing
            write(part,dict(training=report["training"],key=key,out=out,time=timing))
            print(name,i,len(chunk),round(tick()-start,1))
        write(CACHE/"evaluation.json",report)
    report.update(invocation_s=tick()-start,peak=torch.cuda.max_memory_allocated())
    write(SAVE/"evaluation.json",report)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--causal-smoke",action="store_true")
    mode.add_argument("--causal-attribution",action="store_true")
    args=parser.parse_args()
    with lock():
        if args.causal_attribution:
            from .attribution import run_attribution
            run_attribution()
        elif args.causal_smoke:
            from .smoke4 import run_smoke
            run_smoke()
        else:
            run()
