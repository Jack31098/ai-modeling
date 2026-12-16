"""Offline paired analysis. Cluster by book/article before resampling; no model loads."""
import hashlib,json,math
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

RUN=Path(__file__).parent/"results"/"qwen3-b14-ce1024-20261215"
ARMS=("add_ce","gate_ce")
ALL=("dense","rule_mean","fixed_mean")+ARMS
PAIRS=[("gate_ce","add_ce")]+[(x,y) for x in ARMS for y in ("rule_mean","fixed_mean")]
D=("G","W")


def read(path):
    return json.loads(path.read_text("utf8"))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def mean(rows):
    return {k:np.mean([x["scores"][k] for x in rows],axis=0).tolist() for k in ALL}


def audit(r,design):
    assert r["design"]==fingerprint(design) and r["after"]==r["backbone"]
    assert r["parity"]["cache_zero_exact"] and r["parity"]["coalesced_max_abs"]<.003
    assert len(r["steps"])==1024 and len(r["probes"])==72
    assert set(map(int,r["validation"]))==set(map(int,r["snapshots"]))=={0,128,512,1024}
    for k in ARMS:
        assert all(math.isfinite(x[k][0]) and math.isfinite(x[k][1]) and x[k][1]>0 for x in r["steps"])
        arm=r["seam"]["arms"][k]
        assert arm["projected"]==[arm["next_slot"]]*14
        assert arm["discarded_diff"]==0 and arm["future_before"]<1e-5<arm["future_after"]
    for phase,rows in [("val",v) for v in r["validation"].values()]+[("test",r["test"])]:
        for m,w in zip(design["manifest"][phase],rows,strict=True):
            for kind,n in (("dense",192),("compact",m["n"])):
                assert w["kv"][kind]==[14*8192*(192+n+2*t) for t in (0,15)]
            assert set(w["scores"])==set(ALL)
            assert all(math.isfinite(z) for v in w["scores"].values() for z in v)
            assert w["scores"]["dense"][0]==0
    for p in r["probes"]:
        assert p["qualified"]==(min(p["margins"]["dense"])>0)
        for k in ALL:
            assert len(p["margins"][k])==(2 if k=="dense" or p["qualified"] else 0)


def stats(rows,meta,spec):
    assert len(meta)==len(rows)
    rng=np.random.default_rng(spec["cluster_seed"])
    values=np.array([[w["scores"][k] for k in ALL] for w in rows],dtype=np.float64)
    groups={}
    means={}
    boots={}
    for d in D:
        docs=defaultdict(list)
        for i,m in enumerate(meta):
            if m["d"]==d:
                docs[m["doc"]].append(i)
        # All documents within a domain have the same number of windows here.
        assert len({len(v) for v in docs.values()})==1
        groups[d]=[i for v in docs.values() for i in v]
        docmeans=np.stack([values[v].mean(axis=0) for v in docs.values()])
        means[d]=docmeans.mean(axis=0)
        counts=rng.multinomial(len(docs),np.full(len(docs),1/len(docs)),size=spec["bootstrap_draws"])
        boots[d]=((counts@docmeans.reshape(len(docs),-1))/len(docs)).reshape(len(counts),len(ALL),2)
    means["all"]=values.mean(axis=0)
    means["macro"]=(means["G"]+means["W"])/2
    boots["all"]=sum(boots[d]*len(groups[d]) for d in D)/len(rows)
    boots["macro"]=(boots["G"]+boots["W"])/2
    summary={}
    for d in ("all","macro","G","W"):
        result=summary[d]=dict(means={k:m.tolist() for k,m in zip(ALL,means[d])},changes={})
        for k,ref in PAIRS:
            i,j=ALL.index(k),ALL.index(ref)
            delta=means[d][i]-means[d][j]
            b=boots[d][:,i]-boots[d][:,j]
            diff=result["changes"][k+"-"+ref]=dict(delta=delta.tolist(),
                 ci95=np.quantile(b,[.025,.975],axis=0).T.tolist())
            if d!="macro":
                select=groups.get(d,range(len(rows)))
                x=values[list(select),i]-values[list(select),j]
                diff.update(lower_windows=(x<0).sum(axis=0).tolist(),median=np.median(x,axis=0).tolist())
        if d=="macro":
            continue
        select=groups.get(d,range(len(rows)))
        z=values[list(select)]
        result["tail"]={}
        for i,k in enumerate(ALL[1:],1):
            x=z[:,i]-z[:,0]
            m=math.ceil(.05*len(z))
            result["tail"][k]=dict(worst5_mean=np.sort(x,axis=0)[-m:].mean(axis=0).tolist(),
                p95=np.quantile(x,.95,axis=0).tolist(),above_half=(x>.5).sum(axis=0).tolist(),
                maximum=x.max(axis=0).tolist(),
                largest=[meta[select[u]]["doc"] for u in x.argmax(axis=0)])
    return summary


def evaluate_pairs(probes):
    result={}
    for task in ("entity","number","order","overall"):
        rows=[p for p in probes if task in ("overall",p["task"])]
        ok=[p for p in rows if p["qualified"]]
        result[task]=dict(proposed=len(rows),qualified=len(ok),
            both={k:sum(min(p["margins"][k])>0 for p in ok) for k in ALL})
    return result


def summarize(log,design):
    audit(log,design)
    val={n:mean(rows) for n,rows in log["validation"].items()}
    curves={str(i):{k:float(np.mean([x[k][0] for x in log["steps"][i-128:i]]))
                      for k in ARMS} for i in range(128,1025,128)}
    cross={}
    for j,q in enumerate(("kl","nll")):
        delta=[val[str(i)]["gate_ce"][j]-val[str(i)]["add_ce"][j] for i in (128,512,1024)]
        cross[q]=dict(deltas=delta,crossed=min(delta)<0<max(delta))
    tailtime=sum(x["seconds"] for x in log["steps"])
    return dict(validation=val,cross=cross,train128=curves,
        val_paired={n:stats(log["validation"][n],design["manifest"]["val"],design["spec"])
                       ["all"]["changes"]["gate_ce-add_ce"] for n in ("128","512","1024")},
        test=stats(log["test"],design["manifest"]["test"],design["spec"]),
        paired_train_seconds=tailtime,elapsed_s=log["seconds"],peak_allocated=log["peak"],
        peak_reserved=log["reserved"],clipped={k:sum(x[k][1]>1 for x in log["steps"]) for k in ARMS},
        probes=evaluate_pairs(log["probes"]),mina=log["mina"]["scores"],
        kv={k:[sum(x["kv"][k][j] for x in log["test"]) for j in (0,1)] for k in ("dense","compact")})


def report():
    design=read(RUN/"design.json")
    logs=[read(RUN/f"{s}.json") for s in design["spec"]["seeds"] if (RUN/f"{s}.json").exists()]
    assert logs
    result=dict(metrics=["teacher KL","true-token NLL"],tail_metrics=["KL","NLL minus dense"],
                draws=design["spec"]["bootstrap_draws"],seeds={})
    for log in logs:
        result["seeds"][str(log["seed"])]=summarize(log,design)
    if len(logs)>1:
        a,b=logs
        assert a["design"]==b["design"] and a["after"]==b["after"]
        assert all(x["kv"]==y["kv"] and all(x["scores"][k]==y["scores"][k] for k in ALL[:3])
                   for x,y in zip(a["test"],b["test"],strict=True))
        # Average losses per window. Seeds are not extra documents.
        avg=[dict(scores=mean(pair)) for pair in zip(a["test"],b["test"],strict=True)]
        result["across_seeds"]=stats(avg,design["manifest"]["test"],design["spec"])
    (RUN/"summary.json").write_text(json.dumps(result,allow_nan=False,separators=(",",":"))+"\n","utf8")
    return result


if __name__=="__main__":
    for seed,obj in report()["seeds"].items():
        print(seed,obj["cross"],obj["test"]["all"]["changes"]["gate_ce-add_ce"])
