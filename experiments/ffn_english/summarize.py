"""Check split, selection, sample alignment. Estimate paired uncertainty by book."""
import json
import hashlib
import shutil
import statistics as st
from itertools import product
from .data import WORK, DIR, dataset, BOOKS, PREFIX, N, SHA

def read(name):
    return json.loads((WORK/name).read_text("utf8"))

def clustered(diff):
    # Enumerate all 6^6 ordered bootstrap replicates (one sampling unit per book).
    n=len(diff)
    values=sorted(sum(row)/n for row in product(diff,repeat=n))
    return [values[int(p*(len(values)-1))] for p in (.025,.975)]

def run():
    data=dataset()
    tag,fit,ev=map(read,("collect.json","train.json","replay.json"))
    assert tag["corpus"]==SHA and len(tag["parity"])==2
    assert set(fit["models"])=={"raw","fixed",*list("ABCDE")}
    out={"groups":fit["groups"],"validation":{},"full":{},"selected":{}}
    for phase in ("train","val","test"):
        files=[f for f in tag["shards"] if f["phase"]==phase]
        assert sum(sum(r["groups"]) for r in files)==fit["groups"][phase]
        subset=[r for r in data if r[0]==phase]
        assert [b for r in files for b in r["books"]]==[r[1] for r in subset]
        if phase=="train":
            continue
        step=2 if phase=="val" else 1
        rows=ev[phase]
        assert [(x["book"],x["offset"]) for x in rows]==[(r[1],r[2]) for r in subset[::step]]
        assert [x["groups"] for x in rows]==[v for r in files for v in r["prefixes"]][::step]
        assert all(abs(x["scores"]["teacher"][0])<1e-10 for x in rows)
        assert ev["prefix"]==PREFIX and ev["scored"]==N-PREFIX
    test=ev["test"]
    checks=read("controls.json")
    assert checks["alpha"]==ev["gains"]["B"] and len(checks["rows"])==len(test)
    for row,other in zip(test,checks["rows"]):
        assert (row["book"],row["offset"])==(other["book"],other["offset"])
        row["scores"].update(other["scores"])
    books=sorted(set(x["book"] for x in test))
    assert len(books)==6 and len(test)==48
    for key in ev["val"][0]["scores"]:
        out["validation"][key]=st.mean(r["scores"][key][0] for r in ev["val"])
    for kind in "ABCDE":
        valid=out["validation"]
        choice=min([(valid["raw"],0),(valid[kind+"_quarter"],.25),(valid[kind],1)])
        assert ev["gains"][kind]==choice[1]
        f=fit["models"][kind]
        assert f["best_epoch"]==min(range(1,len(f["history"])+1),key=lambda i:f["history"][i-1][1])
        assert f["path_rel_l2"] < 1.e-4
    for key in test[0]["scores"]:
        vals=[r["scores"][key] for r in test]
        kl,nll,top1=map(st.mean,zip(*vals))
        diff=[st.mean(r["scores"][key][0]-r["scores"]["raw"][0] for r in test if r["book"]==b)
              for b in books]
        dnll=[st.mean(r["scores"][key][1]-r["scores"]["raw"][1] for r in test if r["book"]==b)
              for b in books]
        out["full"][key]=dict(kl=kl,nll=nll,top1=top1,kl_change=st.mean(diff),
            wins=sum(x<0 for x in diff),kl_delta_by_book=dict(zip(books,diff)),interval=clustered(diff),
            nll_change=st.mean(dnll),nll_interval=clustered(dnll))
        if key in fit["models"]:
            out["full"][key]["local"]=fit["models"][key]["test"]["macro_nmse"]
    for k,v in ev["gains"].items():
        out["selected"][k]={"alpha":v,"row":{0:"raw",.25:k+"_quarter",1:k}[v]}
    key=out["selected"]["B"]["row"]
    out["B_checks"]={}
    for other in ("fixed_matched","B_mean_matched","B_small_matched","pool"):
        diff=[st.mean(r["scores"][key][0]-r["scores"][other][0] for r in test if r["book"]==b)
              for b in books]
        out["B_checks"][other]=dict(delta=st.mean(diff),wins=sum(x<0 for x in diff),interval=clustered(diff))
    small=read("small/train.json")
    sr=read("small/replay.json")
    assert len(sr)==48
    for a,b in zip(test,sr):
        assert all(a[k]==b[k] for k in ["book","offset","groups"])
        assert abs(a["scores"]["raw"][0]-b["scores"]["raw"][0])<1e-6
    assert all(small["groups"][k]==fit["groups"][k] for k in ["val","test"])
    out["small"]={}
    for k in "ABCDE":
        small_kl=st.mean(x["scores"][k][0] for x in sr)
        deltas=[st.mean(a["scores"][k][0]-b["scores"][k][0]
                 for a,b in zip(test,sr) if a["book"]==book) for book in books]
        out["small"][k]=dict(local=small["models"][k]["test"]["macro_nmse"],
            kl=small_kl,large_minus_small=st.mean(deltas),large_wins=sum(x<0 for x in deltas),
            interval=clustered(deltas))
    out["checkpoints"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                        [WORK/(k+".pt") for k in ["stats",*"ABCDE"]]}
    out["audit"]="passed"
    (WORK/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n","utf8")
    for k,v in out["full"].items():
        print(k,*[round(v.get(t,-1),6) for t in ("local","kl","nll","top1","kl_change","wins")],v["interval"])
    print(out["selected"])
    print(out["small"])
    archive=DIR/"results"
    archive.mkdir(exist_ok=True)
    for name in ("collect","train","replay","small/train","small/replay","summary","merged","controls"):
        shutil.copyfile(WORK/(name+".json"),archive/(name.replace("/","_")+".json"))

if __name__=="__main__":
    run()
