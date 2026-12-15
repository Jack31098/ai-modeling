"""Pre-specified matched comparisons. Resample sources, not overlapping byte targets."""
import json, csv, hashlib, statistics
import numpy as np
from .wiki import SAVE, OUT, RUN, CACHE, sha, wiki, N
from .pairs import pairs
from experiments.ffn_english.data import dataset
from pathlib import Path

def save(path,data):
    path.write_text(json.dumps(data,indent=1,allow_nan=False)+"\n","utf8")

def quality(rows,k):
    a=np.array([r["scores"][k] for r in rows])
    assert np.isfinite(a).all()
    return dict(zip(("kl","nll","agreement","next_kl","next_nll"),a.mean(0)[:5]))

def flips(rows,k):
    a=np.array([r["scores"][k][5] for r in rows]).reshape(-1,2)
    # Each margin is signed wrt that row's true byte, which reverses within a pair.
    assert all(l["pair"]==r["pair"] and l["y"]==r["alt"] for l,r in zip(rows[::2],rows[1::2]))
    return dict(pairs=len(a),acc=float((a>0).mean()),both=int((a>0).all(1).sum()),
                mean_margin=a.mean(),positive_pair_sum=int((a.sum(1)>0).sum()),ties=int((a==0).sum()))

def interval(rows,k,b,ix):
    by_doc={}
    for r in rows:
        d=np.array(r["scores"][k][:2])-r["scores"][b][:2]
        by_doc.setdefault(r["doc"],[]).append(d)
    x=np.stack([np.mean(ds,axis=0) for ds in by_doc.values()])
    lo,hi=np.percentile(x[ix].mean(1),[2.5,97.5],axis=0)
    return {key:dict(delta=x[:,j].mean(),lo=lo[j],hi=hi[j],wins=int((x[:,j]<0).sum()),docs=len(x))
            for j,key in enumerate(["kl","nll"])}

def audit_training(config):
    import random
    books=[r for r in dataset() if r[0]=="train"]
    random.Random(935).shuffle(books)
    corpora={"W":[r for r in wiki() if r[0]=="train"],"G":books}
    hist={k:json.loads((CACHE/f"{k}_history.json").read_text("utf8")) for k in ("W","G","M")}
    indices={}
    for name,level in config["levels"].items():
        rows=hist[name[0]][:level["steps"]]
        data=[]
        for r in rows:
            group=corpora[r["domain"]][r["start"]:r["start"]+config["config"]["batch"]]
            assert sha(b"".join(t[-1] for t in group))==r["data_sha256"]
            data.extend((r["domain"],t[1],t[2]) for t in group)
        assert len(set(data))==level["windows"]==len(data)
        assert sum(row["closed"] for row in rows)==level["groups"]
        assert sha((SAVE/(name+".pt")).read_bytes())==level["checkpoint_sha256"]
        indices[name]=data
    assert indices["W1"]==indices["W2"][:384] and indices["W2"]==indices["W4"][:768]
    if "W4b" in indices:
        assert indices["W4"]==indices["W4b"][:1536]
    assert set(indices["M1"])==set(indices["G1"][:192]+indices["W1"][:192])
    save(SAVE/"samples.json",indices)
    save(SAVE/"history.json",hist)
    return dict(indices_sha=sha((SAVE/"samples.json").read_bytes()),history_sha=sha((SAVE/"history.json").read_bytes()),
                confirmed_nested=True,confirmed_mixed=True)

def run():
    cfg=json.loads((OUT/"training.json").read_text("utf8"))
    e=json.loads((SAVE/"evaluation.json").read_text("utf8"))
    assert sha((OUT/"training.json").read_bytes())==e["training"]
    stats=dict(run=RUN,training_audit=audit_training(cfg),evaluation_sha=sha((SAVE/"evaluation.json").read_bytes()),
               eval_elapsed=e["invocation_s"],eval_peak=e["peak"],quality={},contrasts={},routes={},tasks={})
    variants=e["variants"]
    assert len(e["sets"]["G"])==len(e["sets"]["W"])==48
    fixed={"G":dataset(),"W":list(wiki())}
    with (OUT/"curves.csv").open("w",encoding="utf8",newline="") as f:
        table=csv.writer(f,lineterminator="\n")
        table.writerow(["test","variant","gate_training_bytes","suffix_kl","true_nll","teacher_top1","next_kl","next_nll",
                        "order_accuracy","pairs_correct","pairs","mean_correct_margin"])
        for name,rows in e["sets"].items():
            paired=name in ("pairs","aligned")
            if not paired:
                expected=[sha(r[-1]) for r in fixed[name] if r[0]=="test"]
                assert [r["sha"] for r in rows]==expected
            else:
                stats["routes"][name]=dict(n=len(rows),covered=sum(r["routing"]["covered"] for r in rows),
                    same=sum(r["routing"]["same_block"] for r in rows),
                    middle=sum(r["routing"]["same_block"] and [t%4 for t in r["routing"]["first_eligible"]]==[1,2] for r in rows))
            stats["quality"][name]={}
            for k in variants:
                d=quality(rows,k)
                if paired:
                    d.update(flips(rows,k))
                stats["quality"][name][k]=d
                level=k.split("_")[0]
                table.writerow([name,k,cfg["levels"].get(level,{}).get("bytes",0)]+[d.get(z,"") for z in
                               ("kl","nll","agreement","next_kl","next_nll","acc","both","pairs","mean_margin")])
            if paired:
                # A descriptive subset only. The complete test above stays primary.
                sub=[x for left,right in zip(rows[::2],rows[1::2])
                     if min(z["scores"]["teacher"][5] for z in (left,right))>0 for x in (left,right)]
                extra={"teacher_correct_pairs":len(sub)//2,
                       "both_within_teacher_correct":{k:flips(sub,k)["both"] for k in variants} if sub else {},
                       "changed_decisions_when_shuffled":{l:sum(
                           (r["scores"][l+"_order"][5]>0)!=(r["scores"][l+"_shuffle"][5]>0)
                           for r in rows) for l in cfg["levels"]}}
                stats.setdefault("pair_checks",{})[name]=extra
                for task in sorted(set(r["task"] for r in rows)):
                    by_task=[r for r in rows if r["task"]==task]
                    stats["tasks"][task]={k:flips(by_task,k) for k in variants}
                continue
            n=len(set(r["doc"] for r in rows))
            ix=np.random.default_rng(999).integers(0,n,(10000,n))
            compare=[("B","raw")]
            for l in cfg["levels"]:
                compare.extend([(l+"_gate","B"),(l+"_order","B"),(l+"_order",l+"_gate"),(l+"_order",l+"_shuffle")])
            for k in ("gate","order"):
                compare.extend([(a+"_"+k,b+"_"+k) for a,b in (("W1","G1"),("M1","W1"),("M1","G1"),("W4","W1"))])
            stats["contrasts"][name]={a+" minus "+b:interval(rows,a,b,ix) for a,b in compare}
    old=json.loads((OUT.parents[1]/"ffn_english"/"results"/"replay.json").read_text("utf8"))["test"]
    stats["legacy_G_max_abs_kl"]={k:max(abs(o["scores"][key][0]-r["scores"][k][0]) for o,r in zip(old,e["sets"]["G"]))
                                   for k,key in [("B","B_quarter"),("raw","raw")]}
    print(stats["routes"],stats["legacy_G_max_abs_kl"])
    save(OUT/"summary.json",stats)
    for k in variants:
        q=stats["quality"]
        print(k,*[round(q[t][k][m],6) for t in ("G","W") for m in ("kl","nll")],
              q["pairs"][k]["acc"],q["pairs"][k]["both"],q["aligned"][k]["both"])
if __name__=="__main__":
    run()
