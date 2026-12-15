"""Run only via python -m experiments.ffn_gate.evaluate --causal-smoke."""
from .path import Engine, torch, OUT, WORK, SAVE, CACHE, L, PREFIX, N, sha, write, tick, measures
from .causal import encode, prefill, resume, pool, expand, Route
from .wiki import wiki
from .pairs import pairs
from dataclasses import replace
from pathlib import Path
import hashlib, json, time, statistics

ID="causal4-m1-20261215"
RESULT=OUT/(ID+".json")
ARMS=("dense","raw","B","mean")
TRACE=["projection_rows","Q","new_K","new_V","previous_KV","attention_queries","attention_keys","K","V"]
ROW_BYTES=1536*4*2*L


def identity(b):
    return hashlib.sha256(b).hexdigest()


def check_trace(trace,new,old):
    if not new:
        assert not trace
        return None
    assert len(trace)==L==26
    for item in trace:
        assert item==[new,new,new,new,old,new,old+new,old+new,old+new],item
    return trace[0]


def inventory(state,n):
    total={}
    pointers=set()
    def visit(t,name):
        storage=t.untyped_storage()
        assert t.is_contiguous() and storage.nbytes()==t.numel()*t.element_size()
        assert storage.data_ptr() not in pointers
        pointers.add(storage.data_ptr())
        total[name]=total.get(name,0)+storage.nbytes()
    assert len(state.kv)==2*L
    for k,t in state.kv.items():
        assert t.shape==(1,16,n,96) and t.dtype==torch.float32
        visit(t,"inner"+k[-1])
    assert total["innerK"]==total["innerV"]==n*ROW_BYTES//2
    for k,t in state.outer.items():
        label=k.split(".")[-1]
        if label in ("K","V"):
            label="encoder_KV" if ".encoder." in k else "decoder_KV"
        visit(t,label)
    visit(state.anchor,"anchor")
    total["total_tensor_bytes"]=sum(total.values())
    return total,pointers


def parity_test(e,ids):
    batch=e.encode(ids)
    return e.forward(batch,"teacher").double().log_softmax(-1)


def ablations(e,seams,encoded,prefix,observed,outputs):
    # Never re-pool after perturbation. The suffix reader receives only the
    # allowed tensors. It computes the last root step as well as all new steps.
    x,a,b=encoded
    discarded=[prefix,x,a.at,a.residual,a.p,b.at,b.residual,b.p]
    for seam in seams:
        _,ptr=inventory(seam,next(iter(seam.kv.values())).size(-2))
        assert all(t.untyped_storage().data_ptr() not in ptr for t in discarded)
    for item in discarded:
        if item.is_floating_point():
            item.fill_(float("nan"))
        else:
            item.fill_(-1)
    out={}
    for tag,seam,orig in zip(("outer","strict"),seams,outputs):
        again,_=resume(e,seam,observed)
        diff=float((again-orig).abs().max())
        assert torch.equal(again,orig),diff
        # Positive control for KV use past the first prediction.
        bad={k:(torch.zeros_like(t) if k.endswith(".V") else t) for k,t in seam.kv.items()}
        changed,_=resume(e,replace(seam,kv=bad),observed)
        impact=float((changed[:,1:]-orig[:,1:]).abs().max())
        assert impact>1e-5 and torch.equal(changed[:,0],orig[:,0])
        out[tag]=dict(poison_max_abs=diff,zero_V_later_max_abs=impact)
    normal,strict=seams
    # Same permitted inner tensors. Remove a retained outer channel explicitly.
    clean={k:(torch.zeros_like(t) if k.endswith(".ssm") else t) for k,t in normal.outer.items()}
    altered,_=resume(e,replace(normal,outer=clean),observed)
    out["zero_outer_ssm_max_abs"]=float((altered-outputs[0]).abs().max())
    assert out["zero_outer_ssm_max_abs"]>0
    for z in normal.outer.values():
        z.fill_(float("nan"))
    normal.anchor.fill_(float("nan"))
    fresh,_=resume(e,strict,observed)
    assert torch.equal(fresh,outputs[1])
    out["strict_poison_outer_max_abs"]=float((fresh-outputs[1]).abs().max())
    # Never feed the correct answer before scoring it. Change only future
    # teacher-forced bytes, check logits through the first changed target.
    alt=observed.clone()
    cut=alt.shape[1]//2
    alt[:,cut:]=alt[:,cut:]^1
    edited,_=resume(e,strict,alt)
    err=float((edited[:,:cut+1]-fresh[:,:cut+1]).abs().max())
    assert err<.002 and (edited[:,cut+1:]-fresh[:,cut+1:]).abs().max()>0
    out["strict_future_max_abs"]=err
    return out


def boundaries(device):
    for n in range(1,13):
        x=torch.arange(2*n,dtype=torch.float,device=device).view(1,n,2)
        b=Route(torch.zeros_like(x),torch.arange(n,device=device),torch.ones(n,device=device))
        z,r,pos,g=pool(x,b,True)
        assert z.size(1)==g+n%4 and g==n//4
        assert torch.equal(z[:,g:],x[:,4*g:])
        y=expand(z,r,"test",None,None)
        if g:
            assert not y[:,:3].count_nonzero() and y[:,3].count_nonzero()
            assert pos[:g].tolist()==list(range(3,g*4,4))
            assert torch.equal(z[0,:g],x[:,:4*g].reshape(g,4,2).mean(1))


def examples(e):
    old=json.loads((SAVE/"evaluation.json").read_text("utf8"))
    prev=json.loads((OUT/"summary.json").read_text("utf8"))
    assert sha(SAVE/"evaluation.json")==prev["evaluation_sha"]
    tasks=[]
    for source,rows,indices in [("G",e.split,(0,8)),("W",list(wiki()),(0,1))]:
        test=[r for r in rows if r[0]=="test"]
        for j in indices:
            _,doc,offset,data=test[j]
            ref=old["sets"][source][j]
            assert identity(data)==ref["sha"] and (doc,offset)==(ref["doc"],ref["offset"])
            tasks.append((dict(source=source,index=j,doc=doc,sha=ref["sha"]),data))
    r=old["sets"]["pairs"]
    p=pairs()
    assert len(r)==len(p)==64
    for i in range(0,len(p),2):
        if min(z["scores"]["teacher"][5] for z in r[i:i+2])<=0:
            continue
        for j in (i,i+1):
            a=p[j]
            assert a["sha"]==r[j]["sha"] and a["y"]==r[j]["y"] and a["alt"]==r[j]["alt"]
            tasks.append((dict(source="pairs",index=j,pair=a["pair"],task=a["task"],
                               alt=a["alt"],sha=a["sha"]),a["prefix"]+bytes([a["y"]])))
    assert len(tasks)==4+2*prev["pair_checks"]["pairs"]["teacher_correct_pairs"]
    return tasks


def evaluate_one(e,theta,meta,data,first):
    start=tick()
    device=theta.device
    prefix=torch.tensor([list(data[:PREFIX])],device=device)
    history={}
    encoded=encode(e.w,prefix,save=history)
    x,a,b=encoded
    n=x.size(1)
    assert n==b.p.numel() and n>=4 and a.at[b.at].max()<PREFIX
    g,tail=divmod(n,4)
    info=dict(**meta,n=n,groups=g,tail=tail,first_stage=a.p.numel(),suffix_bytes=len(data)-PREFIX,
              encode_sec=tick()-start,arms={})
    # No suffix data is allowed in the prefix API. The reference has its own
    # full-sequence invocation and no state is handed to any candidate.
    held=None
    truth=torch.tensor([list(data[PREFIX:])],device=device)
    obs=truth[:,:-1].contiguous()
    for mode in ARMS:
        count=n if mode=="dense" else g+tail
        t=tick()
        normal,strict,trace=prefill(e,encoded,history,mode,theta)
        pre=tick()-t
        d=dict(prefill_sec=pre,prefix_trace=check_trace(trace,count,0),positions=count)
        for kind,seam in (("outer",normal),("strict",strict)):
            sizes,_=inventory(seam,count)
            t=tick()
            y,tr=resume(e,seam,obs)
            duration=tick()-t
            assert y.shape==(1,truth.size(1),256) and y.isfinite().all()
            new=tr[0][0] if tr else 0
            test=dict(state=sizes,resume_sec=duration,suffix_trace=check_trace(tr,new,count),
                      suffix_new_rows=new,attended_rows=count+new)
            if mode=="dense" and kind=="outer":
                ref=y.double().log_softmax(-1)
                if first:
                    orig=parity_test(e,torch.cat((prefix,truth),1))
                    kl=float((orig.exp()*(orig-ref)).sum(-1).mean())
                    info["dense_vs_previous_KL"]=kl
                    assert kl<1e-6,kl
            kl,nll,top=measures(y,ref,truth)[0]
            test.update(kl=kl,nll=nll,top1=top)
            if "alt" in meta:
                test["margin"]=float(y[0,0,truth[0,0]]-y[0,0,meta["alt"]])
            if first and mode=="mean":
                if kind=="outer":
                    held=[y]
                else:
                    held.append(y)
            d[kind]=test
        info["arms"][mode]=d
        if first and mode=="mean":
            # Check a changed continuation on the outer-preserving path too.
            alt=obs.clone()
            j=obs.size(1)//2
            alt[:,j:]^=1
            other,_=resume(e,normal,alt)
            info["outer_future_max_abs"]=float((other[:,:j+1]-held[0][:,:j+1]).abs().max())
            assert info["outer_future_max_abs"]<.002
            info["seam_test"]=ablations(e,(normal,strict),encoded,prefix,obs,held)
        del normal,strict,seam
    for k in ("outer","strict"):
        assert len({d[k]["suffix_new_rows"] for d in info["arms"].values()})==1
    info["seconds"]=tick()-start
    return info


def summarize(rows):
    text=[r for r in rows if r["source"]!="pairs"]
    tests=[r for r in rows if r["source"]=="pairs"]
    qualified=[(l,r) for l,r in zip(tests[::2],tests[1::2])
               if all(z["arms"]["dense"]["outer"]["margin"]>0 for z in (l,r))]
    sizes={k:sum(r[k] for r in text) for k in ("n","groups","tail","suffix_bytes")}
    sizes.update(compact=sizes["groups"]+sizes["tail"],old_teacher_qualified=len(tests)//2,
                 confirmed=len(qualified),pair_pool=32)
    metrics={}
    for k in ("outer","strict"):
        for arm in ARMS:
            by=lambda row: row["arms"][arm][k]
            d={f:statistics.mean(by(r)[f] for r in text) for f in ("kl","nll","top1")}
            d["per_source"]={s:{f:statistics.mean(by(r)[f] for r in text if r["source"]==s)
                                  for f in ("kl","nll")} for s in ("G","W")}
            d["state_bytes_sum"]={name:sum(by(r)["state"][name] for r in text)
                                  for name in by(text[0])["state"]}
            d["both"]=sum(min(by(l)["margin"],by(r)["margin"])>0 for l,r in qualified)
            d["correct"]=sum(by(z)["margin"]>0 for pair in qualified for z in pair)
            metrics[k+"_"+arm]=d
    return dict(counts=sizes,metrics=metrics)


def verify(report):
    """Recheck persisted traces without starting a new model or scoring job."""
    assert report["run"]==ID and report["summary"]==summarize(report["rows"])
    assert report["gate_sha"]==sha(SAVE/"M1.pt") and report["B_sha"]==sha(WORK/"B.pt")
    prior=json.loads((SAVE/"evaluation.json").read_text("utf8"))["sets"]
    expected={(s,i) for s,ids in (("G",(0,8)),("W",(0,1))) for i in ids}
    for i in range(0,len(prior["pairs"]),2):
        if min(z["scores"]["teacher"][5] for z in prior["pairs"][i:i+2])>0:
            expected.update({("pairs",i),("pairs",i+1)})
    errors=[]
    for row in report["rows"]:
        s,i=row["source"],row["index"]
        expected.remove((s,i))
        old=prior[s][i]
        assert row["sha"]==old["sha"] and row["groups"]==old["groups"]
        assert divmod(row["n"],4)==(row["groups"],row["tail"])
        if s!="pairs":
            errors.append(abs(row["arms"]["dense"]["outer"]["nll"]-old["scores"]["teacher"][1]))
        for arm in ARMS:
            d=row["arms"][arm]
            n=row["n"] if arm=="dense" else row["groups"]+row["tail"]
            assert d["positions"]==n and d["prefix_trace"]==[n,n,n,n,0,n,n,n,n]
            for k in ("outer","strict"):
                m=d[k]["suffix_new_rows"]
                assert d[k]["suffix_trace"]==([m,m,m,m,n,m,n+m,n+m,n+m] if m else None)
                z=d[k]["state"]
                assert z["innerK"]==z["innerV"]==ROW_BYTES*n//2
                assert sum(v for key,v in z.items() if key!="total_tensor_bytes")==z["total_tensor_bytes"]
                if k=="strict":
                    assert set(z)=={"innerK","innerV","anchor","total_tensor_bytes"}
    assert not expected and max(errors)<1e-5
    check=report["rows"][0]["seam_test"]
    assert check["strict_poison_outer_max_abs"]==0 and check["zero_outer_ssm_max_abs"]>0
    for k in ("outer","strict"):
        assert check[k]["poison_max_abs"]==0 and check[k]["zero_V_later_max_abs"]>0
    print("Verified stored traces and previous dense NLL. Max abs difference",max(errors))


@torch.no_grad()
def run_smoke():
    if RESULT.exists():
        prior=json.loads(RESULT.read_text("utf8"))
        verify(prior)
        print("Existing complete run",ID,prior["summary"]["counts"])
        return
    start=time.monotonic()
    train=json.loads((OUT/"training.json").read_text("utf8"))
    assert sha(WORK/"B.pt")==train["config"]["base"] and sha(WORK/"stats.pt")==train["config"]["stats"]
    assert sha(SAVE/"M1.pt")==train["levels"]["M1"]["checkpoint_sha256"]
    e=Engine(compact_only=True)
    theta=torch.load(SAVE/"M1.pt",map_location="cuda",weights_only=True)["theta"]["gate"].detach()
    _=e.constant
    del e.B,e.st
    boundaries(theta.device)
    tasks=examples(e)
    setup=tick()-start
    print("ready",ID,torch.cuda.get_device_name(),len(tasks),setup,flush=True)
    rows=[]
    for i,(meta,data) in enumerate(tasks):
        p=CACHE/f"{ID}-{i:02d}.json"
        if p.exists():
            r=json.loads(p.read_text("utf8"))
            assert all(r[k]==v for k,v in meta.items())
        else:
            r=evaluate_one(e,theta,meta,data,i==0)
            write(p,r)
        rows.append(r)
        print(i,meta["source"],r["n"],"->",r["groups"]+r["tail"],
              "seconds",round(r["seconds"],2),[round(d["outer"]["kl"],4) for d in r["arms"].values()],flush=True)
    report=dict(run=ID,prior=train["config"]["id"],gate="M1",gate_sha=sha(SAVE/"M1.pt"),
                B_sha=sha(WORK/"B.pt"),model_sha=json.loads(Path("model-locks/hnet-2stage-l.json").read_text("utf8"))["sha256"],
                gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),dtype="FP32",trace_fields=TRACE,
                layers=L,kv_bytes_per_position=ROW_BYTES,summary=summarize(rows),rows=rows,setup_sec=setup,
                invocation_sec=tick()-start,peak_allocated=torch.cuda.max_memory_allocated())
    verify(report)
    write(RESULT,report)
    print("complete",report["summary"]["counts"],report["invocation_sec"],flush=True)
