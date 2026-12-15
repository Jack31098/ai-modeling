"""Paired inference controls for the four held-out causal4 windows."""
from dataclasses import replace
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import json
import time

from .path import OUT, CACHE, N, PREFIX, torch, model, dataset, sha, write, tick, measures
from .causal import ROOT, Seam, encode, inner, expand, from_middle, outer, pool, prefill, resume
from .smoke4 import RESULT as PREVIOUS, TRACE, ROW_BYTES, identity, inventory, check_trace
from .wiki import wiki

ID="causal4-attribution-20261215"
RESULT=OUT/(ID+".json")
ROUTES=OUT/(ID+"-routes.json")
PRIOR_SHA="c71c1e0213042065a468b3e8059fb43139307b4a62d3c8343237c364cb620b91"
ARMS=("dense","hold","late_read","late_kv","early")
PAIRS=(("dense","hold"),("hold","late_read"),("late_read","late_kv"),
       ("late_kv","early"),("hold","early"),("dense","early"))


def hold(signal,release):
    """Reveal the exact dense EMA only at a close or an ungrouped tail event."""
    values=torch.cat([signal.new_zeros(1,1,signal.size(-1)),signal[:,release]],1)
    t=torch.arange(signal.size(1),device=signal.device)
    return values[:,torch.searchsorted(release.contiguous(),t,right=True)]


def aggregate(t,key):
    """Closure-aligned mean. K already carries RoPE, V has no rotary phase."""
    b,heads,n,d=t.shape
    g=n//4
    x=t[:,:,:4*g].reshape(b,heads,g,4,d)
    if key:
        inv=10000.0**(-torch.arange(0,48,2,device=t.device).float()/48)
        angle=torch.arange(3,-1,-1,device=t.device).float()[:,None]*inv
        c,s=angle.cos(),angle.sin()
        u,v=x[...,:24],x[...,24:48]
        x=torch.cat((u*c-v*s,u*s+v*c,x[...,48:]),-1)
    return torch.cat((x.mean(3),t[:,:,4*g:]),2).contiguous()


def controls(e,ids):
    """Prefix only. Share exactly one dense inner pass across all late controls."""
    enc={}
    x,a,b=encode(e.w,ids,save=enc)
    n=x.size(1)
    kv,trace={},[]
    h=inner(e,x,torch.arange(n,device=x.device),"dense",0,None,None,kv,trace)
    dense_trace=check_trace(trace,n,0)
    pooled,closed,end,g=pool(h,b,True)
    assert g and torch.equal(closed.at,b.at[end])
    save={}
    signal=expand(h,replace(b,residual=torch.zeros_like(b.residual)),"mid.ema",None,save)
    delayed=hold(signal,closed.at)
    # Verify the full original input, exact endpoints, and the intervening holds.
    assert torch.equal(signal+b.residual,expand(h,b,"mid.ema",None,None))
    assert torch.equal(signal[:,closed.at],delayed[:,closed.at])
    assert torch.equal(delayed[:,-1:],save["mid.ema"])
    jumps=delayed[:,1:]!=delayed[:,:-1]
    allowed=torch.zeros(signal.size(1),dtype=torch.bool,device=x.device)
    allowed[closed.at]=True
    assert not jumps[:,~allowed[1:]].any()
    assert (signal!=delayed).any()

    def decode(mid,ema):
        history=dict(enc)
        history["mid.ema"]=ema
        y=from_middle(e.w,mid,a,None,history)
        outer(e.w,y[:,:-1],ROOT+".decoder","mmmm",None,history)
        return Seam(kv,history,n,y[:,-1:].clone())

    original=decode(signal+b.residual,save["mid.ema"])
    held=decode(delayed+b.residual,save["mid.ema"])
    agg_save={}
    payload=expand(pooled,closed,"mid.ema",None,agg_save)
    read=decode(payload,agg_save["mid.ema"])
    # No dense cache is available to the late oracle at suffix time. Its outer
    # tensors still encode the dense prefill. Only the cache changes vs late_read.
    compact={k:aggregate(t,k.endswith(".K")) for k,t in kv.items()}
    late=replace(read,kv=compact)
    early,_,etrace=prefill(e,(x,a,b),enc,"raw",None)
    assert original.kv is held.kv is read.kv
    assert late.outer is read.outer and late.anchor is read.anchor
    assert all(compact[k].data_ptr()!=t.data_ptr() for k,t in kv.items())
    assert all(torch.equal(compact[k][:,:,g:],t[:,:,4*g:]) for k,t in kv.items())
    assert torch.equal(pool(x,b,True)[2],end)
    seams=dict(zip(ARMS,(original,held,read,late,early)))
    return seams,dict(dense_trace=dense_trace,early_trace=check_trace(etrace,len(end),0),
                      n=n,groups=g,tail=n%4,closed_rows=len(end),
                      close_error=float((signal[:,closed.at]-delayed[:,closed.at]).abs().max()),
                      held_steps=int((signal!=delayed).any(-1).sum()))


def score_one(e,old,data):
    start=tick()
    prefix=torch.tensor([list(data[:PREFIX])],device="cuda")
    seams,info=controls(e,prefix)
    info.update(source=old["source"],index=old["index"],doc=old["doc"],sha=old["sha"],
                prefix_seconds=tick()-start,arms={})
    assert info["n"]==old["n"]
    truth=torch.tensor([list(data[PREFIX:])],device="cuda")
    obs=truth[:,:-1].clone()
    cut=obs.size(1)//2
    alt=obs.clone()
    alt[:,cut:]^=1
    logits={}
    for k,seam in seams.items():
        length=info["closed_rows"] if k in ("late_kv","early") else info["n"]
        sizes,_=inventory(seam,length)
        y,tr=resume(e,seam,obs)
        new=old["arms"]["dense"]["outer"]["suffix_new_rows"]
        trace=check_trace(tr,new,length)
        assert y.shape==(1,N-PREFIX,256) and y.isfinite().all()
        other,_=resume(e,seam,alt)
        err=float((other[:,:cut+1]-y[:,:cut+1]).abs().max())
        changed=float((other[:,cut+1:]-y[:,cut+1:]).abs().max())
        assert err<.002 and changed>0
        logits[k]=y
        if k=="dense":
            teacher=y.double().log_softmax(-1)
        kl,nll,top=measures(y,teacher,truth)[0]
        if k in ("dense","early"):
            prev=old["arms"]["raw" if k=="early" else "dense"]["outer"]
            assert max(abs(kl-prev["kl"]),abs(nll-prev["nll"]))<1e-5
        info["arms"][k]=dict(kl=kl,nll=nll,top1=top,kv_rows=length,state=sizes,
                             suffix_trace=trace,future_max_abs=err,later_max_abs=changed)
    # No inner suffix query is issued for the first prediction.
    assert torch.equal(logits["late_kv"][:,0],logits["late_read"][:,0])
    info["paired"]={}
    for u,v in PAIRS:
        left,right=info["arms"][u],info["arms"][v]
        direct=measures(logits[v],logits[u].double().log_softmax(-1),truth)[0][0]
        info["paired"][v+"-"+u]=dict(delta_teacher_kl=right["kl"]-left["kl"],
                                     delta_nll=right["nll"]-left["nll"],kl_left_to_right=direct)
    info["seconds"]=tick()-start
    return info


def summary(rows):
    scores={}
    for k in ARMS:
        values=[r["arms"][k] for r in rows]
        scores[k]=dict(kl=mean(t["kl"] for t in values),nll=mean(t["nll"] for t in values),
                       prefill_rows=sum(r["closed_rows"] if k=="early" else r["n"] for r in rows),
                       kv_rows=sum(t["kv_rows"] for t in values),
                       state_bytes=sum(t["state"]["total_tensor_bytes"] for t in values),
                       max_future_change=max(t["future_max_abs"] for t in values))
    paired={k:{field:mean(r["paired"][k][field] for r in rows) for field in d}
            for k,d in rows[0]["paired"].items()}
    return dict(scores=scores,paired=paired)


def check(rows,prior):
    assert len(rows)==len(prior)==4
    for r,old in zip(rows,prior):
        assert r["sha"]==old["sha"] and r["n"]==old["n"] and r["close_error"]==0
        for k in ARMS:
            a=r["arms"][k]
            expected=old["arms"]["raw" if k in ("late_kv","early") else "dense"]
            assert a["state"]==expected["outer"]["state"]
            assert a["state"]["innerK"]+a["state"]["innerV"]==a["kv_rows"]*ROW_BYTES
            assert a["suffix_trace"]==expected["outer"]["suffix_trace"]
            assert a["future_max_abs"]<.002 and a["later_max_abs"]>0


def check_routes(report):
    """For non-bitwise comparisons only, hold routed lengths fixed as well.

    Select two additional suffix perturbations by shape alone. Do not rescore
    any original targets. The prefix and both readers are the real GPU path.
    """
    affected=[r for r in report["rows"] if any(a["future_max_abs"] for a in r["arms"].values())]
    if not affected:
        return
    if ROUTES.exists():
        saved=json.loads(ROUTES.read_text("utf8"))
        assert saved["report_sha"]==sha(RESULT)
        assert [r["sha"] for r in saved["checks"]]==[r["sha"] for r in affected]
        assert all(r["max_earlier"]==0 and r["min_later"]>0 for r in saved["checks"])
        return
    start=time.monotonic()
    tests={k:[r for r in src if r[0]=="test"] for k,src in (("G",dataset()),("W",wiki()))}
    torch.set_num_threads(6)
    e=SimpleNamespace(w=model().w)
    checks=[]
    for r in affected:
        data=tests[r["source"]][r["index"]][-1]
        assert identity(data)==r["sha"]
        seams,_=controls(e,torch.tensor([list(data[:PREFIX])],device="cuda"))
        obs=torch.tensor([list(data[PREFIX:-1])],device="cuda")
        cut=obs.size(1)//2
        def shape(ids):
            _,a,b=encode(e.w,ids,seams["dense"].outer)
            at=a.at[b.at]
            return (a.at.numel(),at.numel()),(a.at[a.at<cut].tolist(),at[at<cut].tolist())
        base,prefix=shape(obs)
        flip=obs.clone()
        flip[:,cut:]^=1
        flipped,prior=shape(flip)
        assert prefix==prior
        candidates={}
        for width in (64,16,4,1):
            for mask in range(2,9):
                alt=obs.clone()
                alt[:,cut:cut+width]^=mask
                size,early=shape(alt)
                assert early==prefix
                if size in candidates:
                    prev,edit=candidates[size]
                    break
                candidates[size]=(alt,[width,mask])
            else:
                continue
            break
        else:
            raise AssertionError("No equal-shape control found")
        before,after=[],[]
        for seam in seams.values():
            left,_=resume(e,seam,prev)
            right,_=resume(e,seam,alt)
            before.append(float((left[:,:cut+1]-right[:,:cut+1]).abs().max()))
            after.append(float((left[:,cut+1:]-right[:,cut+1:]).abs().max()))
        assert max(before)==0 and min(after)>0,(before,after)
        checks.append(dict(source=r["source"],index=r["index"],sha=r["sha"],original=base,
                           flipped=flipped,matched=size,edits_width_xor=[edit,[width,mask]],
                           cut=cut,early_route_equal=True,max_earlier=max(before),min_later=min(after)))
    write(ROUTES,dict(report_sha=sha(RESULT),arms=ARMS,checks=checks,elapsed_sec=tick()-start))
    print("Matched lengths",checks)


@torch.no_grad()
def run_attribution():
    assert sha(PREVIOUS)==PRIOR_SHA
    old=json.loads(PREVIOUS.read_text("utf8"))
    prior=old["rows"][:4]
    assert [(r["source"],r["index"]) for r in prior]==[("G",0),("G",8),("W",0),("W",1)]
    if RESULT.exists():
        report=json.loads(RESULT.read_text("utf8"))
        check(report["rows"],prior)
        assert report["prior_sha"]==PRIOR_SHA and report["summary"]==summary(report["rows"])
        check_routes(report)
        print("Verified saved diagnostic",ID)
        return
    start=time.monotonic()
    lock=json.loads(Path("model-locks/hnet-2stage-l.json").read_text("utf8"))
    assert lock["sha256"]==old["model_sha"]
    tests={k:[r for r in src if r[0]=="test"] for k,src in (("G",dataset()),("W",wiki()))}
    torch.set_num_threads(6)
    # model() checks the full weight digest. No gate, optimizer or compensation.
    e=SimpleNamespace(w=model().w)
    report=dict(run=ID,prior_sha=PRIOR_SHA,model_sha=old["model_sha"],torch=str(torch.__version__),
                device=torch.cuda.get_device_name(),trace_fields=TRACE,setup_sec=tick()-start,rows=[])
    for i,r in enumerate(prior):
        data=tests[r["source"]][r["index"]][-1]
        assert identity(data)==r["sha"] and len(data)==N
        part=CACHE/f"{ID}-{i}.json"
        if part.exists():
            row=json.loads(part.read_text("utf8"))
            assert row["sha"]==r["sha"]
        else:
            row=score_one(e,r,data)
            write(part,row)
        report["rows"].append(row)
        print(r["source"],r["index"],[(k,round(a["kl"],6)) for k,a in row["arms"].items()])
    check(report["rows"],prior)
    report.update(summary=summary(report["rows"]),elapsed_sec=tick()-start,
                  peak_allocated=torch.cuda.max_memory_allocated())
    write(RESULT,report)
    check_routes(report)
    print("complete",ID,report["elapsed_sec"])
