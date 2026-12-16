"""One bounded inference run, entered through smoke --screen under the GPU lock."""
import json
import math
import time
from collections import Counter
from statistics import fmean,median
from .assets import SHA, REV, TOK, torch, transformers, tokenizer, network, weight_file
from .path import prefill, lower, resume, inventory, tensors, parity, weights
from .rules import rules, fixed, dense, native_pieces, describe
from .smoke import BASE, OUT, P, S, gpu, ids, dump, digest
from .controls import (ARMS,EXTRA,GAIN,NAME,PLACEBO,REPAY,INDICES,windows,pair_inputs,
                       relocate,matrix,gain_for)

TAG="qwen3-b14-fusion-screen-20261215"
RESULT=OUT/(TAG+".json")
PART=OUT/(TAG+".partial")
PRIOR=OUT/(BASE+".json")
REF="rule_mean"


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()*1000


def timing(fn):
    start=time.perf_counter()
    result=fn()
    return result,(time.perf_counter()-start)*1000


def plans(tok,seq,mina=False):
    # No suffix ID or label enters planning. Include the rule budget cost in fixed.
    p,decode_ms=timing(lambda:native_pieces(tok,seq))
    r,rule_ms=timing(lambda:rules(p))
    f,fixed_ms=timing(lambda:fixed(r))
    d,dense_ms=timing(lambda:dense(len(seq)))
    rows={k:r for k in (REF,"plus","minus")}
    rows.update(dense=d,fixed_mean=f)
    ms={k:decode_ms+rule_ms for k in rows}
    ms["fixed_mean"]+=fixed_ms
    ms["dense"]=dense_ms
    if mina:
        for k in EXTRA:
            rows[k],cost=timing(lambda:relocate(r,p,k))
            ms[k]=ms[REF]+cost
    assert len({len(plan) for k,plan in rows.items() if k!="dense"})==1
    for k,plan in rows.items():
        assert plan[-1].anchor==len(seq)-1 and plan[-1].size==1
        assert all(z.anchor<=z.reveal<len(seq) for z in plan)
        if k!="dense":
            assert [x.anchor for x in plan if x.kind=="tail"]==[x.anchor for x in r if x.kind=="tail"]
    return rows,ms


def folded(net,base,plan,k,record=None):
    if k=="dense":
        return prefill(net,base,plan,"dense")
    def apply(rows,h):
        start=clock() if record is not None else None
        x=matrix(rows,gain_for(k)).to(h.device)@h
        if start is not None:
            record["pool"]=clock()-start
        return x
    return prefill(net,base,plan,"rule_mean",pool=apply)


def quality(pred,teacher,truth):
    log=pred.double().log_softmax(-1)
    kl=(teacher.exp()*(teacher-log)).sum(-1)[0].tolist()
    nll=(-log.gather(-1,truth[...,None]))[0,:,0].tolist()
    assert len(kl)==len(nll)==S and all(math.isfinite(v) for v in kl+nll)
    return dict(kl=fmean(kl),nll=fmean(nll),token_kl=kl,token_nll=nll)


def score_window(net,tok,meta,seq,index,old):
    mina=meta["key"]=="G8"
    plans_by_arm,plan_ms=plans(tok,seq[:P],mina)
    r=plans_by_arm[REF]
    assert torch.equal(matrix(r,0.),weights(r,"mean","cpu"))
    x,cont,truth=gpu(seq[:P]),gpu(seq[P:-1]),gpu(seq[P:])
    if mina:
        assert seq[P+3:P+5]==ids(tok," Mina")
        other=cont.clone()
        other[0,7]=ids(tok," kg")[0]
        assert other[0,7]!=cont[0,7]
    start=clock()
    base=lower(net,x)
    lower_ms=clock()-start
    # Rotate arm order across windows. Score distributions outside the timers.
    j=index%len(ARMS)
    order=ARMS[j:]+ARMS[:j]+(EXTRA if mina else ())
    record=dict(**meta,rule_rows=describe(r),fixed_rows=describe(plans_by_arm["fixed_mean"]),
                order=list(order),logical_next=P,lower_ms=lower_ms,arms={})
    if mina:
        record["relocated"]={k:describe(plans_by_arm[k]) for k in EXTRA}
    preds={}
    for k in order:
        plan=plans_by_arm[k]
        ms=dict(plan=plan_ms[k],pool=0.)
        start=clock()
        pref=folded(net,base,plan,k,ms)
        ms["upper_with_pool"]=clock()-start
        assert pref.projected==[len(plan)]*14 and pref.n==P and pref.rows==len(plan)
        before=inventory(pref.cache,P,len(plan))
        start=clock()
        y,cache=resume(net,pref,cont)
        ms["suffix"]=clock()-start
        ms["total"]=lower_ms+ms["plan"]+ms["upper_with_pool"]+ms["suffix"]
        after=inventory(cache,P+S-1,len(plan)+S-1)
        assert all(torch.equal(a,b[:,:,:a.size(2)]) for oldkv,newkv in
                   zip(tensors(pref.cache),tensors(cache)) for a,b in zip(oldkv,newkv))
        preds[k]=torch.cat((pref.logits,y),1)
        a=record["arms"][k]=dict(ms=ms,kv_prefix=before,kv_suffix=after,
                                 upper_rows=pref.projected,next_slot=len(plan))
        if mina:
            # Change only continuation input position 199. All predictions through
            # target 199 must be invariant, including those scoring the name.
            changed,alt_cache=resume(net,pref,other)
            pre=float((changed[:,:7]-y[:,:7]).abs().max())
            post=float((changed[:,7]-y[:,7]).abs().max())
            assert pre<1e-5 and post>1e-5
            a["perturb_199"]=[pre,post]
            del changed,alt_cache
        del cache,pref,y
    teacher=preds["dense"].double().log_softmax(-1)
    for k in order:
        a=record["arms"][k]
        a.update(quality(preds[k],teacher,truth))
        if old and k in ("dense","rule_mean","fixed_mean"):
            assert old["sha"]==meta["sha"] and old["rule_rows"]==record["rule_rows"]
            for q in ("kl","nll"):
                assert abs(a[q]-old["arms"][k]["quality"][q])<1e-5
    return record


def score_pair(net,tok,entry):
    source,task,batch=entry
    margins={k:[] for k in ARMS}
    retained=[]
    candidates=[]
    for seq,y,alt in batch:
        all_rows,_=plans(tok,seq)
        base=lower(net,gpu(seq))
        retained.append((all_rows,base,y,alt))
        candidates.append([y,alt,len(seq),len(all_rows[REF])])
        pred=folded(net,base,all_rows["dense"],"dense")
        margins["dense"].append(float(pred.logits[0,0,y]-pred.logits[0,0,alt]))
    ok=min(margins["dense"])>0
    if ok:
        for all_rows,base,y,alt in retained:
            for k in ARMS[1:]:
                pred=folded(net,base,all_rows[k],k)
                margins[k].append(float(pred.logits[0,0,y]-pred.logits[0,0,alt]))
    return dict(source=source,task=task,qualified=ok,candidates=candidates,margins=margins)


def pair_summary(pairs):
    result={}
    for task in ("entity","number","role","order","position","all"):
        group=[p for p in pairs if task=="all" or p["task"]==task]
        ok=[p for p in group if p["qualified"]]
        result[task]=dict(total=len(group),qualified=len(ok),
             both={k:sum(min(p["margins"][k])>0 for p in ok) for k in ARMS})
    return result


def summary(rows):
    out={}
    for k in ARMS:
        arms=[w["arms"][k] for w in rows]
        a=out[k]={q:fmean(x[q] for x in arms) for q in ("kl","nll")}
        for stage in ("kv_prefix","kv_suffix"):
            a[stage]=[sum(x[stage][i] for x in arms) for i in range(3)]
        a["projected"]=sum(x["next_slot"] for x in arms)
        a["median_ms"]={m:median(x["ms"][m] for x in arms) for m in arms[0]["ms"]}
        a["paired_total_ms_vs_rule"]=median(w["arms"][k]["ms"]["total"]-
                                            w["arms"][REF]["ms"]["total"] for w in rows)
        for q in ("kl","nll"):
            a["wins_"+q]=sum(w["arms"][k][q]<w["arms"][REF][q] for w in rows)
    return out


def analysis(rows):
    def means(sub):
        return {k:[fmean(w["arms"][k][q] for w in sub) for q in ("kl","nll")] for k in ARMS}
    result=dict(summary=summary(rows),domains={k:means([w for w in rows if w["key"].startswith(k)])
                                             for k in INDICES},
                loo={w["key"]:means(rows[:i]+rows[i+1:]) for i,w in enumerate(rows)},
                new20=means([w for w in rows if w["key"] not in ("G0","G8","W0","W1")]))
    g8=next(w for w in rows if w["key"]=="G8")
    result["mina"]={k:{q:[fmean(a["token_"+q][3:5]),
                           fmean(a["token_"+q][:3]+a["token_"+q][5:])]
                       for q in ("kl","nll")} for k,a in g8["arms"].items()}
    return result


def verify(r):
    assert r["run"]==TAG and r["revision"]==REV and r["trained_sha"]==SHA
    assert r["tokenizer"]==TOK and r["gain"]==GAIN and r["boundary"]==14
    assert r["prior_sha"]==digest(PRIOR.read_bytes().replace(b"\r\n",b"\n"))
    assert r["parity"]["checked_layers"]==28
    assert all(v<1e-4 for k,v in r["parity"].items() if k.endswith("max_abs"))
    assert [w["key"] for w in r["windows"]]==[d+str(i) for d in INDICES for i in INDICES[d]]
    for w in r["windows"]:
        assert w["logical_next"]==P and len(w["rule_rows"])==len(w["fixed_rows"])
        assert set(w["arms"])==set(ARMS+(EXTRA if w["key"]=="G8" else ()))
        for k,a in w["arms"].items():
            n=P if k=="dense" else len(w["rule_rows"])
            assert a["next_slot"]==n and a["upper_rows"]==[n]*14
            for stage,t in (("kv_prefix",0),("kv_suffix",S-1)):
                assert a[stage]==[14*8192*i for i in (P+t,n+t,P+n+2*t)]
            for q in ("kl","nll"):
                vals=a["token_"+q]
                assert len(vals)==S and fmean(vals)==a[q]
            if w["key"]=="G8":
                assert a["perturb_199"][0]<1e-5<a["perturb_199"][1]
    assert len(r["pairs"])==28
    for p in r["pairs"]:
        assert p["qualified"]==(min(p["margins"]["dense"])>0)
        for k in ARMS:
            assert len(p["margins"][k])==(2 if k=="dense" or p["qualified"] else 0)
    assert pair_summary(r["pairs"])==r["pair_summary"]
    assert analysis(r["windows"])==r["analysis"]


def run_screen():
    if RESULT.exists():
        verify(json.loads(RESULT.read_text("utf8")))
        print("Verified saved screen",TAG)
        return
    path=weight_file()
    tok=tokenizer()
    samples=list(windows(tok))
    pairs=list(pair_inputs(tok))
    assert len(samples)==24 and len(pairs)==28
    prior=json.loads(PRIOR.read_text("utf8"))
    assert prior["trained_sha"]==SHA and prior["revision"]==REV
    old={w["source"]+str(w["index"]):w for w in prior["windows"]}
    inputs=digest(json.dumps([samples,pairs],sort_keys=True).encode())
    stamp=dict(run=TAG,revision=REV,trained_sha=SHA,tokenizer=TOK,boundary=14,gain=GAIN,
               prior_sha=digest(PRIOR.read_bytes().replace(b"\r\n",b"\n")),input_sha=inputs,
               torch=str(torch.__version__),transformers=transformers.__version__)
    if PART.exists():
        r=json.loads(PART.read_text("utf8"))
        assert all(r[k]==v for k,v in stamp.items())
    else:
        r=dict(**stamp,window_spec=[P,S],windows=[],pairs=[],layout=["lower","upper","total"],
               row_fields=["first","anchor","reveal","kind"],metric_order=["kl","nll"],
               mina_fields=["name","other"],name=list(NAME),placebo=list(PLACEBO),repay=list(REPAY),
               elapsed_s=0.,peak_tensor_bytes=0)
    torch.set_num_threads(6)
    previous=r["elapsed_s"]
    start=time.perf_counter()
    def checkpoint():
        torch.cuda.synchronize()
        r["elapsed_s"]=previous+time.perf_counter()-start
        r["peak_tensor_bytes"]=max(r["peak_tensor_bytes"],torch.cuda.max_memory_allocated())
        dump(PART,r)
    net=network(path,structure_only=False)
    r["device"]=torch.cuda.get_device_name()
    assert "8060S" in r["device"] and not any(p.requires_grad for p in net.parameters())
    with torch.inference_mode():
        r["parity"]=parity(net,gpu(samples[0][1][:40]))
        print(r["device"],r["parity"],flush=True)
        for i in range(len(r["windows"]),len(samples)):
            meta,seq=samples[i]
            row=score_window(net,tok,meta,seq,i,old.get(meta["key"]))
            r["windows"].append(row)
            checkpoint()
            print(meta["key"],len(row["rule_rows"]),round(row["arms"][REF]["kl"],6),flush=True)
        for i in range(len(r["pairs"]),len(pairs)):
            r["pairs"].append(score_pair(net,tok,pairs[i]))
            checkpoint()
    r["analysis"]=analysis(r["windows"])
    r["pair_summary"]=pair_summary(r["pairs"])
    verify(r)
    dump(RESULT,r)
    PART.unlink()
    print(TAG,r["elapsed_s"],r["pair_summary"]["all"])
