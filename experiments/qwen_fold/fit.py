"""Locked local B14 pilot. Four synchronized fits, one pass over 128 windows."""
import hashlib
import json
import math
import time
from statistics import fmean

from .assets import ROOT, REV, SHA, TOK, torch, transformers, tokenizer, network, weight_file
from .smoke import OUT, P, S, gpu, ids, digest
from .path import lower, prefill, resume, inventory, parity, tensors
from .rules import dense, fixed, rules, native_pieces
from .controls import matrix
from .fit_data import TAG, split_data, fingerprint

SEED=120615
FITS=("add_ce","gate_ce","add_kl","gate_kl")
BASES=("dense","rule_mean","fixed_mean")
ALL=BASES+FITS
CFG=dict(seed=SEED,lr=.001,batch=4,microbatch=1,clip=1.,weight_decay=0.,rank=8,
         kl_weight=1.,temperature=1.,updates=32,validation=[0,8,16,24,32],cut=14)
RESULT=OUT/(TAG+".json")
SAVE=ROOT/"models"/TAG
STATE=ROOT/"models"/TAG/"progress.pt"
N=24576


def norm(x):
    return x*(x.square().mean(-1,keepdim=True)+1e-6).rsqrt()


class Merge(torch.nn.Module):
    """The learned path sees only two closure statistics on non-singleton rows."""
    def __init__(self,gated):
        super().__init__()
        self.gated=gated
        self.V=torch.nn.Linear(1024,8,bias=False)
        self.G=torch.nn.Linear(1024,8,bias=False)
        self.U=torch.nn.Linear(8,1024,bias=False)
        torch.nn.init.zeros_(self.G.weight)
        torch.nn.init.zeros_(self.U.weight)

    def forward(self,mu,s):
        v,g=self.V(norm(s)),self.G(norm(mu))
        return self.U(v*g.sigmoid() if self.gated else .5*v+g)


def adapters(device):
    result={}
    for name in FITS:
        torch.manual_seed(SEED)
        m=Merge(name.startswith("gate")).to(device)
        assert sum(p.numel() for p in m.parameters())==N
        result[name]=m
    assert all(torch.equal(m.V.weight,result[FITS[0]].V.weight) for m in result.values())
    return result


def combine(plan,h,model,sign=1):
    # Same arithmetic mean and L1-normalized signed moment as in the screen.
    # Construct moment coefficients directly, skipping all singletons and tail.
    mu=matrix(plan,0.).to(h.device)@h
    idx=[i for i,r in enumerate(plan) if r.size>1]
    if not idx:
        return mu
    assert all(plan[i].kind in ("word","number","unit") and plan[i].reveal<h.size(1) for i in idx)
    w=torch.zeros((len(idx),h.size(1)))
    for j,i in enumerate(idx):
        r=plan[i]
        c=[2*t+1-r.size for t in range(r.size)]
        w[j,r.first:r.anchor+1]=torch.tensor(c,dtype=torch.float32)/sum(map(abs,c))
    s=w.to(h.device)@h
    loc=torch.tensor(idx,device=h.device)
    delta=model(mu.index_select(1,loc),s*sign)
    return mu.index_copy(1,loc,mu.index_select(1,loc)+delta)


def prepared(net,tok,prefix):
    r=rules(native_pieces(tok,prefix))
    with torch.no_grad():
        base=lower(net,gpu(prefix))
    assert not base[0].requires_grad
    return base,dict(dense=dense(len(prefix)),fixed_mean=fixed(r),rule_mean=r)


def make_prefix(net,base,plans,name,models,sign=1):
    if name in BASES:
        pref=prefill(net,base,plans[name],name)
    else:
        pref=prefill(net,base,plans["rule_mean"],"rule_mean",
                     pool=lambda r,h:combine(r,h,models[name],sign))
    n=base[0].size(1)
    retained=n if name=="dense" else len(plans["rule_mean"])
    assert pref.projected==[retained]*14 and pref.n==n and pref.rows==retained
    assert pref.mass is None
    return pref


def predict(net,base,plans,name,models,continuation,sign=1,audit=None):
    pref=make_prefix(net,base,plans,name,models,sign)
    kv0=inventory(pref.cache,P,pref.rows)
    y,cache=resume(net,pref,continuation)
    kv1=inventory(cache,P+S-1,pref.rows+S-1)
    if audit is not None:
        audit.update(prefix=kv0,after=kv1,projected=pref.projected)
    return torch.cat((pref.logits,y),1)


def frozen_hash(net):
    assert not net.training and net.lm_head.weight is net.model.embed_tokens.weight
    h=hashlib.sha256()
    for name,p in net.named_parameters():
        assert not p.requires_grad and p.grad is None
        h.update(name.encode())
        h.update(memoryview(p.detach().cpu().contiguous().numpy()).cast("B"))
    return h.hexdigest()


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


def losses(logits,teacher,labels):
    # teacher is detached log p at T=1. All four paths report CE and forward KL.
    assert not teacher.requires_grad
    log=logits.log_softmax(-1)
    ce=-log.gather(-1,labels.unsqueeze(-1)).mean()
    kl=(teacher.exp()*(teacher-log)).sum(-1).mean()
    return ce,kl


def step(net,tok,samples,models,opts):
    sums={k:[] for k in FITS}
    elapsed={k:0. for k in FITS}
    shared=0.
    assert len(samples)==4
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    for meta,seq in samples:
        start=tick()
        base,plans=prepared(net,tok,seq[:P])
        assert len(plans["rule_mean"])==meta["retained"]
        cont,truth=gpu(seq[P:-1]),gpu(seq[P:])
        with torch.no_grad():
            teacher=predict(net,base,plans,"dense",models,cont).log_softmax(-1)
        shared+=tick()-start
        for k in FITS:
            start=tick()
            pred=predict(net,base,plans,k,models,cont)
            ce,kl=losses(pred,teacher,truth)
            loss=ce+CFG["kl_weight"]*kl if k.endswith("_kl") else ce
            assert torch.isfinite(loss) and torch.isfinite(kl)
            (loss/CFG["batch"]).backward()
            sums[k].append((float(ce.detach()),float(kl.detach())))
            del pred,loss,ce,kl
            elapsed[k]+=tick()-start
        del teacher,base
    row=dict(keys=[m["key"] for m,q in samples],shared_s=shared,arms={})
    for k,m in models.items():
        params=list(m.parameters())
        assert all(p.grad is not None for p in params)
        norms=[float(p.grad.norm()) for p in params]
        g=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True,foreach=False))
        assert math.isfinite(g) and g>0 and norms[2]>0
        start=tick()
        opts[k].step()
        assert all(bool(p.isfinite().all()) for p in params)
        elapsed[k]+=tick()-start
        row["arms"][k]=dict(ce=fmean(c for c,d in sums[k]),kl=fmean(d for c,d in sums[k]),
                            grad=g,grad_VGU=norms,seconds=elapsed[k])
    assert all(p.grad is None for p in net.parameters())
    return row


@torch.no_grad()
def evaluate(net,tok,samples,models,mode):
    # Validation curves use the same 16 windows at every saved step.
    out=[]
    for i,(meta,seq) in enumerate(samples):
        base,plans=prepared(net,tok,seq[:P])
        cont,truth=gpu(seq[P:-1]),gpu(seq[P:])
        rec=dict(key=meta["key"],scores={})
        inventory_by_kind={}
        for k in ALL:
            audit={}
            pred=predict(net,base,plans,k,models,cont,audit=audit)
            kind="dense" if k=="dense" else "compact"
            assert inventory_by_kind.setdefault(kind,audit)==audit
            if k=="dense":
                teacher=pred.double().log_softmax(-1)
            if k=="rule_mean" and mode=="zero":
                ref=pred
            if k in FITS and mode=="zero":
                assert torch.equal(ref,pred)
            ce,kl=losses(pred.double(),teacher,truth)
            rec["scores"][k]=[float(kl),float(ce)]
            if mode=="mina":
                assert seq[P+3:P+5]==ids(tok," Mina")
                rec.setdefault("name",{})[k]=(-pred.double().log_softmax(-1).gather(
                    -1,truth.unsqueeze(-1)))[0,3:5,0].tolist()
            if mode=="endpoint" and k in FITS:
                neg=predict(net,base,plans,k,models,cont,sign=-1)
                ce2,kl2=losses(neg.double(),teacher,truth)
                rec.setdefault("reversed",{})[k]=[float(kl2),float(ce2)]
        rec["kv"]={k:[v["prefix"],v["after"]] for k,v in inventory_by_kind.items()}
        out.append(rec)
    return out


@torch.no_grad()
def check_path(net,tok,item,models):
    # Form a student prefix without ever constructing a dense upper teacher.
    meta,seq=item
    cont=gpu(seq[P:-1])
    result={}
    for k in models:
        base,plans=prepared(net,tok,seq[:P])
        pref=make_prefix(net,base,plans,k,models)
        n=pref.rows
        assert n<P
        inv=inventory(pref.cache,P,n)
        before,_=resume(net,pref,cont)
        # Keep only the permitted prefix state. Poison discarded layer-13 rows.
        base[0].fill_(float("nan"))
        del base,plans
        after,_=resume(net,pref,cont)
        assert torch.isfinite(after).all() and torch.equal(before,after)
        alt=cont.clone()
        alt[0,7]=(alt[0,7]+1)%10000
        changed,_=resume(net,pref,alt)
        early=float((after[:,:7]-changed[:,:7]).abs().max())
        later=float((after[:,7]-changed[:,7]).abs().max())
        assert early<1e-5 and later>1e-5
        result[k]=dict(projected=pref.projected,kv=inv,discarded_diff=0.,
                       future_before=early,future_after=later,next_rope=pref.n,next_slot=n)
    return dict(key=meta["key"],arms=result)


@torch.no_grad()
def score_probe(net,tok,models,entry):
    task,index,pair=entry
    margins={k:[] for k in ALL}
    stored=[]
    for q,y,alt in pair:
        base,plans=prepared(net,tok,q)
        pref=make_prefix(net,base,plans,"dense",models)
        margins["dense"].append(float(pref.logits[0,0,y]-pref.logits[0,0,alt]))
        stored.append((base,plans,y,alt))
    qualified=min(margins["dense"])>0
    if qualified:
        for base,plans,y,alt in stored:
            for k in ALL[1:]:
                pref=make_prefix(net,base,plans,k,models)
                margins[k].append(float(pref.logits[0,0,y]-pref.logits[0,0,alt]))
    return dict(task=task,index=index,qualified=qualified,margins=margins,
                rows=[[b[0].size(1),len(p["rule_mean"]),y,a] for b,p,y,a in stored])


def verify(r):
    assert r["tag"]==TAG and r["sha"]==SHA and r["cfg"]==CFG
    assert len(r["steps"])==32 and len(r["probes"])==24
    assert r["backbone_before"]==r["backbone_after"]
    assert r["audit"]["manifest_sha"]==fingerprint(r["manifest"])
    assert [x for row in r["steps"] for x in row["keys"]]==[m["key"] for m in r["manifest"]["train"]]
    assert sorted(int(k) for k in r["validation"])==CFG["validation"]
    for k in FITS:
        assert all(math.isfinite(x["arms"][k]["grad"]) and x["arms"][k]["grad"]>0 for x in r["steps"])
        assert all(x["scores"][k]==x["scores"]["rule_mean"] for x in r["validation"]["0"])
    for group,data in list(r["eval"].items())+[("val",v) for v in r["validation"].values()]:
        for m,w in zip(r["manifest"][group],data,strict=True):
            assert m["key"]==w["key"] and set(w["scores"])==set(ALL)
            for kind,n in (("dense",P),("compact",m["retained"])):
                for j,t in enumerate((0,S-1)):
                    assert w["kv"][kind][j]==[14*8192*x for x in (P+t,n+t,P+n+2*t)]
            assert all(math.isfinite(v) for pair in w["scores"].values() for v in pair)
    assert set(r["eval"])=={"test","prior","mina"}
    assert all(x["qualified"]==(min(x["margins"]["dense"])>0) for x in r["probes"])


def run_fit():
    if RESULT.is_file():
        saved=json.loads(RESULT.read_text("utf8"))
        verify(saved)
        print("Verified saved rank-8 run",TAG)
        return
    start=time.perf_counter()
    torch.set_num_threads(6)
    path=weight_file()
    tok=tokenizer()
    data,probes,audit=split_data(tok)
    print("Data",audit,flush=True)
    SAVE.mkdir(parents=True,exist_ok=True)
    net=network(path,structure_only=False)
    assert "8060S" in torch.cuda.get_device_name()
    models=adapters("cuda")
    opts={k:torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=0.,foreach=False,fused=False)
          for k,m in models.items()}
    stamp=dict(tag=TAG,revision=REV,sha=SHA,tokenizer=TOK,device=torch.cuda.get_device_name(),
               torch=str(torch.__version__),transformers=transformers.__version__,cfg=CFG,audit=audit,
               backbone_before=frozen_hash(net),params=N,dtype="float32",metrics=["kl","nll"])
    if STATE.exists():
        st=torch.load(STATE,map_location="cpu",weights_only=True)
        r=st["trace"]
        assert all(r[k]==v for k,v in stamp.items())
        for k in FITS:
            models[k].load_state_dict(st["models"][k])
            opts[k].load_state_dict(st["opts"][k])
        print("Resume",len(r["steps"]),flush=True)
    else:
        with torch.no_grad():
            parity0=parity(net,gpu(data["val"][0][1][:40]))
        r=dict(**stamp,parity=parity0,manifest={k:[m for m,q in v] for k,v in data.items()},
               validation={},steps=[],eval={},probes=[],elapsed_s=0.,peak_allocated=0,
               peak_reserved=0,times={},init_v=digest(models["add_ce"].V.weight.detach().cpu().numpy().tobytes()))
    previous=r["elapsed_s"]
    def save():
        r["elapsed_s"]=previous+(tick()-start)
        r["peak_allocated"]=max(r["peak_allocated"],torch.cuda.max_memory_allocated())
        r["peak_reserved"]=max(r["peak_reserved"],torch.cuda.max_memory_reserved())
        tmp=STATE.with_suffix(".tmp")
        torch.save(dict(trace=r,models={k:m.state_dict() for k,m in models.items()},
                        opts={k:o.state_dict() for k,o in opts.items()}),tmp)
        tmp.replace(STATE)

    def validate_at(n):
        if n not in CFG["validation"] or str(n) in r["validation"]:
            return
        start_val=tick()
        mode="zero" if n==0 else "endpoint" if n==32 else "curve"
        rows=evaluate(net,tok,data["val"],models,mode)
        r["validation"][str(n)]=rows
        r["times"]["val"+str(n)]=tick()-start_val
        save()
        print("Validation",n,{k:[round(fmean(w["scores"][k][j] for w in rows),6)
                                        for j in (0,1)] for k in ALL},flush=True)

    print("Frozen",r["backbone_before"],"parity",r["parity"],flush=True)
    validate_at(len(r["steps"]))
    for n in range(len(r["steps"])+1,33):
        t=tick()
        row=step(net,tok,data["train"][4*n-4:4*n],models,opts)
        row["elapsed_s"]=tick()-t
        row["peak_allocated"]=torch.cuda.max_memory_allocated()
        r["steps"].append(row)
        save()
        if n==1 or n%4==0:
            print("Update",n,"norms",[round(x["grad"],6) for x in row["arms"].values()],
                  "elapsed",round(r["elapsed_s"],2),flush=True)
        validate_at(n)
    from safetensors.torch import save_file,load_file
    r["checkpoints"]={}
    for k,m in models.items():
        assert all(float(o["step"])==32 for o in opts[k].state.values())
        path=SAVE/(k+".safetensors")
        save_file({name:p.detach().cpu().contiguous() for name,p in m.state_dict().items()},str(path))
        reloaded=load_file(str(path))
        assert all(torch.equal(t.cpu(),reloaded[name]) for name,t in m.state_dict().items())
        r["checkpoints"][k]=dict(file=path.name,sha=digest(path.read_bytes()),bytes=path.stat().st_size,
                                  updates=32,output_norm=float(m.U.weight.detach().norm()))
    if "seam" not in r:
        r["seam"]=check_path(net,tok,data["val"][0],models)
        save()
    for group in ("test","prior","mina"):
        if group not in r["eval"]:
            t=tick()
            r["eval"][group]=evaluate(net,tok,data[group],models,group)
            r["times"][group]=tick()-t
            save()
            print("Scored",group,len(r["eval"][group]),flush=True)
    for i in range(len(r["probes"]),len(probes)):
        r["probes"].append(score_probe(net,tok,models,probes[i]))
        save()
    r["backbone_after"]=frozen_hash(net)
    save()
    verify(r)
    tmp=RESULT.with_suffix(".tmp")
    tmp.write_text(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n","utf8")
    tmp.replace(RESULT)
    print("Done",TAG,"elapsed",r["elapsed_s"],"peak",r["peak_allocated"])
