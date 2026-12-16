"""Paired B14 English CE-only scaling. Entry via smoke --scale-ce under the GPU lock."""
from collections import defaultdict
import math,time
from .assets import torch,network,weight_file,tokenizer,transformers
from .smoke import P,S,gpu,ids,digest
from .path import lower,readout,parity
from .rules import describe,fixed
from .fit import (Merge,combine,frozen_hash,tick,prepared,predict,check_path,make_prefix,
                  N,BASES)
from .controls import matrix
from .scale_data import (SPEC,SEEDS,SCHEDULE,LOCK,SAVE,RUN,read,write,prepare,
                         piece_decoder,fingerprint)

ARMS=("add_ce","gate_ce")
ALL=BASES+ARMS
F=torch.nn.functional


def dual(seed):
    models={}
    for k in ARMS:
        torch.manual_seed(seed)
        models[k]=Merge(k=="gate_ce").to("cuda")
        assert sum(p.numel() for p in models[k].parameters())==N
    assert all(torch.equal(a,b) for a,b in zip(*(m.parameters() for m in models.values())))
    return models


def upper(net,h,pos):
    """No padding. Each batch item has its own original rotary positions."""
    core=net.model
    n=h.size(1)
    assert h.shape[:2]==pos.shape
    mask=h.new_full((n,n),torch.finfo(h.dtype).min).triu_(1)[None,None]
    emb=core.rotary_emb(h,pos)
    for layer in core.layers[14:]:
        h=layer(h,attention_mask=mask,position_ids=pos,position_embeddings=emb,use_cache=False)
    return readout(net,h[:,-S:])


def paired_logits(net,models,pack):
    """A single masked pass fuses prefill and teacher-forced suffix. No teacher input."""
    batch=len(pack)
    assert len({len(plan) for q,plan in pack})==1
    seq=torch.tensor([q for q,r in pack],device="cuda")
    with torch.no_grad():
        h,cache=lower(net,seq[:,:-1])
        del cache
    # Physical prefix lengths agree in this microbatch. Join arms only in batch dimension.
    z=[]
    positions=[]
    for j,(q,plan) in enumerate(pack):
        assert plan[-1].size==1 and plan[-1].anchor==P-1 and max(x.reveal for x in plan)<P
        positions.append([x.anchor for x in plan]+list(range(P,P+S-1)))
        for k in ARMS:
            row=combine(plan,h[j:j+1,:P],models[k])
            z.append(torch.cat((row,h[j:j+1,P:]),1))
    pos=torch.tensor(positions,device="cuda").repeat_interleave(2,0)
    x=torch.cat(z,0)
    assert x.size(1)==len(pack[0][1])+S-1 and x.size(1)<P+S-1
    pred=upper(net,x,pos).view(batch,2,S,-1)
    return pred,seq[:,P:]


def update(net,models,opts,rows):
    assert len(rows)==4
    groups=defaultdict(list)
    for q,plan in rows:
        groups[len(plan)].append((q,plan))
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    total=torch.zeros(2,device="cuda")
    for part in groups.values():
        y,t=paired_logits(net,models,part)
        per=F.cross_entropy(y.reshape(-1,y.size(-1)),
            t[:,None,:].expand(-1,2,-1).reshape(-1),reduction="none").view(len(part),2,S)
        ce=per.sum((0,2))/(4*S)
        ce.sum().backward()
        total+=ce.detach()
        del y,per,ce
    result=dict(microbatches=len(groups))
    for k,loss in zip(ARMS,total.tolist()):
        m=models[k]
        g=float(torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False))
        assert g>0 and math.isfinite(loss)
        opts[k].step()
        result[k]=[loss,g]
    return result


@torch.no_grad()
def parity_test(net,tok,models,pack):
    seq=pack[0][0]
    a=parity(net,gpu(seq[:40]))
    # Independently compare the coalesced gradient path with explicit compact caches.
    pred,_=paired_logits(net,models,pack)
    assert torch.equal(pred[:,0],pred[:,1])
    err=0.
    for j,(q,r) in enumerate(pack):
        base,plans=prepared(net,tok,q[:P])
        cont=gpu(q[P:-1])
        ref=predict(net,base,plans,"rule_mean",models,cont)
        for k in ARMS:
            assert torch.equal(ref,predict(net,base,plans,k,models,cont))
        err=max(err,float((pred[j:j+1,0]-ref).abs().max()))
    assert err<.003,err
    a.update(coalesced_max_abs=err,cache_zero_exact=True,batch=len(pack))
    return a


@torch.no_grad()
def eval_item(net,tok,models,q,baseline,zero=False):
    base,plans=prepared(net,tok,q[:P])
    cont,truth=gpu(q[P:-1]),gpu(q[P:])
    results={}
    shapes={}
    for k in (BASES if zero else ALL if baseline else ("dense",)+ARMS):
        audit={}
        out=predict(net,base,plans,k,models,cont,audit=audit)
        kind="dense" if k=="dense" else "compact"
        assert shapes.setdefault(kind,audit)==audit
        log=out.double().log_softmax(-1)
        if k=="dense":
            teacher=log
            prob=log.exp()
        kl=(prob*(teacher-log)).sum(-1)
        nll=-log.gather(-1,truth[...,None]).squeeze(-1)
        assert torch.isfinite(kl).all() and torch.isfinite(nll).all()
        results[k]=[float(kl.mean()),float(nll.mean())]
    if zero:
        # Identical by construction, independently checked at initialization.
        results.update({k:results["rule_mean"] for k in ARMS})
    return dict(scores=results,kv={k:[v["prefix"][2],v["after"][2]] for k,v in shapes.items()})


@torch.no_grad()
def probe(net,tok,models,case):
    task,i,arms=case
    margins={k:[] for k in ALL}
    kept=[]
    for q,y,f in arms:
        base,plans=prepared(net,tok,q)
        p=make_prefix(net,base,plans,"dense",models)
        margins["dense"].append(float(p.logits[0,0,y]-p.logits[0,0,f]))
        kept.append((base,plans,y,f))
    qualified=min(margins["dense"])>0
    if qualified:
        for base,plans,y,f in kept:
            for k in ALL[1:]:
                p=make_prefix(net,base,plans,k,models)
                margins[k].append(float(p.logits[0,0,y]-p.logits[0,0,f]))
    return dict(task=task,id=i,qualified=qualified,margins=margins)


def means(items):
    return {k:[round(sum(w["scores"][k][j] for w in items)/len(items),6)
               for j in (0,1)] for k in ALL}


def checkpoint(home,models,opts,log):
    tmp=home/"saving.tmp"
    torch.save(dict(models={k:m.state_dict() for k,m in models.items()},
                    opts={k:o.state_dict() for k,o in opts.items()},log=log),tmp)
    tmp.replace(home/"resume.pt")


def snapshot(home,models,log,n):
    from safetensors.torch import save_file,load_file
    key=str(n)
    hashes={}
    for k,m in models.items():
        path=home/f"{k}-{n:04}.safetensors"
        tmp=home/"adapter.tmp"
        if key not in log["snapshots"]:
            save_file({name:v.cpu().contiguous() for name,v in m.state_dict().items()},str(tmp))
            tmp.replace(path)
        state=load_file(str(path))
        assert all(torch.equal(v.cpu(),state[name]) for name,v in m.state_dict().items())
        hashes[path.name]=digest(path.read_bytes())
    assert log["snapshots"].setdefault(key,hashes)==hashes


def execute(seed):
    assert seed in SEEDS and torch.cuda.is_available()
    home=SAVE/str(seed)
    home.mkdir(parents=True,exist_ok=True)
    done=RUN/f"{seed}.json"
    if seed==SEEDS[1]:
        assert len(read(RUN/f"{SEEDS[0]}.json")["steps"])==1024
    if done.exists():
        final=read(done)
        assert len(final["steps"])==1024 and final["design"]==fingerprint(read(LOCK))
        print("Already finished",seed)
        return
    torch.set_num_threads(6)
    start=time.perf_counter()
    tok=tokenizer()
    design,raw=prepare(tok)
    net=network(weight_file(),structure_only=False)
    assert "8060S" in torch.cuda.get_device_name()
    models=dual(seed)
    opts={k:torch.optim.AdamW(m.parameters(),lr=SPEC["lr"],weight_decay=0.,foreach=False,fused=False)
          for k,m in models.items()}
    stamp=dict(seed=seed,design=fingerprint(design),backbone=frozen_hash(net),
               device=torch.cuda.get_device_name(),torch=str(torch.__version__),
               transformers=transformers.__version__,dtype="float32")
    state=home/"resume.pt"
    if state.exists():
        obj=torch.load(state,map_location="cpu",weights_only=True)
        log=obj["log"]
        assert all(log[k]==v for k,v in stamp.items())
        for k in ARMS:
            models[k].load_state_dict(obj["models"][k])
            opts[k].load_state_dict(obj["opts"][k])
    else:
        log=dict(**stamp,steps=[],snapshots={},validation={},test=[],probes=[],seconds=0.,
                 peak=0,reserved=0)
    dec=piece_decoder(tok)
    previous=log["seconds"]
    def persist():
        log["seconds"]=previous+(tick()-start)
        log["peak"]=max(log["peak"],torch.cuda.max_memory_allocated())
        log["reserved"]=max(log["reserved"],torch.cuda.max_memory_reserved())
        checkpoint(home,models,opts,log)
        write(home/"progress.json",log)
    def record(i):
        q=raw["train"][i]
        r=dec(q)
        meta=design["manifest"]["train"][i]
        assert fingerprint(q)==meta["sha"] and fingerprint(describe(r))==meta["plan"]
        return q,r
    if "parity" not in log:
        sample=[record(i) for i in range(4)]
        equal=[x for x in sample if len(x[1])==len(sample[0][1])]
        log["parity"]=parity_test(net,tok,models,equal)
        print("Native and paired parity",log["parity"],flush=True)
        snapshot(home,models,log,0)
        persist()
    def evaluate(n):
        if n not in SCHEDULE:
            return
        snapshot(home,models,log,n)
        key=str(n)
        rows=log["validation"].setdefault(key,[])
        if len(rows)==len(raw["val"]):
            return
        persist()
        for i in range(len(rows),len(raw["val"])):
            x=eval_item(net,tok,models,raw["val"][i],n==0,n==0)
            if n:
                old=log["validation"]["0"][i]
                assert old["kv"]==x["kv"] and old["scores"]["dense"]==x["scores"]["dense"]
                for k in BASES[1:]:
                    x["scores"][k]=old["scores"][k]
            rows.append(x)
            if len(rows)%8==0:
                persist()
        persist()
        print("Validation",n,means(rows),"elapsed",round(log["seconds"],1),flush=True)
    evaluate(len(log["steps"]))
    for n in range(len(log["steps"])+1,1025):
        t=tick()
        batch=[record(i) for i in range(4*(n-1),4*n)]
        step=update(net,models,opts,batch)
        step["seconds"]=tick()-t
        log["steps"].append(step)
        if n==1 or n%8==0:
            assert all(p.grad is None for p in net.parameters())
            assert all(torch.isfinite(p).all() for m in models.values() for p in m.parameters())
            persist()
        if n==1 or n%64==0 or n in (8,16,32):
            speed=sum(v["seconds"] for v in log["steps"][-64:])/min(64,n)
            print("Paired step",n,[step[k] for k in ARMS],"s/step",round(speed,3),
                  "elapsed",round(log["seconds"],1),flush=True)
        evaluate(n)
    assert all(float(x["step"])==1024 for opt in opts.values() for x in opt.state.values())
    if "seam" not in log:
        log["seam"]=check_path(net,tok,({"key":"val0"},raw["val"][0]),models)
        persist()
    for i in range(len(log["test"]),len(raw["test"])):
        log["test"].append(eval_item(net,tok,models,raw["test"][i],True))
        if (i+1)%8==0:
            persist()
        if (i+1)%64==0:
            print("Fixed test",i+1,"elapsed",round(log["seconds"],1),flush=True)
    for i in range(len(log["probes"]),len(raw["probes"])):
        log["probes"].append(probe(net,tok,models,raw["probes"][i]))
        if (i+1)%8==0:
            persist()
    log["mina"]=eval_item(net,tok,models,raw["mina"],True)
    log["after"]=frozen_hash(net)
    assert log["backbone"]==log["after"]
    persist()
    write(done,log)
    print("Completed",seed,len(log["steps"]),log["seconds"],means(log["test"]),flush=True)
