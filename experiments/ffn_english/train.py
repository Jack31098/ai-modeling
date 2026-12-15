"""Train five independent heads on cached inputs. Validation used for stopping, never test."""
from .backbone import INNER, checkpoint
from .heads import WIDTHS, Head, result, start_features, L
from .data import WORK as CACHE, SHA
import torch
import torch.nn.functional as F
import json, sys, time, os, math

SEED=20261215
SMALL=os.getenv("FFN_SMALL","0")=="1"
WORK=CACHE/"small" if SMALL else CACHE
WORK.mkdir(exist_ok=True)
BATCH=1024
EPOCHS=12

def event(*args):
    print(round(time.monotonic()-START,1),*args,flush=True)

def persist(name, obj):
    path=WORK/name
    part=path.with_suffix(".part")
    torch.save(obj,part)
    part.replace(path)

def init_weights():
    w=torch.load(checkpoint(),weights_only=True,map_location="cpu",mmap=True)
    gu=torch.stack([w[k+".fc1.weight"] for k in INNER]).cuda()
    down=torch.stack([w[k+".fc2.weight"] for k in INNER]).cuda()
    assert not any(name+".fc1.bias" in w or name+".fc2.bias" in w for name in INNER)
    return gu,down

@torch.no_grad()
def derived(xx,gu,down):
    # xx = (layers, groups, positions, channels) stored as FP16, evaluated in FP32.
    xx=xx.float()
    u,gate=(xx.flatten(1,2)@gu.transpose(1,2)).chunk(2,-1)
    u=u.unflatten(1,(-1,4))
    g=F.silu(gate).unflatten(1,(-1,4))
    z=xx.mean(2)
    um,gm=(z@gu.transpose(1,2)).chunk(2,-1)
    gm=F.silu(gm)
    h=gm*um
    mh=(u*g).mean(2)
    dg=g.mean(2)-gm
    cov=mh-g.mean(2)*um
    diff=mh-h
    assert (diff-(dg*um+cov)).norm() < diff.norm()*1e-4
    return dict(z=z,gap=diff@down.transpose(1,2),u=um,h=h,dg=dg,cov=cov,
                norm=(mh@down.transpose(1,2)).square().sum(-1,keepdim=True))

@torch.no_grad()
def load(gu,down):
    tag=json.loads((CACHE/"collect.json").read_text())
    assert tag["corpus"]==SHA
    if SMALL:
        # Keep only window 12 (zero-based) for each training book.
        subset=[]
        for s in tag["shards"]:
            if s["phase"]=="train":
                keep=[i for i in range(len(s["groups"])) if (s["first"]+i)%24==12]
                if keep:
                    subset.append(dict(s, keep=keep, groups=[s["groups"][i] for i in keep]))
            else:
                subset.append(s)
        tag["shards"]=subset
    sizes={s:sum(sum(r["groups"]) for r in tag["shards"] if r["phase"]==s)
           for s in ("train","val","test")}
    num=sum(sizes.values())
    start=0
    tensors={}
    side=torch.empty(num,3072,device="cuda")
    for i,meta in enumerate(tag["shards"]):
        store=torch.load(CACHE/meta["path"],weights_only=True,mmap=True,map_location="cpu")
        if "keep" in meta:
            xx=torch.cat([store["x"].split(store["meta"]["groups"],dim=1)[j] for j in meta["keep"]],dim=1).cuda()
        else:
            assert meta==store["meta"]
            xx=store["x"].cuda()
        n=xx.size(1)
        assert n==sum(meta["groups"])
        side[start:start+n]=start_features(xx[0].float())
        features=derived(xx,gu,down)
        for k,t in features.items():
            if k not in tensors:
                tensors[k]=torch.empty(L,num,t.size(2),device="cuda",dtype=torch.float32)
            tensors[k][:,start:start+n]=t
        start+=n
        del xx,features,store
        if i%10==0:
            event("prepared",i+1,"/",len(tag["shards"]),round(torch.cuda.memory_allocated()/1e9,2),"GB")
    assert start==num and [s["phase"] for s in tag["shards"]]==sorted(
        [s["phase"] for s in tag["shards"]],key=("train","val","test").index)
    return tensors,side,sizes

@torch.no_grad()
def calibrate(data,side,n):
    stats={}
    for k in ("z","gap","h","cov","dg","s"):
        t=side[None,:n] if k=="s" else data[k][:,:n]
        var,mean=torch.var_mean(t,dim=1,unbiased=False,keepdim=True)
        scale=var.mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
        if k=="s":
            mean,scale=mean[0],scale[0]
        assert torch.isfinite(scale).all()
        stats[k+"_mean"],stats[k+"_scale"]=mean,scale
    return stats

def get(model,stats,data,side,index):
    z=data["h" if model.kind=="B" else "z"][:,index]
    tag="h" if model.kind=="B" else "z"
    s=model.initial(side[index],stats)
    pred,_=model.compute({tag:z},stats,s)
    return pred

@torch.no_grad()
def score(model,stats,data,side,down,subset):
    err=torch.zeros(L,device="cuda")
    for i in range(subset.start,subset.stop,512):
        index=slice(i,min(i+512,subset.stop))
        if model is None:
            delta=0
        elif model=="fixed":
            delta=stats["gap_mean"]
        else:
            pred=get(model,stats,data,side,index)
            delta=result(model.kind,pred,data["u"][:,index],down)
        err+=(data["gap"][:,index]-delta).square().sum((1,2))
    ratios=err/data["norm"][:,subset].sum((1,2))
    assert torch.isfinite(ratios).all()
    return dict(macro_nmse=ratios.mean().item(),by_layer=ratios.tolist())

def loss(model,stats,data,side,down,index):
    out=get(model,stats,data,side,index)
    if model.kind=="D":
        # Both unprojected teacher moments at every row, and an output-space
        # loss on a random eighth of the batch to bound the dense D cost.
        aux=sum(((yp-data[k][:,index])/stats[k+"_scale"]).square().mean()
                for yp,k in zip(out,("dg","cov")))*.5
        index=index[::8]
        out=result("D",tuple(t[:,::8] for t in out),data["u"][:,index],down)
    else:
        aux=0.
    primary=((out-data["gap"][:,index])/stats["gap_scale"]).square().mean()
    return primary+.5*aux

@torch.no_grad()
def check(model,stats,data,side,down,subset):
    idx=slice(subset.start,subset.start+32)
    pred=get(model,stats,data,side,idx)
    full=result(model.kind,pred,data["u"][:,idx],down)
    h=model.initial(side[idx],stats)
    state=None
    outputs=[]
    for j in range(L):
        inp={k:data[k][j,idx] for k in ("z","h")}
        out,state=model.compute(inp,stats,h,j,state)
        outputs.append(result(model.kind,out,data["u"][j,idx],down[j]))
    rel=((torch.stack(outputs)-full).norm()/full.norm()).item()
    assert rel<1e-4
    return rel

def run():
    global START, BATCH
    START=time.monotonic()
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    gu,down=init_weights()
    data,side,sizes=load(gu,down)
    del gu
    n=sizes["train"]
    if SMALL:
        BATCH=math.ceil(n/18)
        assert math.ceil(n/BATCH)==18
    val=slice(n,n+sizes["val"])
    test=slice(val.stop,val.stop+sizes["test"])
    event("groups",sizes)
    stats=calibrate(data,side,n)
    persist("stats.pt",{k:v.cpu() for k,v in stats.items()})
    metrics=dict(groups=sizes,seed=SEED,batch=BATCH,epochs=EPOCHS,models={})
    for name,head in [("raw",None),("fixed","fixed")]:
        metrics["models"][name]={k:score(head,stats,data,side,down,s)
                                   for k,s in (("val",val),("test",test))}
    for kind in sys.argv[1:] or list(WIDTHS):
        torch.manual_seed(SEED)
        model=Head(kind).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01,foreach=False)
        hist=[]
        best=math.inf
        before=time.monotonic()
        for ep in range(EPOCHS):
            model.train()
            gen=torch.Generator().manual_seed(SEED+ep)
            perm=torch.randperm(n,generator=gen).to("cuda")
            accum=torch.zeros((),device="cuda")
            for idx in perm.split(BATCH):
                opt.zero_grad(set_to_none=True)
                obj=loss(model,stats,data,side,down,idx)
                obj.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False)
                opt.step()
                accum+=obj.detach()*len(idx)
            model.eval()
            valid=score(model,stats,data,side,down,val)["macro_nmse"]
            hist.append([float(accum/n),valid])
            if valid<best:
                best=valid
                best_epoch=ep+1
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            event(kind,ep+1,"loss %.5f val %.6f"%tuple(hist[-1]))
        model.load_state_dict(best_state)
        rel=check(model,stats,data,side,down,val)
        persist(kind+".pt",best_state)
        m=dict(parameters=sum(p.numel() for p in model.parameters()),width=WIDTHS[kind],
               best_epoch=best_epoch,history=hist,seconds=time.monotonic()-before,path_rel_l2=rel,
               val=score(model,stats,data,side,down,val),test=score(model,stats,data,side,down,test))
        event("finished",kind,"selected",best_epoch,"test",m["test"]["macro_nmse"])
        metrics["models"][kind]=m
        metrics.update(seconds=time.monotonic()-START,peak_allocated=torch.cuda.max_memory_allocated())
        (WORK/("train_"+kind+".json")).write_text(json.dumps(m,indent=1),encoding="utf8")
        (WORK/"train.json").write_text(json.dumps(metrics,indent=1),encoding="utf8")

if __name__=="__main__":
    run()
