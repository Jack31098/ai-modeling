from .backbone import model, prepare, preffn, ffn, decode, INNER, K
from .data import dataset, WORK, DIR, SHA, PREFIX
import torch
import time
import json
import os

def batch_ids(rows):
    return torch.tensor([list(r[3]) for r in rows],device="cuda",dtype=torch.long)

@torch.no_grad()
def run():
    start=time.monotonic()
    rows=dataset()
    assert torch.cuda.is_available() and torch.version.hip
    net=model()
    w=net.w
    print("ready",torch.__version__,torch.cuda.get_device_name(),time.monotonic()-start,flush=True)
    ids=batch_ids(rows[:3])
    x,n,count,a,b=prepare(w,ids)
    for name in INNER:
        x,h=preffn(w,x,name)
        x=x+ffn(w,h,name)
    y=decode(w,x,a,b)
    assert y.isfinite().all()
    torch.set_num_threads(8)
    cpu_reference=model("cpu")
    check=[]
    for i in range(2):
        ref,routes=cpu_reference(ids[i].cpu())
        ref=ref.to(y.device)
        for r,st in zip(routes,(a,b)):
            ix=r["selected"].to(y.device)
            assert len(ix)==len(torch.unique(st["expand"][i])) and torch.equal(st["idx"][i,:len(ix)],ix)
        diff=(y[i]-ref).double()
        kl=(ref.double().softmax(-1)*(ref.double().log_softmax(-1)-y[i].double().log_softmax(-1))).sum(-1)
        check.append({"max_abs":diff.abs().max().item(),"rel_l2":(diff.norm()/ref.double().norm()).item(),"kl":kl.mean().item()})
        print("parity",i,check[-1],flush=True)
        assert check[-1]["kl"] < 1e-6 and check[-1]["rel_l2"] < .002
    del cpu_reference
    tag=dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),corpus=SHA,parity=check,shards=[])
    bs=int(os.getenv("FOLD_BATCH","8"))
    for phase in ["train","val","test"]:
        group=[r for r in rows if r[0]==phase]
        for first in range(0,len(group),bs):
            subset=group[first:first+bs]
            path=WORK/f"{phase}-{first:03d}-{len(subset)}.pt"
            if path.exists():
                saved=torch.load(path,map_location="cpu",weights_only=True,mmap=True)
                meta=saved["meta"]
                assert meta["corpus"]==SHA and meta["books"]==[r[1] for r in subset]
                tag["shards"].append(meta)
                continue
            ids=batch_ids(subset)
            x,n,count,a,b=prepare(w,ids)
            g=x.shape[1]//K
            mask=(torch.arange(g,device=x.device)[None] < (n//K)[:,None])
            valid=mask.flatten().nonzero().flatten()
            features=torch.empty(26,len(valid),4,1536,device="cuda",dtype=torch.float16)
            for j,name in enumerate(INNER):
                x,h=preffn(w,x,name)
                features[j]=h[:,:g*K].reshape(-1,K,1536).index_select(0,valid)
                if j!=25:
                    x=x+ffn(w,h,name)
            assert features.isfinite().all()
            groups=(n//K).tolist()
            meta=dict(phase=phase,first=first,books=[i for _,i,_,_ in subset],groups=groups,
                      prefixes=count.tolist(),path=path.name,corpus=SHA)
            tmp=path.with_suffix(".part")
            torch.save({"meta":meta,"x":features.cpu()},tmp)
            tmp.replace(path)
            tag["shards"].append(meta)
            print(phase,first,len(valid),round(time.monotonic()-start,1),flush=True)
    tag.update(seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    (WORK/"collect.json").write_text(json.dumps(tag,indent=1),encoding="utf8")

if __name__=="__main__":
    run()
