"""Fixed contextual inputs, exact middle swap, frozen original layer and learned gate."""
from .path import WORK,SAVE,OUT,INNER,RUN,torch,F,features,sketch,write,sha
from experiments.ffn_depth_collect import checkpoint
from experiments.ffn_english.data import SHA
import json,sys,time

def read(path):
    return torch.load(path,weights_only=True,map_location="cpu",mmap=True)

def measure(labels):
    start=time.monotonic()
    torch.set_num_threads(4)
    meta=json.loads((WORK/"collect.json").read_text("utf8"))
    assert meta["corpus"]==SHA
    inputs=[]
    for shard in meta["shards"]:
        if shard["phase"]=="test":
            s=read(WORK/shard["path"])
            assert s["meta"]==shard
            inputs.append(s["x"][0].double())
    x=torch.cat(inputs)
    assert len(x)==2284
    P=(torch.randn(1536,32,generator=torch.Generator().manual_seed(1009))/1536**.5).double()
    w=read(checkpoint())
    p=read(WORK/"B.pt")
    st=read(WORK/"stats.pt")
    name=INNER[0]
    feats={}
    def compare(label,u,v):
        err=(u-v).abs()
        feats[label]=dict(changed=int((err.amax(-1)>1e-10).sum()),max_abs=err.max().item(),
                          rms=err.square().mean().sqrt().item())
    def apply(q):
        z=q.mean(1)
        u,g=F.linear(z,w[name+".fc1.weight"].double()).chunk(2,-1)
        h=u*F.silu(g)
        v=((h-st["h_mean"][0].double())/st["h_scale"][0].double())@p["w1"][0].double()+p["a"][0].double()
        return v,sketch(q,P,False),sketch(q,P,True)
    a,b=apply(x),apply(x[:,[0,2,1,3]])
    for k,l,r in zip(("frozen_rank","mean32","signed32"),a,b):
        compare(k,l,r)
    assert feats["frozen_rank"]["changed"]==feats["mean32"]["changed"]==0
    C=p["w2"][0].double()*st["gap_scale"][0].double()
    for label in labels:
        gate=read(SAVE/(label+".pt"))["theta"]
        for i,k in enumerate(("gate","order"),1):
            def values(inp):
                v=inp[0]
                delta=.25*torch.tanh(features(v,inp[i])@gate[k][0].double())
                return delta,(v*delta)@C
            for t,l,r in zip(("gain","update"),values(a),values(b)):
                compare(f"{label}_{k}_{t}",l,r)
                if k=="gate":
                    assert feats[f"{label}_{k}_{t}"]["changed"]==0
    print({k:d["changed"] for k,d in feats.items()})
    return dict(run=RUN,fixed_teacher_vectors=len(x),layer=1,swap=[2,3],threshold=1e-10,metrics=feats,
                seconds=time.monotonic()-start)

if __name__=="__main__":
    levels=sys.argv[1:] or list(json.loads((OUT/"training.json").read_text("utf8"))["levels"])
    write((SAVE/"early-swap.json" if sys.argv[1:] else OUT/"swap.json"),measure(levels))
