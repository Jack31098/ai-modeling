"""Verify folding B into a down matrix and a bias on actual validation features."""
from .backbone import INNER,checkpoint
from .data import WORK
import torch
import torch.nn.functional as F
import json

def merged_down(down, state, stats, j, gain):
    # Column convention: h -> D h. The trained thin factors use row convention.
    a,b = state["w1"][j].double(),state["w2"][j].double()
    c = stats["h_mean"][j].double()
    s = stats["h_scale"][j].double()
    t = stats["gap_scale"][j].double()
    bias = stats["gap_mean"][j].double() + t*((state["a"][j].double()-(c/s)@a)@b+
                                                  state["b"][j].double())
    return down.double() + gain*(t/s)*(b.T@a.T), gain*bias.squeeze(0)

def run():
    torch.set_num_threads(6)
    def read(path):
        return torch.load(path,weights_only=True,map_location="cpu",mmap=True)
    base=read(checkpoint())
    p=read(WORK/"B.pt")
    st=read(WORK/"stats.pt")
    sel=json.loads((WORK/"partial.json").read_text())["gains"]["B"]
    shards=json.loads((WORK/"collect.json").read_text())["shards"]
    sample=read(WORK/next(s["path"] for s in shards if s["phase"]=="val"))["x"]
    errors=[]
    for j,name in enumerate(INNER):
        d=base[name+".fc2.weight"]
        z=sample[j,:64].float().mean(1)
        u,g=F.linear(z,base[name+".fc1.weight"]).chunk(2,-1)
        h=u*F.silu(g)
        w,bias=merged_down(d,p,st,j,sel)
        def separate(h):
            rel=(h-st["h_mean"][j].to(h))/st["h_scale"][j].to(h)
            proj=rel@p["w1"][j].to(h)+p["a"][j].to(h)
            corr=(proj@p["w2"][j].to(h)+p["b"][j].to(h))*st["gap_scale"][j].to(h)+st["gap_mean"][j].to(h)
            return F.linear(h,d.to(h))+sel*corr
        torch.testing.assert_close(separate(h.double()),F.linear(h.double(),w,bias),rtol=1e-10,atol=1e-9)
        diff=separate(h)-F.linear(h,w.float(),bias.float())
        errors.append(float(diff.norm()/separate(h).norm()))
    assert max(errors)<1e-5
    report=dict(gain=sel,validation_groups_per_layer=64,fp32_relative_l2=errors,max_rel=max(errors))
    print("Verified",len(errors),"layers. Relative L2 max:",max(errors))
    (WORK/"merged.json").write_text(json.dumps(report,indent=1),encoding="utf8")

if __name__=="__main__":
    run()
