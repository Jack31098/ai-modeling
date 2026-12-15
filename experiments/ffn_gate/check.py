"""Independent CPU integration check on validation windows."""
from .path import Engine,torch,SAVE,OUT,write,RUN,PREFIX,shuffle_index
from .evaluate import score
from .cost import DenseCost,bypass
from .wiki import wiki
import time

@torch.no_grad()
def run():
    start=time.monotonic()
    e=Engine("cpu")
    val=[r for r in e.split if r[0]=="val"][:1]+[r for r in wiki() if r[0]=="val"][:1]
    ids=torch.tensor([list(r[3]) for r in val])
    batch=e.encode(ids)
    ctrl=shuffle_index(batch[2],"cpu")
    assert (ctrl!=torch.arange(len(ctrl))).all()
    weights=torch.load(SAVE/"W1.pt",weights_only=True,map_location="cpu")["theta"]
    report=dict(run=RUN,phase="val",sources=["G","W"],checkpoint="W1",scores={})
    ref=e.forward(batch,"teacher").double().log_softmax(-1)
    old={}
    for k in ["raw","B","B_thin","gate","order","order_thin","shuffle"]:
        with DenseCost() as counter:
            y=e.forward(batch,k,weights["gate" if k=="gate" else "order"])
        old[k]=y
        d=dict(macs_inner_decoder=counter.macs,measures=score(y,ref,ids[:,PREFIX:],None))
        if k.endswith("_thin"):
            lp=old[k[:-5]].double().log_softmax(-1)
            d["vs_static_kl"]=float((lp.exp()*(lp-y.double().log_softmax(-1))).sum(-1).mean())
            assert d["vs_static_kl"]<1e-6
        print(k,d["macs_inner_decoder"],[r[0] for r in d["measures"]])
        report["scores"][k]=d
    report["bypass"]=bypass(e,batch,weights["order"])
    report["seconds"]=time.monotonic()-start
    print(report["bypass"])
    write(OUT/"cpu_check.json",report)
if __name__=="__main__":
    run()
