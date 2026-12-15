"""Measure full FP32 replay latency, dispatched dense operations and bypasses."""
from .path import Engine,torch,tick,batch_ids,RUN,OUT,write,L,K,INNER,mat
from .train import lock
from .evaluate import variants
from experiments.ffn_english.backbone import rms
from torch.utils._python_dispatch import TorchDispatchMode
import random,statistics

class DenseCost(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.macs=0
        self.calls=0
    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        out=func(*args,**(kwargs or {}))
        aten=torch.ops.aten
        if func in (aten.mm.default,aten.bmm.default,aten.addmm.default):
            left=args[1] if func==aten.addmm.default else args[0]
            self.macs+=out.numel()*left.shape[-1]
            self.calls+=1
        return out

def size(t):
    return t.element_size()*t.numel()

def storage(e,theta):
    per={}
    for i,label in enumerate(("merged_down","merged_bias","A","a","C")):
        per[label]=sum(size(w[i]) for w in e.weights)
    per["static_bias"]=size(e.constant)
    per["projection"]=size(e.P)
    per["gate"]=size(theta)
    per["original"]=sum(size(x) for x in e.w.values())
    static=per["merged_down"]+per["merged_bias"]
    branch=per["A"]+per["a"]+per["C"]
    dyn=per["projection"]+per["gate"]
    return dict(tensors=per,extra_vs_original=dict(raw=0,B=static,B_thin=branch+per["static_bias"],
          gate=static+branch+dyn,order=static+branch+dyn,order_thin=branch+per["static_bias"]+dyn))

def bypass(e,state,theta):
    data={}
    def probe(x,idx):
        # The shared update is already applied. Perturb only the remaining fine residual.
        q=x.flatten(0,1)[idx].reshape(-1,K,x.size(-1))
        p=INNER[1].removesuffix(".mlp")
        h=rms(q,e.w[p+".norm1.weight"])
        _,k,v=mat(e.w,h,p+".mixer.Wqkv").chunk(3,-1)
        data["groups"]=len(q)
        for name,t in [("residual",q),("K_pre_rope",k),("V",v)]:
            data[name+"_distinct_middle"]=int((t[:,1]!=t[:,2]).any(-1).sum())
        data["residual_bytes_per_group"]=size(q)//len(q)
        data["kv_bytes_per_group_per_layer"]=(size(k)+size(v))//len(q)
        data["hypothetical_full_kv_bytes_per_group"]=L*data["kv_bytes_per_group_per_layer"]
        data["actual_incremental_kv_cache"]=False
        data["gate_side_bytes_per_group"]=size(e.P[0])
        y=x.clone()
        y.flatten(0,1).index_copy_(0,idx,q[:,[0,2,1,3]].flatten(0,1))
        return y
    base=e.forward(state,"order",theta).double().log_softmax(-1)
    flip=e.forward(state,"order",theta,probe=probe).double().log_softmax(-1)
    data["suffix_kl_after_fine_only_swap"]=float((base.exp()*(base-flip)).sum(-1).mean())
    assert data["suffix_kl_after_fine_only_swap"]>0 and data["V_distinct_middle"]>0
    return data

@torch.no_grad()
def run():
    start=tick()
    e=Engine()
    variants_map=variants()
    t=variants_map["W4_order"][1]
    methods={"teacher":None,"raw":None,"B":None,"B_thin":None,"gate":variants_map["W4_gate"][1],
             "order":t,"order_thin":t}
    info=dict(run=RUN,storage=storage(e,t),batches={},weights="W4",setup=tick()-start)
    rng=random.Random(32)
    for batch in (1,8):
        ids=batch_ids([r for r in e.split if r[0]=="val"][:batch])
        def score(k):
            return e.forward(e.encode(ids),k,methods[k])
        state=e.encode(ids)
        if batch==8:
            info["bypass"]=bypass(e,state,t)
        report=dict(groups=int(state[2].sum()),input_bytes=ids.numel(),variants={})
        del state
        # Warm up, verify static+dynamic and compact representations agree.
        scores={k:score(k) for k in methods}
        for k in ("B","order"):
            lp=scores[k].double().log_softmax(-1)
            diff=lp-scores[k+"_thin"].double().log_softmax(-1)
            report[k+"_thin_kl"]=float((lp.exp()*diff).sum(-1).mean())
            assert report[k+"_thin_kl"]<1e-6
        del scores,lp,diff
        for k in methods:
            with DenseCost() as counter:
                y=score(k)
                del y
            assert counter.macs>1e9
            report["variants"][k]=dict(mac=counter.macs,ops=counter.calls,ms=[],extra_peak=[])
        for _ in range(5):
            keys=list(methods)
            rng.shuffle(keys)
            for k in keys:
                tick()
                torch.cuda.reset_peak_memory_stats()
                base=torch.cuda.memory_allocated()
                t0=tick()
                y=score(k)
                ms=(tick()-t0)*1000
                del y
                v=report["variants"][k]
                v["ms"].append(ms)
                v["extra_peak"].append(torch.cuda.max_memory_allocated()-base)
        for k,d in report["variants"].items():
            d["median_ms"]=statistics.median(d["ms"])
            d["median_ms_per_window"]=d["median_ms"]/batch
            print(batch,k,d["mac"],d["median_ms"])
        info["batches"][batch]=report
        info["elapsed_s"]=tick()-start
        write(OUT/"cost.json",info)
if __name__=="__main__":
    with lock():
        run()
