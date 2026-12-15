"""Post-hoc specificity checks for B's selected gain. No retuning."""
from .backbone import model,prepare,decode
from .data import WORK,dataset,PREFIX,N
from .collect import batch_ids
from .replay import masks,inner,measures,load
from .heads import Head
import torch, json, time

@torch.no_grad()
def run():
    t=time.monotonic()
    alpha=json.loads((WORK/"partial.json").read_text())["gains"]["B"]
    w=model().w
    stats=load("stats.pt")
    head=Head("B")
    head.load_state_dict(load("B.pt"))
    head=head.cuda().eval()
    # B is affine in h, hence this equals its mean prediction on calibration h.
    avg,_=head.compute({"h":stats["h_mean"]},stats,None)
    const={**stats,"gap_mean":avg}
    small=Head("B")
    small.load_state_dict(load("small/B.pt"))
    small=small.eval().cuda()
    small_stats=load("small/stats.pt")
    test=[r for r in dataset() if r[0]=="test"]
    all_rows=[]
    for first in range(0,len(test),8):
        batch=test[first:first+8]
        ids=batch_ids(batch)
        x,n,count,a,b=prepare(w,ids)
        m=masks(x,count)
        def evaluate(k,meta):
            return decode(w,inner(w,x,m,meta,{"B":small},k,alpha),a,b)[:,PREFIX-1:N-1]
        ref=evaluate("teacher",stats).double().log_softmax(-1)
        rows=[dict(book=r[1],offset=r[2],scores={}) for r in batch]
        for label,meta in [("fixed_matched",stats),("B_mean_matched",const),("B_small_matched",small_stats)]:
            for r,score in zip(rows,measures(evaluate("B" if label=="B_small_matched" else "fixed",meta),ref,ids[:,PREFIX:])):
                r["scores"][label]=score
        all_rows.extend(rows)
        print("controls",len(all_rows),time.monotonic()-t,flush=True)
    (WORK/"controls.json").write_text(json.dumps(dict(alpha=alpha,rows=all_rows),allow_nan=False),"utf8")

if __name__=="__main__":
    run()
