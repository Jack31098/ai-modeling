"""Same test windows, smaller train split and the same unit gain for all heads."""
import json
import time
from .backbone import model,prepare,decode
import torch
from .collect import batch_ids
from .data import dataset,WORK,PREFIX,N
from .heads import Head, WIDTHS
from .replay import masks,inner,measures

@torch.no_grad()
def run():
    started=time.monotonic()
    def load(k):
        return torch.load(WORK/"small"/(k+".pt"),weights_only=True,map_location="cuda")
    w=model().w
    stats=load("stats")
    heads={k:Head(k) for k in WIDTHS}
    for k,h in heads.items():
        h.load_state_dict(load(k))
        h.eval().cuda()
    seqs=[r for r in dataset() if r[0]=="test"]
    all_rows=[]
    for i in range(0,len(seqs),8):
        batch=seqs[i:i+8]
        ids=batch_ids(batch)
        x,n,count,a,b=prepare(w,ids)
        m=masks(x,count)
        def forward(k):
            return decode(w,inner(w,x,m,stats,heads,k),a,b)[:,PREFIX-1:N-1]
        ref=forward("teacher").double().log_softmax(-1)
        rows=[dict(book=r[1],offset=r[2],groups=num,scores={}) for r,num in zip(batch,count.tolist())]
        for k in ("raw",*WIDTHS):
            for r,v in zip(rows,measures(forward(k),ref,ids[:,PREFIX:])):
                r["scores"][k]=v
        all_rows.extend(rows)
        print("paired",len(all_rows),round(time.monotonic()-started,2),flush=True)
    (WORK/"small"/"replay.json").write_text(json.dumps(all_rows,allow_nan=False),encoding="utf8")

if __name__=="__main__":
    run()
