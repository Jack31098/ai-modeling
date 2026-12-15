"""Decide whether to use a lower precision for training gradients, never for scoring."""
from .path import Engine,torch,tick,batch_ids,write,OUT,RUN
from .wiki import wiki

def run():
    e=Engine()
    ids=batch_ids([r for r in wiki() if r[0]=="val"][:8])
    batch=e.encode(ids)
    fp=[]
    for half in (False,True,True):
        t=tick()
        with torch.autocast("cuda",torch.float16,enabled=half):
            ref=e.forward(batch,"teacher").float().log_softmax(-1)
            y=e.vjp(batch,ids,ref)[0]
        sec=tick()-t
        if not half:
            original=y
            orig_ref=ref
        row=dict(fp16=half,seconds=sec,mean_kl=float(y["kl"].mean()),
                 delta_teacher=float((orig_ref.exp()*(orig_ref-ref)).sum(-1).mean()),
                 gradient_cos=float(torch.cosine_similarity(y["grad"].flatten(),original["grad"].flatten(),0)),
                 max_grad=float(y["grad"].abs().max()))
        fp.append(row)
        print(row)
    write(OUT/"precision.json",dict(run=RUN,validation=8,results=fp))
if __name__=="__main__":
    run()
