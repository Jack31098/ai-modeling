"""Train two matched rank gates online against teacher suffixes. Resumable, one writer."""
from .path import Engine, L,R,S,OUT,SAVE,CACHE,RUN,N,PREFIX,torch,sha,write,tick,batch_ids,WORK
from .wiki import wiki
import hashlib, json, time, os, contextlib, random, sys

BS=16
KINDS=("gate","order")
LEVELS={"W":{384:"W1",768:"W2",1536:"W4"},"G":{384:"G1"},"M":{384:"M1"}}
LR=.005

@contextlib.contextmanager
def lock():
    f=open(CACHE/"gpu.lock","a+b")
    if os.name=="nt":
        import msvcrt
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:
        yield
    finally:
        f.close()

def batches(e):
    w=[r for r in wiki() if r[0]=="train"]
    g=[r for r in e.split if r[0]=="train"]
    random.Random(935).shuffle(g)
    assert len(g)==384 and len(w)>=1536
    assert (192%BS)==0
    def chunks(data,label):
        return [(label,i,data[i:i+BS]) for i in range(0,len(data),BS)]
    a,b=chunks(w[:1536],"W"),chunks(g,"G")
    # Interleave entire 16-row batches to reuse exactly the same cached teacher rows.
    m=[t for pair in zip(a[:192//BS],b[:192//BS]) for t in pair]
    return dict(W=a,G=b,M=m)

def save(data,path):
    tmp=path.with_suffix(".partial")
    torch.save(data,tmp)
    tmp.replace(path)
def read(path):
    return torch.load(path,map_location="cuda",weights_only=True)

def fit(e,label,rows,run):
    file=CACHE/(label+"_progress.pt")
    theta={k:torch.zeros(L,R+S+1,R,device="cuda",requires_grad=True) for k in KINDS}
    opts={k:torch.optim.AdamW([t],lr=LR,weight_decay=.01,foreach=False) for k,t in theta.items()}
    hist=[]
    if file.exists():
        prev=read(file)
        assert prev["run"]==run
        hist=prev["history"]
        for k,t in theta.items():
            t.data.copy_(prev["theta"][k])
            opts[k].load_state_dict(prev["opts"][k])
    for step,(domain,i,batch) in enumerate(rows):
        if step<len(hist):
            continue
        start=tick()
        ids=batch_ids(batch)
        state=e.encode(ids)
        key=hashlib.sha256(b"".join(r[3] for r in batch)).hexdigest()
        signal=CACHE/(domain+str(i)+"_teacher.pt")
        with torch.autocast("cuda",torch.float16):
            cached=signal.exists()
            if cached:
                saved=read(signal)
                assert saved["key"]==key and saved["run"]==run
                teacher=saved["ref"]
            else:
                teacher=e.forward(state,"teacher").float().log_softmax(-1)
                assert teacher.isfinite().all()
                save(dict(key=key,ref=teacher.contiguous(),run=run),signal)
        tf=tick()
        h=dict(domain=domain,start=i,data_sha256=key,closed=int(state[2].sum()),full=int((state[1]//4).sum()),
               teacher_cache=cached,encode_and_teacher_s=tf-start)
        for k,t in theta.items():
            t0=tick()
            opts[k].zero_grad(set_to_none=True)
            with torch.autocast("cuda",torch.float16):
                logits=e.forward(state,k,t)
                lp=logits.float().log_softmax(-1)
                kl=(teacher.exp()*(teacher-lp)).sum(-1).mean()
                nll=-lp.gather(-1,ids[:,PREFIX:,None]).mean()
                loss=kl+.1*nll
            (loss*64).backward()
            t.grad.div_(64)
            norm=torch.nn.utils.clip_grad_norm_([t],1.,error_if_nonfinite=True)
            assert norm>0 and t.grad.abs().sum((1,2)).min()>0 and torch.isfinite(loss)
            opts[k].step()
            h[k]=dict(kl=kl.item(),nll=nll.item(),norm=norm.item(),time=tick()-t0)
            del logits,lp,loss,nll,kl
        if step==0:
            assert abs(h["gate"]["kl"]-h["order"]["kl"])<1e-5
        num=BS*(step+1)
        h.update(seconds=tick()-start,peak=torch.cuda.max_memory_allocated())
        hist.append(h)
        if num in LEVELS[label]:
            name=LEVELS[label][num]
            save(dict(run=run,theta=theta,n=num),SAVE/(name+".pt"))
        save(dict(run=run,theta=theta,opts={k:o.state_dict() for k,o in opts.items()},history=hist),file)
        write(CACHE/(label+"_history.json"),hist)
        print(label,num,"rows",sum(r["closed"] for r in hist),"groups",
              *(round(h[k]["kl"],6) for k in KINDS),round(h["seconds"],2),round(sum(r["seconds"] for r in hist),1))
        del ids,state,teacher
    return hist

def run():
    start=time.monotonic()
    smoke=json.loads((OUT/"smoke.json").read_text("utf8"))
    assert sha(WORK/"B.pt")==smoke["B_sha"] and sha(WORK/"stats.pt")==smoke["stats_sha"]
    assert json.loads((OUT/"precision.json").read_text("utf8"))["results"][-1]["gradient_cos"]>.99
    e=Engine()
    data=batches(e)
    config=dict(id=RUN,lr=LR,batch=BS,loss="suffix KL + 0.1 true byte NLL",amp="fp16",clip=1,
                torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                source=sha(OUT/"source.json"),base=smoke["B_sha"],stats=smoke["stats_sha"])
    output=dict(config=config,setup=tick()-start,levels={})
    for label,rows in data.items():
        t=tick()
        hist=fit(e,label,rows,config)
        print(label,"elapsed",tick()-t)
        for size,name in LEVELS[label].items():
            h=hist[:size//BS]
            d=dict(windows=size,steps=len(h),bytes=size*N,supervised=size*(N-PREFIX),
                   groups=sum(r["closed"] for r in h),full=sum(r["full"] for r in h),
                   cache_hits=sum(r["teacher_cache"] for r in h),
                   peak=max(r["peak"] for r in h),seconds=sum(r["seconds"] for r in h),
                   checkpoint_sha256=sha(SAVE/(name+".pt")))
            for k in KINDS:
                d[k+"_s"]=sum(r[k]["time"] for r in h)
            output["levels"][name]=d
        write(OUT/"training.json",output)
    output.update(invocation_s=tick()-start,cache_bytes=sum(p.stat().st_size for p in CACHE.glob("*_teacher.pt")))
    write(OUT/"training.json",output)

if __name__=="__main__":
    with lock():
        run()
