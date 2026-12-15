"""Optional extra checkpoint with about 4 x 17,731 *closed* training groups."""
from . import train
from .path import OUT,SAVE,tick,write,sha,CACHE,Engine
from .wiki import wiki
import json

def extend():
    report=json.loads((OUT/"training.json").read_text("utf8"))
    assert set(report["levels"])=={"W1","W2","W4","G1","M1"}
    assert (CACHE/"W_progress.pt").exists()
    start=tick()
    e=Engine()
    size=1984
    rows=[r for r in wiki() if r[0]=="train"][:size]
    bs=train.BS
    train.LEVELS["W"][size]="W4b"
    h=train.fit(e,"W",[("W",i,rows[i:i+bs]) for i in range(0,size,bs)],report["config"])
    assert len(h)==size//bs
    prev=report["levels"]["W4"]
    assert sum(r["closed"] for r in h[:prev["steps"]])==prev["groups"]
    report["levels"]["W4b"]=dict(windows=size,steps=len(h),bytes=size*train.N,
        supervised=size*(train.N-train.PREFIX),groups=sum(r["closed"] for r in h),
        full=sum(r["full"] for r in h),cache_hits=sum(r["teacher_cache"] for r in h),
        peak=max(r["peak"] for r in h),seconds=sum(r["seconds"] for r in h),
        gate_s=sum(r["gate"]["time"] for r in h),order_s=sum(r["order"]["time"] for r in h),
        checkpoint_sha256=sha(SAVE/"W4b.pt"))
    report.update(extra_invocation_s=tick()-start,cache_bytes=sum(p.stat().st_size for p in CACHE.glob("*_teacher.pt")))
    write(OUT/"training.json",report)
if __name__=="__main__":
    with train.lock():
        extend()
