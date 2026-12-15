"""Find a separate middle-slot diagnostic by varying neutral padding only."""
from .path import OUT,write,RUN
from .pairs import pairs,audit,sha256
from experiments.ffn_english.backbone import torch,model,prepare

def padded(r,k):
    # Replace k bytes of background by a short neutral header of the same size.
    s=r["prefix"]
    hdr=b" "*k
    pos=s.find(b"\n\nRecord")
    base=s[:pos-k]
    if k and not base.endswith(b" "):
        base=base.rsplit(b" ",1)[0].ljust(len(base))
    x=hdr+base+s[pos:]
    assert len(x)==len(s) and x[pos:]==s[pos:]
    return dict(r,task="aligned",prefix=x,sha=sha256(x).hexdigest(),header=k)

def aligned():
    import json
    opts=json.loads((OUT/"alignment.json").read_text("utf8"))
    return [padded(r,opts["headers"][str(r["pair"])]) for r in pairs()
            if str(r["pair"]) in opts["headers"]]

def find():
    torch.set_num_threads(4)
    w=model("cpu").w
    rows=[r for r in pairs() if r["task"]=="initials"]
    selected={}
    tried=[]
    for k in range(1,33):
        probe=[padded(r,k) for r in rows if r["pair"] not in selected]
        if not probe:
            break
        tried.append(k)
        for i in range(0,len(probe),4):
            sub=probe[i:i+4]
            st=prepare(w,torch.tensor([list(r["prefix"]) for r in sub]))
            a=audit((*st,None),sub)
            for n in range(0,len(sub),2):
                if all(p["covered"] and p["same_block"] and [t%4 for t in p["first_eligible"]]==[1,2] for p in a[n:n+2]):
                    selected[sub[n]["pair"]]=k
        print(k,selected)
    write(OUT/"alignment.json",dict(run=RUN,headers=selected,attempts=tried,selection="routing only, CPU FP32, no target scores"))
if __name__=="__main__":
    find()
