"""Frozen English B14 screen. All span choices consume the prefix only."""
from collections import Counter
from .assets import torch
from .rules import CAP, Row, validate, rules, native_pieces
from .smoke import dataset, wiki, digest, ids, probes, P, S

ARMS=("dense","rule_mean","fixed_mean","plus","minus")
EXTRA=("keep_mina","placebo")
GAIN=1/8
NAME=(2,20,62,75)
PLACEBO=(9,47,73,124)
REPAY=(6,24,43,88)
INDICES={"G":list(range(0,48,4)), "W":list(range(12))}


def windows(tok):
    for domain,src in (("G",dataset()),("W",wiki())):
        rows=[r for r in src if r[0]=="test"]
        for i in INDICES[domain]:
            _,doc,offset,block=rows[i]
            text=block.decode("utf8")
            seq=ids(tok,text)
            assert tok.decode(seq)==text and len(seq)>=P+S
            assert not any("\u3400"<=ch<="\u9fff" for ch in text)
            yield dict(key=domain+str(i),doc=doc,offset=offset,sha=digest(block)),seq[:P+S]


def relocate(plan,pieces,arm):
    """G8 only. Matched 4 x two-token transfers with the same four repayments."""
    assert arm in EXTRA and len(pieces)==P
    by={r.first:r for r in plan}
    for indices,names in ((NAME,["Mina"]*4),(PLACEBO,["Good-night","Good-night","dearest","proverbs"])):
        for i,name in zip(indices,names,strict=True):
            assert by[i].size==2 and by[i].kind=="word"
            assert "".join(pieces[i:i+2]).strip()==name
    for i,words in zip(REPAY,("must stop","for my","is a","for your"),strict=True):
        assert all(by[j].size==1 and by[j].kind=="word" for j in (i,i+1))
        assert "".join(pieces[i:i+2]).strip()==words
    keep=NAME if arm=="keep_mina" else PLACEBO
    # Choices are released together at the accepted seam. Never backdate them.
    out=[]
    for r in plan:
        i=r.first
        if i in keep:
            out.extend(Row(j,j,P-1,"protected") for j in (i,i+1))
        elif i in REPAY:
            out.append(Row(i,i+1,P-1,"repay"))
        elif i-1 not in REPAY:
            out.append(Row(i,r.anchor,P-1,r.kind))
    validate(out,P)
    assert Counter(r.size for r in out)==Counter(r.size for r in plan)
    assert out[-1].kind=="tail" and out[-1].size==1
    return out


def coefficients(m,gain):
    # L1 normalization keeps the total absolute perturbation constant.
    d=[2*i+1-m for i in range(m)]
    norm=sum(map(abs,d)) or 1
    return [1/m+gain*x/norm for x in d]


def matrix(plan,gain):
    # Same temporary and one matmul for all gains. Never store the moment in KV.
    lut={m:torch.tensor(coefficients(m,gain),dtype=torch.float32) for m in range(1,CAP+1)}
    w=torch.zeros((len(plan),plan[-1].anchor+1),dtype=torch.float32)
    for i,r in enumerate(plan):
        w[i,r.first:r.anchor+1]=lut[r.size]
    return w


def gain_for(arm):
    return {"plus":GAIN,"minus":-GAIN}.get(arm,0.)


def pair_inputs(tok):
    """Keep the 12 original pairs, append four per target category, no filtering here."""
    for task,batch in probes(tok):
        yield "original",{"repeated_entity":"entity","number_unit":"number"}.get(task,task),batch
    names=(("Hazelcroft","Maplebeck"),("Silvermere","Pinehaven"),
           ("Rosecastle","Oakborough"),("Westbridge","Northvale"))
    numbers=(("37","82"),("64","29"),("58","91"),("73","46"))
    for task in ("entity","number","role","order"):
        for a,b in numbers if task=="number" else names:
            batch=[]
            for swap in (False,True):
                x,y=(b,a) if swap else (a,b)
                if task=="entity":
                    prompt=f"Red key: {x}. Blue key: {y}. Red key: {x}. Blue key: {y}. Red key:"
                elif task=="number":
                    prompt=f"Box A: {x} kg. Box B: {y} kg. Box A: "
                elif task=="role":
                    # Same surface order of the names, opposite semantic roles.
                    action="received a letter from" if swap else "sent a letter to"
                    prompt=f"{a} {action} {b}. The sender was"
                else:
                    prompt=f"The arrivals, in order, were {y}, then {x}. The second arrival was"
                seq=ids(tok,prompt)
                sep="" if prompt.endswith(" ") else " "
                targets=[]
                for answer in (x,y):
                    suffix=ids(tok,sep+answer)
                    assert ids(tok,prompt+sep+answer)==seq+suffix
                    targets.append(suffix[0])
                assert targets[0]!=targets[1]
                assert len(rules(native_pieces(tok,seq)))<len(seq)
                batch.append((seq,*targets))
            assert batch[0][1:]==batch[1][1:][::-1]
            yield "added",task,batch
