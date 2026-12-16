"""Fixed offline splits and new English probe pairs for the bounded rank-8 pilot."""
from itertools import chain
from collections import Counter
import json
from .smoke import dataset, wiki, digest, ids, P, S
from .rules import rules, native_pieces, describe
from .controls import INDICES, pair_inputs
from experiments.ffn_english.data import BOOKS

TAG="qwen3-b14-r8-fit-20261215"
GROUPS=("train","val","test","prior","mina")
TEST={"G":list(range(1,48,4)), "W":list(range(12,24))}
VAL={"G":[0,1,8,9,16,17,24,25],"W":list(range(8))}


def fingerprint(x):
    return digest(json.dumps(x,sort_keys=True,separators=(",",":")).encode())


def probes_new(tok):
    names=[("Fernbrook","Ravenwood"),("Ashcombe","Birchford"),("Greyhaven","Mossbridge"),
           ("Foxglade","Wiltonbury"),("Rivergate","Dalesworth"),("Larchwell","Glenstone")]
    numbers=[("43","78"),("26","59"),("81","34"),("67","95"),("39","62"),("54","17")]
    for task in ("entity","number","role","order"):
        for i,pair in enumerate(numbers if task=="number" else names):
            a,b=pair
            arms=[]
            for reverse in (False,True):
                x,y=(b,a) if reverse else (a,b)
                if task=="entity":
                    text=f"The captain is {x}. The pilot is {y}. The captain is {x}. The captain is"
                elif task=="role":
                    verb="borrowed the book from" if reverse else "lent the book to"
                    text=f"{a} {verb} {b}. The lender was"
                elif task=="order":
                    text=f"The finish order was {y}, {x}. The last to finish was"
                else:
                    text=f"The parcel weighs {x} kg. The parcel weighs {x} kg. The parcel weighs "
                q=ids(tok,text)
                sep="" if task=="number" else " "
                ans=[ids(tok,sep+u) for u in (x,y)]
                assert all(ids(tok,text+sep+u)==q+v for u,v in zip((x,y),ans))
                assert ans[0][0]!=ans[1][0]
                assert sum(r.size>1 for r in rules(native_pieces(tok,q)))>=1
                arms.append((q,ans[0][0],ans[1][0]))
            assert arms[0][1:]==arms[1][1:][::-1]
            yield task,i,arms


def split_data(tok):
    sources={"G":dataset(),"W":list(wiki())}
    authors={b["id"]:b["author"] for b in BOOKS}
    split,by_author={},{}
    items={g:[] for g in GROUPS}
    buckets={}
    for d,src in sources.items():
        for s,doc,_,_ in src:
            assert split.setdefault((d,doc),s)==s
            if d=="G":
                assert by_author.setdefault(authors[doc],s)==s
        for g in GROUPS:
            part=g if g in ("train","val") else "test"
            rows=[x for x in src if x[0]==part]
            take=dict(train=range(len(rows)),val=VAL[d],test=TEST[d],
                      prior=[i for i in INDICES[d] if (d,i)!=("G",8)],
                      mina=[8] if d=="G" else [])[g]
            dest=buckets[g,d]=[]
            for i in take:
                _,doc,off,raw=rows[i]
                try:
                    text=raw.decode("utf8")
                except UnicodeDecodeError:
                    assert g=="train"
                    continue
                seq=ids(tok,text)
                if len(seq)<P+S or any("\u3400"<=c<="\u9fff" for c in text):
                    assert g=="train"
                    continue
                assert tok.decode(seq)==text
                q=seq[:P+S]
                plan=rules(native_pieces(tok,q[:P]))
                meta=dict(key=part+"-"+d+str(i),domain=d,doc=doc,offset=off,sha=digest(raw),
                          token_sha=fingerprint(q),plan_sha=fingerprint(describe(plan)),
                          retained=len(plan),merged=sum(z.size>1 for z in plan))
                dest.append((meta,q,raw))
                if g=="train" and len(dest)==64:
                    break
            assert len(dest)==(64 if g=="train" else len(take))
    for g in GROUPS:
        if g in ("train","val","test"):
            items[g]=list(chain.from_iterable(zip(buckets[g,"G"],buckets[g,"W"],strict=True)))
        else:
            items[g]=buckets[g,"G"]+buckets[g,"W"]
    assert list(map(len,items.values()))==[128,16,24,23,1]
    all_rows=list(chain.from_iterable(items.values()))
    assert len({m["sha"] for m,q,b in all_rows})==len(all_rows)
    assert len({m["token_sha"] for m,q,b in all_rows})==len(all_rows)
    train=items["train"]
    held=all_rows[len(train):]
    assert all(m["merged"]>0 for m,q,b in train)
    # All starting offsets, not only aligned anchors. Include cross-source matches.
    raw64={b[j:j+64] for m,q,b in train for j in range(len(b)-63)}
    tok16={tuple(q[j:j+16]) for m,q,b in train for j in range(len(q)-15)}
    audit=dict(train_shared_doc=len({(m["domain"],m["doc"]) for m,q,b in train}&
                                     {(m["domain"],m["doc"]) for m,q,b in held}),
               raw64_matches=sum(b[j:j+64] in raw64 for m,q,b in held for j in range(len(b)-63)),
               token16_matches=sum(tuple(q[j:j+16]) in tok16 for m,q,b in held for j in range(len(q)-15)),
               exact_suffix_matches=sum(tuple(q[P:]) in tok16 for m,q,b in held))
    assert audit["train_shared_doc"]==audit["exact_suffix_matches"]==0
    probes=list(probes_new(tok))
    prior={tuple(seq) for _,_,pair in pair_inputs(tok) for seq,_,_ in pair}
    new={tuple(seq) for _,_,pair in probes for seq,_,_ in pair}
    assert len(new)==48 and not prior&new
    assert not any(seq==tuple(q[j:j+len(seq)]) for seq in new for m,q,b in train
                   for j in range(len(q)-len(seq)+1))
    audit["documents"]={g:{d:len(set(m["doc"] for m,q,b in rows if m["domain"]==d))
                           for d in sources} for g,rows in items.items()}
    audit["train_sources"]=dict(Counter(x[0]["domain"] for x in train))
    audit["new_probe_duplicates"]=0
    audit["overlap_check"]="Full source blocks and 208 IDs unique. All starts checked for train vs held 64 bytes and 16 IDs."
    audit["book_author_splits_disjoint"]=True
    audit["probe_sha"]=fingerprint(probes)
    manifest={g:[m for m,_,_ in rows] for g,rows in items.items()}
    audit["manifest_sha"]=fingerprint(manifest)
    return {g:[(m,q) for m,q,b in rows] for g,rows in items.items()},probes,audit
