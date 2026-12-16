"""One immutable English-only 1024-step manifest. No network or model calls."""
import json,random,re
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from .assets import ROOT,REV,SHA
from .smoke import OUT, P,S, dataset, ids,digest
from .rules import rules,describe
from .fit_data import fingerprint
from experiments.ffn_english.data import BOOKS,SHA as G_SHA
from experiments.ffn_gate.wiki import articles,FILE,SAVE as SOURCE, OUT as WOUT

TAG="qwen3-b14-ce1024-20261215"
SAVE=ROOT/"models"/TAG
RUN=OUT/TAG
LOCK=RUN/"design.json"
LOCAL=SAVE/"tokens.json"
SEEDS=(120616,120617)
SCHEDULE=(0,128,512,1024)
MIXSEED=6121501
SPEC=dict(tag=TAG,revision=REV,weight_sha=SHA,layout=[P,S],seeds=list(SEEDS),
          steps=list(SCHEDULE),mix_seed=MIXSEED,optimizer="AdamW",lr=.001,decay=0.,
          clip=1.,rank=8,loss="CE only",batch=4,cut=14,train=[384,3712],
          val=[16,32],test=[24,232],cluster_seed=72166,bootstrap_draws=10000,
          primary="paired test gated minus additive NLL, lower is better",
          secondary="forward KL, domain means, equal-domain macro, worst 5%, KL>0.5, NLL excess>0.5",
          test_access="fixed terminal evaluations only; no test tuning",
          second="only after completed first pair, if feasible tonight")
PG11="01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e"


def write(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=True,allow_nan=False,separators=(",",":"))+"\n","utf8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text("utf8"))


def piece_decoder(tok):
    @lru_cache(None)
    def piece(i):
        return tok.decode([i],clean_up_tokenization_spaces=False)
    return lambda q:rules([piece(i) for i in q[:P]])


def new_probes(tok):
    names=[("Thornwick","Lakebury"),("Whitestone","Amberford"),("Dawnridge","Rainford"),
           ("Plumbridge","Marlowe"),("Rockmoor","Highfield"),("Cedarbrook","Briarhill"),
           ("Cliffside","Woodcrest"),("Fairbourne","Rivermere"),("Winterfell","Brookhaven"),
           ("Fleetwood","Ridgeview"),("Hawkridge","Bayshore"),("Eastlake","Greenbank")]
    prompts=[]
    plan=piece_decoder(tok)
    for task in ("entity","number","order"):
        for style in range(2):
            for i,(a,b) in enumerate(names):
                if task=="number":
                    a=str(100+31*i+style*7)
                    b=str(620+29*i+style*3)
                pair=[]
                for x,y in ((a,b),(b,a)):
                    if task=="entity":
                        text=(f"Station: {x}. Junction: {y}. Station: {x}. Junction: {y}. Station:"
                              if not style else f"The hotel is called {x}. The garden is called {y}. The name of the hotel is")
                    elif task=="number":
                        text=(f"Total length: {x} km. Total length: {x} km. Total length: "
                              if not style else f"A weighs {x} kg. B weighs {y} kg. A weighs ")
                    else:
                        text=(f"Race results: first {x}, second {y}. The first runner was"
                              if not style else f"The parade passed {y} and then {x}. The final stop was")
                    q=ids(tok,text)
                    sep="" if task=="number" else " "
                    target,foil=[ids(tok,sep+z) for z in (x,y)]
                    assert ids(tok,text+sep+x)==q+target and ids(tok,text+sep+y)==q+foil
                    assert target[0]!=foil[0] and len(plan(q))<len(q),(text,x,y)
                    pair.append([q,target[0],foil[0]])
                prompts.append([task,style*12+i,pair])
    assert len({tuple(x[0]) for _,_,p in prompts for x in p})==144
    return prompts


def wiki_bodies():
    path=Path.home()/"Downloads"/FILE.replace("20261201","latest")
    source=read(WOUT/"source.json")
    assert digest(path.read_bytes())==source["sha256"]
    old=(SOURCE/"articles.jsonl").read_bytes()
    assert digest(old)==source["manifest_sha256"]
    known={k:s for s,k,*_ in map(json.loads,old.splitlines())}
    seen=set()
    unused,train=[],[]
    for title,page,rev,body in articles(path):
        norm=re.sub(rb"\W+",b"",body.lower())
        tags=(page,title.casefold(),digest(norm),digest(norm[:512]))
        if any(t in seen for t in tags):
            continue
        seen.update(tags)
        if page in known and known[page]!="train":
            continue
        dest=train if page in known else unused
        dest.append((digest(f"ce1024:{page}".encode()),page,rev,body))
    print("Local Wiki unique prior train / never sampled",len(train),len(unused),flush=True)
    return sorted(unused),train,source["sha256"]


def arrange(rows):
    # Each 128-update block has the same domain mix. Matching lengths allow
    # exact physical batching. A residual batch can use multiple short forwards.
    rng=random.Random(MIXSEED)
    g,w=rows
    rng.shuffle(g)
    rng.shuffle(w)
    batches=[]
    for n in range(8):
        pool=defaultdict(list)
        for record in g[48*n:48*(n+1)]+w[464*n:464*(n+1)]:
            pool[record[0]["n"]].append(record)
        tail=[]
        chunk=[]
        for group in pool.values():
            rng.shuffle(group)
            while len(group)>=4:
                chunk.append([group.pop() for _ in range(4)])
            tail.extend(group)
        tail.sort(key=lambda x:x[0]["n"])
        chunk.extend(tail[i:i+4] for i in range(0,len(tail),4))
        rng.shuffle(chunk)
        assert len(chunk)==128 and all(len(x)==4 for x in chunk)
        batches.extend(chunk)
    return [x for batch in batches for x in batch]


def build(tok):
    g=dataset()
    dec=piece_decoder(tok)
    prompts=new_probes(tok)
    old=read(OUT/"qwen3-b14-r8-fit-20261215.json")["manifest"]
    prior={m["token_sha"] for part in old.values() for m in part}
    novel,wt,whash=wiki_bodies()
    authors={b["id"]:b["author"] for b in BOOKS}
    authors[11]="Lewis Carroll"
    held16,held64,targets,all_ids=set(),set(),set(),set()
    rejected=Counter()
    def take(phase,d,doc,off,seq,rev=0):
        if len(seq)!=P+S:
            return
        text=tok.decode(seq,clean_up_tokenization_spaces=False)
        if "\ufffd" in text or re.search(r"[\u3400-\u9fff]",text):
            return
        sha=fingerprint(seq)
        if sha in all_ids or tuple(seq[P:]) in targets or (phase!="train" and sha in prior):
            return
        plan=dec(seq)
        if not any(r.size>1 for r in plan):
            return
        raw=text.encode()
        if phase=="train":
            if (any(tuple(seq[k:k+16]) in held16 for k in range(len(seq)-15)) or
                any(raw[k:k+64] in held64 for k in range(len(raw)-63))):
                rejected["overlap"]+=1
                return
        else:
            held16.update(tuple(seq[k:k+16]) for k in range(len(seq)-15))
            held64.update(raw[k:k+64] for k in range(len(raw)-63))
        targets.add(tuple(seq[P:]))
        all_ids.add(sha)
        return (dict(d=d,doc=doc,rev=rev,start=off,sha=sha,n=len(plan),plan=fingerprint(describe(plan))),seq)

    val,test,books=[],[],defaultdict(list)
    testg=[x for x in g if x[0]=="test"]
    valg=[x for x in g if x[0]=="val"]
    for phase,src,indices,dest in (("test",testg,[i for i in range(48) if i%4 in (2,3)],test),
                                   ("val",valg,[i for i in range(32) if i%8 in (4,5,6,7)],val)):
        for i in indices:
            _,doc,off,raw=src[i]
            q=ids(tok,raw.decode("utf8","ignore"))
            for start in range(len(q)-P-S+1):
                item=take(phase,"G",doc,[off,start],q[start:start+P+S])
                if item:
                    dest.append(item)
                    break
            else:
                raise ValueError((phase,i))
    # Only pages absent from every earlier article manifest can enter held-outs.
    for phase,n,dest in (("test",232,test),("val",32,val)):
        cnt=0
        while cnt<n:
            _,doc,rev,body=novel.pop()
            seq=ids(tok,body.decode())
            for i in range(0,len(seq)-P-S+1,P+S):
                item=take(phase,"W",doc,i,seq[i:i+P+S],rev)
                if item:
                    dest.append(item)
                    cnt+=1
                    break
    for s,doc,off,raw in g:
        if s=="train":
            books[doc].append((off,ids(tok,raw.decode("utf8","ignore"))))
    pg=(ROOT/"models/word-boundary-sources/pg11.txt").read_bytes()
    assert digest(pg)==PG11
    text=" ".join(pg.decode("utf8").split("*** START OF")[1].split("*** END OF")[0].splitlines()[30:])
    books[11]=[(0,ids(tok," ".join(text.split())))]
    gt=[]
    # Round robin on all 17 training books. Each input ID belongs to at most one window.
    def book_candidates(doc):
        for off,q in books[doc]:
            for j in range(0,len(q)-P-S+1,P+S):
                yield off,j,q[j:j+P+S]
    gen={doc:book_candidates(doc) for doc in books}
    while len(gt)<384:
        old_n=len(gt)
        for doc,stream in gen.items():
            for off,j,q in stream:
                item=take("train","G",doc,[off,j],q)
                if item:
                    gt.append(item)
                    break
            if len(gt)==384:
                break
        assert len(gt)>old_n
    wt=sorted(wt+novel)
    wtrows=[]
    # One per eligible page first, then a second disjoint 208-ID span when needed.
    enc=[]
    for _,doc,rev,body in wt:
        seq=ids(tok,body.decode())
        enc.append((doc,rev,seq))
    for j in range(0,10*(P+S),P+S):
        for doc,rev,seq in enc:
            item=take("train","W",doc,j,seq[j:j+P+S],rev)
            if item:
                wtrows.append(item)
            if len(wtrows)==3712:
                break
        if len(wtrows)==3712:
            break
    assert len(wtrows)==3712
    datasets=dict(train=arrange((gt,wtrows)),val=val,test=test)
    manifest={k:[m for m,q in rows] for k,rows in datasets.items()}
    raw={k:[q for m,q in rows] for k,rows in datasets.items()}
    docs,auth={},{}
    audit={}
    for part,rows in datasets.items():
        for m,q in rows:
            assert docs.setdefault((m["d"],m["doc"]),part)==part
            if m["d"]=="G":
                assert auth.setdefault(authors[m["doc"]],part)==part
        audit[part]=dict(windows=len(rows),docs={d:len({m["doc"] for m,q in rows if m["d"]==d}) for d in "GW"},
            prior_pilot_ids=sum(m["sha"] in prior for m,q in rows),
            distinct_vocab_ids=len({i for m,q in rows for i in q}),unique_targets=len({i for m,q in rows for i in q[P:]}),
            g_counts=dict(Counter(str(m["doc"]) for m,q in rows if m["d"]=="G")),
            w_windows_per_doc=dict(Counter(str(n) for n in Counter(m["doc"] for m,q in rows if m["d"]=="W").values())))
    assert len(targets)==len(all_ids)==4400
    raw["mina"]=ids(tok,testg[8][3].decode())[:P+S]
    assert fingerprint(raw["mina"])==old["mina"][0]["token_sha"]
    raw["probes"]=prompts
    design=dict(spec=SPEC,source_sha=[G_SHA,PG11,whash],audit=audit,skipped=dict(rejected),
                manifest=manifest,probes=fingerprint(prompts),tokens=fingerprint(raw))
    return design,raw


def prepare(tok):
    RUN.mkdir(parents=True,exist_ok=True)
    SAVE.mkdir(parents=True,exist_ok=True)
    if not LOCK.exists() or not LOCAL.exists():
        design,raw=build(tok)
        if LOCK.exists():
            assert design==read(LOCK)
        write(LOCAL,raw)
        if not LOCK.exists():
            write(LOCK,design)
    design,raw=read(LOCK),read(LOCAL)
    assert design["spec"]==SPEC and design["tokens"]==fingerprint(raw)
    print("Locked",digest(LOCK.read_bytes()),design["audit"],flush=True)
    return design,raw


if __name__=="__main__":
    from .assets import tokenizer
    prepare(tokenizer())
