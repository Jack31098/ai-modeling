"""Data integrity audit for the locked local run, no model or network access."""
import json
from collections import Counter,defaultdict
from .scale_data import LOCK,LOCAL,read,fingerprint,BOOKS,describe,new_probes as probes_new_scale,SEEDS,SCHEDULE
from .assets import tokenizer
from .fit_data import probes_new
from .controls import pair_inputs
from .scale_data import piece_decoder,RUN,SAVE
from .smoke import OUT,P,S
from .scale_report import audit,summarize


def validate_data():
    design,raw=read(LOCK),read(LOCAL)
    tok=tokenizer()
    dec=piece_decoder(tok)
    assert fingerprint(raw)==design["tokens"]
    prev=read(OUT/"qwen3-b14-r8-fit-20261215.json")["manifest"]
    prior={m["token_sha"] for phase in prev.values() for m in phase}
    prior_books={b["id"]:b["author"] for b in BOOKS}
    prior_books[11]="Lewis Carroll"
    old_wiki={json.loads(line)[1] for line in (OUT.parents[1]/"ffn_gate/results/articles.jsonl").read_text("utf8").splitlines()}
    phases,authors,full,prefix,target,source_ngrams,held_ids={},{},set(),set(),set(),set(),set()
    intervals=defaultdict(list)
    for phase in ("test","val","train"):
        rows=design["manifest"][phase]
        counts=Counter(m["d"] for m in rows)
        assert [counts["G"],counts["W"]]==design["spec"][phase]
        for m,q in zip(rows,raw[phase],strict=True):
            d,doc=m["d"],m["doc"]
            assert phases.setdefault((d,doc),phase)==phase
            if d=="G":
                assert authors.setdefault(prior_books[doc],phase)==phase
                off,j=m["start"]
            else:
                if phase!="train":
                    assert doc not in old_wiki
                off,j=0,m["start"]
            intervals[d,doc,off].append(j)
            assert len(q)==208 and m["sha"]==fingerprint(q)
            assert tuple(q) not in full and tuple(q[P:]) not in target
            full.add(tuple(q))
            prefix.add(tuple(q[:P]))
            target.add(tuple(q[P:]))
            plan=dec(q)
            assert m["n"]==len(plan)<192 and m["plan"]==fingerprint(describe(plan))
            body=tok.decode(q,clean_up_tokenization_spaces=False).encode()
            if phase!="train":
                assert m["sha"] not in prior
                held_ids.update(tuple(q[i:i+16]) for i in range(193))
                source_ngrams.update(body[i:i+64] for i in range(len(body)-63))
            else:
                assert not any(tuple(q[i:i+16]) in held_ids for i in range(193))
                assert not any(body[i:i+64] in source_ngrams for i in range(len(body)-63))
    for spans in intervals.values():
        seq=sorted(spans)
        assert all(b-a>=208 for a,b in zip(seq,seq[1:]))
    for i in range(0,4096,512):
        block=design["manifest"]["train"][i:i+512]
        assert Counter(m["d"] for m in block)==dict(G=48,W=464)
    for i in range(0,4096,4):
        rows=design["manifest"]["train"][i:i+4]
        assert len({m["sha"] for m in rows})==4
    probes=probes_new_scale(tok)
    assert fingerprint(probes)==design["probes"]==fingerprint(raw["probes"])
    old={tuple(q) for _,_,pair in [*probes_new(tok),*pair_inputs(tok)] for q,_,_ in pair}
    new={tuple(q) for _,_,pair in probes for q,_,_ in pair}
    assert len(new)==144 and not old&new
    sizes={len(q) for q in new}
    for q in raw["train"]:
        assert not any(tuple(q[t:t+n]) in new for n in sizes for t in range(len(q)-n+1))
    return dict(unique_windows=len(full),unique_prefixes=len(prefix),unique_suffixes=len(target),
                documents=len(phases),authors=len(authors),probe_prompts=len(new),
                prior_train_exact=sum(fingerprint(q) in prior for q in raw["train"]))


def validate_seed(seed,design):
    import torch
    from safetensors.torch import load_file
    log=read(RUN/f"{seed}.json")
    audit(log,design)
    root=SAVE/str(seed)
    for n in SCHEDULE:
        pair=[]
        for arm in ("add_ce","gate_ce"):
            ck=root/f"{arm}-{n:04}.safetensors"
            from .smoke import digest
            assert digest(ck.read_bytes())==log["snapshots"][str(n)][ck.name]
            weights=load_file(str(ck))
            assert sum(x.numel() for x in weights.values())==24576
            assert all(x.isfinite().all() for x in weights.values())
            pair.append(weights)
        if n==0:
            assert all(torch.equal(x,pair[1][k]) for k,x in pair[0].items())
            assert not pair[0]["U.weight"].any() and not pair[0]["G.weight"].any()
        else:
            assert all(x.norm()>0 for m in pair for x in m.values())
    state=torch.load(root/"resume.pt",map_location="cpu",weights_only=True)
    assert all(int(s["step"])==1024 for o in state["opts"].values() for s in o["state"].values())
    assert state["log"]==log
    for k in ("add_ce","gate_ce"):
        assert all(x["scores"]["rule_mean"]==x["scores"][k] for x in log["validation"]["0"])
    for n in ("128","512","1024"):
        for a,b in zip(log["validation"]["0"],log["validation"][n],strict=True):
            assert a["kv"]==b["kv"]
            assert all(a["scores"][k]==b["scores"][k] for k in ("rule_mean","dense","fixed_mean"))
    summary=read(RUN/"summary.json")["seeds"][str(seed)]
    assert summarize(log,design)==summary
    return dict(seed=seed,optimizer_steps=1024,checkpoints=8,windows=len(log["test"]),
                validation_steps=list(log["validation"]),pairs=len(log["probes"]))


if __name__=="__main__":
    design=read(LOCK)
    print(validate_data())
    for seed in SEEDS:
        if (RUN/f"{seed}.json").exists():
            print(validate_seed(seed,design))
