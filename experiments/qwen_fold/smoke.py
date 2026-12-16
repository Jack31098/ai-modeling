"""Bounded, offline, batch-one Qwen3 folding smoke. No training or generation."""
import argparse
import hashlib
import json
import time

from .assets import (DIR,SHA,REV,REPO,TOK,torch,transformers,tokenizer,network,weight_file)
from .rules import rules,fixed,dense,describe,native_pieces,CAP
from .path import CUT,LAYERS,METHODS,prefill,lower,resume,kv_control,parity,inventory,tensors
from experiments.ffn_english.data import dataset
from experiments.ffn_gate.wiki import wiki
from experiments.ffn_gate.train import lock   # reuse GPU lock only

P,S=192,16
BASE="qwen3-english-b14-20261215"
OUT=DIR/"results"
OUT.mkdir(exist_ok=True)
ARMS=("dense",)+METHODS


def dump(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=1)+"\n","utf8")
    tmp.replace(path)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def ids(tok,text):
    return tok.encode(text,add_special_tokens=False)


def gpu(values):
    return torch.tensor([values],device="cuda",dtype=torch.long)


def corpus(tok):
    prev=json.loads((DIR.parent/"ffn_gate/results/causal4-m1-20261215.json").read_text("utf8"))
    sets={k:[v for v in source if v[0]=="test"] for k,source in (("G",dataset()),("W",wiki()))}
    for row in prev["rows"][:4]:
        src,i=row["source"],row["index"]
        data=sets[src][i][3]
        assert digest(data)==row["sha"]
        text=data.decode("utf8")
        assert not any("\u3400"<=ch<="\u9fff" for ch in text)
        tokens=ids(tok,text)
        assert len(tokens)>=P+S and tok.decode(tokens)==text
        yield dict(source=src,index=i,sha=row["sha"]),tokens[:P+S]


def metrics(y,teacher,truth):
    log=y.double().log_softmax(-1)
    kl=(teacher.exp()*(teacher-log)).sum(-1)
    nll=-log.gather(-1,truth[...,None]).squeeze(-1)
    return dict(kl=float(kl.mean()),nll=float(nll.mean()),first_kl=float(kl[0,0]),
                after_first_kl=float(kl[:,1:].mean()),after_first_nll=float(nll[:,1:].mean()))


def score_window(net,tok,meta,tokens,structural):
    x=gpu(tokens[:P])
    plan=rules(native_pieces(tok,tokens[:P]))
    matched=fixed(plan)
    base=lower(net,x)
    report=dict(**meta,rule_rows=describe(plan),fixed_rows=describe(matched),
                original_tokens=P,prefix_rows=len(plan),max_group=max(r.size for r in plan),
                tail=sum(r.kind=="tail" for r in plan),
                suffix_indices=[P,P+S-2],targets=[P,P+S-1],arms={})
    for name in ARMS:
        selected=dense(P) if name=="dense" else matched if name=="fixed_mean" else plan
        pref=kv_control(net,original,selected) if name=="kv_aligned" else prefill(net,base,selected,name)
        if name=="dense":
            original=pref
        row_count=len(selected)
        before=inventory(pref.cache,P,row_count)
        assert pref.n==P and pref.rows==row_count
        assert set(pref.projected)=={P if name=="kv_aligned" else row_count}
        terms=dict(upper_projected=pref.projected,kv_before=before,
                   physical_next=row_count,logical_next=P,upper_rows=row_count)
        # Neither grouping nor prefix inference receives a future input ID.
        y,after=resume(net,pref,gpu(tokens[P:-1]))
        terms["kv_after"]=inventory(after,P+S-1,row_count+S-1)
        assert all(torch.equal(a,b[:,:,:a.size(2)]) for old,new in
                   zip(tensors(pref.cache),tensors(after)) for a,b in zip(old,new))
        prediction=torch.cat((pref.logits,y),1)
        assert prediction.shape==(1,S,net.config.vocab_size) and prediction.isfinite().all()
        if not structural:
            if name=="dense":
                teacher=prediction.double().log_softmax(-1)
            terms["quality"]=metrics(prediction,teacher,gpu(tokens[P:]))
        report["arms"][name]=terms
    return report


def branch_check(net,tok):
    # The common IDs are accepted once. Neither alternative may change logits
    # predicting the branch byte/token. No earlier output is ever reissued.
    common=ids(tok,"The 2024 parcel weighed 12")
    unit,period=ids(tok," kg"),ids(tok,".")
    assert len(unit)==len(period)==1 and common[-2:]==ids(tok,"12")
    k=len(common)
    plan=lambda seq:rules(native_pieces(tok,seq))
    opened=plan(common)
    assert [r.kind for r in opened[-2:]]==["tail","tail"]
    u=plan(common+unit+period)
    p=plan(common+period)
    ur=next(r for r in u if r.first==k-2)
    pr=next(r for r in p if r.first==k-2)
    assert (ur.anchor,ur.reveal,ur.kind)==(k,k,"unit")
    assert (pr.anchor,pr.reveal,pr.kind)==(k-1,k,"number")
    start=common[:-2]
    a=plan(start)
    assert len(a)<len(start)
    base=lower(net,gpu(start))
    report=dict(accepted_ids=common,unit_id=unit[0],punctuation_id=period[0],
                before=describe(opened),unit_then_period=describe(u),punctuation=describe(p),
                decision_position=k,checks={})
    for name in ("rule_last","rule_mean","rule_recency","rule_mean_mass"):
        c=prefill(net,base,a,name)
        one,_=resume(net,c,gpu(common[-2:]+unit))
        two,_=resume(net,c,gpu(common[-2:]+period))
        before=float((one[:,:2]-two[:,:2]).abs().max())
        later=float((one[:,2]-two[:,2]).abs().max())
        assert before<1e-5 and later>1e-5
        report["checks"][name]=dict(before_reveal_max_abs=before,after_reveal_max_abs=later)
    return report


def probes(tok):
    # Compare the first distinct native token of the two candidate completions.
    # The split names force a real fold on the evidence in both directions.
    names=(("Alderwick","Brambleton"),("Copperford","Duneshire"),("Emberbrook","Frosthill"))
    forms={
       "position":("The stops are {a}, Hill, then {b}. The first stop is",False),
       "repeated_entity":("{a} took the blue key. {b} took the green key. {a} kept the blue key. The blue key was kept by",False),
       "number_unit":("Parcel X weighs {a}2 kg. Parcel Y weighs {b}2 kg. The weight of parcel Y is ",True),
       "order":("Runner {a} finished before runner {b}. The runner who finished second was",True)}
    for task,(template,second) in forms.items():
        for pair in ("37","46","58") if task=="number_unit" else names:
            batch=[]
            for a,b in (pair,pair[::-1]):
                prompt=template.format(a=a,b=b)
                lead="" if prompt.endswith(" ") else " "
                y,alt=(b,a) if second else (a,b)
                target,foil=ids(tok,lead+y),ids(tok,lead+alt)
                assert target[0]!=foil[0]
                seq=ids(tok,prompt)
                assert ids(tok,prompt+lead+y)==seq+target and ids(tok,prompt+lead+alt)==seq+foil
                assert len(rules(native_pieces(tok,seq)))<len(seq)
                batch.append((seq,target[0],foil[0]))
            yield task,batch


def pair_test(net,tok):
    report=[]
    for task,batch in probes(tok):
        margins={k:[] for k in ARMS if k!="kv_aligned"}
        saved=[]
        for seq,y,alt in batch:
            base=lower(net,gpu(seq))
            ref=prefill(net,base,dense(len(seq)),"dense")
            margins["dense"].append(float(ref.logits[0,0,y]-ref.logits[0,0,alt]))
            saved.append((seq,y,alt,base))
        ok=min(margins["dense"])>0
        if ok:
            for seq,y,alt,base in saved:
                rows=rules(native_pieces(tok,seq))
                for name in margins:
                    if name!="dense":
                        pred=prefill(net,base,fixed(rows) if name=="fixed_mean" else rows,name)
                        margins[name].append(float(pred.logits[0,0,y]-pred.logits[0,0,alt]))
        report.append(dict(task=task,qualified=ok,margins=margins,
                           candidates=[[y,alt] for _,y,alt in batch]))
    return dict(total=len(report),qualified=sum(p["qualified"] for p in report),pairs=report,
                both={k:sum(r["qualified"] and min(r["margins"][k])>0 for r in report)
                      for k in report[0]["margins"]})


def summarize(records,structural):
    result={}
    for key in ARMS:
        arms=[r["arms"][key] for r in records]
        before=[sum(a["kv_before"][i] for a in arms) for i in range(3)]
        row=dict(kv_bytes=before,prefill_rows=sum(a["upper_projected"][0] for a in arms),
                 retained_rows=sum(a["upper_rows"] for a in arms))
        if not structural:
            row.update({k:sum(a["quality"][k] for a in arms)/len(arms) for k in arms[0]["quality"]})
        result[key]=row
    return result


def verify(report,structural):
    assert report["structure_only"]==structural and report["revision"]==REV
    assert len(report["windows"])==4
    assert report["summary"]==summarize(report["windows"],structural)
    for r in report["windows"]:
        assert len(r["rule_rows"])==len(r["fixed_rows"])==r["prefix_rows"]
        for k,a in r["arms"].items():
            n=P if k=="dense" else r["prefix_rows"]
            assert a["kv_before"]==[14*8192*P,14*8192*n,14*8192*(P+n)]
            assert a["logical_next"]==P and a["physical_next"]==n
            assert ("quality" in a)!=structural
    assert ("semantic_pairs" in report)!=structural


def run(structural):
    tag=BASE+("-structure-only" if structural else "")
    out=OUT/(tag+".json")
    if out.exists():
        report=json.loads(out.read_text("utf8"))
        verify(report,structural)
        print("Verified saved report",tag)
        return
    path=None if structural else weight_file()
    tok=tokenizer()
    data=list(corpus(tok))
    assert len(list(probes(tok)))==12
    torch.set_num_threads(6)
    start=time.monotonic()
    net=network(path,structure_only=structural)
    with torch.inference_mode():
        report=dict(run=tag,structure_only=structural,repo=REPO,revision=REV,
                    trained_sha=None if structural else SHA,tokenizer_git_ids=TOK,
                    weights="random seed 120615, shape tests only" if structural else "pinned official base",
                    torch=str(torch.__version__),transformers=transformers.__version__,
                    device=torch.cuda.get_device_name(),dtype="float32",cap=CAP,cut=CUT,
                    lower=[0,CUT-1],upper=[CUT,LAYERS-1],windows=[],
                    layout=["lower","upper","total"],row_fields=["first","anchor","reveal","kind"])
        report["parity"]=parity(net,gpu(data[0][1][:40]))
        print("Native parity",report["parity"],flush=True)
        report["branch"]=branch_check(net,tok)
        for meta,tokens in data:
            r=score_window(net,tok,meta,tokens,structural)
            report["windows"].append(r)
            print(meta["source"],meta["index"],r["prefix_rows"],flush=True)
        if not structural:
            report["semantic_pairs"]=pair_test(net,tok)
        report["summary"]=summarize(report["windows"],structural)
        torch.cuda.synchronize()
        report.update(elapsed_s=time.monotonic()-start,peak_tensor_bytes=torch.cuda.max_memory_allocated())
    verify(report,structural)
    dump(out,report)
    print(tag,report["elapsed_s"],report["summary"]["rule_mean"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--structure-only",action="store_true",help="random initialization, no trained-model scores")
    mode.add_argument("--screen",action="store_true",help="frozen B14 paired operator and entity controls")
    mode.add_argument("--fit-r8",action="store_true",help="bounded four-arm B14 merge-only pilot")
    mode.add_argument("--scale-ce",type=int,choices=(120616,120617),help="paired B14 CE-only run")
    args=parser.parse_args()
    with lock():
        try:
            if args.scale_ce:
                from .scale import execute
                execute(args.scale_ce)
            elif args.fit_r8:
                from .fit import run_fit
                run_fit()
            elif args.screen:
                from .screen import run_screen
                run_screen()
            else:
                run(args.structure_only)
        except FileNotFoundError as exc:
            parser.exit(2,str(exc)+"\n")
