"""Derive paired means, leave-one-window-out diagnostics and curves without inference."""
import json
from pathlib import Path
from statistics import fmean, median

TAG="qwen3-b14-r8-fit-20261215"
OUT=Path(__file__).parent/"results"
FITS=("add_ce","gate_ce","add_kl","gate_kl")
BASES=("dense","rule_mean","fixed_mean")
ALL=BASES+FITS
PAIRS=[(k,base) for k in FITS for base in ("rule_mean","fixed_mean")]
PAIRS += [("gate_ce","add_ce"),("gate_kl","add_kl"),("gate_kl","gate_ce"),("add_kl","add_ce")]


def averages(rows,field="scores",names=ALL):
    return {k:[fmean(w[field][k][j] for w in rows) for j in (0,1)] for k in names}


def paired(rows,k,ref):
    diff=[[w["scores"][k][j]-w["scores"][ref][j] for j in (0,1)] for w in rows]
    loo={w["key"]:[fmean(x[j] for h,x in enumerate(diff) if h!=i) for j in (0,1)]
         for i,w in enumerate(rows)}
    cols=list(zip(*diff))
    ranges=[[min(z),max(z)] for z in zip(*loo.values())]
    return dict(delta=[fmean(z) for z in cols],wins=[sum(v<0 for v in z) for z in cols],
                median=[median(z) for z in cols],loo_range=ranges,
                both_improve_all_omissions=all(hi<0 for lo,hi in ranges),loo=loo)


def evaluated(rows):
    kv={k:[[sum(w["kv"][k][s][j] for w in rows) for j in range(3)] for s in (0,1)]
        for k in ("dense","compact")}
    domain={d:averages([w for w in rows if w["key"].split("-")[1].startswith(d)]) for d in "GW"}
    return dict(n=len(rows),means=averages(rows),domain=domain,kv=kv,
                paired={k+"-"+ref:paired(rows,k,ref) for k,ref in PAIRS})


def probes(rows):
    out={}
    for task in ("entity","number","role","order","all"):
        cases=[p for p in rows if task in (p["task"],"all")]
        ok=[p for p in cases if min(p["margins"]["dense"])>0]
        out[task]=dict(total=len(cases),qualified=len(ok),
                       both={k:sum(min(p["margins"][k])>0 for p in ok) for k in ALL})
    return out


def summarize(trace):
    blocks={}
    steps=trace["steps"]
    assert len(steps)==32
    for n in (8,16,24,32):
        blocks[str(n)]={k:[fmean(x["arms"][k][metric] for x in steps[n-8:n])
                           for metric in ("kl","ce")] for k in FITS}
    details={}
    for k in FITS:
        norm=[x["arms"][k]["grad"] for x in steps]
        details[k]=dict(min_grad=min(norm),max_grad=max(norm),clipped=sum(x>1 for x in norm),
                        final_grad_VGU=steps[-1]["arms"][k]["grad_VGU"],
                        seconds=sum(x["arms"][k]["seconds"] for x in steps))
    val=trace["validation"]
    test=trace["eval"]
    mina=test["mina"][0]
    return dict(tag=TAG,metrics=["kl","nll"],kv_layout=["lower","upper","total"],
                kv_stages=["prefix","after_15"],online_train_blocks=blocks,
                validation_curve={n:averages(rows) for n,rows in val.items()},
                val_reversed=averages(val["32"],"reversed",FITS),
                val=evaluated(val["32"]),test=evaluated(test["test"]),prior=evaluated(test["prior"]),
                probes=probes(trace["probes"]),mina=dict(scores=mina["scores"],name_nll=mina["name"]),
                fits=details,shared_s=sum(x["shared_s"] for x in steps),
                update_wall_s=sum(x["elapsed_s"] for x in steps),elapsed_s=trace["elapsed_s"],
                peak_allocated=trace["peak_allocated"],peak_reserved=trace["peak_reserved"])


def plot(s):
    """Two small multiples in millinats, relative to the same no-fit control."""
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 460" width="1080" height="460">',
         '<title>Fixed validation set, 16 English windows. Lower is better.</title>',
         '<rect width="1080" height="460" fill="#fafbfc"/>',
         '<g fill="#142c42" font-family="Segoe UI, sans-serif" font-size="16">']
    def label(x,y,t,attrs=""):
        svg.append(f'<text x="{x}" y="{y}" {attrs}>{t}</text>')
    label(46,42,"Qwen3 B14  /  Rank-8 validation curves",'font-size="25" font-weight="bold"')
    label(46,73,"Change from rule mean in millinats per target   ·   16 fixed windows   ·   Lower is better")
    palette=("#135b9d","#b44a12","#135b9d","#b44a12")
    for i,title in enumerate(("Additive CE","Gated CE","Additive CE + KL","Gated CE + KL")):
        x=55+245*i
        dash="8 5" if i>=2 else "none"
        svg.append(f'<path d="M{x} 108h44" stroke="{palette[i]}" stroke-width="3" stroke-dasharray="{dash}"/>')
        label(x+54,114,title)
    for j,title in enumerate(("Teacher KL","True-token NLL")):
        x0=87+514*j
        label(x0,159,title,'font-weight="bold" font-size="19"')
        for t in range(6):
            y=185+40*t
            svg.append(f'<path d="M{x0} {y}h420" stroke="#ced6df"/>')
            label(x0-14,y+5,f"{-t/2:.1f}",'text-anchor="end"')
        for t in range(5):
            label(x0+105*t,410,str(8*t),'text-anchor="middle"')
        label(x0+210,439,"Optimizer update",'text-anchor="middle"')
        for i,k in enumerate(FITS):
            dash="8 5" if i>=2 else "none"
            pts=[]
            for t in range(5):
                v=s["validation_curve"][str(8*t)]
                delta=1000*(v[k][j]-v["rule_mean"][j])
                assert -2.5<=delta<=0
                pts.append(f"{x0+105*t},{185-80*delta:.2f}")
            coords=" ".join(pts)
            svg.append(f'<polyline points="{coords}" stroke="{palette[i]}" stroke-width="3" stroke-dasharray="{dash}" fill="none"/>')
            for pt in pts:
                x,y=pt.split(",")
                fill="white" if i>=2 else palette[i]
                svg.append(f'<circle cx="{x}" cy="{y}" r="4" stroke="{palette[i]}" stroke-width="2" fill="{fill}"/>')
    return "\n".join(svg+["</g>","</svg>",""])


if __name__=="__main__":
    r=json.loads((OUT/(TAG+".json")).read_text("utf8"))
    s=summarize(r)
    target=OUT/(TAG+"-summary.json")
    target.write_text(json.dumps(s,separators=(",",":"),allow_nan=False)+"\n","utf8")
    (OUT/(TAG+"-curves.svg")).write_text(plot(s),"utf8")
    print(s["test"]["means"],s["probes"]["all"])
