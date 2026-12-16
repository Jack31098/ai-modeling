"""Render paired checkpoint deltas with validation document resampling intervals."""
from .scale_report import RUN,read
import math


def chart(results):
    seeds=results["seeds"]
    colors=["#145f8e","#bd5424"]
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 540" width="1140" height="540">',
         '<title>B14 validation. Paired gated minus additive losses at measured checkpoints</title>',
         '<rect width="1140" height="540" fill="#fbfcff"/>',
         '<g fill="#152e42" font-size="15" font-family="Segoe UI, sans-serif">']
    def text(x,y,s,attr=""):
        out.append(f'<text x="{x}" y="{y}" {attr}>{s}</text>')
    def line(x,y,u,v,color,width=1):
        out.append(f'<path d="M{x:.1f} {y:.1f} L{u:.1f} {v:.1f}" stroke="{color}" stroke-width="{width}"/>')
    text(36,44,"B14   /   Did the validation curves cross?",'font-size="27" font-weight="bold"')
    text(36,77,"Gated minus additive loss, millinats per target. Negative values favor the gate.")
    for i,seed in enumerate(seeds):
        x=756+i*174
        line(x,54,x+27,54,colors[i],4)
        text(x+35,59,"Seed "+seed)
    for j,title in enumerate(("True-token NLL","Forward teacher KL")):
        metric=1-j
        x=90+552*j
        text(x,125,title,'font-size="19" font-weight="bold"')
        limit=5*math.ceil(max(abs(v)*1000 for s in seeds.values() for rec in s["val_paired"].values()
                              for v in rec["ci95"][metric])/5)
        def y(v):
            return 288-132*1000*v/limit
        for k in (-1,-.5,0,.5,1):
            p=y(k*limit/1000)
            line(x,p,x+422,p,"#879fb4" if k==0 else "#d9e1ea",1.5 if k==0 else 1)
            text(x-13,p+5,f"{k*limit:g}",'text-anchor="end"')
        for step in (0,128,512,1024):
            x0=x+step*412/1024
            text(x0,448,str(step),'text-anchor="middle"')
        text(x+211,478,"Optimizer updates",'text-anchor="middle"')
        for i,s in enumerate(seeds.values()):
            last=(x,y(0))
            for step in (128,512,1024):
                base=x+step*412/1024
                xp=base+(i-.5)*10
                p=s["val_paired"][str(step)]
                val=y(p["delta"][metric])
                a,b=map(y,p["ci95"][metric])
                color=colors[i]
                line(*last,base,val,color,2)
                line(xp,a,xp,b,color,1.5)
                for y1 in (a,b):
                    line(xp-4,y1,xp+4,y1,color,1.5)
                out.append(f'<circle cx="{base:.1f}" cy="{val:.1f}" r="4.6" fill="{color}"/>')
                last=(base,val)
        out.append(f'<circle cx="{x}" cy="288" r="4" fill="#334555"/>')
    text(36,520,"48 validation windows from 36 documents. Whiskers show 95% paired document-bootstrap intervals, offset for visibility.")
    return "\n".join(out+["</g>","</svg>",""])


if __name__=="__main__":
    import xml.etree.ElementTree as ET
    svg=chart(read(RUN/"summary.json"))
    ET.fromstring(svg)
    (RUN/"validation.svg").write_text(svg,"utf8")
