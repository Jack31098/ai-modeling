"""Plot held-out scores with each dataset's two frozen references in the panel."""
from .wiki import OUT
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json,math

def plot(q,path):
    s=2
    w,h=1600,1090
    im=Image.new("RGB",(w*s,h*s),"#f5f6f2")
    d=ImageDraw.Draw(im)
    navy="#112a39"
    gray="#455f6d"
    faint="#dbe3e5"
    def mul(t):
        return tuple(round(x*s) for x in t)
    def label(x,y,text,size=21,c=navy,bold=False,a="lm"):
        file=Path("C:/Windows/Fonts")/("segoeuib.ttf" if bold else "segoeui.ttf")
        font=ImageFont.truetype(str(file) if file.exists() else "DejaVuSans.ttf",size*s)
        d.text(mul((x,y)),text,c,font=font,anchor=a)
    def line(x,y,u,v,c,width=2):
        d.line(mul((x,y,u,v)),fill=c,width=round(width*s))
    methods=[("gate","Mean gate","#1e63a5"),("order","Ordered gate","#007663"),("shuffle","Shuffled sketch","#bb5818")]
    def marker(x,y,k,c):
        b=7
        if k=="gate":
            d.ellipse(mul((x-b,y-b,x+b,y+b)),fill=c)
        elif k=="order":
            d.rectangle(mul((x-b,y-b,x+b,y+b)),fill=c)
        else:
            d.polygon([mul((x-b-2,y+b)),mul((x+b+2,y+b)),mul((x,y-b-2))],fill=c)
    label(54,52,"Does block order improve the suffix prediction?",40,bold=True)
    label(56,112,"Frozen B ×0.25  /  26 shared FFN updates  /  128 scored bytes after a 1,024-byte prefix",24,gray)
    for j,(k,n,c) in enumerate(methods):
        x=59+j*310
        line(x,169,x+56,169,c,3)
        marker(x+28,169,k,c)
        label(x+70,169,n,23,c,True)
    label(1540,169,"Lower is better   ·   nats per byte",21,gray,a="rm")
    for i,(corpus,desc) in enumerate([("G","Gutenberg"),("W","Wikipedia")]):
        for j,(metric,m) in enumerate([("kl","Teacher KL"),("nll","True-byte NLL")]):
            x=46+766*i
            y=213+385*j
            d.rounded_rectangle(mul((x,y,x+740,y+364)),radius=15*s,fill="white")
            label(x+29,y+37,desc+"   /   "+m,27,bold=True)
            label(x+29,y+80,"No compensation  %.4f       Merged B  %.4f"%(q[corpus]["raw"][metric],q[corpus]["B"][metric]),21,gray)
            curves={k:[q[corpus][f"W{scale}_{k}"][metric] for scale in [1,2,4,"4b"]] for k,n,c in methods}
            vals=sum(curves.values(),[])
            margin=max((max(vals)-min(vals))*.12,.00002)
            lo,hi=min(vals)-margin,max(vals)+margin
            step=next(t for t in [.001,.002,.003,.004,.005,.006,.007,.008,.009,.01,.012,.015,.02,.025,.05] if math.floor(lo/t)*t+4*t>=hi)
            lo=math.floor(lo/step)*step
            hi=lo+4*step
            xs=[x+160,x+325,x+490,x+652]
            d.rectangle(mul((x+572,y+112,x+711,y+349)),fill="#f0f3f5")
            for t in range(5):
                yy=y+120+t*45
                line(x+125,yy,x+695,yy,faint,1)
                label(x+110,yy,f"{hi-(hi-lo)*t/4:.3f}",19,gray,a="rm")
            for tx,n in zip(xs,["1×","2×","4×","5.17×"]):
                label(tx,y+329,n,21,gray,True,"mm")
            for k,n,c in methods:
                ys=[y+120+180*(hi-v)/(hi-lo) for v in curves[k]]
                for u,v in zip(range(3),range(1,4)):
                    if k=="shuffle":
                        for z in range(0,18,2):
                            xy=lambda r: (xs[u]+(xs[v]-xs[u])*r/18,ys[u]+(ys[v]-ys[u])*r/18)
                            line(*xy(z),*xy(z+1),c,2)
                    else:
                        line(xs[u],ys[u],xs[v],ys[v],c,3)
                for xx,yy in zip(xs,ys):
                    marker(xx,yy,k,c)
    label(55,1010,"Training on nested Wiki articles   ·   1× = 442,368 input bytes   ·   48 fixed test windows per domain",22,gray)
    label(55,1050,"Shading marks the extra block-count check. Panel scales vary. Fine residuals and keys/values remain available.",21,gray)
    im.resize((w,h),Image.Resampling.LANCZOS).save(path)

if __name__=="__main__":
    plot(json.loads((OUT/"summary.json").read_text("utf8"))["quality"],OUT/"curves.png")
