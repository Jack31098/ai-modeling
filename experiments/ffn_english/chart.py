"""Plot the two evaluations on different scales. Pillow and Microsoft YaHei."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).parent/"results"
data=json.loads((ROOT/"summary.json").read_text("utf8"))
scores=data["full"]
assert data["selected"]["B"]["row"]=="B_quarter"
img=Image.new("RGB",(1600,860),"#ffffff")
g=ImageDraw.Draw(img)
ink="#152D40"
gray="#546878"
teal="#037D77"
orange="#BE5429"
baseline="#73879C"

def label(x,y,s,size=23,c=ink,anchor="lm",bold=False):
    font=ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc",size)
    g.text((x,y),s,font=font,fill=c,anchor=anchor)

label(58,60,"五种 FFN 补偿在单层和连续 26 层中的表现",38,bold=True)
label(60,115,"H-Net 874M   /   英文留出集 6 本书   /   两项指标均越低越好",24,gray)
label(356,185,"局部相对平方误差",26,bold=True)
label(913,185,"后续字节 KL（nat/byte）",26,bold=True)
label(356,229,"每层独立，同用教师输入",20,gray)
label(913,229,"连续替换，48 个窗口均值",20,gray)
entries=[("raw","无补偿"),("fixed","固定偏置"),("A","A   SiLU 适配器"),("B","B   复用门控激活"),
         ("C","C   乘性交互"),("D","D   门控统计"),("E","E   跨层状态"),("B_quarter","B   25% 补偿")]
for i,(key,title) in enumerate(entries):
    y=297+i*61
    if i==7:
        g.rounded_rectangle((41,y-29,1557,y+30),9,fill="#EAF6F4")
    label(64,y,title,24,teal if i==7 else ink,bold=i==7)
    for x,width,col,lim in [(356,375,"local",.21),(913,470,"kl",.56)]:
        if col not in scores[key]:
            label(x,y,"仅测连续替换",21,gray)
            continue
        v=scores[key][col]
        color=baseline if i<2 else teal if v<scores["raw"][col] else orange
        right=x+round(v*width/lim)
        g.rounded_rectangle((x,y-12,right,y+12),5,fill=color)
        value=f"{100*v:.2f}%" if col=="local" else f"{v:.4f}"
        label(right+15,y,value,22,color,bold=True)
for x,width,col,lim in [(356,375,"local",.21),(913,470,"kl",.56)]:
    ref=x+round(width*scores["raw"][col]/lim)
    for y in range(315,745 if col=="kl" else 672,12):
        g.line((ref,y,ref,y+5),fill="#455D72",width=2)
label(61,813,"虚线标记无补偿基线。A–E 默认全量补偿，最后一行使用验证集选定的 B 增益。",22,gray)
img.save(ROOT/"ffn_english.png",optimize=True)
