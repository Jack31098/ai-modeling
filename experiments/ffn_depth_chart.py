"""Draw measured single-layer errors. Requires Pillow and Microsoft YaHei."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def run():
    directory = Path(__file__).parent
    layers = json.loads((directory/"ffn_depth_local.json").read_text(encoding="utf8"))["layers"]
    img = Image.new("RGB", (1650, 790), "#ffffff")
    g = ImageDraw.Draw(img)
    dark, slate, line = "#142D42", "#526478", "#DCE4EA"
    colors = {"raw":"#697C94", "fixed":"#007B74", "ridge":"#BA5116"}
    def label(x, y, s, size, color=dark, anchor="lm", bold=False):
        font = ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size)
        g.text((x,y),s,font=font,fill=color,anchor=anchor)
    label(64,57,"H-Net 最内层 26 个 FFN 的块均值误差",39,bold=True)
    label(65,117,"原讨论文档 · 100 组 · 每组四个内部位置 · 每层独立测量，输入来自原模型",24,slate)
    for key,x,name in [("raw",715,"直接计算"),("fixed",971,"各层固定偏置"),("ridge",1284,"各层线性校正")]:
        g.line((x,182,x+54,182),fill=colors[key],width=5)
        g.ellipse((x+20,175,x+34,189),fill=colors[key])
        label(x+69,181,name,25,colors[key],bold=True)
    label(65,182,"相对平方误差，越低越好",25,bold=True)
    for left,lo,hi,top,tick in [(132,1,12,50,10),(934,13,26,8,2)]:
        right = left+634
        def xpos(j):
            return round(left+(j-lo)*634/(hi-lo))
        def ypos(v):
            return round(626-v*363/top)
        for v in range(0,top+1,tick):
            y = ypos(v)
            g.line((left,y,right,y),fill=line,width=2)
            label(left-16,y,str(v)+"%",21,slate,"rm")
        for j in range(lo,hi+1):
            label(xpos(j),659,str(j),21,slate,"mm")
        for key, color in colors.items():
            pts = [(xpos(j),ypos(layers[j]["scores"]["discussion"][key]*100))
                   for j in range(lo,hi+1)]
            g.line(pts,fill=color,width=5,joint="curve")
            for x,y in pts:
                g.ellipse((x-6,y-6,x+6,y+6),fill=color)
        label((left+right)//2,712,f"第 {lo}–{hi} 层",25,dark,"mm",True)
    label(825,762,"右图放大了纵轴，便于比较第 13 层之后的变化。",21,slate,"mm")
    img.save(directory/"ffn_depth.png", optimize=True)


if __name__ == "__main__":
    run()
