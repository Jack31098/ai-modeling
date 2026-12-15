"""Bounded article extraction. Keep all source text outside Git."""
import bz2, hashlib, json, re, html, time, sys
import xml.etree.ElementTree as ET
from pathlib import Path
from experiments.ffn_english.data import N, WORK, dataset, SHA
RUN="g35-s32-20261215"
CACHE=WORK.parent/RUN
SAVE=Path(__file__).resolve().parents[2]/"models"/RUN
OUT=Path(__file__).parent/"results"
for d in (CACHE,SAVE,OUT):
    d.mkdir(exist_ok=True,parents=True)
FILE="enwiki-20261201-pages-articles16.xml-p20460153p20570392.bz2"
SOURCE="https://dumps.wikimedia.org/enwiki/20261201/"+FILE
CHECK="805674c4a5d8a537679661844b784ed3d2e0950b"
def sha(b):
    return hashlib.sha256(b).hexdigest()

def clean(s):
    s=re.split(r"(?im)^=+\s*(?:references|see also|notes|external links|bibliography|further reading|sources)\s*=+",s)[0]
    s=re.sub(r"(?is)<!--.*?-->|<ref\b[^<>]*?/\s*>|<(ref|math|gallery|code|timeline|syntaxhighlight|nowiki|score)\b[^>]*>.*?</\1\s*>"," ",s)
    for _ in range(12):
        prev=s
        s=re.sub(r"\{\{[^{}]*\}\}|\{\|[^{}]*?\|\}"," ",s)
        if s==prev:
            break
    s=re.sub(r"\[\[(?:File|Image|Category):[^\n]*"," ",s,flags=re.I)
    s=re.sub(r"\[\[([^\[\]\n]+)\]\]",lambda m:m[1].split("|")[-1],s)
    s=html.unescape(re.sub(r"<[^>]{1,256}>|\[https?://[^\]]*\]|'{2,}","",s))
    keep=[]
    for line in s.splitlines():
        t=" ".join(line.split())
        if len(t)<100 or not t[0].isalpha() or re.search(r"[{}<>|[\]]|https?://|www\.|&\w+;|(?:^|\s)thumb\b",t):
            continue
        if sum(c.isascii() and c.isalpha() for c in t)>.65*len(t) and t.count(" ")>len(t)//11:
            keep.append(t)
    return " ".join(keep).encode()

def articles(path):
    with bz2.open(path) as f:
        for _,p in ET.iterparse(f):
            if not p.tag.endswith("}page"):
                continue
            ns=p.tag[:-4]
            if p.findtext(ns+"ns")=="0" and p.find(ns+"redirect") is None:
                t=p.findtext(ns+"title")
                rev=p.find(ns+"revision")
                if not re.search(r"(?i)^(list of|index of|outline of|timeline of)|\(disambiguation\)$",t):
                    body=clean(rev.findtext(ns+"text") or "")
                    if len(body)>=N+8:
                        yield t,int(p.findtext(ns+"id")),int(rev.findtext(ns+"id")),body
            p.clear()

def build(path):
    start=time.monotonic()
    raw=path.read_bytes()
    assert len(raw)==26418724 and hashlib.sha1(raw).hexdigest()==CHECK
    g=dataset()
    anchors={b[i:i+64] for *_,b in g for i in range(0,N-63,64)}
    seen=set()
    pools={p:[] for p in ["train","val","test"]}
    audit=dict(eligible=0,duplicates=0,overlapping=0)
    for title,key,rev,b in articles(path):
        audit["eligible"]+=1
        norm=re.sub(rb"\W+",b"",b.lower())
        tags=[key,title.casefold(),sha(norm),sha(norm[:512])]
        if any(t in seen for t in tags):
            audit["duplicates"]+=1
            continue
        seen.update(tags)
        # Assignment does not depend on the chosen byte window or experiment size.
        salt=sha(f"gate32-v1:{key}".encode())
        bucket=int(salt[:8],16)%20
        phase="test" if bucket==0 else "val" if bucket==1 else "train"
        pools[phase].append((salt,key,rev,b))
    data=bytearray()
    manifest=[]
    for phase,limit in [("test",48),("val",32),("train",2560)]:
        taken=0
        for salt,key,rev,b in sorted(pools[phase]):
            # One continuous UTF-8 excerpt per article, never concatenate across articles.
            i=int(salt[8:16],16)%(len(b)-N+1)
            for j in [i,0,*range(1,8)]:
                sample=b[j:j+N]
                try:
                    sample.decode()
                except UnicodeError:
                    continue
                break
            else:
                continue
            if any(sample[k:k+64] in anchors for k in range(N-63)):
                audit["overlapping"]+=1
                continue
            anchors.update(sample[k:k+64] for k in range(0,N-63,64))
            manifest.append([phase,key,rev,len(b),j,sha(sample)])
            data.extend(sample)
            taken+=1
            if taken==limit:
                break
        assert taken>=min(limit,1536),(phase,taken,audit)
    assert len({m[1] for m in manifest})==len(manifest)
    (CACHE/"wiki.bin").write_bytes(data)
    meta=dict(run=RUN,source=SOURCE,actual_url=SOURCE.replace("20261201","latest"),
              published_sha1=CHECK,sha256=sha(raw),bytes=len(raw),dump="enwiki-20261201",
              version="MediaWiki export 0.11",retrieved="2026-12-15",
              attribution="English Wikipedia contributors, by article revision https://en.wikipedia.org/w/index.php?oldid={rev}",
              license="CC BY-SA 4.0 https://creativecommons.org/licenses/by-sa/4.0/ (see article for exceptions, additional terms and GFDL eligibility)",
              license_source="https://en.wikipedia.org/wiki/Wikipedia:Copyrights",
              modifications="prose extraction, link and template removal, whitespace normalization, excerpt",
              article_pools={k:len(v) for k,v in pools.items()},audit=audit,
              gutenberg_sha256=SHA,clean_sha256=sha(data),clean_bytes=len(data),
              rows={p:sum(m[0]==p for m in manifest) for p in pools},
              row_schema=["split","page_id","rev","clean_article_bytes","start_byte","excerpt_sha256"],
              seconds=time.monotonic()-start)
    lines="".join(json.dumps(m,separators=(",",":"))+"\n" for m in manifest)
    (SAVE/"articles.jsonl").write_bytes(lines.encode())
    (OUT/"articles.jsonl").write_bytes(lines.encode())
    meta["manifest_sha256"]=sha(lines.encode())
    (OUT/"source.json").write_text(json.dumps(meta,indent=1)+"\n","utf8")
    print(meta)

def wiki():
    meta=json.loads((OUT/"source.json").read_text("utf8"))
    rows=(SAVE/"articles.jsonl").read_bytes()
    binary=(CACHE/"wiki.bin").read_bytes()
    assert sha(rows)==meta["manifest_sha256"] and sha(binary)==meta["clean_sha256"]
    for i,line in enumerate(rows.splitlines()):
        p,key,_,_,off,check=json.loads(line)
        b=binary[i*N:(i+1)*N]
        assert sha(b)==check
        yield p,key,off,b
if __name__=="__main__":
    build(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"Downloads"/FILE.replace("20261201","latest"))
