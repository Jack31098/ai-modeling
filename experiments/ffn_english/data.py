"""Pinned public-domain English book selections. Never publish the sampled bytes."""
import hashlib
import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

DIR = Path(__file__).parent
TEMP = Path.home()/"AppData"/"Local"/"Temp" if os.name=="nt" else Path(tempfile.gettempdir())/f"uid-{os.getuid()}"
WORK = Path(os.getenv("FFN_ENGLISH_CACHE", TEMP/"ai-modeling-ffn-english-v1"))
WORK.mkdir(mode=0o700,parents=True,exist_ok=True)
BIN = WORK/"english.bin"
BOOKS = json.loads((DIR/"sources.json").read_text("utf8"))
SHA = "ec6664dd6f6553b390a48a683952482ac9b9169027b69a2da2ba9e9211cdb518"
N = 1152
PREFIX = 1024

def sample(book):
    url = f"https://api.github.com/repos/{book['repository_full_name']}/git/blobs/{book['blob']}"
    with urllib.request.urlopen(urllib.request.Request(url,headers={"Accept":"application/vnd.github.raw+json"}),timeout=90) as r:
        raw = r.read()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==book["blob"]
    clean = re.split(r"^\*{3} ?START[^\r\n]*",raw.decode("utf8"),flags=re.M|re.I)[1]
    clean = re.split(r"^\*{3} ?END[^\r\n]*",clean,flags=re.M|re.I)[0]
    s = re.sub(r"[ \t\n\r\f\v]+"," ",clean).strip().encode()
    assert len(s)==book["body_bytes"]
    return b"".join(s[i:i+N] for i in book["offsets"])

def dataset():
    raw=BIN.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==SHA
    authors,ngrams,records={}, {}, []
    for b in BOOKS:
        group=b["split"]
        assert authors.setdefault(b["author"],group)==group
        offsets=b["offsets"]
        assert min(j-i for i,j in zip(offsets,offsets[1:]))>=N
        for i in offsets:
            block=raw[len(records)*N:len(records)*N+N]
            assert len(block)==N and b"gutenberg" not in block.lower()
            # Every 128-byte overlap includes at least one aligned 64-byte anchor.
            for a in range(0,N-63,64):
                ngrams.setdefault(block[a:a+64],set()).add(group)
            records.append((group,b["id"],i,block))
    assert len(records)*N==len(raw) and len(set(r[3] for r in records))==len(records)
    for group,_,_,block in records:
        assert not any(ngrams.get(block[a:a+64],set())-{group} for a in range(N-63))
    return records

if __name__=="__main__":
    if "--download" in sys.argv and not BIN.exists():
        data=b"".join(map(sample,BOOKS))
        assert hashlib.sha256(data).hexdigest()==SHA
        BIN.write_bytes(data)
    rows=dataset()
    for k in ("train","val","test"):
        subset=[r for r in rows if r[0]==k]
        print(k,len({r[1] for r in subset}),len(subset),len(subset)*N)
