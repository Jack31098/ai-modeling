"""Make an offline local run bundle. Never commit weights, raw text or this ZIP."""
import json,zipfile,hashlib,sys
from .wiki import WORK,CACHE,SAVE,OUT,RUN,FILE,CHECK,Path,sha,SHA

def bundle(dump):
    assert hashlib.sha1(dump.read_bytes()).hexdigest()==CHECK
    assert sha((WORK/"english.bin").read_bytes())==SHA
    meta=json.loads((OUT/"source.json").read_text("utf8"))
    assert sha((CACHE/"wiki.bin").read_bytes())==meta["clean_sha256"]
    training=json.loads((OUT/"training.json").read_text("utf8"))
    entries={FILE:dump,"wiki.bin":CACHE/"wiki.bin","english.bin":WORK/"english.bin",
             "B.pt":WORK/"B.pt","stats.pt":WORK/"stats.pt"}
    for label,d in training["levels"].items():
        f=SAVE/(label+".pt")
        assert sha(f.read_bytes())==d["checkpoint_sha256"]
        entries[f.name]=f
    for x in ("samples.json","articles.jsonl","evaluation.json","history.json"):
        entries[x]=SAVE/x
    for f in [*OUT.glob("*.*"),*OUT.parent.glob("*.py"),OUT.parent/"README.md",
              OUT.parents[1]/"ffn_english"/"sources.json",OUT.parents[1]/"ffn_english"/"SOURCES.md"]:
        entries[f.relative_to(OUT.parents[2]).as_posix()]=f
    hashes={name:sha(file.read_bytes()) for name,file in entries.items()}
    out=SAVE/(RUN+".zip")
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for path,file in entries.items():
            z.write(file,path,compress_type=zipfile.ZIP_STORED if file==dump else zipfile.ZIP_DEFLATED)
        z.writestr("sha256.json",json.dumps(hashes,indent=1))
    with zipfile.ZipFile(out) as z:
        assert all(sha(z.read(n))==v for n,v in hashes.items())
    print(out.name,len(entries),out.stat().st_size,sha(out.read_bytes()))
if __name__=="__main__":
    bundle(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"Downloads"/FILE.replace("20261201","latest"))
