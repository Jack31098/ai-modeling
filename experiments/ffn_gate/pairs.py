"""A fixed balanced, byte-level, two-alternative test. No model-based selection."""
from experiments.ffn_english.data import PREFIX
from hashlib import sha256

INTRO=(
    "The following records were copied from a notebook. Each record is independent. "
    "The clerk kept the originals in a drawer under the front desk, along with blank forms and pencils. "
    "Whenever a report came in, the clerk took a fresh sheet, noted the date, and checked the spelling. "
    "Only the details in the current record matter. Read it carefully before filling in the answer. "
    "Some of the entries came from schools, and others were written at the town hall. "
    "The notebook was bound in green cloth and had a pocket for loose pages at the back. "
    "It was brought out each morning and put away as soon as the last visitor had gone. "
    "Before leaving, the clerk checked the list again, put the papers in a folder and locked the door. "
    "Every week a second clerk would come by to review the new entries for mistakes. "
    "Both clerks used the same forms and followed the same rules. "
    "The next page contains the record you need. Give your answer as one capital letter."
)
FORMS={
    "initials":("The two initials on the card, from left to right, were {a} {b}.",
                "The first initial was ","The second initial was "),
    "race":("Runner {a} crossed the finish line before runner {b}. They were the only two runners.",
            "The winner was runner ","The last to finish was runner "),
    "transfer":("Student {a} handed the library book to student {b}.",
                "The book was given by student ","The book was received by student "),
    "binding":("Room {a} was painted red and room {b} was painted blue.",
               "The red room was room ","The blue room was room ")}
LETTERS=("AB","CD","EF","GH","JK","MN","PQ","RS")

def pairs():
    records=[]
    for f,(task,(given,left,right)) in enumerate(FORMS.items()):
        for j,chars in enumerate(LETTERS):
            first=(j+f)%2==0
            for flip in (False,True):
                a,b=chars[::-1] if flip else chars
                text="\n\nRecord "+str(10+j)+". "+given.format(a=a,b=b)+" "+(left if first else right)
                # Only background padding changes length across tasks, identical within pair.
                base=(INTRO+" "+INTRO)[:PREFIX-len(text)].rsplit(" ",1)[0]
                prefix=(base.ljust(PREFIX-len(text))+text).encode("ascii")
                assert len(prefix)==PREFIX
                records.append(dict(task=task,pair=len(records)//2,first=first,flip=flip,
                                    y=ord(a if first else b),alt=ord(b if first else a),
                                    sha=sha256(prefix).hexdigest(),prefix=prefix))
    for a,b in zip(records[::2],records[1::2]):
        change=[i for i,(x,y) in enumerate(zip(a["prefix"],b["prefix"])) if x!=y]
        assert len(change)==2 and a["y"]==b["alt"] and b["y"]==a["alt"]
        assert sorted(a["prefix"])==sorted(b["prefix"])
        a["positions"]=b["positions"]=change
    return records

def audit(batch,records):
    _,_,c,a,b,_=batch
    report=[]
    for i,r in enumerate(records):
        # Map both swapped bytes to the first causal inner position able to see them.
        n=c[i].item()*4
        starts=a["idx"][i,b["idx"][i,:n]].tolist()
        loc=[next((t for t,s in enumerate(starts) if s>=p),n) for p in r["positions"]]
        report.append(dict(closed=n//4,first_eligible=loc,covered=max(loc)<n,
                           same_block=max(loc)<n and loc[0]//4==loc[1]//4,
                           distinct_inner=loc[0]!=loc[1]))
    return report

if __name__=="__main__":
    from experiments.ffn_english.backbone import torch,model,prepare
    from collections import Counter
    torch.set_num_threads(5)
    w=model("cpu").w
    details=[]
    rows=pairs()
    for i in range(0,len(rows),4):
        r=rows[i:i+4]
        st=prepare(w,torch.tensor([list(z["prefix"]) for z in r]))
        details+=audit((*st,None),r)
    for t in FORMS:
        print(t,Counter((u["covered"],u["same_block"],u["distinct_inner"]) for u,r in zip(details,rows) if r["task"]==t))
