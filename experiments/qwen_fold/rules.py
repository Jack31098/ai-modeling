"""Adapt the v0.2 pending/commit protocol to whole, already accepted Qwen IDs."""
from dataclasses import dataclass
import re
from training.word_boundary_v0.boundaries import RULES, NUMBER

CAP=4
UNITS=frozenset("kg g mg lb lbs km cm mm m ft mph ml l ms s min hz khz mhz ghz %".split())
JOIN=RULES["english"]["internal_apostrophes"]+RULES["english"]["internal_hyphens"]


@dataclass(frozen=True)
class Row:
    first:int
    anchor:int
    reveal:int
    kind:str

    @property
    def size(self):
        return self.anchor-self.first+1


def native_pieces(tok,ids):
    # Decode each ID independently. Non-ASCII bytes and replacement fragments
    # are always singletons. Never re-encode or split a piece.
    return [tok.decode([i],clean_up_tokenization_spaces=False) for i in ids]


def category(piece):
    s=piece.lstrip(" ")
    if not s or not s.isascii():
        return "single"
    if NUMBER.fullmatch(s):
        return "number"
    if re.fullmatch(r"[A-Za-z]+",s):
        return "word"
    return "punct"


def rules(pieces):
    """Only transitions on arrival can close a pending span. No EOF flush."""
    rows=[]
    start=0
    mode=None
    for i,piece in enumerate(pieces):
        kind=category(piece)
        unit=mode=="number" and piece.lstrip(" ").lower() in UNITS
        attach=unit or (mode=="number" and piece.isascii() and piece.isdigit())
        if mode=="word" and not piece.startswith(" "):
            attach=kind=="word" or (piece[:1] in JOIN and piece[1:].isascii() and piece[1:].isalpha())
        if mode is not None and not attach:
            rows.append(Row(start,i-1,i,mode))
            mode=None
        if mode is None:
            start,mode=i,kind
        elif unit:
            mode="unit"
        if mode in ("single","punct","unit") or i-start+1==CAP:
            rows.append(Row(start,i,i,mode))
            mode=None
    # Only issue a prediction for the last accepted ID. Keep that query real,
    # including when its span happened to close at a unit or cap.
    if mode is None and rows:
        start=rows.pop().first
    split=start if pieces else 0
    rows.extend(Row(i,i,i,"tail") for i in range(split,len(pieces)))
    validate(rows,len(pieces))
    return rows


def validate(rows,n):
    assert [i for r in rows for i in range(r.first,r.anchor+1)]==list(range(n))
    assert all(1<=r.size<=CAP and r.anchor<=r.reveal<n for r in rows)
    assert all(a.reveal<=b.reveal for a,b in zip(rows,rows[1:]))
    if n:
        assert rows[-1].size==1 and rows[-1].anchor==n-1


def fixed(plan):
    """Budget control chosen at the observed seam only, never for prior logits."""
    n=plan[-1].anchor+1
    closed=[r for r in plan if r.kind!="tail"]
    m=len(closed)
    end=closed[-1].anchor+1 if m else 0
    widths=[Row(i*end//m,(i+1)*end//m-1,n-1,"fixed") for i in range(m)]
    rows=widths+[Row(r.first,r.anchor,n-1,"tail") for r in plan[m:]]
    validate(rows,n)
    assert len(rows)==len(plan)
    return rows


def dense(n):
    return [Row(i,i,i,"dense") for i in range(n)]


def describe(plan):
    return [[r.first,r.anchor,r.reveal,r.kind] for r in plan]
