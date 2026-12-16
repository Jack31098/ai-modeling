"""Read-only audits for the B14 screen. No model loading or GPU execution."""
import json
import unittest
from collections import Counter
from statistics import fmean

from .assets import tokenizer,torch
from .controls import (ARMS,EXTRA,GAIN,NAME,PLACEBO,REPAY,windows,pair_inputs,
                       coefficients,matrix)
from .path import weights
from .screen import RESULT,PRIOR,verify,plans
from .smoke import P,S,ids,digest
from .rules import describe


class ScreenAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trace=json.loads(RESULT.read_text("utf8"))
        cls.t=tokenizer()

    def test_saved_inference(self):
        verify(self.trace)
        src=json.loads(PRIOR.read_text("utf8"))
        old={x["source"]+str(x["index"]):x for x in src["windows"]}
        for w in self.trace["windows"]:
            if w["key"] in old:
                ref=old[w["key"]]
                self.assertEqual(ref["sha"],w["sha"])
                self.assertEqual(ref["rule_rows"],w["rule_rows"])
                for k in ("dense","rule_mean","fixed_mean"):
                    for q in ("kl","nll"):
                        self.assertAlmostEqual(ref["arms"][k]["quality"][q],w["arms"][k][q],delta=1e-5)
            for k,a in w["arms"].items():
                self.assertGreaterEqual(min(a["token_kl"]),-1e-10)
                self.assertGreater(min(a["token_nll"]),0.)
                self.assertGreaterEqual(a["ms"]["upper_with_pool"],a["ms"]["pool"])
                self.assertEqual(a["kv_suffix"][2]-a["kv_prefix"][2],28*8192*(S-1))
                if k!="dense":
                    self.assertEqual(a["kv_prefix"],w["arms"]["rule_mean"]["kv_prefix"])

    def test_plans_and_labels(self):
        samples=list(windows(self.t))
        pairs=list(pair_inputs(self.t))
        self.assertEqual(digest(json.dumps([samples,pairs],sort_keys=True).encode()),self.trace["input_sha"])
        for (meta,seq),w in zip(samples,self.trace["windows"],strict=True):
            for k in meta:
                self.assertEqual(meta[k],w[k])
            r,_=plans(self.t,seq[:P],meta["key"]=="G8")
            self.assertIs(r["plus"],r["rule_mean"])
            self.assertIs(r["minus"],r["rule_mean"])
            self.assertEqual(describe(r["rule_mean"]),w["rule_rows"])
            self.assertEqual(describe(r["fixed_mean"]),w["fixed_rows"])
            for k in ("rule_mean","fixed_mean"):
                self.assertTrue(torch.equal(matrix(r[k],0),weights(r[k],"mean","cpu")))
            if meta["key"]=="G8":
                self.assertEqual(ids(self.t," Mina"),seq[P+3:P+5])
                for k in EXTRA:
                    self.assertEqual(describe(r[k]),w["relocated"][k])
                    self.assertTrue(all(z.reveal==P-1 for z in r[k]))
                    self.assertEqual(Counter(z.size for z in r[k]),Counter(z.size for z in r["rule_mean"]))
                    self.assertEqual([z.first for z in r[k] if z.kind=="repay"],list(REPAY))
                    protected=set(NAME if k=="keep_mina" else PLACEBO)
                    orig={(z.first,z.anchor) for z in r["rule_mean"]}
                    new={(z.first,z.anchor) for z in r[k]}
                    self.assertEqual(orig-new,{(i,i+1) for i in protected}|
                                     {(j,j) for i in REPAY for j in (i,i+1)})
        for (source,task,batch),item in zip(pairs,self.trace["pairs"],strict=True):
            self.assertEqual((source,task),(item["source"],item["task"]))
            for (seq,y,alt),cand in zip(batch,item["candidates"],strict=True):
                r,_=plans(self.t,seq)
                self.assertEqual(cand,[y,alt,len(seq),len(r["rule_mean"])])
                self.assertLess(cand[3],cand[2])

    def test_signed_weights(self):
        for n in range(1,5):
            v=coefficients(n,GAIN)
            self.assertEqual(v,coefficients(n,-GAIN)[::-1])
            self.assertAlmostEqual(sum(v),1.)
            self.assertAlmostEqual(sum(abs(x-1/n) for x in v),GAIN if n>1 else 0.)
        self.assertEqual(coefficients(1,GAIN),[1.])
        self.assertNotEqual(coefficients(4,GAIN)[1],coefficients(4,GAIN)[2])

    def test_leave_one_and_pairs(self):
        rows=self.trace["windows"]
        a=self.trace["analysis"]
        for k in ARMS:
            for j,q in enumerate(("kl","nll")):
                for skip,point in a["loo"].items():
                    self.assertAlmostEqual(point[k][j],fmean(x for w in rows if w["key"]!=skip
                                           for x in w["arms"][k]["token_"+q]))
        for task,row in self.trace["pair_summary"].items():
            pairs=[x for x in self.trace["pairs"] if task in ("all",x["task"])]
            qualified=[x for x in pairs if all(z>0 for z in x["margins"]["dense"])]
            self.assertEqual((row["total"],row["qualified"]),(len(pairs),len(qualified)))
            for k in ARMS:
                self.assertEqual(row["both"][k],sum(all(z>0 for z in x["margins"][k]) for x in qualified))


if __name__=="__main__":
    unittest.main()
