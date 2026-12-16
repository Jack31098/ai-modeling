"""Offline regression checks. These do not start training or load the Base model."""
import json
import math
import unittest
from statistics import fmean

from .fit import (FITS,ALL,RESULT,SAVE,CFG,N,verify,adapters,combine,losses,torch,digest,tokenizer)
from .fit_data import split_data
from .fit_report import TAG,OUT,summarize
from .rules import rules
from .controls import matrix


class Pilot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=json.loads(RESULT.read_text("utf8"))
        cls.s=json.loads((OUT/(TAG+"-summary.json")).read_text("utf8"))
        torch.set_num_threads(2)

    def test_run_integrity(self):
        r=self.r
        verify(r)
        self.assertEqual(r["revision"],"da87bfb608c14b7cf20ba1ce41287e8de496c0cd")
        self.assertEqual(r["params"],24576)
        self.assertEqual(r["cfg"],CFG)
        self.assertEqual(r["backbone_before"],r["backbone_after"])
        self.assertTrue(all(v<1e-4 for k,v in r["parity"].items() if k.endswith("max_abs")))
        for k in FITS:
            seam=r["seam"]["arms"][k]
            self.assertLess(seam["next_slot"],seam["next_rope"])
            self.assertEqual(seam["projected"],[seam["next_slot"]]*14)
            self.assertEqual(seam["discarded_diff"],0)
            self.assertLess(seam["future_before"],1e-5)
            self.assertGreater(seam["future_after"],1e-5)
            self.assertEqual(r["checkpoints"][k]["updates"],32)
            for j,x in enumerate(r["steps"]):
                arm=x["arms"][k]
                self.assertTrue(all(math.isfinite(v) for v in arm["grad_VGU"]))
                self.assertGreater(arm["grad_VGU"][2],0.)
                if j==0:
                    self.assertEqual(arm["grad_VGU"][:2],[0.,0.])
            self.assertTrue(all(v>0 for v in r["steps"][-1]["arms"][k]["grad_VGU"]))

    def test_split_and_probes(self):
        data,probes,audit=split_data(tokenizer())
        self.assertEqual(audit,self.r["audit"])
        for field in ("train_shared_doc","raw64_matches","token16_matches","exact_suffix_matches"):
            self.assertEqual(audit[field],0)
        self.assertEqual({k:[m for m,q in rows] for k,rows in data.items()},self.r["manifest"])
        self.assertEqual([m["domain"] for m,q in data["train"]],["G","W"]*64)
        self.assertFalse(any(x["key"]=="test-G8" for x in self.r["eval"]["test"]))
        self.assertEqual(self.r["eval"]["mina"][0]["key"],"test-G8")
        for (task,i,pair),p in zip(probes,self.r["probes"],strict=True):
            self.assertEqual((task,i),(p["task"],p["index"]))
            for (seq,y,foil),(n,m,a,b) in zip(pair,p["rows"],strict=True):
                self.assertEqual((len(seq),y,foil),(n,a,b))
                self.assertLess(m,n)
            for k in ALL:
                self.assertEqual(len(p["margins"][k]),2 if k=="dense" or p["qualified"] else 0)

    def test_signed_moment_and_mask(self):
        plan=rules([" mass","es","!"," end"])
        h=torch.randn(1,4,1024,generator=torch.Generator().manual_seed(19))
        mu=matrix(plan,0.)@h
        for k,m in adapters("cpu").items():
            self.assertEqual(sum(p.numel() for p in m.parameters()),N)
            self.assertTrue(torch.equal(combine(plan,h,m),mu))
            self.assertEqual(digest(m.V.weight.detach().numpy().tobytes()),self.r["init_v"])
            with torch.no_grad():
                m.U.weight.fill_(.01)
                plus,minus=combine(plan,h,m),combine(plan,h,m,-1)
                self.assertTrue(torch.equal(plus[:,1:],mu[:,1:]))
                self.assertFalse(torch.equal(plus[:,0],minus[:,0]))
                torch.testing.assert_close((plus+minus)/2,mu)

    def test_kl_direction(self):
        p=torch.tensor([[[.85,.15]]],dtype=torch.float64)
        q=torch.tensor([[[.4,.6]]],dtype=torch.float64)
        ce,kl=losses(q.log(),p.log(),torch.tensor([[0]]))
        self.assertAlmostEqual(float(ce),-math.log(.4))
        self.assertAlmostEqual(float(kl),.85*math.log(.85/.4)+.15*math.log(.15/.6))
        self.assertNotAlmostEqual(float(kl),.4*math.log(.4/.85)+.6*math.log(.6/.15))

    def test_summary_and_loo(self):
        self.assertEqual(summarize(self.r),self.s)
        for group,rows in (("val",self.r["validation"]["32"]),("test",self.r["eval"]["test"]),
                           ("prior",self.r["eval"]["prior"])):
            for name,p in self.s[group]["paired"].items():
                k,ref=name.split("-")
                for i in (0,1):
                    diffs=[x["scores"][k][i]-x["scores"][ref][i] for x in rows]
                    self.assertAlmostEqual(fmean(diffs),p["delta"][i])
                    for j,x in enumerate(rows):
                        self.assertAlmostEqual((sum(diffs)-diffs[j])/(len(rows)-1),p["loo"][x["key"]][i])
        for k in ("rule_mean","fixed_mean","dense"):
            self.assertTrue(all(x[k]==self.s["validation_curve"]["0"][k]
                                for x in self.s["validation_curve"].values()))

    def test_local_checkpoints(self):
        if not SAVE.is_dir():
            self.skipTest("Local adapter weights unavailable")
        from safetensors.torch import load_file
        for k,mod in adapters("cpu").items():
            desc=self.r["checkpoints"][k]
            path=SAVE/desc["file"]
            self.assertEqual(digest(path.read_bytes()),desc["sha"])
            mod.load_state_dict(load_file(str(path)))
            self.assertTrue(all(bool(p.isfinite().all()) for p in mod.parameters()))
            self.assertTrue(all(float(p.detach().norm())>0 for p in mod.parameters()))


if __name__=="__main__":
    unittest.main()
