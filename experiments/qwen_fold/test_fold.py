"""Token-level, layout and RoPE checks, without checkpoint or network access."""
import json
import math
import unittest
from collections import Counter
from .assets import torch,tokenizer,config,SHA,TOK
from .path import weights
from .rules import rules,fixed,describe,native_pieces
from .smoke import ids,probes,corpus,OUT,BASE,P,S,verify,ARMS


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t=tokenizer()
        cls.r=json.loads((OUT/(BASE+"-structure-only.json")).read_text("utf8"))
        assert cls.r["structure_only"] and cls.r["trained_sha"] is None

    def test_commit(self):
        t=self.t
        q=ids(t,"The 2024 parcel weighed 12")
        a,b=ids(t," kg."),ids(t,".")
        k=len(q)
        self.assertEqual(a,[20972,13])
        self.assertEqual(b,[13])
        p=lambda s:rules(native_pieces(t,s))
        final=p(q)
        self.assertEqual([r.kind for r in final[-2:]],["tail","tail"])
        self.assertEqual(p(q+a)[-2].kind,"unit")
        self.assertEqual(p(q+b)[-2].kind,"number")
        self.assertEqual(p(q+b)[-2].reveal,k)
        for suffix in [a,b]:
            for i in range(1,k+1):
                # A closed historical row is never revised by the next token.
                at_i=[r for r in p(q[:i]) if r.kind!="tail"]
                self.assertEqual(at_i,p(q+suffix)[:len(at_i)])
        self.assertEqual(describe(final),self.r["branch"]["before"])
        self.assertEqual(describe(p(q+a)),self.r["branch"]["unit_then_period"])
        self.assertEqual(describe(p(q+b)),self.r["branch"]["punctuation"])

    def test_tokens_and_anchors(self):
        sizes=Counter()
        delays=Counter()
        for row,(meta,seq) in zip(self.r["windows"],corpus(self.t),strict=True):
            self.assertEqual(row["sha"],meta["sha"])
            plan=rules(native_pieces(self.t,seq[:P]))
            self.assertEqual(describe(plan),row["rule_rows"])
            self.assertEqual(describe(fixed(plan)),row["fixed_rows"])
            self.assertEqual(plan[-1].anchor,191)
            for r in plan:
                if r.size>1:
                    sizes[r.size]+=1
                    delays[r.reveal-r.anchor]+=1
        print("Folded spans by length",dict(sizes),"decision lag",dict(delays))
        self.assertEqual(sum((w-1)*n for w,n in sizes.items()),74)

    def test_pooling(self):
        plan=rules([" den","s","ity","!", " The"])
        self.assertEqual(plan[0].anchor,2)
        x=torch.tensor([1.,2.,6.,4.,5.])
        for k,expected in (("last",6.),("mean",3.),("recency",23/6)):
            w=weights(plan,k,"cpu")
            self.assertAlmostEqual(float((w@x)[0]),expected,places=5)
            self.assertEqual(float((w@x)[-1]),5.)
            self.assertTrue(torch.allclose(w.sum(1),torch.ones(len(plan))))

    def test_rope_key_frame(self):
        from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding,rotate_half
        rope=Qwen3RotaryEmbedding(config())
        k=torch.randn(1,8,4,128,generator=torch.Generator().manual_seed(12))
        pos=torch.tensor([[35,36,37,38]])
        def rotate(x,indices):
            c,s=rope(x,indices)
            return x*c[:,None]+rotate_half(x)*s[:,None]
        src=rotate(k,pos)
        aligned=rotate(src,38-pos).mean(2,keepdim=True)
        direct=rotate(k.mean(2,keepdim=True),pos[:,-1:])
        torch.testing.assert_close(aligned,direct,rtol=2e-5,atol=3e-6)
        self.assertGreater(float((src.mean(2,keepdim=True)-direct).abs().max()),.01)

    def test_semantic_fixtures(self):
        all_pairs=list(probes(self.t))
        self.assertEqual(len(all_pairs),12)
        for task,arms in all_pairs:
            self.assertEqual(arms[0][1],arms[1][2])
            for seq,y,foil in arms:
                self.assertNotEqual(y,foil)
                count=sum(r.size>1 for r in rules(native_pieces(self.t,seq)))
                self.assertGreaterEqual(count,2,task)

    def test_trained_trace(self):
        """Audit the saved inference results offline, without starting another job."""
        path=OUT/(BASE+".json")
        if not path.exists():
            self.skipTest("No trained report in this checkout")
        r=json.loads(path.read_text("utf8"))
        verify(r,False)
        self.assertEqual((r["trained_sha"],r["tokenizer_git_ids"]),(SHA,TOK))
        self.assertEqual((r["lower"],r["upper"]),([0,13],[14,27]))
        self.assertEqual(r["parity"]["checked_layers"],28)
        for part in ("prefix","continuation"):
            for what in ("logits","kv"):
                self.assertLess(r["parity"][part+"_"+what+"_max_abs"],1e-4)
        self.assertEqual(r["branch"].keys(),self.r["branch"].keys())
        for key,value in r["branch"].items():
            if key!="checks":
                self.assertEqual(value,self.r["branch"][key])
        self.assertEqual(len(r["branch"]["checks"]),4)
        for check in r["branch"]["checks"].values():
            self.assertLess(check["before_reveal_max_abs"],1e-5)
            self.assertGreater(check["after_reveal_max_abs"],1e-5)
        for w,s in zip(r["windows"],self.r["windows"],strict=True):
            for key in ("source","index","sha","rule_rows","fixed_rows","tail","targets","suffix_indices"):
                self.assertEqual(w[key],s[key])
            self.assertEqual(set(w["arms"]),set(ARMS))
            for name,a in w["arms"].items():
                n=P if name=="dense" else w["prefix_rows"]
                self.assertEqual(a["upper_projected"],[P if name=="kv_aligned" else n]*14)
                self.assertEqual(a["kv_after"],[14*8192*i for i in (P+S-1,n+S-1,P+n+2*(S-1))])
                q=a["quality"]
                self.assertTrue(all(math.isfinite(v) for v in q.values()))
                self.assertAlmostEqual(S*q["kl"],q["first_kl"]+(S-1)*q["after_first_kl"],places=9)
            self.assertEqual(w["arms"]["kv_aligned"]["quality"]["first_kl"],0)
        p=r["semantic_pairs"]
        self.assertEqual(p["total"],len(p["pairs"]))
        self.assertEqual(set(p["both"]),set(ARMS)-{"kv_aligned"})
        for row,(task,batch) in zip(p["pairs"],probes(self.t),strict=True):
            self.assertEqual(row["task"],task)
            self.assertEqual(row["candidates"],[[y,alt] for _,y,alt in batch])
            self.assertEqual(row["qualified"],min(row["margins"]["dense"])>0)
            for arm in p["both"]:
                self.assertEqual(len(row["margins"][arm]),2 if arm=="dense" or row["qualified"] else 0)
        qualified=[row for row in p["pairs"] if row["qualified"]]
        self.assertEqual(p["qualified"],len(qualified))
        for arm,count in p["both"].items():
            self.assertEqual(count,sum(min(row["margins"][arm])>0 for row in qualified))


if __name__=="__main__":
    unittest.main()
