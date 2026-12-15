"""Tiny CPU checks independent of the teacher, dataset, and GPU."""
import unittest
from .causal import torch, pool, expand, Route, attn
from .smoke4 import boundaries
from .attribution import hold, aggregate


class CausalTests(unittest.TestCase):
    def test_delayed_release_and_late_cache(self):
        boundaries=torch.tensor([3,7,8])
        signal=torch.arange(1.,10.).view(1,9,1)
        result=hold(signal,boundaries)
        self.assertEqual(result.flatten().tolist(),[0,0,0,4,4,4,4,8,9])
        signal[:,7]+=9
        self.assertTrue(torch.equal(hold(signal,boundaries)[:,:7],result[:,:7]))
        # A constant pre-rotation key should survive aggregation at the close.
        key=torch.zeros(1,1,9,96)
        pos=torch.arange(9).float()[:,None]
        angle=pos*10000.**(-torch.arange(0,48,2).float()/48)
        key[0,0,:,:24],key[0,0,:,24:48]=angle.cos(),angle.sin()
        key[0,0,:,48:]=pos
        closed=aggregate(key,True)
        torch.testing.assert_close(closed[...,:48],key[:,:,boundaries,:48])
        self.assertEqual(closed[0,0,:,48].tolist(),[1.5,5.5,8.])
        self.assertEqual(aggregate(key,False)[0,0,:,48].tolist(),[1.5,5.5,8.])
        self.assertTrue(torch.equal(closed[:,:,2],key[:,:,8]))

    def test_tail_and_close(self):
        boundaries("cpu")
        # Events 0..3 close at step 7 and 4..7 at step 15.
        x=torch.arange(16,dtype=torch.float32).reshape(1,8,2)
        b=Route(torch.zeros(1,16,2),torch.arange(1,16,2),torch.full((8,),.7))
        def outputs(t):
            z,r,pos,count=pool(t,b,True)
            self.assertEqual(pos.tolist(),[3,7])
            return expand(z,r,"x",None,None)
        y=outputs(x)
        changed=x.clone()
        changed[:,7]+=99
        other=outputs(changed)
        self.assertTrue(torch.equal(y[:,:15],other[:,:15]))
        self.assertFalse(torch.equal(y[:,15],other[:,15]))
        self.assertTrue(torch.equal(y[:,:7],torch.zeros_like(y[:,:7])))
        self.assertTrue(torch.equal(y[:,7],y[:,14]))

    def test_rope_gap_and_cache(self):
        # Tiny heads with noncontiguous prefill position IDs, then a dense suffix.
        gen=torch.Generator().manual_seed(729)
        def rand(*shape):
            return torch.randn(shape,generator=gen)*.1
        w={"m.Wqkv.weight":rand(192,64),"m.out_proj.weight":rand(64,64)}
        x=rand(1,7,64)
        pos=torch.tensor([3,7,11,12,13,14,15])
        full=attn(w,x,"m",4,positions=pos)
        cache={}
        left=attn(w,x[:,:4],"m",4,positions=pos[:4],retain=cache)
        for t in cache.values():
            self.assertEqual(t.shape,(1,16,4,4))
            self.assertEqual(t.untyped_storage().nbytes(),t.numel()*4)
        x[:,:4].fill_(float("nan"))
        right=attn(w,x[:,4:],"m",4,positions=pos[4:],past=cache)
        torch.testing.assert_close(torch.cat((left,right),1),full,rtol=1e-5,atol=1e-6)


if __name__=="__main__":
    unittest.main()
