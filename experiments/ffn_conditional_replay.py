"""Compare matched linear/SiLU heads in the same six prefix interventions."""
import sys
import torch
from experiments.ffn_conditional_bias import apply_one, SEEDS
from experiments.ffn_depth_cascade import Intervention
from experiments.ffn_depth_collect import INNER, BLOCK, INPUTS, read, checkpoint, CACHE
from experiments.ffn_depth_probe import save
from experiments.hnet_rocm.reference import load_config


class Conditional(Intervention):
    def linear(self, x, prefix):
        # The parent broadcasts f(mu) for these two additional modes.
        y = super().linear(x, prefix)
        if self.mode != "teacher" and prefix.endswith(".fc2") and prefix[:-4] in self.selected:
            j = INNER.index(prefix[:-4])
            if self.mode == "merged":
                # Use a merged down matrix on the pooled path only. The teacher
                # output for non-prefix positions must retain the original down.
                a, b = torch.nn.functional.linear(self.mu, self.w[prefix[:-4]+".fc1.weight"]).chunk(2,-1)
                z = a * torch.nn.functional.silu(b)
                v = torch.nn.functional.linear(z,self.merged[j],self.offsets[j])
                y[:self.count * BLOCK] = v.repeat_interleave(BLOCK, dim=0)
                return y
            correction = apply_one(self.params[self.mode], j, self.mu, self.mode=="silu")
            y[:self.count * BLOCK] += correction.repeat_interleave(BLOCK, dim=0)
        return y


@torch.no_grad()
def run(use_merge):
    torch.set_num_threads(8)
    model = Conditional(checkpoint(), load_config(), scan="blocks", dechunk_mode="ema-fp32-step")
    if use_merge:
        factors, model.offsets = torch.load(CACHE/"conditional_factors.pt",weights_only=True,map_location="cpu")
        model.merged = [model.w[layer+".fc2.weight"] + q @ a.T
                        for layer,(a,q) in zip(INNER,factors)]
        labels = ("merged","late_merged")
    else:
        model.params = {k:torch.load(CACHE/("conditional_"+k+".pt"),weights_only=True,map_location="cpu")
                        for k in ["linear","silu"]}
        labels = ("linear","silu","late_linear","late_silu")
    results = []
    for key in INPUTS:
        if key == "fit":
            continue
        data = read(key)
        for start in range(0,len(data),2048):
            ids = torch.tensor(list(data[start:start+1152]), dtype=torch.long)
            assert len(ids)==1152
            model.mode = "teacher"
            original, routes = model(ids)
            indices = routes[0]["selected"][routes[1]["selected"]]
            model.count = int((indices < 1024).sum())//BLOCK
            assert model.count > 0
            ref = original[1023:1151].double().log_softmax(-1)
            row = dict(source=key,offset=start,prefix_groups=model.count,kl_nats_per_byte={})
            for label in labels:
                model.mode, model.touched = label.removeprefix("late_"), []
                model.selected = INNER[13:] if label.startswith("late_") else INNER
                logits, _ = model(ids)
                assert model.touched == model.selected
                test = logits[1023:1151].double().log_softmax(-1)
                kl = (ref.exp()*(ref-test)).sum(-1)
                assert torch.isfinite(kl).all()
                row["kl_nats_per_byte"][label] = kl.mean().item()
            print(row, flush=True)
            results.append(row)
    save(dict(seed=None if use_merge else SEEDS[0],prefix_bytes=1024,scored_bytes_per_window=128,windows=results),
         "conditional_merge_replay.json" if use_merge else "conditional_replay.json")


if __name__ == "__main__":
    run("--merge" in sys.argv)
