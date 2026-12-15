"""Replay all 26 FFNs on a completed prefix, keeping all attention positions."""
import torch
from experiments.ffn_depth_collect import INNER, BLOCK, INPUTS, read, checkpoint
from experiments.ffn_depth_probe import load_data, save
from experiments.hnet_rocm.reference import ReferenceHNet, load_config


class Intervention(ReferenceHNet):
    def linear(self, x, prefix):
        out = super().linear(x, prefix)
        if self.mode == "teacher" or prefix[:-4] not in self.selected:
            return out
        m = self.count * BLOCK
        if prefix.endswith(".fc1"):
            self.mu = x[:m].reshape(self.count, BLOCK, -1).mean(1)
        if prefix.endswith(".fc2"):
            layer = prefix[:-4]
            self.touched.append(layer)
            if self.mode == "pool_after":
                approx = out[:m].reshape(self.count, BLOCK, -1).mean(1)
            else:
                u, g = super().linear(self.mu, layer+".fc1").chunk(2, -1)
                approx = super().linear(u*torch.nn.functional.silu(g), prefix)
                if self.mode == "fixed":
                    approx = approx + self.biases[layer]
                if self.mode == "ridge":
                    x0, w = self.regressors[layer]
                    approx = approx + self.biases[layer] + (self.mu-x0) @ w
            return torch.cat((approx.repeat_interleave(BLOCK, dim=0), out[m:]))
        return out


@torch.no_grad()
def run():
    torch.set_num_threads(8)
    fit = load_data()["fit"]["rows"]
    model = Intervention(checkpoint(), load_config(), scan="blocks", dechunk_mode="ema-fp32-step")
    model.biases = {name: fit[i+1]["gap"].mean(0) for i,name in enumerate(INNER)}
    model.regressors = {}
    for i, name in enumerate(INNER):
        x = fit[i+1]["mu"].double()
        x0 = x.mean(0)
        x = x - x0
        k = x @ x.T
        k.diagonal().add_(k.diag().mean())
        y = fit[i+1]["gap"].double()
        w = x.T @ torch.linalg.solve(k, y-y.mean(0))
        model.regressors[name] = (x0.float(), w.float())
    records = []
    for key in INPUTS:
        if key == "fit":
            continue
        data = read(key)
        for start in range(0, len(data), 2048):
            ids = torch.tensor(list(data[start:start+1152]), dtype=torch.long)
            assert len(ids) == 1152
            model.mode = "teacher"
            original, routes = model(ids)
            indices = routes[0]["selected"][routes[1]["selected"]]
            model.count = int((indices < 1024).sum()) // BLOCK
            assert model.count > 0
            ref = original[1023:1151].double().log_softmax(-1)
            row = dict(source=key, offset=start, prefix_groups=model.count, kl_nats_per_byte={})
            for label in ("raw", "fixed", "pool_after", "ridge", "late_raw", "late_fixed", "late_ridge"):
                mode = label.removeprefix("late_")
                model.selected = INNER[13:] if label.startswith("late_") else INNER
                model.mode, model.touched = mode, []
                logits, _ = model(ids)
                assert model.touched == model.selected
                test = logits[1023:1151].double().log_softmax(-1)
                kl = (ref.exp() * (ref-test)).sum(-1)
                assert torch.isfinite(kl).all()
                row["kl_nats_per_byte"][label] = kl.mean().item()
            print(row, flush=True)
            records.append(row)
    save(dict(prefix_bytes=1024, scored_bytes_per_window=128, windows=records), "cascade.json")


if __name__ == "__main__":
    run()
