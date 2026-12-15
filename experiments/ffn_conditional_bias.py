"""Matched 128-64-64 linear and SiLU conditional FFN corrections.

Uses the clean training activations from ffn_depth_collect. No test fitting.
"""
import torch
from torch import nn
from experiments.ffn_depth_collect import CACHE, INNER
from experiments.ffn_depth_probe import load_data, save

SEEDS = [17, 29, 43]
EPOCHS = 60
WIDTH = 64


def basis(x, k):
    x = x.double()
    avg = x.mean(0)
    a = x-avg
    val, u = torch.linalg.eigh(a @ a.T)
    assert val[-k] > 0
    p = ((a.T @ u[:, -k:])/val[-k:].sqrt()).float()
    scale = (val[-k:].sum() / (len(x)*k)).sqrt().float()
    return avg.float(), p, scale


class Correction(nn.Module):
    def __init__(self, nonlinear):
        super().__init__()
        self.nonlinear = nonlinear
        self.w1 = nn.Parameter(torch.randn(26, 128, WIDTH)/128**.5)
        self.b1 = nn.Parameter(torch.zeros(26, 1, WIDTH))
        self.w2 = nn.Parameter(torch.randn(26, WIDTH, WIDTH)*.002)
        self.b2 = nn.Parameter(torch.zeros(26, 1, WIDTH))

    def forward(self, x):
        h = x @ self.w1 + self.b1
        if self.nonlinear:
            h = torch.nn.functional.silu(h)
        return h @ self.w2 + self.b2

    @torch.no_grad()
    def export(self, x0, p, y0, q):
        a = p @ self.w1
        b = self.w2 @ q
        return {"in": a, "center": x0, "offset": self.b1, "out": b, "bias": y0+self.b2@q}


def apply_one(params, idx, x, nonlinear):
    h = (x-params["center"][idx]) @ params["in"][idx] + params["offset"][idx]
    if nonlinear:
        h = torch.nn.functional.silu(h)
    return h @ params["out"][idx] + params["bias"][idx]


def run():
    torch.set_num_threads(6)
    data = load_data()
    fit = data["fit"]["rows"][1:-1]
    arrays = []
    for row in fit:
        mu, p, sx = basis(row["mu"], 128)
        gap, q, sy = basis(row["gap"], WIDTH)
        arrays.append((mu[None], p/sx, gap[None], q.T*sy, (row["gap"]-gap)@q/sy))
    x0, p, y0, q, target = [torch.stack(col) for col in zip(*arrays)]
    def stack(name, key):
        return torch.stack([row[key] for row in data[name]["rows"][1:-1]])
    x = (stack("fit","mu")-x0) @ p
    report = dict(seeds=SEEDS, epochs=EPOCHS, channels=[128, WIDTH, WIDTH],
                  metric="relative squared error of mean FFN update", runs=[],
                  max_export_relative_l2=0., max_export_abs=0.)
    for seed in SEEDS:
        record = dict(seed=seed)
        for mode in ["linear","silu"]:
            torch.manual_seed(seed)
            model = Correction(mode=="silu")
            opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
            for _ in range(EPOCHS):
                for idx in torch.randperm(x.shape[1]).split(192):
                    loss = (model(x[:,idx]) - target[:,idx]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                params = model.export(x0,p,y0,q)
                if seed == SEEDS[0]:
                    torch.save(params, CACHE / ("conditional_"+mode+".pt"))
                record[mode] = {}
                for name in data:
                    mu = stack(name,"mu")
                    pred = torch.stack([apply_one(params, j, m, mode=="silu") for j,m in enumerate(mu)])
                    ref = model((mu-x0)@p) @ q + y0
                    rel = ((pred-ref).double().norm()/ref.double().norm()).item()
                    report["max_export_relative_l2"] = max(report["max_export_relative_l2"],rel)
                    report["max_export_abs"] = max(report["max_export_abs"],(pred-ref).abs().max().item())
                    assert rel < 1e-5
                    # Check the unrounded algebra independently of FP32 kernel order.
                    a = (mu[:,:4].double()-x0.double())
                    h1 = (a @ p.double()) @ model.w1.double() + model.b1.double()
                    h2 = a @ (p.double() @ model.w1.double()) + model.b1.double()
                    if mode == "silu":
                        h1, h2 = (torch.nn.functional.silu(h) for h in (h1,h2))
                    full = (h1 @ model.w2.double() + model.b2.double()) @ q.double() + y0.double()
                    packed = h2 @ (model.w2.double() @ q.double()) + model.b2.double() @ q.double() + y0.double()
                    torch.testing.assert_close(full, packed, atol=1e-9, rtol=1e-9)
                    err = (pred-stack(name,"gap")).double().square().sum((1,2))
                    nmse = err/stack(name,"ym").double().square().sum((1,2))
                    assert torch.isfinite(nmse).all() and len(nmse)==len(INNER)
                    record[mode][name] = nmse.tolist()
                    print(seed, mode, name, "NMSE %", round(nmse.mean().item()*100,4),flush=True)
        report["runs"].append(record)
    save(report, "conditional_local.json")


if __name__ == "__main__":
    run()
