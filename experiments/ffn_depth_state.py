"""Train a small auxiliary state using only first-layer differences and teacher means.

Teacher inputs are held fixed after pooling. This tests recoverability, not a
deployed folded transformer. All reductions are calibrated on the fit text only.
"""
import torch
from torch import nn
from experiments.ffn_depth_probe import load_data, save

DIM = 64
RANK = 32
SEEDS = [17, 29, 43]
EPOCHS = 50


def reduce_by_fit(x, n, k):
    x = x.double() - x[:n].double().mean(0)
    a = x[:n]
    vals, u = torch.linalg.eigh(a @ a.T)
    p = (a.T @ u[:, -k:]) / vals[-k:].sqrt()
    assert (vals[-k:] > 0).all()
    scale = a.square().sum(1).mean().sqrt()
    y = x @ p / scale
    return y.float(), (x.square().sum(1) / scale.square()).float()


def prepare(data):
    rows = [x["rows"][1:-1] for x in data.values()]
    lengths = [len(r[0]["mu"]) for r in rows]
    n = lengths[0]
    def col(i, key):
        return torch.cat([r[i][key] for r in rows])
    start = col(0,"start")
    def features(x):
        return reduce_by_fit(x, n, DIM)[0] * DIM**0.5
    # Two independent 64-dimensional features feed the trainable encoder.
    first = torch.cat([features(start[:, -1]-start[:, 0]),
                       features(start.square().mean(1).sqrt())], -1)
    means, ys, totals = [], [], []
    for j in range(26):
        means.append(features(col(j, "mu")))
        targets = [reduce_by_fit(col(j, key), n, RANK) for key in ("gap", "contrast")]
        ys.append(torch.stack([t[0] for t in targets], 1))
        totals.append(torch.stack([t[1] for t in targets], 1))
    return first, torch.stack(means, 1), torch.stack(ys, 1), torch.stack(totals, 1), lengths


class SideState(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Linear(2*DIM, DIM)
        self.update = nn.GRU(DIM, DIM, batch_first=True)
        self.head = nn.Parameter(torch.randn(26, 2*DIM, 2*RANK) * .002)
        self.bias = nn.Parameter(torch.zeros(26, 2*RANK))

    def forward(self, first, means):
        h = self.encoder(first if self.mode != "mean_only" else torch.zeros_like(first)).tanh()
        if self.mode == "static":
            states = h[:, None, :].expand_as(means)
        else:
            states, _ = self.update(means, h[None].contiguous())
            if self.mode == "anchored":
                # Exploratory skip: carry a second, read-only 64-wide vector.
                states = states + h[:, None, :]
        inp = torch.cat((means, states), 2)
        out = torch.einsum("bld,ldo->blo", inp, self.head) + self.bias
        return out.reshape(len(first), 26, 2, RANK)


def run():
    torch.set_num_threads(6)
    data = load_data()
    first, means, y, totals, lengths = prepare(data)
    n = lengths[0]
    # Improvement over predicting training mean, including omitted target directions.
    def score(pred):
        sums = (2*pred*y[n:] - pred.square()).sum(-1)
        gains = {}
        for name, num, base in zip(list(data)[1:], sums.split(lengths[1:]), totals[n:].split(lengths[1:])):
            gains[name] = (num.sum(0)/base.sum(0)).T.tolist()
        return gains
    results = []
    for seed in SEEDS:
        record = dict(seed=seed)
        for mode in ("mean_only","static","update","anchored"):
            torch.manual_seed(seed)
            model = SideState(mode)
            opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
            for _ in range(EPOCHS):
                for idx in torch.randperm(n).split(192):
                    pred = model(first[idx], means[idx])
                    loss = (pred-y[idx]).square().sum(-1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                record[mode] = score(model(first[n:],means[n:]))
                if mode != "mean_only":
                    shifted = torch.cat([x.roll(len(x)//2, 0) for x in first[n:].split(lengths[1:])])
                    record[mode+"_shift"] = score(model(shifted, means[n:]))
            print(seed, mode, "discussion mean gains", torch.tensor(record[mode]["discussion"]).mean(1).tolist(),
                  flush=True)
        results.append(record)
    save(dict(targets=["gap","contrast"], state_width=DIM, target_rank=RANK, epochs=EPOCHS,
              score="1 - full target SSE / training-mean baseline SSE, by layer", runs=results),
         "state.json")


if __name__ == "__main__":
    run()
