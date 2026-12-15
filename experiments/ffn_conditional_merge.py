"""Reuse frozen SwiGLU features for a mergeable affine down correction."""
import torch
from experiments.ffn_conditional_bias import basis, WIDTH
from experiments.ffn_depth_collect import checkpoint, INNER, CACHE
from experiments.ffn_depth_probe import load_data, save
from experiments.ffn_pca_probe import hidden, energy


@torch.no_grad()
def run():
    torch.set_num_threads(8)
    data = load_data()
    state = torch.load(checkpoint(), map_location="cpu", weights_only=True, mmap=True)
    rows, weights, offsets = [], [], []
    for j, name in enumerate(INNER):
        up = state[name+".fc1.weight"]
        down = state[name+".fc2.weight"]
        def features(row):
            return hidden(row["mu"] @ up.T)
        fit = data["fit"]["rows"][j+1]
        h = features(fit).double()
        h0 = h.mean(0)
        h = h-h0
        b, q, _ = basis(fit["gap"],WIDTH)
        k = h@h.T
        k.diagonal().add_(k.diag().mean())
        a = h.T @ torch.linalg.solve(k, (fit["gap"].double()-b.double()) @ q.double())
        # delta = b + (h - h0) A Q.T. Merge the linear part into down.
        merged = down.double()+q.double()@a.T
        bias = b.double()-(h0@a)@q.double().T
        # Store only factors of the added path in the temporary directory.
        weights.append((a.float(), q))
        offsets.append(bias.float())
        stats = {}
        for key in data:
            if key == "fit":
                continue
            row = data[key]["rows"][j+1]
            z = features(row).double()
            correction = b.double()+((z-h0)@a)@q.double().T
            torch.testing.assert_close(z[:4]@merged.T+bias, z[:4]@down.double().T+correction[:4],
                                       rtol=1e-9,atol=1e-9)
            stats[key] = energy(correction-row["gap"])/energy(row["ym"])
        rows.append(stats)
    for key in rows[0]:
        print(key,"NMSE %",*[100*sum(r[key] for r in seq)/len(seq) for seq in (rows,rows[13:])])
    save(dict(rank=WIDTH, solver="ridge on frozen SwiGLU, projected target", layers=rows),
         "conditional_merge.json")
    torch.save((weights,offsets), CACHE/"conditional_factors.pt")


if __name__ == "__main__":
    run()
