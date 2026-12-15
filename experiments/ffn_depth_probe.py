"""Local layer-wise counterfactuals with the original single-layer normalization."""
import hashlib
import json
from pathlib import Path
import torch
from experiments.ffn_depth_collect import CACHE, LAYERS, INPUTS, read
from experiments.ffn_pca_missing_coefficients import ridge_map
from experiments.ffn_pca_probe import energy


def load_data():
    data = {}
    for name in INPUTS:
        item = torch.load(CACHE / (name+".pt"), map_location="cpu", weights_only=True, mmap=True)
        assert item["meta"]["sha256"] == hashlib.sha256(read(name)).hexdigest()
        assert len(item["rows"]) == len(LAYERS)
        data[name] = item
    return data


def save(result, file):
    (CACHE / file).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


@torch.no_grad()
def run():
    torch.set_num_threads(8)
    data = load_data()
    train = data["fit"]["rows"]
    b13 = train[13]["gap"].mean(0)
    tests = [k for k in data if k != "fit"]
    result = dict(torch=str(torch.__version__), sources={k:v["meta"] for k,v in data.items()},
                  metric="sum square error / sum square teacher mean FFN output", layers=[])
    for j, name in enumerate(LAYERS):
        fit = train[j]
        b = fit["gap"].mean(0)
        rows = [data[k]["rows"][j] for k in tests]
        predict = ridge_map(fit["mu"], torch.cat([row["mu"] for row in rows]))
        split = predict(fit["gap"]).split([len(row["mu"]) for row in rows])
        scores = {}
        for key, row, pred in zip(tests, rows, split):
            gap = row["gap"]
            den = energy(row["ym"])
            scores[key] = dict(raw=energy(gap)/den, fixed=energy(gap-b)/den,
                               ridge=energy(gap-pred)/den)
            if 1 <= j <= 26:
                scores[key]["reuse13"] = energy(gap-b13)/den
        result["layers"].append(dict(name=name, scores=scores))
    old = json.loads(Path("experiments/ffn_pca_missing_coefficients_results.json").read_text())
    for new_key, old_key in [("raw","zero"),("fixed","constant_gap"),("ridge","predict_gap")]:
        ref = old["mean_only"][old_key]["mean_nmse"]
        assert abs(result["layers"][13]["scores"]["discussion"][new_key]-ref) < 1e-6
    for k in tests:
        scores = [r["scores"][k] for r in result["layers"][1:-1]]
        print(k, "inner macro NMSE %", {s: round(100*sum(a[s] for a in scores)/26, 4)
                                        for s in scores[0]})
        print(k, "improved over raw", sum(a["fixed"] < a["raw"] for a in scores))
    for j,row in enumerate(result["layers"]):
        print(j, " ".join(f"{100*v:.3f}" for v in row["scores"]["discussion"].values()))
    save(result, "local.json")


if __name__ == "__main__":
    run()
