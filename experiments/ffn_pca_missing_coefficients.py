"""What if only the block mean survives? Run from the root with .venv-hnet.

python -B -m experiments.ffn_pca_missing_coefficients
All four positions are observed before fusion. No generation or KV compression.
"""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.ffn_pca_probe import (
    BLOCK, FIT, PREFIX, TEST, Probe, center, collect, energy, hidden,
    load_config, principal_axes,
)


def ridge_map(features, tests):
    """Fixed regularization. No tuning on the evaluation text."""
    x = features.double()
    x0 = x.mean(0)
    x = x - x0
    k = x @ x.T
    alpha = k.diag().mean()
    k.diagonal().add_(alpha)
    weights = torch.linalg.solve(k, x @ (tests.double() - x0).T).T

    def predict(labels):
        y = labels.flatten(1).double()
        y0 = y.mean(0)
        return (y0 + weights @ (y-y0)).float().reshape(len(tests), *labels.shape[1:])
    return predict


@torch.inference_mode()
def run():
    torch.set_num_threads(8)
    lock = json.loads(Path("model-locks/hnet-2stage-l.json").read_text(encoding="utf8"))
    with open(lock["local_path"], "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == lock["sha256"]
    model = Probe(lock["local_path"], load_config(), scan="blocks", dechunk_mode="ema-fp32-step")
    gu, down = [model.w[PREFIX + "." + name + ".weight"] for name in ("fc1", "fc2")]
    fit, fit_info = collect(model, FIT, 24576)
    x, test_info = collect(model, TEST, None)
    r = 256
    assert len(fit) >= 512 and (BLOCK-1)*128 >= r

    def f(t):
        return F.linear(hidden(F.linear(t, gu)), down)

    mu_fit, mu = fit.mean(1), x.mean(1)
    y_fit, y = f(fit), f(x)
    baseline = f(mu)
    ym = y.mean(1)
    fit_gap = y_fit.mean(1) - f(mu_fit)

    def score(yhat):
        return dict(nmse=energy(yhat-y)/energy(y),
                    diff_nmse=energy(center(yhat)-center(y))/energy(center(y)),
                    mean_nmse=energy(yhat.mean(1)-ym)/energy(ym))

    def folded(p, q, coeff):
        h = hidden(F.linear(mu, gu)[:, None, :] + F.linear(coeff, gu @ p))
        return F.linear(h.mean(1, keepdim=True), down) + F.linear(center(h), q.T @ down) @ q.T

    report = dict(layer=PREFIX, torch=str(torch.__version__), block=BLOCK, rank=r,
                  calibration=fit_info, test=test_info, nested_prefixes={})
    for n in (128, 256, 512, len(fit)):
        p = principal_axes(fit[:n])[:, :r]
        q = principal_axes(y_fit[:n])[:, :r]
        true_c = center(x) @ p
        oracle = folded(p, q, true_c)
        report["nested_prefixes"][n] = dict(
            retained_input=energy(true_c)/energy(center(x)), **score(oracle))
    # Mean-only inference below. Fit data may use all teacher states.
    predict = ridge_map(mu_fit, mu)
    pred_c = predict(center(fit) @ p)
    pred_gap = predict(fit_gap)
    no_c = folded(p, q, torch.zeros(len(mu), BLOCK, r))
    torch.testing.assert_close(no_c, baseline[:, None, :].expand_as(y), rtol=2e-4, atol=1e-5)
    report["mean_only"] = dict(
        zero=score(no_c),
        constant_gap=score((baseline + fit_gap.mean(0))[:, None, :].expand_as(y)),
        predict_gap=score((baseline + pred_gap)[:, None, :].expand_as(y)),
        predict_c=score(folded(p, q, pred_c)),
        coefficient_nmse=energy(true_c-pred_c)/energy(true_c))
    report["teacher_only"] = dict(
        true_c=score(oracle),
        rotated_c=score(folded(p, q, true_c.roll(1, 1))),
        true_mean=score(ym[:, None, :].expand_as(y)))
    torch.testing.assert_close(folded(p, q, true_c.roll(1, 1)), oracle.roll(1, 1),
                               rtol=2e-4, atol=1e-5)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
