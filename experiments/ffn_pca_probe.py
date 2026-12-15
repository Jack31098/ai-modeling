"""CPU, single-layer diagnostic on completed groups of H-Net inner positions.

Run from the project root with .venv-hnet: python -B -m experiments.ffn_pca_probe
Only the continuation after fully observed blocks is scored in the replay.
"""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.hnet_rocm.reference import ReferenceHNet, load_config

BLOCK = 4
PREFIX = "backbone.main_network.main_network.main_network.layers.12.mlp"
FIT = Path("path_control_pretraining_part1_v1.2.md")
TEST = Path("discussions/2026-12-14-FFN折叠与后续读取.md")


class Captured(Exception):
    pass


class Probe(ReferenceHNet):
    capture = True
    replacement = None

    def linear(self, x, prefix):
        if self.capture and prefix == PREFIX + ".fc1":
            raise Captured(x)
        y = super().linear(x, prefix)
        if prefix == PREFIX + ".fc2" and not self.capture:
            self.clean = y
            if self.replacement is not None:
                y = torch.cat((self.replacement, y[len(self.replacement):]))
        return y


def collect(model, path, limit):
    raw = path.read_bytes().replace(b"\r\n", b"\n")[:limit]
    groups = []
    for start in range(0, len(raw), 2048):
        ids = torch.tensor(list(raw[start:start+2048]), dtype=torch.long)
        try:
            model(ids)
        except Captured as e:
            x = e.args[0]
            n = len(x) // BLOCK
            if n:
                groups.append(x[:n * BLOCK].reshape(n, BLOCK, -1).clone())
        else:
            raise RuntimeError("layer missing")
    x = torch.cat(groups)
    return x, dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), blocks=len(x))


def center(x):
    return x - x.mean(1, keepdim=True)


def principal_axes(x):
    a = center(x).flatten(0, 1).double()
    # Empirical mean of these residuals is zero by construction.
    return torch.linalg.eigh(a.T @ a).eigenvectors.flip(1).float()


def hidden(u):
    v, g = u.chunk(2, dim=-1)
    return v * F.silu(g)


def energy(x):
    return x.double().square().sum().item()


def replay(model, target, candidates):
    """Alter completed prefix groups only. All variants see identical input bytes."""
    raw = TEST.read_bytes().replace(b"\r\n", b"\n")
    model.capture = False
    offset = 0
    report = []
    for start in range(0, len(raw), 2048):
        ids = torch.tensor(list(raw[start:start+2048]), dtype=torch.long)
        model.replacement = None
        original, routes = model(ids)
        indices = routes[0]["selected"][routes[1]["selected"]]
        n = int((indices < 1024).sum()) // BLOCK
        assert n > 0 and len(ids) >= 1152
        span = slice(offset, offset+n)
        torch.testing.assert_close(model.clean[:n*BLOCK], target[span].flatten(0, 1),
                                   rtol=3e-4, atol=1e-5)
        # Logit at byte index 1023 predicts byte 1024, the first unseen byte.
        scoring = slice(1023, 1151)
        ref = original[scoring].double().log_softmax(-1)
        row = dict(prefix_blocks=n, scored_bytes=len(ref), kl_nats_per_byte={})
        for name, outputs in candidates.items():
            model.replacement = outputs[span].flatten(0, 1)
            logits, _ = model(ids)
            test = logits[scoring].double().log_softmax(-1)
            row["kl_nats_per_byte"][name] = (ref.exp()*(ref-test)).sum(-1).mean().item()
        report.append(row)
        offset += len(indices)//BLOCK
    assert offset == len(target)
    return report


@torch.inference_mode()
def run():
    torch.manual_seed(42)
    torch.set_num_threads(8)
    lock = json.loads(Path("model-locks/hnet-2stage-l.json").read_text(encoding="utf8"))
    with open(lock["local_path"], "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == lock["sha256"]
    model = Probe(lock["local_path"], load_config(), scan="blocks", dechunk_mode="ema-fp32-step")
    w = model.w
    gu, down = [w[PREFIX + "." + name + ".weight"] for name in ("fc1", "fc2")]
    assert not any(k.startswith(PREFIX + ".") and k.endswith(".bias") for k in w)
    d, m = down.shape
    assert gu.shape == (2*m, d)
    train, fit_info = collect(model, FIT, 24576)
    x, test_info = collect(model, TEST, None)
    def project(a):
        return F.linear(hidden(F.linear(a, gu)), down)
    p = principal_axes(train)
    q = principal_axes(project(train))
    target = project(x)
    mean = x.mean(1, keepdim=True)
    shared = F.linear(mean, gu)
    residual = center(x)
    def metrics(y):
        y = y.expand_as(target)
        return dict(nmse=energy(y-target)/energy(target),
                    diff_nmse=energy(center(y)-center(target))/energy(center(target)),
                    mean_nmse=energy((y-target).mean(1))/energy(target.mean(1)))

    def compiled(u, v):
        # gu @ u and v.T @ down can be formed once per checkpoint.
        h = hidden(shared + F.linear(residual @ u, gu @ u))
        return F.linear(h.mean(1, keepdim=True), down) + F.linear(center(h), v.T @ down) @ v.T

    results = dict(torch=str(torch.__version__), layer=PREFIX, group=BLOCK, d=d, m=m,
                   calibration=fit_info, test=test_info, shared_only=metrics(project(mean)),
                   oracle_mean=metrics(target.mean(1, keepdim=True)), ranks={})
    candidates = dict(zero=torch.zeros_like(target), shared=project(mean).expand_as(target),
                      oracle_mean=target.mean(1, keepdim=True).expand_as(target))
    for r in (64, 256, 512):
        u, v = p[:, :r], q[:, :r]
        a, b = [torch.linalg.qr(torch.randn(d, r)).Q for _ in range(2)]
        full = project(mean + (residual @ u) @ u.T)
        def out_projection(y):
            return y.mean(1, keepdim=True) + (center(y) @ v) @ v.T
        result = compiled(u, v)
        candidates[f"pca_{r}"] = result
        if r == 256:
            candidates["random_256"] = compiled(a, b)
        torch.testing.assert_close(result, out_projection(full), rtol=3e-4, atol=1e-5)
        results["ranks"][r] = dict(
            input_diff_retained=1-energy(residual-(residual@u)@u.T)/energy(residual),
            input_only=metrics(full), output_only=metrics(out_projection(target)),
            both=metrics(result), random_both=metrics(compiled(a, b)),
            dense_mac_ratio=(3*d*m + BLOCK*r*(2*d+3*m))/(BLOCK*3*d*m))
    identity = torch.eye(d)
    exact = compiled(identity, identity)
    torch.testing.assert_close(exact, target, rtol=3e-4, atol=1e-5)
    results["identity_max_abs"] = (exact-target).abs().max().item()
    results["prefix_replay"] = replay(model, target, candidates)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()
