"""Collect local FFN counterfactuals on clean teacher trajectories (CPU FP32)."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
from experiments.ffn_pca_probe import BLOCK, FIT, TEST, PREFIX, center
from experiments.hnet_rocm.reference import ReferenceHNet, load_config


INNER = [PREFIX.replace(".12.mlp", f".{i}.mlp") for i in range(26)]
ENC = "backbone.main_network.encoder.layers.0.mlp"
DEC = "backbone.main_network.decoder.layers.4.mlp"
LAYERS = [ENC] + INNER + [DEC]
INPUTS = {
    "fit": (FIT, 24576),
    "discussion": (TEST, None),
    "english": (Path("training/generation_v1_2/local_pilot_2026_11_04/README.md"), 4096),
    "python": (Path("experiments/hnet/inspect_hierarchy.py"), 4096),
}
# The Windows sandbox can give each process its own TEMP. Use one stable
# per-user directory across the collection and readout commands.
TEMP_ROOT = (Path.home()/"AppData"/"Local"/"Temp" if os.name == "nt"
             else Path(tempfile.gettempdir())/f"uid-{os.getuid()}")
CACHE = Path(os.environ.get("AI_MODELING_FFN_CACHE", TEMP_ROOT/"ai-modeling-ffn-20261215"))


def read(name):
    path, limit = INPUTS[name]
    return path.read_bytes().replace(b"\r\n", b"\n")[:limit]


def checkpoint():
    lock = json.loads(Path("model-locks/hnet-2stage-l.json").read_text(encoding="utf8"))
    with open(lock["local_path"], "rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == lock["sha256"]
    return lock["local_path"]


class Capture(ReferenceHNet):
    def linear(self, x, prefix):
        result = super().linear(x, prefix)
        if prefix.endswith(".mlp.fc1"):
            self.ffn_input = x
        if prefix.endswith(".mlp.fc2"):
            layer = prefix.removesuffix(".fc2")
            assert layer == LAYERS[len(self.rows)]
            n = len(x) // BLOCK
            def grouped(t):
                return t[:n*BLOCK].reshape(n, BLOCK, t.shape[-1])
            xx, yy = grouped(self.ffn_input), grouped(result)
            mu = xx.mean(1)
            up, gate = super().linear(mu, layer+".fc1").chunk(2, -1)
            fmu = super().linear(up*torch.nn.functional.silu(gate), prefix)
            row = dict(mu=mu, ym=yy.mean(1), gap=yy.mean(1)-fmu)
            if layer in INNER:
                row["contrast"] = xx[:, -1] - xx[:, 0]
                if layer == INNER[0]:
                    row["start"] = center(xx)
            self.rows.append(row)
        return result


@torch.no_grad()
def run():
    torch.set_num_threads(8)
    model = Capture(checkpoint(), load_config(), scan="blocks", dechunk_mode="ema-fp32-step")
    CACHE.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in INPUTS:
        data = read(name)
        parts = []
        for start in range(0, len(data), 2048):
            model.rows = []
            model(torch.tensor(list(data[start:start+2048]), dtype=torch.long))
            assert len(model.rows) == len(LAYERS)
            assert len({len(row["mu"]) for row in model.rows[1:-1]}) == 1
            parts.append(model.rows)
            print(name, start, len(model.rows[1]["mu"]), flush=True)
        rows = [{key: torch.cat([p[j][key] for p in parts]) for key in layer}
                for j, layer in enumerate(parts[0])]
        meta = dict(path=INPUTS[name][0].as_posix(), sha256=hashlib.sha256(data).hexdigest(),
                    bytes=len(data), inner_blocks=len(rows[1]["mu"]), outer_blocks=len(rows[0]["mu"]))
        torch.save(dict(meta=meta, rows=rows), CACHE / (name+".pt"))


if __name__ == "__main__":
    run()
