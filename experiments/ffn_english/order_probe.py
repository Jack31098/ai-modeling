"""Swap only the two middle FFN inputs after fixed contextualization."""
import json
import torch
from .data import WORK, SHA


def summaries(x):
    a, b, c, d = x.unbind(1)
    mu = x.mean(1)
    std = x.var(1, unbiased=False).sqrt()
    return dict(mean=mu, ends_std=torch.cat([d-a, std], -1),
                signed=(-3*a-b+c+3*d)/10, middle=c-b)


def run():
    torch.set_num_threads(4)
    meta = json.loads((WORK/"collect.json").read_text())
    assert meta["corpus"] == SHA
    count = 0
    changes = {}
    for shard in meta["shards"]:
        if shard["phase"] != "test":
            continue
        saved = torch.load(WORK/shard["path"], weights_only=True, mmap=True, map_location="cpu")
        assert saved["meta"] == shard
        x = saved["x"][0].double()
        a, b = summaries(x), summaries(x[:, [0, 2, 1, 3]])
        count += len(x)
        for k in a:
            changed = (a[k]-b[k]).abs().amax(1) > 1e-10
            changes[k] = changes.get(k, 0) + int(changed.sum())
    print(json.dumps(dict(layer=1, groups=count, absolute_tolerance=1e-10,
                          changed_groups=changes), indent=2))


if __name__=="__main__":
    run()
