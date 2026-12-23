# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Cut a fused Qwen3.5-MoE checkpoint to fewer experts per layer, and compare every written tensor with its source.

    python -m bench.nmoe.nmoe_cut SOURCE DEST --keep FILE --experts 128

Three tensors per layer lose rows (both expert stacks and the router), in ascending native order, and the config's
``num_experts`` follows. Everything else is copied. The multi-token-prediction block, which e4b does not load, is left out.
"""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from bench.sapi.sapi_reduce import require

INDEX = "model.safetensors.index.json"
ROUTED = re.compile(r"^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.(?:experts\.(?:gate_up|down)_proj|gate\.weight)$")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def keep_sets(path, layers, total, n):
    """The kept expert ids of each layer, ascending: the first ``n`` of a full ranking (``order``), or a published kept
    list (``main_<layer>``)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if "order" in doc:
        rows = doc["order"]
        require(all(sorted(r) == list(range(total)) for r in rows), "the order is not a ranking of every expert")
        rows = [r[:n] for r in rows]
    else:
        rows = [doc[f"main_{i}"] for i in range(layers)]
    require(len(rows) == layers and all(len(r) == len(set(r)) == n and set(r) <= set(range(total)) for r in rows),
            "the kept experts do not fit the model")
    return [sorted(r) for r in rows]


def files_of(folder):
    out = {}
    for name, file in json.loads((folder / INDEX).read_text(encoding="utf-8"))["weight_map"].items():
        if not name.startswith("mtp."):
            out.setdefault(file, []).append(name)
    return out


def expected(name, tensor, keep):
    import torch

    m = ROUTED.match(name)
    return tensor.index_select(0, torch.tensor(keep[int(m[1])])) if m else tensor


def check(src, dest, names, keep):
    """One written shard against its open source: the same names, and every tensor equal after the same cut."""
    import torch
    from safetensors import safe_open

    with safe_open(dest, "pt") as got:
        require(set(got.keys()) == set(names), "the cut has other tensors")
        for n in names:
            x, y = expected(n, src.get_tensor(n), keep), got.get_tensor(n)
            require(x.dtype == y.dtype and torch.equal(x, y), f"the cut differs: {n}")
    return len(names)


def cut(source, dest, keep_file, n):
    from safetensors import safe_open
    from safetensors.torch import save_file

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    layers, total = text["num_hidden_layers"], text["num_experts"]
    require(text["num_experts_per_tok"] <= n < total, "not a cut")
    keep, files = keep_sets(keep_file, layers, total, n), files_of(source)
    routed = [name for names in files.values() for name in names if ROUTED.match(name)]
    require(len(routed) == 3 * layers, "not three routed tensors per layer")
    dest.mkdir(parents=True)
    compared = 0
    for file, names in files.items():
        with safe_open(source / file, "pt") as src:
            part = {}
            for name in names:
                t = src.get_tensor(name)
                require(not ROUTED.match(name) or t.shape[0] == total, f"{name}: rows")
                part[name] = expected(name, t, keep).contiguous()
            save_file(part, dest / file, metadata={"format": "pt"})
            del part
            compared += check(src, dest / file, names, keep)
    for p in source.iterdir():
        if p.is_file() and p.suffix != ".safetensors" and p.name not in (INDEX, "config.json"):
            shutil.copyfile(p, dest / p.name)
    text["num_experts"] = n
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    (dest / INDEX).write_text(json.dumps({"weight_map": {n: f for f, names in files.items() for n in names}}), encoding="utf-8")
    doc = {"experts": n, "layers": layers, "routed": len(routed), "compared": compared,
           "keep_sha256": sha(keep_file), "source_config_sha256": sha(source / "config.json")}
    (dest / "cut.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--keep", required=True, type=Path)
    p.add_argument("--experts", required=True, type=int)
    a = p.parse_args()
    print(json.dumps(cut(a.source, a.dest, a.keep, a.experts), sort_keys=True))
