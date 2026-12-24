# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""After the run: is the release that NMOE cut the published one, and do its order's numbers name its stored rows?

    python -m bench.nmoe.nmoe_release HASHES OUT

HASHES is the box's ``snapshot_hashes_nested.json``. Reads the hub's file list, the order file and small byte ranges of both
models, never a whole weight file. Needs the network and no GPU.
"""

import concurrent.futures as cf
import hashlib
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from bench.nmoe import nmoe_cut
from bench.nmoe import nmoe_reduce as rule

REPOS = {"original": "Qwen/Qwen3.6-35B-A3B", "nested": "Transl/Nested-MoE-Qwen3.6-35B-A3B"}
REVISIONS = {"original": rule.ORIGINAL["revision"], "nested": rule.NESTED["revision"]}
# The authors' own hash of the 128 experts to keep: results/layouts.csv, github.com/Transl9/Nested-MoE at b2b9771a.
KEPT_IDS = "2536bcacab8ff01ef632899aaaf94dfd197bcc08196db05b2c91b863a8a91ce0"
SLICE = 65536


def get(url, span=None):
    for wait in (1, 3, 9, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={span[0]}-{span[1] - 1}"} if span else {}),
                                        timeout=60) as r:
                rule.require(r.status == (206 if span else 200), f"HTTP {r.status}")
                return r.read()
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


class Remote:
    """Single rows of a published checkpoint, by byte range."""

    def __init__(self, which):
        self.base = f"https://huggingface.co/{REPOS[which]}/resolve/{REVISIONS[which]}/"
        self.files, self.heads = json.loads(get(self.base + nmoe_cut.INDEX))["weight_map"], {}

    def read(self, name, row=None):
        import torch

        file = self.files[name]
        if file not in self.heads:
            n = int.from_bytes(get(self.base + file, (0, 8)), "little")
            self.heads[file] = 8 + n, json.loads(get(self.base + file, (8, 8 + n)))
        start, head = self.heads[file]
        a, b = head[name]["data_offsets"]
        rule.require(head[name]["dtype"] == "BF16", "dtype")
        if row is not None:
            one = (b - a) // head[name]["shape"][0]
            a, b = a + row * one, a + row * one + min(one, SLICE)
        x = torch.frombuffer(bytearray(get(self.base + file, (start + a, start + b))), dtype=torch.bfloat16).float()
        return x if row is not None else x.reshape(head[name]["shape"])


def published(box):
    """The box's file digests against the hub's list for the pinned revision."""
    url = f"https://huggingface.co/api/models/{REPOS['nested']}/revision/{REVISIONS['nested']}?blobs=true"
    doc = json.loads(get(url))
    there = {s["rfilename"]: (s["size"], s["lfs"]["sha256"] if s.get("lfs") else s["blobId"]) for s in doc["siblings"]}
    here = {n: (r["size"], r.get("sha256") or r["sha1"]) for n, r in box["files"].items()}
    weights = [n for n in there if n.endswith(".safetensors")]
    return {"revision": doc["sha"], "files": len(here), "different": sorted(n for n in here if here[n] != there.get(n)),
            "weights": len(weights), "weights_missing": sorted(set(weights) - set(here))}


def rows(models, order, layer):
    import torch

    p = f"model.language_model.layers.{layer}.mlp."
    a, b = (torch.nn.functional.normalize(models[k].read(p + "gate.weight"), dim=1) for k in ("nested", "original"))
    cos, moved = a @ b.T, []
    for e in (order[0], order[rule.EXPERTS["rec128"] - 1], order[-1]):          # the first kept, the last kept, the last of all
        for t in ("experts.gate_up_proj", "experts.down_proj"):
            x, y = (models[k].read(p + t, e) for k in ("nested", "original"))
            moved.append(float((x - y).norm() / y.norm()))
    return {"same_row": int((cos.argmax(1) == torch.arange(len(cos))).sum()), "rows": len(cos), "cosine": float(cos.diagonal().min()),
            "experts_moved": max(moved)}


def main(hashes, out):
    raw = get(f"https://huggingface.co/{REPOS['nested']}/resolve/{REVISIONS['nested']}/expert_order.json")
    order = json.loads(raw)["order"]
    with tempfile.TemporaryDirectory() as t:
        (Path(t) / "order.json").write_bytes(raw)
        keep = nmoe_cut.keep_sets(Path(t) / "order.json", len(order), len(order[0]), rule.EXPERTS["rec128"])
    ids = json.dumps({str(i): r for i, r in enumerate(keep)}, sort_keys=True, separators=(",", ":")).encode()
    models = {k: Remote(k) for k in REPOS}
    with cf.ThreadPoolExecutor(6) as pool:
        layers = list(pool.map(lambda i: rows(models, order[i], i), range(len(order))))
    doc = {"published": published(json.loads(Path(hashes).read_text())), "order_sha256": hashlib.sha256(raw).hexdigest(),
           "kept_ids_sha256": hashlib.sha256(ids).hexdigest(), "authors_kept_ids_sha256": KEPT_IDS, "layers": len(layers),
           "router_rows": sum(x["rows"] for x in layers), "router_rows_nearest_same_row": sum(x["same_row"] for x in layers),
           "lowest_router_cosine": min(x["cosine"] for x in layers), "most_an_expert_slice_moved": max(x["experts_moved"] for x in layers)}
    Path(out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=1, sort_keys=True))


if __name__ == "__main__":
    main(*sys.argv[1:])
