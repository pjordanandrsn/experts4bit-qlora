# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The first two layers of a published model as a model of their own (bench/fullpass/WHOLERUNS-AMENDMENT-5.md). For the rehearsal on a development box.

    python whole_small.py MODEL OUT [--layers 2]

MODEL is a folder or a name on the hub, and of the hub's files only those with these layers are fetched. Every tensor is copied byte for byte into a
file of the same name, so the widths, the number formats and the files' layout are the real ones, and nothing but the depth is not."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

INDEX, STEP = "model.safetensors.index.json", 1 << 24


def head(path):
    """A safetensors file's own table, and where its data begins: eight bytes with the table's length, the table, the data."""
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        return json.loads(fh.read(n)), 8 + n


def copy(source, out, names):
    """These tensors of one file in a new one. Returns their bytes."""
    table, start = head(source)
    new, at = {"__metadata__": table["__metadata__"]} if "__metadata__" in table else {}, 0
    names = sorted(names, key=lambda n: table[n]["data_offsets"])
    for n in names:
        a, b = table[n]["data_offsets"]
        new[n], at = {**table[n], "data_offsets": [at, at + b - a]}, at + b - a
    said = json.dumps(new).encode()
    said += b" " * (-len(said) % 8)
    with open(source, "rb") as src, open(out, "wb") as dst:
        dst.write(len(said).to_bytes(8, "little") + said)
        for n in names:
            a, b = table[n]["data_offsets"]
            src.seek(start + a)
            while a < b:
                part = src.read(min(STEP, b - a))
                if not part:
                    raise ValueError(f"{source} ends inside {n}")
                dst.write(part)
                a += len(part)
    return at


def kept(name, layers):
    found = re.search(r"(?:^|\.)layers\.(\d+)\.", name)
    return found is None or int(found[1]) < layers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("out", type=Path)
    ap.add_argument("--layers", type=int, default=2)
    o = ap.parse_args(argv)
    here = Path(o.model) if Path(o.model).is_dir() else None
    if here is None:
        from huggingface_hub import hf_hub_download, snapshot_download
        folder = Path(snapshot_download(o.model, ignore_patterns=["*.safetensors", "*.bin", "*.pth", "*.gguf"]))
    else:
        folder = here
    index = json.loads((folder / INDEX).read_text(encoding="utf-8"))
    names = {n: f for n, f in index["weight_map"].items() if kept(n, o.layers)}
    o.out.mkdir(parents=True)
    for f in folder.iterdir():
        if f.is_file() and f.suffix not in (".safetensors", ".bin", ".pth", ".gguf") and f.name != INDEX:
            shutil.copy(f, o.out / f.name)
    size = sum(copy(folder / f if here else hf_hub_download(o.model, f), o.out / f, [n for n in names if names[n] == f]) for f in sorted(set(names.values())))
    (o.out / INDEX).write_text(json.dumps({"metadata": {**index.get("metadata", {}), "total_size": size}, "weight_map": names}), encoding="utf-8")
    config = json.loads((o.out / "config.json").read_text(encoding="utf-8"))
    was, config["num_hidden_layers"] = config["num_hidden_layers"], o.layers
    if "layer_types" in config:
        config["layer_types"] = config["layer_types"][:o.layers]
    (o.out / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    print(f"{o.model}: {o.layers} of {was} layers, {len(names)} of {len(index['weight_map'])} tensors, {size / 1e9:.1f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
