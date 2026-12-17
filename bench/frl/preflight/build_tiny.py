# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane FRL's GPU pre-flight (FRL-PREREG.md, Stage 0; a shake, never a reading): a tiny stand-in for one family's
checkpoint at its pinned revision, built on the box.

It keeps what the kit binds on: the real checkpoint's tensor NAMES (its model.safetensors.index.json key set, exactly,
checked against frl_checkpoint_keys.json beside this file), the real tokenizer and every other small file of the
snapshot, and the pinned config's layer, expert and top-k counts and router settings. It changes only the widths: hidden
128, the experts' (and Qwen3.6's shared expert's) intermediate 128, two query heads and one KV head of 64, Qwen3.6's
linear-attention heads two of 32 (it keeps its head_dim of 256: its rotary sections are written against it). Every width
is a multiple of 64, the NF4 block, so the resident load, the arena bake and the grouped kernels take it. The weights are
random (seeded), norms ones.

Each tensor's shape is the one transformers' own class for the shrunk config declares for that name, read from the model
built on the meta device. A checkpoint that stores its experts one by one (Qwen3-30B-A3B, OLMoE, Mixtral) gets each
expert's matrices by the loader's convention; a tensor outside the text model (Qwen3.6's vision tower and MTP block, which
the loader drops) a placeholder. A name with no rule stops the build. The snapshot directory is named after the
revision, as Hugging Face's cache names it.

Lane RLG's pre-flight builders (Qwen3-30B-A3B's, and Amendment 4's multi-family one) for FRL's four families.

    python build_tiny.py FAMILY OUT_ROOT [--src DIR]     -> OUT_ROOT/<revision>/ ; one JSON line on stdout

FAMILY is ``qwen3`` (the registration's Qwen3-30B-A3B) or a name in the copied rfm_family.py (``olmoe``, ``mixtral``,
``qwen36``). Without ``--src`` the pinned revision's small files are fetched (every file but the weights, up to 3
attempts, 30 s apart); with it they are read from DIR.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HIDDEN, EXPERT_I, DENSE_I, HEADS, KV_HEADS, HEAD_DIM = 128, 128, 256, 2, 1, 64
LINEAR = {"linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 32}
SEED = 2224
SHARD = "model-00001-of-00001.safetensors"
QWEN3 = ("Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39")
SMALL_FILES = ["*.json", "tokenizer*", "*.model", "*.txt", "*.jinja"]     # the box's fetch patterns, the weights left out
TEXT_PREFIX = {"qwen36": "model.language_model."}                         # the loader's, for a composite checkpoint
KEYS_FILE = "frl_checkpoint_keys.json"
# Experts stored one by one (the loader's conventions, arch/moe_conventions.py): which matrices are [I, H] and which [H, I].
_PER_EXPERT = re.compile(r"^model\.layers\.\d+\.(?:mlp|block_sparse_moe)\.experts\.\d+\.(gate_proj|up_proj|down_proj|w1|w3|w2)"
                         r"\.weight$")
_MIXTRAL_GATE = re.compile(r"^model\.layers\.\d+\.block_sparse_moe\.gate\.weight$")


def _table():
    """The copied family table: beside this file on the box (tc1_drive copies flat), ../routes/ in the tree."""
    path = HERE / "rfm_family.py"
    if not path.is_file():
        path = HERE.parent / "routes" / "rfm_family.py"
    spec = importlib.util.spec_from_file_location("rfm_family", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pinned(family):
    """(repo, revision) of a family, or of the registration's model for ``qwen3``."""
    if family == "qwen3":
        return QWEN3
    row = _table().FAMILIES[family]
    return row["model"], row["revision"]


def expand_keys(entry):
    """A checkpoint's tensor names from frl_checkpoint_keys.json's patterns, sorted."""
    out = []
    for pattern, positions in entry["patterns"]:
        values = [range(*p["range"]) if "range" in p else p["values"] for p in positions]
        out += [pattern.format(*combo) for combo in itertools.product(*values)]
    return sorted(out)


def pinned_keys(family):
    """The family's checkpoint names at its pin, from frl_checkpoint_keys.json, checked against its count and sha256."""
    entry = json.loads((HERE / KEYS_FILE).read_text())[family]
    keys = expand_keys(entry)
    if (entry["model"], entry["revision"]) != pinned(family) or len(keys) != entry["count"] or \
            hashlib.sha256("\n".join(keys).encode()).hexdigest() != entry["sha256"]:
        raise SystemExit(f"{KEYS_FILE}: {family}'s entry is not the pinned checkpoint's names")
    return keys


def shrink(config, family):
    """The pinned config with the widths reduced and every count kept."""
    cfg = json.loads(json.dumps(config))
    text = cfg.get("text_config") or cfg
    small = {"hidden_size": HIDDEN, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
             "moe_intermediate_size": EXPERT_I, "shared_expert_intermediate_size": EXPERT_I}
    # the experts' width: Mixtral and OLMoE name it intermediate_size; Qwen3-30B-A3B's intermediate_size is its dense MLP's
    small["intermediate_size"] = DENSE_I if "moe_intermediate_size" in text else EXPERT_I
    if "head_dim" in text and family != "qwen36":
        small["head_dim"] = HEAD_DIM
    small.update(LINEAR)
    for key, value in small.items():
        if key in text:
            text[key] = value
    return cfg


def _meta_shapes(snapshot):
    """{parameter name: shape} of transformers' own class for the shrunk config, built on the meta device."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(str(snapshot))
    text = getattr(cfg, "text_config", None) or cfg
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(text)
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}, text


def shape_of(key, family, shapes, text):
    """The stand-in's shape for one checkpoint name, and whether it is a norm (filled with ones). None: no rule."""
    prefix = TEXT_PREFIX.get(family)
    name = key
    if prefix is not None:
        if key.startswith(prefix):
            name = "model." + key[len(prefix):]
        elif key != "lm_head.weight":
            return (8,), False                         # outside the text model: the loader drops it
    norm = name.endswith("norm.weight") or name.endswith("layernorm.weight")
    if name in shapes:
        return shapes[name], norm
    hit = _PER_EXPERT.match(name)
    if hit:
        width = text.moe_intermediate_size if hasattr(text, "moe_intermediate_size") else text.intermediate_size
        return ((text.hidden_size, width) if hit.group(1) in ("down_proj", "w2") else (width, text.hidden_size)), False
    if _MIXTRAL_GATE.match(name):
        return (text.num_local_experts, text.hidden_size), False
    return None, norm


def _fetch(repo, rev):
    """The pinned revision's small files: up to 3 attempts in this process, 30 s apart."""
    from huggingface_hub import snapshot_download
    for attempt in (1, 2, 3):
        try:
            return snapshot_download(repo, revision=rev, allow_patterns=SMALL_FILES)
        except Exception as exc:                       # any fetch failure is retried, then raised
            print(f"frl preflight fetch: attempt {attempt} of 3 failed: {type(exc).__name__}: {exc}", file=sys.stderr,
                  flush=True)
            if attempt == 3:
                raise
            time.sleep(30)


def build(family, out_root, src=None):
    import torch
    from safetensors.torch import save_file
    repo, rev = pinned(family)
    want = pinned_keys(family)
    src = Path(_fetch(repo, rev) if src is None else src)
    keys = sorted(json.loads((src / "model.safetensors.index.json").read_text())["weight_map"])
    if keys != want:
        raise SystemExit(f"the index at {repo}@{rev} holds {len(keys)} names, not the pinned {len(want)} "
                         f"({KEYS_FILE}): the stand-in would not carry the checkpoint's key set")
    out = Path(out_root) / rev
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_file() and f.name not in ("config.json", "model.safetensors.index.json"):
            shutil.copyfile(f, out / f.name)
    config = json.loads((src / "config.json").read_text())
    (out / "config.json").write_text(json.dumps(shrink(config, family), indent=1))
    shapes, text = _meta_shapes(out)
    g = torch.Generator().manual_seed(SEED)
    tensors, missing = {}, []
    for k in keys:
        shp, norm = shape_of(k, family, shapes, text)
        if shp is None:
            missing.append(k)
            continue
        t = torch.ones(shp) if norm else torch.randn(shp, generator=g) * 0.02
        tensors[k] = t.to(torch.bfloat16).contiguous()
    if missing:
        raise SystemExit(f"no tiny shape for {len(missing)} of {len(keys)} names, e.g. {missing[:3]}: the stand-in would "
                         "not carry the real key set")
    save_file(tensors, str(out / SHARD), metadata={"format": "pt"})
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": {k: SHARD for k in keys}}, indent=1))
    return {"family": family, "snapshot": str(out), "keys": len(keys), "bytes": total, "hidden": HIDDEN,
            "files": sorted(p.name for p in out.iterdir())}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=("qwen3", "olmoe", "mixtral", "qwen36"))
    ap.add_argument("out_root")
    ap.add_argument("--src", default=None, help="a directory holding the pinned revision's small files (else fetched)")
    args = ap.parse_args(argv)
    print(json.dumps(build(args.family, args.out_root, args.src)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
