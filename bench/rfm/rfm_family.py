# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RFM's family table (bench/rfm/RFM-PREREG-AMENDMENT-4.md, #2199): the one place the box script, the measuring
processes and the reducer read a family other than the registration's Qwen3-30B-A3B from.

A box measures one of these families only when its manifest stages ``rfm_family.env`` beside the runner, holding exactly
one line besides comments, ``RFM_FAMILY=<name>``, for a name in ``FAMILIES``. Without the file nothing here is read and
the kit runs Qwen3-30B-A3B as the registration does. Anything else in the file is refused: by ``rfm_run.sh`` before
anything is installed (exit 9), by ``rfm_measure.py`` before the model loads, and by ``rfm_reduce.py`` as a VOID run.

    python rfm_family.py rfm_family.env      # the box script's reader: the family's fields, one per line, in FIELDS order

Pure Python, no torch: the box script calls it before the install.
"""
import re
import sys
from pathlib import Path

ENV_FILE = "rfm_family.env"
KEY = "RFM_FAMILY"

# The three lines of each router's forward that Amendment 4 cites (transformers 5.18.0): the bf16 logits, the fp32
# softmax, the top-k over it. The tripwire checks them in the installed transformers.
_LOGITS = "router_logits = F.linear(hidden_states, self.weight)"
_TOPK = "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)"
_SOFTMAX = "router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)"

# Amendment 4's table. The revisions are HTG Amendment 7's (the repository's pins, tests/fixtures/topology_controls/
# SOURCES.json); the counts are those revisions' config.json (byte-identical to the fixtures; Qwen3.6's text_config).
# min_disk_gb is the checkpoint, R1's work files and 40 GiB, rounded up to the next 10, never under the registration's 100.
FAMILIES = {
    "olmoe": {
        "model": "allenai/OLMoE-1B-7B-0924-Instruct", "revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498",
        "layers": 16, "experts": 64, "top_k": 8, "hidden": 2048,
        "router": "transformers.models.olmoe.modeling_olmoe:OlmoeTopKRouter",
        "router_lines": (_LOGITS, _SOFTMAX, _TOPK),
        "min_disk_gb": 100,
    },
    "mixtral": {
        "model": "mistralai/Mixtral-8x7B-Instruct-v0.1", "revision": "eba92302a2861cdc0098cc54bc9f17cb2c47eb61",
        "layers": 32, "experts": 8, "top_k": 2, "hidden": 4096,
        "router": "transformers.models.mixtral.modeling_mixtral:MixtralTopKRouter",
        "router_lines": (_LOGITS, "router_probs = torch.nn.functional.softmax(router_logits.float(), dim=-1)", _TOPK),
        "min_disk_gb": 130,
    },
    "qwen36": {
        "model": "Qwen/Qwen3.6-35B-A3B", "revision": "995ad96eacd98c81ed38be0c5b274b04031597b0",
        "layers": 40, "experts": 256, "top_k": 8, "hidden": 2048,
        "router": "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe:Qwen3_5MoeTopKRouter",
        "router_lines": (_LOGITS, _SOFTMAX, _TOPK),
        "min_disk_gb": 110,
    },
}

# P1(b)'s slack: four layers near the bottom of the stack, whatever its depth (the registration's "Four layers of slack
# are for those"; Amendment 4). The registration's 42 of 46 is 48 - 2 - 4.
P1_SLACK = 4

# What the box script reads, one line each, in this order.
FIELDS = ("name", "model", "revision", "tag", "min_disk_gb", "layers")

_LINE = re.compile(r"RFM_FAMILY=([a-z0-9]+)")


def parse(text: str) -> str:
    """The family a staged file names. ``ValueError`` for anything but one ``RFM_FAMILY=<name>`` line besides blank and
    comment lines, or for a name the table does not hold."""
    lines = [ln for ln in text.split("\n") if ln.strip() and not ln.lstrip().startswith("#")]
    hit = _LINE.fullmatch(lines[0]) if len(lines) == 1 else None
    if hit is None:
        raise ValueError(f"{ENV_FILE} must hold one line {KEY}=<name> besides comments; it holds {lines!r}")
    name = hit.group(1)
    if name not in FAMILIES:
        raise ValueError(f"{name!r} is not a registered family ({', '.join(sorted(FAMILIES))})")
    return name


def read(path) -> str:
    """A staged file's text, byte for byte: no newline translation, so a carriage return is refused by ``parse``. Bytes
    that are not UTF-8 read as a line ``parse`` refuses."""
    try:
        return Path(path).read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return f"<{ENV_FILE} is not UTF-8>\n"


def staged(directory) -> "str | None":
    """The family staged in ``directory`` (its ``rfm_family.env``), or None when no file is there."""
    path = Path(directory) / ENV_FILE
    return parse(read(path)) if path.is_file() else None


def row(name: str) -> dict:
    """The table's row with its derived field: the tag the box script names its fetch log and summary line with."""
    return {"name": name, "tag": name, **FAMILIES[name]}


def injected(n_layers: int) -> dict:
    """The layers whose input each pass replaces with R1's: none in the full pass, the even ones in local0, the odd ones
    in local1 (the registration's split, for any depth)."""
    return {"full": [], "local0": list(range(0, n_layers, 2)), "local1": list(range(1, n_layers, 2))}


def p1_layers_bar(n_layers: int) -> int:
    """P1(b): the local rate below the accumulated one at no fewer than this many of the layers 2 .. n_layers - 1."""
    return n_layers - 2 - P1_SLACK


def receipt_block(name: str, *, revision: str, layers: int, experts: int, top_k: int, hidden: int, router: str) -> dict:
    """The family block a family box's receipt carries: the family's name and model, and what the process loaded: the
    snapshot's revision (the directory snapshot_download returns is named for it), its decoder layers, the router's expert
    count and top-k, the hidden width, and the router's class as ``module:qualname``."""
    return {"name": name, "model": FAMILIES[name]["model"], "revision": str(revision), "layers": int(layers),
            "experts": int(experts), "top_k": int(top_k), "hidden": int(hidden), "router": str(router)}


def expected_block(name: str) -> dict:
    """The block a receipt must carry to bind: the table's own identity and counts."""
    r = FAMILIES[name]
    return {"name": name, "model": r["model"], "revision": r["revision"], "layers": r["layers"],
            "experts": r["experts"], "top_k": r["top_k"], "hidden": r["hidden"], "router": r["router"]}


def shell_fields(name: str) -> list:
    r = row(name)
    out = [str(r[f]) for f in FIELDS]
    for f, v in zip(FIELDS, out):
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", v):
            raise ValueError(f"{name}: {f} {v!r} is not safe for the box script")
    return out


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        name = parse(read(argv[1]))
        fields = shell_fields(name)
    except (OSError, ValueError) as exc:
        print(f"rfm_family: {exc}", file=sys.stderr)
        return 2
    print("\n".join(fields))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
