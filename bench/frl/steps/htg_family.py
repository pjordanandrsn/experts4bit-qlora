# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane HTG's family table (bench/htg/HTG-PREREG-AMENDMENT-7.md, #2191): the one place the box script, the measuring
processes and the reducer read a family other than the registration's Qwen3-30B-A3B from.

A box measures one of these families only when its manifest stages ``htg_family.env`` beside the runner, holding exactly
one line besides comments, ``HTG_FAMILY=<name>``, for a name in ``FAMILIES``. Without the file nothing here is read and
the kit runs Qwen3-30B-A3B as the registration does. Anything else in the file is refused: by ``htg_run.sh`` before
anything is installed (exit 9), by ``htg_measure.py`` before the model loads, and by ``htg_reduce.py`` as a VOID run.

    python htg_family.py htg_family.env      # the box script's reader: the family's fields, one per line, in FIELDS order

Pure Python, no torch: the box script calls it before the install.
"""
import re
import sys
from pathlib import Path

ENV_FILE = "htg_family.env"
KEY = "HTG_FAMILY"

# Amendment 7's table. The revisions are the repository's pins and the Hub's answer at each; the counts are those
# revisions' config.json (tests/fixtures/topology_controls/, byte-identical); placement_b_sha256 is the sha256 of
# family-<name>/placement_b.json; min_disk_gb is the checkpoint, the arena and 40 GB, rounded up to 10 GB and never
# under the registration's 120. `bake` is bake_nf4's keyword arguments beyond the snapshot and the arena path.
FAMILIES = {
    "olmoe": {
        "model": "allenai/OLMoE-1B-7B-0924-Instruct", "revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498",
        "layers": 16, "experts": 64, "top_k": 8, "hidden": 2048, "expert_intermediate": 1024,
        "bake": {}, "min_disk_gb": 120,
        "placement_b_sha256": "ae58a7679ff5a65418cdc37abf99164aef49896e6f938f0295bee11f6f8fa855",
    },
    "mixtral": {
        "model": "mistralai/Mixtral-8x7B-Instruct-v0.1", "revision": "eba92302a2861cdc0098cc54bc9f17cb2c47eb61",
        "layers": 32, "experts": 8, "top_k": 2, "hidden": 4096, "expert_intermediate": 14336,
        "bake": {"moe": "block_sparse_moe", "proj": ("w1", "w3", "w2")}, "min_disk_gb": 160,
        "placement_b_sha256": "577f1e4608b7324f71fc0fe37934693789114815b9675e161fcf1981d4964440",
    },
    "qwen36": {
        "model": "Qwen/Qwen3.6-35B-A3B", "revision": "995ad96eacd98c81ed38be0c5b274b04031597b0",
        "layers": 40, "experts": 256, "top_k": 8, "hidden": 2048, "expert_intermediate": 512,
        "bake": {"prefix": "model.language_model.layers"}, "min_disk_gb": 140,
        "placement_b_sha256": "9ff3edf8a3e1d635b5429f26fa435c887e654915afa5163fc8ed78ec20a90c22",
    },
}

# Named so that a file asking for one is refused by name, not as an unknown word (Amendment 7: REFUSE, not a result).
REFUSED = {
    "gptoss": "openai/gpt-oss-20b's per-expert biases and clamped GLU fail assert_stock_epilogue, so hybrid training "
              "refuses it (Amendment 7)",
}

# What the box script reads, one line each, in this order.
FIELDS = ("name", "model", "revision", "tag", "min_disk_gb", "bake_kwargs", "layers", "experts", "placement_b_sha256")

_LINE = re.compile(r"HTG_FAMILY=([a-z0-9]+)")


def parse(text: str) -> str:
    """The family a staged file names. ``ValueError`` for anything but one ``HTG_FAMILY=<name>`` line besides blank and
    comment lines, or for a name the table does not hold."""
    lines = [ln for ln in text.split("\n") if ln.strip() and not ln.lstrip().startswith("#")]
    hit = _LINE.fullmatch(lines[0]) if len(lines) == 1 else None
    if hit is None:
        raise ValueError(f"{ENV_FILE} must hold one line {KEY}=<name> besides comments; it holds {lines!r}")
    name = hit.group(1)
    if name in REFUSED:
        raise ValueError(f"{name} is refused: {REFUSED[name]}")
    if name not in FAMILIES:
        raise ValueError(f"{name!r} is not a registered family ({', '.join(sorted(FAMILIES))})")
    return name


def read(path) -> str:
    """A staged file's text, byte for byte: no newline translation, so a carriage return is refused by ``parse`` as the
    box script's own fixture check refuses one."""
    return Path(path).read_bytes().decode("utf-8")


def staged(directory) -> "str | None":
    """The family staged in ``directory`` (its ``htg_family.env``), or None when no file is there."""
    path = Path(directory) / ENV_FILE
    return parse(read(path)) if path.is_file() else None


def row(name: str) -> dict:
    """The table's row with its derived fields: the arena file and the tag the box script names logs with."""
    return {"name": name, "tag": name, "arena": f"{name}.nf4", **FAMILIES[name]}


def bake_kwargs(name: str) -> str:
    """bake_nf4's extra keyword arguments as the box script splices them after its two positional ones."""
    text = "".join(f", {k}={v!r}" for k, v in FAMILIES[name]["bake"].items())
    if re.search(r"[\"$`\\\n]", text):
        raise ValueError(f"{name}: bake arguments {text!r} would not survive the box script's double quotes")
    return text


def p4_bar(tokens: int, top_k: int, hidden: int) -> int:
    """P4's bar: 7/8 of the copy the change removes, t * k * H fp32 values (Amendment 5's rule, Amendment 7's families)."""
    return 7 * tokens * top_k * hidden * 4 // 8


def receipt_block(name: str, *, revision: str, experts: int, top_k: int, hidden: int) -> dict:
    """The family block a family box's receipt carries: the family's name and model, and what the process loaded: the
    snapshot's revision (the directory snapshot_download returns is named for it), the experts per module, top-k and
    hidden width."""
    return {"name": name, "model": FAMILIES[name]["model"], "revision": str(revision),
            "experts": int(experts), "top_k": int(top_k), "hidden": int(hidden)}


def expected_block(name: str) -> dict:
    """The block a receipt must carry to bind: the table's own identity and counts."""
    r = FAMILIES[name]
    return {"name": name, "model": r["model"], "revision": r["revision"],
            "experts": r["experts"], "top_k": r["top_k"], "hidden": r["hidden"]}


def shell_fields(name: str) -> list:
    r = row(name)
    r["bake_kwargs"] = bake_kwargs(name)
    out = [str(r[f]) for f in FIELDS]
    for f, v in zip(FIELDS, out):
        if not re.fullmatch(r"[A-Za-z0-9._/=(), '-]*", v):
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
        print(f"htg_family: {exc}", file=sys.stderr)
        return 2
    print("\n".join(fields))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
