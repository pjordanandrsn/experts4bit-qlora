# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane XFF's family table (bench/xff/XFF-PREREG.md, #2275): the one place the runner, the box script and the reducer read
a family from.

A box measures one family, named by the ``xff_family.env`` its manifest stages beside the runner: exactly one line
besides comments, ``XFF_FAMILY=<name>``, for a name in ``FAMILIES``. Anything else is refused: by ``xff_run.sh`` before
anything is installed (exit 9), by ``xff_box.py`` before the model loads, and by ``xff_reduce.py`` as a VOID run. The
parser is lane RFM's (``bench/rfm/rfm_family.py``: ``parse``, ``read``, ``staged``) by named substitution
(``RFM_FAMILY`` -> ``XFF_FAMILY``).

    python xff_family.py xff_family.env      # the runner's reader: the family's fields, one per line, in FIELDS order

Pure Python, no torch: the runner calls it before the install.
"""
import re
import sys
from pathlib import Path

ENV_FILE = "xff_family.env"
KEY = "XFF_FAMILY"

# The three lines of each router's forward the registration cites (transformers 5.18.0; RFM Amendment 4's, RFM's table):
# the logits in the input's dtype, the fp32 softmax, the top-k over it. The tripwire checks them in the installed source.
_LOGITS = "router_logits = F.linear(hidden_states, self.weight)"
_TOPK = "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)"
_SOFTMAX = "router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)"

# XFF-PREREG.md "The families", "The fixture" and "The boxes and the spend". The model, revision, layers, experts, top_k,
# hidden, router and router_lines are RFM's table (tests/test_xff_kit.py asserts they agree with bench/rfm/rfm_family.py);
# widths and lengths are step 0 of P140's plan counted with the pinned tokenizer under transformers 5.18.0; weights_dtype
# is what the stock router hands on (FRL's probe); the floors and the alarms are the registration's (Mixtral's fetch alarm
# by Amendment 1); gated: the repository needs a staged Hugging Face token (Amendment 1: refused before the install).
FAMILIES = {
    "olmoe": {
        "model": "allenai/OLMoE-1B-7B-0924-Instruct", "revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498",
        "cls": "OlmoeForCausalLM", "layers": 16, "experts": 64, "top_k": 8, "hidden": 2048,
        "router": "transformers.models.olmoe.modeling_olmoe:OlmoeTopKRouter",
        "router_lines": (_LOGITS, _SOFTMAX, _TOPK),
        "weights_dtype": "torch.bfloat16",
        "widths": (64, 96, 175, 254), "lengths": ((64, 30), (86, 96), (175, 32), (74, 254)), "real_tokens": 811,
        "min_disk_gb": 60, "min_ram_gb": 64, "fetch_alarm_s": 1800, "process_alarm_s": 1200, "gated": 0,
    },
    "mixtral": {
        "model": "mistralai/Mixtral-8x7B-Instruct-v0.1", "revision": "eba92302a2861cdc0098cc54bc9f17cb2c47eb61",
        "cls": "MixtralForCausalLM", "layers": 32, "experts": 8, "top_k": 2, "hidden": 4096,
        "router": "transformers.models.mixtral.modeling_mixtral:MixtralTopKRouter",
        "router_lines": (_LOGITS, "router_probs = torch.nn.functional.softmax(router_logits.float(), dim=-1)", _TOPK),
        "weights_dtype": "torch.float32",
        "widths": (68, 103, 179, 266), "lengths": ((68, 32), (94, 103), (179, 35), (84, 266)), "real_tokens": 861,
        "min_disk_gb": 150, "min_ram_gb": 98, "fetch_alarm_s": 3600, "process_alarm_s": 1800, "gated": 1,
    },
}

# What the runner reads, one line each, in this order.
FIELDS = ("name", "model", "revision", "min_disk_gb", "min_ram_gb", "layers", "fetch_alarm_s", "process_alarm_s", "gated")

_LINE = re.compile(r"XFF_FAMILY=([a-z0-9]+)")


def parse(text: str) -> str:
    """The family a staged file names. ``ValueError`` for anything but one ``XFF_FAMILY=<name>`` line besides blank and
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
    """A staged file's text, byte for byte: no newline translation, so a carriage return is refused by ``parse``."""
    try:
        return Path(path).read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return f"<{ENV_FILE} is not UTF-8>\n"


def staged(directory) -> "str | None":
    """The family staged in ``directory`` (its ``xff_family.env``), or None when no file is there."""
    path = Path(directory) / ENV_FILE
    return parse(read(path)) if path.is_file() else None


def row(name: str) -> dict:
    return {"name": name, **FAMILIES[name]}


def positions(name: str) -> list:
    """Positions per micro-batch: 2 rows x the micro-batch's width."""
    return [2 * w for w in FAMILIES[name]["widths"]]


def decisions(name: str) -> int:
    r = FAMILIES[name]
    return r["layers"] * r["real_tokens"]


def receipt_block(name, *, revision, cls, layers, experts, top_k, hidden, router) -> dict:
    """The family block a box's record carries: the family's name and model, and what the process loaded."""
    return {"name": name, "model": FAMILIES[name]["model"], "revision": str(revision), "cls": str(cls),
            "layers": int(layers), "experts": int(experts), "top_k": int(top_k), "hidden": int(hidden),
            "router": str(router)}


def expected_block(name: str) -> dict:
    """The block a record must carry to bind: the table's own identity and counts."""
    r = FAMILIES[name]
    return {"name": name, "model": r["model"], "revision": r["revision"], "cls": r["cls"], "layers": r["layers"],
            "experts": r["experts"], "top_k": r["top_k"], "hidden": r["hidden"], "router": r["router"]}


def shell_fields(name: str) -> list:
    r = row(name)
    out = [str(r[f]) for f in FIELDS]
    for f, v in zip(FIELDS, out):
        if not re.fullmatch(r"[A-Za-z0-9._/-]+", v):
            raise ValueError(f"{name}: {f} {v!r} is not safe for the runner")
    return out


def main(argv) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    try:
        fields = shell_fields(parse(read(argv[1])))
    except (OSError, ValueError) as exc:
        print(f"xff_family: {exc}", file=sys.stderr)
        return 2
    print("\n".join(fields))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
