# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's family table (bench/rlg/RLG-PREREG-AMENDMENT-4.md, #2211): the one place the box script, the measuring
processes and the reducer read a family other than the registration's Qwen3-30B-A3B from.

A box measures one of these families only when its manifest stages ``rlg_family.env`` beside the runner, holding exactly
one line besides comments, ``RLG_FAMILY=<name>``, for a name in ``FAMILIES``. Without the file nothing here is read and
the kit runs Qwen3-30B-A3B as the registration does. Anything else in the file is refused: by ``rlg_run.sh`` before
anything is installed (exit 9), by ``rlg_measure.py`` before the model loads, and by ``rlg_reduce.py`` as a VOID run.

    python rlg_family.py rlg_family.env      # the box script's reader: the family's fields, one per line, in FIELDS order

Pure Python, no torch: the box script calls it before the install.
"""
import re
import sys
from pathlib import Path

ENV_FILE = "rlg_family.env"
KEY = "RLG_FAMILY"

# The lines of each router's forward and MoE block's forward that Amendment 4 cites (transformers 5.18.0). Every router
# returns (logits, weights, indices) in that order, and the lock returns its own triple in the same order.
_LOGITS = "router_logits = F.linear(hidden_states, self.weight)"
_SOFTMAX = "router_probs = torch.nn.functional.softmax(router_logits, dtype=torch.float, dim=-1)"
_TOPK = "router_top_value, router_indices = torch.topk(router_probs, self.top_k, dim=-1)"
_RENORM = "router_top_value /= router_top_value.sum(dim=-1, keepdim=True)"
_CAST = "router_top_value = router_top_value.to(router_logits.dtype)"
_RETURN = "return router_logits, router_scores, router_indices"

# Amendment 4's table. The revisions are RFM Amendment 4's and HTG Amendment 7's (the repository's pins,
# tests/fixtures/topology_controls/SOURCES.json); the counts are those revisions' config.json (Qwen3.6's text_config).
#   weights_dtype   what the stock router hands the experts as routing weights; the probe on the loaded router must read it,
#                   and Variant A's leaf is R0's capture in it
#   variant_b       Variant B's weights, the router's own arithmetic with its top-k replaced by a gather at the forced
#                   indices: the softmax as the router writes it, the renormalisation when the router does it, the cast when
#                   the router casts
#   norm_topk_prob  the router's attribute (None: the router has none and always renormalises)
#   shared_expert   the MoE block adds a shared expert beside the routed ones (Qwen3.6): the local replay is then read at the
#                   experts' own boundary
#   jitter_noise    the block's training-time jitter (Mixtral), which must be 0
#   min_disk_gb     the checkpoint, the work files and the 38.7 GiB of install and headroom the registration's 100 GB leaves on
#                   Qwen3-30B-A3B, rounded up to the next 10, never under 100
#   unrouted_evidence  whether the zero-gradient check of unrouted experts' slices counts as evidence on this family (Mixtral:
#                   at 512 tokens every expert is routed, so it reads nothing, registered before its box starts)
#   proc_alarm_s    the bound on one rlg_measure.py process (the registration's 2,400 s; Qwen3.6's swaps need longer)
FAMILIES = {
    "olmoe": {
        "model": "allenai/OLMoE-1B-7B-0924-Instruct", "revision": "7f1c97f440f06ce36705e4f2b843edb5925f4498",
        "layers": 16, "experts": 64, "top_k": 8, "hidden": 2048,
        "router": "transformers.models.olmoe.modeling_olmoe:OlmoeTopKRouter",
        "block": "transformers.models.olmoe.modeling_olmoe:OlmoeSparseMoeBlock",
        "router_lines": (_LOGITS, _SOFTMAX, _TOPK, "if self.norm_topk_prob:", _RENORM, _CAST, _RETURN),
        "block_lines": ("_, top_k_weights, top_k_index = self.gate(hidden_states)",
                        "self.experts(hidden_states, top_k_index, top_k_weights)"),
        "weights_dtype": "torch.bfloat16", "norm_topk_prob": False,
        "variant_b": {"softmax": "dtype", "renorm": False, "cast": True},
        "shared_expert": False, "jitter_noise": None, "unrouted_evidence": True,
        "min_disk_gb": 100, "proc_alarm_s": 2400,
    },
    "mixtral": {
        "model": "mistralai/Mixtral-8x7B-Instruct-v0.1", "revision": "eba92302a2861cdc0098cc54bc9f17cb2c47eb61",
        "layers": 32, "experts": 8, "top_k": 2, "hidden": 4096,
        "router": "transformers.models.mixtral.modeling_mixtral:MixtralTopKRouter",
        "block": "transformers.models.mixtral.modeling_mixtral:MixtralSparseMoeBlock",
        "router_lines": (_LOGITS, "router_probs = torch.nn.functional.softmax(router_logits.float(), dim=-1)", _TOPK,
                         _RENORM, "router_scores = router_top_value", _RETURN),
        "block_lines": ("_, top_k_weights, top_k_index = self.gate(hidden_states)",
                        "hidden_states = self.experts(hidden_states, top_k_index, top_k_weights)"),
        "weights_dtype": "torch.float32", "norm_topk_prob": None,
        "variant_b": {"softmax": "float", "renorm": True, "cast": False},
        "shared_expert": False, "jitter_noise": 0.0, "unrouted_evidence": False,
        "min_disk_gb": 130, "proc_alarm_s": 2400,
    },
    "qwen36": {
        "model": "Qwen/Qwen3.6-35B-A3B", "revision": "995ad96eacd98c81ed38be0c5b274b04031597b0",
        "layers": 40, "experts": 256, "top_k": 8, "hidden": 2048,
        "router": "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe:Qwen3_5MoeTopKRouter",
        "block": "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe:Qwen3_5MoeSparseMoeBlock",
        "router_lines": (_LOGITS, _SOFTMAX, _TOPK, _RENORM, _CAST, _RETURN),
        "block_lines": ("_, routing_weights, selected_experts = self.gate(hidden_states_reshaped)",
                        "expert_output = self.experts(hidden_states_reshaped, selected_experts, routing_weights)",
                        "expert_output = expert_output + shared_expert_output"),
        "weights_dtype": "torch.bfloat16", "norm_topk_prob": None,
        "variant_b": {"softmax": "dtype", "renorm": True, "cast": True},
        "shared_expert": True, "jitter_noise": None, "unrouted_evidence": True,
        "min_disk_gb": 120, "proc_alarm_s": 3600,
    },
}

# What the box script reads, one line each, in this order.
FIELDS = ("name", "model", "revision", "tag", "min_disk_gb", "layers", "proc_alarm_s")

_LINE = re.compile(r"RLG_FAMILY=([a-z0-9]+)")


def parse(text: str) -> str:
    """The family a staged file names. ``ValueError`` for anything but one ``RLG_FAMILY=<name>`` line besides blank and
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
    """The family staged in ``directory`` (its ``rlg_family.env``), or None when no file is there."""
    path = Path(directory) / ENV_FILE
    return parse(read(path)) if path.is_file() else None


def row(name: str) -> dict:
    """The table's row with its derived field: the tag the box script names its fetch log and summary line with."""
    return {"name": name, "tag": name, **FAMILIES[name]}


def gated_counts(n_layers: int) -> tuple:
    """(end to end, local replay): dL/d(embeddings) and seven statistics per MoE layer; seven per layer in the replay.
    The registration's 337 and 336 are gated_counts(48)."""
    return 1 + 7 * n_layers, 7 * n_layers


def receipt_block(name: str, *, revision: str, layers: int, experts: int, top_k: int, hidden: int, router: str,
                  block: str, weights_dtype: str, outputs: list, norm_topk_prob, shared_expert: bool,
                  jitter_noise) -> dict:
    """The family block a family box's receipt carries: the family's name and model, and what the process loaded: the
    snapshot's revision, its decoder layers, the router's expert count and top-k, the hidden width, the router's and the
    MoE block's classes as ``module:qualname``, and what the probe of the stock routers read before any hook was installed
    (the weights' dtype, the three outputs' kinds in order), the router's ``norm_topk_prob``, whether the block has a shared
    expert, its jitter."""
    return {"name": name, "model": FAMILIES[name]["model"], "revision": str(revision), "layers": int(layers),
            "experts": int(experts), "top_k": int(top_k), "hidden": int(hidden), "router": str(router),
            "block": str(block), "weights_dtype": str(weights_dtype), "outputs": list(outputs),
            "norm_topk_prob": norm_topk_prob, "shared_expert": bool(shared_expert), "jitter_noise": jitter_noise}


OUTPUTS = ["logits", "weights", "indices"]


def expected_block(name: str) -> dict:
    """The block a receipt must carry to bind: the table's own identity and counts."""
    r = FAMILIES[name]
    return {"name": name, "model": r["model"], "revision": r["revision"], "layers": r["layers"],
            "experts": r["experts"], "top_k": r["top_k"], "hidden": r["hidden"], "router": r["router"],
            "block": r["block"], "weights_dtype": r["weights_dtype"], "outputs": list(OUTPUTS),
            "norm_topk_prob": r["norm_topk_prob"], "shared_expert": r["shared_expert"], "jitter_noise": r["jitter_noise"]}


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
        print(f"rlg_family: {exc}", file=sys.stderr)
        return 2
    print("\n".join(fields))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
