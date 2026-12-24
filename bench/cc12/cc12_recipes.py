# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CC12's constants (CC12-PREREG.md): the arms, the pins, the bars, and the rule that picks each arm's worst steps. Standard library only.

A recipe changes in ``ARMS`` and nowhere else; ``cc12_box.py plan --freeze`` then writes ``cc12_steps.json`` again."""
import hashlib
import json

MODEL, REVISION = "Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
CONFIG_SHA256 = "2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297"
LAYERS = 48
GNF4_SHA = "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d"                      # grouped-nf4-gemm 0.52.0, what pip installs
#: sha256 over experts4bit_qlora/'s Python files (package_digest) in the registered tree, c161040fff18edcb67432476d5b610216771c160
PACKAGE_SHA256 = "f3e53e2e5585797d40beccbabdbb028f63668d32b2740a4df7d3efe156fc8fdb"
VERSIONS = {"torch": "2.8.0+cu128", "transformers": "5.18.0", "bitsandbytes": "0.50.2", "datasets": "5.2.0"}

#: the 12 GB cards a run id may name, as torch names them. MIN and MAX GiB keep out the 8 GB and 16 GB cards that share a name.
CARDS = {"3060": "NVIDIA GeForce RTX 3060", "4070s": "NVIDIA GeForce RTX 4070 SUPER", "5070": "NVIDIA GeForce RTX 5070"}
MIN_CARD_GIB, MAX_CARD_GIB = 11.0, 12.1
MAX_USED_MIB = 600                      # in use on the card before anything of ours starts
MIN_LINK_GBPS = 5.0                     # pinned host-to-device copy: below it the card is not in a desktop's main slot
MIN_DISK_GB, MIN_RAM_GIB = 90, 40

ALPACA = {"dataset": "tatsu-lab/alpaca", "file": "data/train-00000-of-00001-a09b74b3ef9c3b56.parquet",
          "revision": "dce01c9b08f87459cf36a430d809084718273017",
          "sha256": "06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073"}
#: SAPI's 3,000 tool-calling training rows and its 64 validation rows, in that order, in Alpaca's three columns
TOOLS = {"dataset": "Team-ACE/ToolACE", "file": "data.json", "revision": "6bda777c88d21e5a204703c1ee45597a8fa4f734",
         "sha256": "ba12c083fca7e8da48c67ad5b895e495447da7c66e39a2e19742c082e6cb537e"}
TOOL_PARTS = (("train", 3000), ("val", 64))

WARM, TIMED = 2, 32
EVAL_EVERY = 50                         # the trainer's default
MAX_ALLOCATED = 11_000_000_000          # bytes, the highest at any moment of the process
MIN_ALLOCATED = 1_000_000_000           # no part of this model's run holds less: a smaller peak is not in bytes, or not this run
MAX_HOURS = 8.0
DESKTOP = 800_000_000                   # bytes: what a desktop session is taken to need beside the run. Reported with, never judged

# What a reader types, plus DO_GEN=0: no sample texts before and after. "run" is the training run the time bar is worked out for:
# a number of steps, or None for the first that cover all the rows (the last one also takes some of the next pass). "spare" steps show where a run settles after it ran out of memory.
_LONG = {"OFFLOAD_EXPERTS": "1", "LAYER_MAJOR": "1", "SEQ": "1024", "TOKEN_BUDGET": "2048", "GRAD_ACCUM": "4", "N_TRAIN": "3000"}
ARMS = {
    "default": {"rows": "alpaca", "timed": TIMED, "spare": 0, "run": 1000, "env": {"OFFLOAD_EXPERTS": "1", "LAYER_MAJOR": "1"}},
    "long": {"rows": "tools", "timed": TIMED, "spare": 0, "run": None, "env": {**_LONG, "E4B_CHUNKED_LM_LOSS": "1"}},
    "long_auto": {"rows": "tools", "timed": 0, "spare": 6, "run": None, "env": _LONG},
    "stock": {"rows": "alpaca", "timed": TIMED, "spare": 0, "run": 1000, "env": {"OFFLOAD_EXPERTS": "1", "FAST_TRAIN": "1"}},
}
#: GB: what the package's own estimate allows each arm's measured steps at most, by cc12_bound.py, the same for the three cards
BOUND_GB = {"default": 11.61, "long": 10.83, "long_auto": 12.67, "stock": 10.11}
REQUIRED = ("default", "long")          # a run that reads both is read; the others are read too if they ran
DEFAULTS = {"SEQ": 192, "TOKEN_BUDGET": 2048, "GRAD_ACCUM": 4, "N_TRAIN": 2000, "R": 8, "ALPHA": 16, "LR": 2e-4}
VOCAB = 151_936
#: E4B_CHUNKED_LM_LOSS=auto chunks a micro-batch's loss from this many padded tokens on (1 GiB of fp32 logits)
CHUNK_FROM = -(-(1 << 30) // (4 * VOCAB))


def card_of(run_id):
    """``cc12-3060-1`` -> the card it is for; None for a run id of another form."""
    parts = run_id.split("-")
    return CARDS.get(parts[1]) if len(parts) == 3 and parts[0] == "cc12" and parts[2].isdigit() else None


def settings(arm):
    """The trainer's numbers under this arm, as its module must read them back."""
    env = ARMS[arm]["env"]
    return {k: type(v)(env.get(k, v)) for k, v in DEFAULTS.items()}


def chunk_from(arm):
    return 0 if ARMS[arm]["env"].get("E4B_CHUNKED_LM_LOSS") == "1" else CHUNK_FROM


def key(arm, budget=None):
    """What decides an arm's micro-batches."""
    s = settings(arm)
    return f"{ARMS[arm]['rows']}/{s['N_TRAIN']}/{s['SEQ']}/{budget or s['TOKEN_BUDGET']}/{s['GRAD_ACCUM']}"


def worst(steps, chunked_from, answers):
    """The steps of a run to measure after the timed ones: the numbers of those that rank first by one of these, in this order.
    ``steps`` holds one list of (rows, width) a step, ``answers`` the answer tokens of the same micro-batches. A micro-batch below
    ``chunked_from`` padded tokens keeps its whole logits.

    1. the most tokens with whole logits; 2. the same by place in the step, since the last loss is computed on top of the others';
    3. the most padded tokens; 4. the largest micro-batch; 5. the longest row; 6. the most rows; 7. the most answer tokens in a micro-batch
    whose loss is taken in chunks, since a chunk holds answers only. Ties go to the step with more tokens, then to the earlier one."""
    def whole(m):
        return m[0] * m[1] if m[0] * m[1] < chunked_from else 0

    def total(s):
        return sum(r * w for r, w in s)
    ranks = [[sum(map(whole, s)) for s in steps]]
    ranks += [[whole(s[i]) for s in steps] for i in range(len(steps[0]))]
    ranks += [[total(s) for s in steps], [max(r * w for r, w in s) for s in steps], [max(w for _, w in s) for s in steps],
              [sum(r for r, _ in s) for s in steps],
              [max(0 if whole(m) else n for m, n in zip(s, a)) for s, a in zip(steps, answers)]]
    out = []
    for rank in ranks:
        best = max(range(len(steps)), key=lambda i: (rank[i], total(steps[i]), -i))
        if rank[best] > 0 and best not in out:
            out.append(best)
    return out


def padded(steps):
    """Mean padded tokens a step."""
    return sum(r * w for s in steps for r, w in s) / len(steps)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def package_digest(folder):
    """sha256 over the package's Python files: path and bytes, in path order."""
    h = hashlib.sha256()
    for p in sorted(folder.rglob("*.py"), key=lambda p: p.relative_to(folder).as_posix()):
        body = p.read_bytes()
        h.update(f"{p.relative_to(folder).as_posix()}\0{len(body)}\0".encode() + body)
    return h.hexdigest()


def steps_wanted(arm, frozen):
    """The arm's STEPS: warm-up, timed, worst and spare."""
    return WARM + ARMS[arm]["timed"] + len(frozen[key(arm)]["worst"][str(chunk_from(arm))]) + ARMS[arm]["spare"]
