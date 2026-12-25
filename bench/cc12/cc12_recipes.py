# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CC12's constants (CC12-PREREG.md): the arms, the pins, the bars, and the rule that picks each arm's worst steps. Standard library only.

A recipe changes in ``ARMS`` and nowhere else; ``cc12_box.py plan --freeze`` then writes ``cc12_steps.json`` again."""
import hashlib
import json
import math

MODEL, REVISION = "Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
CONFIG_SHA256 = "2850ddb3bf7aecad20b611e2d44f3077fc8193f4827c93beddd4c02ad63c2297"
LAYERS = 48
GNF4_SHA = "5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d"                      # grouped-nf4-gemm 0.52.0, what pip installs
#: sha256 over experts4bit_qlora/'s Python files (package_digest) in the registered tree, c161040fff18edcb67432476d5b610216771c160
PACKAGE_SHA256 = "f3e53e2e5585797d40beccbabdbb028f63668d32b2740a4df7d3efe156fc8fdb"
#: Amendment 1: the same digest in the tree where a layer-major update chunks all its losses once their whole logits pass the limit (#2362)
UPDATED_PACKAGE_SHA256 = "3872efb44927e0fad492d7d518c24a13d4a039e631b01e5e252b0d6fe4aeecad"
#: Amendment 2: main's package when it was written
SET_PACKAGE_SHA256 = "a6b4af53c671d5ea0ce04e68bd917e186fe85c9e9fabf668c61c61e0259ece28"
#: Amendment 4: the package that keeps room for the driver
ROOM_PACKAGE_SHA256 = "030e17474f7ba03e5e2e922fc62469547b4ed19a14f16358badc1def2ffdb34c"
#: Amendment 5: the same, naming the card by its number where PyTorch asks for one
NUMBERED_PACKAGE_SHA256 = "2d824279a5e77bd35c5d6ffadf66cc0653488e0ca4e3a4d2f5d21eea1b269b45"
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
# "worst_of" is the arm whose worst steps it takes, where they are not its own; its spare steps go by their numbers in the run too.
_LONG = {"OFFLOAD_EXPERTS": "1", "LAYER_MAJOR": "1", "SEQ": "1024", "TOKEN_BUDGET": "2048", "GRAD_ACCUM": "4", "N_TRAIN": "3000"}
ARMS = {
    "default": {"rows": "alpaca", "timed": TIMED, "spare": 0, "run": 1000, "env": {"OFFLOAD_EXPERTS": "1", "LAYER_MAJOR": "1"}},
    "long": {"rows": "tools", "timed": TIMED, "spare": 0, "run": None, "env": {**_LONG, "E4B_CHUNKED_LM_LOSS": "1"}},
    "long_auto": {"rows": "tools", "timed": 0, "spare": 6, "run": None, "env": _LONG},
    "stock": {"rows": "alpaca", "timed": TIMED, "spare": 0, "run": 1000, "env": {"OFFLOAD_EXPERTS": "1", "FAST_TRAIN": "1"}},
    "long_set": {"rows": "tools", "timed": 0, "spare": 6, "run": None, "env": {**_LONG, "E4B_CHUNKED_LM_LOSS": "1"}, "worst_of": "long_auto"},
}
PLANNED = ("default", "long", "long_auto", "stock")                    # the plan's; Amendment 2 added the last one
#: one box of an amendment takes one arm, for 19 steps, on a package of its own: {the run id, or its beginning: (arm, package)}
AMENDED = {"cc12-5070u-": ("long_auto", UPDATED_PACKAGE_SHA256), "cc12-5070c-": ("long_set", SET_PACKAGE_SHA256),
           "cc12-3060c-": ("long_set", SET_PACKAGE_SHA256),            # Amendment 3
           "cc12-5070m-1": ("long_set", ROOM_PACKAGE_SHA256), "cc12-3060m-1": ("long_set", ROOM_PACKAGE_SHA256),            # Amendment 4
           "cc12-5070m-2": ("long_set", NUMBERED_PACKAGE_SHA256), "cc12-3060m-2": ("long_set", NUMBERED_PACKAGE_SHA256)}    # Amendment 5: no third
#: Amendment 4: the margin the package must have kept, the least of the card that may be free at any sample from then to the end of the last
#: step, the seconds between samples, and what still counts as watched: the longest stretch without a sample, and the fewest a second overall.
MARGIN_MIB, LEAST_FREE_MIB, SAMPLE_S, LONGEST_GAP_S, LEAST_SAMPLES_A_S = 256, 128, 0.1, 5.0, 5.0
#: GB: what the package's own estimate allows each arm's measured steps at most, by cc12_bound.py, the same for the three cards
#: "updated" is Amendment 1's `long_auto`, "long_set" Amendment 2's arm.
BOUND_GB = {"default": 11.61, "long": 10.83, "long_auto": 12.67, "stock": 10.11, "updated": 11.6, "long_set": 10.82}
REQUIRED = ("default", "long")          # a run that reads both is read; the others are read too if they ran
DEFAULTS = {"SEQ": 192, "TOKEN_BUDGET": 2048, "GRAD_ACCUM": 4, "N_TRAIN": 2000, "R": 8, "ALPHA": 16, "LR": 2e-4}
VOCAB = 151_936
GATE = 1 << 30
#: E4B_CHUNKED_LM_LOSS=auto chunks a micro-batch's loss from this many padded tokens on (GATE bytes of fp32 logits)
CHUNK_FROM = -(-GATE // (4 * VOCAB))
SHARE = 5                               # Amendment 1: and a whole layer-major update from this part of the card on, 1/SHARE of its GiB rounded up


def amended(run_id):
    """``cc12-5070u-1`` -> (its arm, its package) under Amendment 1, ``cc12-5070c-1`` under Amendment 2, ``cc12-3060c-1`` under Amendment 3,
    ``cc12-5070m-1`` and ``cc12-3060m-1`` under Amendment 4, their one repeat, ``-2``, under Amendment 5; None for a run of the plan."""
    return AMENDED.get(run_id) or AMENDED.get(run_id.rstrip("0123456789"))


def watches_the_room(run_id):
    """Whether this is a run of Amendment 4 or 5, which read how much of the card stays free."""
    return amended(run_id) is not None and run_id.split("-")[1][4:] == "m"


def card_of(run_id):
    """``cc12-3060-1`` -> the card it is for; None for a run id of another form."""
    parts = run_id.split("-")
    if len(parts) != 3 or parts[0] != "cc12" or not parts[2].isdigit():
        return None
    return CARDS[parts[1][:4]] if amended(run_id) else CARDS.get(parts[1])


def package_of(run_id):
    return amended(run_id)[1] if amended(run_id) else PACKAGE_SHA256


def arms_of(run_id):
    return amended(run_id)[:1] if amended(run_id) else PLANNED


def required_of(run_id):
    return amended(run_id)[:1] if amended(run_id) else REQUIRED


def limit_of(card_bytes):
    """Amendment 1: the bytes of whole logits one layer-major update may hold on a card of this size before all its losses are chunked."""
    return max(GATE, (math.ceil(card_bytes / 2**30) << 30) // SHARE)


LIMIT = limit_of(12 << 30)              # what Amendment 1's last step was picked for


def kept_whole(micro_batches, chunked_from, limit=None):
    """The padded tokens of each (rows, width) whose loss keeps whole logits, and 0 for one taken in chunks. ``limit`` is Amendment 1's."""
    kept = [r * w if r * w < chunked_from else 0 for r, w in micro_batches]
    return [0] * len(kept) if limit is not None and sum(kept) * 4 * VOCAB > limit else kept


def settings(arm):
    """The trainer's numbers under this arm, as its module must read them back."""
    env = ARMS[arm]["env"]
    return {k: type(v)(env.get(k, v)) for k, v in DEFAULTS.items()}


def chunk_from(arm):
    return 0 if ARMS[arm]["env"].get("E4B_CHUNKED_LM_LOSS") == "1" else CHUNK_FROM


def worst_by(arm):
    """The name of its list of worst steps in the table: the size from which the losses of the arm they were picked for are chunked."""
    return str(chunk_from(ARMS[arm].get("worst_of", arm)))


def spare_numbers(arm, listed):
    """Which steps of the run its spare ones are. The stream is left where it is for them, so they follow the last of the worst steps."""
    n = ARMS[arm]["spare"]
    return [listed[-1]["step"] + 1 + i for i in range(n)] if "worst_of" in ARMS[arm] else [None] * n


def key(arm, budget=None):
    """What decides an arm's micro-batches."""
    s = settings(arm)
    return f"{ARMS[arm]['rows']}/{s['N_TRAIN']}/{s['SEQ']}/{budget or s['TOKEN_BUDGET']}/{s['GRAD_ACCUM']}"


def worst(steps, chunked_from, answers, limit=None):
    """The steps of a run to measure after the timed ones: the numbers of those that rank first by one of these, in this order.
    ``steps`` holds one list of (rows, width) a step, ``answers`` the answer tokens of the same micro-batches. A micro-batch below
    ``chunked_from`` padded tokens keeps its whole logits, unless ``limit`` is given and those of its step pass it together.

    1. the most tokens with whole logits; 2. the same by place in the step, since the last loss is computed on top of the others';
    3. the most padded tokens; 4. the largest micro-batch; 5. the longest row; 6. the most rows; 7. the most answer tokens in a micro-batch
    whose loss is taken in chunks, since a chunk holds answers only. Ties go to the step with more tokens, then to the earlier one."""
    def total(s):
        return sum(r * w for r, w in s)
    kept = [kept_whole(s, chunked_from, limit) for s in steps]
    ranks = [[sum(k) for k in kept]]
    ranks += [[k[i] for k in kept] for i in range(len(steps[0]))]
    ranks += [[total(s) for s in steps], [max(r * w for r, w in s) for s in steps], [max(w for _, w in s) for s in steps],
              [sum(r for r, _ in s) for s in steps],
              [max(0 if m else n for m, n in zip(k, a)) for k, a in zip(kept, answers)]]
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


def steps_wanted(arm, frozen, update=None):
    """The arm's STEPS: warm-up, timed, worst and spare, then those Amendment 1 adds. Amendment 2 takes the same."""
    return WARM + ARMS[arm]["timed"] + len(frozen[key(arm)]["worst"][worst_by(arm)]) + ARMS[arm]["spare"] + len(update["more"] if update else ())
