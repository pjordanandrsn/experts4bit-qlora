# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""LGC's constants and decisions (LGC-PREREG.md). Standard library only: the box, the reducer and the launch folder all read this file."""
import math
import re
import statistics

SCHEMA = "lgc/1"
MODEL, REVISION = "Qwen/Qwen3-30B-A3B", "ad44e777bcd18fa416d9da3bd8f70d33ebb85d39"
ARCHITECTURE, MODEL_TYPE, LAYERS = "Qwen3MoeForCausalLM", "qwen3_moe", 48   # as its config.json says; asked for before that file is fetched
DEVICE = "cuda"                                                       # "cpu" only in the rehearsal (tests/test_lgc_box.py)
#: the release candidates: distribution, version, the public commit its wheel is built from, the wheel's file name and sha256
CANDIDATES = {
    "loggetta": {"version": "0.8.0", "commit": "b29a9d7ae8ba466e5ff2e21d356cc9f596e5a194",
        "wheel": "loggetta-0.8.0-py3-none-any.whl", "sha256": "fcf2dd15573c7e3c12066869dc179a8e257f0f3c6af0af85496cfed41b2f0d01"},
    "experts4bit-qlora": {"version": "0.61.0", "commit": "77eb658ae11a14771839624a4c53fa8be38f2182",
        "wheel": "experts4bit_qlora-0.61.0-py3-none-any.whl", "sha256": "8e53c07d7c42f1aeb1ab928829b5b322ada7f5b38822bda73ede05c209a14642"},
    "grouped-nf4-gemm": {"version": "0.54.0", "commit": "4dd4f227dfc5bc9b40640e9f775ada5f00037fc6",
        "wheel": "grouped_nf4_gemm-0.54.0-py3-none-any.whl", "sha256": "493e55e0ee7f67bc6e30510f584b22a1213bf0dd20966bd03e7d3641db9d7f14"}}
#: what turns the rows into tokens, held at the versions the digests below were made with. Everything else is what the index gives a reader
PACKAGES = {"transformers": "5.27.1", "tokenizers": "0.23.3", "jinja2": "3.1.6"}

#: the candidate's own test of its optimizer step, with its part for a card: its file there, and the sha256 of it
OPTIMIZER_TEST = ("test_optimizer_copy.py", "test_on_a_card", "475160d97f6cba379aab58bbf14f8e9614edc77067bedb8e32b9f778971d60d5")

# ---- what every arm trains: read from the arm's own receipt and compared with this ----------------------------------------
ROWS_PER_UPDATE = 8
RECIPE = {"blocks": 844, "seq_len": 1024, "passes": 1, "examples_used": 1750, "loss_tokens": 93560,
          "token_stream_sha256": "b4d241cc00662598bf5b6f84101f3fbbe58309b709688970a0a996989a0d28a3",
          "loss_mask_sha256": "6f8822e95316c3c06eeb745a5f3134c68ad3c1b255289f09b54fa96af64809e5",
          "position_sha256": "77778ced3daf11bb28963e446b2be1ee386bc86aa6fb170bf5121b39a64efd68"}
UPDATES, LAST_UPDATE_ROWS = 106, 4
#: the same for the extra runs, which train the screen's rows
SHORT = {"blocks": 153, "seq_len": 1024, "passes": 1, "examples_used": 300, "loss_tokens": 16007,
         "token_stream_sha256": "bff8ca34e26e0051ca68806c07bd7295088f5a3c954b3cf0b38107239a2da8de",
         "loss_mask_sha256": "c7c45384dbdd679ccde78bef88a35c9c101f0f29fc04b6b531586ef9f793f216",
         "position_sha256": "e50b130476777149bfaa1fe319f822eb5bd0785a761c6fc128c9d0358d424948"}
SHORT_UPDATES = 20
#: the setup fields that decide what is learned; the others say where weights live and which kernel runs, which changes rounding only
LEARNED = ("adapter_dtype", "alpha", "attention_adapter_dtype", "attn_4bit", "blocksize", "quant_type", "r", "train_attention", "train_experts")

# ---- the bars, each for each box ------------------------------------------------------------------------------------------
CHOICE_AT_MOST, FORECAST_WITHIN = 1.10, 0.20
#: a finalist that took more than this many times what its own screen says was held back, and the choice cannot pass beside it
HELD_BACK = 1.25
#: another program used the card during a run: in more than so many looks, one a second, more than so many MiB were in use beyond what was before
#: the run and the most that its own process ever held
SHARED_MIB, SHARED_LOOKS = 100, 10

# ---- the cards ------------------------------------------------------------------------------------------------------------
#: run id's card: nvidia-smi's name, GiB of memory at least and at most, and the groups its screen times
CARDS = {"3060": ("NVIDIA GeForce RTX 3060", 11.0, 12.1, ("host", "attention")),
         "a4000": ("NVIDIA RTX A4000", 15.0, 16.1, ("host", "attention")),
         "4090": ("NVIDIA GeForce RTX 4090", 23.0, 24.1, ("host", "card")),
         "5090": ("NVIDIA GeForce RTX 5090", 31.0, 32.1, ("host", "card", "attention"))}
RUN_ID = re.compile(r"lgc4-(?:(3060|a4000|4090|5090)-([12])|(3060)-(x))(?:-r[1-3])?")
MIN_DISK_GB, MIN_RAM_GIB, MIN_LINK_GBPS, MAX_USED_MIB = 120, 40, 5.0, 600


def driver_refused(version: str) -> str:
    """Why this driver is refused; empty for one that is not. Which driver it was has to be known, and no more: no bar reads the driver's clock flag."""
    return "" if version.strip().split(".")[0].isdigit() else f"the driver's version cannot be read: {version!r}"


def box(run_id: str) -> tuple:
    """``(card's row of CARDS, which host)``. On the second host every order is turned round; ``x`` runs the three extra runs alone."""
    m = RUN_ID.fullmatch(run_id)
    if m is None:
        raise SystemExit(f"{run_id!r} is not one of this lane's run ids")
    return CARDS[m[1] or m[3]], m[4] or int(m[2])


# ---- the screen: ways set by hand, fixed before any box ---------------------------------------------------------------------
#: group: (setup fields it changes, [(rows at a time, loop)]). One model is loaded for each group
GROUPS = {"host": ({"expert_residency": "host", "attn_4bit": False},
                   ((8, "stock"), (4, "stock"), (2, "stock"), (1, "stock"), (4, "layer_major"), (2, "layer_major"), (1, "layer_major"))),
          "card": ({"expert_residency": "device", "attn_4bit": False}, ((8, "stock"), (4, "stock"))),
          "attention": ({"expert_residency": "host", "attn_4bit": True}, ((8, "stock"), (4, "layer_major")))}
#: the group that learns on other weights: it can never give the finalist and no bar reads it, so nothing in it voids a box
APART = "attention"
#: updates of the first look and of the second one, which only the best few get; the first update of each is not timed
FIRST, SECOND, BEST = 3, 6, 3


def ways(group: str, host: int) -> list:
    out = [{"micro_batch": m, "loop": loop} for m, loop in GROUPS[group][1]]
    return out if host == 1 else out[::-1]


def median(reading: dict) -> float:
    return statistics.median(reading["step_seconds"][1:])


def best(readings: list, n: int) -> list:
    """The ``n`` fastest of the first look's readings, slowest first: the second look starts from the other end."""
    return sorted((r for r in readings if r["status"] == "TIMED"), key=median)[:n][::-1]


def unfinished(screens: dict, groups) -> str:
    """What is missing of the screen that gives this card its finalist; empty when every way was looked at and the best ones a second time.
    To run out of memory is an answer. A way that crashed was not looked at."""
    for g in groups:
        if g == APART:
            continue
        s = screens.get(g)
        if s is None:
            return f"screen {g} did not run"
        for look, due in (("first", len(GROUPS[g][1])), ("second", len(best(s["first"], BEST)))):
            if len(s[look]) < due:
                return f"screen {g} ended after {len(s[look])} of {due} ways of its {look} look"
            if crashed := [f"{r['loop']} {r['micro_batch']}" for r in s[look] if r["status"] not in ("TIMED", "DOES_NOT_FIT")]:
                return f"screen {g}: crashed in its {look} look: {', '.join(crashed)}"
    return ""


#: seconds a full run needs beside its updates and one loading: to start, plan, save and check
AROUND_S = 300


def full_run_seconds(screens: dict, refused=()) -> float:
    """What a full run needs on this host by the fastest way timed so far, with as much on top as the choice bar allows; 0 before any was. Ways
    that the planner ``refused`` count only when it refused them all."""
    seen = [(median(r), s["load_seconds"], name_of({**r, "group": g}) in refused) for g, s in screens.items() if g != APART
            for r in s["first"] + s["second"] if r["status"] == "TIMED"]
    seen = [x for x in seen if not x[2]] or seen
    return UPDATES * min(seen)[0] * CHOICE_AT_MOST + min(seen)[1] + AROUND_S if seen else 0


#: a full run's first updates can take far longer than the others, and a screen does not time its own. Its updates are held to the screen without
#: these, and the whole run gets these seconds more for them
WARM_UP, WARM_UP_S = 2, 60


def held_back(final: dict, fixed: dict, load_seconds: float) -> dict:
    """What the finalist's screen says its full run takes, beside what it took: the whole run, and its updates after the warm-up alone, which on a
    fast card are the smaller part of it. ``times`` is the worse of the two."""
    said, steps = (UPDATES - WARM_UP) * fixed["median_step_seconds"], sum(final["receipt"]["measured"]["step_seconds"][WARM_UP:])
    whole = UPDATES * fixed["median_step_seconds"] + load_seconds + AROUND_S + WARM_UP_S
    return {"screen_says_seconds": whole, "took_seconds": final["seconds"], "screen_says_updates_seconds": said, "updates_took_seconds": steps,
            "times": max(final["seconds"] / whole, steps / said)}


def finalists(screens: dict) -> list:
    """The ways that can run in full against the automatic one, in the order in which they are asked for, each with its group, over the groups that
    learn on the automatic run's weights. First the best few of each screen, fastest first: by the second look, or by the first for a way that the
    screen did not get to again. After them the other ways that were timed, by their only look. The first that the planner takes is the finalist."""
    few, others = [], []
    for g, s in screens.items():
        if g == APART:
            continue
        again, top = {(r["micro_batch"], r["loop"]): r for r in s["second"]}, best(s["first"], BEST)
        few += [{**again.get((r["micro_batch"], r["loop"]), r), "group": g} for r in top]
        others += [{**r, "group": g} for r in s["first"] if r["status"] == "TIMED" and r not in top]
    return sorted((r for r in few if r["status"] == "TIMED"), key=median) + sorted(others, key=median)


def nothing_trained(screens: dict, auto, final, ran_out: bool) -> bool:
    """``NOTHING_TRAINED``, on the evidence; ``ran_out``: something shows that memory ran out in a full run."""
    seen = any(r["status"] in ("TIMED", "DOES_NOT_FIT") for g, s in screens.items() if g != APART for r in s["first"])
    return not seen and not finished(auto) and not finished(final) and not ran_out


#: the one condition under which a box says nothing about the choice, whatever its automatic run did; in the plan in these words
NOTHING_TRAINED = "no way of any screen but `attention` was timed or ran out of memory, neither full run finished, and nothing shows that memory ran out in one"


def name_of(way: dict) -> dict:
    """What tells a way from the others."""
    return {k: way[k] for k in ("group", "micro_batch", "loop")}


def options(way: dict) -> list:
    """What a reader would type for this way. The attention stays as the automatic run's: the planner would store it in 4 bits to make room."""
    return ["--micro-batch", str(way["micro_batch"]), "--loop", way["loop"].replace("_", "-"), *GROUP_OPTIONS[way["group"]]]


#: the same for a group's model, and the budget typed when the planner's estimate calls a way too big: the screen has shown whether it is
GROUP_OPTIONS = {g: ["--experts", f["expert_residency"], "--fix", f"attn_4bit={str(f['attn_4bit']).lower()}"] for g, (f, _) in GROUPS.items()}
ANYWAY = ["--vram", "64"]


# ---- the three extra runs, short ones on the screen's rows ---------------------------------------------------------------------
EXTRA = ("tight", "cut", "killed")
#: tight: GiB of host memory left free by a helper that holds the rest of a hard limit; how far off that may be
FREE_GIB, FREE_WITHIN = 26.0, 0.5
#: cut: after this update the card gives the run only this share of the most that its tensors have needed: all of it, and nothing for the gaps that the
#: allocator leaves between them. The first registration's 0.92 was less than any way of this model needs with its gaps
CUT_AFTER, CUT_SHARE = 8, 1.0
#: killed: the update whose line in the output ends it, and the saves there must be by then
KILL_AT, SAVES_BY_THEN = 5, 2

# ---- the two runs that have to start over, on each host of a card whose choice may be a close fit ---------------------------------
OVER, OVER_ON = ("crowded", "squeezed"), ("NVIDIA GeForce RTX 4090",)
#: crowded: GiB of the card that a helper takes once the run has written down its plan, before the load ends. The model alone needs 18.7 with the
#: experts on the card, and the whole run 9.7 without them
TAKEN_GIB = 8
#: squeezed: after update ``CUT_AFTER`` the card gives the run only this share of the most that its tensors have needed, less than the model and its
#: optimizer hold with the experts on the card; and the run that starts over gets no more
SQUEEZED_SHARE = 0.8


def start_over(run_id: str) -> str:
    """The names of those runs on this box."""
    card, host = box(run_id)
    return " ".join(OVER) if host != "x" and card[0] in OVER_ON else ""


# ---- how a run ended ----------------------------------------------------------------------------------------------------------
#: the code of a run that was seen running after its time limit; it does not say who ended it
LATE = 124
#: seconds a killed process gets to be gone. One that stays may hold the card: nothing more is started on it
DIES_WITHIN_S = 60
#: how the tool, torch, the card's libraries and Python say that memory ran out. A line of a run's output with one of these is an explicit error
OUT_OF_MEMORY = re.compile(r"\bout of memory\b|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY|CUBLAS_STATUS_ALLOC_FAILED|\bMemoryError\b|"
                           r"(?:can't|cannot|unable to) allocate memory", re.I)


# ---- one full run, read from its receipt ------------------------------------------------------------------------------------
def off_path(paths, loss, in_chunks, updates: int) -> str:
    """How something that was timed on a card left the package's defaults without a word; empty when it kept them. ``paths``: the counters of its
    process over its ``updates``; ``loss``: the branch that its losses took, and ``in_chunks`` whether its plan takes every one in chunks. The
    fused rotary runs at least once in each layer of each update of this model; other models can train soundly without it, so this is no rule for
    them. A loss in chunks that was refused on the way ran whole from there on, and nothing counts those."""
    if DEVICE == "cpu":                                               # the rehearsal: neither kernel runs there
        return ""
    if not paths:
        return "what its process counted is not there, or cannot be read"
    calls, refused = ((paths.get(k) or {}).get(n) for k, n in (("rotary", "calls"), ("loss", "runtime_refusals")))
    if (calls or 0) < LAYERS * updates:
        return f"the fused rotary ran {calls or 0} times, fewer than once in each of {LAYERS} layers in {updates} updates"
    if loss not in ("chunked", "stock", "mixed"):
        return f"nothing shows how it took its losses: {loss}"
    if refused != 0:
        return f"the loss in chunks was refused on the way: {refused}"
    return f"its plan takes every loss in chunks, and they were: {loss}" if in_chunks and loss != "chunked" else ""


#: the tool calls count only when the adapter says token by token what it says in one pass: over so many questions, and with the median of their
#: worst differences under this share of the largest value. In bf16 a sound model is not exact: two small ones were off by 0.07 in the median
#: and by 0.15 in one question; real faults by 0.25 and more
ASKED, OFF_BELOW = 5, 0.2


def says_otherwise(readings) -> str:
    """Why answers written token by token do not count, from the box script's ``by_step`` of each question; empty when they do."""
    if len(readings) != ASKED:
        return f"{len(readings)} of {ASKED} questions were compared"
    if any(r["layers"] != LAYERS or not r["held"] or r["held"] != [[n] for n in range(r["tokens"] - len(r["held"]), r["tokens"])] for r in readings):
        return "token by token a layer did not have every earlier token at each step"
    if not all(math.isfinite(r["worst_difference"]) and 0 < r["largest"] < math.inf for r in readings):
        return "token by token or in one pass the model gives no numbers"
    off = statistics.median(r["worst_difference"] / r["largest"] for r in readings)
    return "" if off < OFF_BELOW else f"token by token the model does not say what it says in one pass: off by {off:.2f} of the largest value"


def learned(receipt: dict) -> dict:
    return {k: receipt["setup"].get(k) for k in LEARNED}


def recipe_faults(receipt: dict, recipe=None, updates=None) -> list:
    """Where a run's rows and updates differ from the frozen ones; empty when they do not."""
    recipe, updates = recipe or RECIPE, updates or UPDATES
    d, w, c = receipt.get("data") or {}, receipt.get("workload") or {}, receipt.get("correctness") or {}
    got = {**{k: d.get(k) for k in recipe}, "updates": len(c.get("losses") or ()), "rows an update": (w.get("micro_batch") or 0) * (w.get("grad_accum") or 0),
           "rows": w.get("rows"), "updates without a trained token": c.get("steps_without_trained_tokens")}
    want = {**recipe, "updates": updates, "rows an update": ROWS_PER_UPDATE, "rows": recipe["blocks"], "updates without a trained token": 0}
    return [f"{k}: {got[k]!r}, not {want[k]!r}" for k in want if got[k] != want[k]]


def finished(run) -> bool:
    """The run of the box script's ``timed``: ended by itself, trained and checked, with a verified adapter."""
    r = (run or {}).get("receipt") or {}
    return bool(run) and run["rc"] == 0 and r.get("status") == "OK" and bool((r.get("artifacts") or {}).get("adapter"))
