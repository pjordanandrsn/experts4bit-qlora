"""bench/fullpass/fullpass_read.py: one whole run that reads, and for every rule in the plan a run that breaks only that rule.

The runs are written here by hand. What this cannot show: that a real box writes these files, which the CPU rehearsal is for.
"""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import test_fullpass_answer as answers  # noqa: E402
from test_fullpass_answer import made  # noqa: E402, F401

from bench.fullpass import fullpass_read as R  # noqa: E402

SIDES = ("e4b", "unsloth")
BASE = {"digest": "b" * 64, "raw_ok": True, "n_slots": 12723}
P = R.P
CLOCK = {"start": 20.0, "load": 60.0, "matched_start": 5.0, "first_step": 30.0, "other_steps": 1000.0, "save": 5.0}


def seconds(clock):
    whole = sum(clock.values())
    return {"parts": clock, "with_our_start": whole, "seconds": whole - clock["matched_start"]}


def trained(side, **parts):
    n = 375
    kinds = {"experts": P.BF16, "attention": P.FP32 if side == "e4b" else P.BF16}
    rec = {**{k: {t: P.ADAPTERS[k]} for k, t in kinds.items()}, "rounding": None if side == "e4b" else {"enabled": True, "in_the_update": True, "bf16_weights": 576, "bf16_weights_covered": 576, "seed": 1}}
    env = {"torch": P.TORCH, **P.PINS, **{k: P.STACK[k] for k in P.STACK_IN_RECEIPT}, "commits": {k: c for k, (_, c) in P.SOURCE.items()}, "unsloth_env": dict(P.ARM_ENV)}
    loop = {"loop": "plain", "mixed_precision": "no", "max_grad_norm": 1.0} if side == "e4b" else {
        "loop": "trainer", "callbacks": ["trl.x"], "mixed_precision": "no", "settings": {**R.SETTINGS, "max_steps": n, "max_length": None, "padding_free": True, "max_seq_length": 2048}, "aux_loss_enabled": False}
    return {"framework": side, "steps": n, "clock": seconds({**CLOCK, **parts}), "step_ms": [2700.0] * n, "losses": [2.07, 1.98] + [0.5] * (n - 2), "losses_finite": True,
            "lr_per_step": R.schedule(n), "recipe": {**R.RECIPE, "steps": n}, "loop": loop, "other_optimizer_steps": 0,
            "given": {"wrong": [], "again": 0, "positions": [4000] * n, "forwards": 1500, "in_one_row": 0 if side == "e4b" else 1500},
            "start_sha_as_bf16": "s" * 64, "matched_start": {"n_slots_set": R.ADAPTER_SLOTS, "n_slots_expected": R.ADAPTER_SLOTS, "complete": True, "b_nonzero": []},
            "loaded": {"n_layers": 48, "n_patched": 48, "n_attn4": 192, "moe_backend_selected": None if side == "e4b" else "grouped_mm"},
            "adapter_precision": {"before_step_1": rec, "after_the_last_step": copy.deepcopy(rec)}, "matmul_settings": {}, "peak_bytes": 20 * 10**9, "arm_hook": {"record": {"edges": []}},
            "saved": {"file": "x", "bytes": 1, "types": [P.BF16], "differs": None, "finite": True}, "unsloth_state": None if side == "e4b" else {"steps": [{"graphs": "off", "foreign_step_hooks": []}] * n, "layers_kept": [[10] * 4] * n, "weight_cache": {}},
            "common": {"sha256": f"sha-{side}", "n_slots": R.ADAPTER_SLOTS}, "base": dict(BASE), "env": env, **({"first_step": dict(FIRST_STEP), "rotary": {"patched_modules": 1, "calls": 144000, "kernels": None}} if side == "e4b" else {})}


FIRST_STEP = {"base": {"model": "m"}, "batch": "b" * 64, "objective": "the loss"}


def gate_record(n=R.GATED_TENSORS, tolerance=R.GATE, commit=None, control=True, off=(), repeats=True, left_out=()):
    """Four experts in each tensor, and the last one got no token."""
    g = torch.cat([torch.ones(3, 2, 2), torch.zeros(1, 2, 2)])
    one = {"schema": R.grad_gate.SCHEMA, "reading": "r1", "mode": "train", "loss": 1.5, "objective": FIRST_STEP["objective"], "base": FIRST_STEP["base"], "seed": 0, "adapters_sha256": "a" * 64,
           "batch_sha256": FIRST_STEP["batch"], "commits": {k: commit or P.SOURCE[k][1] for k in R.GATED}, "expected_from": "installed adapters", "left_out": {"trains": [], "adapters": list(left_out)},
           "frozen": [], "grads": {f"t{i}": g for i in range(n)}, "arm": "plain"}
    bent = torch.cat([g[:1] * 1.1, g[1:]])
    new = {**one, "reading": "r2", "arm": "fused", "grads": {**one["grads"], "t0": g * 1.004, **{k: bent for k in off}}}
    again = {**one, "reading": "r3", "grads": one["grads"] if repeats else {**one["grads"], "t0": g * 1.0001}}
    return R.grad_gate.compare(one, new, tolerance, control=again if control else None)


def against_plain():
    return {"verdict": "PASS", "why": [], "training": True, "modules": 241, "calls": 529, "switched_off": 48, "still_replaced": 0, "positions_lost": 0, "fused_calls": {"rotary": 384, "q/k/v": 384, "norms": 1540},
            "too_far": [], "furthest": {k: {w: [{"name": f"the {w} of one of {k}", "relative": 0.0021 if k == "sums" else 0.0073}] for w in R.COMPARED[k]} for k in R.BARS},
            "worst_gradient": gate_record()["worst"], "slices": gate_record()["slices"]}


class Box:
    """A box's folder. ``change`` edits one file of it."""

    def __init__(self, tmp_path, made, monkeypatch):  # noqa: F811
        self.top, self.d, self.made = tmp_path, tmp_path / R.RUNS, made
        self.d.mkdir()
        made.doc.update(updates={"steps": 375}, train={"trained": 159760}, scorer={"sha256": R.F.S.sha(R.F.D.__file__)})
        for part in ("held", "calibration"):
            made.doc[part]["items_sha256"] = R.F.D.digest([made.rows["items"][i] for i in made.doc[part]["ids"]])
        monkeypatch.setattr(R, "box_why", lambda d: ({"cpu": "a CPU"}, []))
        monkeypatch.setattr(R, "clock_verdict", lambda d, side, r: {"verdict": "PASS", "why": "", "sm_median": 2800})
        wrong = {"untrained": [f"i{i}" for i in range(60)], "e4b": ["i1", "i2"], "unsloth": ["i2"]}
        for side in SIDES:
            self.put(f"train-{side}", trained(side, other_steps=1000.0 if side == "e4b" else 800.0))
            self.put(f"files-{side}", {"holds": True, "share": 1.0})
            self.put(f"gradients-{side}", {"framework": side, "start_sha_as_bf16": "s" * 64, "holds": True, "steps": 3, "wrong": [], "against_plain": against_plain() if side == "e4b" else None})
            for size in (32, 8):
                self.put(f"{side}-calibration-{size}", self.one("calibration", side, (), first=32, batch=size))
            self.put(f"{side}-held", self.one("held", side, wrong[side]))
            self.put(f"own-{side}", {"library": side, "pass": self.one("calibration", side, (), first=32, adapter=None), "loss": {"loss": 0.4}, "loaded": {"differs": None}, "error": None, "seconds": 200.0})
        self.put("untrained-held", self.one("held", "untrained", wrong["untrained"], adapter=None))
        self.put("untrained-untrained_also", self.one("untrained_also", "untrained", [f"i{i}" for i in range(50)], adapter=None))
        self.put("grad_gate-e4b", gate_record())
        self.put("first", {"base": BASE, "step_s": 0.1})
        self.put("common", {"base": BASE, "stopped": None, "sides": {s: {"adapter": {"sha256": f"sha-{s}", "types": ["torch.float32"], "n_slots": R.ADAPTER_SLOTS}, "loss": {"loss": 0.41}} for s in SIDES}})

    def one(self, part, who, wrong, first=None, adapter="", **k):
        form = "chat" if part == "untrained_also" else "raw"
        p = answers.W.one_pass(torch, answers.Scripted(self.made.says(form, wrong)), answers.Tok(), self.made.rows, self.made.doc, part, who, device="cpu", first=first,
                               adapter=f"sha-{who}" if adapter == "" else adapter, **k)
        return p

    def put(self, name, d):
        (self.d / f"{name}.json").write_text(json.dumps(d))

    def change(self, name, edit):
        d = json.loads((self.d / f"{name}.json").read_text())
        edit(d)
        self.put(name, d)

    def gone(self, name):
        (self.d / f"{name}.json").unlink()

    def read(self):
        return R.read(str(self.top), self.made.doc, self.made.rows["items"])

    def wrong(self, name, n, inside=lambda d: d):
        """The first n answers of a pass, changed to wrong ones and scored as such."""
        def edit(d):
            for r in inside(d)["rows"][:n]:
                r.update(R.F.score_row(self.made.rows["items"][r["id"]], "[f(x=0)]"), text="[f(x=0)]")
        self.change(name, edit)


@pytest.fixture()
def box(tmp_path, made, monkeypatch):  # noqa: F811
    return Box(tmp_path, made, monkeypatch)


# ---- a run that reads -----------------------------------------------------------------------------------------------------
def test_a_whole_run_gives_the_time_the_scores_and_the_sentence(box):
    got = box.read()
    assert got["verdict"] == "READ" and got["why"] == [] and got["time"]["seconds"] == {"e4b": 1115.0, "unsloth": 915.0}
    assert got["time"]["faster"] == "unsloth" and got["time"]["gap_percent"] == pytest.approx(100 * 200 / 1115, abs=0.01) and got["time"]["called"]
    q = got["quality"]
    assert (q["sides"]["only_e4b"], q["sides"]["only_unsloth"]) == (0, 1) and q["within_bar"] and q["not_behind"] == {"e4b": True, "unsloth": True}
    assert "to an adapter that scored higher on these items (e4b minus Unsloth: -1.4 points" in got["sentence"] and "95 % interval" in got["sentence"] and "Unsloth's adapter +68.6 points over the untrained model in the chat form" in got["sentence"] and "as good" not in got["text"]
    assert "17.9 % less time" in got["sentence"] and "one run a side" in got["text"].lower()
    assert got["predictions"] == {"F1": "held", "F2": "held", "F3": "held", "F4": "held"}
    json.dumps(got)


def test_a_faster_side_that_scored_a_little_lower_says_so(box):
    box.put("unsloth-held", box.one("held", "unsloth", ["i1", "i2", "i3"]))
    got = box.read()
    assert got["verdict"] == "READ" and "to an adapter that scored no more than 2 points lower on these items (e4b minus Unsloth: +1.4 points" in got["sentence"]
    box.put("unsloth-held", box.one("held", "unsloth", ["i1", "i2", "i3", "i4"]))                          # 2 of 70 items are 2.9 points
    assert "scored" not in box.read()["sentence"]


def test_the_page_names_every_figure_it_rests_on(box):
    text = box.read()["text"]
    for part in ("**1,115.0** | **915.0**", "| the first step | 30.0 | 30.0 |", "375, 159,760", "| positions the model was given, padding included | 1,500,000 | 1,500,000 |", "right, of 70 | 97.1 % | 98.6 %",
                 "The interval covers these test items, not a second training run", "The answering program is ours"):
        assert part in text, part
    assert "unsloth" not in text


def test_the_time_leaves_out_our_start_values_and_shows_them(box):
    got = box.read()["time"]
    assert got["with_our_start"] == {"e4b": 1120.0, "unsloth": 920.0} and got["parts"]["e4b"]["matched_start"] == 5.0


@pytest.mark.parametrize("ours,called", [(800.0, False), (840.0, False), (860.0, True), (500.0, True)])
def test_a_gap_under_five_percent_of_the_slower_time_is_not_called_one(box, ours, called):
    box.change("train-e4b", lambda d: d["clock"].update(seconds({**CLOCK, "other_steps": ours})))
    got = box.read()
    assert got["time"]["called"] is called and ("less time" in (got["sentence"] or "")) is called
    assert got["predictions"]["F3"] == ("held" if ours == 860.0 else "falsified")
    if ours == 500.0:
        assert got["time"]["faster"] == "e4b" and got["sentence"].startswith("e4b")


def test_a_side_that_gained_too_little_or_scored_lower_gets_no_word_on_its_score(box):
    box.put("unsloth-held", box.one("held", "unsloth", [f"i{i}" for i in range(10)]))
    got = box.read()
    assert got["verdict"] == "READ" and got["time"]["called"] and "less time" in got["sentence"] and "scored" not in got["sentence"] and got["predictions"]["F2"] == "falsified"


def test_the_page_opens_with_the_format_when_it_gives_most_of_a_gain(box):
    assert not box.read()["text"].startswith("Most of")
    box.put("untrained-untrained_also", box.one("untrained_also", "untrained", ["i1"], adapter=None))
    assert box.read()["text"].startswith("Most of")


def test_a_share_that_makes_no_sense_as_a_number_is_said_in_words():
    assert [R.format_words(v) for v in (None, -0.2, 0.0, 0.4, 1.0, 1.3)] == ["no gain", "none of it", "0 %", "40 %", "100 %", "more than all of it"]


# ---- no reading at all ------------------------------------------------------------------------------------------------------
def rec(d, when, key, value):
    d["adapter_precision"][when][key] = value


BREAKS = {
    "a missing run": ("train-unsloth", None, "no receipt"),
    "a wrong forward": ("train-e4b", lambda d: d["given"].update(wrong=["step 1, forward 1: other tokens than row r0"]), "other tokens"),
    "too few steps": ("train-e4b", lambda d: d.update(steps=374), "374"),
    "a step without a loss": ("train-unsloth", lambda d: d["losses"].pop(), "losses"),
    "a loss that is no number": ("train-unsloth", lambda d: d.update(losses_finite=False), "finite"),
    "another optimizer": ("train-e4b", lambda d: d.update(other_optimizer_steps=1), "optimizer"),
    "other start values": (("train-e4b", "gradients-e4b"), lambda d: d.update(start_sha_as_bf16="t" * 64), "start"),
    "start values unread": (("train-e4b", "gradients-e4b"), lambda d: d.update(start_sha_as_bf16=None), "start"),
    "a start left incomplete": ("train-e4b", lambda d: d["matched_start"].update(complete=False), "start"),
    "a start with a B": ("train-e4b", lambda d: d["matched_start"].update(b_nonzero=["x"]), "start"),
    "e4b in another precision": ("train-e4b", lambda d: [rec(d, w, "experts", {P.FP32: 192}) for w in d["adapter_precision"]], "default"),
    "a type that changed": ("train-unsloth", lambda d: rec(d, "after_the_last_step", "experts", {P.FP32: 192}), "types"),
    "a pin": ("train-unsloth", lambda d: d["env"].update(peft="0.21.0"), "peft"),
    "a commit": ("train-e4b", lambda d: d["env"]["commits"].update(unsloth="0" * 40), "unsloth"),
    "e4b's own rotary, never used": ("train-e4b", lambda d: d["rotary"].update(calls=0, kernels="0.9"), "fused rotary embedding never ran"),
    "e4b's own rotary, unread": ("train-e4b", lambda d: d.pop("rotary"), "fused rotary embedding never ran"),
    "another first step than the check's": ("train-e4b", lambda d: d["first_step"].update(batch="c" * 64), "the gradient record's batch"),
    "a switch of Unsloth's": ("train-unsloth", lambda d: d["env"]["unsloth_env"].update(UNSLOTH_X="1"), "UNSLOTH_X"),
    "stacks without kernels": ("train-e4b", lambda d: d["loaded"].update(n_patched=47), "47"),
    "another expert backend": ("train-unsloth", lambda d: d["loaded"].update(moe_backend_selected="native"), "native"),
    "the plain loop on both": ("train-unsloth", lambda d: d["loop"].update(loop="plain"), "trainer"),
    "a callback of ours": ("train-unsloth", lambda d: d["loop"]["callbacks"].append("bench.x"), "callbacks"),
    "a hook of ours": ("train-unsloth", lambda d: d["unsloth_state"]["steps"][7].update(foreign_step_hooks=["fullpass_train.Watch"]), "hook of ours"),
    "a rounding that covers a part": ("train-unsloth", lambda d: d["adapter_precision"]["before_step_1"]["rounding"].update(bf16_weights_covered=1), "rounded"),
    "a callback that stops the cache": ("train-unsloth", lambda d: d["unsloth_state"]["weight_cache"].update(user_callbacks_off=1), "callback"),
    "a cache unread": ("train-unsloth", lambda d: d["unsloth_state"].update(weight_cache=None), "unread"),
    "files on disk": ("files-unsloth", lambda d: d.update(holds=False, share=0.7), "memory"),
    "files unchecked": ("files-e4b", None, "memory"),
    "a forward of e4b's done again": ("train-e4b", lambda d: d["given"].update(again=1), "again"),
    "repeats unread": ("train-unsloth", lambda d: d["given"].pop("again"), "again"),
    "rows padded for no reason": ("train-unsloth", lambda d: d["given"].update(in_one_row=0), "without padding"),
    "some rows padded": ("train-unsloth", lambda d: (d["given"].update(in_one_row=1499), d["unsloth_state"].update(packed_rows="mixes")), "without padding"),
    "positions unread": ("train-e4b", lambda d: d["given"].pop("positions"), "positions"),
    "a peak unread": ("train-unsloth", lambda d: d.pop("peak_bytes"), "peak"),
    "an adapter with a value that is no number": ("train-unsloth", lambda d: d["saved"].update(finite=False), "not finite"),
    "a start over fewer weights": ("train-e4b", lambda d: [d["matched_start"].pop(k) for k in ("n_slots_set", "n_slots_expected")], "start"),
    "another learning rate": ("train-e4b", lambda d: d["recipe"].update(lr=1e-4), "lr 0.0001"),
    "another rate as it went": ("train-unsloth", lambda d: d["lr_per_step"].__setitem__(100, 2e-4), "did not go"),
    "no rate read": ("train-e4b", lambda d: d.pop("lr_per_step"), "did not go"),
    "another clip of e4b's": ("train-e4b", lambda d: d["loop"].update(max_grad_norm=0.0), "clipped"),
    "another clip of Unsloth's": ("train-unsloth", lambda d: d["loop"]["settings"].update(max_grad_norm=0.0), "max_grad_norm 0.0"),
    "another weight decay": ("train-unsloth", lambda d: d["loop"]["settings"].update(weight_decay=0.0), "weight_decay 0.0"),
    "rows cut shorter": ("train-unsloth", lambda d: d["loop"]["settings"].update(max_length=1024), "another length: 1024"),
    "rows cut shorter without padding": ("train-unsloth", lambda d: d["loop"]["settings"].update(max_seq_length=1024), "another length: None"),
    "no limit on a padded run": ("train-unsloth", lambda d: d["loop"]["settings"].update(padding_free=False), "another length: None"),
    "a limit unread": ("train-unsloth", lambda d: d["loop"]["settings"].pop("max_length"), "another length: 'unread'"),
    "rows packed": ("train-unsloth", lambda d: d["loop"]["settings"].update(packing=True), "packing True"),
    "the masks not asked for": ("train-unsloth", lambda d: d["loop"]["settings"].pop("completion_only_loss"), "completion_only_loss 'unread'"),
    "the router's loss": ("train-unsloth", lambda d: d["loop"].update(aux_loss_enabled=True), "router"),
    "the router's loss unread": ("train-unsloth", lambda d: d["loop"].pop("aux_loss_enabled"), "router"),
    "another loss from the start": ("train-unsloth", lambda d: d["losses"].__setitem__(0, 2.8), "same loss"),
    "an open clock": ("train-e4b", lambda d: d["clock"]["parts"].pop("save"), "clock"),
    "a clock that does not add up": ("train-e4b", lambda d: d["clock"].update(seconds=5.0), "clock"),
}


@pytest.mark.parametrize("what", BREAKS)
def test_one_broken_rule_of_a_run_leaves_no_reading(box, what):
    names, edit, word = BREAKS[what]
    for name in (names,) if isinstance(names, str) else names:
        box.gone(name) if edit is None else box.change(name, edit)
    got = box.read()
    assert got["verdict"] == "NOT_READ" and len(got["why"]) == 1 and word in got["why"][0], got["why"]
    assert got["time"] is None and got["quality"] is None and got["sentence"] is None and set(got["predictions"].values()) == {"untested"}
    assert "less time" not in got["text"] and "points" not in got["text"]


def test_what_unsloth_does_by_itself_is_read_and_said(box):
    """Padding that its own check asked for, and micro-batches that it did again when memory ran out."""
    box.change("train-unsloth", lambda d: (d["given"].update(in_one_row=0, again=3), d["unsloth_state"].update(packed_rows="mixes", weight_cache={"hits": 1200, "off": 0})))
    text = box.read()["text"]
    assert box.read()["verdict"] == "READ" and "| rows | padded, because its own check" in text and "| forwards done again | 3 |" in text and "| its cache of decoded weights | hits 1,200 |" in text
    assert "| layers kept from checkpointing, of 48 | 10 to 10 in a forward |" in text and "| its compiled graphs | off throughout |" in text


def test_a_padded_run_keeps_its_limit_and_reads(box):
    box.change("train-unsloth", lambda d: (d["loop"]["settings"].update(max_length=2048, padding_free=False), d["given"].update(in_one_row=0), d["unsloth_state"].update(packed_rows="mixes")))
    assert box.read()["verdict"] == "READ"


def test_first_losses_that_differ_by_chance_are_let_through(box):
    """Step 1 has 400 trained tokens and step 2 has 445, so 5 % of a small loss would be chance."""
    for side, two in (("e4b", [0.287, 0.201]), ("unsloth", [0.310, 0.180])):
        box.change(f"train-{side}", lambda d: d["losses"].__setitem__(slice(0, 2), two))
    assert box.read()["verdict"] == "READ"


def test_the_schedule_is_the_one_that_amendment_80_ran():
    folder = Path(R.__file__).parents[1] / "h2h-2026-10-02/tc1/receipts/tc1-5090-pos80/public"
    runs = [json.loads(p.read_text()) for p in sorted(folder.glob("qwen3pos80_*_m_f*.json"))]
    assert len(runs) == 4 and all(max(abs(a - b) for a, b in zip(r["lr_per_step"], R.schedule(r["steps"]), strict=True)) < 1e-8 for r in runs)
    first = [r["losses"][:2] for r in runs]                                                    # the bar on the first two losses has room, but not for another loss
    assert all(max(col) - min(col) < R.FIRST_LOSS / 25 * max(col) for col in zip(*first))


def test_a_box_or_a_card_that_fails_leaves_no_reading(box, monkeypatch):
    monkeypatch.setattr(R, "clock_verdict", lambda d, side, r: {"verdict": "REFUSE" if side == "e4b" else "PASS", "why": "2100 MHz"})
    assert box.read()["verdict"] == "NOT_READ" and "2100 MHz" in box.read()["why"][0]
    monkeypatch.setattr(R, "clock_verdict", lambda d, side, r: {"verdict": "PASS", "why": ""})
    monkeypatch.setattr(R, "box_why", lambda d: ({}, ["no proof"]))
    assert box.read()["why"] == ["no proof"]


# ---- times without a quality reading -------------------------------------------------------------------------------------------
QUALITY = {
    "another base after a training": ("train-unsloth", lambda d: d["base"].update(digest="c" * 64), "base"),
    "another base in the program": ("common", lambda d: d["base"].update(digest="c" * 64), "base"),
    "a base that reads wrongly": ("train-e4b", lambda d: d["base"].update(raw_ok=False), "base"),
    "a base whose raw bytes went unread": ("common", lambda d: d["base"].pop("raw_ok"), "base"),
    "a base with a weight left out": ("train-unsloth", lambda d: d["base"].update(n_slots=12722), "12,723"),
    "a saved file with other values": ("train-e4b", lambda d: d["saved"].update(differs="x: 1 value"), "saved"),
    "another adapter in the program": ("common", lambda d: d["sides"]["e4b"]["adapter"].update(sha256="sha-other"), "adapter"),
    "adapters rounded in the program": ("common", lambda d: d["sides"]["e4b"]["adapter"].update(types=[P.BF16]), "adapter"),
    "a pass that never ran": ("untrained-untrained_also", None, "untrained_also"),
    "a pass short of an answer": ("e4b-held", lambda d: d["rows"].pop(), "e4b"),
    "a held pass in other batches": ("unsloth-held", lambda d: d.update(batches_sha256="x"), "batches_sha256"),
    "a held pass one row at a time": ("e4b-held", lambda d: d.update(batch=1), "batch 1"),
    "a held pass cut short": ("untrained-held", lambda d: d.update(cap=5), "cap 5"),
    "a held pass in the chat form": ("unsloth-held", lambda d: d.update(form="chat"), "form 'chat'"),
    "a pass over another part": ("untrained-held", lambda d: d.update(part="calibration"), "calibration"),
    "a pass for someone else": ("unsloth-held", lambda d: d.update(who="e4b"), "who"),
    "a score that the scorer does not give": ("e4b-held", lambda d: d["rows"][5].update(ok=0), "1 scores of e4b-held"),
    "a form that the scorer does not give": ("e4b-held", lambda d: d["rows"][5].update(form="fenced"), "1 scores of e4b-held"),
    "an answer changed after its score": ("untrained-untrained_also", lambda d: d["rows"][60].update(text="no"), "1 scores of untrained-untrained_also"),
    "a pass with the other adapter": ("e4b-held", lambda d: d.update(adapter="sha-unsloth"), "e4b"),
}


@pytest.mark.parametrize("what", QUALITY)
def test_the_times_stand_without_a_quality_reading(box, what):
    name, edit, word = QUALITY[what]
    box.gone(name) if edit is None else box.change(name, edit)
    got = box.read()
    assert got["verdict"] == "TIME_ONLY" and len(got["why"]) == 1 and word in got["why"][0], got["why"]
    assert got["quality"] is None and got["time"]["called"] and "less time" in got["sentence"] and "scored" not in got["sentence"]
    assert got["predictions"]["F3"] == "held" and got["predictions"]["F1"] == got["predictions"]["F2"] == "untested"


@pytest.mark.parametrize("what,edit,why", [
    ("too slow", lambda d: d.update(seconds=601.0), "10 minutes"),
    ("no answers", lambda d: d.update({"pass": None, "error": "RuntimeError: x"}), "RuntimeError"),
    ("gone", None, "did not answer"),
    ("other values than its file's", lambda d: d["loaded"].update(differs="x: 3 values"), "x: 3 values"),
    ("values that went unread", lambda d: d.update(loaded=None), "unread"),
    ("one row at a time", lambda d: d["pass"].update(batch=1), "batch 1"),
    ("other batches", lambda d: d["pass"].update(batches_sha256="x"), "other batches"),
    ("a shorter answer allowed", lambda d: d["pass"].update(cap=5), "cap 5"),
])
def test_a_side_that_fails_in_its_own_loader_leaves_the_quality_unresolved(box, what, edit, why):
    box.gone("own-unsloth") if edit is None else box.change("own-unsloth", edit)
    got = box.read()
    assert got["verdict"] == "UNRESOLVED" and got["quality"] is None and any(why in w and "Unsloth" in w for w in got["why"]), got["why"]
    assert got["time"]["called"] and "scored" not in got["sentence"] and got["predictions"]["F4"] == ("untested" if edit is None else "falsified") and got["loaders"]["e4b"]["passes"]
    assert "not_behind" not in json.dumps(got) and "Unresolved" in got["text"]


def test_a_failed_loader_test_shows_both_sets_of_answers(box):
    assert "both ways" not in box.read()["text"]
    box.wrong("own-unsloth", 4, inside=lambda d: d["pass"])
    got = box.read()
    assert got["verdict"] == "UNRESOLVED" and "4 scores" in got["why"][0] and got["predictions"]["F4"] == "falsified"
    first, = (line for line in got["text"].splitlines() if line.startswith("| i100 | "))
    assert "### Unsloth's 32 rows, both ways" in got["text"] and "e4b's 32 rows" not in got["text"] and first == "| i100 | right | `'[f(x=100)]'` | wrong | `'[f(x=0)]'` |"
    box.change("own-unsloth", lambda d: d["pass"]["rows"][0].update(R.F.score_row(box.made.rows["items"]["i100"], "a|b`c"), text="a|b`c"))
    assert "`'a\\|b'c'`" in box.read()["text"]                                                   # a cell stays one cell


def test_a_common_program_that_disagrees_with_itself_resolves_nothing(box):
    box.wrong("e4b-calibration-8", 4)
    got = box.read()
    assert got["verdict"] == "UNRESOLVED" and "its own scores" in got["why"][0]


@pytest.mark.parametrize("name,edit", [("unsloth-calibration-32", lambda d: d.update(adapter="sha-e4b")), ("unsloth-calibration-8", lambda d: d.update(adapter=None)),
                                       ("unsloth-calibration-8", lambda d: d.update(batch=32)), ("unsloth-calibration-32", lambda d: d.update(batch=8))])
def test_a_loader_is_not_judged_by_other_answers_than_its_own_adapters(box, name, edit):
    box.change(name, edit)
    got = box.read()
    assert got["verdict"] == "UNRESOLVED" and "another adapter or in other batches" in got["why"][0] and got["predictions"]["F4"] == "untested"


def test_the_page_says_the_figures_that_decide_nothing(box):
    text = box.read()["text"]
    assert "asking it in the chat form alone gives" in text.split("## Time")[0] and "| loss on the 64 calibration rows, own loader | 0.4000 | 0.4000 |" in text
    assert "| the same in the common program | 0.4100 | 0.4100 |" in text and "| rows in both lists | none | none |" in text and "615 of the 821" in text and "load_for_inference" in text
    assert "router's load-balancing loss" in text and "| seconds to its 32 answers, loading included | 200 | 200 |" in text
    box.change("own-e4b", lambda d: d.update(loss={"loss": None, "error": "out of memory"}))
    got = box.read()
    assert got["verdict"] == "READ" and "own loader | unread | 0.4000 |" in got["text"] and got["loaders"]["e4b"]["common_loss"] == 0.41


@pytest.mark.parametrize("change,why", [(lambda doc: doc["scorer"].update(sha256="x"), "frozen scorer"), (lambda doc: doc["held"].update(items_sha256="x"), "items are not the frozen")])
def test_another_scorer_or_other_items_read_no_scores(box, change, why):
    change(box.made.doc)
    got = box.read()
    assert got["verdict"] == "TIME_ONLY" and any(why in w for w in got["why"]) and got["quality"] is None


def test_pythons_own_words_for_a_wrong_answer_are_not_compared(box):
    """Before Python 3.14 they hold the address of a node, which is another one in every process."""
    box.wrong("e4b-held", 1)
    box.change("e4b-held", lambda d: d["rows"][0].update(why="parse: malformed node or string on line 1: <ast.BinOp object at 0x1101b96d0>"))
    assert box.read()["verdict"] == "READ"


@pytest.mark.parametrize("name,verdict", [("e4b-held", "TIME_ONLY"), ("untrained-held", "TIME_ONLY"), ("e4b-calibration-32", "UNRESOLVED"), ("unsloth-calibration-8", "UNRESOLVED"), ("own-unsloth", "UNRESOLVED")])
@pytest.mark.parametrize("key", ["id", "text", "ok"])
def test_an_answer_that_lacks_a_part_is_a_reason_and_no_crash(box, name, verdict, key):
    box.change(name, lambda d: (d["pass"] if name.startswith("own") else d)["rows"][3].pop(key))
    got = box.read()
    assert got["verdict"] == verdict and len(got["why"]) == 1 and got["quality"] is None, got["why"]


@pytest.mark.parametrize("name,verdict", [("e4b-held", "TIME_ONLY"), ("untrained-held", "TIME_ONLY"), ("untrained-untrained_also", "TIME_ONLY"), ("e4b-calibration-32", "UNRESOLVED"),
                                          ("unsloth-calibration-8", "UNRESOLVED"), ("own-unsloth", "UNRESOLVED")])
@pytest.mark.parametrize("edit", [lambda rows: rows.pop(), lambda rows: rows.append(dict(rows[0])), lambda rows: rows.__setitem__(1, dict(rows[0])), lambda rows: rows[0].update(id="i999")])
def test_a_pass_with_a_missing_a_doubled_or_a_strange_item_is_a_reason_and_no_crash(box, name, verdict, edit):
    box.change(name, lambda d: edit((d["pass"] if name.startswith("own") else d)["rows"]))
    got = box.read()
    assert got["verdict"] == verdict and len(got["why"]) == 1 and got["quality"] is None, got["why"]
    assert ("left an answer out" if "calibration" in name else "each of its items exactly once") in got["why"][0]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("edit,why", [(lambda d: d.update(holds=False, wrong=["step 3: 1 of 960 trained tensors, first x.lora_A: zero"]), "x.lora_A: zero"), (lambda d: d.update(steps=1), "nothing named"), (lambda d: d.clear(), "unread")])
def test_no_time_is_read_when_the_first_gradients_do_not_hold(box, side, edit, why):
    box.change(f"gradients-{side}", edit)
    got = box.read()
    emptied = side == "e4b" and why == "unread"                                                    # the comparison with the plain loop went with it
    assert got["verdict"] == "NOT_READ" and len(got["why"]) == 1 + emptied and "first gradients" in got["why"][0] and why in got["why"][0], got["why"]


@pytest.mark.parametrize("record,why", [
    (None, "no grad-gate/1 record"), (dict(off=["t3"]), "1 of 576 gradients different"), (dict(commit="ab" * 20), "package commits"), (dict(n=575), "not every adapter"),
    (dict(tolerance={**R.GATE, "relative": 0.04}), "another bound"), (dict(tolerance={**R.GATE, "relative": 0.3}), "at most 0.05"), (dict(tolerance=None), "1 of 576 gradients different"), (dict(control=False), "no second reading"),
    (dict(repeats=False), "does not repeat itself"), (dict(left_out=["model.x.lora_A"]), "left out 1 installed adapter")])
def test_no_time_is_read_when_the_fast_path_was_not_held_against_the_plain_loop(box, record, why):
    box.gone("grad_gate-e4b")
    if record is not None:
        box.put("grad_gate-e4b", made := gate_record(**record))
        box.change("gradients-e4b", lambda d: d["against_plain"].update(worst_gradient=made["worst"], slices=made["slices"]))
    got = box.read()
    assert got["verdict"] == "NOT_READ" and len(got["why"]) == 1 and got["why"][0].startswith("e4b: its gradients against its plain loop: ") and why in got["why"][0], got["why"]


GAPS = [(k, w) for k, whats in R.COMPARED.items() for w in whats]


def test_each_kind_of_module_has_a_bar_of_its_own(box, monkeypatch):
    monkeypatch.setattr(R, "BARS", dict(experts=0.031, attention=0.032, norms=0.033, router=0.034, sums=0.006))
    for (kind, what) in GAPS:
        for gap, words in ((R.BARS[kind], None), (R.BARS[kind] + 1e-4, f"{R.KINDS[kind]}: the largest distance is unread or above {R.BARS[kind]}")):
            box.change("gradients-e4b", lambda d: d["against_plain"]["furthest"][kind][what][0].update(relative=gap))
            assert [w.split("plain loop: ")[1] for w in box.read()["why"]] == ([words] if words else []), (kind, what)
        box.change("gradients-e4b", lambda d: d["against_plain"]["furthest"][kind][what][0].update(relative=0.001))


@pytest.mark.parametrize("kind,what", GAPS)
@pytest.mark.parametrize("gap", [None, 0.031, -0.01, float("nan"), "0.01", True, "nothing"])
def test_no_time_is_read_when_what_a_module_gave_back_is_too_far_or_unread(box, kind, what, gap):
    """Whatever the check's own verdict says."""
    def edit(d):
        by_what = d["against_plain"]["furthest"][kind]
        by_what.pop(what) if gap == "nothing" else by_what[what][0].update(relative=gap)
    box.change("gradients-e4b", edit)
    got = box.read()
    assert got["verdict"] == "NOT_READ" and got["why"] == [f"e4b: its gradients against its plain loop: {R.KINDS[kind]}: the largest distance is unread or above {R.BARS[kind]}"]


def test_a_record_that_does_not_say_which_experts_it_compared_is_a_reason_and_no_crash(box):
    box.change("grad_gate-e4b", lambda d: d.pop("slices"))
    box.change("gradients-e4b", lambda d: d["against_plain"].pop("slices"))
    [why] = box.read()["why"]
    assert "not of the same reading" in why


def test_a_gap_of_nothing_at_all_is_a_reading(box):
    for kind, what in GAPS:
        box.change("gradients-e4b", lambda d: d["against_plain"]["furthest"][kind][what][0].update(relative=0.0))
    got = box.read()
    assert got["why"] == [] and "the experts 0.0000 (0.03); attention 0.0000 (0.03)" in got["gradients"] and "the sums between modules 0.0000 (0.005)" in got["gradients"]


@pytest.mark.parametrize("change", [dict(verdict="DIFFER"), dict(verdict="VOID"), dict(why=["the output of 3.self_attn is 0.2 away"]), dict(training=False), dict(modules=240), dict(calls=528), dict(switched_off=47), dict(still_replaced=1), dict(positions_lost=2),
                                    dict(fused_calls={"rotary": 384, "q/k/v": 0, "norms": 1540}), dict(fused_calls={"rotary": 384, "q/k/v": 8, "norms": 1540}), dict(fused_calls={"rotary": 384, "norms": 1540}), dict(fused_calls=None),
                                    dict(worst_gradient={"relative": 0.001}), dict(slices={"compared": 1, "not_exercised": 0})])
def test_a_check_that_says_it_holds_and_shows_something_else_is_not_believed(box, change):
    box.change("gradients-e4b", lambda d: d["against_plain"].update(change))
    got, [key] = box.read(), change
    assert got["verdict"] == "NOT_READ" and all(w.startswith("e4b: its gradients against its plain loop: ") for w in got["why"]) and len(got["why"]) == (3 if change == {"fused_calls": None} else 1), got["why"]
    assert {"fused_calls": "e4b's fused ", "worst_gradient": "not of the same reading", "slices": "not of the same reading"}.get(key, key) in got["why"][0]


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("change", [dict(framework="another"), dict(start_sha_as_bf16="t" * 64), dict(start_sha_as_bf16=None)])
def test_a_check_of_another_side_or_from_other_values_is_not_this_runs(box, side, change):
    box.change(f"gradients-{side}", lambda d: d.update(change))
    got = box.read()
    assert got["verdict"] == "NOT_READ" and len(got["why"]) == 1 and "the check of its first gradients is another side's, or did not start from the values" in got["why"][0]


def test_e4bs_commit_is_this_plans_own_and_amendment_85_keeps_its(monkeypatch, tmp_path):
    from bench.tc1 import pos85
    pins, mine = tmp_path / "pins.json", importlib.util.module_from_spec(R.P.__spec__)
    R.P.__spec__.loader.exec_module(mine)
    pins.write_text(json.dumps({"experts4bit-qlora": {"version": "0.61.0", "commit": "ab" * 20}}))
    mine.repin(pins)
    assert mine.E4B_SHA == mine.SOURCE["experts4bit-qlora"][1] == "ab" * 20 and mine.PINS["experts4bit-qlora"] == "0.61.0" and "ab" * 20 in mine.pins_line() + mine.drive_env()
    assert mine.SOURCE["unsloth"] == pos85.SOURCE["unsloth"] and pos85.PINS["experts4bit-qlora"] == "0.60.0" and pos85.E4B_SHA.startswith("6923073f") and "abab" not in pos85.pins_line()
    pins.write_text(json.dumps({"unsloth": {"version": "2026.12.30", "commit": "cd" * 20}}))                      # read anew before the run, both sides' commits are renewed in the one file
    mine.repin(pins)
    assert mine.SOURCE["unsloth"] == (pos85.SOURCE["unsloth"][0], "cd" * 20) and "unsloth 2026.12.30 @" + "cd" * 20 in mine.pins_line() and "TC1_UNSLOTH_VERSION=2026.12.30" in mine.drive_env()
    for wrong in ({"torch": {"version": "1", "commit": "ab" * 20}}, {"experts4bit-qlora": {"version": "0.61.0", "commit": None}}, {"grouped-nf4-gemm": {"version": "", "commit": "ab" * 20}}):
        pins.write_text(json.dumps(wrong))
        with pytest.raises(SystemExit):
            mine.repin(pins)


def test_a_pass_that_was_never_begun_is_not_said_to_have_begun(box):
    """The box writes down where it stopped, which can be before the pass it names."""
    box.gone("e4b-held")
    box.change("common", lambda d: d.update(stopped="e4b held"))
    [why] = box.read()["why"]
    assert "the box stopped at or before e4b held" in why and "begun" not in why


@pytest.mark.parametrize("text", ["", '{"items": {"i0"', "[]", "{}", '{"items": null}'])
def test_rows_left_half_written_are_read_like_rows_that_were_not_made(tmp_path, monkeypatch, capsys, text):
    (tmp_path / R.RUNS).mkdir()
    (tmp_path / "made.json").write_text(text)
    monkeypatch.setattr(R, "box_why", lambda d: ({}, []))
    monkeypatch.setattr(R.P, "repin", lambda path: None)
    R.main([str(tmp_path), "--made", str(tmp_path / "made.json")])
    assert capsys.readouterr().out.startswith("FULLPASS_READING NOT_READ: ")


def test_a_box_that_stopped_before_its_rows_is_read_as_not_read(tmp_path, monkeypatch, capsys):
    (tmp_path / R.RUNS).mkdir()
    monkeypatch.setattr(R, "box_why", lambda d: ({}, []))
    monkeypatch.setattr(R.P, "repin", lambda path: None)
    R.main([str(tmp_path), "--made", str(tmp_path / "gone.json")])
    assert capsys.readouterr().out.startswith("FULLPASS_READING NOT_READ: ") and json.loads((tmp_path / "reading.json").read_text())["verdict"] == "NOT_READ"
    assert (tmp_path / "READING.md").read_text().startswith("**Not read.**")


def test_one_refusal_does_not_hide_another(box):
    box.change("common", lambda d: d["base"].update(digest="c" * 64))
    box.gone("untrained-untrained_also")
    assert len(box.read()["why"]) == 2
    box.change("train-unsloth", lambda d: d.update(start_sha_as_bf16="t" * 64, steps=374))
    box.change("gradients-unsloth", lambda d: d.update(start_sha_as_bf16="t" * 64))
    assert len(box.read()["why"]) == 2 and any("start" in w for w in box.read()["why"])


def test_the_first_prediction_needs_the_gain_on_both_sides(box):
    box.put("e4b-held", box.one("held", "e4b", [f"i{i}" for i in range(1, 60)]))                  # the untrained model has 11 right, e4b has 11
    got = box.read()
    assert got["verdict"] == "READ" and got["quality"]["useful"] == {"e4b": False, "unsloth": True} and got["predictions"]["F1"] == "falsified"


def test_a_missing_base_comes_before_the_loader_test(box):
    box.gone("own-unsloth")
    box.change("common", lambda d: d["base"].update(digest="c" * 64))
    got = box.read()
    assert got["verdict"] == "TIME_ONLY" and got["predictions"]["F4"] == "untested" and len(got["why"]) == 2
