# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KRM's rules and parts, each by itself: what a box is refused for before anything is installed, the table of layers, the reading of six draws, and the hook's
stand-ins with streams that write down who waits for whom. The run as a whole is rehearsed in tests/test_krm_box.py, which runs beside this file."""
import gzip
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("krm_box_tests", ROOT / "tests" / "test_krm_box.py")
rehearsal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rehearsal)
red, box, Sandbox, KRM, _sha = rehearsal.red, rehearsal.box, rehearsal.Sandbox, rehearsal.KRM, rehearsal._sha


# -- a box that is refused -----------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("code,why,env,case", [
    (78, "E4B_SHA", {"E4B_SHA": "0" * 40}, {}), (78, "KRM_LIMIT", {"KRM_LIMIT": "24"}, {}), (78, "KBL_KEEP", {"KBL_KEEP": "F"}, {}), (13, "free disk", {}, {"disk": 80}), (18, "at most 19", {}, {"mops": 19.01})])
def test_a_box_that_is_refused_costs_no_install(tmp_path, code, why, env, case):
    s = Sandbox(tmp_path)
    assert s.run(env=env, **case) == code and why in s.summary, s.out[-2000:]
    assert "pip" not in s.calls and "fetch" not in s.calls


def test_a_kit_with_an_open_pin_does_not_run(tmp_path):
    s = Sandbox(tmp_path, decided=False)
    if not red.OPEN:
        s.edit("krm_reduce.py", ("OPEN = ()", 'OPEN = ("E4B_SHA",)'))
    assert s.run() == 78 and "still open" in s.summary and "door" not in s.calls


@pytest.mark.parametrize("name", ["kbr_box.py", "kbr_hook.py", "kbr_reduce.py", "kbl_hook.py", "kml_box.py", "tc1_trainer_arm.py"])
def test_a_changed_file_is_refused(tmp_path, name):
    s = Sandbox(tmp_path)
    (s.w / name).write_text((s.w / name).read_text() + "\n")
    assert s.run() == 78 and f"{name} is " in s.summary and "pip" not in s.calls


# -- the parts by themselves ---------------------------------------------------------------------------------------------------------------------------
def test_the_table_is_the_package_s_and_now_is_lane_kbl_s():
    p = subprocess.run([sys.executable, str(KRM / "krm_layers.py"), str(ROOT / "tests" / "fixtures" / "topology_controls" / "qwen3-30b-a3b")], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": ":".join(str(ROOT / x) for x in ("", "bench/kbr", "bench/kbl", "bench/kml", "bench/common"))})
    assert json.loads(p.stdout) == red.TABLES, p.stderr[-2000:]
    assert red.TABLES["now"] == red.kbl.TABLE["F"] and red.SETTINGS["now"] == red.kbl.LIMIT_GB
    assert red.TABLES["now"]["later"][-1] < red.TABLES["room"]["later"][-1] < red.TABLES["all"]["later"][-1]


def test_what_is_staged_and_when_not(monkeypatch):
    monkeypatch.setattr(red, "OPEN", ())
    monkeypatch.setattr(box.red, "OPEN", ())
    names = [Path(f).name for f in box.stage(ROOT).split()]
    assert sorted(names) == sorted(Path(f).name for f in box.FILES if f not in box.kml.BY_THE_DRIVER) and len({Path(f).name for f in box.FILES}) == len(box.FILES)
    pinned = {f: sha for f, sha in box.FILES.items() if not f.startswith("bench/krm/")}
    assert all(pinned.values()) and sum(f.startswith("bench/kbr/") for f in pinned) == 4 and {f for f, sha in pinned.items() if _sha(ROOT / f) != sha} == set()


def _kbr_draw(tag):
    return json.loads(gzip.decompress((ROOT / "bench" / "kbr" / "receipts" / "kbr-5090-1-r2" / "draws" / f"{tag}.json.gz").read_bytes()))


def _six(room=(150.0, 160.0), every=190.0, copies=0.0, slow=0.0):
    """Six draws made from lane KBR's two of arm F: "room" is so many ms faster, its travelling steps take ``copies`` more, and its second draw is slower as a whole."""
    out = {}
    for tag in red.ORDER:
        setting, name = red.split(tag)
        r = _kbr_draw(name)
        less = {"now": 0.0, "room": room[int(name[-1]) - 1], "all": every}[setting] - slow * (tag == "room/F-2")
        own, went = r["arm_hook"]["record"]["own"], [s for s in range(1, 61) if red.travels(tag, s)]
        own["step_ms"] = [x - less + copies * (i + 1 in went) for i, x in enumerate(own["step_ms"])]
        r["clock"] = {"verdict": "PASS"}
        r["arm_hook"]["record"]["moves"] = {"steps": [{"step": s, "out_ms": 50.0, "back_ms": 50.0, "waited_ms": copies, "host_ms": 3.0} for s in went], "late": [], "missing": [],
                                            **({"pieces": red.PIECES, "piece_bytes": red.PIECE, "same_bytes": True} if went else {})}
        out[tag] = r
    return out


@pytest.mark.parametrize("copies,slow", [(0.0, 0.0), (18.0, 0.0), (40.0, 25.0)])
def test_the_copies_are_told_from_the_room_and_from_a_slower_draw(copies, slow):
    """On the lengths and the scatter of lane KBR's real steps."""
    n, none = red.numbers(_six(copies=copies, slow=slow)), red.numbers(_six())
    assert n["copies_ms"] - none["copies_ms"] == pytest.approx(copies, abs=1e-6) and abs(none["copies_ms"]) < 10
    saved = [a - b for a, b in zip(none["saved_ms"]["room"], n["saved_ms"]["room"])]
    assert saved == pytest.approx([0.0, slow], abs=1e-6) and n["saved_ms"]["all"] == pytest.approx([190.0, 190.0]) and n["out_gb_a_second"] == pytest.approx(26.1, abs=0.1)
    assert n["long_micro_batches"] == 44 and n["card_ms_a_position_when_long"]["all"] == n["card_ms_a_position_when_long"]["now"]


def test_the_plan_s_three_answers():
    def says(room, copies=0.0, pace=0.45, now=(1740.0, 1789.0)):
        return red.decide({"saved_ms": {"room": room}, "copies_ms": copies, "card_ms_a_position_when_long": {"all": pace}, "ms_a_step": {"now/F-1": now[0], "now/F-2": now[1]}})
    assert says([100.0, 160.0]) == says([100.0, 100.0], 25.0) == red.GO
    assert says([99.9, 160.0]) == says([100.0, 160.0], 25.1) == says([60.0, 60.0]) == red.SOME
    assert says([59.9, 160.0]) == says([160.0, 59.9], 30.0) == red.STOP
    assert says([100.0, 160.0], pace=0.501) == f"{red.GO}. ALSO {red.REDO}" and says([100.0, 160.0], pace=0.5) == red.GO
    # a slow host saves more by the same room, so it licenses nothing; a quick one saves less, so it stops nothing
    for now in ((1839.1, 1740.0), (1740.0, 1839.1), (2100.0, 2100.0)):
        assert says([150.0, 160.0], now=now) == says([60.0, 160.0], now=now) == red.SLOW and says([59.9, 160.0], now=now) == red.STOP, now
    for now in ((1689.9, 1740.0), (1740.0, 1689.9), (1500.0, 1500.0)):
        assert says([59.9, 160.0], now=now) == red.QUICK and says([60.0, 160.0], now=now) == red.SOME and says([150.0, 160.0], now=now) == red.GO, now
    assert says([150.0, 160.0], now=(1690.0, 1839.0)) == red.GO and says([0.0, 0.0], now=(1690.0, 1839.0)) == red.STOP


#: the host and the plan's digest, as lane KBR's box wrote them down
BOX = json.loads((ROOT / "bench" / "kbr" / "receipts" / "kbr-5090-1-r2" / "draws" / "box.json").read_text())


@pytest.fixture
def judge(monkeypatch):
    """The verdict on six draws made from lane KBR's two. They ran on other pins and with other layers kept, so that lane's own rules on a single draw, which its tests hold, are
    told to find nothing. Everything after them is real."""
    for module, name in ((red.kbr, "unsound"), (red.kbr, "faults"), (red.kml, "faults")):
        monkeypatch.setattr(module, name, lambda *a: [])

    def verdict(six=None, box=BOX, firsts=None, draws=red.ORDER, **checks):
        six = _six() if six is None else six
        first = next(iter(_six().values()))["arm_hook"]["record"]["first_step"]
        said = {s: {a: {"verdict": "PASS", "why": [], "first_step": first} for a in ("D", "F")} for s in red.SETTINGS}
        for name, x in checks.items():
            setting, arm = name.split("_")
            said[setting][arm] = {"verdict": x, "why": ["the reason"], "first_step": first}
        verdict.checks = said
        return red.verdict(six, said, box, BOX["plan_sha256"], firsts, draws)["verdict"]
    return verdict


def _full(r, where="longest_micro_batch", outside=6 * 10 ** 8):
    h = r["arm_hook"]["record"]
    h[where] = {"slots": h[where]["slots"], "out_of_memory": "CUDA out of memory", "outside_the_allocator": outside, "passes": []}
    return r


def test_six_good_draws_are_an_answer(judge):
    assert judge().startswith(red.GO) and judge(_six(room=(50.0, 160.0))).startswith(red.STOP) and judge(_six(room=(80.0, 160.0))).startswith(red.SOME)


@pytest.mark.parametrize("tag", red.ORDER)
def test_a_draw_that_ran_out_of_memory_at_an_untimed_length_is_no_answer_and_ends_the_run(judge, tag):
    for where, outside, says in (("longest_micro_batch", 6 * 10 ** 8, f"{red.NO_ROOM}: {tag} ran the timed steps, but not the longest"), ("longest_micro_batch", 9 * 10 ** 9, f"INCOMPLETE: {tag}: ran the timed"),
                                 ("longest_micro_batch", None, f"INCOMPLETE: {tag}: ran the timed"), ("third_micro_batch", 6 * 10 ** 8, f"INCOMPLETE: {tag}: out of memory at third micro batch, and it is not known why: the longest text had room")):
        six = _six()
        _full(six[tag], where, outside)
        assert judge(six).startswith(says), (where, outside)
        until = red.ORDER[:red.ORDER.index(tag) + 1]
        assert red.next_one(red.GATES, until, judge.checks, six) == "STOP"
        six[tag]["clock"] = {"verdict": "REFUSE"}          # a repeat for the clock would have room by luck, and the evidence would be gone
        assert red.next_one(red.GATES, until, judge.checks, six) == "STOP"


def test_all_six_out_of_memory_are_no_answer(judge):
    """The verdict names the draws and no remedy: the plan lowers the limit of "all" alone."""
    assert judge({t: _full(r) for t, r in _six().items()}).startswith("NO ANSWER: OUT OF MEMORY ON THIS CARD: now/F-1 ran")


def test_a_host_that_makes_its_own_answer_gives_none(judge):
    def at(more, **how):
        six = _six(**how)
        for r in six.values():
            own = r["arm_hook"]["record"]["own"]
            own["step_ms"] = [x + more for x in own["step_ms"]]
        return judge(six)
    assert at(330.0).startswith(f"{red.SLOW}. ") and red.GO not in at(330.0) and "NOT TO BE SET AGAINST 1.45 S" in at(330.0) and at(330.0, room=(50.0, 50.0)).startswith(red.STOP)
    assert at(-200.0, room=(50.0, 50.0)).startswith(f"{red.QUICK}. ") and at(-200.0).startswith(red.GO)


@pytest.mark.parametrize("draws,unknown", [((), red.ORDER), (red.ORDER[:1], red.ORDER[1:]), (red.ORDER[:-1], red.ORDER[-1:])])
def test_receipts_whose_start_nobody_wrote_down_void_the_run(judge, draws, unknown):
    assert judge(draws=draws) == f"VOID: receipts of {', '.join(unknown)}, whose start nobody wrote down"


def test_what_voids_the_run(judge):
    """A box, an order or a repeat that is not the plan's, and draws that did not start from the same adapters: each alone, though all six draws are good."""
    slow = {**_six()["room/F-1"], "clock": {"verdict": "REFUSE"}}
    twice = ("now/F-1", "room/F-1", *red.ORDER[1:])
    assert judge(box={**BOX, "single_thread_mops": 25.0}).startswith("VOID: one core reads 25.0 Mops")
    assert judge(box={**BOX, "plan_sha256": "0" * 64}).startswith("VOID: the box held the plan")
    six = _six()
    six["all/F-2"]["init_sha"] = "another"
    assert judge(six) == "VOID: more than one init_sha"
    assert judge(draws=("room/F-1", "now/F-1", *red.ORDER[2:])).startswith("VOID: the draws started as room/F-1 now/F-1")
    assert judge(firsts={"room/F-1": slow}, draws=twice).startswith(red.GO)
    assert judge(draws=twice).startswith("VOID: the draws started as") and judge(firsts={"room/F-1": slow}).startswith("VOID: the draws started as")
    assert judge(firsts={"room/F-1": slow, "now/F-1": slow}, draws=("now/F-1", *twice)).startswith("VOID: the draws started as")
    for first in (_six()["room/F-1"], _full({**_six()["room/F-1"], "clock": {"verdict": "REFUSE"}})):
        assert judge(firsts={"room/F-1": first}, draws=twice) == "VOID: room/F-1 was repeated, and more than its first try's clock had failed"


@pytest.mark.parametrize("tag", red.ORDER)
@pytest.mark.parametrize("clock", ["REFUSE", "UNREAD", None])
def test_a_draw_whose_clock_failed_is_no_answer(judge, tag, clock):
    six = _six()
    six[tag]["clock"] = {"verdict": clock} if clock else None
    assert judge(six).startswith(f"INCOMPLETE: {tag}: card clock {clock or 'not checked'}")


def test_what_a_gradient_check_makes_of_the_run(judge):
    assert judge(now_D="DIFFER", all_F="DIFFER") == red.NO_REFERENCE
    for setting in red.SETTINGS:
        assert judge(**{f"{setting}_F": "DIFFER"}) == f"STOP: WITH OTHER LAYERS KEPT THE GRADIENTS ARE OTHERS: F in {setting} (the reason)"
        assert judge(**{f"{setting}_F": "DID NOT FIT"}) == f"NO ANSWER: OUT OF MEMORY IN A GRADIENT CHECK: F in {setting} (the reason)"
        assert judge(**{f"{setting}_F": "VOID"}).startswith(f"VOID: A GRADIENT CHECK SAYS NOTHING: F in {setting} (")
        assert judge(**{f"{setting}_F": "NOT RUN"}).startswith(f"INCOMPLETE: A GRADIENT CHECK LEFT NO RECORD: F in {setting} (")
    assert judge(now_D="DID NOT FIT").startswith("NO ANSWER: OUT OF MEMORY IN A GRADIENT CHECK: D (")
    assert judge(room_F="DIFFER", all_F="DID NOT FIT").startswith("STOP: ") and judge(now_F="NOT RUN", all_F="DID NOT FIT").startswith("NO ANSWER: ")
    assert red.next_one(red.GATES, (), judge.checks, {}) == "STOP"


def test_which_host_may_be_set_beside_lane_kbr_s():
    def says(cpu="AMD EPYC 7702P 64-Core Processor", now=(1740.0, 1789.0)):
        return red.unlike_kbr({"cpu": cpu}, {"ms_a_step": {"now/F-1": now[0], "now/F-2": now[1]}})
    box = json.loads((ROOT / "bench" / "kbr" / "receipts" / "kbr-5090-1-r2" / "draws" / "box.json").read_text())
    assert red.unlike_kbr(box, red.numbers(_six())) == [] and [round(red.numbers(_six())["ms_a_step"][f"now/F-{n}"], 1) for n in (1, 2)] == list(red.KBR_MS)
    for same in ("7232P 8", "7402 24", "7F32 8", "7H12 64", "7B12 64", "7K62 48", "7R32 48", "7V12 64"):
        assert says(f"AMD EPYC {same}-Core Processor") == [], same
    for other in ("AMD EPYC 7763 64-Core Processor", "AMD EPYC 7C13 64-Core Processor", "AMD EPYC 7551P 32-Core Processor", "AMD EPYC 9654 96-Core Processor",
                  "AMD Ryzen 9 7950X 16-Core Processor", "Intel(R) Xeon(R) Platinum 8260 CPU @ 2.40GHz", None):
        assert len(says(other)) == 1 and "another generation" in says(other)[0], other
    assert says(now=(1690.0, 1839.0)) == [] and len(says(now=(1689.9, 1740.0))) == len(says(now=(1740.0, 1839.1))) == 1 and len(says(None, (1500.0, 1500.0))) == 2


def test_another_kind_of_host_changes_no_answer_and_is_said_beside_it(judge):
    answer = red.decide(red.numbers(_six()))               # lane KBR's own pace is over 0.50 ms where layers run again, so it says so too
    assert answer.startswith(red.GO) and judge() == answer
    other = judge(box={**BOX, "cpu": "Intel(R) Xeon(R) Gold 6240 CPU @ 2.60GHz"})
    assert other.startswith(f"{answer}. NOT TO BE SET AGAINST 1.45 S: the processor") and len(other) < 500                # the summary keeps 600 characters of it


def test_stand_ins_that_did_not_travel_as_planned_lose_the_draw():
    six = _six()
    assert {t: red.wrong_moves(t, r) for t, r in six.items()} == {t: [] for t in red.ORDER}
    m = six["room/F-1"]["arm_hook"]["record"]["moves"]
    for key, value in (("steps", m["steps"][1:]), ("late", [4]), ("missing", [4]), ("same_bytes", False), ("pieces", 47)):
        r = _six()["room/F-1"]
        r["arm_hook"]["record"]["moves"][key] = value
        assert len(red.wrong_moves("room/F-1", r)) == 1, key
    assert red.wrong_moves("now/F-1", six["room/F-1"]) and red.wrong_moves("room/F-2", six["room/F-1"]) and red.wrong_moves("room/F-1", six["now/F-1"])


#: the hook's stand-ins on a model of 20 layers and four micro-batches a step, with streams that write down what they are asked
HOOK = """
import json, types, torch
import krm_reduce as red
red.PIECES, red.PIECE = 2, 64
import krm_hook as h
told = []
class S:
    def __init__(self, name="side"): self.name = name
    def wait_stream(self, o): told.append(f"{self.name} waits for {o.name}")
class On:
    def __init__(self, s): self.s = s
    def __enter__(self): now.append(self.s)
    def __exit__(self, *_): now.pop()
class Event:
    def __init__(self, enable_timing): pass
    def record(self): told.append(f"mark on {now[-1].name}")
    def elapsed_time(self, o): return 1.0
now = [S("main")]
cuda = types.SimpleNamespace(Stream=S, current_stream=lambda: now[-1], stream=On, Event=Event, synchronize=lambda: None)
torch.Tensor.pin_memory = lambda self: self
torch.Tensor.record_stream = lambda self, s: told.append(f"held for {s.name}: {self.untyped_storage().nbytes()}")
class Layer(torch.nn.Linear):
    def forward(self, x): return super().forward(x)
class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module(); self.model.layers = torch.nn.ModuleList(Layer(4, 4) for _ in range(20))
    def forward(self, x):
        for n, layer in enumerate(self.model.layers):      # every third layer is kept, the others run again
            x = layer(x) if n % 3 == 0 else torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=True)
        return x
h.kml.decoder_layers = lambda m: list(m.model.layers)
def run(tag, accum=4, steps=3, leaves=None):
    del told[:]
    model = Model(); opt = torch.optim.SGD(model.parameters(), lr=0.1)
    t = h.Travel(types.SimpleNamespace(out="draws/" + tag.split("/")[0], tag=tag.split("/")[1], accum=accum), model, cuda)
    at, over, back, out = [], [], t._back, t._leave
    clean = not any(x.any() for x in getattr(t, "host", []))
    t._back = lambda: (over.append(t.done), back())
    t._leave = lambda: out() if leaves is None or t.step in leaves else None
    for i in range(steps):
        t.next_step(i)
        for k in range(accum):
            y = model(torch.ones(1, 4, requires_grad=True)); at.append((i + 1, k + 1, "forward", t.away)); y.sum().backward(); at.append((i + 1, k + 1, "backward", t.away))
        with torch.no_grad(): model(torch.ones(1, 4))
        opt.step()
    return dict(clean=clean, told=list(told), over=over, at=[x for x in at if x[3]], moves=t.close())
"""


def _travelled(at, *runs):
    p = subprocess.run([sys.executable, "-c", f"{HOOK}print(json.dumps([{', '.join(runs)}]))"], cwd=at, capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": ":".join(str(ROOT / x) for x in ("bench/krm", "bench/kbr", "bench/kbl", "bench/kml", "bench/common", "bench/tc1", ""))})
    assert p.returncode == 0, p.stderr[-3000:]
    return json.loads(p.stdout.splitlines()[-1])


def test_who_waits_for_whom(tmp_path):
    first, second, now, one = _travelled(tmp_path, 'run("room/F-1")', 'run("room/F-2")', 'run("now/F-1")', 'run("room/F-1", accum=1, steps=2)')
    trip = ["side waits for main", "mark on side", "mark on side", "held for side: 64", "held for side: 64",      # out: after what wrote them, their memory held until it is through
            "side waits for main", "mark on side", "mark on side",                                              # back: into memory that the backward may still use
            "mark on main", "main waits for side", "mark on main"]                                              # the update
    assert first["told"] == trip and second["told"] == trip * 2 and now["told"] == [] and one["told"] == trip
    # before 16 layers are over there may be no room for them, kept or not
    assert (first["over"], second["over"], now["over"], one["over"]) == ([red.BACK_AFTER], [red.BACK_AFTER] * 2, [], [red.BACK_AFTER])
    # away from the first micro-batch's forward on, and back before the last one's backward is over
    assert [x[:3] for x in first["at"]] == [[2, k, w] for k in (1, 2, 3, 4) for w in ("forward", "backward")][:-1]
    assert [x["step"] for x in first["moves"]["steps"]] == [2] and [x["step"] for x in second["moves"]["steps"]] == [1, 3] and now["moves"] == {"steps": [], "late": [], "missing": []}
    assert first["moves"]["same_bytes"] is True and first["moves"]["late"] == [] == one["moves"]["late"]


def test_a_step_in_which_nothing_left_is_not_taken_for_a_trip(tmp_path):
    """One true departure, whose marks would otherwise stand for those of the planned steps after it."""
    once, whole = _travelled(tmp_path, 'run("room/F-1", steps=8, leaves=(2,))', 'run("room/F-1", steps=8)')
    assert [x["step"] for x in once["moves"]["steps"]] == [2] and once["moves"]["missing"] == [4, 6, 8] and once["told"].count("held for side: 64") == 2
    assert [x["step"] for x in whole["moves"]["steps"]] == [2, 4, 6, 8] and whole["moves"]["missing"] == []
    r = {"arm_hook": {"record": {"moves": {**whole["moves"], "missing": [4, 6, 8]}}}}
    assert any("in steps [4, 6, 8] they did not leave the card" in x for x in red.wrong_moves("room/F-1", r))
    # the bytes come back only if they went: what the host holds before the first trip is not the pattern
    assert once["clean"] and whole["clean"] and whole["moves"]["same_bytes"] is True
