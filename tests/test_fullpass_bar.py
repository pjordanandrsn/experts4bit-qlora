"""bench/fullpass/fullpass_bar.py and its box script: the reading that sets the bars of the full pass's gradient check.

What this shows: the planted faults are named at their places on a tiny model, the rule gives the bars it says, and no reading comes from receipts that
are not whole. What it cannot show: what a card reads.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

import test_fullpass_box as boxes  # noqa: E402
import test_fullpass_read as reads  # noqa: E402
from test_fullpass_box import repo  # noqa: E402, F401
from test_fullpass_train import check, to_plain  # noqa: E402, F401
from test_tc1_trainer_arm import R  # noqa: E402, F401

from bench.fullpass import fullpass_bar as B  # noqa: E402
from bench.fullpass import fullpass_read as reader  # noqa: E402

BAR_BOX, DRIVE = boxes.FULL / "fullpass_bar_box.sh", boxes.DRIVE
PIN = json.loads(B.PINS.read_text())["experts4bit-qlora"]


# ---- the planted faults -------------------------------------------------------------------------------------------------------
@pytest.fixture()
def planted(check, monkeypatch):  # noqa: F811
    monkeypatch.setattr(B, "LAYERS", {"experts": 0, "attention": 1, "norms": 0, "sums": 1})                         # the tiny model has two layers
    got, models = {}, []

    def run(**how):
        def watched(model):
            n = how["plain"](model)
            models.append([(name, sorted(vars(m).keys() & {"forward"}), len(m._forward_pre_hooks)) for name, m in model.named_modules()])
            return n
        got.update(check("e4b", loop=how["loop"], plain=watched))
    at = B.planted(run, plain=to_plain)
    return got, at, models[0]


def test_each_planted_fault_is_named_at_its_own_place_and_nothing_else_is(planted):
    got, at, _ = planted
    far, held = got["against_plain"]["furthest"], got["against_plain"]
    for kind, places in at.items():
        for what, names in places.items():
            rows = {r["name"]: r["relative"] for r in far[kind][what]}
            for name in names:
                assert rows.pop(name) == pytest.approx(B.SIZES[kind], rel=0.02), (kind, what, far[kind][what])
            assert all(gap < 1e-6 for gap in rows.values()), (kind, what, rows)
    rest = [(k, w) for k, by in far.items() for w in by if w not in at.get(k, {})]
    assert rest and all(r["relative"] < 1e-6 for k, w in rest for r in far[k][w])
    assert held["verdict"] == "DIFFER" and len(held["too_far"]) == 4 == len(got["wrong"])                          # one of each sort: an output, a gradient passed down, a sum, the gate's own


def test_the_faults_are_out_before_the_plain_loop_runs(planted):
    got, at, left = planted
    parts = [(own, hooks) for name, own, hooks in left if "self_attn" in name or "layernorm" in name]
    assert got["against_plain"]["still_replaced"] == 0 and len(parts) >= 6 and all(x == ([], 0) for x in parts), parts
    assert at["experts"]["gradient"][0].endswith("]") and "unread" not in at["experts"]["gradient"][0] and set(at) == set(B.SIZES)


def test_a_module_of_every_kind_gets_a_fault_in_a_layer_of_its_own_that_the_model_has():
    assert set(B.LAYERS) == set(B.SIZES) == set(B.T.BARS) - {"router"} and len(set(B.LAYERS.values())) == 4 and max(B.LAYERS.values()) < 48
    for kind, size in B.SIZES.items():
        assert size > B.CLEAR * B.MOST[kind]                                                                       # so the highest bar the rule allows still leaves the fault clear of it


# ---- the rule -----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kind,clean,bar", [("experts", 0.0, 0.03), ("experts", 0.0171, 0.03), ("experts", 0.02, 0.03), ("attention", 0.0201, 0.031), ("norms", 0.0333, 0.05), ("router", 0.0334, None),
                                            ("sums", 0.0021, 0.005), ("sums", 0.0039, 0.006), ("sums", 0.00666, 0.01), ("sums", 0.0067, None)])
def test_a_bar_is_half_again_the_largest_clean_distance_within_its_limits(kind, clean, bar):
    assert B.bar_of(kind, clean) == bar


class Three:
    """The three processes' receipts, as a card would leave them."""
    def __init__(self, tmp_path, monkeypatch):
        self.top = tmp_path
        monkeypatch.setattr(reader, "box_why", lambda d: ({"cpu": "a CPU"}, []))
        monkeypatch.setattr(reader.P, "repin", lambda path: None)
        self.at = {"experts": {"gradient": ["t5[7]"]}, "attention": {"passed_down": ["19.self_attn"]}, "norms": {w: ["29.post_attention_layernorm"] for w in ("output", "passed_down")}, "sums": {"joint": ["into 39", "out of 39"]}}
        for name in ("", "other/", "planted/"):
            (tmp_path / reader.RUNS / name).mkdir(exist_ok=True, parents=True)
            first = {"framework": "e4b", "holds": True, "steps": 3, "wrong": [], "start_sha_as_bf16": "s" * 64, "against_plain": reads.against_plain()}
            self.put(f"{name}gradients-e4b", first)
            self.put(f"{name}grad_gate-e4b", {**reads.gate_record(), "batch_sha256": ("2" if name == "other/" else "1") * 64, "commits": {s: {k: reader.P.SOURCE[k][1] for k in B.T.GATED} for s in ("reference", "arm")}})
        self.put("planted/planted", self.at)

        def fault(d):
            held = d["against_plain"]
            for kind, places in self.at.items():
                for what, names in places.items():
                    held["furthest"][kind][what][:0] = [{"name": n, "relative": B.SIZES[kind]} for n in names]
            held.update(verdict="DIFFER", why=["a distance"], too_far=["a distance"])
            d.update(holds=False, wrong=["against the plain loop: a distance"])
        self.change("planted/gradients-e4b", fault)

    def put(self, name, d):
        (self.top / reader.RUNS / f"{name}.json").write_text(json.dumps(d))

    def change(self, name, edit):
        d = json.loads((self.top / reader.RUNS / f"{name}.json").read_text())
        edit(d)
        self.put(name, d)

    def far(self, process, kind, what, gap, i=0):
        self.change(f"{process}gradients-e4b", lambda d: d["against_plain"]["furthest"][kind][what][i].update(relative=gap))

    def read(self):
        return B.read(str(self.top))


@pytest.fixture()
def three(tmp_path, monkeypatch):
    return Three(tmp_path, monkeypatch)


def test_a_whole_run_gives_the_bars_and_says_where_each_fault_was_read(three):
    got = three.read()
    assert got["verdict"] == "READ" and got["why"] == [] and got["bars"] == {"experts": 0.03, "attention": 0.03, "norms": 0.03, "router": 0.03, "sums": 0.005}
    assert {k: [x["reads"] for x in v] for k, v in got["planted"].items()} == {"experts": [0.1], "attention": [0.1], "norms": [0.1, 0.1], "sums": [0.02, 0.02]}
    assert "| attention | 0.0073 | 0.0073 | 0.03 | 0.1: 0.1000 |" in got["text"] and "| the routers | 0.0073 | 0.0073 | 0.03 | none planted |" in got["text"]


@pytest.mark.parametrize("process", ["", "other/"])
@pytest.mark.parametrize("kind,what", reads.GAPS)
def test_the_larger_of_the_two_clean_readings_sets_the_bar(three, process, kind, what):
    clean, bar = (0.006, 0.009) if kind == "sums" else (0.03, 0.045)
    three.far(process, kind, what, clean)
    three.change(f"{process}gradients-e4b", lambda d: (d.update(holds=False, wrong=["against the plain loop: x"]), d["against_plain"].update(verdict="DIFFER", why=["x"], too_far=["x"])))      # beyond the bar it had is no reason against a reading
    got = three.read()
    assert got["verdict"] == "READ" and got["bars"] == {**B.LEAST, kind: bar}, got["why"]


def test_a_kind_that_is_too_far_apart_gets_no_bar_and_the_others_keep_theirs(three):
    three.far("", "attention", "output", 0.034)
    got = three.read()
    assert got["verdict"] == "READ" and got["bars"] == {**B.LEAST, "attention": None} and "| attention | 0.0340 | 0.0073 | none: not usable here |" in got["text"]


@pytest.mark.parametrize("kind,what,i", [("experts", "gradient", 0), ("attention", "passed_down", 0), ("norms", "output", 0), ("norms", "passed_down", 0), ("sums", "joint", 0), ("sums", "joint", 1)])
@pytest.mark.parametrize("reads_as", ["just under one and a half bars", "elsewhere"])
def test_a_planted_fault_that_is_not_clear_of_its_bar_means_that_the_bars_cannot_tell(three, kind, what, i, reads_as):
    if reads_as == "elsewhere":
        three.change("planted/gradients-e4b", lambda d: d["against_plain"]["furthest"][kind][what][i].update(name="another place"))
    else:
        three.far("planted/", kind, what, 1.49 * B.LEAST[kind], i)
    got = three.read()
    assert got["verdict"] == "CANNOT_TELL" and three.at[kind][what][i] in got["why"][0] and got["bars"] == B.LEAST and got["why"][0].startswith(reader.KINDS[kind])


def test_anything_else_beyond_a_bar_beside_the_planted_faults_is_named(three):
    three.far("planted/", "router", "output", 0.0301)
    got = three.read()
    assert got["verdict"] == "CANNOT_TELL" and got["why"] == ["the output of one of router (output) 0.0301"]


@pytest.mark.parametrize("process,name", [("", "step 1"), ("other/", "step 189"), ("planted/", "planted")])
@pytest.mark.parametrize("record,change,word", [
    ("gradients-e4b", dict(wrong=["step 3: 1 of 624 trained tensors, first x: zero"], holds=False), "step 3"), ("gradients-e4b", dict(steps=2), "three steps"), ("gradients-e4b", dict(framework="unsloth"), "three steps"),
    ("gradients-e4b", dict(holds=None), "three steps"), ("gradients-e4b", None, "no receipts"), ("grad_gate-e4b", None, "the gate left no record"), ("grad_gate-e4b", dict(missing=1), "its counts say"),
    ("grad_gate-e4b", dict(control=None), "no second reading"), ("grad_gate-e4b", dict(commits={"reference": {}, "arm": {}}), "commits"),
    ("held", dict(positions_lost=1), "positions_lost"), ("held", dict(still_replaced=1), "still_replaced"), ("held", dict(switched_off=47), "switched_off"), ("held", dict(training=False), "training"), ("held", dict(calls=528), "calls"),
    ("held", dict(fused_calls={"rotary": 0, "q/k/v": 384, "norms": 1540}), "fused rotary"), ("held", dict(worst_gradient={"relative": 0.5}), "not of the same reading"), ("held", dict(furthest={}), "a distance is unread")])
def test_a_finding_that_is_no_distance_sets_no_bar(three, process, name, record, change, word):
    if change is None:
        (three.top / reader.RUNS / f"{process}{record}.json").unlink()
    elif record == "held":
        three.change(f"{process}gradients-e4b", lambda d: d["against_plain"].update(copy.deepcopy(change)))
    else:
        three.change(f"{process}{record}", lambda d: d.update(copy.deepcopy(change)))
    got = three.read()
    assert got["verdict"] == "NOT_READ" and got["bars"] is None and any(w.startswith(f"{name}: ") and word in w for w in got["why"]), got["why"]


@pytest.mark.parametrize("name,change,word", [("planted/grad_gate-e4b", dict(batch_sha256="3" * 64), "the rows"), ("other/grad_gate-e4b", dict(batch_sha256="1" * 64), "the rows"), ("other/grad_gate-e4b", dict(adapters_sha256="c" * 64), "same values"),
                                              ("other/gradients-e4b", dict(start_sha_as_bf16="t"), "same values"), ("planted/planted", dict(more=1), "where the faults were planted")])
def test_three_processes_that_do_not_belong_together_are_not_read(three, name, change, word):
    three.change(name, lambda d: d.update(change))
    got = three.read()
    assert got["verdict"] == "NOT_READ" and len(got["why"]) == 1 and word in got["why"][0], got["why"]


def test_a_box_that_was_not_as_pinned_is_not_read_and_the_words_are_written(three, monkeypatch, capsys):
    monkeypatch.setattr(reader, "box_why", lambda d: ({}, ["no single POS85_PINS line at this kit's pins"]))
    B.main(["read", str(three.top), "--out", str(three.top)])
    assert capsys.readouterr().out.startswith("FULLPASS_BAR NOT_READ: no single POS85_PINS line") and "NOT_READ" in (three.top / "BAR.md").read_text() and json.loads((three.top / "bar.json").read_text())["bars"] is None


# ---- the box -------------------------------------------------------------------------------------------------------------------
PROGRAM = boxes.PROGRAM.replace("time.sleep(plan.get", '''if "--out" in arg and name in ("fullpass_train", "fullpass_bar") and arg[0] != "read" and not plan.get("silent"):
    (Path(arg[arg.index("--out") + 1]) / "gradients-e4b.json").write_text("{}")
time.sleep(plan.get''')


@pytest.fixture()
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(boxes, "PROGRAM", PROGRAM)
    monkeypatch.setattr(boxes, "BOX", BAR_BOX)
    monkeypatch.setattr(boxes, "PARTS", (*boxes.PARTS, "bar"))
    r = boxes.Run(tmp_path)
    shutil.copy(boxes.FULL / "fullpass_box.sh", r.w)                                               # staged beside the body
    return r


LOOKS = ["train e4b --gradients", "bar other", "bar planted"]


def test_the_box_runs_the_full_passs_own_check_and_then_the_two_others_in_the_same_way(run, tmp_path):
    r = run.go(left=3000)
    assert "BODY rc=0 ok=1 failed=0" in r.p.stdout, r.p.stdout + r.p.stderr
    assert r.order == ["files memory", "set build", *LOOKS, "bar read"] and "FULLPASS_STOPPED" not in r.summary and not (r.w / "sampled").exists() and not (r.w / "compiled").exists()
    assert (r.w / "fetched").read_text().endswith(" 1500\n")
    first, *others = (r.call(x) for x in LOOKS)
    whole = boxes.Run(tmp_path / "whole", box=boxes.FULL / "fullpass_box.sh").go()                 # the full pass itself, for its own call
    theirs = whole.call(LOOKS[0])
    assert [a.replace(str(whole.w), "W") for a in theirs["argv"]] == [a.replace(str(r.w), "W") for a in first["argv"]] and theirs["env"].keys() == first["env"].keys()
    assert theirs["cwd"].replace(str(whole.w), "W") == first["cwd"].replace(str(r.w), "W")
    for name, c in zip(("other", "planted"), others, strict=True):
        assert c["env"] == first["env"] and c["argv"] == [name, "--out", f"{r.w}/fullpass/{name}", "--rows", f"{r.w}/data/rows.json"] and first["env"]["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"


@pytest.mark.parametrize("what", LOOKS)
def test_a_look_that_finds_something_is_read_and_one_that_leaves_nothing_ends_the_box(run, what):
    r = run.go({what: {"rc": 1}}, left=3000)
    assert "BODY rc=0" in r.p.stdout and [x for x in r.order if x in LOOKS] == LOOKS
    shutil.rmtree(r.w / "fullpass")
    (r.w / "calls.jsonl").unlink()
    r = run.go({what: {"rc": 1, "silent": 1}}, left=3000)
    assert "BODY rc=1" in r.p.stdout and [x for x in r.order if x in LOOKS] == LOOKS[:LOOKS.index(what) + 1] and "left no receipt" in r.summary and r.order[-1] == "bar read"


def test_no_look_starts_without_time_and_none_runs_past_it(run):
    r = run.go({"bar other": {"left": 290}}, left=3000)
    assert [x for x in r.order if x in LOOKS] == LOOKS[:2] and "FULLPASS_STOPPED no time left for bar-planted" in r.summary
    shutil.rmtree(r.w / "fullpass")
    r = run.go({"train e4b --gradients": {"left": 302}, "bar other": {"sleep": 30, "silent": 1}}, left=3000)
    assert "FULLPASS bar-other rc=142" in r.summary and "bar-other left no receipt" in r.summary


# ---- the controller ----------------------------------------------------------------------------------------------------------
def test_the_controller_stages_the_same_kit_with_its_own_body_and_pins(repo, tmp_path):  # noqa: F811
    from bench.tc1 import pos85 as P
    p = boxes.drive(repo, tmp_path, "bar")
    assert p.returncode == 0, p.stdout + p.stderr
    staged = set(p.stdout.split("DRYRUN stage [")[1].split("]")[0].split())
    assert {"fullpass_bar_box.sh", "fullpass_box.sh", "fullpass_kit.tgz", "fullpass_pins.json", "FULLPASS_KIT_COMMIT"} <= staged
    for word in ("TC1_POS85_BODY=fullpass_bar_box.sh", *(w.replace(P.E4B_SHA, PIN["commit"]) for w in P.drive_env().split())):
        assert word in p.stdout, word
    [pins] = (tmp_path / "tmp").rglob("fullpass_pins.json")
    assert json.loads(pins.read_text()) == json.loads(B.PINS.read_text())


def test_the_controller_knows_two_runs_and_no_third(repo, tmp_path):  # noqa: F811
    p = boxes.drive(repo, tmp_path, "bars")
    assert p.returncode == 78 and "is neither of the two" in p.stdout and "DRYRUN stage" not in p.stdout


def test_the_manifest_templates_worst_case_and_guards_hold():
    t = json.loads((boxes.FULL / "fullpass_bar_manifest_template.json").read_text())
    rec = t["lane_record"]
    worst = t["wallclock_h"] * t["usd_per_hour"] + t["download_gb"] * t["max_download_usd_per_gb"]
    nonstart = 1470 / 3600 * t["usd_per_hour"] + 1.17 * t["max_download_usd_per_gb"]
    assert worst <= rec["worst_usd"] < worst + 0.01 and rec["worst_usd"] <= rec["ceiling_usd"] == 1.20 and nonstart <= rec["nonstart_usd"] < nonstart + 0.01
    assert t["command"].split()[-2:] == [str(DRIVE.relative_to(boxes.ROOT)), "bar"] and t["ram"] >= 110 and t["storage"] >= rec["min_disk_gb"] == 200
    for g in t["guards"]:
        assert g["pattern"] in (boxes.ROOT / g["path"]).read_text(), g


def test_the_plan_states_the_rule_that_the_reader_applies():
    text = (boxes.FULL / "FULLPASS-PREREG.md").read_text().split("## Amendment 1")[1]
    assert f"It is {B.FACTOR} times the largest distance" in text and f"rounded up to {B.STEP}" in text and "the rows of the middle step" in text and f"step {B.OTHER_STEP}:**" in text
    assert f"never under {B.LEAST['norms']}. If the rule gives more than {B.MOST['norms']}" in text and f"never under {B.LEAST['sums']} and not usable above {B.MOST['sums']}" in text and f"at {B.CLEAR} times its kind's bar or more" in text
    for kind, layer in B.LAYERS.items():
        [row] = [x for x in text.splitlines() if x.startswith(f"| {'sums between modules' if kind == 'sums' else kind} |")]
        assert f"| {layer} |" in row and f"{B.SIZES[kind]:.0%}" in row


def test_the_shell_script_parses():
    assert subprocess.run(["bash", "-n", str(BAR_BOX)]).returncode == 0 and os.path.isfile(BAR_BOX)
