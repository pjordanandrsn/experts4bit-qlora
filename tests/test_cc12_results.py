# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""CC12's published reading recomputes from its receipts (bench/cc12/receipts)."""

import gzip
import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import pytest

CC12 = Path(__file__).resolve().parents[1] / "bench" / "cc12"
RUNS = sorted(p.name for p in (CC12 / "receipts").iterdir())
AGAIN = "cc12-5070u-1"                                                # Amendment 1: one arm, on the newer package
FITS, STOPPED = "cc12-3060c-1", "cc12-5070c-2"                        # Amendments 3 and 2: the same steps with E4B_CHUNKED_LM_LOSS=1
BROKEN, KEPT = ("cc12-3060m-1", "cc12-5070m-1"), ("cc12-3060m-2", "cc12-5070m-2")     # Amendment 4, and Amendment 5: with room kept for the driver
BOXES = [r for r in RUNS if r not in (AGAIN, FITS, STOPPED, *BROKEN, *KEPT)]          # the plan's
spec = importlib.util.spec_from_file_location("cc12_reduce_for_results", CC12 / "cc12_reduce.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731


def left_to_right(xs, start=0):
    """``sum`` as the box's Python 3.11 did it. From 3.12 it also carries the rounding error, which moves last digits."""
    for x in xs:
        start += x
    return start


def digests(box, name):
    return dict(reversed(x.split("  ")) for x in (CC12 / "receipts" / box / name).read_text().splitlines())


def verdict(box):
    return json.loads((CC12 / "receipts" / box / "verdict.json").read_text())


def steps(box, arm):
    return [e for e in map(json.loads, (CC12 / "receipts" / box / "events" / f"{arm}.jsonl").read_text().splitlines()) if e["kind"] == "step"]


def page():
    return " ".join((CC12 / "RESULTS-cc12.md").read_text().split())


@pytest.fixture
def evidence(tmp_path, request):
    """The folder as the box left it: the card samples unpacked, and the step table, which is the committed one."""
    for p in (CC12 / "receipts" / request.param).rglob("*"):
        to = tmp_path / p.relative_to(CC12 / "receipts" / request.param)
        if p.is_dir():
            to.mkdir(exist_ok=True)
        elif p.suffix == ".gz":
            to.parent.mkdir(exist_ok=True)
            to.with_suffix("").write_bytes(gzip.decompress(p.read_bytes()))
        elif p.name != "verdict.json":
            to.parent.mkdir(exist_ok=True)
            to.write_bytes(p.read_bytes())
    shutil.copy(CC12 / "cc12_steps.json", tmp_path / "plan.json")
    if request.param not in BOXES:
        shutil.copy(CC12 / "cc12_steps_update.json", tmp_path / "plan_update.json")
    return request.param, tmp_path


@pytest.mark.parametrize("evidence", RUNS, indirect=True)
def test_the_digests_are_the_files(evidence):
    box, unpacked = evidence
    home, sums, store = CC12 / "receipts" / box, digests(box, "SHA256SUMS"), digests(box, "STORE-ONLY.sha256")
    here = {p.relative_to(home).as_posix(): sha(p.read_bytes()) for p in home.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS", "STORE-ONLY.sha256"):
        here.pop(name)
    assert sums == {**here, **store} and {"verdict.json", "pins.json", "processes.jsonl"} <= here.keys()
    assert ("registration.json" in store) == (box in BROKEN) != ("registration.json" in here)            # their package was never on main
    assert {n: d for n, d in store.items() if n != "registration.json"} == {
        n: sha((unpacked / n).read_bytes()) for n in store if n != "registration.json"} and "plan.json" in store
    assert {n + ".gz" for n in store if not n.startswith(("plan", "registration"))} == {n for n in here if n.endswith(".gz")}


@pytest.mark.parametrize("box", BROKEN)
def test_the_void_boxes_say_that_their_package_was_never_on_main(box):
    text = " ".join((CC12 / "receipts" / box / "README.md").read_text().split())
    tree = "8c8292b221970d7f7188aec01bf900b293257e1b"
    assert f"`{tree}`, was never on `main`" in text and f"4 on package tree `{tree}`" in page()
    pins = json.loads((CC12 / "receipts" / box / "pins.json").read_text())
    assert (pins["run_id"], pins["package_sha256"]) == (box, R.R.ROOM_PACKAGE_SHA256) and f"`{pins['e4b']}`" in text


@pytest.mark.parametrize("box", [r for r in RUNS if r not in BROKEN])
def test_the_box_ran_the_registered_commit(box):
    told, pins = (json.loads((CC12 / "receipts" / box / n).read_text()) for n in ("registration.json", "pins.json"))
    assert pins["e4b"] == told["commit"] and pins["run_id"] == box and told["path"] == "bench/cc12/CC12-PREREG.md"
    assert sha((CC12 / "CC12-PREREG.md").read_bytes()) == told["blob_sha256"]                         # as the box read it
    assert f"package tree `{told['package_tree']}`" in page()


@pytest.mark.parametrize("evidence", RUNS, indirect=True)
def test_the_verdict_recomputes_byte_for_byte(evidence, monkeypatch):
    box, unpacked = evidence
    monkeypatch.setattr(R, "sum", left_to_right, raising=False)
    assert json.dumps(R.reduce(unpacked), indent=1, allow_nan=False) + "\n" == (CC12 / "receipts" / box / "verdict.json").read_text()


def cells(label):
    """The cells of the page's table row that begins with ``label``."""
    row = next(x for x in (CC12 / "RESULTS-cc12.md").read_text().splitlines() if x.startswith(f"| {label}"))
    return [c.strip() for c in row.strip("|").split("|")][1:]


ARMS = ("default", "long", "long_auto", "stock")
CARD = {"cc12-3060-1": "RTX 3060", "cc12-5070-1": "RTX 5070"}
OLD, NEW = CARD


def test_both_cards_of_the_plan_are_here():
    assert BOXES == list(CARD) and all(verdict(b)["box"]["card"].endswith(CARD[b]) for b in BOXES)
    for arm in ARMS:                                                  # the same steps, rows and lengths on both
        assert [(s["of"], s["micro_batches"]) for s in steps(OLD, arm)] == [(s["of"], s["micro_batches"]) for s in steps(NEW, arm)]


@pytest.mark.parametrize("box", BOXES)
def test_the_table_states_what_the_receipts_say(box):
    arms, card = verdict(box)["arms"], CARD[box]
    d = [arms[n] for n in ARMS]
    gb = lambda b: f"{b / 1e9:.2f} GB"  # noqa: E731
    assert cells(f"**{card}**, fit, bar 11.0 GB") == [f"**{a['verdict']}**" for a in d]
    ran_out = arms["long_auto"]["ran_out"]
    assert (ran_out["times"], ran_out["after_steps"], ran_out["of"]) == (1, 2, 43) and arms["long_auto"]["token_budget"] == {"asked": 2048, "settled": 1024}
    assert cells(f"{card}, highest memory allocated") == [("ran out at " if "ran_out" in a else "") + gb(a["peak"]["allocated"]) for a in d]
    assert cells("either card, upper bound for the measured steps") == [f"{a['bound_gb_of_the_measured_steps']:.2f} GB" for a in d]
    t = [a.get("time") for a in d]
    assert cells(f"{card}, seconds a step") == [f"{x['step_s_median']:.1f} ({x['step_s_range'][0]:.1f} to {x['step_s_range'][1]:.1f})" if x else "not timed" for x in t]
    assert cells(f"{card}, tokens a second") == [f"{x['tokens_a_s']:.0f} / {x['answer_tokens_a_s']:.0f}" if x else "not timed" for x in t]
    assert {x["timed_steps"] for x in t if x} == {32}
    for n, a, x, cell in zip(ARMS, d, t, cells(f"{card}, full run, worked out from 32 timed steps"), strict=True):
        assert cell.startswith(f"{x['run_hours']:.1f} h for {x['run_steps']:,} steps, {a['time_verdict']}" if x else "not timed")
        if n == "long":
            assert cell.endswith(f"{x['run_rows']:,} rows from a set of {x['distinct_rows']:,}")


def test_the_page_opens_with_what_was_not_done():
    first = page().split("| **RTX 3060**", 1)[0]
    assert "No run was made to its end, and nothing was scored." in first and "each with nothing else on it" in first
    for box in BOXES:
        for arm, of in (("default", "1,000"), ("long", "190")):
            assert f"{len({s['of'] for s in steps(box, arm)})} different {'steps of' if arm == 'default' else 'of'} {of}" in first
    t, u = (verdict(b)["arms"]["default"]["time"] for b in BOXES)
    assert f"A step took {t['step_s_median']:.1f} seconds on the RTX 3060 and {u['step_s_median']:.1f} on the RTX 5070." in first
    assert (f"is worked out from 32 timed steps at {t['run_hours']:.1f} and {u['run_hours']:.1f} hours, because it passes over its "
            f"{t['distinct_rows']:,} rows {t['run_rows'] / t['distinct_rows']:.0f} times") in first
    assert (t["run_rows"], t["distinct_rows"]) == (u["run_rows"], u["distinct_rows"])


def test_the_page_opens_with_the_room_left_beside_the_training():
    first, said = page().split("| **RTX 3060**", 1)[0], []
    for box in BOXES:
        doc = verdict(box)
        assert all(a["with_a_desktop"]["room"] is False for a in doc["arms"].values())
        said += [f"{doc['arms'][n]['peak']['whole_card_at_least'] / 1e9:.2f}" for n in ("default", "long")] + [f"{doc['box']['card_bytes'] / 1e9:.2f}"]
    assert "Neither card has room for a screen as well" in first
    assert "held at least {} and {} GB of its {} on the RTX 3060, and {} and {} of {} on the RTX 5070".format(*said) in first
    peak, card = verdict(NEW)["arms"]["long"]["peak"], verdict(NEW)["box"]["card_bytes"]
    used, reserved, whole = (peak[k] for k in ("allocated", "reserved", "whole_card_at_least"))
    assert used < reserved < whole < card
    assert (f"{used / 1e9:.2f} GB allocated does not mean {(card - used) / 1e9:.0f} GB of room:** of those {whole / 1e9:.2f} GB, PyTorch had reserved "
            f"up to {reserved / 1e9:.2f}, to use again, and at most {used / 1e9:.2f} were in use at once") in first


def test_the_page_states_the_hosts_and_their_links():
    host = [[a["host_memory"] for a in verdict(b)["arms"].values()] for b in BOXES]
    x, y = ([f"{max(h[k] for h in hs) / 1e9:.1f}" for hs in host] for k in ("VmHWM", "RssAnon+RssShmem"))
    assert f"peaked at {x[0]} and {x[1]} GB; at most {y[0]} and {y[1]} GB of it, as read about once a second, was the program's own memory" in page()
    a, b = (verdict(b)["box"]["link_gbps"] for b in BOXES)
    assert f"{a:.1f} GB/s to the RTX 3060, {b:.1f} to the RTX 5070" in page()


def test_the_page_states_what_the_loss_setting_saves_on_the_steps_both_arms_took():
    said = []
    for box in BOXES:
        (a0, a1), (b0, b1) = (steps(box, arm)[:2] for arm in ("long", "long_auto"))
        for a, b in ((a0, b0), (a1, b1)):
            assert (a["of"], a["micro_batches"]) == (b["of"], b["micro_batches"]) and a["loss"] == pytest.approx(b["loss"], rel=1e-6)           # the two losses round differently
        below = [sum(rows * width * 151_936 * 4 < 2**30 for rows, width in s["micro_batches"]) for s in (b0, b1)]     # the default's own limit
        assert below == [1, 0] and a0["losses"]["small_calls"] == a1["losses"]["small_calls"] == b1["losses"]["small_calls"] == 0 < b0["losses"]["small_calls"]
        assert abs(a1["allocated"] - b1["allocated"]) < 0.01e9
        said += [f"{s['allocated'] / 1e9:.2f}" for s in (b0, a0)]
    assert "took the peak from {} to {} GB on the RTX 3060 and from {} to {} on the RTX 5070".format(*said) in page()


def test_the_page_says_that_the_failed_step_was_not_run_with_the_setting():
    size = lambda batches: sum(rows * width for rows, width in batches)  # noqa: E731
    for box in BOXES:
        out, ran = verdict(box)["arms"]["long_auto"]["ran_out"], steps(box, "long")
        assert out["of"] not in {s["of"] for s in ran}
        most = max(size(s["micro_batches"]) for s in ran)
        assert most > size(out["micro_batches"])
        assert (f"That very step was not among those of this table with the setting. They had up to {most:,} padded tokens, against its "
                f"{size(out['micro_batches']):,}.") in page()


def test_the_page_compares_the_two_loops_on_the_same_steps():
    for box in BOXES:
        doc, a, b = verdict(box), steps(box, "default"), steps(box, "stock")
        assert [(s["of"], s["micro_batches"]) for s in a] == [(s["of"], s["micro_batches"]) for s in b]
        assert abs(doc["arms"]["default"]["peak"]["allocated"] - doc["arms"]["stock"]["peak"]["allocated"]) < 0.01e9
    x, y = (verdict(b)["stock_over_default"] for b in BOXES)
    before = json.loads((CC12.parent / "p146" / "receipts" / "p146-4090-6" / "verdict.json").read_text())["S"]
    assert f"took {x:.2f} times as long a step on the RTX 3060 and {y:.2f} times on the RTX 5070, on the same steps and with the same peak" in page()
    assert f"On an RTX 4090 that ratio was {before:.2f}" in page()


def test_the_page_says_which_code_the_boxes_ran():
    assert "The package with #2362 does not change that advice." in page() and "The table is of the package from before it." in page()
    trees = {r: json.loads((CC12 / "receipts" / r / "registration.json").read_text())["package_tree"] for r in RUNS if r not in BROKEN}
    assert trees[OLD] == trees[NEW] != trees[AGAIN] and f"on package tree `{trees[AGAIN]}`" in page()


def section():
    return page().split("## Without the setting, on the newer package", 1)[1].split("## What it does not show", 1)[0]


def test_the_page_keeps_amendment_1s_two_answers_apart():
    a, b = verdict(NEW)["arms"]["long_auto"], verdict(AGAIN)["arms"]["long_auto"]
    assert list(verdict(AGAIN)["arms"]) == ["long_auto"] and verdict(AGAIN)["box"]["card"] == verdict(NEW)["box"]["card"]
    gb = lambda n: f"{n / 1e9:.2f} GB"  # noqa: E731
    at = a["ran_out"]["allocated"] if "allocated" in a["ran_out"] else a["peak"]["allocated"]
    step = b["the_step_that_ran_out"]
    assert (step["step"], step["reading"], a["ran_out"]["of"]) == (43, "CURED", 43) and step["micro_batches"] == a["ran_out"]["micro_batches"]
    third = next(s for s in steps(AGAIN, "long_auto") if s["of"] == 43)
    assert (third["budget"], third["losses"]["chunked_calls"], third["losses"]["small_calls"], third["allocated"]) == (2048, 4, 0, step["allocated"])
    assert cells("**step 43**, which ran out of memory") == [
        f"ran out at {gb(at)}", f"**CURED**: ran at the full token budget, all four losses in chunks, {gb(step['allocated'])}"]
    assert cells("**the recipe**, bar 11.0 GB") == [f"**{x['verdict']}**, out of memory at step {x['ran_out']['of']}" for x in (a, b)]
    most = max(steps(AGAIN, "long_auto"), key=lambda s: s["allocated"])
    assert most["allocated"] == b["peak"]["allocated"] and cells("highest memory allocated") == [gb(at), f"{gb(most['allocated'])}, in step {most['of']}"]


def test_the_page_says_how_the_newer_package_ran_out():
    out, events = verdict(AGAIN)["arms"]["long_auto"]["ran_out"], (CC12 / "receipts" / AGAIN / "events" / "long_auto.jsonl").read_text().splitlines()
    oom = next(e for e in map(json.loads, events) if e["kind"] == "oom")
    assert (out["times"], out["after_steps"], oom["of"], oom["all_in_chunks"], "calls" in oom) == (1, 4, 91, False, False)
    logits = [rows * width * 151_936 * 4 for rows, width in out["micro_batches"]]
    whole = [b for b in logits if b < 2**30]                          # by the rule: each below its own limit, together below the update's
    ran = steps(AGAIN, "long_auto")
    assert len(whole) == 2 and sum(whole) < ran[-1]["logits_limit"] and f"({ran[-1]['logits_limit'] / 2**30:.2f} GiB on 12 GB)" in section()
    asked, free, used, held = re.search(r"allocate ([\d.]+) MiB.*?of which ([\d.]+) MiB is free.*?memory ([\d.]+) GiB is allocated.*?and ([\d.]+) GiB is reserved",
                                        out["message"]).groups()
    assert 0 <= float(asked) - max(whole) / 2**20 < 2                 # the allocator rounds up to 2 MiB
    assert f"its two smaller micro-batches keep {sum(whole) / 2**30:.2f} GiB of whole logits" in section()
    assert (f"asked for {float(asked):,.0f} MiB with {float(free):.0f} free, while PyTorch had {used} GiB in use and {held} GiB more in reserve" in section())
    full = [s["of"] for s in ran if s["budget"] == 2048]
    assert full == [0, 1, 43, 78] and len(ran) == 19 and "**Only four of the 19 steps ran at the full token budget**: 0, 1, 43 and 78." in section()
    assert "Step 36, which the amendment had added, was therefore not tested." in section()
    assert not {43, 91} & {s["of"] for b in BOXES for s in steps(b, "long")}


ROWS = ("**reading with the setting**, bar 11.0 GB", "steps finished at the full token budget", "highest memory allocated with the setting",
        "step 43", "step 91", "step 36", "the whole card held")


def with_the_setting():
    return page().split("## With the setting, on both cards", 1)[1].split("## What it does not show", 1)[0]


def samples(box, arm):
    """The whole card's memory in use, in MiB, one sample a second, up to the moment the process died, if it did."""
    rows = gzip.decompress((CC12 / "receipts" / box / f"card_{arm}.txt.gz").read_bytes()).decode().splitlines()
    events = [json.loads(x) for x in (CC12 / "receipts" / box / "events" / f"{arm}.jsonl").read_text().splitlines()]
    step, died = next(e for e in events if e["kind"] == "step"), next((e["t"] for e in events if e["kind"] == "died"), float("inf"))
    return [int(x.split(", ")[-2]) for x in rows if int(x.split()[0]) <= step["epoch"] - step["began"] + died]


def margin(box, arm):
    """MiB between the fullest sample of the whole card, one a second, and the size CUDA gives for it: two instruments, not free memory."""
    return verdict(box)["box"]["card_bytes"] / 2**20 - max(samples(box, arm))


def test_the_page_states_the_rtx_3060s_reading_with_the_setting():
    doc, ran = verdict(FITS), steps(FITS, "long_set")
    a = doc["arms"]["long_set"]
    assert list(doc["arms"]) == ["long_set"] and doc["verdict"] == "READ" and doc["box"]["card"].endswith("RTX 3060")
    assert a["verdict"] == "FITS" and "ran_out" not in a and len(ran) == a["steps_taken"] == 19 and {s["budget"] for s in ran} == {2048}
    assert {s["losses"]["chunked_calls"] for s in ran[1:]} == {4} and not any(s["losses"]["small_calls"] + s["losses"]["stock_calls"] for s in ran)
    of, most = {s["of"]: s["allocated"] for s in ran}, max(ran, key=lambda s: s["allocated"])
    assert of == dict(a["allocated_by_step"]) and most["allocated"] == a["peak"]["allocated"] <= 11.0e9
    gb = lambda n: f"{n / 1e9:.2f}"  # noqa: E731
    assert [cells(x)[0] for x in ROWS] == [
        "**FITS**", "19 of 19", f"{gb(most['allocated'])} GB, in step {most['of']}", *(f"{gb(of[n])} GB" for n in (43, 91, 36)),
        f"at least {gb(a['peak']['whole_card_at_least'])} of {gb(doc['box']['card_bytes'])} GB"]


def test_the_page_states_how_the_rtx_5070_stopped_with_the_setting():
    doc, ran = verdict(STOPPED), steps(STOPPED, "long_set")
    assert (doc["verdict"], list(doc["arms"]), doc["arms"]["long_set"]["verdict"]) == ("VOID", ["long_set"], "VOID") and doc["box"]["card"].endswith("RTX 5070")
    events = [json.loads(x) for x in (CC12 / "receipts" / STOPPED / "events" / "long_set.jsonl").read_text().splitlines()]
    died = events[-1]
    assert (died["kind"], died["type"], died["out_of_memory"], died["of"]) == ("died", "AcceleratorError", False, 1)
    assert died["message"].startswith("CUDA error: out of memory") and "might be asynchronously reported" in died["message"]
    trace = (CC12 / "receipts" / STOPPED / "logs" / "long_set.log").read_text()
    assert "in _bpf_issue\n" in trace and "s = torch.cuda.Stream(device=device)" in trace and "[oom]" not in trace
    assert [(s["of"], s["budget"]) for s in ran] == [(0, 2048)]
    gb = lambda n: f"{n / 1e9:.2f}"  # noqa: E731
    assert died["allocated"] > ran[0]["allocated"]
    assert [cells(x)[1] for x in ROWS] == [
        "**VOID**: the card ran out of memory in step 1, the second", "1 of 19", f"{gb(died['allocated'])} GB, in the step that stopped", *["not reached"] * 3,
        f"at least {gb(max(samples(STOPPED, 'long_set')) * 2**20)} of {gb(doc['box']['card_bytes'])} GB before the error"]
    said = with_the_setting()
    assert f"PyTorch's peaks in that step were {gb(died['allocated'])} GB allocated and {gb(died['reserved'])} reserved." in said
    assert "no fit is claimed" in said and "not proof of what caused it" in said


def test_the_page_says_how_close_the_runs_that_fit_came():
    left = [f"{margin(*x):.0f}" for x in ((STOPPED, "long_set"), (NEW, "long"), (OLD, "long"), (FITS, "long_set"), (NEW, "default"))]
    assert ("lay {} MiB here before the error, {} in the first table's RTX 5070 run with the setting, {} in the RTX 3060's and {} in the new one, but {} with the plain "
            "command on the RTX 5070. That is a margin from two instruments, not a reading of free memory, and it alone does not explain why this "
            "run stopped and the others did not.").format(*left) in with_the_setting()


def with_room():
    return page().split("## With room kept for the driver, on both cards", 1)[1].split("## What it does not show", 1)[0]


def watch(box):
    return [json.loads(x) for x in gzip.decompress((CC12 / "receipts" / box / "room_long_set.jsonl.gz").read_bytes()).decode().splitlines()]


WITH_ROOM = ("**reading with the margin**, bar 11.0 GB", "highest memory allocated with the margin", "upper bound for these 19 steps", "the whole card held, with the margin",
             "seconds for the 19 steps, and without the first")


@pytest.mark.parametrize("box", KEPT)
def test_the_page_states_the_steps_with_room_kept(box):
    doc, ran = verdict(box), steps(box, "long_set")
    a, col = doc["arms"]["long_set"], KEPT.index(box)
    assert (doc["verdict"], list(doc["arms"]), a["verdict"]) == ("READ", ["long_set"], "FITS") and doc["box"]["card"].endswith(("RTX 3060", "RTX 5070")[col])
    assert [(s["of"], s["micro_batches"]) for s in ran] == [(s["of"], s["micro_batches"]) for s in steps(FITS, "long_set")]
    assert len(ran) == 19 and {s["budget"] for s in ran} == {2048} and "ran_out" not in a
    events = [json.loads(x)["kind"] for x in (CC12 / "receipts" / box / "events" / "long_set.jsonl").read_text().splitlines()]
    assert not {"oom", "died"} & set(events) and "The new retry never ran on either card" in with_room()
    most, gb = max(ran, key=lambda s: s["allocated"]), lambda n: f"{n / 1e9:.2f}"
    assert most["allocated"] == a["peak"]["allocated"] <= 11.0e9
    whole, card = a["peak"]["whole_card_at_least"], doc["box"]["card_bytes"]
    assert [cells(x)[col] for x in WITH_ROOM] == [
        "**FITS**", f"{gb(most['allocated'])} GB, in step {most['of']}", f"{a['bound_gb_of_the_measured_steps']:.2f} GB", f"at least {gb(whole)} of {gb(card)} GB",
        f"{sum(s['wall_s'] for s in ran):.0f}, {sum(s['wall_s'] for s in ran[1:]):.0f}"]
    assert a["with_a_desktop"] == {"needs_at_least": whole + 800_000_000, "card": card, "room": False}


def test_the_page_opens_that_section_with_what_does_not_fit():
    assert with_room().split(" [Amendment 4]", 1)[0].strip() == (
        "**With nothing else on it each card ran the 19 steps, but neither has room for a screen as well, and whether the RTX 3060 kept its margin "
        "was not read.**")
    x, y = (verdict(b)["arms"]["long_set"]["with_a_desktop"]["needs_at_least"] / 1e9 for b in KEPT)
    assert f"0.8 GB, the plan's rule: {x:.2f} and {y:.2f} GB would be needed. That is worked out, not tried." in with_room()


def test_the_page_gives_the_command_that_was_measured_with_its_margin(monkeypatch):
    block = re.search(r"```bash\n(MODEL=[^`]*E4B_DRIVER_MARGIN_MIB[^`]*)```", (CC12 / "RESULTS-cc12.md").read_text()).group(1).replace("\\\n", " ").split()
    asked = dict(x.split("=") for x in block if "=" in x)
    assert asked.pop("MODEL") == R.R.MODEL and asked.pop("E4B_DRIVER_MARGIN_MIB") == str(R.R.MARGIN_MIB) and block[-3:] == ["python", "-m", "experts4bit_qlora.train"]
    assert asked == R.R.ARMS["long_set"]["env"]
    for box in KEPT:
        assert next(r["kept"]["margin"] for r in watch(box) if r.get("kind") == "kept") == R.R.MARGIN_MIB << 20
    assert "19 chosen steps of 190, not a full run." in with_room() and "**The margin is off by default since.**" in with_room()
    from experts4bit_qlora.engines import card_memory
    monkeypatch.delenv(card_memory.MARGIN_ENV, raising=False)
    assert card_memory.margin_bytes() == 0


def test_the_page_states_the_margin_of_the_one_card_that_read():
    old, new = (verdict(b)["arms"]["long_set"]["room"] for b in KEPT)
    assert old == {"reading": "UNREAD", "why": "5.7 s without a sample"} and new["reading"] == "KEPT" and new["least_free"] >= 128 * 2**20
    least = f"{new['least_free'] / 2**20:.0f} MiB"
    assert cells("**the margin**, bar 128 MiB free at every sample") == [
        "**UNREAD**: 5.7 s without a sample, at most 5 allowed", f"**KEPT**: at least {least}, in step {new['in_step']}"]
    said, rates = with_room(), []
    assert f"with 256 MiB kept for the driver this card ran the 19 measured steps; the least free memory sampled was {least}." in said
    for box in KEPT:
        rows, ran = watch(box), steps(box, "long_set")
        start, end = next(r["t"] for r in rows if r.get("kind") == "kept"), ran[-1]["t"]
        mine = [r["t"] for r in rows if "kind" not in r and start <= r["t"] <= end]
        gaps = [(b - a, b) for a, b in zip([start, *mine], [*mine, end])]
        rates.append(f"{len(mine) / (end - start):.1f}, {max(gaps)[0]:.2f} s")
        long, first = [b for g, b in gaps if g > 5], next(r["before"]["t"] for r in rows if r.get("kind") == "backward")
        assert len(long) == (4 if box == KEPT[0] else 0) and all(b < first < ran[0]["t"] for b in long)
    assert cells("samples a second, longest gap") == rates and "Four gaps were longer than the plan allows, all in the first step and before its first backward." in said
    old_card = said.split("- **RTX 3060:", 1)[1].split(" - **", 1)[0]
    assert "nothing is said about its margin" in old_card and "MiB" not in old_card                     # UNREAD says nothing, so no figure of it stands there


def test_the_page_says_how_near_its_cap_the_rtx_5070_came():
    rows = watch(KEPT[1])
    kept, top = next(r["kept"] for r in rows if r.get("kind") == "kept"), max(steps(KEPT[1], "long_set"), key=lambda s: s["reserved"])
    least = min(r["free"] for r in rows if "kind" not in r and top["began"] <= r["t"] <= top["t"])
    assert (f"PyTorch's highest reservation, in step {top['of']}, came within {(kept['cap'] - top['reserved']) / 2**20:.0f} MiB of its cap, while the least "
            f"sampled in that step was {least / 2**20:.0f} MiB.") in with_room()


@pytest.mark.parametrize("box", BROKEN)
def test_the_page_names_the_boxes_that_never_took_a_step(box):
    doc = verdict(box)
    assert doc["verdict"] == doc["arms"]["long_set"]["verdict"] == "VOID" and not steps(box, "long_set")
    assert "ValueError: Expected a torch.device with a specified index" in doc["arms"]["long_set"]["why"]
    assert f"`{box}`" in with_room() and "was **VOID**: a fault of that package ended it before its first step." in with_room()


def test_the_page_does_not_read_the_two_hosts_times_as_the_caps_cost():
    before, after = (sum(s["wall_s"] for s in steps(b, "long_set")[1:]) for b in (FITS, KEPT[0]))
    was, now = (verdict(b)["box"]["link_gbps"] for b in (FITS, KEPT[0]))
    assert (f"**What the cap costs in time is not known.** The RTX 3060 took {after:.0f} seconds without the first step, against {before:.0f} before, but in "
            f"another host with a slower link ({now:.1f} GB/s against {was:.1f}).") in with_room()


def test_the_steps_with_the_setting_are_those_amendment_1_planned():
    plan, more = (json.loads((CC12 / x).read_text()) for x in ("cc12_steps.json", "cc12_steps_update.json"))
    rows = plan["tools/3000/1024/2048/4"]
    listed = [(x["step"], x["micro_batches"]) for x in rows["worst"][str(R.R.CHUNK_FROM)]]
    planned = [*enumerate(rows["first"][:2]), *listed, *enumerate(more["spare"], listed[-1][0] + 1), *((x["step"], x["micro_batches"]) for x in more["more"])]
    now = [(s["of"], s["micro_batches"]) for s in steps(FITS, "long_set")]
    assert len(planned) == 19 and now == planned
    assert [(s["of"], s["micro_batches"]) for s in steps(AGAIN, "long_auto")][:4] == planned[:4]      # then its trainer halved the budget
    assert [(s["of"], s["micro_batches"]) for s in steps(STOPPED, "long_set")] == planned[:1]
    before = {s["of"] for s in steps(OLD, "long")}
    new = {n for n, _ in now} - before
    assert {43, 91, 36} <= new
    assert f"{len(new)} of the 19 had not run with it before. With those of the first table it is now {len(before | new)} of {rows['steps']}." in with_the_setting()


def test_the_advice_stays_where_the_recipe_did_not_fit():
    choosing = " ".join((CC12.parents[1] / "docs" / "CHOOSING.md").read_text().split())
    assert "**For longer rows, set `E4B_CHUNKED_LM_LOSS=1`.**" in page() and verdict(AGAIN)["arms"]["long_auto"]["verdict"] == "DOES_NOT_FIT"
    assert "**On 12 GB that is not low enough for rows of up to 1,024 tokens:**" in choosing and "Set `1` there. That is still tight: " in choosing
    assert ("with it an RTX 3060 ran all 19 measured steps. Of two RTX 5070, which ran different sets of steps, one finished its own and the other "
            "ran out of memory in its second step.") in choosing


def test_the_page_never_says_a_full_run_was_made():
    text = page()
    assert not re.search(r"\btook [\d.]+ hours|trained for [\d.]+ hours|completed", text) and "worked out" in text
