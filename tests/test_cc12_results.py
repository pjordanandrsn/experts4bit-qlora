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
BOXES = sorted(p.name for p in (CC12 / "receipts").iterdir())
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
    return request.param, tmp_path


@pytest.mark.parametrize("evidence", BOXES, indirect=True)
def test_the_digests_are_the_files(evidence):
    box, unpacked = evidence
    home, sums, store = CC12 / "receipts" / box, digests(box, "SHA256SUMS"), digests(box, "STORE-ONLY.sha256")
    here = {p.relative_to(home).as_posix(): sha(p.read_bytes()) for p in home.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS", "STORE-ONLY.sha256"):
        here.pop(name)
    assert sums == {**here, **store} and {"verdict.json", "registration.json", "pins.json", "processes.jsonl"} <= here.keys()
    assert store == {n: sha((unpacked / n).read_bytes()) for n in store} and "plan.json" in store
    assert {n + ".gz" for n in store if n != "plan.json"} == {n for n in here if n.endswith(".gz")}


@pytest.mark.parametrize("box", BOXES)
def test_the_box_ran_the_registered_commit(box):
    told, pins = (json.loads((CC12 / "receipts" / box / n).read_text()) for n in ("registration.json", "pins.json"))
    assert pins["e4b"] == told["commit"] and pins["run_id"] == box and told["path"] == "bench/cc12/CC12-PREREG.md"
    assert sha((CC12 / "CC12-PREREG.md").read_bytes()) == told["blob_sha256"]                         # as the box read it
    assert f"package tree `{told['package_tree']}`" in page()


@pytest.mark.parametrize("evidence", BOXES, indirect=True)
def test_the_verdict_recomputes_byte_for_byte(evidence, monkeypatch):
    box, unpacked = evidence
    monkeypatch.setattr(R, "sum", left_to_right, raising=False)
    assert json.dumps(R.reduce(unpacked), indent=1, allow_nan=False) + "\n" == (CC12 / "receipts" / box / "verdict.json").read_text()


def cells(label):
    """The cells of the page's table row that begins with ``label``."""
    row = next(x for x in (CC12 / "RESULTS-cc12.md").read_text().splitlines() if x.startswith(f"| {label}"))
    return [c.strip() for c in row.strip("|").split("|")][1:]


ARMS = [n for n in ("default", "long", "long_auto", "stock") if verdict("cc12-3060-1")["arms"][n]["verdict"] != "NOT_RUN"]


def test_the_table_states_what_the_receipts_say():
    arms = verdict("cc12-3060-1")["arms"]
    d = [arms[n] for n in ARMS]
    gb = lambda b: f"{b / 1e9:.2f} GB"  # noqa: E731
    assert cells("fit, bar 11.0 GB") == [f"**{a['verdict']}**" for a in d]
    ran_out = arms["long_auto"]["ran_out"]
    assert ran_out["times"] == 1 and ran_out["after_steps"] == 2 and arms["long_auto"]["token_budget"] == {"asked": 2048, "settled": 1024}
    assert cells("highest memory allocated") == [("ran out at " if "ran_out" in a else "") + gb(a["peak"]["allocated"]) for a in d]
    assert cells("upper bound, for the measured steps") == [f"{a['bound_gb_of_the_measured_steps']:.2f} GB" for a in d]
    t = [a.get("time") for a in d]
    assert cells("seconds a step") == [f"{x['step_s_median']:.1f} ({x['step_s_range'][0]:.1f} to {x['step_s_range'][1]:.1f})" if x else "not timed" for x in t]
    assert cells("tokens a second") == [f"{x['tokens_a_s']:.0f} / {x['answer_tokens_a_s']:.0f}" if x else "not timed" for x in t]
    for a, x, cell in zip(d, t, cells("full run, worked out"), strict=True):
        assert cell.startswith(f"{x['run_hours']:.1f} h for {x['run_steps']:,} steps, {a['time_verdict']}" if x else "not timed")


def test_the_page_opens_with_what_was_not_done():
    text, box = page(), "cc12-3060-1"
    first = text.split("| RTX 3060", 1)[0]
    assert "No run was made to its end, and nothing was scored." in first and "with nothing else on it" in first
    for arm, of in (("default", "1,000"), ("long", "190")):
        assert f"{len({s['of'] for s in steps(box, arm)})} different {'steps of' if arm == 'default' else 'of'} {of}" in first
    t = verdict(box)["arms"]["default"]["time"]
    assert f"worked out at {t['run_hours']:.1f} hours, because it passes over its {t['distinct_rows']:,} rows {t['run_rows'] / t['distinct_rows']:.0f} times" in first


def test_the_page_states_the_memory_beside_the_card():
    text, arms = page(), verdict("cc12-3060-1")["arms"]
    card = verdict("cc12-3060-1")["box"]["card_bytes"] / 1e9
    whole = [arms[n]["peak"]["whole_card_at_least"] / 1e9 for n in ("default", "long")]
    assert not any(a["with_a_desktop"]["room"] for a in arms.values() if "with_a_desktop" in a)
    assert f"held at least {whole[0]:.2f} and {whole[1]:.2f} GB of its {card:.2f}" in text
    host = [a["host_memory"] for a in arms.values() if "host_memory" in a]
    assert f"peaked at {max(h['VmHWM'] for h in host) / 1e9:.1f} GB, of which at most {max(h['RssAnon+RssShmem'] for h in host) / 1e9:.1f} GB cannot be dropped" in text


def test_the_page_states_what_the_loss_setting_saves_on_the_steps_both_arms_took():
    (a0, a1), (b0, b1) = (steps("cc12-3060-1", arm)[:2] for arm in ("long", "long_auto"))
    for a, b in ((a0, b0), (a1, b1)):
        assert (a["of"], a["micro_batches"], a["loss"]) == (b["of"], b["micro_batches"], b["loss"])
    below = [sum(rows * width * 151_936 * 4 < 2**30 for rows, width in s["micro_batches"]) for s in (b0, b1)]     # the default's own limit
    assert below == [1, 0] and a0["losses"]["small_calls"] == a1["losses"]["small_calls"] == b1["losses"]["small_calls"] == 0 < b0["losses"]["small_calls"]
    assert f"the peak was {b0['allocated'] / 1e9:.2f} GB without the setting and {a0['allocated'] / 1e9:.2f} GB with it" in page()
    assert abs(a1["allocated"] - b1["allocated"]) < 0.01e9


def test_the_page_compares_the_two_loops_on_the_same_steps():
    doc, a, b = verdict("cc12-3060-1"), steps("cc12-3060-1", "default"), steps("cc12-3060-1", "stock")
    assert [(s["of"], s["micro_batches"]) for s in a] == [(s["of"], s["micro_batches"]) for s in b]
    peaks = [doc["arms"][n]["peak"]["allocated"] for n in ("default", "stock")]
    assert abs(peaks[0] - peaks[1]) < 0.01e9
    before = json.loads((CC12.parent / "p146" / "receipts" / "p146-4090-6" / "verdict.json").read_text())["S"]
    assert f"took {doc['stock_over_default']:.2f} times as long a step, on the same steps and with the same peak" in page()
    assert f"On an RTX 4090 that ratio was {before:.2f}" in page()


def test_the_page_never_says_a_full_run_was_made():
    text = page()
    assert not re.search(r"\btook [\d.]+ hours|trained for [\d.]+ hours|completed", text) and "worked out" in text
