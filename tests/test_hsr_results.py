# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""HSR's published reading recomputes from its receipts (bench/hsr/receipts/hsr-5090-2), and the page says what they say."""

import gzip
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from statistics import median

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.hsr import hsr_reduce as R

HSR = Path(R.__file__).parent
BOX = HSR / "receipts" / "hsr-5090-2"
load = lambda name: json.loads((BOX / name).read_text())  # noqa: E731


def page():
    return " ".join((HSR / "RESULTS-hsr.md").read_text().split())


def near(a, b):
    """Equal, but for the last digits of a float: Python versions add up differently."""
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(near(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(near, a, b))
    return a == pytest.approx(b, rel=1e-9) if isinstance(a, float) and isinstance(b, (int, float)) else a == b


def line_table(doc):
    """The page's first table."""
    x, points = doc["lines"], lambda v: f"{100 * v:.1f}"
    s, m, gone = x["score"], x["memory"], {k: len(v) for k, v in x["stability"]["broke_down"].items()}
    met = lambda ok: "met" if ok else "**missed**"  # noqa: E731
    return [
        f"| score, points of right answers the cut loses | {points(s['gap'])}, upper bound {points(s['high'])} | at most {100 * R.MARGIN:.1f} | "
        f"{ {'WITHIN': 'met', 'WORSE': '**missed**', 'UNRESOLVED': '**not settled**'}[s['read']]} |",
        f"| stability, runs whose gradients broke down | cut {gone['cut']} of 5, whole {gone['whole']} of 5 | cut at most {R.MAX_BROKEN} | {met(x['stability']['ok'])} |",
        f"| speed, training tokens per second, cut over whole | {x['speed']['ratio']:.3f}, lower bound {x['speed']['low']:.3f} | above {R.MIN_SPEED:.2f} | {met(x['speed']['ok'])} |",
        f"| memory, most the cut held in training | {m['worst_cut'] / 2**30:.2f} GiB | at most {R.CAP_BYTES / 2**30} GiB | {met(m['worst_cut'] <= R.CAP_BYTES)} |",
        f"| memory saved at the peak, smallest of five | {m['saved'] / 1e9:.2f} GB allocated, {m['saved_reserved'] / 1e9:.2f} GB reserved | "
        f"at least {R.SAVED / 1e9} and {R.SAVED_RESERVED / 1e9} GB | {met(m['saved'] >= R.SAVED and m['saved_reserved'] >= R.SAVED_RESERVED)} |",
        f"| learning, smallest fall of the loss in ten runs | {min(v for r in x['learning']['fell'].values() for v in r):.3f} nats | at least {R.LEARNED} | {met(x['learning']['ok'])} |",
    ]


def pair_table(doc):
    """The page's second table: one row a seed, whole then cut."""
    cells = (lambda r: f"{r['right']:,}", lambda r: f"{r['loss']:.4f}", lambda r: f"{r['tokens_s']:,.0f}",
             lambda r: f"{r['memory']['allocated'] / 1e9:.2f}", lambda r: str(r["selected_step"]))
    return [f"| {seed} | " + " | ".join(" / ".join(f(p[m]) for m in R.MODELS) for f in cells) + " |" for seed, p in doc["pairs"].items()]


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    out = tmp_path_factory.mktemp("hsr")
    (out / "passes").mkdir()
    for p in BOX.rglob("*.json.gz"):
        (out / p.relative_to(BOX).with_suffix("")).write_bytes(gzip.decompress(p.read_bytes()))
    for p in (BOX / "launch.json", *BOX.glob("pair-*.json")):
        (out / p.name).write_bytes(p.read_bytes())
    return out


def test_the_digests_are_the_files(evidence):
    read = lambda name: dict(reversed(x.split("  ")) for x in (BOX / name).read_text().splitlines())  # noqa: E731
    sums, store = read("SHA256SUMS"), read("STORE-ONLY.sha256")
    here = {p.relative_to(BOX).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS", "STORE-ONLY.sha256"):
        here.pop(name)
    assert sums == {**here, **store} and len(store) == len(list(BOX.rglob("*.json.gz")))
    assert store == {k: hashlib.sha256((evidence / k).read_bytes()).hexdigest() for k in store}


def test_the_box_ran_the_registered_commit():
    launch, told = load("launch.json"), load("registration.json")
    assert launch["head"] == told["commit"] and told["package_tree"] == launch["tree"] == R.PINS["tree"] and told["path"] == "bench/hsr/HSR-PREREG.md"
    assert hashlib.sha256((HSR / "HSR-PREREG.md").read_bytes()).hexdigest() == told["blob_sha256"]
    for m in R.MODELS:
        assert load(f"snapshot_hashes_{m}.json")["revision"] == R.SNAPSHOTS[m]["revision"]


def test_the_verdict_recomputes(evidence, tmp_path):
    """From the box's own scores, but for the answers that SQLite 3.54.1 scored the other way when all were scored again."""
    want, moved = load("verdict.json"), load("rescored.json")["moved"]
    assert want.pop("scored_by") == {"sqlite": R.SQLITE, "moved": len(moved)}
    shutil.copytree(evidence, tmp_path / "box")
    told = R.reduce_dirs([evidence])
    for m in moved:
        doc = json.loads((evidence / m["file"]).read_text())
        row, = (r for r in doc["rows"] if r["id"] == m["id"])
        assert (row["ok"], row["why"]) == (m["box"], m["box_why"]) and m["here"] != m["box"]
        row.update(ok=m["here"], why=m["here_why"])
        (tmp_path / "box" / m["file"]).write_text(json.dumps(doc))
    got = R.reduce_dirs([tmp_path / "box"])
    assert got.pop("scored_by") == told.pop("scored_by") == "the boxes" and near(got, want) and not near(told, want) and told["verdict"] == want["verdict"] == "PASS"


def rose(evidence, model, seed):
    """The norms above ten times the median of the 50 steps before, after warmup: what five in a row of would be a breakdown."""
    n = [x["grad_norm"] for x in json.loads((evidence / f"train-{model}-{seed}.json").read_text())["steps"]]
    return [n[i] for i in range(R.WARM, len(n)) if n[i] > R.FACTOR * median(n[max(0, i - R.WINDOW):i])]


def test_the_page_states_what_the_receipts_say(evidence):
    doc, text = load("verdict.json"), page()
    for row in (*line_table(doc), *pair_table(doc)):
        assert row in text
    assert doc["sentence"] in text and (HSR / "RESULTS-hsr.md").read_text().splitlines()[0].endswith(f"({doc['verdict']})")
    assert set(re.findall(r"`([0-9a-f]{40})`", text)) <= {R.PINS["tree"], load("launch.json")["head"]}
    won = {s: p["cut"]["right"] - p["whole"]["right"] for s, p in doc["pairs"].items()}
    total, others = sum(won.values()), [v for s, v in won.items() if s != "14"]
    assert f"Seed 14 gives {won['14']} of the {total} answers" in text and f"without it the cut is {100 * sum(others) / 4 / R.N_TEST:.1f} points above" in text
    spread, free = doc["spread"], doc["untrained"]
    assert f"{spread['whole']['points']:.1f} points for the whole model and {spread['cut']['points']:.1f} for the cut" in text
    assert f"{spread['whole']['nats']:.4f} and {spread['cut']['nats']:.4f} nats" in text
    assert f"{free['whole']['right']} of {free['whole']['of']} right for the whole model and {free['cut']['right']} for the cut" in text
    first = {m: [json.loads((evidence / "passes" / f"{m}-{s}.json").read_text())["rows"][:800] for s in R.SEEDS] for m in R.MODELS}
    bare = {m: [r["id"] for r in json.loads((evidence / "passes" / f"{m}-untrained.json").read_text())["rows"]] for m in R.MODELS}
    assert all([r["id"] for r in rows] == bare[m] for m in R.MODELS for rows in first[m])
    mean = {m: sum(r["ok"] for rows in first[m] for r in rows) / 5 for m in R.MODELS}
    gained = {m: (mean[m] - free[m]["right"]) / 8 for m in R.MODELS}
    assert f"average {mean['whole']:.1f} and {mean['cut']:.1f} on the same items: {gained['whole']:.1f} points gained, and {gained['cut']:.1f}" in text
    gone, = load("rescored.json")["moved"]
    assert gone["file"] == "passes/whole-14.json" and f"own count is therefore {doc['pairs']['14']['whole']['right'] - 1:,} for that run" in text
    assert f"SQLite {load('launch.json')['sqlite']} refused" in text
    x = {m: [v for s in R.SEEDS for v in rose(evidence, m, s)] for m in R.MODELS}
    assert f"{len(x['cut'])} such steps in the cut's five runs, the largest norm {max(x['cut']):,.0f}, and {len(x['whole'])} in the whole model's, the largest {max(x['whole']):,.0f}" in text


def test_the_support_page_quotes_the_receipts():
    doc, text = load("verdict.json"), " ".join((HSR.parents[1] / "docs" / "HALF-SIZE-MOE.md").read_text().split())
    mean = {m: {k: sum(f(p[m]) for p in doc["pairs"].values()) / 5 for k, f in (("right", lambda r: 100 * r["right"] / R.N_TEST), ("speed", lambda r: r["tokens_s"]))}
            for m in R.MODELS}
    most, held = ({m: max(p[m]["memory"][k] for p in doc["pairs"].values()) / 1e9 for m in R.MODELS} for k in ("allocated", "reserved"))
    both = lambda f: " | ".join(f(m) for m in R.MODELS) + " |"  # noqa: E731
    assert both(lambda m: f"{mean[m]['right']:.1f} %") in text and both(lambda m: f"{mean[m]['speed']:,.0f}") in text and both(lambda m: f"{most[m]:.1f} GB") in text
    assert both(lambda m: f"{held[m]:.1f} GB") in text
    s, free = doc["lines"]["score"], doc["untrained"]
    assert f"untrained, {free['cut']['right']} against {free['whole']['right']} of the first {free['cut']['of']} questions" in text
    assert f"the difference is {-100 * s['gap']:.1f} points, with one-sided 95 % bounds of {-100 * s['low']:.1f} above and {100 * s['high']:.1f} below" in text
