# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""XSK's rule on made-up evidence: every reading it can give, every fault that voids it, and that the plan says what the code does."""

import json
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bench.xsk import xsk_reduce as R  # noqa: E402
from bench.xsk import xsk_run  # noqa: E402

PLAN = " ".join((ROOT / "bench" / "xsk" / "XSK-PREREG.md").read_text().split())
IDS = R.base.frozen_ids()["api"]


def launch():
    return dict(R.PINS, schema=R.SCHEMA, head="a" * 40, main="b" * 40, gpu=R.hsr.CARD, gpu_bytes=33_670_758_400, snapshots=R.hsr.SNAPSHOTS,
                ids_sha256=R.ids_sha(), items=R.frozen_items(), adapters={m: a["sha256"] for m, a in R.ADAPTERS.items()}, prompts=dict.fromkeys(R.MODELS, "c" * 64))


def answers(model, arm, right):
    rows = [{"id": i, "ok": int(k < right), "why": "calls", "text": "[f()]", "tokens": 5} for k, i in enumerate(IDS)]
    return {"schema": R.SCHEMA, "model": f"{model}-{arm}", "task": "api", "form": "chat", "batch": 32, "cap": 320, "steps": 200, "wall_s": 700.0, "rows": rows}


def put(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc))


def record(m):
    n = R.hsr.EXPERTS[m]
    return {"schema": R.SCHEMA, "model": m, "experts": [n] * 40, "router_rows": [n] * 40, "expert_bytes": R.hsr.nmoe.expert_bytes(n), "fused": True,
            "prompts_sha256": "c" * 64, "adapter_sha256": R.ADAPTERS[m]["sha256"], "items": R.frozen_items(), "loss": {a: R.ADAPTERS[m][a] + 0.004 for a in R.ARMS}, "wall_s": 1700.0}


def evidence(out, right, stop=None):
    """``right``: {model: (without the adapter, with it)}."""
    put(out / "launch.json", launch())
    for m, counts in right.items():
        put(out / f"model-{m}.json", record(m))
        for arm, k in zip(R.ARMS, counts):
            put(out / "passes" / f"{m}-{arm}.json", answers(m, arm, k))
    if stop:
        put(out / "stop.json", dict(stop, schema=R.SCHEMA))
    return out


@pytest.mark.parametrize("whole, cut, verdict, which", [
    ((555, 516), (538, 538), "NO_LOSS", None), ((555, 515), (538, 538), "LOSS", ["whole"]), ((555, 555), (538, 498), "LOSS", ["cut"]),
    ((555, 400), (538, 400), "LOSS", ["whole", "cut"]), ((555, 600), (538, 499), "NO_LOSS", None)])
def test_forty_items_on_either_model_are_a_loss(tmp_path, whole, cut, verdict, which):
    doc = R.reduce_dir(evidence(tmp_path, {"whole": whole, "cut": cut}))
    assert (doc["verdict"], doc.get("which")) == (verdict, which), doc
    r = doc["models"]["whole"]
    assert r["right"] == {"base": whole[0], "sql": whole[1]} and r["lost_items"] == whole[0] - whole[1] == r["lost"] - r["won"]
    assert r["points"] == pytest.approx((whole[0] - whole[1]) / 8)


def test_the_counts_and_the_error_are_paired(tmp_path):
    out = evidence(tmp_path, {"whole": (555, 555), "cut": (538, 538)})
    doc = answers("cut", "sql", 538)
    for k, why in enumerate(("does not parse", "does not parse", "calls")):
        doc["rows"][k].update(ok=0, why=why)
    doc["rows"][700]["ok"] = 1
    put(out / "passes" / "cut-sql.json", doc)
    r = R.reduce_dir(out)["models"]["cut"]
    assert (r["won"], r["lost"], r["lost_unread"], r["lost_wrong"], r["lost_items"], r["unread"]) == (1, 3, 2, 1, 2, {"base": 0, "sql": 2})
    d = [1] * 3 + [-1] + [0] * 796
    m = sum(d) / 800
    assert r["se"] == pytest.approx(100 * (sum((x - m) ** 2 for x in d) / 799 / 800) ** .5)


def test_one_model_alone(tmp_path):
    """A loss on the first model answers the question; no loss on it alone does not."""
    late = {"reason": "time", "model": "cut", "left_s": 2000.0}
    assert R.reduce_dir(evidence(tmp_path / "a", {"whole": (555, 510)}, late))["verdict"] == "LOSS"
    assert R.reduce_dir(evidence(tmp_path / "b", {"whole": (555, 550)}, late))["verdict"] == "INCOMPLETE"
    assert R.reduce_dir(evidence(tmp_path / "c", {}, {"reason": "failed", "model": "whole"}))["verdict"] == "INCOMPLETE"
    assert R.reduce_dir(evidence(tmp_path / "d", {"whole": (555, 550)}, {"reason": "failed", "model": "cut"}))["verdict"] == "INCOMPLETE"
    assert R.need_s([1700.0]) == 2125 and R.need_s([]) == R.FIRST_S
    for name, right, stop in (("e", {"whole": (555, 510)}, dict(late, left_s=2126.0)), ("f", {"whole": (555, 510), "cut": (538, 538)}, late),
                              ("g", {"whole": (555, 510)}, None), ("h", {"whole": (555, 510)}, dict(late, reason="tired"))):
        assert R.reduce_dir(evidence(tmp_path / name, right, stop))["verdict"] == "VOID", name


def faults():
    yield from (("launch.json", k, "0") for k in (*R.PINS, "head", "gpu", "gpu_bytes", "snapshots", "ids_sha256", "items", "adapters"))
    yield "launch.json", "prompts", {"whole": "c" * 64, "cut": "d" * 64}
    yield from (("model-cut.json", k, v) for k, v in (("model", "whole"), ("experts", [256] * 40), ("router_rows", [256] * 40), ("expert_bytes", 1), ("fused", False),
                                                      ("prompts_sha256", "d" * 64), ("adapter_sha256", R.ADAPTERS["whole"]["sha256"]),
                                                      ("items", dict(R.frozen_items(), **{"api-test": "0"})), ("wall_s", None)))
    base, sql = (R.ADAPTERS["cut"][a] for a in R.ARMS)
    yield from (("model-cut.json", "loss", {"base": b, "sql": s}) for b, s in ((base, base), (sql, sql), (base + .011, sql), (base, sql - .011), (base, "nan")))
    yield from (("passes/cut-sql.json", k, v) for k, v in (("model", "cut-base"), ("task", "sql"), ("form", "raw"), ("batch", 48), ("rows", [])))


@pytest.mark.parametrize("file, key, value", tuple(faults()), ids=lambda v: str(v)[:24])
def test_a_wrong_record_is_void(tmp_path, file, key, value):
    out = evidence(tmp_path, {"whole": (555, 510), "cut": (538, 538)})
    assert R.reduce_dir(out)["verdict"] == "LOSS"
    doc = json.loads((out / file).read_text())
    assert key in doc
    put(out / file, dict(doc, **{key: value}))
    assert R.reduce_dir(out)["verdict"] == "VOID"


def test_two_tokenizers_that_disagree_are_void(tmp_path):
    """Each model's record agrees with its own tokenizer, so only the comparison of the two can see it."""
    out = evidence(tmp_path, {"whole": (555, 510), "cut": (538, 538)})
    put(out / "launch.json", dict(launch(), prompts={"whole": "c" * 64, "cut": "d" * 64}))
    put(out / "model-cut.json", dict(record("cut"), prompts_sha256="d" * 64))
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "VOID" and "launch: prompts" in doc["why"], doc


def test_a_changed_reference_is_refused_though_every_prompt_is_the_same(tmp_path, monkeypatch):
    from bench.sapi.sapi_data import digest
    items = {"api": {"test": [{"id": "api-1", "question": "q", "reference": "[f(a=1)]"}]}, "sql": {"val": [{"id": "sql-1", "reference": "SELECT 1"}]}}
    want = {"api-test": digest(items["api"]["test"]), "sql-val": digest(items["sql"]["val"])}
    assert set(want) == set(R.frozen_items())
    monkeypatch.setattr(R, "frozen_items", lambda: want)
    put(tmp_path / "items.json", items)
    assert xsk_run.read_items(tmp_path / "items.json") == (items, want)
    for t, part in (("api", "test"), ("sql", "val")):
        other = json.loads(json.dumps(items))
        other[t][part][0]["reference"] += " "
        put(tmp_path / "items.json", other)
        with pytest.raises(R.hsr.FAULTS, match="frozen items"):
            xsk_run.read_items(tmp_path / "items.json")


@pytest.mark.parametrize("file", ["launch.json", "model-whole.json", "passes/whole-base.json", "passes/cut-sql.json"])
def test_a_missing_record_is_void(tmp_path, file):
    out = evidence(tmp_path, {"whole": (555, 510), "cut": (538, 538)})
    (out / file).unlink()
    assert R.reduce_dir(out)["verdict"] == "VOID"


def test_the_runner_stops_for_time_and_after_a_failure(tmp_path):
    def args(out, seconds):
        put(out / "launch.json", launch())
        return types.SimpleNamespace(out=out, deadline=time.time() + R.RESERVE + seconds, whole="w", cut="c", adapters=Path("a"))

    def call(out):
        def one(name, more, seconds):
            put(out / f"model-{name}.json", record(name))
            for arm in R.ARMS:
                put(out / "passes" / f"{name}-{arm}.json", answers(name, arm, 500))
        return one

    def fails(name, more, seconds):
        raise subprocess.CalledProcessError(1, name)
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    xsk_run.models(args(a, R.FIRST_S - 5), call(a))
    assert R.reduce_dir(a)["verdict"] == "INCOMPLETE" and json.loads((a / "stop.json").read_text())["model"] == "whole"
    xsk_run.models(args(b, R.FIRST_S + 5), call(b))
    assert R.reduce_dir(b)["verdict"] == "NO_LOSS" and not (b / "stop.json").exists()
    with pytest.raises(subprocess.CalledProcessError):
        xsk_run.models(args(c, R.FIRST_S + 5), fails)
    assert R.reduce_dir(c)["verdict"] == "INCOMPLETE" and json.loads((c / "stop.json").read_text())["reason"] == "failed"


def test_the_plan_says_what_the_code_does():
    for text in (f"{R.LINE} of the {R.N_TEST}", R.PINS["tree"], *(a["sha256"] for a in R.ADAPTERS.values()), *(s["revision"] for s in R.hsr.SNAPSHOTS.values()),
                 f"batches of {R.BATCH}", f"at most {R.base.CAP} new tokens", f"{R.CLOSE} nats", f"{R.FIRST_S:,} s", f"{R.SLOWER} times", f"{R.RESERVE} s"):
        assert text in PLAN, text
    for m, a in R.ADAPTERS.items():
        assert f"{a['base']:.4f} and {a['sql']:.4f}" in PLAN
    for points in (0, 2.5, 5, 7.5):
        assert f"| {points} | {100 * R.chance(points):.0f} % |" in PLAN or f"| {points} | under 1 % |" in PLAN and R.chance(points) < 0.01


def test_the_adapters_are_the_ones_the_half_size_test_recorded():
    import gzip
    for m, a in R.ADAPTERS.items():
        doc = json.loads(gzip.decompress((Path(R.hsr.__file__).parent / "receipts" / "hsr-5090-2" / f"train-{m}-11.json.gz").read_bytes()))
        assert a == {"sha256": doc["last_adapter"]["sha256"], "base": doc["untrained_validation"], "sql": doc["validation"]["200"]}
