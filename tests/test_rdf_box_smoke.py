# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RDF's CPU rehearsal (bench/rdf/, RDF-PREREG.md "Before any box", Amendment 2; #2302): RDH's real box script,
on RDH's smoke test's tiny model and stand-ins (``tests/test_rdh_box_smoke.py``'s ``cpu_box`` fixture), run through RDF's
own path: each of the eight segments through ``rdf_seg.main`` (which imports ``rdh_box``: the fixture's module is put in
its place), a stand-in ``cpu_loop.json``, then ``rdf_reduce.main --rehearsal``. It must read VALID with Q5 for B to E and
the wrapper's memory record for all eight segments, and VOID once ``cpu_loop.json`` is gone."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

REPO = Path(__file__).resolve().parents[1]
RDF = REPO / "bench" / "rdf"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_rdh_box_smoke import STEPS, cpu_box  # noqa: E402,F401  (the fixture, reused as RDH's smoke test defines it)


@pytest.fixture(autouse=True)
def _the_synchronous_staging_path(monkeypatch):
    """This lane's registered stagings are the synchronous path's: backward prefetch and the backward index cache, on by
    default in layer_major_step since lanes BIX (#2303) and BXS (#2307), are set off here."""
    monkeypatch.setenv("E4B_BACKWARD_PREFETCH", "0")
    monkeypatch.setenv("E4B_BACKWARD_INDEX_CACHE", "0")

Q5_VERDICTS = {"SAME", "SMALLER", "LARGER", "INCONCLUSIVE", "UNTESTED (self-pairs)"}


def _rdf(name):
    spec = importlib.util.spec_from_file_location(f"{name}_under_rdf_smoke", RDF / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rdfs_path_eight_segments_and_its_reducer(cpu_box, monkeypatch):  # noqa: F811  (the imported fixture)
    box, _red, model, tmp = cpu_box
    monkeypatch.setitem(sys.modules, "rdh_box", box)                  # rdf_seg does `import rdh_box`
    seg = _rdf("rdf_seg")
    out = tmp / "out"
    out.mkdir()
    from experts4bit_qlora.engines import ckpt_offload, route_plan
    for k, rel in enumerate(box.SEGMENTS, 1):
        ckpt_offload.CKPT_OFFLOAD_STATS["layers"] = 0                   # what a fresh process starts from
        route_plan.reset_route_plan_reuse()
        assert seg.main(["--release", rel, "--segment", str(k), "--model", str(model), "--data",
                         str(tmp / "data.json"), "--outdir", str(out)]) == 0
    (out / "cpu_loop.json").write_text(json.dumps({"python": 311, "mops": 31.5, "reads": [31.5, 30.9, 31.1],
                                                   "floor": 30.0}))
    rdf = _rdf("rdf_reduce")
    monkeypatch.setattr(rdf.rdh, "STEPS", STEPS)
    monkeypatch.setattr(rdf.rdh, "TIMED", STEPS - rdf.rdh.WARM)
    version = json.loads((out / "seg2.json").read_text())["versions"]["e4b"]
    verdict = tmp / "verdict.json"
    args = ["--dir", str(out), "--out", str(verdict), "--new-version", version, "--rehearsal"]
    assert rdf.main(args) == 0
    v = json.loads(verdict.read_text())
    assert v["verdict"] == "VALID" and v["lane"] == "RDF", v["reasons"]
    assert set(v["Q"]) == {"Q1", "Q2", "Q3", "Q4"} and set(v["Q5"]) == set("BCDE")
    assert all(v["Q5"][x]["verdict"] in Q5_VERDICTS for x in "BCDE"), v["Q5"]
    assert all(v["rss"][str(k)]["outcome"] == "returned 0" for k in range(1, 9)), v["rss"]
    assert all(v["rss"][str(k)]["segment"] == k for k in range(1, 9))
    assert v["rss_peak"]["1"] == {"missing": "FileNotFoundError"}       # the sampler runs only under the runner
    (out / "cpu_loop.json").unlink()
    assert rdf.main(args) == 0
    v = json.loads(verdict.read_text())
    assert v["verdict"] == "VOID" and "cpu_loop.json missing or unreadable" in v["reasons"] and "Q5" not in v
