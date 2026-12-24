"""Lane RSM's reading (bench/rsm/RESULTS-rsm.md, #2334): the verdict re-derives byte for byte from the committed records, every
file the run left is accounted for, the box ran the registered head and kit, and the page says what the verdict says."""
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RSM = REPO / "bench" / "rsm"
BOX = RSM / "receipts" / "rsm-5090-1"
sys.path.insert(0, str(RSM))
import rsm_reduce as reducer  # noqa: E402

HEAD = "69a88744f4fbf0ef9bc8dc700b15c35df7f4430a"          # registration/rsm at the launch
TREE = "c161040fff18edcb67432476d5b610216771c160"          # its package tree
OURS = {"SHA256SUMS", "STORE-ONLY.sha256"}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sums(name):
    return {n: d for d, n in (ln.split("  ", 1) for ln in (BOX / name).read_text().splitlines())}


def test_the_verdict_re_derives():
    text = (BOX / "verdict.json").read_text()
    assert json.dumps(reducer.reduce(str(BOX)), indent=1, sort_keys=True) + "\n" == text
    v = json.loads(text)
    assert (v["verdict"], v["stock"]["read"], v["det"]["read"]) == ("RESUMES", "IDENTICAL", "IDENTICAL")
    assert v["stock"]["distance"]["A2-X"] > 0 == v["stock"]["distance"]["W1-A2"] == v["stock"]["distance"]["W1-B2"] == v["det"]["distance"]["D1-E2"]


def test_every_file_the_run_left_is_accounted_for():
    sums, store = _sums("SHA256SUMS"), _sums("STORE-ONLY.sha256")
    here = {p.relative_to(BOX).as_posix() for p in BOX.rglob("*") if p.is_file()} - OURS
    assert not here & store.keys() and here | store.keys() == sums.keys()
    assert all(_sha(BOX / n) == sums[n] for n in here) and all(sums[n] == h for n, h in store.items())
    for n in here:
        assert not re.search(rb"\r|GPU-[0-9a-f]{8}-|/(?:home|Users)/", (BOX / n).read_bytes()), n


def test_the_box_ran_the_registered_head_and_kit():
    sums = _sums("SHA256SUMS")
    for n in ("rsm_run.sh", "rsm_box.py", "rsm_reduce.py"):
        assert sums[n] == _sha(RSM / n), n
    reg = json.loads((BOX / "registration.json").read_text())
    assert (reg["commit"], reg["package_tree"], reg["ref"], reg["path"], reg["blob_sha256"]) == (
        HEAD, TREE, "refs/heads/registration/rsm", "bench/rsm/RSM-PREREG.md", _sha(RSM / "RSM-PREREG.md"))
    pins = json.loads((BOX / "pins.json").read_text())
    assert pins["e4b"] == pins["e4b_asked"] == HEAD


def test_the_page_says_what_the_verdict_says():
    page, v = (RSM / "RESULTS-rsm.md").read_text(), json.loads((BOX / "verdict.json").read_text())
    snap = [v[p]["snapshot"] for p in ("stock", "det")]
    assert "**Verdict: RESUMES.**" in page and page.count("| IDENTICAL |") == 2 and TREE in page
    assert f"{v['stock']['distance']['W1-X']:.3f} of a whole run's own change" in page
    assert {f"{s['median_s']:.1f}" for s in snap} == {"0.6"} and "took 0.6 s (median) and 487 MB" in page
    assert {round(s["max_bytes"] / 1e6) for s in snap} == {487} and {s["max_peak_rise"] for s in snap} == {0}
    codes = [json.loads(ln)["rc"] for ln in (BOX / "processes.jsonl").read_text().splitlines()]
    assert sorted(codes) == [0] * 8 + [1] + [137] * 3
    assert "bench/rsm/" not in (REPO / "docs" / "claims.json").read_text()
