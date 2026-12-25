"""Lane RGP's reading (bench/rgp/RESULTS-rgp.md, #2333): every run directory's verdict re-derives byte for byte from its
``reading.json``, every file the run left is accounted for, the box ran the registered head, and the page's numbers are what
``rgp_page.py`` writes from the receipts. Written before any data: the same checks run on a made-up healthy receipt, and on broken
copies of it that must fail."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RGP = REPO / "bench" / "rgp"
sys.path.insert(0, str(RGP))
import rgp_page as page  # noqa: E402
import rgp_reduce as reducer  # noqa: E402

HEAD = "fbac22e5949362c03eddb688698def4e2d271b32"          # registration/rgp at the launch
TREE = "d278d1eeb740ccbcd37b2827452d9dd5b3973e7c"          # its package tree: main at 398b62be with route_group
STAGED = {"rgp_run.sh": "rgp", "staged.sha256": "rgp", "rgp_box.py": "rgp", "rgp_reduce.py": "rgp", "mechanism_cpu.py": "rgp",
          "rpx_box.py": "rpx", "p140_box.py": "p140", "host_facts.py": "common"}
OURS = {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sums(path):
    return {n: d for d, n in (ln.split("  ", 1) for ln in path.read_text().splitlines() if ln and ln[0] != "#")}


def check_receipt(d, out):
    """One run directory, whatever it read."""
    sums, store = _sums(d / "SHA256SUMS"), _sums(d / "STORE-ONLY.sha256")
    here = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()} - OURS
    assert not here & store.keys() and here | store.keys() == sums.keys()
    assert all(_sha(d / n) == sums[n] for n in here) and all(sums[n] == h for n, h in store.items())
    assert "data.json" not in here and "data.json" in store                       # the data slice is never committed
    for n, folder in STAGED.items():
        assert sums[n] == _sha(REPO / "bench" / folder / n), n                     # the box's copies are this tree's kit
    for n in here:
        data = (d / n).read_bytes()
        assert not re.search(rb"\r|GPU-[0-9a-f]{8}-|/(?:home|Users)/", data), n
    assert reducer.main(["--dir", str(d), "--out", str(out)]) == 0
    assert out.read_bytes() == (d / "verdict.json").read_bytes()
    reg = json.loads((d / "registration.json").read_text())
    assert (reg["commit"], reg["package_tree"], reg["ref"], reg["path"], reg["blob_sha256"]) == (
        HEAD, TREE, "refs/heads/registration/rgp", "bench/rgp/RGP-PREREG.md", _sha(RGP / "RGP-PREREG.md"))
    if (d / "reading.json").exists():
        ver = json.loads((d / "reading.json").read_text())["versions"]
        assert ver["e4b_commit"] == ver["e4b_sha_env"] == HEAD


def test_every_committed_receipt_holds(tmp_path):
    for d in page.boxes():
        check_receipt(d, tmp_path / f"{d.name}.json")


def test_the_page_is_what_the_receipts_give(capsys):
    assert page.main(["--check"]) == 0, "run: python bench/rgp/rgp_page.py"
    text = (RGP / "RESULTS-rgp.md").read_text()
    assert (page.NOT_RUN in text) == (not page.boxes())


def test_the_prose_types_no_measurement_and_no_claim_row_lands():
    text = (RGP / "RESULTS-rgp.md").read_text()
    prose = text.split(page.BEGIN)[0] + text.split(page.END)[1]
    assert re.findall(r"\S*(?:\d+\.\d|\d,\d{3})\S*", prose) == ["$1.08"]              # the lane's spend is in no committed receipt
    assert "bench/rgp/" not in (REPO / "docs" / "claims.json").read_text()          # no box's ``claim`` is S_D


def test_what_the_page_says_it_means_is_in_the_verdict():
    """The sentences under "What it means", as conditions on the box's numbers."""
    v = page.verdict(RGP / "receipts" / "rgp-5090-1")
    m, syncs, c, b = v["medians_s"], v["P5"]["syncs"], v["P4"]["decisions"]["C_1"], v["P4"]["decisions"]["B_1"]
    assert [d.name for d in page.boxes()] == ["rgp-5090-1"] and v["P1"]["verdict"] == "HELD" and v["claim"] is None
    assert syncs["Ron"] == syncs["4on"] < syncs["1on"] < syncs["1off"]
    for d in "ab":
        assert m[f"1on_{d}"] / m[f"4on_{d}"] >= reducer.S_LICENSED
        assert m[f"1on_{d}"] / m[f"Ron_{d}"] < reducer.S_FALSIFIED and m[f"1off_{d}"] / m[f"1on_{d}"] < reducer.S_FALSIFIED
    assert v["P4"]["C_step0_losses_equal"] and v["P4"]["C_step0_rows_moved"] == c[0] == 0 and min(c[1:]) > 0 and min(b) > 0
    assert v["P6"]["delta_mib"] == 0


def _box(root, name="rgp-5090-1", change=lambda r: None, reading=True):
    """A made-up receipt: the reducer's own healthy record, changed, with the files a run leaves."""
    d = root / name
    d.mkdir(parents=True)
    rec = reducer.fake()
    rec["versions"].update(e4b_commit=HEAD, e4b_sha_env=HEAD)
    change(rec)
    if reading:
        (d / "reading.json").write_text(json.dumps(rec))
    (d / "summary.txt").write_text("CPU_LOOP python=311 mops=16.18 (recorded)\n")
    reducer.main(["--dir", str(d), "--out", str(d / "verdict.json")])
    (d / "registration.json").write_text(json.dumps({"commit": HEAD, "package_tree": TREE, "ref": "refs/heads/registration/rgp",
                                                     "path": "bench/rgp/RGP-PREREG.md", "blob_sha256": _sha(RGP / "RGP-PREREG.md")}))
    store = {n: _sha(REPO / "bench" / f / n) for n, f in STAGED.items()} | {"data.json": "0" * 64}
    (d / "STORE-ONLY.sha256").write_text("".join(f"{h}  {n}\n" for n, h in store.items()))
    _reseal(d)
    return d


def _reseal(d):
    here = {p.name: _sha(p) for p in d.iterdir() if p.name not in OURS}
    (d / "SHA256SUMS").write_text("".join(f"{h}  {n}\n" for n, h in (here | _sums(d / "STORE-ONLY.sha256")).items()))


def _edit(name, a, b, seal=True):
    def go(d):
        text = (d / name).read_text()
        assert a in text
        (d / name).write_text(text.replace(a, b, 1))
        if seal:
            _reseal(d)
    return go


def _rewrite(d, change):
    rec = json.loads((d / "reading.json").read_text())
    change(rec)
    (d / "reading.json").write_text(json.dumps(rec))


BROKEN = {
    "a file changed after the run": _edit("summary.txt", "16.18", "29.96", seal=False),
    "a verdict typed by hand": _edit("verdict.json", '"HELD"', '"FALSIFIED"'),
    "a record edited after its verdict": lambda d: (_rewrite(d, _inexact), _reseal(d)),
    "another commit": _edit("registration.json", HEAD, "0" * 40),
    "another package tree": _edit("registration.json", TREE, "0" * 40),
    "a home path": _edit("summary.txt", "CPU_LOOP", "/home/x CPU_LOOP"),
    "a file nobody lists": lambda d: (d / "extra.txt").write_text("x"),
    "a listed file gone": lambda d: (d / "summary.txt").unlink(),
    "another kit": _edit("STORE-ONLY.sha256", _sha(RGP / "rgp_box.py"), "0" * 64),
    "the data slice committed": lambda d: ((d / "data.json").write_text("[]"), _edit("STORE-ONLY.sha256", "0" * 64 + "  data.json\n", "")(d)),
}


def test_a_healthy_receipt_passes(tmp_path):
    check_receipt(_box(tmp_path), tmp_path / "v.json")
    check_receipt(_box(tmp_path, "rgp-5090-2", reading=False), tmp_path / "v2.json")          # VOID, and still checkable


@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_receipt_fails(tmp_path, name):
    d = _box(tmp_path)
    BROKEN[name](d)
    with pytest.raises((AssertionError, FileNotFoundError)):
        check_receipt(d, tmp_path / "v.json")


def _wall(arm, f):
    return lambda r: [p.__setitem__("wall_s", p["wall_s"] * f) for s in r["speed"]["steps"] for p in s["presentations"] if p["arm"] == arm]


def _inexact(r):
    r["probe"]["arms"]["D_1"]["steps"][2]["grad_sha"] = "0" * 64


def _no_reference(r):
    r["probe"]["arms"]["A_2"]["steps"][2]["grad_sha"] = "0" * 64


def _slow_draw(r):
    for s in r["speed"]["steps"]:
        for p in s["presentations"]:
            if (p["arm"], p["draw"]) == ("Ron", "b"):
                p["wall_s"] *= 1.015


def _void(r):
    r["n_fast"] = 47


NO = "**No speed is claimed.**"
UNPROVEN = "the speed of an unproven step and licenses nothing"


@pytest.mark.parametrize("changes,has,lacks", [
    ((lambda r: None,), ["**Claim, from `rgp-5090-1`: S_D = 1.0833**", "| **P1** identity | HELD |", "read 16.18"], [NO, UNPROVEN]),
    ((_slow_draw,), ["S_D = 1.0673**, the smaller of two draws (1.0833 / 1.0673)"], [NO]),
    ((_inexact,), [NO, UNPROVEN, "| **P1** identity | FALSIFIED |", "['D_1'] differ from A_1"], ["**Claim"]),
    ((_no_reference,), [NO, UNPROVEN, "| **P1** identity | UNTESTED |"], ["**Claim", "P1** identity | HELD"]),
    ((_wall("Ron", 1.07),), [NO, "| INCONCLUSIVE |", "too small to call on this host"], ["**Claim", UNPROVEN]),
    ((_wall("Ron", 1.09),), [NO, "| FALSIFIED |", "No useful gain on this host: S_D = 0.9939 / 0.9939.** Its single-thread loop read 16.18"], ["**Claim", UNPROVEN]),
    ((_void,), [NO, "VOID | no box |", "Void because: n_fast is 47"], ["**Claim", "| HELD |", "1.0833"]),
    ((_void, lambda r: None), ["**Claim, from `rgp-5090-2`"], [NO]),                          # a VOID box, then its spare
    ((_no_reference, _wall("Ron", 1.07)), [NO, UNPROVEN, "P2: `rgp-5090-1` LICENSED, `rgp-5090-2` INCONCLUSIVE"], ["**Claim"]),
    ((_no_reference, lambda r: None), ["**Claim, from `rgp-5090-2`"], [NO]),                   # both from the second box
    ((_inexact, lambda r: None), [NO, "P1: `rgp-5090-1` FALSIFIED, `rgp-5090-2` HELD"], ["**Claim"]),
])
def test_what_the_page_would_say(tmp_path, changes, has, lacks):
    dirs = [_box(tmp_path, f"rgp-5090-{i + 1}", c) for i, c in enumerate(changes)]
    text = page.render(dirs)
    assert all(x in text for x in has), (has, text)
    assert not any(x in text for x in lacks), (lacks, text)


def test_each_step_has_its_own_number_of_decisions(tmp_path):
    """The page used to print the first step's number for all four: the verdict's ``of`` holds no other."""
    n, lengths = reducer.N_LAYERS, [1000, 400, 2000, 1500]

    def lengthen(r):
        for arm in r["probe"]["arms"].values():
            for step, k in zip(arm["steps"], lengths):
                step["routes"]["of"] = k * n
    text = page.render([_box(tmp_path, change=lengthen)])
    assert "| all decisions | " + " | ".join(f"{k * n:,}" for k in lengths) + " |\n| `B_1` | 40 (5) | 90 (5) | 200 (5) | 400 (5) |" in text
    for d in page.boxes():
        arms = json.loads((d / "reading.json").read_text())["probe"]["arms"].values()
        totals = {tuple(s["routes"]["of"] for s in a["steps"]) for a in arms}
        assert len(totals) == 1 and "| all decisions | " + " | ".join(f"{x:,}" for x in totals.pop()) + " |" in page.box_section(d)


def test_a_typed_number_does_not_survive(tmp_path, monkeypatch):
    shutil.copy(RGP / "RESULTS-rgp.md", tmp_path)
    monkeypatch.setattr(page, "HERE", tmp_path)
    monkeypatch.setattr(page, "render", lambda dirs=None, real=page.render: real([_box(tmp_path / "r")] if not (tmp_path / "r").exists()
                                                                              else [tmp_path / "r" / "rgp-5090-1"]))
    assert page.main(["--check"]) == 1 and page.main([]) == 0 and page.main(["--check"]) == 0
    text = (tmp_path / "RESULTS-rgp.md").read_text()
    assert "1.0833" in text and page.NOT_RUN not in text and "## What this lane cannot show" in text
    (tmp_path / "RESULTS-rgp.md").write_text(text.replace("1.0833", "1.0933", 1))
    assert page.main(["--check"]) == 1


def test_every_verdict_has_its_licence_row():
    for p, vs in {"P1": "HELD FALSIFIED", "P2": "LICENSED FALSIFIED INCONCLUSIVE", "P3": "REPORTED", "P5": "HELD FALSIFIED", "P6": "HELD FALSIFIED",
                  "P4": "NOTHING_TO_ATTRIBUTE FORWARD_PRODUCT_TOO ROUTER_AND_ADAPTERS ROUTER_ONLY"}.items():
        for v in [*vs.split(), "UNTESTED", "VOID"]:
            assert page.licence()[page.row_of(p, v)][0], (p, v)
            assert v in page.READ or v in ("UNTESTED", "VOID")
