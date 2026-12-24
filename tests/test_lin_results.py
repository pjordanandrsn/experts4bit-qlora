# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane LIN's committed reading (bench/lin/RESULTS-lin.md): the verdict over the six study boxes, and each box's own,
re-derive from the committed receipts with the committed reducer, byte for byte; every receipt directory accounts for
every file; the staged kit copies are the launch commit's files; the study boxes ran the lane head on the fused path;
the reading is the one RESULTS states; and the two claim rows the registration grants land with its numbers."""
import contextlib
import hashlib
import importlib.util
import io
import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
LIN = REPO / "bench" / "lin"
R = LIN / "receipts"
HEAD = "075528334c9935ea9b22d648ce0d9a690c0af6ed"          # registration/lin at the launch: main 2d22a5ba merged in
TREE = "7d4379a916d31797d58f73e5c00b138d503358a3"          # its package tree (the feature's lora.py on main's 0.60.0)
PRE1_HEAD = "93b611c7b40a3ff0563c830ecb579c571ae44cec"     # lin-pre-1's launch commit (Amendments 1 and 2's kit)
VERDICT_SHA = "eab75bf73909c114ed5995c4a84f8743cf4e8cee7fd8418b39cfd9066208fb38"
STUDY = [f"lin-s{s}-{r}-h100nvl-1" for s in (0, 1, 2) for r in ("r24", "r816")]
RUNS = ["lin-pre-1", "lin-pre-2"] + STUDY
COUNTS = {"lin-pre-1": (32, 20), "lin-pre-2": (33, 20), **{b: (41, 18) for b in STUDY}}
STAGED = {"lin_measure.py": "bench/lin/lin_measure.py", "lin_reduce.py": "bench/lin/lin_reduce.py",
          "lin_run.sh": "bench/lin/lin_run.sh", "lin_plan.py": "bench/lin/lin_plan.py",
          "tc1_arm.py": "bench/tc1/tc1_arm.py", "tc1_reduce.py": "bench/tc1/tc1_reduce.py",
          "tc1_run.sh": "bench/tc1/tc1_run.sh", "tp4_alpaca.py": "bench/tp4/tp4_alpaca.py",
          "n9_datasets.py": "bench/h2h-20260906/tp2/n9_datasets.py"}
# bench/tc1's reducer and box script are shared, and TC1 amendment 84 changed both after this lane had been read. Its boxes' copies are held to
# the bytes they were launched with (4d58d3ee's, bench/common/README.md rule 6), never to the tree's later ones.
AT_LAUNCH = {"tc1_reduce.py": "81d4f25c117016a8f205f52718bc34fd249559b95c7724bd6ebc216d517259ea",
             "tc1_run.sh": "7f00c93dbc74953fa7ae105945705947efaa77ba782943d9f4f3c486f4de86ba"}
COST = {"lin-pre-1": "3.386", "lin-pre-2": "0.797", "lin-s0-r24-h100nvl-1": "4.581", "lin-s0-r816-h100nvl-1": "5.446",
        "lin-s1-r24-h100nvl-1": "5.555", "lin-s1-r816-h100nvl-1": "5.489", "lin-s2-r24-h100nvl-1": "5.547",
        "lin-s2-r816-h100nvl-1": "5.378"}
CLAIMS = ("e4b.train.lin.init-scale.qwen36.h100nvl.2026-12-20", "e4b.train.lin.init-heldout.qwen36.h100nvl.2026-12-20")


def _sums(path):
    out = {}
    for line in path.read_text().splitlines():
        if line and not line.startswith("#"):
            digest, name = line.split("  ", 1)
            out[name] = digest
    return out


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(path):
    return json.loads(path.read_text())


def _results():
    return (LIN / "RESULTS-lin.md").read_text()


def _reducer():
    spec = importlib.util.spec_from_file_location("lin_reduce_lin_results", LIN / "lin_reduce.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reduce(dirs, out):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        assert _reducer().main([*map(str, dirs), "--lane-head", HEAD, "--lane-tree", TREE, "--out", str(out)]) == 0
    return stdout.getvalue().splitlines()


@pytest.mark.parametrize("run", RUNS)
def test_every_file_is_accounted_for_and_the_committed_ones_are_the_stores(run):
    d = R / run
    sums, store_only = _sums(d / "SHA256SUMS"), _sums(d / "STORE-ONLY.sha256")
    committed = {p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file()}
    committed -= {"README.md", "SHA256SUMS", "STORE-ONLY.sha256"}
    assert (len(sums), len(store_only)) == COUNTS[run]
    assert not committed & store_only.keys()
    assert committed | store_only.keys() == sums.keys()
    for path in committed:
        assert _sha((d / path).read_bytes()) == sums[path], path
    for path, digest in store_only.items():
        assert sums[path] == digest, path
    for name in ["versions.txt", "ds_manifest.json", "TC1_RUN_NONCE"] + [n for n in STAGED if n in sums]:
        assert name in store_only, name
    assert ("registration.json" in store_only) == (run == "lin-pre-1")


@pytest.mark.parametrize("run", RUNS)
def test_no_committed_receipt_carries_a_carriage_return_a_gpu_uuid_or_a_home_path(run):
    for path in (R / run).rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            assert b"\r" not in data, path
            assert not re.search(rb"GPU-[0-9a-f]{8}-", data), path
            assert not re.search(rb"/(?:home|Users)/", data), path


@pytest.mark.parametrize("run", RUNS)
def test_the_staged_kit_copies_are_the_launch_commits_files(run):
    store_only = _sums(R / run / "STORE-ONLY.sha256")
    commit = PRE1_HEAD if run == "lin-pre-1" else HEAD
    try:
        blobs = {name: subprocess.run(["git", "-C", str(REPO), "show", f"{commit}:{path}"], capture_output=True,
                                      check=True).stdout for name, path in STAGED.items() if name in store_only}
    except subprocess.CalledProcessError:
        pytest.skip(f"{commit[:8]} is not in this checkout's history")
    assert blobs
    for name, data in blobs.items():
        assert _sha(data) == store_only[name], name


@pytest.mark.parametrize("run", ["lin-pre-2"] + STUDY)
def test_the_lane_heads_staged_kit_is_the_kit_this_tree_carries(run):
    """No git history needed: the store's sha256 of each staged copy equals this tree's file."""
    store_only = _sums(R / run / "STORE-ONLY.sha256")
    staged = [name for name in STAGED if name in store_only]
    assert len(staged) == (9 if run == "lin-pre-2" else 8)
    for name in staged:
        assert (AT_LAUNCH.get(name) or _sha((REPO / STAGED[name]).read_bytes())) == store_only[name], name


def test_the_reading_re_derives_byte_for_byte(tmp_path):
    out = tmp_path / "lin_verdict.json"
    lines = _reduce([R / b for b in STUDY], out)
    assert _sha(out.read_bytes()) == VERDICT_SHA == _sha((R / "lin_verdict.json").read_bytes())
    assert len(lines) == 1 and lines[0].startswith("LIN_VERDICT ")


@pytest.mark.parametrize("run", STUDY)
def test_each_box_own_verdict_re_derives_byte_for_byte(run, tmp_path):
    out = tmp_path / "lin_verdict.json"
    lines = _reduce([R / run], out)
    assert out.read_bytes() == (R / run / "lin_verdict.json").read_bytes()
    logged = [ln for ln in (R / run / "logs" / "reduce.log").read_text().splitlines() if ln.startswith("LIN_VERDICT ")]
    assert lines == logged


@pytest.mark.parametrize("run", ["lin-pre-2"] + STUDY)
def test_the_box_ran_the_lane_head_on_the_fused_path(run):
    reg = _json(R / run / "registration.json")
    assert (reg["commit"], reg["package_tree"], reg["state"]) == (HEAD, TREE, "pushed")
    assert reg["ref"] == "refs/heads/registration/lin" and reg["path"] == "bench/lin/LIN-PREREG.md"
    assert reg["blob_sha256"] == _sha((LIN / "LIN-PREREG.md").read_bytes())
    launch = _json(R / run / "launch.json")
    assert (launch["lane_head"], launch["package_tree"], launch["main_merged"]) == (HEAD, TREE, True)
    fused = launch["fused_path"]
    assert fused["fast_train"] is True and fused["layer_major"] is False and fused["offload_experts"] is False
    assert fused["train_gemm_route"] == "grouped_mm"
    for rec in (R / run / "receipts").glob("*.json"):
        r = _json(rec)
        assert r["package"]["e4b_commit"] == HEAD and r["package"]["package_tree"] == TREE, rec.name
        path = r["path"]
        assert path["fast_train"] is True and path["fused"]["patched"] == 40 and path["fused"]["skipped"] == {}, rec.name
        assert path["backward_prefetch"]["engaged"] is False and path["backward_index_cache"]["engaged"] is False, rec.name


def test_the_first_preflight_ran_the_reference_loop_and_planned_stop():
    reg = _json(R / "lin-pre-1" / "launch.json")
    assert reg["lane_head"] == PRE1_HEAD and reg["package_tree"] != TREE
    rec = _json(R / "lin-pre-1" / "receipts" / "lin_pre_s0_r16_normal.json")
    assert rec["path"]["fast_train"] is False
    assert _json(R / "lin-pre-1" / "lin_plan.json")["outcome"] == "STOP"
    plan = _json(R / "lin-pre-2" / "lin_plan.json")
    assert plan["outcome"] == "SIX" and [b["run_id"] for b in plan["boxes"]] == STUDY


def _clip_shares():
    out = {}
    for rec in R.glob("lin-s*-h100nvl-1/receipts/*.json"):
        _, _seed, r, *draw = rec.stem.split("_")
        out.setdefault((int(r[1:]), "_".join(draw)), []).append(_json(rec)["summary"]["clip_share"])
    return out


def _pct(x, nd=2):
    return f"{x * 100:.{nd}f} %"


def test_the_summary_table_is_the_verdict():
    v = _json(R / "lin_verdict.json")
    rows = re.findall(r"^\| (P\d+u?) \| (STRICT|REPORTING) \| ([^|]+) \|", _results(), re.MULTILINE)
    assert [r[0] for r in rows] == ["P1", "P1u", "P2", "P2u", "P3", "P3u", "P4", "P5", "P6", "P7"]
    assert {p: kind for p, kind, _ in rows} == v["kinds"]
    assert {p: cell.strip().strip("*").split(",")[0].strip("*") for p, _, cell in rows} == v["verdicts"]
    assert v["verdicts"] == {"P1": "HELD", "P1u": "FALSIFIED", "P2": "UNTESTED", "P2u": "HELD", "P3": "UNTESTED",
                             "P3u": "REPORTED", "P4": "REPORTED", "P5": "FALSIFIED", "P6": "HELD", "P7": "REPORTED"}
    assert {s: sum(1 for r in v["runs"].values() if r["status"] == s) for s in ("OK", "VOID", "DIVERGED")} == {
        "OK": 36, "VOID": 0, "DIVERGED": 0}


def test_every_number_results_quotes_is_the_verdicts_in_its_phrase():
    v = _json(R / "lin_verdict.json")
    n = v["numbers"]
    text = " ".join(_results().split())
    p1 = max(abs(c["deviation"]) for c in n["P1"]["cells"])
    assert f"the largest deviation {p1 * 100:.3f} %" in text
    misses = sorted((c for c in n["P1u"]["cells"] if not c["ok"]), key=lambda c: c["deviation"])
    assert [f"{c['deviation'] * 100:+.2f}".replace("-", "−") for c in misses] == ["−8.30", "−5.32", "+5.10"]
    for c in misses:
        assert f"({c['deviation'] * 100:+.2f} %)".replace("-", "−") in text
    p2 = [c["ratio"] for c in n["P2"]["cells"]]
    assert f"the 24 REPORTING cells read {min(p2):.4f} to {max(p2):.4f}" in text
    p2u = [c["ratio"] for c in n["P2u"]["cells"]]
    assert f"24 of 24 in [0.90, 1.10] ({min(p2u):.4f} to {max(p2u):.4f})" in text
    p3 = max(abs(c["deviation"]) for c in n["P3"]["cells"])
    assert f"the 24 REPORTING cells sit within {p3 * 100:.2f} % of" in text
    assert f"‖ΔW‖_F's ratio sits within {p3 * 100:.2f} % of the scale" in text
    p3u = max(abs(c["deviation"]) for c in n["P3u"]["cells"])
    assert f"24 of 24 within {p3u * 100:.3f} % (bar 25 %)" in text
    assert n["P2"]["graded_cells"] == 0 and n["P3"]["graded_cells"] == 0
    k = {r: [max(c["k_normal"], c["k_fanin_normal"]) / min(c["k_normal"], c["k_fanin_normal"]) - 1
             for c in n["P2"]["cells"] if c["rank"] == r] for r in (2, 4, 8, 16)}
    hi = [x for r in (4, 8, 16) for x in k[r]]
    assert f"differ by {min(hi) * 100:.1f} % to {max(hi) * 100:.1f} % at r ≥ 4" in text
    assert f"by {min(k[2]) * 100:.1f} % to {max(k[2]) * 100:.0f} % at r = 2" in text
    assert f"(they differ by {min(hi + k[2]) * 100:.1f} % to {max(hi + k[2]) * 100:.0f} %)" in text
    p6 = n["P6"]["cells"]
    assert len(p6) == 12 and all(c["ok"] for c in p6)
    mem, tim = max(c["memory_spread"] for c in p6), max(c["time_spread"] for c in p6)
    assert f"peak memory within {_pct(mem)} (bar 0.5 %), median step within {_pct(tim)} (bar 3 %)" in text
    assert f"peak allocated memory agrees within {_pct(mem)} and their median step time within {_pct(tim)}" in text
    peaks = {}
    for c in p6:
        peaks.setdefault(c["rank"], []).extend(c["peak_alloc_bytes"].values())
    lo = min(x for xs in peaks.values() for x in xs) / 2 ** 30
    hi_mem = max(x for xs in peaks.values() for x in xs) / 2 ** 30
    assert min(peaks[2]) / 2 ** 30 == lo and max(peaks[16]) / 2 ** 30 == hi_mem
    assert f"Peak memory runs from {lo:.1f} GiB at r = 2 to {hi_mem:.1f} GiB at r = 16" in text
    steps = [x for c in p6 for x in c["median_step_s"].values()]
    assert f"The median step runs from {min(steps):.2f} s to {max(steps):.2f} s" in text
    p4 = n["P4"]["mean_share"]
    assert (f"at r = 2 `normal` clips {p4['normal'] * 100:.1f} % of steps, `fanin_uniform` {p4['fanin_uniform'] * 100:.1f} %, "
            f"`fanin_normal` {p4['fanin_normal'] * 100:.1f} %") in text
    p5 = n["P5"]
    assert p5["first_half"] is False and p5["second_half"] is True and p5["data_equal"] is True
    for r in (2, 4, 8, 16):
        fn, fu = p5["cells"][f"r{r} fanin_normal"], p5["cells"][f"r{r} fanin_uniform"]
        assert fn["reading"] == fu["reading"] and fn["reading"] in ("DIFFERENT", "NO DIFFERENCE DETECTED")
        row = (f"| {r} | {fn['delta']:+.4f} | {fu['delta']:+.4f} | {fn['bar']:.4f} / {fu['bar']:.4f} | ").replace("-", "−")
        assert row in _results(), r
        tail = _results().split(row, 1)[1].split("|", 1)[0].strip()
        assert tail.startswith(fn["reading"]), r
        if fn["reading"] == "DIFFERENT":
            assert ("better" in tail) == (fn["delta"] < 0) and ("worse" in tail) == (fn["delta"] > 0), r
    for usd, phrase in (("32.00", "They cost USD 32.00 of the owner's 54 USD"), ("36.18", "USD 36.18")):
        assert phrase in text, usd
    for run, usd in COST.items():
        assert usd in text, run
    assert HEAD in text and TREE in text


def test_the_r2_per_seed_sentence_is_the_verdicts():
    cells = _json(R / "lin_verdict.json")["numbers"]["P5"]["cells"]
    fn, fu = cells["r2 fanin_normal"], cells["r2 fanin_uniform"]
    assert fn["normal"] == fu["normal"]

    def three(xs):
        return f"{xs[0]:.3f}, {xs[1]:.3f} and {xs[2]:.3f}"
    want = (f"Per seed, the step-200 held-out losses at r = 2 are {three(fn['normal'])} under `normal`, against "
            f"{three(fn['fanin'])} (`fanin_normal`) and {three(fu['fanin'])} (`fanin_uniform`).")
    assert want in " ".join(_results().split())


def test_the_p4_table_is_the_receipts_clip_shares():
    shares = _clip_shares()
    text = _results()
    for r in (2, 4, 8, 16):
        means = [sum(shares[(r, d)]) / 3 for d in ("normal", "fanin_uniform", "fanin_normal")]
        assert all(len(shares[(r, d)]) == 3 for d in ("normal", "fanin_uniform", "fanin_normal"))
        assert f"| {r} | " + " | ".join(f"{m:.3f}" for m in means) + " |" in text, r
    p4 = _json(R / "lin_verdict.json")["numbers"]["P4"]["mean_share"]
    for d in p4:
        assert abs(sum(shares[(2, d)]) / 3 - p4[d]) < 1e-12, d


def test_the_preclip_norm_ratio_sentence_is_the_receipts():
    ratios = []
    for s in (0, 1, 2):
        norm = {d: _json(R / f"lin-s{s}-r24-h100nvl-1" / "receipts" / f"lin_s{s}_r2_{d}.json")["clip"]["1"]["norm"]
                for d in ("normal", "fanin_uniform", "fanin_normal")}
        ratios += [norm["normal"] / norm["fanin_uniform"], norm["normal"] / norm["fanin_normal"]]
    assert f"pre-clip gradient norm is {min(ratios):.1f} to {max(ratios):.1f} times" in " ".join(_results().split())


def test_the_p7_table_and_its_one_over_c_sentence_are_the_verdicts():
    cells = _json(R / "lin_verdict.json")["numbers"]["P7"]["cells"]
    text = _results()
    for r in (2, 4, 8, 16):
        row = f"| {r} | " + " | ".join(
            f"{cells[f'r{r} gate_up {d}']['of_means']:.1f}, {cells[f'r{r} down {d}']['of_means']:.1f}"
            for d in ("fanin_normal", "fanin_uniform")) + " |"
        assert row in text, r
    d_in = {"gate_up": 2048, "down": 512}
    over = {k: c["of_means"] / ((3 * d_in[k.split()[1]]) ** 0.5 / int(k.split()[0][1:])) for k, c in cells.items()}
    assert all(x > 1 for x in over.values())
    top, low = max(over, key=over.get), min(over, key=over.get)
    assert top == "r2 gate_up fanin_normal" and low == "r16 down fanin_uniform"
    flat = " ".join(text.split())
    assert f"{over[top]:.1f} times 1/c at r = 2 gate/up (`fanin_normal`), falling to {over[low]:.1f} times at r = 16 down" in flat


def test_the_curves_table_is_the_verdicts_reported_evaluations():
    e = _json(R / "lin_verdict.json")["reported"]["eval"]
    text = _results()
    for r in (2, 4, 8, 16):
        for d in ("normal", "fanin_uniform", "fanin_normal"):
            means = [sum(e[f"lin_s{s}_r{r}_{d}"]["at"][step] for s in (0, 1, 2)) / 3 for step in ("0", "50", "100", "150", "200")]
            assert f"| {r} | `{d}` | " + " | ".join(f"{m:.3f}" for m in means) + " |" in text, (r, d)
    steps = ("0", "50", "100", "150", "200")
    for run, v in e.items():
        at = [v["at"][s] for s in steps]
        assert min(range(5), key=lambda i: at[i]) == 1, run
        assert all(at[i] < at[i + 1] for i in range(1, 4)), run
    base = {round(v["at"]["0"], 12) for v in e.values()}
    assert len(base) == 1
    flat = " ".join(text.split())
    assert f"At step 0 all 36 runs read the same held-out loss ({next(iter(base)):.4f})" in flat
    above = [k for k, v in e.items() if v["at"]["200"] > v["at"]["0"]]
    assert f"At step 200, {len(above)} of the 36 runs sit above the untrained step-0 held-out loss" in flat
    assert not [k for k in e if ("_r8_" in k or "_r16_" in k or k.endswith("_r2_normal")) and k not in above]


def test_the_two_claim_rows_land_with_the_readings_numbers():
    claims = {c["id"]: c for c in _json(REPO / "docs" / "claims.json")["claims"]}
    scale, heldout = (claims[i] for i in CLAIMS)
    for row in (scale, heldout):
        assert row["status"] == "measured" and row["measured_on"] == "2026-12-20"
        assert row["evidence"][0].startswith("bench/lin/RESULTS-lin.md")
        assert "bench/lin/receipts/lin_verdict.json" in row["evidence"]
        assert "licensed" not in (row["claim"] + row["notes"]).replace("not licensed", "")
        assert "four rented hosts" in row["hardware"] and "experts4bit_qlora.train.main()" in row["conditions"]
    v = _json(R / "lin_verdict.json")["numbers"]
    assert scale["value"] == round(max(abs(c["deviation"]) for c in v["P1"]["cells"]) * 100, 4)
    assert "P1 HELD" in scale["claim"] and "P1u FALSIFIED" in scale["claim"] and "UNTESTED" in scale["claim"]
    assert heldout["value"] == round(v["P5"]["cells"]["r2 fanin_normal"]["delta"], 4) and "FALSIFIED" in heldout["claim"]
