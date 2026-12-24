# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""OFP's published reading recomputes from its receipts (bench/ofp/receipts/ofp-5090-1).

The margins are worked out here from the raw peaks and the page's own estimates, not through the reducer, so the page, the
verdict file and the records are three witnesses. Nothing here reads the live package: the lane is about one installed tree.
"""
import hashlib
import json
import re
import statistics as st
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.ofp import ofp_reduce as R

OFP = Path(R.__file__).parent
BOX = OFP / "receipts" / "ofp-5090-1"
PAGE = (OFP / "RESULTS-ofp.md").read_text(encoding="utf-8")
FLAT = " ".join(PAGE.split())
LOOPS = {"stock_full": "stock", "lm1": "layer-major, `moe_group` 1", "lm4": "layer-major, `moe_group` 4"}
LENGTHS = (512, 1024, 2048, 4096)
CELLS = [(a, t) for a in LOOPS for t in LENGTHS]


def load(name):
    return json.loads((BOX / name).read_text(encoding="utf-8"))


def section(title):
    return PAGE.split(f"{title}\n", 1)[1].split("\n#", 1)[0]


def rows(title):
    """The table under a heading as lists of cells, the header and its rule left out."""
    table = [[c.strip() for c in x.strip("|").split("|")] for x in section(title).splitlines() if x.startswith("|")]
    return table[2:]


def peaks():
    cells = {(c["arm"], c["tokens"]): c for c in load("peak.json")["cells"]}
    assert sorted(cells) == sorted(CELLS)
    return cells


def estimates(arm, tokens, table):
    shipped, terms, group = table[tokens]
    return {"stock_full": (shipped,) * 3, "lm1": (shipped, terms, terms), "lm4": (shipped, terms, group)}[arm]


def margins(table):
    cells = peaks()
    return {c: [e - cells[c]["measured"]["peak_requested"] for e in estimates(*c, table)] for c in CELLS}


def gb(x):
    return f"{x / 1e9:+.3f}"


def test_the_digests_are_the_files():
    def read(name):
        return dict(reversed(x.split("  ")) for x in (BOX / name).read_text().splitlines())
    sums, store = read("SHA256SUMS"), read("STORE-ONLY.sha256")
    here = {p.relative_to(BOX).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in BOX.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS", "STORE-ONLY.sha256"):
        here.pop(name)
    assert not here.keys() & store.keys() and sums == {**here, **store}
    assert store["data.json"] == load("peak.json")["data_sha256"] == load("sustain.json")["data_sha256"]
    readme = " ".join((BOX / "README.md").read_text(encoding="utf-8").split())
    assert f"all {len(sums)} files. The {len(store)} in" in readme and here["verdict.json"] in readme


def test_the_box_ran_the_registered_commit():
    told, runner = load("registration.json"), (OFP / "ofp_run.sh").read_text()
    assert told["path"] == "bench/ofp/OFP-PREREG.md" and told["ref"] == "refs/heads/registration/ofp"
    assert hashlib.sha256((OFP / "OFP-PREREG.md").read_bytes()).hexdigest() == told["blob_sha256"]        # as the box read it
    assert f"PKG_TREE={told['package_tree']}" in runner and told["package_tree"] in PAGE
    for name in ("peak.json", "sustain.json"):
        seen = load(name)["versions"]
        assert seen["e4b_sha"] == told["commit"] and seen["gpu"] == "NVIDIA GeForce RTX 5090" and seen["cc"] == [12, 0]
        assert (seen["experts4bit-qlora"], seen["grouped-nf4-gemm"]) == ("0.60.0", "0.52.0")
        assert f"installed experts4bit-qlora 0.60.0 at `{told['commit'][:8]}`" in FLAT and "and grouped-nf4-gemm 0.52.0." in FLAT
    assert "177 passed" in (BOX / "logs/premise.log").read_text() and "skipped" not in (BOX / "logs/premise.log").read_text()


def test_the_verdict_recomputes_byte_for_byte(tmp_path, capsys):
    for name in ("peak.json", "sustain.json"):
        (tmp_path / name).write_bytes((BOX / name).read_bytes())
    assert R.main([str(tmp_path)]) == 0
    assert (tmp_path / "verdict.json").read_text() == (BOX / "verdict.json").read_text()
    assert capsys.readouterr().out.strip() == (BOX / "summary.txt").read_text().splitlines()[-1]


def test_the_margins_follow_from_the_raw_peaks():
    """Without the reducer: the box recorded the registered estimates, and estimate minus requested peak is the published margin."""
    q2 = load("verdict.json")["q2"]
    for suffix, table in (("", R.FROZEN), ("_2319", R.FROZEN_2319)):
        got = margins(table)
        for i, name in enumerate(R.MAIN):
            want = {f"{a}@{t}": got[a, t][i] for a, t in CELLS}
            assert q2[name + suffix]["margin_bytes"] == want
            assert sorted(q2[name + suffix]["short"]) == sorted(k for k, v in want.items() if v < 0)
    for c, cell in peaks().items():
        assert tuple(cell["estimate"][n] for n in R.MAIN) == estimates(*c, R.FROZEN) and cell["binding"] is None


def test_the_page_gives_the_twelve_cells():
    got, cells = margins(R.FROZEN), peaks()
    table = rows("## The estimate against the measured peak")
    assert len(table) == 12
    for (arm, tokens), line in zip(CELLS, table):
        peak = cells[arm, tokens]["measured"]["peak_requested"]
        assert line[:3] == [LOOPS[arm], f"{tokens:,}", f"{peak / 1e9:.3f}"]
        for cell, m in zip(line[3:6], got[arm, tokens]):
            assert cell == (f"**{gb(m)}**" if m < 0 else gb(m)), (arm, tokens)
        assert line[6] == f"{100 * got[arm, tokens][2] / peak:.1f}%"


def test_the_page_gives_every_margin_that_2319_changes():
    now, then, listed = margins(R.FROZEN), margins(R.FROZEN_2319), rows("### With the price of #2319")
    changed = [c for c in CELLS if now[c] != then[c]]
    assert [x[:2] for x in listed] == [[LOOPS[a], f"{t:,}"] for a, t in changed]
    assert [x[2:] for x in listed] == [[gb(m) for m in then[c]] for c in changed]


def test_the_page_states_the_verdicts():
    v = load("verdict.json")
    short = {n: v["q2"][n]["short"] for n in R.ESTIMATES}
    verdicts = {n: v["q2"][n]["verdict"] for n in R.ESTIMATES}
    assert verdicts == {**(m := {"shipped": "SHORT", "terms": "SHORT", "group": "COVERS"}), **{f"{n}_2319": x for n, x in m.items()}}
    assert all(short[n] == short[n + "_2319"] for n in R.MAIN)
    title = PAGE.splitlines()[0]
    assert f"short on {len(short['shipped'])} of 8 layer-major cells (SHORT)" in title and title.endswith("(UNTESTED)")
    assert not [c for c in short["shipped"] if c.startswith("stock")] and len(short["terms"]) == 1 and "**`terms`: SHORT**, in one cell" in PAGE
    assert f"in {len(short['shipped'])} of the 12 registered cells" in FLAT
    worst = min(v["q2"]["shipped"]["margin_bytes"].items(), key=lambda x: x[1])
    assert worst[0] == "lm4@4096" and f"{-worst[1] / 1e9:.2f} GB short, at `moe_group` 4 and 4,096 tokens" in FLAT
    assert f"**The memory estimate: {verdicts['shipped']}.**" in PAGE and f"**`group`: {verdicts['group']}** all twelve" in PAGE
    assert f"**Step time over 480 steps: {v['q1_sustained']['verdict']}.**" in PAGE and f"**Memory is {v['q1_sustained']['memory']}:**" in PAGE
    assert f"is **{v['q1_sustained']['memory']}**." in FLAT and "is short in a `moe_group` 4 cell (P1) and covers every stock cell (P2); `group` covers (P3)" in FLAT
    assert f"only if that ratio is between {R.SELF[0]} and {R.SELF[1]}." in FLAT and "line for a slowdown is 1.05." in FLAT
    group = v["q2"]["group"]["margin_bytes"]
    assert min(group, key=group.get) == "stock_full@2048" and f"tightest margin is {min(group.values()) / 1e9:.2f} GB, on the stock loop at 2,048" in FLAT
    assert max(group, key=group.get) == "lm4@4096" and f"errs high by up to {max(group.values()) / 1e9:.2f} GB" in FLAT
    for arm, n in (("lm1", 1), ("lm4", 4)):
        over = [(group[f"{arm}@{t}"], 100 * group[f"{arm}@{t}"] / peaks()[arm, t]["measured"]["peak_requested"]) for t in LENGTHS]
        (low, _), (high, _) = min(over), max(over)
        share = sorted(x[1] for x in over)
        assert (f"by {low / 1e9:.2f} to {high / 1e9:.2f} GB at `moe_group` {n} ({share[0]:.1f}% to {share[-1]:.1f}%)") in FLAT
    big = peaks()["lm4", 4096]["measured"]
    assert f"asks for {R.FROZEN[4096][2] / 1e9:.2f} GB for a step that used {big['peak_requested'] / 1e9:.2f} GB" in FLAT
    assert f"reserved {big['peak_reserved'] / 1e9:.2f} GB in the largest cell, where the step requested {big['peak_requested'] / 1e9:.2f} GB" in FLAT
    assert big["peak_reserved"] == max(c["measured"]["peak_reserved"] for c in peaks().values())
    s = v["q1_sustained"]
    assert (s["verdict"], s["memory"], s["device_growth"], s["cycles"]) == ("UNTESTED", "FLAT", 0, 30)
    assert v["gate"] == {"P": "OK", "S": "OK"} and v["q3"]["warmup"]["verdict"] == v["q4"]["verdict"] == "UNTESTED"
    assert f"took {s['self_ratio']:.3f} times as long as the even ones" in FLAT and f"took {s['late_over_early']:.3f} of the early steps' time" in FLAT
    assert f"host memory grew by {s['host_growth']:,} bytes" in FLAT and not R.SELF[0] <= s["self_ratio"] <= R.SELF[1]


def test_the_page_describes_the_uneven_host():
    steps = load("sustain.json")["long"]
    assert [r["step"] for r in steps] == list(range(480)) and {r["arm"] for r in steps} == {"lm1"}
    usual = [st.median(r["wall_s"] for r in steps if r["pos"] == p) for p in range(16)]
    slow, runs = [r["wall_s"] / usual[r["pos"]] for r in steps], []
    for i in range(16, 480):                                       # after the first cycle
        if slow[i] >= 1.25:
            runs.append([i, i]) if not runs or i > runs[-1][1] + 1 else runs[-1].__setitem__(1, i)
    apart = [b[0] - a[0] for a, b in zip(runs, runs[1:])]
    assert len(runs) == 10 and {b - a + 1 for a, b in runs} == {4, 5} and "ten times after the first cycle, four or five steps in a row" in FLAT
    assert f"at most {max(slow[16:]):.2f} times" in FLAT and f"began {min(apart)} to {max(apart)} steps apart" in FLAT
    copies = [ms for r in steps[16:] for ms in r["mean_copy_ms"].values()]
    assert f"between {min(copies):.1f} and {max(copies):.1f} ms" in FLAT
    clocks = [r["gpu"]["sm_mhz"] for r in steps if r.get("gpu")]
    assert len(clocks) == 30 and set(clocks) == {1815.0} and "1,815 MHz at the end of every cycle" in FLAT


def test_the_page_compares_the_host_with_bix():
    steps = json.loads((OFP.parent / "bix/receipts/bix-5090-1/speed.json").read_text(encoding="utf-8"))["steps"][2:]      # 2 warm
    pairs = []
    for s in steps:
        assert sum(p["wall_s"] for p in s["presentations"]) < 60
        for arm in {p["arm"] for p in s["presentations"]}:
            a, b = (p["wall_s"] for p in s["presentations"] if p["arm"] == arm)
            pairs.append(max(a, b) / min(a, b))
    minutes = sum(p["wall_s"] for s in steps for p in s["presentations"]) / 60
    assert f"for {minutes:.0f} minutes on another host" in FLAT and f"in its {len(pairs)} pairs is {100 * (max(pairs) - 1):.1f}%" in FLAT
    wall = {(r["cycle"], r["pos"]): r["wall_s"] for r in load("sustain.json")["long"]}
    here = [max(a, b) / min(a, b) for c in range(1, 29, 2) for p in range(16) for a, b in [(wall[c, p], wall[c + 1, p])]]
    assert f"Here {sum(x > max(pairs) for x in here)} of {len(here)} repeats, one cycle apart, differ by more than that" in FLAT


def test_the_page_gives_the_time_split():
    where, table = load("sustain.json")["where"], rows("### Where a step's time goes (reported, no verdict)")
    want = []
    for shape, label in (("fixture", "short, 220 to 280 tokens"), ("packed", "packed, 4,096 tokens")):
        for arm, loop in (("stock_full", "stock"), ("lm1", "layer-major")):
            mine = [r for r in where if (r["shape"], r["arm"]) == (shape, arm)]
            timed, split = ([r for r in mine if r["kind"] == k] for k in ("timed", "profiled"))
            assert len(timed) == 4 and len(split) == 2 and all(r["binding"] is None for r in mine)
            assert f"{min(timed[0]['tokens'])} to {max(timed[0]['tokens'])}" in label or set(timed[0]["tokens"]) == {4096}
            want.append([label, loop, f"{st.median(r['wall_s'] for r in timed):.2f}"]
                        + [f"{st.median(r[k] for r in split):.2f}" for k in R.SPLIT] + [f"{timed[0]['staged_bytes'] / 1e9:.1f}"])
    assert table == want


def test_the_page_gives_the_single_step_times():
    cells = peaks()
    assert rows("## Seen, but not a reading") == [
        [f"{t:,}"] + [f"{cells[a, t]['measured']['wall_s']:.2f}" for a in ("lm1", "lm4")] for t in LENGTHS]


@pytest.mark.parametrize("text", [PAGE, (BOX / "README.md").read_text(encoding="utf-8")])
def test_nothing_is_left_open_in_the_text(text):
    assert not re.search(r"UNKNOWN|TODO|TBD|XXX", text)
