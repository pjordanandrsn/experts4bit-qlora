# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""MCR's published reading recomputes from its receipts (bench/mcr/receipts/mcr-5090-1, mcr-5090-2 and mcr-5090-3)."""

import gzip
import hashlib
import json
import math
import re
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.mcr import mcr_data as D
from bench.mcr import mcr_reduce as R
from bench.sapi import sapi_run

MCR = Path(R.__file__).parent
FIRST, SECOND, THIRD = (MCR / "receipts" / name for name in ("mcr-5090-1", "mcr-5090-2", "mcr-5090-3"))
RAN = {FIRST: ("MCR-PREREG.md", "registration/mcr", "bf0b3c543f09b5f6fb738c08a47cffeb841d8b20", "2027-01-01T08:52:22Z"),
       SECOND: ("MCR-PREREG-AMENDMENT-1.md", "registration/mcr-a1", "768c06b1295fbbcf93c5586c9f4840a2cb4abe59", "2027-01-01T14:50:53Z"),
       THIRD: ("MCR-PREREG-AMENDMENT-2.md", "registration/mcr-a2", "4b2845d46fab274f0f4004d27bf7faf4049fe4d6", "2027-01-01T19:53:47Z")}
PLAN = {"MCR-PREREG.md": "a7746403f4efac307d9276b0490183f5fdf64627b7f0b4482d71540fb08d0b06",         # as registered
        "MCR-PREREG-AMENDMENT-1.md": "ef559d7ad83986083fc9cd8a6cc904a4928b815872e687856454f4b47a6502b4",
        "MCR-PREREG-AMENDMENT-2.md": "7872a68995c953d2b9c62ad305c1e1b7accd0c4e9d6b7bfbc5fc9310688685f7"}
FIRST_CAP, GIB = 1024, 2**30
CODE = D.READINGS["code"]                                    # the two tests of the third box, Amendment 2's reading
READS = {"GAP": "a loss", "NO_GAP": "nothing to recover", "UNCLEAR": "unclear"}
every = pytest.mark.parametrize("box", [FIRST, SECOND, THIRD], ids=lambda p: p.name)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def rows(box, name):
    return json.loads(gzip.decompress((box / "passes" / f"{name}.json.gz").read_bytes()))["rows"]


def unpacked(box, to):
    (to / "passes").mkdir()
    for p in [*box.glob("*.json"), *box.glob("passes/*.json.gz")]:
        name, data = p.relative_to(box).as_posix(), p.read_bytes()
        (to / name.removesuffix(".gz")).write_bytes(gzip.decompress(data) if name.endswith(".gz") else data)
    return to


def as_first_registered(monkeypatch):
    """The item list and the limit the first box ran, which Amendment 1 changed afterwards."""
    monkeypatch.setattr(R, "IDS", FIRST / "mcr_ids.registered.json")
    monkeypatch.setitem(D.CAPS, "math500", FIRST_CAP)


def left_to_right(xs):
    """``sum`` as the boxes' Python 3.11 did it. From 3.12 it also carries the rounding error, which moves last digits."""
    total = 0
    for x in xs:
        total += x
    return total


def part(page, heading):
    """The one section of the page whose heading starts with ``heading``."""
    found = [x for x in re.split(r"(?m)^(?=## )", page) if x.startswith(heading)]
    assert len(found) == 1, heading
    return found[0]


def line(page, *parts):
    """The one table row that holds all of ``parts``, as its cells."""
    found = [x for x in page.splitlines() if x.startswith("|") and all(p in x for p in parts)]
    assert len(found) == 1, (parts, found)
    return [c.strip() for c in found[0].strip("|").split("|")]


def lost(first, cut):
    """The plan's paired loss, from the scores alone."""
    d = [x - y for x, y in zip(first, cut)]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    lower, upper = m - R.Z * se, m + R.Z * se
    state = "GAP" if m >= R.MARGIN and lower > R.SHOWN else "NO_GAP" if upper <= R.MARGIN else "UNCLEAR"
    return [f"{len(d):,}", f"{d.count(1)} / {d.count(-1)}", f"{100 * m:+.1f} ({100 * se:.1f}; {100 * lower:+.1f} to {100 * upper:+.1f})"], state


@every
def test_the_digests_are_the_files(box):
    read = lambda name: dict(reversed(x.split("  ")) for x in (box / name).read_text().splitlines())  # noqa: E731
    sums, store = read("SHA256SUMS"), read("STORE-ONLY.sha256")
    here = {p.relative_to(box).as_posix(): sha(p.read_bytes()) for p in box.rglob("*") if p.is_file()}
    for name in ("README.md", "SHA256SUMS", "STORE-ONLY.sha256"):
        here.pop(name)
    assert {"launch.json", "verdict.json", "registration.json", "snapshot_hashes_original.json"} <= here.keys() and sums == {**here, **store}
    assert {n.removesuffix(".gz") for n in here if n.startswith("passes/")} == {n for n in store if n.startswith("passes/")}
    assert {n for n in store if not n.startswith("passes/")} == {"registration.launcher.json"}         # the launcher's own three fields


@every
def test_each_box_ran_the_commit_registered_for_it(box):
    launch, told = (json.loads((box / n).read_text()) for n in ("launch.json", "registration.json"))
    path, ref, commit, when = RAN[box]
    assert told == {"schema": "registration-state/1", "repo": "experts4bit-qlora", "state": "pushed", "checked_at": when,
                    "path": f"bench/mcr/{path}", "blob_sha256": PLAN[path], "commit": commit, "ref": f"refs/heads/{ref}",
                    "package_tree": R.PINS["tree"]} and launch["head"] == commit          # scripts/check_premerge_receipts.py reads it
    assert launch["tree"] == R.PINS["tree"] and launch["package_sha256"] == R.PINS["package_sha256"] and launch["secrets"] == []
    items = {FIRST: FIRST / "mcr_ids.registered.json", SECOND: R.IDS, THIRD: R.IDS_OF["code"]}[box]
    assert launch["more_sha256"] == sha(items.read_bytes()) and launch.get("reading", "first") == ("code" if box == THIRD else "first")
    files = json.loads((box / "snapshot_hashes_original.json").read_text())
    assert files["config.json"] == R.ORIGINAL["config_sha256"] == launch["original"]["config_sha256"]
    assert files == json.loads((FIRST / "snapshot_hashes_original.json").read_text())                  # one model on every box


def test_the_plan_reads_as_it_was_registered():
    assert {name: sha((MCR / name).read_bytes()) for name in PLAN} == PLAN


@every
def test_the_verdict_recomputes_byte_for_byte(box, tmp_path, monkeypatch):
    if box == FIRST:
        as_first_registered(monkeypatch)
    monkeypatch.setattr(R.base, "sum", left_to_right, raising=False)
    monkeypatch.setattr(R, "sum", left_to_right, raising=False)
    out = unpacked(box, tmp_path)
    (out / "verdict.json").unlink()
    sapi_run.write(out / "verdict.json", R.reduce_dir(out))
    assert (out / "verdict.json").read_bytes() == (box / "verdict.json").read_bytes()


def test_the_first_box_reads_only_with_the_items_and_the_limit_it_ran(tmp_path, monkeypatch):
    out = unpacked(FIRST, tmp_path)
    assert R.reduce_dir(out)["verdict"] == "VOID"                                       # under the amended list and limit
    as_first_registered(monkeypatch)
    doc = R.reduce_dir(out)
    assert doc["verdict"] == "UNTESTED" and list(doc["arms"]) == ["orig256"] and not (FIRST / "arm-razor128.json").exists()
    assert doc["readable"]["capped"] > R.MAX_CAPPED and doc["readable"]["floor"] >= R.MIN_BASE and doc["readable"]["flips"] <= R.MAX_FLIPS


def test_the_page_states_what_the_second_box_read():
    whole, doc = (MCR / "RESULTS-mcr.md").read_text(), json.loads((SECOND / "verdict.json").read_text())
    page = part(whole, "## The second box")
    flat = " ".join(page.split())
    assert "not read" not in whole and "UNKNOWN" not in whole
    assert f"Its own verdict was {doc['verdict']}, which decides nothing" in flat
    ran = {(a, t): rows(SECOND, f"{a}-chat-{t}") for a in R.ARMS for t in R.ALL}
    ok = {k: [r["ok"] for r in v] for k, v in ran.items()}
    for a, label in (("orig256", "original (`orig256`)"), ("razor128", "(`razor128`)")):
        assert line(page, label)[2:] == [f"{sum(ok[a, t])} ({100 * sum(ok[a, t]) / len(ok[a, t]):.1f}%)" for t in D.TASKS]
    states, said = {}, {}
    for family, tasks in R.FAMILIES.items():
        cells, states[family] = lost(*([x for t in tasks for x in ok[a, t]] for a in R.ARMS))
        assert line(page, f"| **{family}**:")[1:] == [*cells, READS[states[family]]]
        said[family] = [cells[0], *(x.lstrip("+") for x in re.findall(r"[+-]\d+\.\d", cells[2]))]       # items, loss, lower, upper
    for t in D.TASKS:
        assert line(page, f"| `{t}` |")[1:] == [*lost(ok["orig256", t], ok["razor128", t])[0], "no vote"]
    (n, loss, _, upper), pair = said["math"], lost(ok["orig256", "mbpp"], ok["razor128", "mbpp"])[0][1].split(" / ")
    assert f"On math the cut loses {loss} points over {n} items, with an upper bound of {upper}, so that family reads as" in flat
    assert (f"On math the second box's reading stands: a loss of {loss} points with an upper bound of {upper}, under the 4 points"
            in " ".join(whole.split("\n## ")[0].split()))
    n, loss, lower, upper = said["code"]
    assert f"On code it loses {loss} points over {n} items, between bounds of {lower} and {upper}." in flat
    assert f"Most of it is MBPP: {pair[0]} items right in the original alone against {pair[1]} in the cut alone." in flat
    then = {(a, t): sum(R.earlier(a, t, [r["id"] for r in ran[a, t]])) for a in R.ARMS for t in R.CONTROL}
    for a in R.ARMS:
        assert f"`{a}` SQL {then[a, 'sql']} and {sum(ok[a, 'sql'])}, API calls {then[a, 'api']} and {sum(ok[a, 'api'])}" in flat
    matched = all(abs(then[k] - sum(ok[k])) <= R.CONTROL_SLACK for k in then)
    assert f"as NMOE did:** {'yes' if matched else 'no'}." in flat
    want = ("UNMATCHED" if not matched else "RECOVER" if "GAP" in states.values()
            else "NOTHING_TO_RECOVER" if set(states.values()) == {"NO_GAP"} else "UNCLEAR")
    assert doc["verdict"] == want
    share = lambda a, hit: ", ".join(f"{100 * sum(hit(r, t) for r in ran[a, t]) / len(ran[a, t]):.1f}%" for t in D.TASKS)  # noqa: E731
    capped, invalid = (lambda r, t: r["tokens"] == D.CAPS[t]), (lambda r, t: r["why"] != D.GOOD[t])
    assert "MBPP): " + "; ".join(f"`{a}` {share(a, capped)}" for a in R.ARMS) + "." in flat
    assert "(same order): " + "; ".join(f"`{a}` {share(a, invalid)}" for a in R.ARMS) + "." in flat
    math = [(x, y, t) for t in R.FAMILIES["math"] for x, y in zip(ran["orig256", t], ran["razor128", t])]
    alone = lambda i, j: [(p[j], p[2]) for p in math if p[i]["ok"] and not p[j]["ok"]]  # noqa: E731  the other arm's answers
    first, cut = alone(0, 1), alone(1, 0)
    assert (f"Of the {len(first)} math items that the original alone got right, {sum(capped(r, t) for r, t in first)} are answers of the cut "
            f"that ran into the limit, and of the {len(cut)} that the cut alone got right, {sum(capped(r, t) for r, t in cut)} are the "
            "original's.") in flat
    again = {t: rows(SECOND, f"repeat-chat-{t}") for t in D.TASKS}
    flips = sum(x["ok"] != y["ok"] for t in D.TASKS for x, y in zip(again[t], ran["orig256", t]))
    assert sum(map(len, again.values())) == 256 and f"{flips} of 256 repeated items changed score" in flat
    floor = min(sum(ok["orig256", t]) / len(ok["orig256", t]) for t in D.TASKS)
    most = max(sum(capped(r, t) for r in ran["orig256", t]) / len(ran["orig256", t]) for t in D.TASKS)
    assert f"comparison:** yes. Its lowest score on a new test is {100 * floor:.1f}%" in flat
    assert f"At most {100 * most:.1f}% of its answers to one test were cut off" in flat
    held = {a: json.loads((SECOND / f"arm-{a}.json").read_text()) for a in R.ARMS}
    for a in R.ARMS:
        assert f"{held[a]['expert_bytes'] / GIB:.2f} GiB with {R.EXPERTS[a]}" in flat and f"`{a}` {held[a]['peak'] / GIB:.2f} GiB" in flat


def test_the_page_states_what_the_third_box_read():
    whole, doc = (MCR / "RESULTS-mcr.md").read_text(), json.loads((THIRD / "verdict.json").read_text())
    page, top = part(whole, "## The third box"), " ".join(whole.split("\n## ")[0].split())
    flat = " ".join(page.split())
    assert whole.splitlines()[0].endswith(f"({doc['verdict']})") and f"**Verdict: {doc['verdict']}.**" in top and doc["reading"] == "code"
    ran = {(a, t): rows(THIRD, f"{a}-chat-{t}") for a in R.ARMS for t in R.CONTROL + CODE}
    ok = {k: [r["ok"] for r in v] for k, v in ran.items()}
    for a, label in (("orig256", "original (`orig256`)"), ("razor128", "(`razor128`)")):
        assert line(page, label)[2:] == [f"{sum(ok[a, t]):,} ({100 * sum(ok[a, t]) / len(ok[a, t]):.1f}%)" for t in CODE]
    figures = lambda cells: [cells[0], *(x.lstrip("+") for x in re.findall(r"[+-]\d+\.\d", cells[2]))]  # noqa: E731  items, loss, lower, upper
    cells, state = lost(*([x for t in CODE for x in ok[a, t]] for a in R.ARMS))
    assert line(page, "| **code**:")[1:] == [*cells, READS[state]] and doc["families"]["code"]["state"] == state
    n, loss, lower, upper = figures(cells)
    assert f"On {n} new code items the cut loses {loss} points, between bounds of {lower} and {upper}." in top
    each = {t: lost(ok["orig256", t], ok["razor128", t])[0] for t in CODE}
    for t in CODE:
        assert line(page, f"| `{t}` |")[1:] == [*each[t], "no vote"]
    alone = each["leetcode"][1].split(" / ")
    assert (f"Nearly all of it is LeetCode: {alone[0]} problems solved by the original alone against {alone[1]} by the cut alone, a loss of "
            f"{figures(each['leetcode'])[1]} points.") in top
    _, loss, lower, upper = figures(each["mbpp2"])
    assert f"On MBPP's other rows the loss is {loss} points, between bounds of {lower} and {upper}." in top
    before = {(a, t): [r["ok"] for r in rows(SECOND, f"{a}-chat-{t}")] for a in R.ARMS for t in ("humaneval", "mbpp")}
    together = lost(*([x for t in ("humaneval", "mbpp") for x in before[a, t]] + [x for t in CODE for x in ok[a, t]] for a in R.ARMS))[0]
    assert line(page, "| every code item of the second and third boxes |")[1:] == [*together, "no vote"]
    short = [figures(lost(before["orig256", t], before["razor128", t])[0])[1] for t in ("humaneval", "mbpp")]
    assert f"HumanEval {short[0]} points and MBPP {short[1]} on the second box, MBPP's other rows {loss} here." in flat
    assert f"HumanEval and the two parts of MBPP read {min(*short, loss, key=float)} to {max(*short, loss, key=float)} points." in " ".join(whole.split())
    then = {(a, t): sum(R.earlier(a, t, [r["id"] for r in ran[a, t]])) for a in R.ARMS for t in R.CONTROL}
    for a in R.ARMS:
        assert f"`{a}` SQL {then[a, 'sql']} and {sum(ok[a, 'sql'])}, API calls {then[a, 'api']} and {sum(ok[a, 'api'])}" in flat
    matched = all(abs(then[k] - sum(ok[k])) <= R.CONTROL_SLACK for k in then)
    assert f"as NMOE did:** {'yes' if matched else 'no'}." in flat
    assert doc["verdict"] == ("UNMATCHED" if not matched else {"GAP": "RECOVER", "NO_GAP": "NOTHING_TO_RECOVER", "UNCLEAR": "UNCLEAR"}[state])
    pairs = [(x, y) for k in then for x, y in zip(rows(SECOND, f"{k[0]}-chat-{k[1]}"), ran[k])]
    assert all(x["id"] == y["id"] for x, y in pairs)
    assert f"Both arms wrote the same answer to {sum(x['text'] == y['text'] for x, y in pairs):,} of these {len(pairs):,} items as on the second box." in flat
    share = lambda a, hit: ", ".join(f"{100 * sum(hit(r, t) for r in ran[a, t]) / len(ran[a, t]):.1f}%" for t in CODE)  # noqa: E731
    capped, invalid = (lambda r, t: r["tokens"] == D.CAPS[t]), (lambda r, t: r["why"] != D.GOOD[t])
    assert "other rows): " + "; ".join(f"`{a}` {share(a, capped)}" for a in R.ARMS) + "." in flat
    assert "(same order): " + "; ".join(f"`{a}` {share(a, invalid)}" for a in R.ARMS) + "." in flat
    assert not any(r["ok"] for a in R.ARMS for t in CODE for r in ran[a, t] if capped(r, t)) and "none that was cut off passed its tests" in flat
    at, lc = (lambda r: capped(r, "leetcode")), list(zip(ran["orig256", "leetcode"], ran["razor128", "leetcode"]))
    assert all(x["id"] == y["id"] for x, y in lc)
    first, cut = [y for x, y in lc if x["ok"] and not y["ok"]], [x for x, y in lc if y["ok"] and not x["ok"]]     # the other arm's answers
    assert (f"Of the {len(first)} LeetCode problems that the original alone solved, {sum(map(at, first))} are answers of the cut that ran into "
            f"the limit, and of the {len(cut)} that the cut alone solved, {sum(map(at, cut))} are the original's.") in flat
    free = [(x["ok"], y["ok"]) for x, y in lc if not at(x) and not at(y)]
    a, b = free.count((1, 0)), free.count((0, 1))
    said = (f"On the {len(free):,} problems where neither answer ran into the limit, the original alone solved {a} and the cut alone {b}, a loss of "
            f"{100 * (a - b) / len(free):.1f} points.")
    assert said in flat and f"Where neither arm ran into the limit the cut still loses {100 * (a - b) / len(free):.1f} points." in top
    cut_off = {arm: [r for r in ran[arm, "leetcode"] if at(r)] for arm in R.ARMS}
    of = {arm: f"{100 * len(cut_off[arm]) / len(lc):.1f}%" for arm in R.ARMS}
    assert f"on {of['razor128']} of its LeetCode answers and the original on {of['orig256']}" in top
    closed = lambda r: r["text"].count("```") > 1  # noqa: E731
    assert not any(closed(r) for rr in cut_off.values() for r in rr) and all(closed(r) for arm in R.ARMS for r in ran[arm, "leetcode"] if not at(r))
    assert "None of them closes its code block, which every answer that ended does" in flat

    def comments(r):
        written = [x.strip() for x in r["text"].split("\n") if x.strip()]
        return 2 * sum(x.startswith("#") for x in written) > len(written)
    assert (f"{sum(map(comments, cut_off['razor128']))} of the cut's {len(cut_off['razor128'])} and {sum(map(comments, cut_off['orig256']))} "
            f"of the original's {len(cut_off['orig256'])} are mostly comment lines") in flat
    half = {arm: statistics.median(r["tokens"] for r in ran[arm, "leetcode"]) for arm in R.ARMS}
    assert f"answers have at most {half['orig256']} new tokens, and half of the cut's at most {half['razor128']}." in flat
    again = {t: rows(THIRD, f"repeat-chat-{t}") for t in CODE}
    assert all(x["id"] == y["id"] for t in CODE for x, y in zip(again[t], ran["orig256", t]))
    flips, n = sum(x["ok"] != y["ok"] for t in CODE for x, y in zip(again[t], ran["orig256", t])), sum(map(len, again.values()))
    assert n == 2 * R.REPEAT and f"{flips} of {n} repeated items changed score in batches half as large, against {int(R.MAX_FLIPS * n)} allowed" in flat
    floor = min(sum(ok["orig256", t]) / len(ok["orig256", t]) for t in CODE)
    most = max(sum(capped(r, t) for r in ran["orig256", t]) / len(ran["orig256", t]) for t in CODE)
    assert f"comparison:** yes. Its lowest score on a new test is {100 * floor:.1f}%" in flat
    assert f"At most {100 * most:.1f}% of its answers to one test were cut off" in flat
    held = {a: json.loads((THIRD / f"arm-{a}.json").read_text()) for a in R.ARMS}
    for a in R.ARMS:
        assert f"{held[a]['expert_bytes'] / GIB:.2f} GiB with {R.EXPERTS[a]}" in flat and f"`{a}` {held[a]['peak'] / GIB:.2f} GiB" in flat
    described = " ".join((MCR.parents[1] / "docs" / "HALF-SIZE-MOE.md").read_text().split())
    solved = {a: 100 * sum(ok[a, "leetcode"]) / len(lc) for a in R.ARMS}
    assert f"Of {len(lc):,} LeetCode problems the whole model solved {solved['orig256']:.1f} % and the cut {solved['razor128']:.1f} %" in described


def test_the_page_states_what_the_first_box_read_and_how_the_two_agree():
    page = (MCR / "RESULTS-mcr.md").read_text()
    flat = " ".join(page.split())
    one, two = ({t: rows(box, f"orig256-chat-{t}") for t in R.ALL} for box in (FIRST, SECOND))
    right = lambda rr: sum(r["ok"] for r in rr)  # noqa: E731
    cut = sum(r["tokens"] == FIRST_CAP for r in one["math500"])
    assert len(one["math500"]) == 500 and f"{cut} of the original's 500 answers ({100 * cut / 500:.1f}%) were cut off" in flat
    for label, got, said in (("first", one, "of 500, limit 1,024"), ("second", two, "of 250, limit 2,048")):
        assert line(page, f"| {label} box |")[1:] == [f"{right(got[t])} {said}" if t == "math500" else str(right(got[t])) for t in R.ALL]
    then = {r["id"]: r for r in one["math500"]}
    same = [then[r["id"]] for r in two["math500"]]
    assert (f"the first box's original had {right(same)} right and {sum(r['tokens'] == FIRST_CAP for r in same)} cut off, and the second has "
            f"{right(two['math500'])} and {sum(r['tokens'] == D.CAPS['math500'] for r in two['math500'])}.") in flat
    late = sum(r["tokens"] == D.CAPS["math500"] for r in two["math500"]) / len(two["math500"])
    assert f"above the new limit; the second box read {100 * late:.1f}%." in flat
    pairs = [(x, y) for t in R.ALL if t != "math500" for x, y in zip(one[t], two[t])]
    assert all(x["id"] == y["id"] for x, y in pairs)
    assert (f"answer to {sum(x['text'] == y['text'] for x, y in pairs):,} of {len(pairs):,} items and got the same score on "
            f"{sum(x['ok'] == y['ok'] for x, y in pairs):,}.") in flat


@pytest.mark.parametrize("box, arm", [(FIRST, "orig256"), (SECOND, "orig256"), (SECOND, "razor128"), (THIRD, "orig256"), (THIRD, "razor128")],
                         ids=lambda x: getattr(x, "name", x))
def test_the_loader_reported_nothing_left_out(box, arm):
    log = (box / f"{arm}.log").read_text()
    assert f"quantized experts on 40/40 MoE layers ({R.EXPERTS[arm]} experts each)" in log
    assert not re.search(r"skipped \d+ checkpoint|narrowed \d+|unmaterialized|deferred", log)          # the loader's own words for it
