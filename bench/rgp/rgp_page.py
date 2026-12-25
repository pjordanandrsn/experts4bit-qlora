#!/usr/bin/env python3
"""rgp_page.py -- writes the numbers of bench/rgp/RESULTS-rgp.md from the committed receipts, so none is typed (#2333).

    python bench/rgp/rgp_page.py            # rewrite the block between the page's two markers
    python bench/rgp/rgp_page.py --check    # exit 1 if the committed block is not what the receipts give

The verdict is recomputed from each box's ``reading.json`` with ``rgp_reduce.py``; the licence sentences are the registration's own
table cells; how two boxes combine is the registration's stop rule. ``tests/test_rgp_results.py`` runs all of it.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rgp_reduce as R  # noqa: E402

BEGIN, END = "<!-- rgp_page.py: begin -->", "<!-- rgp_page.py: end -->"
NOT_RUN = "**Not run.** No box has reported, so this page holds no number and no verdict."
READ = {"HELD", "LICENSED", "FALSIFIED", "INCONCLUSIVE", "REPORTED", "NOTHING_TO_ATTRIBUTE", "FORWARD_PRODUCT_TOO", "ROUTER_AND_ADAPTERS",
        "ROUTER_ONLY"}
OTHERS = {"BXS": "bxs/receipts/bxs-5090-1", "RDF": "rdf/receipts/rdf-5090-r1"}
NAMES = {"P1": "identity", "P2": "speed, S_D", "P3": "share kept", "P4": "attribution", "P5": "reads", "P6": "memory"}


def boxes(root=HERE / "receipts"):
    """The run directories, oldest first: ``rgp-5090-1``, then its spare."""
    return sorted(p for p in Path(root).glob("rgp-5090-*") if p.is_dir())


def verdict(d):
    path = Path(d) / "reading.json"
    out = R.reduce(json.loads(path.read_text()) if path.exists() else {})
    if not path.exists():
        out["reasons"].insert(0, "the box script left no reading.json")
    return out


def licence(prereg=HERE / "RGP-PREREG.md"):
    """{row label: (may be written, may not)}, the registration's table as it stands."""
    table = prereg.read_text().split("## What each verdict licenses", 1)[1].split("\n\n", 2)[1]
    rows = [[c.strip() for c in line.strip().strip("|").split(" | ")] for line in table.splitlines()[2:]]
    return {r[0]: (r[1], r[2] if len(r) > 2 else "") for r in rows}


def row_of(p, v):
    """The licence row a prediction's verdict falls under."""
    if v in ("VOID", "UNTESTED"):
        return "VOID" if v == "VOID" else "any UNTESTED"
    label = {"P3": "P3, reported", "P4": "P4, any label"}.get(p) or (f"P5 / P6 {v}" if p in ("P5", "P6") else f"{p} {v}")
    return next(k for k in licence() if k == label or k.startswith(label + " ("))


def lane(vs):
    """The stop rule: each prediction from the first VALID box that reads it, disagreements named, and S_D only from one box's own
    ``claim``, never if any VALID box read P1 FALSIFIED."""
    valid = {b: v for b, v in vs.items() if v["verdict"] == "VALID"}
    taken, split = {}, []
    for p in NAMES:
        got = {b: v[p]["verdict"] for b, v in valid.items() if v[p]["verdict"] in READ}
        taken[p] = next(iter(got.items()), (None, "UNTESTED" if valid else "VOID"))
        if len(set(got.values())) > 1:
            split.append(f"{p}: " + ", ".join(f"`{b}` {x}" for b, x in got.items()))
    by = [b for b, v in valid.items() if v["claim"] == "S_D"]
    if any(v["P1"]["verdict"] == "FALSIFIED" for v in valid.values()):
        by = []
    return taken, split, by[0] if by else None


def ab(x, f="{:.4f}"):
    return " / ".join("none" if x[d] is None else f.format(x[d]) for d in "ab")


def said(p, v):
    """One prediction's numbers, or why it has none."""
    if "reason" in v and v["verdict"] in ("UNTESTED", "FALSIFIED"):
        return v["reason"]
    if p == "P1":
        return "`D_1`, `D_2` and `N_1` equal `A_1` in every loss, gradient hash, route, router input and final adapter, 4 steps"
    if p == "P2":
        return f"{ab(v['S_D'])} (draws a / b)"
    if p == "P3":
        return f"{ab(v['kept'], '{:.3f}')} of `moe_group=4`'s gain; `moe_group=4` itself {ab(v['S_4on'])}; both opt-ins against neither {ab(v['S_both_opt_ins'])}"
    if p == "P4":
        return "route decisions changed, by step, in the table below"
    if p == "P5":
        return f"{v['saved']} flagged syncs saved a step ({v['syncs']['1on']} to {v['syncs']['Ron']})"
    return f"{v['delta_mib']:.1f} MiB more at the peak than `1on` (`4on`: {v['delta_4on_mib']:.1f} MiB)"


def loop(d):
    """The host's single-thread loop, as the runner printed it."""
    path = Path(d) / "summary.txt"
    m = re.search(r"^CPU_LOOP .*?mops=([0-9.]+)", path.read_text(), re.M) if path.exists() else None
    return m.group(1) if m else "not recorded"


def headline(vs, taken, by, loops):
    if by:
        s = vs[by]["P2"]["S_D"]
        return (f"**Claim, from `{by}`: S_D = {min(s.values()):.4f}**, the smaller of two draws ({ab(s)}), on a host whose single-thread loop "
                f"read {loops[by]}. The same box read `route_group=4` byte-identical to `moe_group=1`.")
    out = "**No speed is claimed.** A claim needs P1 HELD and P2 LICENSED on one box, and no box with P1 FALSIFIED."
    if taken["P2"][1] == "FALSIFIED":
        b = taken["P2"][0]
        out += (f" **No useful gain on this host: S_D = {ab(vs[b]['P2']['S_D'])}.** Its single-thread loop read {loops[b]}; for scale, the same loop read "
                + " and ".join(f"{loop(HERE.parent / p)} on {n}'s box" for n, p in OTHERS.items()) + ". This says nothing about another host.")
    if taken["P2"][1] == "LICENSED":
        out += " The S_D below is the speed of an unproven step and licenses nothing."
    return out


def box_section(d):
    v, name = verdict(d), Path(d).name
    out = [f"### `{name}`: {v['verdict']}", "", f"Host single-thread loop: {loop(d)}."]
    if v["verdict"] == "VOID":
        return "\n".join(out + ["", "Void because: " + "; ".join(v["reasons"]) + ". Nothing else on this box is read."])
    out += ["", "| | verdict | reading |", "|---|---|---|"]
    out += [f"| **{p}** {NAMES[p]} | {v[p]['verdict']} | {said(p, v[p])} |" for p in NAMES]
    if "medians_s" in v:
        m, s = v["medians_s"], v["self_pairs"]
        syncs = v["P5"].get("syncs", {})
        out += ["", "| arm | median step, draw a (s) | draw b (s) | self-pair b/a | flagged syncs a step |", "|---|---|---|---|---|"]
        out += [f"| `{a}` | {m[a + '_a']:.4f} | {m[a + '_b']:.4f} | {s[a]:.4f} | {syncs.get(a, 'not read')} |" for a in R.ARMS]
        same = v["same_losses_steps"]
        out += ["", f"In the default mode, which P1 does not cover, `1off`, `1on` and `Ron` gave the same loss bytes in {sum(same)} of {len(same)} steps."]
    if "decisions" in v["P4"]:
        q, total = v["P4"], [s["routes"]["of"] for s in json.loads((Path(d) / "reading.json").read_text())["probe"]["arms"]["A_1"]["steps"]]
        out += ["", "Route decisions changed against `A_1` (in brackets: with an unchanged input row). The steps differ in length, so the first row "
                "gives each step's own total:", "", "| arm | step 1 | step 2 | step 3 | step 4 |", "|---|---|---|---|---|",
                "| all decisions | " + " | ".join(f"{x:,}" for x in total) + " |"]          # the verdict's ``of`` is step 1's alone
        out += [f"| `{t}` | " + " | ".join(f"{x:,} ({y:,})" for x, y in zip(q["decisions"][t], q["own"][t])) + " |" for t in ("B_1", "C_1")]
    return "\n".join(out)


def render(dirs=None):
    dirs = boxes() if dirs is None else list(dirs)
    if not dirs:
        return NOT_RUN
    vs = {Path(d).name: verdict(d) for d in dirs}
    taken, split, by = lane(vs)
    out = [headline(vs, taken, by, {Path(d).name: loop(d) for d in dirs}), "",
           "| | verdict | from | the registration lets us write | and not |", "|---|---|---|---|---|"]
    for p, (b, x) in taken.items():
        may, may_not = licence()[row_of(p, x)]
        out.append(f"| **{p}** {NAMES[p]} | {x} | {f'`{b}`' if b else 'no box'} | {may} | {may_not} |")
    if split:
        out += ["", "The boxes disagree on " + "; ".join(split) + "."]
    for d in dirs:
        out += ["", box_section(d)]
    return "\n".join(out)


def rewrite(text, block):
    head, rest = text.split(BEGIN, 1)
    return head + BEGIN + "\n" + block + "\n" + END + rest.split(END, 1)[1]


def main(argv):
    page = HERE / "RESULTS-rgp.md"
    old = page.read_text()
    new = rewrite(old, render())
    if "--check" in argv:
        print("RESULTS-rgp.md " + ("is what the receipts give" if new == old else "is NOT what the receipts give"))
        return int(new != old)
    page.write_text(new)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
