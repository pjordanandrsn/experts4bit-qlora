# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane RLG's GPU pre-flight (bench/rlg/RLG-PREREG-AMENDMENT-4.md, #2211; a shake, never a reading): what one family's
run on the stand-in must show before that family's first paid box.

    python check_family.py FAMILY_DIR FAMILY [SNAPSHOT]   # one line PREFLIGHT <family> OK|FAIL {...}; exit 0 only when OK

FAMILY_DIR is where run_box.sh ran the family: its receipts/, its rlg_reduce.py and rlg_family.py, the staged
rlg_family.env, and rcs.txt (one "<tag> <rc>" line per process). The receipts are read by that rlg_reduce.py, the box's own
reducer, with one difference: the stand-in at SNAPSHOT has the small hidden width build_tiny.py gave it, and every receipt's
family block truthfully records it, so the family block it is held to carries that width in place of the table's; nothing
else is relaxed. That reading is written to FAMILY_DIR/rlg_verdict_standin.json. Required: every process exited 0; every
receipt binds (no run-level note); P2 HELD and arm C repeating itself (C2's bytes are C1's); R1's local replay equal to its
step; the probe's three outputs and the routing weights' dtype as the family table has them, in every receipt; a swap at
every layer in both arms. Reported, not required: P1 on the stand-in, its worst ratios, each process's peak memory.
"""
import importlib.util
import json
import sys
from pathlib import Path

MAIN = ["capture_R0", "step_R_A_1", "step_C_A_1", "step_F_A_1", "step_R_A_2", "step_C_A_2", "step_F_A_2", "step_R_B_1",
        "step_C_B_1", "step_F_B_1", "step_FS_A_1"]
EXTRA = ["swaps_C", "swaps_F", "step_FS_A_1_offROPE"]


def _family_table(where):
    spec = importlib.util.spec_from_file_location("rlg_family", Path(where) / "rlg_family.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stand_in_hidden(snapshot):
    cfg = json.loads((Path(snapshot) / "config.json").read_text())
    return int((cfg.get("text_config") or cfg)["hidden_size"])


def reduce_stand_in(fam_dir, hidden=None):
    """The box's reducer on the family's run directory, its family block held to the stand-in's hidden width."""
    d = Path(fam_dir)
    spec = importlib.util.spec_from_file_location("rlg_reduce_standin", d / "rlg_reduce.py")
    rr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rr)
    if hidden is not None:
        base = rr.Spec

        class StandIn(base):
            def __init__(self, family=None):
                super().__init__(family)
                if family is not None:
                    self.block = dict(self.block, hidden=hidden)
        rr.Spec = StandIn
    fam, err = rr.load_family(d)
    return rr.reduce_run(rr.load_run(d), fam, err)


def check(fam_dir, family, snapshot=None):
    d = Path(fam_dir)
    table = _family_table(d)
    want = table.expected_block(family)
    n = want["layers"]
    hidden = _stand_in_hidden(snapshot) if snapshot else None
    if hidden is not None:
        want = dict(want, hidden=hidden)
        verdict = reduce_stand_in(d, hidden)
        (d / "rlg_verdict_standin.json").write_text(json.dumps(verdict, indent=1) + "\n")
    rcs = {}
    if (d / "rcs.txt").is_file():
        for line in (d / "rcs.txt").read_text().splitlines():
            tag, _, rc = line.partition(" ")
            rcs[tag] = rc.strip()
    recs = {p.stem: json.loads(p.read_text()) for p in sorted((d / "receipts").glob("*.json"))}
    if hidden is None:
        verdict = json.loads((d / "rlg_verdict.json").read_text()) if (d / "rlg_verdict.json").is_file() else {}
    r1 = recs.get("step_R_A_1") or {}
    got = {
        "every process exited 0": [t for t in MAIN + EXTRA if rcs.get(t) != "0"] == [],
        "every receipt written": [t for t in MAIN + EXTRA if t not in recs] == [],
        "the staged family read": verdict.get("family") == family,
        "every receipt binds": verdict.get("run_void") == [],
        "P2 HELD": (verdict.get("verdicts") or {}).get("P2") == "HELD",
        "arm C repeats itself": (verdict.get("numbers") or {}).get("C_differing") == [],
        "R1's replay equals its step": (r1.get("replay") or {}).get("equals_step") == [],
        "the probe as the table has it": bool(recs) and all(r.get("family") == want for r in recs.values()),
        "a swap at every layer": all(len((recs.get(t) or {}).get("sites") or []) == n for t in ("swaps_C", "swaps_F")),
        "the swaps bind": (verdict.get("verdicts") or {}).get("P5") == "REPORTED",
    }
    p1 = (verdict.get("numbers") or {}).get("P1") or {}
    report = {"P1": (verdict.get("verdicts") or {}).get("P1"),
              "worst": {k: (v.get("worst_a"), v.get("worst_b")) for k, v in (p1.get("draws") or {}).items()},
              "weights_dtype": (r1.get("family") or {}).get("weights_dtype"),
              "peak_gib": {t: round((r.get("peak_bytes") or 0) / 2**30, 3) for t, r in recs.items()}}
    return all(got.values()), got, report


def main(argv):
    if len(argv) not in (3, 4):
        print(__doc__, file=sys.stderr)
        return 2
    ok, got, report = check(argv[1], argv[2], argv[3] if len(argv) == 4 else None)
    failed = [k for k, v in got.items() if not v]
    print(f"PREFLIGHT {argv[2]} {'OK' if ok else 'FAIL'} " + json.dumps({"failed": failed, **report}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
