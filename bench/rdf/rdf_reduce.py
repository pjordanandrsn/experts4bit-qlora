#!/usr/bin/env python3
"""rdf_reduce.py -- lane RDF's reducer (bench/rdf/RDF-PREREG.md, "The rule"; #2302).

RDF is lane RDH run again on a host whose CPU loop is at least 30.00. Its rule is RDH's, run by RDH's own reducer
(``rdh_reduce.py``, staged byte-identical beside this file on the box, and read from ``bench/rdh/`` in the repository),
with three changes:

- the bands for ``S_X,h`` are RDF's (``BANDS``), put in place of RDH's module-level ``BANDS`` before ``reduce`` runs
  (``rdh_reduce.reduce`` reads that name when it is called);
- one more VOID reason: ``cpu_loop.json`` (the runner's reading before the install) missing or unreadable, its python
  not 3.11, or its reading under 30.00;
- Q5, the cross-host ratio ``R_X,h = S_X,h(RDF) / S_X,h(RDH)`` against RDH's committed reading (``RDH_S``), read SAME
  inside ``[0.97 / 1.03, 1.03 / 0.97]``, SMALLER below, LARGER above, INCONCLUSIVE when the halves disagree.

``cpu_loop_post.json`` (the reading after the segments) and ``seg<k>_rss.json`` (each segment's resident memory at its
end, written by ``rdf_seg.py``; RDF-PREREG-AMENDMENT-1.md) and ``seg<k>_rss_peak.json`` (the out-of-process sampler's
largest sample; Amendment 2) are REPORTING, copied into the verdict, and no rule reads
them.

    python rdf_reduce.py --dir DIR --out verdict.json --new-version 0.59.0 --new-wheel-sha256 HEX [--rehearsal]
    python rdf_reduce.py --self-test

``--rehearsal`` is RDH's (the kit's CPU rehearsal; never a reading). It does not lift the CPU term: a rehearsal writes
a stand-in ``cpu_loop.json``.
"""
import argparse
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_rdh():
    for p in (os.path.join(HERE, "rdh_reduce.py"), os.path.join(HERE, os.pardir, "rdh", "rdh_reduce.py")):
        if os.path.isfile(p):
            spec = importlib.util.spec_from_file_location("rdh_reduce", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise SystemExit("rdf_reduce: rdh_reduce.py is neither beside this file nor in ../rdh")


rdh = _load_rdh()

#: RDF-PREREG.md, "The rule": B is RDH's band; C, D and E are one fast-host reading each, x 0.97 and x 1.03, rounded out
BANDS = {"B": (0.97, 1.03), "C": (1.281, 1.361), "D": (1.374, 1.460), "E": (1.048, 1.114)}
#: RDH's committed reading, bench/rdh/receipts/rdh-5090-2/verdict.json ("Q"): S_X,1 and S_X,2
RDH_S = {"B": (0.9931509301145827, 0.9969702266541248), "C": (1.3944512024722029, 1.3945186913749692),
         "D": (1.5578435680636658, 1.5535335111038366), "E": (1.2340564267860092, 1.2375671624415916)}
#: RDH's M_X,h (seconds), REPORTING beside RDF's
RDH_M = {"A": (2.9394775815017056, 2.9297301225014962), "B": (2.959749109999393, 2.9386335160015733),
         "C": (2.107981675006158, 2.100889819994336), "D": (1.8868888004944893, 1.8858493244988495),
         "E": (2.381963674997678, 2.36733020349493)}
MOPS_FLOOR, MOPS_PYTHON = 30.0, 311
Q5_LO, Q5_HI = 0.97 / 1.03, 1.03 / 0.97


def read_cpu(d, name="cpu_loop.json"):
    try:
        with open(os.path.join(d, name)) as f:
            rec = json.load(f)
        return rec if isinstance(rec, dict) else None
    except Exception:
        return None


def cpu_reasons(rec):
    if rec is None:
        return ["cpu_loop.json missing or unreadable"]
    out = []
    if rec.get("python") != MOPS_PYTHON:
        out.append(f"cpu_loop.json: python {rec.get('python')!r}, the floor is read at {MOPS_PYTHON}")
    mops = rec.get("mops")
    if not isinstance(mops, (int, float)) or isinstance(mops, bool) or mops < MOPS_FLOOR:
        out.append(f"cpu_loop.json: {mops!r} Mops/s, under the floor {MOPS_FLOOR:.2f}")
    return out


def cross(vals, ref):
    r = [a / b for a, b in zip(vals, ref)]
    if all(Q5_LO <= x <= Q5_HI for x in r):
        verdict = "SAME"
    elif all(x < Q5_LO for x in r):
        verdict = "SMALLER"
    elif all(x > Q5_HI for x in r):
        verdict = "LARGER"
    else:
        verdict = "INCONCLUSIVE"
    return {"R": r, "verdict": verdict, "bar": [Q5_LO, Q5_HI], "S_RDH": list(ref)}


def read_rss(d, suffix="rss"):
    """The eight segments' memory records (REPORTING): ``seg<k>_rss.json`` (the wrapper's, at teardown) or
    ``seg<k>_rss_peak.json`` (the sampler's, Amendment 2). A missing or unreadable one is named, never a reason."""
    out = {}
    for k in range(1, 9):
        try:
            with open(os.path.join(d, f"seg{k}_{suffix}.json")) as f:
                out[str(k)] = json.load(f)
        except Exception as e:
            out[str(k)] = {"missing": type(e).__name__}
    return out


def reduce(segs, missing, new_version, rehearsal=False, proof_reasons=(), cpu=None, cpu_post=None, rss=None,
           rss_peak=None):
    rdh.BANDS = dict(BANDS)
    v = rdh.reduce(segs, missing, new_version, rehearsal, list(proof_reasons) + cpu_reasons(cpu))
    v["lane"] = "RDF"
    v["cpu_loop"], v["cpu_loop_post"], v["rss"], v["rss_peak"] = cpu, cpu_post, rss, rss_peak
    if v["verdict"] != "VALID":
        return v
    q5 = {}
    for i, arm in enumerate("BCDE", 1):
        q = v["Q"][f"Q{i}"]
        if q["direction"].startswith("UNTESTED"):
            q5[arm] = {"verdict": "UNTESTED (self-pairs)"}
        else:
            q5[arm] = cross(q["S"], RDH_S[arm])
    v["Q5"] = q5
    v["reporting"]["rdh_M"] = {x: {"1": m[0], "2": m[1]} for x, m in RDH_M.items()}
    return v


# ---------------------------------------------------------------------------------------------------------------------
GOOD_CPU = {"python": 311, "mops": 38.0, "reads": [37.0, 38.0, 36.5], "floor": 30.0}


def self_test():
    n = 0
    # a fast host as predicted: B as A; C, D, E at the bands' centres
    base = {"A": 1.6, "B": 1.6, "C": 1.6 / 1.3211, "D": 1.6 / 1.4168, "E": 1.6 / 1.0809}
    segs = rdh._fake(lambda k, a, s, p: base[a])
    v = reduce(segs, [], "0.59.0", rehearsal=True, cpu=GOOD_CPU)
    assert v["verdict"] == "VALID" and v["lane"] == "RDF", v["reasons"]
    for qi, dirn in (("Q1", "SAME"), ("Q2", "FASTER"), ("Q3", "FASTER"), ("Q4", "FASTER")):
        assert v["Q"][qi]["direction"] == dirn and v["Q"][qi]["band"] == "IN_BAND", (qi, v["Q"][qi])
    assert v["Q"]["Q2"]["band_range"] == [1.281, 1.361] and v["Q"]["Q4"]["band_range"] == [1.048, 1.114]
    assert v["Q5"]["E"]["verdict"] == "SMALLER" and v["Q5"]["D"]["verdict"] == "SMALLER"
    assert v["Q5"]["C"]["verdict"] == "SAME" and v["Q5"]["B"]["verdict"] == "SAME", v["Q5"]
    assert abs(v["Q5"]["E"]["R"][0] - 1.0809 / RDH_S["E"][0]) < 1e-9
    n += 1
    # RDH's own reading's ratios on this rule: every Q5 SAME (R = 1); C, D, E ABOVE RDF's bands
    rd = {"A": 3.0, "B": 3.0 / 0.995, "C": 3.0 / 1.3945, "D": 3.0 / 1.5557, "E": 3.0 / 1.2358}
    v = reduce(rdh._fake(lambda k, a, s, p: rd[a]), [], "0.59.0", rehearsal=True, cpu=GOOD_CPU)
    assert all(v["Q5"][x]["verdict"] == "SAME" for x in "BCDE"), v["Q5"]
    assert all(v["Q"][q]["band"] == "ABOVE" for q in ("Q2", "Q3", "Q4")), v["Q"]
    n += 1
    # one half above the cross-host bar, one inside: INCONCLUSIVE
    assert cross([1.0, 1.2], [1.0, 1.0])["verdict"] == "INCONCLUSIVE"
    assert cross([1.07, 1.07], [1.0, 1.0])["verdict"] == "LARGER" and cross([0.94, 0.94], [1.0, 1.0])["verdict"] == "SMALLER"
    assert cross([0.942, 1.0618], [1.0, 1.0])["verdict"] == "SAME"
    assert cross([0.93, 1.0], [1.0, 1.0])["verdict"] == "INCONCLUSIVE"            # both halves, never either
    assert cross([1.07, 1.0], [1.0, 1.0])["verdict"] == "INCONCLUSIVE"
    n += 1
    # the CPU term: missing, under the floor, another python, a non-number -- each VOID, no Q, no Q5
    for cpu in (None, {**GOOD_CPU, "mops": 29.99}, {**GOOD_CPU, "python": 310}, {**GOOD_CPU, "mops": "38"},
                {**GOOD_CPU, "mops": True}):
        v = reduce(segs, [], "0.59.0", rehearsal=True, cpu=cpu)
        assert v["verdict"] == "VOID" and "Q" not in v and "Q5" not in v, cpu
        assert any("cpu_loop" in r for r in v["reasons"]), v["reasons"]
    assert reduce(segs, [], "0.59.0", rehearsal=True, cpu={**GOOD_CPU, "mops": 30.0})["verdict"] == "VALID"
    n += 1
    # the post reading is reported, never read: a slow post reading leaves the verdict VALID
    v = reduce(segs, [], "0.59.0", rehearsal=True, cpu=GOOD_CPU, cpu_post={**GOOD_CPU, "mops": 12.0})
    assert v["verdict"] == "VALID" and v["cpu_loop_post"]["mops"] == 12.0
    n += 1
    # self-pairs outside: Q1-Q4 and Q5 UNTESTED
    v = reduce(rdh._fake(lambda k, a, s, p: base[a] * (1.05 if k == 7 else 1.0)), [], "0.59.0", rehearsal=True,
               cpu=GOOD_CPU)
    assert v["Q"]["Q2"]["direction"] == "UNTESTED (self-pairs)" and v["Q5"]["C"]["verdict"] == "UNTESTED (self-pairs)"
    n += 1
    # RDH's other VOID terms still hold through this reducer (a missing segment)
    v = reduce({k: s for k, s in segs.items() if k != 5}, ["seg5.json: FileNotFoundError"], "0.59.0", rehearsal=True,
               cpu=GOOD_CPU)
    assert v["verdict"] == "VOID" and "Q5" not in v
    n += 1
    # main() writes a verdict that parses back
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for k, s in segs.items():
            with open(os.path.join(d, f"seg{k}.json"), "w") as f:
                json.dump(s, f)
        with open(os.path.join(d, "cpu_loop.json"), "w") as f:
            json.dump(GOOD_CPU, f)
        out = os.path.join(d, "verdict.json")
        assert main(["--dir", d, "--out", out, "--new-version", "0.59.0", "--rehearsal"]) == 0
        with open(out) as f:
            back = json.load(f)
        assert back["lane"] == "RDF" and back["verdict"] == "VALID" and back["Q5"]["E"]["verdict"] == "SMALLER"
        assert back["rss"]["1"] == {"missing": "FileNotFoundError"}                 # REPORTING: named, never a reason
        assert back["rss_peak"]["8"] == {"missing": "FileNotFoundError"}
    n += 1
    print(f"rdf_reduce self-test OK ({n} cases)")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dir")
    p.add_argument("--out")
    p.add_argument("--new-version")
    p.add_argument("--new-wheel-sha256", default=None)
    p.add_argument("--rehearsal", action="store_true", help="the kit's CPU rehearsal: never a reading")
    a = p.parse_args(argv)
    if a.self_test:
        return self_test()
    segs, missing = rdh.load(a.dir)
    proofs = [] if a.rehearsal else rdh.check_proofs(a.dir, a.new_version, a.new_wheel_sha256)
    v = reduce(segs, missing, a.new_version, a.rehearsal, proofs, read_cpu(a.dir), read_cpu(a.dir, "cpu_loop_post.json"),
               read_rss(a.dir), read_rss(a.dir, "rss_peak"))
    with open(a.out, "w") as f:
        json.dump(v, f, indent=1, sort_keys=True)
    print("RDF_VERDICT " + json.dumps({"verdict": v["verdict"], "reasons": v["reasons"][:5], "Q": v.get("Q"),
                                       "Q5": v.get("Q5"), "cpu_loop": (v.get("cpu_loop") or {}).get("mops"),
                                       "self_pairs_inside": (v.get("speed") or {}).get("self_pairs_inside")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
