#!/usr/bin/env python3
"""rdf_seg.py -- lane RDF's segment wrapper (bench/rdf/RDF-PREREG-AMENDMENT-1.md, change 2; #2302).

Runs ONE segment of RDH's box script, unchanged: imports ``rdh_box`` from this directory (staged byte for byte beside
it) and calls ``rdh_box.main()`` with this process's arguments, which is what ``python rdh_box.py ...`` runs. When
``main()`` returns or raises, it reads this process's ``/proc/self/status`` and writes ``seg<k>_rss.json`` into the
segment's ``--outdir`` (REPORTING; no rule reads it): ``VmHWM`` (peak resident set), ``VmRSS``, ``RssAnon``,
``RssFile`` and ``RssShmem`` at the end of the segment, in bytes, and ``ru_maxrss``. Then it returns ``main()``'s exit
code, or re-raises what ``main()`` raised. A failure to read or write the record never changes the segment's outcome.
The import of ``rdh_box`` is inside that ``try``, so an import that fails still leaves a record. The values are read at
the segment's end (teardown); the split near the peak is ``rdf_rss_sampler.py``'s (Amendment 2).

    python rdf_seg.py --release A|N --segment K --model DIR --data data.json --outdir DIR [--revision SHA]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

FIELDS = ("VmHWM", "VmRSS", "RssAnon", "RssFile", "RssShmem")


def _arg(argv, name):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def read_status(path="/proc/self/status"):
    """The memory lines of a /proc status file, in bytes; None for a field the file does not have."""
    out = {f: None for f in FIELDS}
    try:
        with open(path) as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                if key in out:
                    parts = rest.split()
                    if len(parts) == 2 and parts[1] == "kB" and parts[0].isdigit():
                        out[key] = int(parts[0]) * 1024
    except OSError as e:
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def write_record(argv, outcome):
    try:
        k, outdir = _arg(argv, "--segment"), _arg(argv, "--outdir")
        if k is None or outdir is None:
            return
        rec = {"segment": int(k), "release": _arg(argv, "--release"), "outcome": outcome, "status": read_status()}
        try:
            import resource
            rec["ru_maxrss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except Exception as e:                                      # not on every platform
            rec["ru_maxrss_kib"] = None
            rec["ru_error"] = type(e).__name__
        with open(os.path.join(outdir, f"seg{int(k)}_rss.json"), "w") as fh:
            json.dump(rec, fh, sort_keys=True)
        print("RDF_RSS " + json.dumps(rec, sort_keys=True), flush=True)
    except Exception as e:                                          # REPORTING only: never the segment's outcome
        print(f"RDF_RSS unavailable: {type(e).__name__}: {e}", flush=True)


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
        sys.argv[0] = os.path.join(HERE, "rdh_box.py")      # the box's own argparse names its program as before
    argv = list(argv)
    try:
        import rdh_box                                      # inside the try: a failed import still leaves a record
        rc = rdh_box.main(argv)
    except SystemExit as e:
        write_record(argv, f"SystemExit {e.code!r}"[:300])
        raise
    except BaseException as e:
        write_record(argv, f"{type(e).__name__}")
        raise
    write_record(argv, f"returned {rc!r}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
