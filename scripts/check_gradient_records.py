#!/usr/bin/env python3
"""No claim of faster training without a gradient check: every training row measured from 2026-12-25 on names its gradient record.

A step that skips part of the backward is faster, and no clock shows it. ``bench/common/grad_gate.py`` holds the timed arm's gradients against
a reference arm's; its record is a file named ``grad_gate*.json``. This check reads ``docs/claims.json`` beside ``check_claims_register.py`` (one
file with grouped-nf4-gemm's, so this repository's own rule sits here). For each ACTIVE row that is ``area: train``, or whose ``unit`` is a time
per step outside ``area: serve``, and whose ``measured_on`` is SINCE or later, one of these holds:

* ``evidence`` lists at least one ``grad_gate*.json``, and every one listed reads PASS (its counts are read again, not its verdict alone);
* ``conditions`` says "No gradient record: no training speed is claimed." and neither ``unit`` nor ``claim`` reads as a speed;
* ``conditions`` says "No gradient record: registered before 2026-12-25 (<path>)." and the path, its registration, is a file here.

Rows measured earlier are not touched. A record shows that the arm it names computes the reference's gradients. That the row's number is that
arm's is for the reviewer.

    python scripts/check_gradient_records.py            exit 0 clean, 1 on findings, 2 when the register cannot be read
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from discovery_common import ACTIVE_STATUSES, ContractError, load_claims  # noqa: E402

SINCE = "2026-12-25"
RECORD = re.compile(r"^grad_gate[\w.-]*\.json$")
PER_STEP = re.compile(r"\b(?:m?s|sec(?:onds?)?|time)\s*(?:/|per)\s*(?:\w+\s+)?step\b", re.I)
SPEED = re.compile(PER_STEP.pattern + r"|\b(?:faster|slower|speed-?ups?|speed|(?:steps?|tok(?:en)?s?)\s*(?:/|per)\s*s(?:ec(?:ond)?)?)\b", re.I)
WAIVER = re.compile(r"No gradient record: (?:(no training speed is claimed)|registered before " + SINCE + r" \(([^()\s]+)\))\.")


def _gate():
    path = Path(__file__).resolve().parents[1] / "bench" / "common" / "grad_gate.py"
    spec = importlib.util.spec_from_file_location("grad_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def findings(root: Path, claims: list) -> list:
    gate, out = _gate(), []
    for c in claims:
        unit = str(c.get("unit") or "")
        if c.get("status") not in ACTIVE_STATUSES or str(c.get("measured_on") or "") < SINCE:
            continue
        if c.get("area") != "train" and (c.get("area") == "serve" or not PER_STEP.search(unit)):        # serving counts decode steps
            continue
        records = [e.split("#")[0] for e in c.get("evidence") or [] if isinstance(e, str) and RECORD.match(e.split("#")[0].rsplit("/", 1)[-1])]
        for path in records:
            try:
                record = json.loads((root / path).read_text(encoding="utf-8"))
                says, why = gate.verdict(record)
                if says == "PASS" and record["kind"] != "arms":
                    says, why = "VOID", ["it only shows that one arm repeats itself"]
            except (OSError, ValueError) as e:
                says, why = "VOID", [f"not readable ({type(e).__name__})"]
            if says != "PASS":
                out.append(f"{c['id']}: {path} reads {says}: {'; '.join(why)}")
        if records:
            continue
        waiver = WAIVER.search(str(c.get("conditions") or ""))
        if not waiver:
            out.append(f"{c['id']}: a training row measured on {c['measured_on']} names no gradient record (a grad_gate*.json in evidence, "
                       "bench/common/README.md, \"The gradient gate\")")
        elif waiver[1] and SPEED.search(f"{unit} {c.get('claim') or ''}"):
            out.append(f"{c['id']}: says no training speed is claimed, but its unit or claim reads as one")
        elif waiver[2] and not (root / waiver[2]).is_file():
            out.append(f"{c['id']}: the registration it names, {waiver[2]}, is not a file here")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = ap.parse_args(argv).root
    try:
        claims, _ = load_claims(root, "docs/claims.json")
    except ContractError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 2
    bad = findings(root, claims)
    for line in bad:
        print(f"FAIL: {line}")
    if not bad:
        print(f"OK: every training claim measured from {SINCE} on names a gradient record that passes, or says why it has none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
