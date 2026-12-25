#!/usr/bin/env python3
"""No claim of faster training without a gradient check: every training row measured from 2026-12-25 on names its gradient record.

A step that skips part of the backward is faster, and no clock shows it. ``bench/common/grad_gate.py`` holds the timed arm's gradients against
a reference arm's; its record is a file named ``grad_gate*.json``. This check reads ``docs/claims.json`` beside ``check_claims_register.py`` (one
file with grouped-nf4-gemm's, so this repository's own rule sits here).

COVERED is each row that is current or projected, measured on SINCE or later (or undated), and about training: its ``area`` is ``train``, or its
``unit`` or ``claim`` speaks of training, or its ``unit`` is a time per step outside ``area: serve`` (serving counts decode steps). A row without
an area is refused, not passed over. A covered row

* lists at least one ``grad_gate*.json`` in ``evidence``, and every one listed reads PASS (its counts are read again, not its verdict alone),
  compares two arms with a control reading, names the row's model, and any tolerance names a tracked ``*PREREG*.md``; or
* has an entry in ``docs/claims-without-gradient-record.json`` that says why it has none, one of WHY. ``registered before the rule`` also names
  the registration: a tracked ``*PREREG*.md`` whose first commit is older than SINCE.

This check does not judge the words of a claim. It prints every row that has an entry, and what each record leaves open, for the reviewer. A record shows that the
arm it names computes the reference's gradients; that the row's number is that arm's is for the reviewer too.

    python scripts/check_gradient_records.py            exit 0 clean, 1 on findings, 2 when a file cannot be read
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from discovery_common import ACTIVE_STATUSES, PROJECTED_STATUSES, ContractError, load_claims  # noqa: E402

SINCE = "2026-12-25"
WITHOUT = "docs/claims-without-gradient-record.json"
BEFORE = "registered before the rule"
WHY = ("not a training speed", BEFORE)
RECORD = re.compile(r"^grad_gate[\w.-]*\.json$")
TRAINING = re.compile(r"\b(?:train(?:s|ed|ing)?|fine-?tun\w*|backward)\b", re.I)
PER_STEP = re.compile(r"\b(?:m?s|sec(?:onds?)?|time)\s*(?:/|per)\s*(?:\w+\s+)?step\b", re.I)


def _gate():
    path = Path(__file__).resolve().parents[1] / "bench" / "common" / "grad_gate.py"
    spec = importlib.util.spec_from_file_location("grad_gate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def covered(c: dict) -> bool:
    if c.get("status") not in ACTIVE_STATUSES | PROJECTED_STATUSES or str(c.get("measured_on") or SINCE) < SINCE:
        return False
    unit = str(c.get("unit") or "")
    return (not c.get("area") or c["area"] == "train" or bool(TRAINING.search(f"{unit} {c.get('claim') or ''}"))
            or (c["area"] != "serve" and bool(PER_STEP.search(unit))))


def _git(root: Path, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def _registration(root: Path, path: str) -> list:
    if not re.fullmatch(r"[^\s:]*PREREG[^/\s:]*\.md", path):
        return [f"{path or 'no registration'} is not a *PREREG*.md"]
    return [f"{path} is not a tracked file"] if _git(root, "ls-files", "--error-unmatch", "--", path).returncode else []


def _record(gate, root: Path, path: str, model: str) -> tuple[list, list]:
    """Why the record at ``path`` does not stand for a row about ``model``, and what a record that stands leaves open."""
    try:
        record = json.loads((root / path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"not readable ({type(e).__name__})"], []
    says, why = gate.verdict(record)
    if says != "PASS":
        return [f"reads {says}: {'; '.join(why)}"], []
    if record["kind"] != "arms":
        return ["only shows that one arm repeats itself"], []
    name = str(record["base"].get("model") or "").split("@")[0].strip()
    bad = [] if name and name.lower() in model.lower() else [f"is about {name or 'no model'}, the row about {model or 'no model'}"]
    if record.get("control") is None:
        bad.append("has no control: whether its reference repeats itself was not read")
    if record.get("tolerance"):
        bad += [f"has a tolerance, but {w}" for w in _registration(root, str(record["tolerance"].get("registered") or "").split("#")[0])]
    return bad, gate._notes(record)


def _registered_before(root: Path, path: str) -> list:
    """Why ``path`` is not a registration that is older than the rule. Every branch counts: a registration is pushed before it is merged."""
    if _registration(root, path):
        return _registration(root, path)
    added = _git(root, "log", "--all", "--diff-filter=A", "--format=%ct", "--", path).stdout.split()
    rule = datetime.datetime.fromisoformat(SINCE).replace(tzinfo=datetime.timezone.utc).timestamp()
    return [] if added and min(map(int, added)) < rule else [f"{path} has no commit before {SINCE}"]


def findings(root: Path, claims: list, without: dict) -> tuple[list, list]:
    """``(findings, notes)``: a note for every covered row that has no record and says why, and for what a record leaves open."""
    gate, bad, notes, used = _gate(), [], [], set()
    for c in claims:
        if not covered(c):
            continue
        if not c.get("area"):
            bad.append(f"{c['id']}: has no area, so whether it is a training row is unknown")
            continue
        records = [e.split("#")[0] for e in c.get("evidence") or [] if isinstance(e, str) and RECORD.match(e.split("#")[0].rsplit("/", 1)[-1])]
        if records:
            for path in records:
                why, still = _record(gate, root, path, str(c.get("model") or ""))
                bad += [f"{c['id']}: {path} {w}" for w in why]
                notes += [f"{c['id']}: {path}: {w}" for w in still]
            continue
        entry = without.get(c["id"])
        if entry is None:
            bad.append(f"{c['id']}: a training row names no gradient record: list a grad_gate*.json in evidence (bench/common/README.md, "
                       f"\"The gradient gate\"), or say why there is none in {WITHOUT}")
            continue
        used.add(c["id"])
        why, path = (entry.get("why"), str(entry.get("registration") or "")) if isinstance(entry, dict) else (None, "")
        if why not in WHY:
            bad.append(f"{c['id']}: {WITHOUT} gives no reason of {list(WHY)}")
        elif why == BEFORE:
            bad += [f"{c['id']}: {w}" for w in _registered_before(root, path)]
        notes.append(f"{c['id']}: no record, {why}{f' ({path})' if path else ''}: {c.get('unit') or 'no unit'}")
    bad += [f"{cid}: has an entry in {WITHOUT} and needs none" for cid in sorted(set(without) - used)]
    return bad, notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    root = ap.parse_args(argv).root
    try:
        claims, _ = load_claims(root, "docs/claims.json")
        without = json.loads((root / WITHOUT).read_text(encoding="utf-8"))["rows"]
        if not isinstance(without, dict):
            raise ContractError(f"{WITHOUT}: 'rows' is not an object")
    except (ContractError, OSError, ValueError, KeyError, TypeError) as e:
        print(f"FAIL: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    bad, notes = findings(root, claims, without)
    for line in notes:
        print(f"TO REVIEW: {line}")
    for line in bad:
        print(f"FAIL: {line}")
    if not bad:
        print(f"OK: every training claim measured from {SINCE} on names a gradient record that passes, or says why it has none")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
