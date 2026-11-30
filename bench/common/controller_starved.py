#!/usr/bin/env python3
"""Controller starvation: a rented box that the CONTROLLER's own guard destroyed on a lost heartbeat while the launcher that
writes that heartbeat was still running and the provider still answered (PGX2 Amendment 3). Read from the box's receipt
directory alone; stdlib only. It sits beside ``controller_fault.py`` (PGX2 Amendment 1), which is unchanged: that class is a
controller that could not reach the provider, this one is a controller too slow to keep its own heartbeat.

The record it is drawn from is ``pgx2-4090-r3-2-2`` (2026-11-30). The guard fired on ``heartbeat-loss`` ten minutes after it
was armed and destroyed a box that was still installing; its destroy and its listing were both answered. The launcher was not
dead: it refreshed its heartbeat for nine more minutes, took an abort request, stopped its command, and wrote the receipt
itself. Such a box says nothing about the box, the host or the code under test.

    python3 controller_starved.py RUN_DIR LANE   -> "CONTROLLER_STARVED ..." (exit 0) or "NOT_CONTROLLER_STARVED: <why>" (exit 1)

A box is a controller starvation only when ALL of these hold, each read from the record (any unreadable file, any missing
field, any other shape: NOT a controller starvation, and the lane's own rules apply):

1. ``guard-armed.json`` and ``guard-firing.json`` are one guard's: the same ``pid`` and ``instance_id``; the firing's ``reason``
   is exactly ``heartbeat-loss``; the armed record's ``heartbeat_timeout_s`` is a positive number; the firing is not before
   the arming;
2. ``teardown-proof.json`` is that guard's proof and the only proof (no ``teardown-proof.guard.json``: the launcher destroyed
   nothing itself): its ``reason`` is ``heartbeat-loss``, its ``instance_id`` is the guard's, ``complete`` is true, and its
   evidence reads ``instance_absent`` true, a destroy answered with ``http`` 200, and ``list_after`` a LIST without the
   instance. The provider answered, so this is not Amendment 1's controller fault, whose ``list_after`` is ``"UNKNOWN"``;
3. the launcher outlived the firing: ``heartbeat`` holds one UTC stamp at least ``heartbeat_timeout_s`` after the firing.
   The launcher alone writes that file, from its heartbeat thread, while its command runs;
4. ``receipt.json`` is the launcher's own account of that: ``status`` is ``ALARM``; ``finished_at`` is at least
   ``heartbeat_timeout_s`` after the firing; ``teardown_proof`` equals ``teardown-proof.json`` (the launcher adopted the guard's
   proof); ``environment.guard_exited_early`` is ``"0"`` (the launcher saw its guard already exited, cleanly, while its command
   still ran); and ``notes`` starts with the launcher's own words for a guard teardown under an abort (``NOTES_PREFIX``);
5. the run was closed by an abort that fetched nothing: ``abort-request.json`` has ``no_fetch`` true, the receipt's
   ``experiment_id`` as its ``run_id``, and an ``at`` from the firing to ``finished_at``; ``environment.abort_request`` is that
   same request and ``environment.abort_fetch`` reads ``status`` ``skipped``. The request's ``reason`` is a person's sentence
   and is not read;
6. no lane directory (``RUN_DIR/<LANE>``) was fetched: a box whose directory came back is read by the lane's own rules.

What the record does NOT show, and this classifier does not claim: why the heartbeat was late (no load or swap figure is
recorded by the launcher or the guard), and whether the box had STARTED (nothing came back). The guard's log is not read.
"""
import json
import os
import re
import sys
from datetime import datetime, timedelta

NOTES_PREFIX = "instance torn down before the launcher's own teardown: heartbeat-loss (aborted on request by "
_STAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z")


class _Not(Exception):
    """One condition does not hold; its message says which."""


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _obj(v, what):
    if not isinstance(v, dict):
        raise _Not(f"{what} is not an object")
    return v


def _when(v, what):
    """A launcher UTC stamp (``YYYY-MM-DDTHH:MM:SSZ``, the whole string) as a datetime; anything else is refused."""
    if not isinstance(v, str) or not _STAMP.fullmatch(v):
        raise _Not(f"{what} is not a UTC stamp")
    try:
        return datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise _Not(f"{what} is not a UTC stamp") from None


def _embedded(v, what):
    """A JSON object the launcher stores as a string (a proof's evidence, the receipt's abort fields)."""
    if not isinstance(v, str):
        raise _Not(f"{what} is not a JSON string")
    try:
        return _obj(json.loads(v), what)
    except ValueError:
        raise _Not(f"{what} does not parse") from None


def _absent(path, what):
    """Absence permits here, so only FileNotFoundError means absent; any other error is refused."""
    try:
        os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as e:
        raise _Not(f"{what} cannot be checked ({type(e).__name__})") from None
    raise _Not(f"{what} is present")


def _check(run_dir, lane):
    try:
        armed = _json(os.path.join(run_dir, "guard-armed.json"))
        firing = _json(os.path.join(run_dir, "guard-firing.json"))
        proof = _json(os.path.join(run_dir, "teardown-proof.json"))
        abort = _json(os.path.join(run_dir, "abort-request.json"))
        receipt = _json(os.path.join(run_dir, "receipt.json"))
        with open(os.path.join(run_dir, "heartbeat"), encoding="utf-8") as f:
            beat = f.read()
    except (OSError, ValueError) as e:
        raise _Not(f"the record is unreadable ({type(e).__name__})") from None
    # 1. one guard, fired on heartbeat-loss
    armed, firing = _obj(armed, "guard-armed.json"), _obj(firing, "guard-firing.json")
    if firing.get("reason") != "heartbeat-loss":
        raise _Not(f"the guard did not fire on heartbeat-loss ({firing.get('reason')!r})")
    pid, iid = firing.get("pid"), firing.get("instance_id")
    if type(pid) is not int or not isinstance(iid, str) or not iid:
        raise _Not("the guard firing names no pid or no instance")
    if armed.get("pid") != pid or type(armed.get("pid")) is not int or armed.get("instance_id") != iid:
        raise _Not("guard-armed.json and guard-firing.json are not one guard's")
    timeout = armed.get("heartbeat_timeout_s")
    if type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
        raise _Not("guard-armed.json has no positive heartbeat_timeout_s")
    fired_at = _when(firing.get("at"), "the firing's time")
    if fired_at < _when(armed.get("at"), "the arming's time"):
        raise _Not("the guard fired before it was armed")
    alive_from = fired_at + timedelta(seconds=timeout)
    # 2. the guard's proof is the only proof, complete, with an answered destroy and an answered listing
    proof = _obj(proof, "teardown-proof.json")
    _absent(os.path.join(run_dir, "teardown-proof.guard.json"), "a second proof (teardown-proof.guard.json)")
    ev = _embedded(proof.get("evidence"), "the teardown proof's evidence")
    destroy = ev.get("destroy")
    listed = ev.get("list_after")
    if (proof.get("reason") != "heartbeat-loss" or proof.get("instance_id") != iid or proof.get("complete") is not True
            or ev.get("instance_absent") is not True or not isinstance(destroy, dict) or type(destroy.get("http")) is not int
            or destroy.get("http") != 200 or not isinstance(listed, list) or iid in listed):
        raise _Not("the teardown proof is not the guard's complete proof with an answered destroy and listing (reason "
                   "heartbeat-loss, complete, instance_absent, destroy http 200, list_after a list without the instance)")
    # 3. the launcher's heartbeat outlived the firing by the guard's own timeout
    if not beat.endswith("\n"):
        beat += "\n"
    beat_at = _when(beat[:-1], "the heartbeat")
    if beat_at < alive_from:
        raise _Not(f"the heartbeat ({beat[:-1]}) does not outlive the firing by heartbeat_timeout_s: the launcher is not "
                   "shown alive")
    # 4. the receipt is the launcher's own account
    receipt = _obj(receipt, "receipt.json")
    if receipt.get("status") != "ALARM":
        raise _Not(f"the receipt status is not ALARM ({receipt.get('status')!r})")
    finished_at = _when(receipt.get("finished_at"), "the receipt's finished_at")
    if finished_at < alive_from:
        raise _Not("the receipt was not finished after the firing: the launcher is not shown alive")
    if receipt.get("teardown_proof") != proof:
        raise _Not("the receipt's teardown_proof is not teardown-proof.json")
    env = _obj(receipt.get("environment"), "the receipt's environment")
    if env.get("guard_exited_early") != "0":
        raise _Not(f"the launcher did not record its guard exited 0 during the command ({env.get('guard_exited_early')!r})")
    notes = receipt.get("notes")
    if not isinstance(notes, str) or not notes.startswith(NOTES_PREFIX):
        raise _Not("the receipt's notes are not the launcher's for a guard teardown under an abort")
    # 5. closed by an abort that fetched nothing
    abort = _obj(abort, "abort-request.json")
    rid = receipt.get("experiment_id")
    if abort.get("no_fetch") is not True or not isinstance(rid, str) or not rid or abort.get("run_id") != rid:
        raise _Not("abort-request.json is not a no-fetch abort of this run")
    if not fired_at <= _when(abort.get("at"), "the abort's time") <= finished_at:
        raise _Not("the abort is not between the firing and the receipt")
    if _embedded(env.get("abort_request"), "the receipt's abort_request") != abort:
        raise _Not("the receipt's abort_request is not abort-request.json")
    if _embedded(env.get("abort_fetch"), "the receipt's abort_fetch").get("status") != "skipped":
        raise _Not("the abort's fetch was not skipped")
    # 6. nothing fetched
    try:
        _absent(os.path.join(run_dir, lane), f"a lane directory ({lane}/)")
    except _Not as e:
        if str(e).endswith("is present"):
            raise _Not(f"a lane directory ({lane}/) was fetched: the lane's own rules read it") from None
        raise
    return (f"guard fired heartbeat-loss at {firing['at']} and proved the instance absent with the provider answering; the "
            f"launcher's heartbeat ran to {beat[:-1]} and it wrote the receipt at {receipt['finished_at']} under a no-fetch "
            f"abort; nothing fetched")


def controller_starved(run_dir, lane):
    """(True, summary) when the six conditions hold; else (False, why). Never raises on a malformed record."""
    try:
        return True, _check(run_dir, lane)
    except _Not as e:
        return False, str(e)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError) as e:   # fail closed
        return False, f"the record is malformed ({type(e).__name__})"


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 2:
        print(__doc__.strip().splitlines()[0])
        return 2
    ok, why = controller_starved(a[0], a[1])
    print(("CONTROLLER_STARVED " if ok else "NOT_CONTROLLER_STARVED: ") + why)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
