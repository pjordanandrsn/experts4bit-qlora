"""bench/common/controller_starved.py: controller starvation (PGX2 Amendment 3), from the real record first.

The record is ``pgx2-4090-r3-2-2``'s guard, abort and heartbeat files and the receipt fields the classifier reads, redacted
(tests/fixtures/ctlstarved_pgx2_r3/README.md) and sha256-pinned. It is a controller starvation, and it is NOT Amendment 1's
controller fault; Amendment 1's record (``pgx2-4090-r1-2-1``) is still a controller fault and is NOT a starvation. Then each of
the six conditions is broken once on a copy of the real record, and each break is not a starvation; so is every unreadable,
missing or malformed file. The page states the rule as the classifier reads it."""
import hashlib
import json
import pathlib
import shutil
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench" / "common"))
import controller_fault as cf  # noqa: E402
import controller_starved as cs  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "ctlstarved_pgx2_r3"
R1 = ROOT / "tests" / "fixtures" / "ctlfault_pgx2_r1"
PINS = {"guard-armed.json": "6ce9958704abc70c4c12a3e3f6d89114abd74dd44029f12fdfed3abb5fefbd14",
        "guard-firing.json": "eb0216252b3665f39390ea6b28e69294696be74547aa6e7780a5b145b8e58b5a",
        "teardown-proof.json": "024bfc5f4d04c53ab2898b915703e603965a59fa561b8d0f51395d161a090af5",
        "abort-request.json": "54495674ffe35587081d12dabaeb9ab13a1f4691839054916ef584f3df9bdd24",
        "heartbeat": "7023d8400111b970c49fd4e9aaca0bbbd384d6bfc4628238d4e6f099ac9eeed0",
        "receipt_fields.json": "726f9016b1bdb3083285c42ec6c70a3c459fd15444495e111a469293093f7f0b"}
RECORD = ("guard-armed.json", "guard-firing.json", "teardown-proof.json", "abort-request.json", "heartbeat")
SUMMARY = ("guard fired heartbeat-loss at 2026-11-30T16:05:15Z and proved the instance absent with the provider answering; the "
           "launcher's heartbeat ran to 2026-11-30T16:14:55Z and it wrote the receipt at 2026-11-30T16:15:00Z under a no-fetch "
           "abort; nothing fetched")


def _run_dir(tmp_path, lane_dir=None):
    """The record as a receipt directory (receipt.json from the fields the classifier reads)."""
    d = tmp_path / "pgx2-4090-r3-2-2"
    d.mkdir()
    for name in RECORD:
        shutil.copy(FIX / name, d / name)
    shutil.copy(FIX / "receipt_fields.json", d / "receipt.json")
    if lane_dir:
        (d / lane_dir).mkdir()
    return d


def _r1_dir(tmp_path):
    d = tmp_path / "pgx2-4090-r1-2-1"
    d.mkdir()
    for name in ("guard-firing.json", "teardown-proof.guard.json", "teardown-proof.json"):
        shutil.copy(R1 / name, d / name)
    shutil.copy(R1 / "receipt_status.json", d / "receipt.json")
    return d


# ---------------------------------------------------------------- the real records
def test_the_fixtures_are_the_redacted_record():
    assert sorted(p.name for p in FIX.iterdir()) == sorted([*PINS, "README.md"])
    for name, sha in PINS.items():
        b = (FIX / name).read_bytes()
        assert hashlib.sha256(b).hexdigest() == sha, name
        assert b"\r" not in b, name
    counts = {name: ((FIX / name).read_bytes().count(b"INSTANCE"), (FIX / name).read_bytes().count(b"OPERATOR")) for name in PINS}
    assert counts == {"guard-armed.json": (1, 0), "guard-firing.json": (1, 0), "teardown-proof.json": (2, 0),
                      "abort-request.json": (0, 1), "heartbeat": (0, 0), "receipt_fields.json": (2, 2)}
    readme = (FIX / "README.md").read_text(encoding="utf-8")
    for name in PINS:
        assert f"`{name}`" in readme, name
    for term in ("`pgx2-4090-r3-2-2`", "2026-11-30", "`INSTANCE`", "`OPERATOR`", "byte for byte"):
        assert term in readme, term


def test_the_receipt_projection_is_canonical_and_holds_only_what_is_read():
    raw = (FIX / "receipt_fields.json").read_bytes()
    rec = json.loads(raw.decode("utf-8"))
    assert (json.dumps(rec, indent=1, sort_keys=True) + "\n").encode("utf-8") == raw
    assert sorted(rec) == ["environment", "experiment_id", "finished_at", "notes", "status", "teardown_proof"]
    assert sorted(rec["environment"]) == ["abort_fetch", "abort_request", "guard_exited_early"]


@pytest.mark.parametrize("lane", ["pgx", "p238"])
def test_the_real_record_is_a_controller_starvation(tmp_path, lane):
    ok, why = cs.controller_starved(str(_run_dir(tmp_path)), lane)
    assert ok, why
    assert why == SUMMARY


def test_the_real_record_is_not_amendment_1s_controller_fault(tmp_path):
    d = _run_dir(tmp_path)
    ok, why = cf.controller_fault(str(d), "pgx")
    assert not ok and why == "the record is unreadable (FileNotFoundError)"       # it has no teardown-proof.guard.json
    shutil.copy(d / "teardown-proof.json", d / "teardown-proof.guard.json")       # and its one proof would not pass as one
    ok, why = cf.controller_fault(str(d), "pgx")
    assert not ok and "provider unreachable" in why and "instance absent" not in why


def test_amendment_1s_record_is_still_a_controller_fault_and_not_a_starvation(tmp_path):
    d = _r1_dir(tmp_path)
    ok, why = cf.controller_fault(str(d), "pgx")
    assert ok and why.startswith("guard fired heartbeat-loss at 2026-11-07T12:02:32Z; its listing after the destroy did not answer")
    ok, why = cs.controller_starved(str(d), "pgx")
    assert not ok and why == "the record is unreadable (FileNotFoundError)"


def test_no_record_is_both(tmp_path):
    """The two classes exclude each other on the proof alone: a fault needs a guard proof whose listing did not answer, a
    starvation needs no second proof and an answered listing. r1's proofs dropped into r3's directory make neither."""
    d = _run_dir(tmp_path)
    for name in ("teardown-proof.guard.json", "teardown-proof.json"):
        shutil.copy(R1 / name, d / name)
    assert not cs.controller_starved(str(d), "pgx")[0]
    ok, why = cf.controller_fault(str(d), "pgx")
    assert ok                                             # r1's proofs with an ALARM receipt and a heartbeat-loss firing
    assert cs.controller_starved(str(d), "pgx")[1] == "a second proof (teardown-proof.guard.json) is present"


# ---------------------------------------------------------------- each condition, broken once on the real record
def _edit_json(d, name, fn):
    p = d / name
    v = json.loads(p.read_text(encoding="utf-8"))
    fn(v)                                           # edits v in place; whatever it returns (a popped value) is ignored
    p.write_text(json.dumps(v), encoding="utf-8")


def _evidence(v, **kw):
    e = json.loads(v["evidence"])
    for k, x in kw.items():
        if x is _DROP:
            e.pop(k)
        else:
            e[k] = x
    v["evidence"] = json.dumps(e)


def _proof(d, fn):
    """Edit the proof and keep the receipt's copy equal to it, so only the edited clause can refuse."""
    _edit_json(d, "teardown-proof.json", fn)
    proof = json.loads((d / "teardown-proof.json").read_text(encoding="utf-8"))
    _edit_json(d, "receipt.json", lambda r: r.update(teardown_proof=proof))


def _abort(d, fn):
    """Edit the abort request and keep the receipt's copy equal to it."""
    _edit_json(d, "abort-request.json", fn)
    req = json.loads((d / "abort-request.json").read_text(encoding="utf-8"))
    _edit_json(d, "receipt.json", lambda r: r["environment"].update(abort_request=json.dumps(req, sort_keys=True)))


def _env(d, **kw):
    _edit_json(d, "receipt.json", lambda r: r["environment"].update(**kw))


_DROP = object()
ONE_GUARD = "not one guard's"
PROOF = "not the guard's complete proof"
BREAKS = {
    # 1. one guard, fired on heartbeat-loss
    "the guard fired on another reason": (lambda d: _edit_json(d, "guard-firing.json", lambda v: v.update(reason="wallclock")),
                                         "did not fire on heartbeat-loss ('wallclock')"),
    "the guard firing has no reason": (lambda d: _edit_json(d, "guard-firing.json", lambda v: v.pop("reason")),
                                      "did not fire on heartbeat-loss (None)"),
    "the guard firing is not an object": (lambda d: (d / "guard-firing.json").write_text("[]", encoding="utf-8"),
                                         "guard-firing.json is not an object"),
    "the armed record is not an object": (lambda d: (d / "guard-armed.json").write_text("7", encoding="utf-8"),
                                         "guard-armed.json is not an object"),
    "the firing names no pid": (lambda d: _edit_json(d, "guard-firing.json", lambda v: v.pop("pid")), "names no pid"),
    "the firing's pid is a bool": (lambda d: _edit_json(d, "guard-firing.json", lambda v: v.update(pid=True)), "names no pid"),
    "the firing names no instance": (lambda d: _edit_json(d, "guard-firing.json", lambda v: v.update(instance_id="")), "names no pid"),
    "another guard's pid armed": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(pid=98907)), ONE_GUARD),
    "another instance was armed": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(instance_id="OTHER")), ONE_GUARD),
    "the armed pid is a float": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(pid=98906.0)), ONE_GUARD),
    "no heartbeat timeout": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.pop("heartbeat_timeout_s")), "no positive heartbeat_timeout_s"),
    "a zero heartbeat timeout": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(heartbeat_timeout_s=0)), "no positive heartbeat_timeout_s"),
    "a negative heartbeat timeout": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(heartbeat_timeout_s=-30.0)), "no positive heartbeat_timeout_s"),
    "a boolean heartbeat timeout": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(heartbeat_timeout_s=True)), "no positive heartbeat_timeout_s"),
    "a string heartbeat timeout": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(heartbeat_timeout_s="30.0")), "no positive heartbeat_timeout_s"),
    "an infinite heartbeat timeout": (lambda d: (d / "guard-armed.json").write_text(
        (d / "guard-armed.json").read_text(encoding="utf-8").replace("30.0", "Infinity"), encoding="utf-8"), "no positive heartbeat_timeout_s"),
    "a NaN heartbeat timeout": (lambda d: (d / "guard-armed.json").write_text(
        (d / "guard-armed.json").read_text(encoding="utf-8").replace("30.0", "NaN"), encoding="utf-8"), "no positive heartbeat_timeout_s"),
    "a timeout no clock can add": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(heartbeat_timeout_s=1e300)), "malformed (OverflowError)"),
    "the firing has no time": (lambda d: _edit_json(d, "guard-firing.json", lambda v: v.pop("at")), "the firing's time is not a UTC stamp"),
    "the firing's time has a trailing newline": (lambda d: _edit_json(d, "guard-firing.json", lambda v: v.update(at=v["at"] + "\n")),
                                                "the firing's time is not a UTC stamp"),
    "the firing's time is not a date": (lambda d: _edit_json(d, "guard-firing.json", lambda v: v.update(at="2026-13-41T16:05:15Z")),
                                       "the firing's time is not a UTC stamp"),
    "the arming has no time": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.pop("at")), "the arming's time is not a UTC stamp"),
    "the guard fired before it was armed": (lambda d: _edit_json(d, "guard-armed.json", lambda v: v.update(at="2026-11-30T16:05:16Z")),
                                           "fired before it was armed"),
    # 2. the guard's proof: the only one, complete, answered
    "the provider did not answer the listing (Amendment 1's shape)": (lambda d: _proof(d, lambda v: _evidence(v, list_after="UNKNOWN")), PROOF),
    "the proof has no list_after": (lambda d: _proof(d, lambda v: _evidence(v, list_after=_DROP)), PROOF),
    "the instance is still listed": (lambda d: _proof(d, lambda v: _evidence(v, list_after=["INSTANCE"])), PROOF),
    "the instance is not shown absent": (lambda d: _proof(d, lambda v: _evidence(v, instance_absent=False)), PROOF),
    "instance_absent is 1, not true": (lambda d: _proof(d, lambda v: _evidence(v, instance_absent=1)), PROOF),
    "the destroy was not answered 200": (lambda d: _proof(d, lambda v: _evidence(v, destroy={"http": 500})), PROOF),
    "the destroy's http is a string": (lambda d: _proof(d, lambda v: _evidence(v, destroy={"http": "200"})), PROOF),
    "the destroy's http is true": (lambda d: _proof(d, lambda v: _evidence(v, destroy={"http": True})), PROOF),
    "the destroy's http is 200.0": (lambda d: _proof(d, lambda v: _evidence(v, destroy={"http": 200.0})), PROOF),
    "the destroy is not an object": (lambda d: _proof(d, lambda v: _evidence(v, destroy=[200])), PROOF),
    "the proof records no destroy": (lambda d: _proof(d, lambda v: _evidence(v, destroy=_DROP)), PROOF),
    "the proof is not complete": (lambda d: _proof(d, lambda v: v.update(complete=False)), PROOF),
    "complete is 1, not true": (lambda d: _proof(d, lambda v: v.update(complete=1)), PROOF),
    "the proof names another reason": (lambda d: _proof(d, lambda v: v.update(reason="completion")), PROOF),
    "the proof is another instance's": (lambda d: _proof(d, lambda v: v.update(instance_id="OTHER")), PROOF),
    "the proof has no evidence": (lambda d: _proof(d, lambda v: v.pop("evidence")), "evidence is not a JSON string"),
    "the proof's evidence does not parse": (lambda d: _proof(d, lambda v: v.update(evidence="{not json")), "evidence does not parse"),
    "the proof's evidence is not an object": (lambda d: _proof(d, lambda v: v.update(evidence="[]")), "evidence is not an object"),
    "the proof's evidence is an object, not a string": (lambda d: _proof(d, lambda v: v.update(evidence=json.loads(v["evidence"]))),
                                                       "evidence is not a JSON string"),
    "the proof is not an object": (lambda d: (d / "teardown-proof.json").write_text("[]", encoding="utf-8"), "teardown-proof.json is not an object"),
    "a second proof exists (the launcher ran its own teardown)": (
        lambda d: shutil.copy(d / "teardown-proof.json", d / "teardown-proof.guard.json"), "a second proof (teardown-proof.guard.json) is present"),
    # 3. the heartbeat outlived the firing by the timeout
    "the heartbeat stopped before the firing (a dead launcher)": (lambda d: (d / "heartbeat").write_text("2026-11-30T16:04:40Z", encoding="utf-8"),
                                                                 "the launcher is not shown alive"),
    "the heartbeat stopped at the firing": (lambda d: (d / "heartbeat").write_text("2026-11-30T16:05:15Z", encoding="utf-8"),
                                           "the launcher is not shown alive"),
    "the heartbeat is one second short of the timeout": (lambda d: (d / "heartbeat").write_text("2026-11-30T16:05:44Z", encoding="utf-8"),
                                                        "the launcher is not shown alive"),
    "the heartbeat is empty": (lambda d: (d / "heartbeat").write_text("", encoding="utf-8"), "the heartbeat is not a UTC stamp"),
    "the heartbeat has two lines": (lambda d: (d / "heartbeat").write_text("2026-11-30T16:14:55Z\n2026-11-30T16:14:56Z\n", encoding="utf-8"),
                                   "the heartbeat is not a UTC stamp"),
    "the heartbeat has a blank second line": (lambda d: (d / "heartbeat").write_text("2026-11-30T16:14:55Z\n\n", encoding="utf-8"),
                                             "the heartbeat is not a UTC stamp"),
    "the heartbeat has no Z": (lambda d: (d / "heartbeat").write_text("2026-11-30T16:14:55", encoding="utf-8"), "the heartbeat is not a UTC stamp"),
    "the heartbeat is an epoch": (lambda d: (d / "heartbeat").write_text("1795882495", encoding="utf-8"), "the heartbeat is not a UTC stamp"),
    "the heartbeat is not text": (lambda d: (d / "heartbeat").write_bytes(b"\xff\xfe"), "the record is unreadable (UnicodeDecodeError)"),
    # 4. the receipt is the launcher's own account
    "the receipt status is not ALARM": (lambda d: _edit_json(d, "receipt.json", lambda v: v.update(status="ABORTED")), "not ALARM ('ABORTED')"),
    "the receipt has no status": (lambda d: _edit_json(d, "receipt.json", lambda v: v.pop("status")), "not ALARM (None)"),
    "the receipt is not an object": (lambda d: (d / "receipt.json").write_text("[]", encoding="utf-8"), "receipt.json is not an object"),
    "the receipt has no finished_at": (lambda d: _edit_json(d, "receipt.json", lambda v: v.pop("finished_at")), "finished_at is not a UTC stamp"),
    "the receipt was finished at the firing": (lambda d: (_edit_json(d, "receipt.json", lambda v: v.update(finished_at="2026-11-30T16:05:16Z"))),
                                              "the receipt was not finished after the firing"),
    "the receipt carries another proof": (lambda d: _edit_json(d, "receipt.json", lambda v: v["teardown_proof"].update(at="2026-11-30T16:05:17Z")),
                                         "teardown_proof is not teardown-proof.json"),
    "the receipt carries no proof": (lambda d: _edit_json(d, "receipt.json", lambda v: v.pop("teardown_proof")), "teardown_proof is not teardown-proof.json"),
    "the receipt has no environment": (lambda d: _edit_json(d, "receipt.json", lambda v: v.pop("environment")), "environment is not an object"),
    "the launcher did not see its guard exit": (lambda d: _edit_json(d, "receipt.json", lambda v: v["environment"].pop("guard_exited_early")),
                                               "did not record its guard exited 0 during the command (None)"),
    "the guard crashed (exit 1)": (lambda d: _env(d, guard_exited_early="1"), "did not record its guard exited 0 during the command ('1')"),
    "guard_exited_early is the number 0": (lambda d: _env(d, guard_exited_early=0), "did not record its guard exited 0 during the command (0)"),
    "the notes are a plain abort's": (lambda d: _edit_json(d, "receipt.json", lambda v: v.update(notes="aborted on request by OPERATOR: x; command stopped (rc -15)")),
                                     "notes are not the launcher's"),
    "the notes name another teardown reason": (lambda d: _edit_json(d, "receipt.json", lambda v: v.update(notes=v["notes"].replace("heartbeat-loss (aborted", "wallclock (aborted", 1))),
                                              "notes are not the launcher's"),
    "the notes are without an abort": (lambda d: _edit_json(d, "receipt.json", lambda v: v.update(notes="instance torn down before the launcher's own teardown: heartbeat-loss")),
                                      "notes are not the launcher's"),
    "the notes are a guard teardown with no abort in them": (
        lambda d: _edit_json(d, "receipt.json", lambda v: v.update(
            notes="instance torn down before the launcher's own teardown: heartbeat-loss (command exited 19)")),
        "notes are not the launcher's"),
    "the notes are missing": (lambda d: _edit_json(d, "receipt.json", lambda v: v.pop("notes")), "notes are not the launcher's"),
    # 5. closed by an abort that fetched nothing
    "the abort asked for a fetch": (lambda d: _abort(d, lambda v: (v.pop("no_fetch"), v.update(fetch={"dir": "pgx"}))[0] and None),
                                   "not a no-fetch abort of this run"),
    "no_fetch is 1, not true": (lambda d: _abort(d, lambda v: v.update(no_fetch=1)), "not a no-fetch abort of this run"),
    "the abort names another run": (lambda d: _abort(d, lambda v: v.update(run_id="pgx2-4090-1-2-2")), "not a no-fetch abort of this run"),
    "the receipt names no run": (lambda d: _edit_json(d, "receipt.json", lambda v: v.pop("experiment_id")), "not a no-fetch abort of this run"),
    "neither the receipt nor the abort names a run": (
        lambda d: (_edit_json(d, "receipt.json", lambda v: v.pop("experiment_id")), _abort(d, lambda v: v.pop("run_id") and None)),
        "not a no-fetch abort of this run"),
    "the run id is not a string": (
        lambda d: (_edit_json(d, "receipt.json", lambda v: v.update(experiment_id=7)), _abort(d, lambda v: v.update(run_id=7))),
        "not a no-fetch abort of this run"),
    "the abort is not an object": (lambda d: (d / "abort-request.json").write_text("[]", encoding="utf-8"), "abort-request.json is not an object"),
    "the abort came before the firing": (lambda d: _abort(d, lambda v: v.update(at="2026-11-30T16:05:14Z")), "not between the firing and the receipt"),
    "the abort came after the receipt": (lambda d: _abort(d, lambda v: v.update(at="2026-11-30T16:15:01Z")), "not between the firing and the receipt"),
    "the abort has no time": (lambda d: _abort(d, lambda v: v.pop("at")), "the abort's time is not a UTC stamp"),
    "the receipt records another abort": (lambda d: _edit_json(d, "abort-request.json", lambda v: v.update(reason="another")),
                                         "abort_request is not abort-request.json"),
    "the receipt records no abort": (lambda d: _edit_json(d, "receipt.json", lambda v: v["environment"].pop("abort_request")),
                                    "abort_request is not a JSON string"),
    "the receipt's abort does not parse": (lambda d: _env(d, abort_request="{"), "abort_request does not parse"),
    "the abort fetched the lane's records": (lambda d: _env(d, abort_fetch=json.dumps({"status": "ok"})), "fetch was not skipped"),
    "the abort's fetch is not recorded": (lambda d: _edit_json(d, "receipt.json", lambda v: v["environment"].pop("abort_fetch")),
                                         "abort_fetch is not a JSON string"),
    "the abort's fetch is not an object": (lambda d: _env(d, abort_fetch="[]"), "abort_fetch is not an object"),
}


@pytest.mark.parametrize("case", sorted(BREAKS))
def test_each_condition_broken_is_not_a_controller_starvation(tmp_path, case):
    d = _run_dir(tmp_path)
    assert cs.controller_starved(str(d), "pgx")[0]                 # the copy starts as the real record
    breaker, said = BREAKS[case]
    breaker(d)
    ok, why = cs.controller_starved(str(d), "pgx")
    assert not ok and said in why, (case, why)


def test_the_edit_helpers_alone_leave_the_record_a_starvation(tmp_path):
    """The break helpers rewrite files (compact JSON, a re-serialised proof and abort): that alone must not be what refuses."""
    d = _run_dir(tmp_path)
    _proof(d, lambda v: None)
    _abort(d, lambda v: None)
    _env(d)
    for name in ("guard-armed.json", "guard-firing.json"):
        _edit_json(d, name, lambda v: None)
    ok, why = cs.controller_starved(str(d), "pgx")
    assert ok and why == SUMMARY


@pytest.mark.parametrize("beat,ok_want", [("2026-11-30T16:05:45Z", True), ("2026-11-30T16:05:45Z\n", True),
                                          ("2026-11-30T16:14:55Z\n", True), ("2026-11-30T16:05:44Z\n", False)])
def test_the_heartbeat_bound_is_the_firing_plus_the_guards_own_timeout(tmp_path, beat, ok_want):
    d = _run_dir(tmp_path)
    (d / "heartbeat").write_bytes(beat.encode("utf-8"))
    assert cs.controller_starved(str(d), "pgx")[0] is ok_want
    _edit_json(d, "guard-armed.json", lambda v: v.update(heartbeat_timeout_s=31))          # a longer window moves the bound
    assert cs.controller_starved(str(d), "pgx")[0] is (ok_want and beat.startswith("2026-11-30T16:14:55Z"))


def test_the_listing_may_hold_other_instances(tmp_path):
    """list_after is the listing the absence was observed in: other boxes on the account do not change the class."""
    d = _run_dir(tmp_path)
    _proof(d, lambda v: _evidence(v, list_after=["PEER-A", "PEER-B"]))
    assert cs.controller_starved(str(d), "pgx")[0]


@pytest.mark.parametrize("lane", ["pgx", "p238"])
def test_a_fetched_lane_directory_is_read_by_the_lane(tmp_path, lane):
    ok, why = cs.controller_starved(str(_run_dir(tmp_path, lane_dir=lane)), lane)
    assert not ok and why == f"a lane directory ({lane}/) was fetched: the lane's own rules read it"


def test_a_lane_file_counts_as_fetched(tmp_path):
    d = _run_dir(tmp_path)
    (d / "pgx").write_text("", encoding="utf-8")
    assert not cs.controller_starved(str(d), "pgx")[0]


@pytest.mark.parametrize("target,said", [("pgx", "a lane directory (pgx/) cannot be checked (PermissionError)"),
                                         ("teardown-proof.guard.json", "a second proof (teardown-proof.guard.json) cannot be checked (PermissionError)")])
def test_an_uncheckable_absence_is_not_a_controller_starvation(tmp_path, monkeypatch, target, said):
    d = _run_dir(tmp_path)
    real = cs.os.lstat

    def lstat(path, *a, **k):
        if str(path).endswith(target):
            raise PermissionError(13, "Permission denied", path)
        return real(path, *a, **k)

    monkeypatch.setattr(cs.os, "lstat", lstat)
    ok, why = cs.controller_starved(str(d), "pgx")
    assert not ok and why == said


@pytest.mark.parametrize("missing", [*RECORD, "receipt.json"])
def test_a_missing_file_is_not_a_controller_starvation(tmp_path, missing):
    d = _run_dir(tmp_path)
    (d / missing).unlink()
    ok, why = cs.controller_starved(str(d), "pgx")
    assert not ok and why == "the record is unreadable (FileNotFoundError)"


@pytest.mark.parametrize("name", [n for n in (*RECORD, "receipt.json") if n != "heartbeat"])
def test_a_malformed_file_is_not_a_controller_starvation(tmp_path, name):
    d = _run_dir(tmp_path)
    (d / name).write_text("{", encoding="utf-8")
    ok, why = cs.controller_starved(str(d), "pgx")
    assert not ok and why == "the record is unreadable (JSONDecodeError)"


@pytest.mark.parametrize("name", [*RECORD, "receipt.json"])
def test_an_unreadable_file_is_not_a_controller_starvation(tmp_path, monkeypatch, name):
    d = _run_dir(tmp_path)
    real = open

    def refuse(path, *a, **k):
        if str(path).endswith(name):
            raise PermissionError(13, "Permission denied", path)
        return real(path, *a, **k)

    monkeypatch.setattr("builtins.open", refuse)
    ok, why = cs.controller_starved(str(d), "pgx")
    assert not ok and why == "the record is unreadable (PermissionError)"


def test_a_deeply_nested_record_fails_closed(tmp_path):
    d = _run_dir(tmp_path)
    _env(d, abort_request="[" * 100000 + "]" * 100000)
    ok, why = cs.controller_starved(str(d), "pgx")
    assert not ok and ("malformed (RecursionError)" in why or "does not parse" in why or "not an object" in why), why


def test_the_command_line(tmp_path, capsys):
    d = _run_dir(tmp_path)
    assert cs.main([str(d), "pgx"]) == 0 and capsys.readouterr().out == "CONTROLLER_STARVED " + SUMMARY + "\n"
    assert cs.main([str(d)]) == 2 and capsys.readouterr().out.startswith("Controller starvation")
    (d / "pgx").mkdir()
    assert cs.main([str(d), "pgx"]) == 1 and capsys.readouterr().out.startswith("NOT_CONTROLLER_STARVED: a lane directory")


# ---------------------------------------------------------------- the page
HEADING = "## Amendment 3 (2026-11-30): controller starvation, from `pgx2-4090-r3-2-2`, registered before any further box"


def _amendment():
    text = (ROOT / "bench" / "pgx" / "PREREG-pgx2.md").read_text(encoding="utf-8")
    assert text.count(HEADING) == 1
    assert text.index(HEADING) > text.index("## Amendment 2 (2026-11-08)")
    return " ".join(text[text.index(HEADING):].split())


def test_the_page_registers_the_rule_as_the_classifier_reads_it():
    am = _amendment()
    for term in ("`bench/common/controller_starved.py`", "only when all six hold",
                 "the same `pid` and `instance_id`", "`reason` is exactly `heartbeat-loss`", "`heartbeat_timeout_s` is a positive number",
                 "no `teardown-proof.guard.json`", "`complete` is true", "`instance_absent` true", "`http` 200",
                 "`list_after` a list without the instance",
                 "`heartbeat` holds one UTC stamp at least `heartbeat_timeout_s` after the firing",
                 "`status` is `ALARM`", "`finished_at` is at least `heartbeat_timeout_s` after the firing",
                 "`teardown_proof` equals `teardown-proof.json`", "`environment.guard_exited_early` is `\"0\"`",
                 f"`{cs.NOTES_PREFIX.strip()}`",
                 "`no_fetch` true", "`environment.abort_fetch` reads `status` `skipped`", "is not read",
                 "no lane directory was fetched",
                 "is not a strike and not a read", "is not a STARTED box", "**at most once**", "counted apart from",
                 "the lane's ordinary stop applies", "does not show why the heartbeat was late",
                 "after the Amendment 1 classifier and before its \"no readable exit code\" check"):
        assert term in am, term


def test_the_page_states_the_records_own_figures():
    am = _amendment()
    firing = json.loads((FIX / "guard-firing.json").read_text(encoding="utf-8"))
    armed = json.loads((FIX / "guard-armed.json").read_text(encoding="utf-8"))
    rec = json.loads((FIX / "receipt_fields.json").read_text(encoding="utf-8"))
    beat = (FIX / "heartbeat").read_text(encoding="utf-8")
    for stamp in (armed["at"], firing["at"], beat, rec["finished_at"]):
        assert stamp[11:19] + "Z" in am, stamp
    assert f"{armed['heartbeat_timeout_s']:g} s" in am
    assert sorted(set(am.count(x) > 0 for x in ("INSTANCE", "OPERATOR"))) == [False]       # the page names neither placeholder


def test_the_page_states_the_spend_and_the_lane_worst():
    am = _amendment()
    spent = {"pgx2-4090-1-2-1": 0.019, "pgx2-4090-r1-2-1": 3.388, "pgx2-4090-r2-2-1": 4.618, "pgx2-4090-1-2-2": 0.030,
             "pgx2-4090-r3-2-2": 0.188}
    for rid, usd in spent.items():
        assert f"`{rid}` USD {usd:.3f}" in am, rid
    total = round(sum(spent.values()), 2)
    assert f"USD {total:.2f} in all" in am
    worst = total + 9.32 + 5.00 + 1 * 0.25
    assert f"= **USD {worst:.2f}**, under the USD 35 per-run cap" in am and worst < 35
    assert f"{total:.2f} + 9.32 (box 2) + 5.00 (host faults) + 0.25 (the one retry id, if it is refused before STARTED)" in am


def test_the_page_registers_one_retry_id_and_the_staged_hashes_before_and_after():
    am = _amendment()
    assert "**`pgx2-4090-r4-2-2`**" in am and "there is no id after it" in am and "is not given back" in am
    assert "r5" not in am.replace("refuse r5", "")                       # no fifth id anywhere but the tests' refusal of it
    before = {"pgx_run.sh": "eeeb39aebab941bf4f2d9d653b8003466383225a3909636cae35f5d1d292c8fc",
              "pgx_schedule.py": "f9e7cf57f6611fd4855106e4ec7790d2b4a04265d2d0154d8455f27093da0794"}
    pgx = ROOT / "bench" / "pgx"
    staged = dict(reversed(ln.split(None, 1)) for ln in (pgx / "staged-pgx.sha256").read_text(encoding="utf-8").splitlines())
    for name, old in before.items():
        now = hashlib.sha256((pgx / name).read_bytes()).hexdigest()
        assert staged[name] == now != old, name
        assert f"| `{name}` | `{old}` | `{now}` |" in am, name
    moved = sorted(n for n in staged if n in before)
    assert moved == sorted(before)
    # nothing else staged moved: every other row is main's at the amendment's base (the two above are the only edits)
    assert sum(1 for n in staged if n not in before) == len(staged) - 2


def test_the_page_registers_the_next_boxs_conditions():
    am = _amendment()
    for term in ("The pin walk never pins a machine that refused rc 19 under an earlier id of the same box",
                 "each must be below the controller's logical CPU count", "it must be below 2 GiB",
                 "twice, 60 s apart, and both readings must pass", "taken immediately before the create, not only when the loop starts",
                 "A figure that cannot be read counts as unhealthy", "`controller-health.json`",
                 "registered as proposals", "proven on a real capture of the controller's own",
                 "Until then the next box does not launch",
                 "The next box does not launch until one of these two holds, and the kit checks which",
                 "the launcher's heartbeat change is deployed", "the pin loop refuses to create under any other launcher commit",
                 "`guard-armed.json` must read `heartbeat_timeout_s` 120.0", "**An accepted limit.**",
                 "does not cover a controller that becomes starved hours into an eight-hour box"):
        assert term in am, term
