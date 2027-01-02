# PGX2: Paging stage 1, the successor registration of PGX (descriptive; registered before any of its runs)

Status: REGISTRATION DRAFT. It is not merged, so nothing is registered yet. Written 2026-11-06 (clock read 17:44Z).
`PGX2` is the lane's working name, not a reservation.

## Why this page exists

PGX (lane C, `bench/pgx/PREREG-pgx.md`) ended at two strikes under its registered stop:
- **`pgx-shake-1`** was a kit defect: the bake ran in the wrong interpreter. Amendment 2 fixed it.
- **`pgx-4090-1-2-1`**, the first reading box, lost the host's network mid-fetch. It STARTED, installed and fetched the
  bf16 and FP8 checkpoints. Then the GPTQ-Int4 fetch ended `httpx.ConnectError: [Errno 101] Network is unreachable`,
  and the runner exited 11 (`bench/pgx/receipts/pgx-4090-1-2-1`, committed byte-for-byte).

No reading exists. **PGX's verdict is not changed: it stays ended.** Changing a registered stop because of the outcome it
produced is what pre-registration exists to prevent. `pgx_box_end.py` still classes `pgx-4090-1-2-1` a strike, and a
test holds it there.

This page is registered after seeing those two records and no reading data. PGX2 is a new lane with its own ids and its
own strike count. It adds one rule, written in advance: how a host network failure after STARTED counts.

## What carries over, by reference and unchanged

- **PREREG-pgx.md and its Amendments 1 to 4:**
  - the question, the arms, the matched budget, the workload, the draws and passes;
  - every VOID and READ rule, the stability rule, the attribution, the readings and the predictions Q1 to Q7;
  - the tier counters and the instrument lifetimes;
  - Amendment 3's box plan: K = 2, its fit, its box pin and the `cross_host` label;
  - Amendment 4's box-end classes (a), (b), (c) and its `no_serve` stop.
  PGX2 reads them exactly as PGX would have. Its ids replace PGX's.
- **The code** is this page's merge: the same `bench/pgx` kit plus the changes listed under "The code".
- **The shakedown** is `pgx-shake-r1`, which finished 0 with `SHAKE_OK` (committed at `bench/pgx/receipts/pgx-shake-r1`).
  PGX2 runs no new shakedown box. The reason is under "Why no new shakedown".

## The ids

- The reading: **`pgx2-4090-1-2-1`** (draws 1 and 2) and **`pgx2-4090-1-2-2`** (draw 3). These are PGX's K = 2 boxes,
  unchanged.
- Retries: `pgx2-4090-r<n>-2-<i>`, with n from 1 to 3 across the lane. Each one names the box it replaces. A retry launches
  for a box that did not start (as registered) or for a host-fault box (below).
- Box 2 launches only after box 1 ends class (a), or class (b) without `no_serve`, as in Amendment 4.

## The one new rule: a host fault after STARTED

A box that STARTED and ended **rc 11** (a checkpoint fetch failed) is a **host fault, not a strike**, when its fetch log
proves a network-layer failure from this fixed list. The runner fetches bf16, FP8 and Int4 in that order and writes a
`FETCH <tag>` line to `summary.txt` after each. So:
- the failed fetch is the first tag without that line;
- no later tag's log may exist;
- that tag's `logs/fetch_<tag>.log` must hold a Python traceback whose last non-empty line **fully matches** one of these
  lines.

1. `httpx.ConnectError: [Errno 101] Network is unreachable`. Seen: it is the last line of `pgx-4090-1-2-1`'s
   `logs/fetch_int4.log`.
2. `httpx.ConnectError: [Errno -3] Temporary failure in name resolution`. The same failure's DNS form. **Not seen** as a
   final line in any receipt.
3. `httpx.ConnectTimeout: _ssl.c:999: The handshake operation timed out`, with any line number in place of 999. The TLS
   handshake to the hub timing out. The same record's retry lines show this error text. **Not seen** as a final line.

The list comes from the records first. The receipt store was searched for network errors in box-side logs. Only
`pgx-4090-1-2-1` holds a hub fetch that failed on one. The other hits are pip installs (`Connection reset by peer`, read
timeouts), not hub fetches, and none is listed. A connection reset or refusal at the hub is left off: no record shows what
its final line would be, and a guessed line would admit more than this page saw.

**Anything else is a strike, as registered.** This rule fails closed, and each case is tested:
- a network-shaped line not on the list;
- a listed line with any extra text;
- a truncated, empty, undecodable or unreadable log;
- a log with no traceback;
- a missing or out-of-order `summary.txt`;
- a later tag's log;
- every checkpoint fetched;
- any other exit code;
- a launcher that read another code.

An rc 11 without STARTED never reaches this rule: the registered pre-STARTED rules apply. The classifier is
`bench/pgx/pgx_box_end.py`, class `HOST_FAULT`, exit 14. It reads PGX2 ids only.

**Its limits:**
- **At most two host-fault boxes per lane.** The third counts as a strike.
- **Their spend is capped at USD 5.00 together**, read from their ledger rows. A host-fault box that takes that total past
  USD 5.00 counts as a strike. `pgx-4090-1-2-1` cost USD 1.13, about 14 minutes from STARTED.
- A host-fault box is retried under the next retry id. Its machine is excluded from the screen afterward.
- If box 1's machine is excluded this way, box 2 cannot be pinned to it. Box 2 then runs on another machine at once,
  labelled `cross_host`, as the registered pin rule labels a box that cannot run on box 1's machine.

## Strikes

**Strikes start at 0 for PGX2.** PGX's two strikes are PGX's. Two strikes end the lane, as before. Under Amendment 4, a
class (c) box is a strike, and so is a host fault beyond the limits above. A box refused before STARTED is not a strike.

## Budget

Each box's fit is Amendment 3's, from `pgx_schedule.py`, unchanged: box 1 52,713 s = 14.64 h, box 2 29,274 s = 8.13 h.
Its launch guard is that fit rounded **up** to 0.01 h, as PGX's reading kit did; PGX's Approved disclosed the rounding.
The worst is guard × USD 0.85 + 120 GB × USD 0.02.

| item | worst |
|---|---|
| box 1, `pgx2-4090-1-2-1` | guard 14.65 h, USD 14.85 |
| box 2, `pgx2-4090-1-2-2` | guard 8.14 h, USD 9.32 |
| the reading, K = 2 | USD 24.17 |
| host-fault boxes (at most two) | USD 5.00 together |
| boxes refused before STARTED (three retry ids, about USD 0.25 each) | USD 0.75 |
| **lane worst** | **USD 29.92**, under the USD 35 per-run cap |

The bound counts each allowance in full. In fact the three retry ids are shared, so a lane with two host faults has one
retry left for a refused box. Both boxes declare the policy's `wallclock_override` (≤ 18 h, worst ≤ USD 15).

**Launch rule:** no PGX2 box is created unless the lane's spend so far (its ledger rows) plus that box's worst is at most
USD 35. So the cap holds even if an allowance is misread.

PGX's own spend was USD 3.49: `pgx-shake-1` USD 0.96, `pgx-shake-r1` USD 1.40, `pgx-4090-1-2-1` USD 1.13. It is stated
for context and is not counted against PGX2.

## Why no new shakedown

`pgx-shake-r1` ran the staged box side on a 4090:
- the three venvs and e4b's install;
- the fetch, the bytes per expert and the K table;
- the NF4 bake;
- calibrate's `calib.json`;
- the card-clock burn;
- one lifetime per arm at 8 GB, all serving, with every counter shim on a real record.

`pgx-4090-1-2-1` then ran the reading kit's box side on another host. It reached STARTED, the installs, all three
tripwires, both box-side self-tests (`pgx_shake.py --self-test`, `rt/pgx/pgx_box.py --self-test`) and two of the three
fetches, and every step passed. PGX2 changes nothing the box runs except which run ids it accepts (below).

What no GPU has run is Amendment 3's read path: the 4 and 12 GB budgets, P3 and P4, the instrument lifetimes, the controls
and the part reduction. It has $0 evidence:
- the reducer's part mode on r1's real lifetimes;
- Amendment 4's classifier tests and the kit stubs.

A shakedown box cannot test that path more cheaply than box 1 does. Exercising it means running reading lifetimes, and a
defect there costs one strike either way. With PGX2's strikes at 0, such a defect leaves the lane able to amend and run
again. So no new shakedown box.

## The code

- `pgx_run.sh` and `pgx_drive.sh` accept `pgx2-4090-1-2-[12]` and `pgx2-4090-r[1-3]-2-[12]` as reading boxes, beside PGX's
  ids. That is one new case line each; the box derives its `BOX_SPEC` exactly as for PGX's ids.
- `pgx_schedule.py`:
  - `parse_run_id` accepts either lane's ids;
  - `run_lane` names the lane;
  - `box_ids` and `retry_id` take the lane.
  PGX's ids and outputs are unchanged.
- `pgx_box_end.py` adds `HOST_FAULT` (above) for PGX2 ids. A PGX id's rc 11 stays a strike.
- `staged-pgx.sha256` moves for `pgx_run.sh` and `pgx_schedule.py`.
- `bench/pgx/receipts/pgx-4090-1-2-1/` commits the record this rule is drawn from, byte-identical, with `SHA256SUMS`.

**The $0 tests** are in `tests/test_pgx2.py`. They start from the real record:
- its bytes match `SHA256SUMS`;
- its fetch log's sha256 is pinned;
- under its own PGX id it is still a strike;
- relabelled to a PGX2 id, the real log is a `HOST_FAULT`.

Then every fail-closed case above. Then:
- the runner and driver accept exactly both lanes' plan ids;
- this page lists the classifier's lines exactly;
- this page's budget is the schedule's.

Code mutants of the classifier were each killed. They are listed in the PR.

## Launch

As PGX's Amendment 4: one launch commit, this page's merge. A reading kit is cut from that merge and reviewed. Then comes
the maintainer's Approved, naming the commit and the kit's hash. The kit's stop counts PGX2's strikes and host faults
under this page. The kit's screen excludes a host-fault box's machine.

## Receipts

As PGX: every box's fetched files go to `bench/pgx/receipts/<run>/`, with `SHA256SUMS`. The provider's machine and
instance ids stay in the private receipt store.

## Amendment 1 (2026-11-07): a controller-side fault, from `pgx2-4090-r1-2-1`

Written 2026-11-07 after `pgx2-4090-r1-2-1`'s receipt, before any further PGX2 box. Nothing else changes: the ids, the
host-fault rule, the strikes, the budget's per-box worsts and the launch rule all stand.

**The record.** `pgx2-4090-r1-2-1` was box 1's first retry: box 1's plain id was refused rc 19 before STARTED (its hub download
measured below the floor). The retry ran for about four and a half hours and was healthy: draw 1's 21 lifetimes were done,
draw 2 was at lifetime 24 of 42, and every prompt record was clean. Then a network outage at the controller cut the
controller's own calls to the provider. The controller-side guard read the lost heartbeat as a dead controller and destroyed
the box at 12:03Z, before anything was fetched. The receipt is `ALARM`, USD 3.388. Its guard files are in
`tests/fixtures/ctlfault_pgx2_r1/`, redacted (the provider's ids stay in the private store). No lane directory came back, so
the record says nothing about the box, the host or the code under test.

Under the registered rules it is "a created box with no readable code", and the stop fails closed for a person. That is
right, and this amendment does not loosen it. It registers what such a record is, before any other box runs.

**The rule.** `bench/common/controller_fault.py` classes a box as a **controller fault** only when all five hold:
1. `guard-firing.json`: the guard fired, with `reason` exactly `heartbeat-loss`;
2. `teardown-proof.guard.json`, the guard's own proof written at the firing: its `reason` is `heartbeat-loss` and its
   evidence reads `list_after` `"UNKNOWN"` (the guard's listing right after its destroy got no answer, so the controller
   could not reach the provider then);
3. `teardown-proof.json`, the final proof: `complete` is true and its evidence reads `instance_absent` true;
4. `receipt.json`: `status` is `ALARM`;
5. no lane directory was fetched.

Anything else, an unreadable or malformed file included, is not a controller fault, and the lane's ordinary stop applies.
A heartbeat lost while the provider still answered, a stalled or crashed controller process, leaves `list_after` a list: it
is not a controller fault, and the lane stops for a person. The guard's log is not read: its network-failure lines carry no
time, and they also appear in runs with no outage.

A controller fault:
- is not a strike and not a read;
- is not a STARTED box (nothing came back, so whether it started is unknown): it is left out of the K = 2 count and the
  started-spec rule;
- is replaced under the next retry id, as a box that did not start is;
- counts its ledger spend toward the launch rule;
- happens **at most once** in the lane. A second controller fault ends the lane: the controller is then not fit to run it.

**This record.** `pgx2-4090-r1-2-1` is a controller fault under the rule (`tests/test_controller_fault.py` reads its redacted
record). It is the lane's one. Box 1's next id is `pgx2-4090-r2-2-1`, retry 2 of 3.

**Spend.** So far: `pgx2-4090-1-2-1` USD 0.019 and `pgx2-4090-r1-2-1` USD 3.388, USD 3.41 in all. The lane's worst becomes
3.41 + 14.85 (box 1) + 9.32 (box 2) + 5.00 (host faults) + 0.50 (two retry ids refused before STARTED) = **USD 33.08**, under
the USD 35 per-run cap, and the launch rule still holds the cap on the ledger's actual spend.

**The kit.** The stop reads the classifier from the launch commit (sha-pinned) and applies it before its "no readable exit
code" check. The kit is cut from this amendment's merge and approved afresh.

**Note (2026-11-08, no rule change): the cause chain of `pgx2-4090-r1-2-1`.** The record above says the guard read the lost
heartbeat as a dead controller. The full chain, read from the run's launch log and receipt: the driver held its start ssh to
the box open for the whole run (a driver defect, fixed in e4b#2181), and the outage at the controller cut it. The driver
logged "start failed" at 12:00:02Z and exited 21. The launcher refreshes its heartbeat only while the driver runs, so the
heartbeat's last write was 11:59:57Z; the launcher then began its own teardown, which could not reach the provider. The guard
fired on the stale heartbeat at 12:02:32Z and completed that teardown at 12:03:32Z. The box was healthy throughout. The five
conditions, the classifier and every rule of this amendment are unchanged, and the record is still this lane's one controller
fault. A kit cut at a launch commit after e4b#2181's merge starts the run detached, so an outage like this one no longer ends
the driver.

## Amendment 2 (2026-11-08): a part record's findings verify in any order, registered before box 2

Written 2026-11-08 after `pgx2-4090-r2-2-1`'s receipt, before box 2 or any other PGX2 box. Nothing else changes: the ids,
the host-fault rule, Amendment 1, the strikes, the budget and the launch rule all stand.

**The record.** `pgx2-4090-r2-2-1` (box 1, retry 2) ran from 2026-11-07 23:50:46Z to 2026-11-08 06:36:27Z. It ended rc 27
with a part record reading `PART_FAULTS` over draws 1 and 2. One lifetime faulted: `S4|4|1` (its counter dump is missing).
Six `token_invariance` findings are reported, all at S4, none ruling. `pgx_box_end.py` classed the box a strike:
"part_verdict.json does not verify against read/ (differs in findings)".

**The cause.** The record and the controller's re-derivation of it are equal in every field but `findings`. There they hold
the same six entries in a different order. `pgx_reduce.py` builds the list by iterating a set of (arm, budget, draw)
tuples, whose order follows Python's per-process hash seed (`PYTHONHASHSEED`). Reduced on the controller from box 1's own
`read/` under the controller's Python 3.9.6, seeds 0, 1, 2 and 3 give three different orders (seeds 1 and 3 agree), and
none of them is the box's order. Which seeds agree depends on the interpreter: under Python 3.15, seeds 0 and 3 agree. The classifier compared the two records list for list. So any box with two or more findings failed
to verify at random. Box 1's strike is an artifact of the hash seed: its record is the record of its directory.

**The rule.** `pgx_box_end.py` compares a part record's `findings` with the re-derived ones **as a multiset**: each entry as
JSON with sorted keys, the list sorted. A missing, an added, a duplicated or a changed entry still fails. Every other field
is compared exactly, and a field on one side only fails. The order of `findings` carries no meaning, and no consumer may
read one into it.

**No box-side byte changes.** The fix is on the controller only. `pgx_reduce.py` and every other staged file are unchanged
(`staged-pgx.sha256` does not move), so box 2 runs box 1's box-side bytes. No other consumer compares `findings` in
order: the reducer's own tests compare them as sets, and the kit's stop reads the class from `pgx_box_end.py`.

**This record.** Under the amended classifier, `pgx2-4090-r2-2-1` is `PART_FAULTS` (b): not a strike, and its faulted
lifetime `S4|4|1` is VOID under the registered rules. Box 1 has ended. Box 2 is `pgx2-4090-1-2-2`.

**The $0 tests** are in `tests/test_pgx2_findings_order.py`. Box 1's real part record and the controller's re-derivation are
sha-pinned in `tests/fixtures/pgx2_box1_part/` (`read/` is too large to vendor). The old comparison refuses them and the
amended one verifies them. A synthetic box with four findings is reduced box-side under seeds 0 to 3. Its records list the
findings in different orders, and each verifies under each seed. Every way a record can differ other than in order is
still a strike. Code mutants of the comparison were each killed. They are listed in the PR.

**The kit.** The stop pins the amended classifier's sha. The kit is cut from this amendment's merge and approved afresh.

## Amendment 3 (2026-11-30): controller starvation, from `pgx2-4090-r3-2-2`, registered before any further box

Written 2026-11-30 after `pgx2-4090-1-2-2`'s and `pgx2-4090-r3-2-2`'s receipts, before any further PGX2 box. The host-fault
rule, Amendments 1 and 2, the strikes, the per-box worsts and the launch rule all stand. This amendment adds one class of
record, one retry id for box 2, one pin rule and the conditions the next box launches under.

**The records.**
- `pgx2-4090-1-2-2` (box 2) was refused rc 19 before STARTED: its hub download measured 37.3 MB/s, under the 40 MB/s floor.
  As registered, that is not a strike, and the box is retried. USD 0.030.
- `pgx2-4090-r3-2-2`, the retry, was pinned to the same machine and passed the download check. Its guard was armed at
  15:55:12Z. At 16:05:15Z the controller-side guard fired on `heartbeat-loss` and destroyed the box. By the operator's
  account the box was in its installs; the record, with nothing fetched, cannot show how far it had got. The destroy was
  answered (`http` 200), the listing after it was answered and no longer held the instance, and the proof is complete. The
  launcher was not dead. Its heartbeat file holds 16:14:55Z, nine minutes and forty seconds after the firing. At that second
  it took an abort request and stopped its command, and it wrote the receipt itself at 16:15:00Z: `ALARM`, USD 0.188,
  nothing fetched. The record's files are in `tests/fixtures/ctlstarved_pgx2_r3/`, redacted (the provider's ids stay in the
  private store).

**What the record shows, and what it does not.** The guard waits `heartbeat_timeout_s`, 30 s here, for a heartbeat that the
launcher's own thread refreshes every 10 s. The record shows that the guard judged the heartbeat lost while the process that
writes it was still running:
- the heartbeat's last stamp and the receipt's `finished_at` are both later than the firing;
- the receipt records that the guard had already exited 0 while the launcher's command was still running;
- the launcher adopted the guard's proof and destroyed nothing itself.

The record **does not show why the heartbeat was late**. The operator's account is a starved controller: a load average near
27 and 18 of 19 GB of swap in use, under a backup and an indexer. The abort request carries that sentence, but neither the
launcher nor the guard writes a load or swap figure. So the class below is named for the reported cause and defined by the
evidence that the launcher was alive. The precondition at the end of this amendment makes the next record carry the figures.

**Under the registered rules.** Amendment 1 foresaw a heartbeat lost while the provider still answered: "it is not a
controller fault, and the lane stops for a person". Both happened. `controller_fault.py` answers that
`pgx2-4090-r3-2-2` is not a controller fault, and the lane stopped. This amendment registers what such a record is when the
launcher is shown alive, before any other box runs. A crashed launcher, or one whose heartbeat does not outlive the firing,
is still not excused.

**The owner's decision.** The lane stopped as Amendment 1 registered, and the record was put to the owner with this
amendment's draft. The owner's decision of 2026-11-30 is that PGX2 continues under the class this amendment registers,
once. The stop is not struck from the record: it fired, and this amendment is what follows it. Two things this amendment
does after the fact are stated here as facts, not left open:
- it defines a class out of the case Amendment 1 said stops the lane for a person, after seeing a record of that case;
- by the classifier's letter `pgx2-4090-r3-2-2` is not a controller fault, so Amendment 1's "a second controller fault
  ends the lane" does not fire. Its reason does apply: this is the second healthy box this controller destroyed. That is
  why the class is allowed once, and why the conditions below stand in front of the next box.

**The rule.** `bench/common/controller_starved.py` classes a box as a **controller starvation** only when all six hold:
1. `guard-armed.json` and `guard-firing.json` are one guard's: the same `pid` and `instance_id`; the firing's `reason` is
   exactly `heartbeat-loss`; the armed record's `heartbeat_timeout_s` is a positive number; the firing is not before the
   arming;
2. `teardown-proof.json` is that guard's proof and the only proof (no `teardown-proof.guard.json`: the launcher destroyed
   nothing itself): its `reason` is `heartbeat-loss`, its `instance_id` is the guard's, `complete` is true, and its evidence
   reads `instance_absent` true, a destroy answered with `http` 200, and `list_after` a list without the instance. The
   provider answered. That separates this class from Amendment 1's, whose `list_after` is `"UNKNOWN"`;
3. the launcher outlived the firing: `heartbeat` holds one UTC stamp at least `heartbeat_timeout_s` after the firing. The
   launcher alone writes that file, from its heartbeat thread, while its command runs;
4. `receipt.json` is the launcher's own account of that: `status` is `ALARM`; `finished_at` is at least
   `heartbeat_timeout_s` after the firing; `teardown_proof` equals `teardown-proof.json`; `environment.guard_exited_early` is
   `"0"`; and `notes` starts with the launcher's own words for a guard teardown under an abort,
   `instance torn down before the launcher's own teardown: heartbeat-loss (aborted on request by`;
5. the run was closed by an abort that fetched nothing: `abort-request.json` has `no_fetch` true, the receipt's
   `experiment_id` as its `run_id`, and an `at` from the firing to `finished_at`; `environment.abort_request` is that same
   request, and `environment.abort_fetch` reads `status` `skipped`. The request's `reason` is a person's sentence and is not
   read;
6. no lane directory was fetched.

Anything else is not a controller starvation, and the lane's ordinary stop applies. That covers every unreadable, missing or
malformed file or field, and each of these:
- a heartbeat that stops before the firing plus the guard's timeout (a dead or stalled launcher);
- a second proof (the launcher ran its own teardown);
- a listing or a destroy that was not answered (Amendment 1's class, or the stop);
- a guard that did not exit 0;
- an abort that fetched, and a fetched lane directory.

The guard's log is not read, as in Amendment 1.

**The two classes exclude each other.** A controller fault needs a guard proof whose listing did not answer. A controller
starvation needs no second proof and an answered listing. `controller_fault.py` is unchanged, byte for byte: P238's
Amendment 7 reads the same file, and kits pin it by hash. `pgx2-4090-r1-2-1` is still a controller fault and is not a
starvation; `pgx2-4090-r3-2-2` is a starvation and is not a controller fault. Tests hold all four.

A controller starvation:
- is not a strike and not a read;
- is not a STARTED box (nothing came back, so whether it started is unknown): it is left out of the K = 2 count and the
  started-spec rule;
- is replaced under the next retry id, as a box that did not start is;
- counts its ledger spend toward the launch rule;
- happens **at most once** in the lane, counted apart from Amendment 1's one controller fault, which `pgx2-4090-r1-2-1`
  used. A second record of this shape is not this class: the lane's ordinary stop applies, for a person.

**This record.** `pgx2-4090-r3-2-2` is a controller starvation under the rule (`tests/test_controller_starved.py` reads its
redacted record). It is the lane's one.

**The retry id.** The registration gave three retry ids across the lane, and all three are used: r1 by Amendment 1's
controller fault, r2 by box 1's reading, r3 by this record. This amendment registers one further id, for box 2 alone:
**`pgx2-4090-r4-2-2`**. It replaces the id this record used. The id Amendment 1's controller fault used is not given back:
Amendment 1 counted it as consumed, and that stands. Box 1 has ended and takes no further id. Box 2's next id is
`pgx2-4090-r4-2-2`, and there is no id after it.

`pgx_run.sh`, `pgx_drive.sh` and `pgx_schedule.py` accept exactly that one more id. Amendment 2 said box 2 runs box 1's
box-side bytes. After this amendment it runs them with one more `case` line in the runner and one more digit in the
schedule's id pattern, the least that an id the box accepts needs; no other box-side byte changes. `staged-pgx.sha256` moves
for those two files:

| staged file | before (box 1's bytes) | after |
|---|---|---|
| `pgx_run.sh` | `eeeb39aebab941bf4f2d9d653b8003466383225a3909636cae35f5d1d292c8fc` | `1be7a4eedadaca148202862c96f6b585c2ff33b122ef243737814a1e2e7ea487` |
| `pgx_schedule.py` | `f9e7cf57f6611fd4855106e4ec7790d2b4a04265d2d0154d8455f27093da0794` | `ae4aaba7a89987122266a630f518b8b8d1d562b395217a7943230d773f387135` |

**The pin rule.** The pin walk never pins a machine that refused rc 19 under an earlier id of the same box.
`pgx2-4090-r3-2-2` was pinned to the machine that had refused `pgx2-4090-1-2-2` four minutes before. It passed the download
check that time, but a link measured under the floor is a poor place to start a 120 GB fetch. The rule is enforced in the
kit's pin walk, on the controller: it reads each earlier id's fetched exit code, and a machine whose box ended 19 is left
out of the walk for every later id of that box. The kit is cut after this merge, so the code is the kit's, and the kit's
review checks it with a dry run that offers the refused machine first. A box 2 on another machine than box 1's is labelled
`cross_host`, as registered.

**The precondition for the next box.** This amendment excuses one starved controller, so it names what stands in the way
of the next one. The pin loop creates nothing while the controller is unhealthy. Before each create it reads, on the
controller:
- the 1-minute and the 5-minute load average (`os.getloadavg()`): each must be below the controller's logical CPU count
  (`os.cpu_count()`);
- the swap in use (`sysctl -n vm.swapusage` on macOS; `SwapTotal` minus `SwapFree` in `/proc/meminfo` on Linux): it must be
  below 2 GiB.

It reads them twice, 60 s apart, and both readings must pass. The second reading is taken immediately before the create,
not only when the loop starts: a loop that waits on the market for an hour reads again before it creates anything. A figure
that cannot be read counts as unhealthy. The two readings are written into the run's receipt directory as
`controller-health.json` before the create, so the next record shows them. The figures reported for 2026-11-30 fail both
tests.

These thresholds are registered as proposals: no capture of this controller's own readout is committed yet. The kit's
reader is not trusted until it is proven on a real capture of the controller's own `os.getloadavg()` and swap readout,
committed with the kit and read by the kit's tests. Until then the next box does not launch.

**The heartbeat condition for the next box.** The next box does not launch until one of these two holds, and the kit checks
which:
- **(a) the launcher's heartbeat change is deployed.** That change is made in the launcher's own repository and is not part
  of this page. The kit checks it by the launcher commit named in the Approved: the pin loop refuses to create under any
  other launcher commit.
- **(b) the guard's heartbeat timeout is 120 s, not 30 s.** The kit's launch manifest sets it, and the kit checks the
  evidence after arming: `guard-armed.json` must read `heartbeat_timeout_s` 120.0, or the driver stops before it starts the
  box's run. The classifier reads the timeout from that same record. A dead controller is then noticed 90 s later, which at
  USD 0.85 an hour is about USD 0.02.

**An accepted limit.** A check at the create does not cover a controller that becomes starved hours into an eight-hour box.
The wider heartbeat window covers that only in part. This amendment accepts that exposure and states it; a second starved
box is not excused (above).

All of this is enforced in the kit, on the controller, and the kit's review checks it.

**Spend.** So far: `pgx2-4090-1-2-1` USD 0.019, `pgx2-4090-r1-2-1` USD 3.388, `pgx2-4090-r2-2-1` USD 4.618,
`pgx2-4090-1-2-2` USD 0.030 and `pgx2-4090-r3-2-2` USD 0.188, USD 8.24 in all. The lane's worst becomes 8.24 + 9.32 (box 2) +
5.00 (host faults) + 0.25 (the one retry id, if it is refused before STARTED) = **USD 22.81**, under the USD 35 per-run cap,
and the launch rule still holds the cap on the ledger's actual spend. The allowances are counted in full, as in the
registration; in fact the one id is shared, so a box 2 that takes it for a host fault has no id left for a refusal.

**The kit.** The stop reads `controller_starved.py` from the launch commit (sha-pinned) and applies it after the Amendment 1
classifier and before its "no readable exit code" check. The kit is cut from this amendment's merge and approved afresh.

**The $0 tests** are in `tests/test_controller_starved.py`. They start from the real record, sha-pinned: it is a controller
starvation and not a controller fault, and Amendment 1's record is the reverse. Then each of the six conditions is broken once
on a copy of the real record, and so is every file: missing, malformed, unreadable. `tests/test_pgx2.py` holds the new id:
the runner, the driver and the schedule accept it for PGX2's box 2 and for nothing else, and they refuse r5. Code mutants of the
classifier were each killed. They are listed in the PR.
