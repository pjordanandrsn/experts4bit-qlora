# RDF: lane RDH's release-day head-to-head (0.58.1 against 0.59.0) replicated on a fast host (registered before any run)

Registered 2026-12-18 against experts4bit-qlora `3599af930f564b8e91fc20330aa241ba58c07f9b` (`main`, which carries
0.59.0, lane RDH's kit and its reading) and grouped-nf4-gemm `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (the `v0.51.0`
release commit).

- **Lane: RDF** (release-day head-to-head, fast host), named at registration. It has no P-number and changes no package
  code.
- **Issue: #2302.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class and a spend ceiling.
- **A replication.** RDF is lane RDH (`bench/rdh/RDH-PREREG.md`, its Amendment 1, `bench/rdh/RESULTS-rdh.md`; #2278) run
  again on a host whose CPU is fast, with RDH's box script, venv builder, provenance check, release proof and reducer
  staged byte for byte. Everything RDH registered holds here unless a section below names a change. Each change is
  listed in "What differs from RDH".
- **Measured code is released code:** the published wheels of experts4bit-qlora 0.58.1 and 0.59.0, each proven by its
  bytes, as in RDH.
- **How it ships** (AGENTS.md section 10): this text is frozen at the commit that adds it, pushed alone on the protected
  branch `registration/rdf` before any RDF measurement exists. The kit follows in later commits on that branch. A change
  after this commit is a dated amendment in a sibling file, pushed alone, before the run it affects. The lane ships as
  ONE pull request opened after its run, carrying this registration, its amendments, the kit, the receipts and the
  results. No default moves on this lane.

## The question

`rdh-5090-2` read, on an AMD EPYC 7742 host whose 0.58.1 step took 2.94 s (`bench/rdh/RESULTS-rdh.md`): B against A
SAME (0.9932, 0.9970), C 1.3945 / 1.3945, D 1.5578 / 1.5535, E 1.2341 / 1.2376, every arm IN_BAND.

The levers' gains move with the host. Inside 0.59.0, route-plan reuse at `moe_group=1` (B over E) read 1.2399 on RPX's
host (`bench/rpx/RESULTS-rpx.md`) and 1.2403 on RDH's, but RPR's S_L read 1.0809 on `rpr-5090-3`, a Ryzen 9 9950X host
whose flag-off step took 1.69 s (`bench/rpr/RESULTS-rpr.md`). `moe_group=4` read 1.4252 on RPX's host and 1.3945 on
RDH's, and 1.3211 on `xmb-5090-2` (`bench/xmb/RESULTS-xmb.md`, a wall that includes the optimizer step).

**Host CPU readings (`evidence_private`).** The launcher reads every host's single-thread loop before a box starts (its
host probe: `bench/common/host_facts.py`'s `cpu_loop_mops`, Python 3.11, in Mops/s). Its receipts are private; this
lane quotes three of them that have no committed source: RPX's host 18.38, RDH's 18.41 and `xmb-5090-2`'s 32.72.
`rpr-5090-1`'s 26.75 and `rpr-5090-3`'s 35.68 are in `bench/bpf/RESULTS-bpf.md`. These are the launcher's readings, not the
box's, and the two differ: lane BPH's Amendment 6 (`registration/bph`, at `5f93cf4ad`) records one host the launcher
read at 35.68 on one rental and 32.64 on a later one, where the box's single call read 28.11 (14 % below the launcher's
reading in the same rental). A host's reading moves between rentals; RDF's floor reads the rental it measures.

**On an RTX 5090 host whose single-thread loop measures at least 30.00 Mops/s on the box**, with RDH's arms, order,
segments, recipe, pins and rule otherwise unchanged:

1. **Q1 to Q4 (RDH's questions, on this host):** how does each of B, C, D and E compare with A?
2. **Q5 (new, the cross-host comparison):** for each of B, C, D and E, is the arm's ratio against A on this host larger
   than, the same as, or smaller than RDH's on its host?

The arms are RDH's (RDH-PREREG.md, "The question"): A 0.58.1; B 0.59.0 at its defaults; C `moe_group=4`; D
`moe_group=4` with `E4B_ROUTE_PLAN_REUSE=1`; E `E4B_ROUTE_PLAN_REUSE=1` at `moe_group=1`.

What is not asked: a cause for any difference between the two hosts (the boxes differ in their CPU, their memory system,
their PCIe link and their co-tenants, and RDF measures only the CPU loop); any other model, card, recipe or
`moe_group`; the stock loop; `TRAIN_ARENA`; a default; numerics beyond RDH's gross reporting.

**What "fast" means here.** The host is selected by one number, the CPU loop, read on the box before anything is
installed. RDF does not measure whether the step is GPU-bound on its host, and no verdict rests on that.

## What differs from RDH

1. **The CPU floor** (new; lane BPH's mechanism, Amendment 6, A6.1, at `5f93cf4ad`, with a higher number). Before anything is installed or
   fetched, and before the CUDA probe, the runner calls `bench/common/host_facts.py`'s `cpu_loop_mops()` three times in
   the image's Python, keeps the largest, and refuses the host with **exit 33** unless that Python is 3.11 and the reading
   is at least **30.00**. `host_facts.py` is staged byte-identical to `bench/common/host_facts.py` (its sha256 is pinned
   in `bench/rdf/staged.sha256`), and the loop runs inside that module's function, as the launcher's probe runs it (a
   copy of the loop at module level reads about half as fast). The reading, its Python and the floor go to
   `cpu_loop.json` and `summary.txt`. A host refused here has measured nothing. After the last segment, before the
   closing proofs, the runner reads the loop again the same way into `cpu_loop_post.json` (REPORTING only: a co-tenant
   that arrived during the run shows here, and no rule reads it).
   **Why 30.00 and not BPH's 26.00.** BPH lowered its floor to 26.00 because a host that the launcher read at 32.64 read
   28.11 on the box. RDF keeps 30.00 on purpose: its bands come from hosts the launcher read at 32.72 and 35.68, and RPR
   read reuse's gain at 1.2590 on a host the launcher read at 26.75 (`rpr-5090-1`, void for citation but a reading of
   the step ratio), as large as RDH's on the slow host. A
   floor at 26.00 would admit that class of host. The cost is more hosts refused, each at the price of a boot.
2. **The reducer's bands** (Q2 to Q4) are this host class's, below; Q1's band is RDH's [0.97, 1.03]. `rdf_reduce.py`
   imports RDH's reducer (`rdh_reduce.py`, staged byte-identical) and runs its `load`, `check_proofs` and `reduce` with
   the module's `BANDS` replaced by RDF's (`reduce` reads `BANDS` when it is called), then writes `"lane": "RDF"`. It has
   its own entry point (printing `RDF_VERDICT`) and its own self-test against RDF's bands; the runner runs RDH's
   self-test too, unchanged, in its own process (it checks RDH's bands, so it never runs with RDF's). It adds one VOID
   term (the CPU floor, below) and Q5.
3. **The run ids** are `rdf-5090-*` (below), with retry ids for a host refused before its first install.
4. **The box:** at most 1.05 USD/h including storage (RDH: 1.00). The host is the maintainer's choice; the box's CPU
   floor is the gate. Which hosts were tried is recorded in the launcher's receipts, not in this lane.
5. **No Hugging Face token** is staged: the checkpoint is ungated, and the manifest's command sets
   `HF_TOKEN_FILE=/dev/null`, so the driver's existing branch ("no hf token file") runs and the pulls are anonymous.
6. **Files:** `bench/rdf/rdf_run.sh` and `bench/rdf/rdf_drive.sh` are RDH's runner and driver by named substitution
   (the lane's name, the run ids, the staged pieces, the CPU floor, the reducer, and exit 33 added to the driver's
   pass-through codes, so the launcher records "command exited 33" rather than 26; 33 is not one of the codes on which
   the launcher excludes a machine); `rdf_reduce.py` is new. RDH's box,
   venv builder, provenance check, release proof and reducer are staged from `bench/rdh/` unchanged. Their record and
   log prefixes stay `RDH_`; the environment names the runner passes them stay `RDH_*`.

Unchanged from RDH: the arms; the two venvs and their pins (0.58.1's wheel and tag constants, 0.59.0's three launch
parameters with the driver's refusal of any version but 0.59.0 for a reading's run id, grouped-nf4-gemm 0.51.0, torch
2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2); both release proofs before and after the segments; the
provenance check; the tag check; the eight processes `A N N A N A A N` and the four presentations a step; the Williams
square; the stash; the 14 steps (2 warm, 12 timed); the held-out loss; the model, the recipe, the data slice and its
sha256; every refusal RDH registered, with its exit code (RTX 5090 class at 12.0, the torch pin, 120 GB free disk,
64 GiB host RAM, the lever variables, the guard fit); and the guard fit's numbers.

## The rule (`bench/rdf/rdf_reduce.py`)

RDH's rule (RDH-PREREG.md, "The rule": VOID, the ten self-pairs inside [0.97, 1.03], `S_X,h = M_A,h / M_X,h`, Direction
and Band) applies word for word, run by RDH's reducer, with these two changes:

**VOID, one more term:** `cpu_loop.json` (the reading before the install) missing or unreadable, its Python not 3.11, or
its reading below 30.00. It is one more reason in RDH's list: when any reason holds, the reading is VOID and no speed,
Q or Q5 is written. The kit's CPU rehearsal writes a stand-in `cpu_loop.json` and is held to the same term.

**The bands for `S_X,h`:**

| X | band | from | predicted |
|---|---|---|---|
| B (Q1) | **[0.97, 1.03]** | RDH's, unchanged | SAME, IN_BAND |
| C (Q2) | **[1.281, 1.361]** | XMB's S_4 = 1.3211 (`xmb-5090-2`, probe 32.72), x 0.97 and x 1.03 | FASTER, IN_BAND |
| D (Q3) | **[1.374, 1.460]** | RDH's derivation of a fast host's D from `rpr-5090-3` (S_L 1.0809, flag-off step 1.6896 s), XMB's S_4 and RPX's retention rho 0.6833: S = 1.4168 (RDH-PREREG.md, Q3's row, before its x 0.97), x 0.97 and x 1.03 | FASTER, IN_BAND |
| E (Q4) | **[1.048, 1.114]** | RPR's S_L = 1.0809 (`rpr-5090-3`, probe 35.68), x 0.97 and x 1.03 | FASTER, IN_BAND |

Each band is one earlier reading on a fast host, widened by the ±3 % drift bound on each side, each end rounded outward
to three places, and by nothing else. The borrowed readings lean low against this wall, and the bands are not widened for
it: XMB's and RPR's walls include the optimizer step and RDF's do not (RDH noted the same for its own bands); XMB's
1.3211 and RPR's 1.0809 are each the smaller of two pairs (the others read 1.3367 and 1.0872); and `rpr-5090-3` read
its own P2 UNTESTED on its self-pairs, so 1.0809 is a reading of the lever's step ratio, not a licensed one. Both hosts
also had a PCIe gen 5 x16 link, which the CPU floor does not select for. A reading outside a band is a result about
this host, ABOVE or BELOW, and never widens a band.

**Q5, the cross-host ratio** (only when the reading is VALID and its self-pairs are inside): for X in B, C, D, E and h in
1, 2, `R_X,h = S_X,h(RDF) / S_X,h(RDH)`, where `S_X,h(RDH)` is RDH's committed reading
(`bench/rdh/receipts/rdh-5090-2/verdict.json`, `Q`; held as constants in `rdf_reduce.py`, and a test checks them
against that file):

| X | `S_X,1(RDH)` | `S_X,2(RDH)` |
|---|---|---|
| B | 0.9931509301145827 | 0.9969702266541248 |
| C | 1.3944512024722029 | 1.3945186913749692 |
| D | 1.5578435680636658 | 1.5535335111038366 |
| E | 1.2340564267860092 | 1.2375671624415916 |

Each ratio of two readings carries both boxes' drift bound, so the bar is the quotient of the two: **SAME** iff both
`R_X,h` are in **[0.97 / 1.03, 1.03 / 0.97]** = [0.94175, 1.06186] (to five places; the reducer computes the ends
exactly); **SMALLER** iff both are below it; **LARGER** iff both are above it; **INCONCLUSIVE** otherwise. Q5 is UNTESTED
when Q1 to Q4 are.

## Predictions (written before any data)

**Q1 (STRICT):** SAME (IN_BAND). Nothing on B's path depends on the host beyond a few host operations per MoE call
(RDH-PREREG.md, "What differs between the releases on this path"), and those are cheaper on a faster CPU.

**Q2 to Q4 (STRICT on Direction; the Band is the prediction):** each FASTER and IN_BAND. The bands are narrow (one
reading each), so IN_BAND is less likely here than in RDH.

**Q5 (STRICT for E, the prediction for the others):**
- **E: SMALLER.** Route-plan reuse's gain is the host read, not the plan build (lane RPA, `bench/rpa/RESULTS-rpa.md`),
  and RPR read that gain smaller on its fast host: 1.0809 against RDH's mean of 1.2358 is `R` = 0.875.
- **D: SMALLER.** 1.4168 against 1.5557 is `R` = 0.911.
- **C: SAME.** 1.3211 against 1.3945 is `R` = 0.947, inside the bar by half a percent, so SMALLER is nearly as likely.
- **B: SAME.**

**REPORTING:** everything RDH reports (its "REPORTING" list, written by RDH's reducer into the same places); the CPU loop
before and after the segments; and each arm's median wall `M_X,h` beside RDH's.

**How likely each outcome is, as this lane's author judges it before the run:** among boxes that pass the CPU floor, the
reading VALID with its self-pairs inside 65 %, UNTESTED (self-pairs) 25 %, VOID 10 %. Given a VALID reading with its
self-pairs inside: Q1 SAME 85 %; Q2 FASTER 97 %, IN_BAND 45 %; Q3 FASTER 97 %, IN_BAND 40 %; Q4 FASTER 75 % (the
prediction sits 5 % above the SAME bar), IN_BAND 45 %; Q5 for E SMALLER 75 %, for D SMALLER 60 %, for C SAME 50 % and
SMALLER 40 %, for B SAME 85 %.

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing; a spare id | any ratio |
| HARNESS_ERROR (the launcher's) | nothing; a spare id, or a retry id if the box was refused before its first install | any ratio |
| a host refused by the CPU floor (exit 33) | nothing; a retry id | anything about the host beyond its loop reading |
| UNTESTED (self-pairs) | nothing about speed; the self-pairs reported; a spare id | any ratio |
| Q1 SAME | on this configuration, card and host, upgrading from 0.58.1 to 0.59.0 with every default kept changes the step's time by no more than the ±3 % drift bound, `S_B` as measured | a smaller difference; other recipes; memory |
| Q1 FASTER / SLOWER | 0.59.0 at defaults is faster / slower than 0.58.1 on this host by `S_B` as measured | a cause among the release's changes |
| Q1 INCONCLUSIVE | `S_B` stated, no direction | |
| Q2-Q4 FASTER | upgrading to 0.59.0 and turning the lever(s) on makes this step faster than 0.58.1's by `S_X` as measured, on this host | a default; other hosts |
| Q2-Q4 SAME / SLOWER / INCONCLUSIVE | `S_X` stated with its direction; SAME or SLOWER is a finding against the lever's own lane, posted on its issue | |
| Band IN_BAND | the reading agrees with the lever's earlier reading on a fast host | a narrower band |
| Band ABOVE / BELOW / SPLIT | the reading stated against the band, with this host's CPU loop | a re-run to move it |
| Q5 SMALLER / LARGER | the lever's gain over 0.58.1 on this host is smaller / larger than on RDH's host by `R_X` as measured, beyond both boxes' drift | that the CPU caused it (the hosts differ in more than their CPU); a gain on any other host |
| Q5 SAME | the two hosts' readings of the lever agree within both boxes' drift | that the gain does not depend on the host |
| Q5 INCONCLUSIVE | `R_X` stated, no direction | |
| Q5 UNTESTED (Q1 to Q4 UNTESTED or the reading VOID) | nothing | any `R_X` |

## Consequence, registered now

- **A VALID reading:** a RESULTS file, and in the same pull request a row in `docs/REPRODUCE.md`'s release-day table
  beside RDH's, quoting Q1 to Q4 with their Direction and Band and this host's CPU loop, and a sentence under the table
  stating Q5 for each lever. No claim row and no default change.
- **Q1 SLOWER:** an issue asking which change costs the time on a fast host.
- **Q2-Q4 SAME or SLOWER:** a note on the lever's issue (#2245, #2247, #2252).
- **Q5 E SAME, LARGER or INCONCLUSIVE:** a note on #2247 (route-plan reuse) with `R_E`, since its gain on a fast host
  would then not be shown to be the small one RPR read.
- **VOID or UNTESTED (self-pairs):** a spare id. Two consecutive strikes stop the lane until an amendment simplifies
  the kit. A strike is a box that started its first install and produced no VALID reading (VOID, or the launcher's
  HARNESS_ERROR). A box refused before its first install (exit 33, 41, or any other refusal listed above) is never a
  strike, even when the launcher records it as HARNESS_ERROR; two consecutive exit 41 count as one strike
  (`bench/common/README.md`, its table of outcomes and "Guard fit").

**Launch:** from the lane head on `registration/rdf` with current `main` merged in. No package-diff listing is needed
before the run: the measured code is the two published wheels, and RDH's Amendment 1 listed the diff between its base and
the v0.59.0 tag.

**The package-tree rule** (AGENTS.md section 10) does not void this run when a package change lands on `main` before the
lane's pull request merges: RDF installs no package code from the lane head. No result is cited until the lane's pull
request is on `main` with green CI.

## Runs, cost and the guards

- **Run ids:** `rdf-5090-1` is the reading; `rdf-5090-2` and `rdf-5090-3` are spares, under RDH's flicker rule. A box
  that never started, or that the box refused before its first install (the CPU floor, the card, the disk, the RAM, the
  torch pin, CUDA, the guard fit), consumes its id without being an attempt; the next launch uses the next unused retry
  id, `rdf-5090-r1` to `rdf-5090-r8`, which takes the role (the reading, or a spare) of the id it replaces and is held to
  everything that id is held to (the driver's 0.59.0 check included). The driver refuses every other id.
- **Box:** one RTX 5090, compute capability 12.0, at most **1.05 USD/h** including storage, at least 120 GB free disk and
  64 GiB host RAM (RDH's floors), the CPU loop at least 30.00 on the box.
- **Wallclock:** cap **2.5 h**, RDH's; expected under an hour on a fast host.
- **The guard fit:** RDH's numbers, unchanged (FIT 6,600 s, x 1.25 = 8,250 s, and with a 300 s boot 8,625 s <= 9,000 s).
- **Worst case per started box: 3.945 USD**, which is 2.5 h x 1.05 USD/h plus the lane's download allowance of 1.32 USD
  (66 GB, RDH's). **Worst case per box that does not start or is refused before its first install: 0.263 USD**, a
  quarter hour at 1.05 USD/h (the launcher's boot wait, 420 s, and the refusal, inside it).
- **Started-box cap: 2.** At most two boxes get past their first install. **Lane ceiling: 8 USD**, as the issue proposes.
  The id list alone would allow more (2 x 3.945 + 9 x 0.263 = 10.26 USD), so the ceiling is enforced at each launch:
  the maintainer adds the lane's recorded spend so far to 3.945 USD and launches only when the sum is at most 8 USD.
  More needs a new owner line.
- **Before any box:** the kit's CPU tests (RDH's box and reducer on a tiny model with stand-in kernels through RDF's
  runner, the CPU floor's refusal and pass, RDF's reducer and its constants against RDH's committed verdict) and the
  launcher's `--validate` on the filled manifest. No GPU pre-flight is registered.
