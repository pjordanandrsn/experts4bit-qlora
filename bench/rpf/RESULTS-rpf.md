# RPF, void for citation: route-plan reuse speeds up the layer-major step on OLMoE and on Mixtral (P2 LICENSED for each), with the same bytes (P1, P4 and P5 HELD)

Registered in [`RPF-PREREG.md`](RPF-PREREG.md), [Amendment 1](RPF-PREREG-AMENDMENT-1.md) and
[Amendment 2](RPF-PREREG-AMENDMENT-2.md); the work item is #2258. The flag under test is `E4B_ROUTE_PLAN_REUSE`
(opt-in), on `main` since #2248. Each document is alone in its commit on the protected branch `registration/rpf`, and
all three were there before the first box.

**All three boxes' readings are void for citation (corrected 2026-12-24, #2340).** The reason is AGENTS.md section 10,
as it stood when this lane merged: when a lane's change "merges with different package code than the box installed, the
run is void and is re-run". This lane's registration has no such clause of its own. The boxes installed package tree
`47e45d01`. When the lane merged (`8796d61a`), `main`'s was `5a782e95`: #2261 had merged 12 minutes earlier, after all
three boxes had finished. It adds `E4B_DOWN_SKIP`, opt-in and off by default, in `engines/ckpt_offload.py` and
`engines/fast.py`, which Amendment 1 names as this lane's measured path, and in a new `engines/down_skip.py`. The lane
merged without a re-run, and this file did not say so.
- **What follows is kept as observations.** No claim, STATUS clause or README sentence rests on it.
- **This does not say the numbers are wrong.** With the flag off, the merged tree still makes a few more calls per
  checkpoint and per MoE block. Whether they would have moved any number is not known; the lane records no check of it.
- `scripts/check_premerge_receipts.py` passes the boxes because it asks only whether the installed tree was ever on `main`.

**The question.** Lane RPR (#2247) measured route-plan reuse on P140's configuration, which uses Qwen3-30B-A3B. Does the
speed-up carry to two other MoE families, OLMoE-1B-7B-Instruct and Mixtral-8x7B-Instruct, in the same configuration
(expert offload, `enable_fast_train(dgrad=True)`, `layer_major_step`, one RTX 5090)? And is every loss and adapter
gradient the same bytes under e4b's deterministic mode?

**The lane's outcome, per family, under Amendment 2's rule:**
- **OLMoE: P2 LICENSED** (`rpf-olmoe-5090-2`): S = 1.1713, Δ = 149.61 ms per step against the 2.50 ms bar, and S − 1 =
  0.1713 against the box's own drift d = 0.0170. S is above the band [1.0024, 1.0100]. P1, P4 and P5 HELD.
  - The first reading, `rpf-olmoe-5090-1`, read P2 UNTESTED: its `off` self-pair was 1.0573, outside [0.97, 1.03]. Its
    numbers are reported beside the spare's below, not in their place. P1, P4 and P5 held there too.
- **Mixtral: P2 LICENSED** (`rpf-mixtral-5090-r1`): S = 1.0038, Δ = 12.11 ms against the 5.06 ms bar, and S − 1 =
  0.0038 against d = 0.0028. S is inside the band [1.0016, 1.0065]. P1, P4 and P5 HELD.
  - The Mixtral box was first created as `rpf-mixtral-5090-1`, which ended NOT_RUN at the launcher's pre-flight
    (Hugging Face bandwidth 12.5 MB/s, below its 20 MB/s floor). Under Amendment 1 it did not start and counts toward no
    cap. It has no box files.
- **No pooled verdict.** The registration reads each family on its own, and neither with RPR.
- **The reducer reproduces every file.** `bench/rpf/rpf_reduce.py`, the copy each box staged, writes each box's
  `verdict.json` from the receipts committed here, byte for byte ([below](#re-deriving-the-verdicts)).
- **No claim row and no STATUS clause** ([below](#what-it-licenses)): the registration allows one row per family here,
  and grants no STATUS clause, which the change-impact contract requires with any new row. The rows
  were withheld, and with the runs void they cannot land.

## The readings, side by side

| | `rpf-olmoe-5090-1` | `rpf-olmoe-5090-2` | `rpf-mixtral-5090-r1` |
|---|---|---|---|
| role | OLMoE's reading | OLMoE's spare (the family's verdict) | Mixtral's reading (Amendment 1's first retry id) |
| reading | VALID | VALID | VALID |
| P1 | HELD | HELD | HELD |
| layer-major medians, s (`off_a`, `on_a`, `on_b`, `off_b`) | 1.0258, 0.8226, 0.8178, 0.9702 | 1.0230, 0.8734, 0.8588, 1.0253 | 3.1858, 3.1658, 3.1648, 3.1770 |
| saved per pair, ms (`a`, `b`) | 203.19, 152.38 | 149.61, 166.51 | 20.01, 12.11 |
| Δ = min, ms (bar) | 152.38 (2.50) | 149.61 (2.50) | 12.11 (5.06) |
| self-pairs (off, on), band [0.97, 1.03] | **1.0573**, 1.0058 | 0.9978, 1.0170 | 1.0028, 1.0003 |
| d, the larger self-pair deviation | 0.0573 | 0.0170 | 0.0028 |
| S = min(off/on); S − 1 | 1.1863; 0.1863 | 1.1713; 0.1713 | 1.0038; 0.0038 |
| REPORTING band for S | [1.0025, 1.0102], above | [1.0024, 1.0100], above | [1.0016, 1.0065], inside |
| **P2** | **UNTESTED** | **LICENSED** | **LICENSED** |
| P4: peak on − off, MiB (pairs `a`, `b`) | 5.53, 0.00 | 0.00, −4.67 | 1.94, 1.94 |
| P5 | HELD | HELD | HELD |
| P6: flagged syncs off − on (registered) | 64 (63) | 64 (63) | 128 (127) |
| P7: held-out \|on − off\| | 0.0129 | 0.0106 | 0.0068 |

- **Medians** are of the 32 timed steps, in seconds per step. On every box the arms ran in the order `L_off_a`,
  `L_on_a`, `L_on_b`, `L_off_b`, in one process from one hash-checked adapter snapshot.
- **The band** is the registration's [D / (D − low), D / (D − high)], with D the mean of the box's two `off` medians and
  the arithmetic's low and high ends (2.50 and 10.12 ms for OLMoE, 5.06 and 20.43 ms for Mixtral).
- **Amendment 2's P2 rule, first that applies:** UNTESTED with a self-pair outside [0.97, 1.03]; LICENSED when Δ is at
  least the bar and S − 1 ≥ d; NO_GAIN when Δ is under the bar and d is within the bar's fraction of the step; UNTESTED
  otherwise.
- **Mixtral's margin over its own drift is small:** S − 1 = 0.0038 against d = 0.0028. Δ = 12.11 ms clears the 5.06 ms
  bar by more than twice.

## What held

The rules are as registered. These verdicts are the same on all three boxes.

- **P1, identity (STRICT): HELD.**
  - The probe is four three-step layer-major arms under `enable_training_determinism()` and
    `E4B_TRAIN_DETERMINISTIC=1`.
  - On each box the four arms have the same per-micro-batch loss hex and the same gradient fingerprint at every step,
    and the same final adapters.
  - Every `on` step reused all its recompute plans (64 for OLMoE, 128 for Mixtral) and read the flag once. Every `off`
    step reused none.
  - The probe's final adapter fingerprint is also the same bytes on both OLMoE boxes.
- **P4, peak memory (STRICT): HELD.** No `on` arm's timed-step peak is more than 5.53 MiB above its `off` partner's,
  against the 16 MiB bar. The registration's plan-bytes model allows 3.5 MiB (OLMoE) and 1.9 MiB (Mixtral) at each
  family's largest step; Mixtral's measured 1.94 MiB is close to that model, and OLMoE's pairs scatter from −4.67 to
  +5.53 MiB.
- **P5, the check stays silent (STRICT): HELD.** No `RoutePlanMismatchError` was raised in any speed or probe arm, nor
  in the warm-up or the census, on any box.
- **The VOID rungs all passed:** 16 or 32 layers patched, offloaded and reentrant-checkpointed; step 0 cold (2n
  stagings) and every steady step 2n − 1 (31 or 63); step 0's per-micro-batch losses the same bits in all four speed
  arms; every arm from the snapshot; the warm-up as registered; 32 timed steps; and the binding on every step of every
  arm.
- **P6, reported.** Under `torch.cuda.set_sync_debug_mode("warn")`, one layer-major step per mode:
  - OLMoE: 145 flagged synchronising calls `off` and 81 `on`, so 64 fewer against the arithmetic's 63;
  - Mixtral: 273 and 145, so 128 fewer against 127;
  - the plan counters as registered: 2nM builds `off`; nM builds, records and reuses `on`.

  RPR's lane also counted one call more than its arithmetic.
- **P7, reported.** Held-out loss, `on` mean against `off` mean: within 0.01 on Mixtral; 0.0129 and 0.0106 on the OLMoE
  boxes. Outside the deterministic mode the speed arms do not repeat themselves (below).
- **The index ring.** grouped-nf4-gemm's index ring recorded no wait and no overflow in any speed arm on any box.

## An observation: OLMoE's gain sits far above the arithmetic, and Mixtral's inside it

Amendment 2 asks for this: "Whether the gain grows on slower, host-bound machines is stated as seen, across RPF's boxes
and RPR's, with no verdict." It is stated as seen. It is not attributed, and it licenses nothing.

| box | family | host CPU, logical CPUs visible (quota) | PCIe link | pinned H2D ceiling | `off` medians, s | Δ, ms | per removed read | S |
|---|---|---|---|---|---|---|---|---|
| `rpf-olmoe-5090-1` | OLMoE, n = 16 | AMD EPYC 7K62, 96 (23.04) | gen 4 x16 | 23.23 GB/s | 1.026, 0.970 | 152.38 | 2.42 ms | 1.1863 |
| `rpf-olmoe-5090-2` | OLMoE, n = 16 | AMD EPYC 7742, 256 (61.44) | gen 4 x16 | 21.62 GB/s | 1.023, 1.025 | 149.61 | 2.37 ms | 1.1713 |
| `rpf-mixtral-5090-r1` | Mixtral, n = 32 | AMD Ryzen 9 9950X, 32 (30.72) | gen 5 x16 | 46.96 GB/s | 3.186, 3.177 | 12.11 | 0.095 ms | 1.0038 |

- **The arithmetic** prices a removed host read at 60 to 181 µs (0.060 to 0.181 ms), net of the added device work: a
  saving of 2.50 to 10.12 ms per step for OLMoE's 63 reads and 5.06 to 20.43 ms for Mixtral's 127.
- **OLMoE** saved about 150 ms per step, about 15 times the arithmetic's high end, on a step of about 1.0 s.
- **Mixtral** saved 12.11 ms, inside its band (about 95 µs per removed read), on a step of about 3.2 s.
- **RPR's Qwen3-30B-A3B** (n = 48, 191 reads; [`RESULTS-rpr.md`](../rpr/RESULTS-rpr.md)) also read far above its
  arithmetic: S_L 1.08 to 1.26 against its band [1.0029, 1.012], about 0.58 s saved on steps of about 2.8 to 3.1 s and
  0.13 s on a step of about 1.7 s. Its speed is P2 UNTESTED there; it is context here, not a result.
- **One host ran both a Qwen and a Mixtral box.** Amendment 2's table places `rpr-5090-3` on a rented host, and
  the launcher placed `rpf-mixtral-5090-r1` there too. On it RPR's Qwen step (about 1.7 s) saved about 0.13 s, and
  Mixtral's longer step (about 3.2 s) saved 12 ms. So on one host the gain did not follow the step's length.
- **The OLMoE boxes** ran on two rented hosts, the Mixtral box on a host.
- **The registration's words for a reading outside the band:** "RPR records a reading outside its band as outside it,
  not attributed." It names one unpriced candidate (with no host read in the backward, the host can queue a layer's
  backward work while that layer's staging copy runs). This lane has no instrument that separates that, or anything
  else about the host or the family, from the sync arithmetic. Three RPF boxes on three hosts, two families and two
  step lengths are not a measurement of what the gain depends on.

## The boxes

| run | outcome | card, driver | host RAM | launcher start to finish (UTC, 2026-12-17) | USD (worst case) |
|---|---|---|---|---|---|
| [`rpf-olmoe-5090-1`](receipts/rpf-olmoe-5090-1/README.md) | started; VALID | RTX 5090, 595.91.07 | 503 GiB | 15:19:59 to 15:32:42 | 0.189 (2.40) |
| [`rpf-olmoe-5090-2`](receipts/rpf-olmoe-5090-2/README.md) | started; VALID | RTX 5090, 580.82.09 | 1,007 GiB | 15:33:40 to 15:44:59 | 0.362 (2.40) |
| `rpf-mixtral-5090-1`, refused at create | no rental | | | 15:33:40 to 15:33:42 | 0 |
| `rpf-mixtral-5090-1` | created; NOT_RUN | | | 15:34:13 to 15:40:06 | 0.077 |
| [`rpf-mixtral-5090-r1`](receipts/rpf-mixtral-5090-r1/README.md) | started; VALID | RTX 5090, 595.91.07 | 123 GiB | 15:40:52 to 16:39:53 | 2.027 (5.00) |

The lane spent USD 2.655 in all, against its 10 USD ceiling. OLMoE started two boxes of its three and Mixtral one; no
box was a strike under Amendment 1.

- **The two Mixtral attempts that did not start.** Neither has a receipt directory here: neither box wrote a file.
  - **Refused at create.** The launcher's check that the registration is pushed could not read `origin/main` in its
    launch checkout (a git ref-lock collision), so it refused before any rental, at USD 0. Under Amendment 1 a refusal
    at create uses no id, and the next attempt took the same id.
  - **NOT_RUN.** `rpf-mixtral-5090-1` was created, and the launcher's pre-flight measured the host's Hugging Face
    bandwidth at 12.5 MB/s, below its 20 MB/s floor. It ended before the runner started, at USD 0.077. Under
    Amendment 1 it did not start, counts toward no cap and is no strike, and the same box took the retry id
    `rpf-mixtral-5090-r1`.
  - Both receipts are in the receipt store only.
- **Code on every box:** experts4bit-qlora 0.58.1 at the lane head `d46bf20c`, whose package tree `47e45d01` was
  `main`'s when they launched; grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's pin); torch 2.8.0+cu128, transformers
  5.18.0 and bitsandbytes 0.50.2. `CUBLAS_WORKSPACE_CONFIG=:4096:8` was in each process's starting environment, as registered. The
  premise (the route-plan, layer-major and offload test files and `tests/test_rpf_families.py`, at the lane head)
  passed 102 of 102 with none skipped on each box.
- **`registration/rpf`, in order** (GitHub's record of the branch, 2026-12-17, UTC):

  | commit | what | pushed |
  |---|---|---|
  | `af39f314` | the registration, alone (the branch's creation) | 14:30:13 |
  | `5cf97ece` | the kit | 14:31:24 |
  | `728ec770` | the kit: the cross-lane driver and runner rules | 14:45:58 |
  | `c510db9f`, `81459b00` | Amendment 1, alone in its commit; then the kit's retry ids | 14:55:04 |
  | `644d42e3` | the kit: a lint fix to its test | 14:57:40 |
  | `ecc9f8a4`, `d46bf20c` | Amendment 2, alone in its commit; then the kit following it | 15:09:23 |

  Each amendment reached the branch in one push with the kit commit after it, before any box.
- **The owner lines** are on #2258 at 15:19:41Z (`rpf-olmoe-5090-1`, then `rpf-mixtral-5090-1` once the first box's kit
  had run cleanly) and 15:33:19Z (`rpf-olmoe-5090-2`). A maintainer's note at 15:40:36Z records the NOT_RUN and the
  retry id for the same Mixtral box.
- **No A2000 dry run.** The registration's "Before any box" list names a USD 0 dry run per family on the RTX A2000. By
  the maintainer's decision (#2258, 15:18:57Z) none ran: the shared A2000 host had no memory to spare. The dry runs set
  no bar. The first paid box of each family was therefore also the first GPU run of its path.
- **Each box's `registration.json`** names `bench/rpf/RPF-PREREG.md` as `pushed` on `registration/rpf`, with the lane
  head and its package tree.
- **The kit as it ran is the kit here.** `rpf_box.py`, `rpf_reduce.py`, `rpf_run.sh`, `rpf_tiny.py` and `staged.sha256`
  in `bench/rpf/` are the bytes each box staged, and `tests/test_rpf_results.py` checks them against each receipt's
  `SHA256SUMS`.

## Re-deriving the verdicts

For each box: `python bench/rpf/rpf_reduce.py --family <olmoe|mixtral> --dir <the box's directory> --out verdict.json
--e4b-sha d46bf20c9ce402f7a6caefb00ca66e244ff840ab`, the runner's own invocation.

- **Each re-derivation** writes the committed `verdict.json` byte for byte, and its stdout is the box's `RPF_VERDICT`
  line in `summary.txt`. This was checked under Python 3.11 (the boxes', and CI's) on Linux and under Python 3.15 on
  macOS.
- **Python version.** The reducer's only float `sum()` calls are P7's, each over two held-out losses. Python 3.12's
  compensated `sum()` gives the same float for two terms.
- **The test.** `tests/test_rpf_results.py` runs all three re-derivations with the interpreter's `sum()` and with a
  left-to-right one, and requires the bytes both ways.

## What it licenses

Nothing: all three runs are void (above). This is what the outcomes would license, in the registration's words
(`RPF-PREREG.md`, the verdict table and "Consequence, registered now"; the amendments
changed neither), for each family:

- **P1 HELD:**
  - Licensed: "the reuse leaves this family's layer-major losses and adapter gradients unchanged byte for byte under the
    deterministic mode, on this card and stack".
  - Not licensed: "identity without the deterministic mode, other cards, the stock loop".
- **P2 LICENSED** (OLMoE's `rpf-olmoe-5090-2`, Mixtral's `rpf-mixtral-5090-r1`):
  - Licensed: "the family's S for this configuration on the RTX 5090 class, at or above the arithmetic's low end".
  - Not licensed: "a default change, other loops, cards, models or recipes; any attribution of S beyond the band".
- **P2 UNTESTED** (`rpf-olmoe-5090-1`): "nothing about speed; a spare id may be used". The consequence for "VOID, or P2
  UNTESTED": "a spare id. The earlier reading's numbers are reported beside the spare's, never in place."
- **P4 HELD:** "the plan memory as measured, under the 16 MiB bound".
- **P5 HELD:**
  - Licensed: "no recompute of this family routed differently from its forward in these arms".
  - Not licensed: "that none ever does".
- **The pooling rule:** "No pooled verdict is formed across families or with RPR."

**No claim row and no STATUS clause.** For each family the consequence of this reading is "a claim row for that family
beside RPR's, citing S and the band", and "The flag stays opt-in."
- **No STATUS clause.** The registration names a claim row and nothing else for this case: no STATUS clause, README
  sentence or docstring.
- **The two claim rows are withheld, not refused.** This repository's change-impact contract (`docs/change-impact.json`,
  class `measured-result`) requires `docs/STATUS.md` to change in the same diff as any new row, and the registration
  grants no STATUS text to put there. So, as lane RPX did with the one row its registration allowed, the rows waited.
  With the runs void they cannot land:
  - OLMoE: S 1.1713 (`rpf-olmoe-5090-2`), above the band [1.0024, 1.0100];
  - Mixtral: S 1.0038 (`rpf-mixtral-5090-r1`), inside the band [1.0016, 1.0065].
- **RPR has no row** to stand beside: its own speed is P2 UNTESTED.
- **No default moves.** `E4B_ROUTE_PLAN_REUSE` stays opt-in (off).

## What it does not show

- **Any attribution of S.** OLMoE's S is far above the arithmetic's band and Mixtral's is inside it; the lane records
  both and explains neither.
- **Identity outside the deterministic mode.** The speed arms are not reproducible run to run there, flag on or off.
  Their step-0 gradient fingerprints are not all the same bytes (four different ones on each OLMoE box, two on
  Mixtral's), as the registration expected. Their step-0 losses are the same bits in all four arms of each box (a VOID
  rung, passed).
- **That no recompute ever routes differently.** P5 covers these arms.
- **Other regimes.** One card class (RTX 5090), two models at their pinned revisions, one recipe (P140's), expert
  offload and e4b's reentrant checkpoint, the layer-major loop only. Nothing about the stock loop, other cards, models
  or recipes, resident training, Hugging Face's non-reentrant checkpoint, or longer training.
- **Anything about Qwen3-30B-A3B**, which is RPR's.

## Where each number comes from

- **The verdicts:** `receipts/<box>/verdict.json`, written on each box by `bench/rpf/rpf_reduce.py`.
- **Medians, peaks, stagings, held-out losses and the step-0 fingerprints:** `arm_<tag>.json` (`summary`, `steps`,
  `heldout`).
- **P1:** `probe_<tag>.json`: each step's `losses_hex`, `grad_sha` and `rpr` counters, and `adapter_sha_end`.
- **P6:** `census.json`. **The ring:** each arm's `ring` (`staged`, `waits`, `overflow`).
- **The hosts:**
  - CPU, logical CPUs and quota, PCIe link and pinned H2D ceiling: `logs/run.log`;
  - driver and RAM: the store-only `forensics.txt`;
  - the rented machine: the launcher's receipt, in the receipt store only.
- **Push times:** GitHub's record of `registration/rpf`. **The owner lines and the maintainer's notes:** #2258.
- **Cost, launch-to-finish times, the NOT_RUN and the refusal, and teardown:** the launcher's receipts, which are only
  in the receipt store.
