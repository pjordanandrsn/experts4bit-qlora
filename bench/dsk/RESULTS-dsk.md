# DSK read: the down-projection skip keeps the bytes it should (P1, P4 and P5 HELD), but does not speed up P140's step by the bar (P2 NO_GAIN)

Registered in [`DSK-PREREG.md`](DSK-PREREG.md); the work item is #2241 and the change is #2261 (`E4B_DOWN_SKIP`,
opt-in), merged at `9c84dd99`. The registration was pushed alone on the protected branch `registration/dsk` before the
change, the kit and the box.

**The question.** Under gradient checkpointing each MoE layer's fused training forward runs twice per micro-batch, and
the recompute's output is never read. With `E4B_DOWN_SKIP=1` the recompute skips the down projection's frozen grouped
GEMM, the `out + delta` add and the combine's forward, and the backward rebuilds the routing-weight gradient. On P140's
configuration (Qwen3-30B-A3B, expert offload, `enable_fast_train(dgrad=True)`, `layer_major_step`, one RTX 5090), is the
step faster, and are the bytes that should not move unmoved?

**The lane's outcome: P1 HELD, P4 HELD, P5 HELD, and P2 NO_GAIN.**
- **One box ran, `dsk-5090-1`, and its reading is VALID.** It installed `main`'s package tree at #2261's merge, so it is
  citable (AGENTS.md §10). No spare was needed: the registration spends a spare only on a VOID reading or P2 UNTESTED.
- **No speed-up by the bar.** S_L is 0.9959 against the licence bar of 1.0204, with both layer-major self-pairs inside
  [0.99, 1.01] (0.9971 and 1.0008). In both layer-major pairs the `on` median was not below the `off` one.
- **The design study's expectation did not appear on this step.** #2241 put the step ratio (on / off) at about 0.94,
  about 159 ms off P140's 2.597 s step, with a band of 0.92 to 0.975 (S_L 1.0256 to 1.0870). Here the `on` medians were
  1.1 and 10.9 ms above their `off` partners' on a step of about 2.67 s. This reading does not say why.
- **The memory saving is real.** The layer-major timed-step peak is 15.81 MiB lower with the skip on, the same in both
  pairs; the stock loop's is unchanged. P4 holds against its 16 MiB bound.
- **The identity held in both loops.** Under e4b's deterministic mode every step-0 loss and the last decoder layer's four
  expert-adapter gradients are the flag-off arms' bytes, and each mode reproduces itself.
- **The checks stayed silent**, and the skip engaged on all 192 MoE recomputes of every flag-on step, with no probe
  failure and no zero routing weight.
- **The reducer reproduces the file.** `bench/dsk/dsk_reduce.py`, the copy the box staged, writes the box's
  `verdict.json` from the receipts committed here, byte for byte ([below](#re-deriving-the-verdict)).

## The reading

| | `dsk-5090-1` |
|---|---|
| role | the reading |
| lane head, package tree | `c6c68bb6`, `5a782e95` |
| package tree on `main` | yes, `9c84dd99` (#2261's merge) |
| reading | VALID |
| P1 (layer-major, stock) | HELD, HELD |
| layer-major medians, s (`off_a`, `on_a`, `on_b`, `off_b`) | 2.6656, 2.6765, 2.6744, 2.6733 |
| self-pairs (off, on), band [0.99, 1.01] | 0.9971, 1.0008 |
| S_L = min(off/on), bar 1.0204, band [1.0256, 1.0870] | 0.9959 |
| **P2** | **NO_GAIN** |
| stock medians, s (`off_a`, `on_a`, `on_b`, `off_b`) | 6.0873, 6.1003, 6.0937, 6.0861 |
| P3: S_A against [1.0109, 1.0358]; self-pairs (off, on) | 0.9979; 1.0002, 1.0011 |
| P4: peak on - off, MiB (layer-major, stock) | -15.81, 0.00 |
| P5 | HELD |
| P6: flagged syncs off - on (layer-major, stock; registered -1, -4) | 0, -4 |
| P7: held-out \|on - off\| (layer-major, stock) | 0.0109, 0.0064 |

- **Medians** are of the 32 timed steps, in seconds per step. The arms ran in the order `L_off_a`, `L_on_a`, `L_on_b`,
  `L_off_b`, `A_off_a`, `A_on_a`, `A_on_b`, `A_off_b`, in one process from one hash-checked adapter snapshot.
- **The VOID rungs all passed.** Every arm finished its 32 timed steps from the snapshot. Step 0's per-micro-batch losses
  are the same bits in all eight speed arms. The stagings were 380 (stock) and 95 (layer-major) per steady step. The
  warm-up read as registered, with the flag-on stock step probing all 48 modules. The binding held on every step: each
  flag-on step counted 192 forwards and 192 skips, no full recompute, no probe, no probe failure and no zero weight, and
  one check per backward (1 layer-major, 4 stock); each flag-off step counted nothing.

## What held

The rules are as registered.

- **P1, identity (STRICT): HELD in both loops.**
  - The probe is eight short arms under `enable_training_determinism()` and `E4B_TRAIN_DETERMINISTIC=1`, from the probe
    snapshot (every `lora_B` drawn N(0, 0.02) under seed 2241): three steps each under layer-major and two under the
    stock loop.
  - `off_1` and `off_2` are the same bytes at every step and in their final adapters, and so are `on_1` and `on_2`.
  - At step 0 the `on` arms' per-micro-batch loss hex equal the `off` arms', and so do the per-tensor fingerprints of
    the identity set, `model.layers.47.mlp.experts.{gate_up,down}_lora_{A,B}`. Each of those four gradients is non-zero.
  - Reported, as registered: the other 188 expert-adapter gradients at step 0 (layers 0 to 46) are not byte-equal. Their
    normwise relative difference from `off_1` runs from 0.22 % to 2.15 % (median 1.52 %) under layer-major and from
    0.30 % to 2.14 % (median 1.54 %) under the stock loop. The registration set no bar on them; the CPU emulation's
    0.2-0.6 % on its tiny model was named there as setting none.
  - From step 1 on the weights differ, so the later losses do too (by at most 0.081 in a micro-batch's loss).
- **P4, peak memory (STRICT): HELD.** The timed-step peak of each layer-major `on` arm is 15.81 MiB below its `off`
  partner's (7,946,316,800 against 7,962,889,728 bytes, in both pairs). Under the stock loop the peaks are equal
  (8,462,102,528 bytes in all four arms). The bar is on - off <= 16 MiB.
- **P5, the checks stay silent (STRICT): HELD.** No `DownSkipProbeError` and no `DownSkipZeroWeightError` in the warm-up,
  the census, the eight speed arms or the eight probe arms.
- **P6, reported.** Under `torch.cuda.set_sync_debug_mode("warn")`, one step per loop and mode:
  - layer-major: 401 flagged synchronising calls `off` and 401 `on`, so 0 against the registered -1;
  - stock: 392 and 396, so -4, as registered.

  The registration foresaw the layer-major 0 from lane RPR's census and the dry run: "a layer-major 0 here would repeat
  that, not be new".
- **P7, reported.** Held-out loss, `on` mean against `off` mean: 0.0064 under the stock loop, within 0.01, and 0.0109
  under layer-major, outside it. Outside the deterministic mode the speed arms do not repeat themselves: the two
  layer-major `off` arms differ from each other by 0.0073.
- **The index ring.** grouped-nf4-gemm's 256-slot index ring recorded no wait and no overflow in any speed arm.

## Speed: P2 NO_GAIN

P2 asks for S_L >= 1.0204 with both layer-major self-pairs inside [0.99, 1.01]. The self-pairs held (0.9971 and 1.0008),
so the loop's speed is tested, and S_L = min(2.6656 / 2.6765, 2.6733 / 2.6744) = 0.9959 is below the bar. P2 is
NO_GAIN.

- **Against the design study.** The registration's bars are #2241's arithmetic: about 159 ms removed from a 2.597 s step,
  a ratio of about 0.94 (S_L 1.0638), in a band of 0.92 to 0.975. It also counted two costs against the change, about
  10 ms per step, which moved the band's low end to about S_L 1.022 and the point to about 1.060. On this box the `on`
  medians were 10.9 ms (pair a) and 1.1 ms (pair b) above the `off` ones, on a flag-off step of 2.666 and 2.673 s. The
  expected saving of about 0.94 times the step did not appear.
- **Scale.** The two `off` arms differ from each other by 7.7 ms, and the two `on` arms by 2.2 ms. The `on` - `off`
  differences are of that order.
- **The stock loop (P3)** is reported only. S_A = 0.9979 against [1.0109, 1.0358], with both self-pairs inside the band;
  the `on` medians were 13.0 and 7.6 ms above the `off` ones, on a 6.09 s step.
- **No mechanism is offered.** The lane measured the step, the peaks, the counters and the census; it has no instrument
  that splits the step's time between the parts the skip removes and the rest. Every flag-on step did skip all 192
  recomputes' down projections (the binding above).

## The box

| box | card, driver | host RAM | launcher start to finish (UTC, 2026-12-17) | USD (worst case) |
|---|---|---|---|---|
| [`dsk-5090-1`](receipts/dsk-5090-1/README.md) | RTX 5090, 620.70.06 | 251 GiB | 17:00:23 to 17:33:46 | 1.13 (3.78) |

- **Code:** experts4bit-qlora 0.58.1 at the lane head `c6c68bb6`, grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's pin),
  torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2. `CUBLAS_WORKSPACE_CONFIG=:4096:8` was in the process's
  starting environment, as registered. The premise (the down-skip, layer-major and offload test files at the lane head)
  passed 121 of 121 with none skipped.
- **The host:** an AMD Ryzen Threadripper PRO 5995WX, 128 logical CPUs visible, a PCIe link of gen 4 x16 and a pinned
  H2D ceiling of 27.72 GB/s (`logs/run.log`). Neither excluded machine (registered: 56838 and 34917) was drawn.
- **`registration/dsk`, in order** (GitHub's record of the branch, 2026-12-17, UTC):

  | commit | what | pushed |
  |---|---|---|
  | `00861800` | the registration, alone (the branch's creation) | 15:50:12 |
  | `0b45a819`, `b2414c14` | the change (#2261's branch at `3792f98d`) merged in, then the kit | 15:51:43 |
  | `c6c68bb6` | `main` at #2261's merge (`9c84dd99`, 16:53:22) merged in: the launch commit | 17:00:01 |

- **The owner line** is on #2241 at 17:00:08Z, with a worst case of USD 3.78.
- **The box's `registration.json`** names `bench/dsk/DSK-PREREG.md` as `pushed` on that branch, with the lane head and
  its package tree, `main`'s at #2261's merge. `main`'s package tree has not changed since, so the change this pull
  request lands with is the package code the box installed.
- **The kit, as it ran and as it is now.** This pull request first carries the kit byte for byte, as at the lane head
  (its kit commit). A later commit then changes two of its scripts, bringing them under the repository-wide rules that
  CI applies to any new kit and that this kit, copied from lane RPR's lane head, predates:
  - `dsk_drive.sh` exits through `bench/common/drive_tail.sh` (rc 0 without the success marker is now 24, not 0);
  - the driver decides a dead lane by launch identity (`bench/common/lane_liveness.sh`), not `pgrep`;
  - its rsync fetch carries `--no-links`, and a link in the fetched tree is refused;
  - `dsk_run.sh` carries the pre-install guard fit (rc 41): a 2,400 s install-to-gate allowance, the run's 3,600 s gate
    and the 600 s reserve, with 25 % headroom.

  These are the forms lane RPR's copy of the kit took on `main`. No arm, count, bar or reducer changed.
  - `dsk_box.py`, `dsk_reduce.py` and `dsk_tiny.py` are still the bytes the box ran.
  - The runner and the pin the box ran are committed in its receipt directory as `dsk_run.sh` and `staged.sha256`, at
    the sha256 its `SHA256SUMS` records.
  - The driver the box ran stays in git on `registration/dsk`, at the lane head.
  - `tests/test_dsk_results.py` checks the staged copies against the receipt, not against the edited tree.

## Re-deriving the verdict

`python bench/dsk/dsk_reduce.py --dir bench/dsk/receipts/dsk-5090-1 --out verdict.json --e4b-sha c6c68bb6444c06bd2fa0b285f097c7551e61034d`

- **The re-derivation** writes the committed `verdict.json` byte for byte, and its stdout is the box's `DSK_VERDICT`
  line in `summary.txt`. This was checked under Python 3.11 (the box's, and CI's) on Linux and under Python 3.15 on
  macOS.
- **Python version.** The reducer's one float `sum()` is P7's, over two held-out losses. Python 3.12's compensated
  `sum()` gives the same float for two terms. The ratios are single divisions, and P1's reported median is picked from
  the sorted values the box recorded, not computed.
- **The test.** `tests/test_dsk_results.py` runs the re-derivation with the interpreter's `sum()` and with a
  left-to-right one, and requires the bytes both ways.

## What it licenses

In the registration's words (`DSK-PREREG.md`, the verdict table and "Consequence, registered now"):

- **P1 HELD:**
  - Licensed: "the step's losses and the last layer's expert-adapter gradients (from the probe snapshot's non-zero B) are
    unchanged byte for byte, and each mode reproduces itself, under the deterministic mode, on this card and stack".
  - Not licensed: "identity of any other gradient; identity without the deterministic mode; other models or cards".
- **P2 NO_GAIN:**
  - Licensed: "the note that the skip does not move P140's step by the bar".
  - Not licensed: "that it moves it by nothing".
  - The consequence for "P2 NO_GAIN": "a note in `RESULTS-dsk.md`. The flag stays, opt-in."
- **P3:** "a reported S_A, no licence"; not licensed: "a stock-loop claim".
- **P4 HELD:** "the memory difference stated as measured, under the 16 MiB bound".
- **P5 HELD:**
  - Licensed: "no probe or zero-weight check fired on this configuration in these arms".
  - Not licensed: "that none ever does".

**No claim row and no STATUS clause.** The registration grants a claim row in one case only, P2 LICENSED with P1 and P5
HELD: "a claim row and one STATUS clause beside P140's". For P2 NO_GAIN it grants this note, and nothing in the claims
register or STATUS. So the identity, memory and check results above are stated here, as their licences allow, and reach
neither. `E4B_DOWN_SKIP` stays opt-in, default off, and no default moves.

## What it does not show

- **That the skip moves the step by nothing, or that it slows it.** P2 says only that S_L is below the bar. The `on`
  medians sat a few milliseconds above the `off` ones, within the spread of the two `off` arms, and P3 is reported only.
- **Identity outside the deterministic mode.** The speed arms are not reproducible run to run there, flag on or off.
  Their step-0 gradient fingerprints differ between every pair of arms, `off` against `off` included, as the
  registration expected. Their step-0 losses are the same bits in all eight arms (a VOID rung, passed).
- **Identity of any gradient beyond the last layer's experts.** The rebuilt routing-weight gradient reaches every
  earlier layer through the router, and those gradients differ, as registered.
- **That no check ever fires.** P5 covers these arms.
- **Other regimes.** One box, one card class (RTX 5090), one model (Qwen3-30B-A3B), one recipe (P140's), expert offload
  and e4b's reentrant checkpoint. Nothing about other cards, hosts, models or recipes, resident training, Hugging Face's
  non-reentrant checkpoint (where the flag does nothing), or longer training.

## Where each number comes from

- **The verdict:** `receipts/dsk-5090-1/verdict.json`, written on the box by `bench/dsk/dsk_reduce.py`.
- **Medians, peaks, stagings, held-out losses and the step-0 fingerprints:** `arm_<tag>.json` (`summary`, `steps`,
  `heldout`).
- **P1:** `probe_<tag>.json`: each step's `losses_hex`, `grad_sha`, `tensor_sha`, `identity_nonzero`, `dsk` counters and
  `rel_diff_vs_off_1`, and `adapter_sha_end`.
- **P6:** `census.json`. **The ring:** each arm's `ring` (`staged`, `waits`, `overflow`).
- **The host:** CPU and logical CPUs, PCIe link and pinned H2D ceiling: `logs/run.log`; driver and RAM: the store-only
  `forensics.txt`.
- **Push times:** GitHub's record of `registration/dsk`. **The owner line:** #2241.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
