# RPR read: route-plan reuse leaves P140's step the same bytes (P1, P4 and P5 HELD); its speed is P2 UNTESTED

Registered in [`RPR-PREREG.md`](RPR-PREREG.md) and [Amendment 1](RPR-PREREG-AMENDMENT-1.md); the work item is #2247 and
the change is #2248 (`E4B_ROUTE_PLAN_REUSE`, opt-in), merged at `845a5c64`. Each was pushed alone on the protected branch
`registration/rpr` before the box it governs.

**The question.** Under gradient checkpointing each MoE layer's fused training forward runs twice per micro-batch, and
both runs build the same dispatch plan, ending in one device-to-host read. With `E4B_ROUTE_PLAN_REUSE=1` the recompute
takes back the plan its checkpointed forward built, and that read goes. On P140's configuration (Qwen3-30B-A3B, expert
offload, `enable_fast_train(dgrad=True)`, `layer_major_step`, one RTX 5090), is the step faster, and is every loss and
every adapter gradient the same bytes?

**The lane's outcome: P1 HELD, P4 HELD, P5 HELD, and P2 UNTESTED.**
- **Three boxes ran, and all three readings are VALID.** `rpr-5090-1` read P2 LICENSED but is void for citation: its
  box installed a package tree that `main` never held (AGENTS.md §10). Its two spares installed `main`'s tree at #2248's
  merge, and each read P2 UNTESTED: a self-pair fell outside [0.997, 1.003].
- **Amendment 1's rule ends the lane.** `rpr-5090-3` was the last spare: "If it also reads VOID or P2 UNTESTED, the lane
  reports P2 UNTESTED, with all three readings side by side, and stops."
- **P1, P4 and P5 held on every box.** That covers the two citable ones. Under e4b's deterministic mode the reuse arms'
  losses, gradients and final adapters are the flag-off arms' bytes. The peak rises by 8.45 MiB at most. No recompute
  routed differently from its forward.
- **No speed is claimed.** The `on` arms were faster on every box, but by different amounts on different hosts, and no
  reading that counts kept its self-pairs in the band.
- **The reducer reproduces every file.** `bench/rpr/rpr_reduce.py`, the copy each box staged, writes each box's
  `verdict.json` from the receipts committed here, byte for byte ([below](#re-deriving-the-verdicts)).

## The three readings, side by side

| | `rpr-5090-1` | `rpr-5090-2` | `rpr-5090-3` |
|---|---|---|---|
| role | the reading | the first spare | the last spare (Amendment 1) |
| lane head, package tree | `ead28488`, `2a2dc6fa` | `cd190679`, `c3fb22dd` | `a791c444`, `c3fb22dd` |
| package tree on `main` | **never: void for citation** | yes, `845a5c64` | yes, `845a5c64` |
| reading | VALID | VALID | VALID |
| P1 (layer-major, stock) | HELD, HELD | HELD, HELD | HELD, HELD |
| layer-major medians, s (`off_a`, `on_a`, `on_b`, `off_b`) | 2.8203, 2.2402, 2.2375, 2.8248 | 2.9265, 2.3496, 2.4945, 3.0751 | 1.6896, 1.5631, 1.5494, 1.6845 |
| self-pairs (off, on), band [0.997, 1.003] | 0.9984, 1.0012 | **0.9517, 0.9419** | **1.0030, 1.0089** |
| S_L = min(off/on) | 1.2590 | 1.2327 | 1.0809 |
| **P2** | LICENSED (void) | **UNTESTED** | **UNTESTED** |
| P3: S_A; self-pairs (off, on) | 1.0948; 1.0003, 0.9921 | 1.0981; 1.0145, 1.0037 | 1.0337; 1.0056, 0.9897 |
| P4: peak on - off, MiB (layer-major, stock) | 8.45, 4.10 | 8.45, 4.10 | 8.45, 4.10 |
| P5 | HELD | HELD | HELD |
| P6: flagged syncs off - on (191, 188 registered) | 192, 188 | 192, 188 | 192, 188 |
| P7: held-out \|on - off\| (layer-major, stock) | 0.0143, 0.0117 | 0.0025, 0.0045 | 0.0030, 0.0055 |

- **Medians** are of the 32 timed steps, in seconds per step. On every box the arms ran in the order `L_off_a`,
  `L_on_a`, `L_on_b`, `L_off_b`, `A_off_a`, `A_on_a`, `A_on_b`, `A_off_b`, in one process from one hash-checked adapter
  snapshot.
- **`rpr-5090-3`'s `off` self-pair** is 1.00305, just outside the band's top, and its `on` self-pair is 1.0089.
- **The registered band for S_L** was [1.0029, 1.012]. All three S_L readings are above it.

## What held

The rules are as registered. These verdicts are the same on all three boxes; the citable ones are `rpr-5090-2` and
`rpr-5090-3`.

- **P1, identity (STRICT): HELD in both loops.**
  - The probe is eight short arms under `enable_training_determinism()` and `E4B_TRAIN_DETERMINISTIC=1`: three steps
    each under layer-major and two under the stock loop.
  - In each loop the four arms have the same per-micro-batch loss hex and the same gradient fingerprint at every step,
    and the same final adapters.
  - Every `on` step reused all 192 recompute plans and read the flag once per backward (1 layer-major, 4 stock). Every
    `off` step reused none.
  - The probe's final adapter fingerprints are also the same bytes on all three boxes, in each loop.
- **P4, peak memory (STRICT): HELD.** The timed-step peak of each `on` arm is 8.45 MiB above its `off` partner's under
  layer-major and 4.10 MiB under the stock loop, against the 16 MiB bar. The registration's plan-bytes model allows up to
  10.4 MiB (layer-major, at this slice's largest step) and 5.0 MiB (stock).
- **P5, the check stays silent (STRICT): HELD.** No `RoutePlanMismatchError` was raised in any of the 16 arms on any box.
- **P6, reported.** Under `torch.cuda.set_sync_debug_mode("warn")`, one step per loop and mode, the same counts on every
  box:
  - layer-major: 401 flagged synchronising calls `off` and 209 `on`, so 192 fewer against the arithmetic's 191;
  - stock: 392 and 204, so 188 fewer, as registered;
  - the plan counters as registered: 384 builds `off`; 192 builds, 192 records and 192 reuses `on`.

  The dry runs on the RTX A2000 also counted one layer-major call more than the arithmetic.
- **P7, reported.** Held-out loss, `on` mean against `off` mean: within 0.01 on both spares, outside it on `rpr-5090-1`.
  Outside the deterministic mode the speed arms do not repeat themselves: `rpr-5090-1`'s two layer-major `off` arms
  differ from each other by 0.0247.
- **The index ring.** grouped-nf4-gemm's 256-slot index ring recorded no wait and no overflow in any speed arm on any
  box.

## Speed: P2 UNTESTED, and what the boxes show

P2 asks for S_L >= 1.0029 with both layer-major self-pairs inside [0.997, 1.003]. Neither citable box kept them there, so
P2 is UNTESTED. Under the registration that licenses "nothing about speed".

**Across the boxes, the per-step speed-up tracks the step time.** This is an observation, and it is not attributed:

| box | host CPU, logical CPUs visible | PCIe link | pinned H2D ceiling | layer-major `off` medians, s | `on` saves per step, s | S_L |
|---|---|---|---|---|---|---|
| `rpr-5090-1` | AMD Ryzen 7 5700X3D, 16 | gen 4 x16 | 22.63 GB/s | 2.820, 2.825 | 0.580, 0.587 | 1.2590 |
| `rpr-5090-2` | AMD Ryzen Threadripper 3960X, 48 | gen 4 x16 | 27.54 GB/s | 2.926, 3.075 | 0.577, 0.581 | 1.2327 |
| `rpr-5090-3` | AMD Ryzen 9 9950X, 32 | gen 5 x16 | 45.36 GB/s | 1.690, 1.685 | 0.127, 0.135 | 1.0809 |

- **On the two boxes where the flag-off step took about 2.8 to 3.1 s,** the flag saved about 0.58 s per step. That is
  about 3 ms of step per removed host read, against the 0.12 to 0.18 ms per sync that TC1 amendments 10 and 12 measured.
- **On the box where it took about 1.7 s,** the flag saved about 0.13 s, or about 0.7 ms per read.
- **All three readings are above the registered band [1.0029, 1.012].** The band was priced from TC1's sync cost.
- **What the registration says about a reading outside the band:** "a reading outside the band is recorded as outside
  it and not attributed".
  - The registration names an unpriced effect: with no host read in the backward, the host can queue a layer's backward
    work while that layer's staging copy runs.
  - The lane has no instrument that separates that overlap, or anything else about the host, from the sync arithmetic.
  - The table's host columns are what the boxes recorded, not a cause.
  - Three boxes on three hosts are not a measurement of how the speed-up depends on the host.
- **The stock loop (P3)** is reported only. S_A was 1.0948, 1.0981 and 1.0337, with a self-pair outside the band on
  every box.

## The boxes

| box | card, driver | host RAM | launcher start to finish (UTC, 2026-12-17) | USD (worst case) |
|---|---|---|---|---|
| [`rpr-5090-1`](receipts/rpr-5090-1/README.md) | RTX 5090, 615.71.09 | 125 GiB | 12:07:59 to 12:45:51 | 0.68 (3.78) |
| [`rpr-5090-2`](receipts/rpr-5090-2/README.md) | RTX 5090, 615.71.09 | 251 GiB | 13:24:21 to 14:14:33 | 0.745 (3.78) |
| [`rpr-5090-3`](receipts/rpr-5090-3/README.md) | RTX 5090, 595.91.07 | 123 GiB | 14:15:56 to 15:05:37 | 1.464 (3.78) |

The lane spent USD 2.889 in all.

- **Code on every box:** experts4bit-qlora 0.58.1 at the lane head, grouped-nf4-gemm 0.51.0 at `30adb1bf` (e4b CI's
  pin), torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2. `CUBLAS_WORKSPACE_CONFIG=:4096:8` was in each
  process's starting environment, as registered. The premise (the route-plan, layer-major and offload test files at the
  lane head) passed 92 of 92 with none skipped on each box.
- **`registration/rpr`, in order** (GitHub's record of the branch, 2026-12-17, UTC):

  | commit | what | pushed |
  |---|---|---|
  | `4c1beff6` | the registration, alone (the branch's creation) | 04:42:57 |
  | `9de7a2d7`, `ead28488` | the change, then the kit | 04:46:54 |
  | `cd190679` | `main` at #2248's merge (`845a5c64`) merged in, for the spare | 13:23:55 |
  | `a791c444` | Amendment 1, alone | 14:15:28 |

- **The owner lines** are on #2247 at 12:07:43Z, 13:24:07Z and 14:15:39Z, one per box, with a worst case of USD 3.78
  each.
- **Each box's `registration.json`** names `bench/rpr/RPR-PREREG.md` as `pushed` on that branch, with the lane head and
  its package tree. `rpr-5090-1`'s record is store-only, because its package tree `2a2dc6fa` was never on `main` and
  `scripts/check_premerge_receipts.py` would refuse it, rightly, for good.
- **Amendment 1** excluded one host, machine 34917 (`rpr-5090-2`'s), for the last spare, and changed nothing else.
- **The kit, as it ran and as it is now.** The kit was the same on all three lane heads, and this pull request first
  carries it byte for byte (its kit commit). A later commit here then changes two of its scripts. That commit brings
  them under three repository-wide rules that the kit predates and that CI applies to any new kit:
  - `rpr_drive.sh` exits through `bench/common/drive_tail.sh` (rc 0 without the success marker is now 24, not 0);
  - the driver decides a dead lane by launch identity (`bench/common/lane_liveness.sh`), not `pgrep`;
  - its rsync fetch carries `--no-links`, and a link in the fetched tree is refused;
  - `rpr_run.sh` carries the pre-install guard fit (rc 41): a 2,400 s install-to-gate allowance, the run's 3,600 s gate
    and the 600 s reserve, with 25 % headroom.

  Lane RPF's kit (728ec770) made the same changes to its copy of this kit. No arm, count, bar or reducer changed.
  - `rpr_box.py`, `rpr_reduce.py` and `rpr_tiny.py` are still the bytes the boxes ran.
  - The runner and the pin the boxes ran are committed in each receipt directory as `rpr_run.sh` and `staged.sha256`,
    at the sha256 their `SHA256SUMS` records.
  - The driver the boxes ran stays in git on `registration/rpr`, at each box's lane head.
  - `tests/test_rpr_results.py` checks the staged copies against the receipts, not against the edited tree.

## Re-deriving the verdicts

For each box: `python bench/rpr/rpr_reduce.py --dir <the box's directory> --out verdict.json --e4b-sha <its lane head>`.

- **Each re-derivation** writes the committed `verdict.json` byte for byte, and its stdout is the box's `RPR_VERDICT`
  line in `summary.txt`. This was checked under Python 3.11 (the boxes', and CI's) on Linux and under Python 3.15 on
  macOS.
- **Python version.** The reducer's one float `sum()` is P7's, over two held-out losses. Python 3.12's compensated
  `sum()` gives the same float for two terms, so the version caveat lane MNULL met does not move anything here.
- **The test.** `tests/test_rpr_results.py` runs all three re-derivations with the interpreter's `sum()` and with a
  left-to-right one, and requires the bytes both ways.

## What it licenses

In the registration's words (`RPR-PREREG.md`, the verdict table and "Consequence, registered now"):

- **P1 HELD:**
  - Licensed: "the change leaves this step's losses and adapter gradients unchanged byte for byte under the deterministic
    mode, on this card and stack".
  - Not licensed: "identity without the deterministic mode, other models or cards".
- **P2 UNTESTED:**
  - Licensed: "nothing about speed; a spare id may be used". The spares are used up (Amendment 1).
  - The consequence for "VOID, or P2 UNTESTED": "a spare id. The earlier reading's numbers are reported beside the
    spare's, never in place."
- **P3:** "a reported S_A, no licence"; not licensed: "a stock-loop claim".
- **P4 HELD:** "the plan memory stated as measured, under the 16 MiB bound".
- **P5 HELD:**
  - Licensed: "no recompute on this configuration routed differently from its forward in these arms".
  - Not licensed: "that none ever does".

**No claim row and no STATUS clause.** The registration grants a claim row and a STATUS clause in one case only, P2
LICENSED with P1 and P5 HELD: "a claim row and one STATUS clause beside P140's". Where P2 is LICENSED but P1 is not
shown, it withholds the row: "no claim row, until identity is shown". It names no row for P2 UNTESTED. So the
identity, memory and routing results above are stated here, as their licences allow, and reach neither the register nor
STATUS. The flag stays opt-in, and no default moves.

## What it does not show

- **Any speed.** P2 is UNTESTED. The faster `on` arms are a description, and the host pattern above is unattributed.
- **Identity outside the deterministic mode.** The speed arms are not reproducible run to run there, flag on or off.
  Their step-0 gradient fingerprints differ between every pair of arms, `off` against `off` included, as the
  registration expected. Their step-0 losses are the same bits in all eight arms of each box (a VOID rung, passed).
- **That no recompute ever routes differently.** P5 covers these arms.
- **Other regimes.** One card class (RTX 5090), one model (Qwen3-30B-A3B), one recipe (P140's), expert offload and e4b's
  reentrant checkpoint. Nothing about other cards, models or recipes, resident training, Hugging Face's non-reentrant
  checkpoint (where the flag does nothing), or longer training.

## Where each number comes from

- **The verdicts:** `receipts/<box>/verdict.json`, written on each box by `bench/rpr/rpr_reduce.py`.
- **Medians, peaks, stagings, held-out losses and the step-0 fingerprints:** `arm_<tag>.json` (`summary`, `steps`,
  `heldout`).
- **P1:** `probe_<tag>.json`: each step's `losses_hex`, `grad_sha` and `rpr` counters, and `adapter_sha_end`.
- **P6:** `census.json`. **The ring:** each arm's `ring` (`staged`, `waits`, `overflow`).
- **The hosts:**
  - CPU and logical CPUs, PCIe link and pinned H2D ceiling: `logs/run.log`;
  - driver and RAM: the store-only `forensics.txt`.
- **Push times:** GitHub's record of `registration/rpr`. **The owner lines:** #2247.
- **Cost, launch-to-finish times and teardown:** the launcher's receipts, which are only in the receipt store.
