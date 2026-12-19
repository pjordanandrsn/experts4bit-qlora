# BXS: does backward prefetch with the backward index cache keep its speed-up, or at least not slow the step, on a slow-CPU host? The gate for making the pair the default (registered before any run)

Registered 2026-12-19 for #2307, before any BXS box exists. The lane repeats lane BIX (#2303; its registration and
Amendments 1 to 3, `bench/bix/`, and its kit as pull request #2304 merges them) unchanged, on a host of another class:
one whose single-thread CPU loop is slow. It decides whether `E4B_BACKWARD_PREFETCH=1` together with
`E4B_BACKWARD_INDEX_CACHE=1` becomes the default.

The code measured is already on `main` when the box runs: #2304 merges the change before this lane's kit is pushed, and
the box installs this lane's head (this registration, its kit and `main`). Nothing here changes the package.

## Why

BIX read, on one GPU-bound RTX 5090 host (its CPU loop 29.96), that the pair speeds up P140's layer-major step by
S = 1.164 / 1.174 at `moe_group=1` (off1 over bpfx1, the two draws) and by about 1.12 at `moe_group=4`, that the
backward's pinned index uploads fall to zero, that the device's busy time drops by 0.59 s (more than half the 1.13 s the
prefetch copies take), and that every identity and memory check holds. Each flag alone reads as off. BIX's registration
grants no default and no claim row from one host.

A default reaches every host that runs layer-major offload, slow ones included. On a slow host the step spends more of its
time on the host, so the prefetch copies may already hide behind host work (BIX's flag-off arms would then lose less to
the copies), and the pair's own host-side cost (the widened memo, the extra forward tile build) weighs more. The default
is safe only if the pair does not slow such a host.

## The question

On one RTX 5090 whose host's single-thread CPU loop reads between 12.00 and 22.00, with BIX's kit unchanged:

1. **Q1** (BIX's Q1, unchanged): is the pair's speed-up at `moe_group=1` at least 1.05?
2. **Q2** (BIX's Q2, unchanged): do the prefetch copies overlap the backward by at least half their time?
3. **P2** (BIX's P2, unchanged): does the backward make no pinned index upload?
4. **The identity and memory checks** (BIX's P1, P1x, P1g, P1s, P3 and P4, unchanged).
5. **G, the default gate** (new, below): does the pair slow the step at either `moe_group`?

**Not claimed:** another card, model, recipe or link; a host faster than BIX's (BIX covers that class); hosts between
22.00 and 29.96; anything about `moe_group` values other than 1 and 4.

## The host

One RTX 5090 (compute capability 12.0), as BIX. The host's single-thread loop, `bench/common/host_facts.py`'s
`cpu_loop_mops()` (the launcher probe's own function), called three times on the box before anything is installed, the
largest kept, at Python 3.11: **12.00 <= loop <= 22.00**, else the box refuses with **rc 33** (a host refusal, not a
strike). The band: lane RDH's host read 18.41 and the host lane RDF refused read 17.48; under 12.00 a host is too slow to
be the class a user would train on, and the step would not fit the box's deadline.

**Host RAM.** The box refuses with **rc 16** under **60 GiB** of the smaller of `MemTotal` and its own memory limit
(cgroup v2 `memory.max`, else v1 `memory.limit_in_bytes`), and the launcher orders at least 64 GB. Measured, not guessed:
in `rdf-5090-r1` (lane RDF) the sampled peak was 77.6 GB resident, of it 54.8 GB file-backed (the memory-mapped
checkpoint, which the kernel reclaims), 20.0 GB shared and 2.8 GB anonymous; in `bix-5090-1` the anonymous part read
6.05 GB. What the process cannot give back is about 25 to 30 GB, so 60 GiB leaves room for the page cache. BIX's 88 GiB
floor rested on the whole peak and was stricter than the data needed.

**No credentials** on the box, enforced by code as in BIX's Amendment 2: the driver refuses (rc 78) unless
`HF_TOKEN_FILE=/dev/null`, and the runner refuses (rc 9) if `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or `HF_TOKEN_PATH` is
set or `/root/.cache/huggingface/token` exists. The model is not gated.

## What is measured

BIX's box script (`bench/bix/bix_box.py`) and reducer (`bench/bix/bix_reduce.py`), byte for byte as `main` holds them
after #2304, staged and hash-checked: one load of Qwen3-30B-A3B, the warm-up, the census, the interleaved speed run
(arms off, bpf, bpfx and idx at `moe_group` 1 and 4, sixteen presentations a step in BIX's Williams-square order,
route-plan reuse on in all), the busy times, the identity probe. BIX's premise (the change's tests, layer-major's,
prefetch's, the hold's) runs on the card first with its exact count taken at this lane's launch commit.

BXS's runner (`bench/bxs/bxs_run.sh`) is BIX's by named substitution only: the CPU band in place of BIX's floor, the RAM
floor above, BXS's names. BXS's driver (`bench/bxs/bxs_drive.sh`) is BIX's by named substitution. After BIX's reducer
writes `verdict.json`, BXS's gate (`bench/bxs/bxs_gate.py`) reads it and writes `gate.json`; it never edits BIX's verdict.

## The rule

Q1, Q2, P2 and the identity and memory checks: BIX's rules, unchanged (`bench/bix/BIX-PREREG.md`, "The rule", and its
Amendments), BIX's bars: Q1 LICENSED iff min S >= 1.05 with the off1 and bpfx1 self-pairs in [0.98, 1.02], SLOWER iff
both draws <= 0.98, else NO_GAIN.

**G, the default gate** (`bench/bxs/bxs_gate.py`), from BIX's `verdict.json`:

- `S1` = BIX's Q1 S (off1 over bpfx1, per draw); `S4` = BIX's speed report's `off/bpfx` S at `moe_group=4` (per draw),
  with the off4 and bpfx4 self-pairs in [0.98, 1.02].
- **DEFAULT_ON** iff the verdict is VALID; Q1 is not UNTESTED; the off4 and bpfx4 self-pairs are in [0.98, 1.02];
  min(S1) >= 1.00 and min(S4) >= 1.00; and P2, P1, P1x, P1g_1, P1g_4, P1s_1, P1s_4, P3_1, P3_4 and P4 all read HELD.
- **STAY_OPT_IN** iff the verdict is VALID, every one of those is read (none UNTESTED), and min(S1) < 1.00 or
  min(S4) < 1.00 or any of the checks reads FALSIFIED.
- **UNTESTED** otherwise (a VOID verdict, a self-pair outside its band, or any of those checks UNTESTED): a spare id.

Why 1.00 and not 0.98: a default must not slow the host it reaches. The self-pair band bounds the drift a reading may
carry; requiring both draws at or above 1.00 asks the measured step itself not to be slower, not merely "not provably
slower". The cost: a true tie can read 0.99 and keep the pair opt-in. That is the side to err on for a default.

Q2 is not part of the gate: a default needs the step not to slow, not a particular mechanism. It is read and reported.

**REPORTING:** BIX's host class (the busy share); each arm's S against BIX's (`R = S_BXS / S_BIX` per draw, from
`bix-5090-1`'s verdict as committed with #2304); the upload counts and sites; the CPU loop after the run; RSS.

## Predictions (written before any data)

The prefetch copies are bound by the link (BIX's host moved 14.25 GB/s pinned), not the CPU, so their time is about the
same on a slow host. The step is longer on a slow host, so in the flag-off arm more of each copy already hides behind host
work, and the pair has less to win; the index cache also removes host work (637 pinned uploads a step), which a slow host
feels more. We expect the pair to keep a smaller gain.

| reading | probability |
|---|---|
| G DEFAULT_ON / STAY_OPT_IN / UNTESTED | 75 % / 12 % / 13 % |
| Q1 LICENSED / NO_GAIN / SLOWER / UNTESTED or VOID | 40 % / 45 % / 2 % / 13 % |
| min(S1), when read | in [1.02, 1.15] 75 % |
| min(S4) >= 1.00, when read | 85 % |
| Q2 HELD / FALSIFIED / UNTESTED | 35 % / 50 % / 15 % |
| P2 HELD | 95 % (BIX: HELD; the mechanism does not depend on the host) |
| P1, P1x, P4 HELD | 92 % each |
| P1g, P1s, P3 HELD, each block | 93 %, 93 %, 96 % |
| host class host-bound / mixed / GPU-bound | 45 % / 40 % / 15 % |

## Licences

| reading | licenses | does not license |
|---|---|---|
| G DEFAULT_ON | with BIX's reading: "on both host classes measured (single-thread loop 12.00-22.00, and BIX's 29.96), the pair does not slow P140's layer-major step and every identity check holds", so the pair may become the default | a speed-up beyond what each host read; other cards, models or links |
| G STAY_OPT_IN | the finding that on this host the pair slows a `moe_group` or fails a check, as stated; the pair stays opt-in | that it slows every slow host |
| G UNTESTED | nothing; a spare id | |
| Q1 LICENSED (with G DEFAULT_ON) | "the pair speeds up P140's layer-major step at `moe_group=1` by S as measured on this host", and, with BIX's LICENSED reading, a claim row stating both hosts' S | a speed-up on hosts not measured |
| Q1 NO_GAIN / SLOWER | as stated, on this host | |
| Q2, P2, P1, P1x, P1g, P1s, P3, P4 | as BIX's licence rows, on this host | |
| VOID or HARNESS_ERROR | nothing; a spare id | |

## Consequence, registered now

- **G DEFAULT_ON:** one RESULTS pull request for this lane, then a separate package pull request that makes the pair the
  default for layer-major offload (`E4B_BACKWARD_PREFETCH` and `E4B_BACKWARD_INDEX_CACHE` on unless set to `0`), with
  tests that the default path is the measured path, its changelog and docs citing BIX and BXS; then release 0.60.0 in a
  gap with no box in flight. With Q1 LICENSED too, the claim row above lands with the RESULTS.
- **G STAY_OPT_IN:** the RESULTS pull request, and the docs say the pair pays on GPU-bound hosts (BIX) and what it read
  here; no default change.
- **G UNTESTED, VOID or HARNESS_ERROR:** a spare id.
- **Any identity check FALSIFIED:** BIX's consequence (a re-run on a spare id first); no default until it is explained.

## Runs, cost and the guards (the cross-lane rules, `bench/common/README.md`)

- **Runs:** reading ids `bxs-5090-1` to `bxs-5090-3`; retry ids `bxs-5090-r1` to `bxs-5090-r8` for a box refused at a
  host floor (rc 33, 16 or 13) or that never started. Two consecutive VOID or HARNESS_ERROR stop the lane until an
  amendment simplifies the kit.
- **Cost:** one RTX 5090 at no more than 1.05 USD/h, 2.5 h cap, 65 GB download at 0.02 USD/GB: worst case 3.925 USD a
  box; a box refused at the CPU band costs cents. At most two boxes that reach their install; lane ceiling 10 USD, the
  current-work pool. Every box needs an owner line on #2307.
- **Guards:** the runner's pins as BIX's (grouped-nf4-gemm `30adb1bf`, torch 2.8.0+cu128, transformers 5.18.0,
  bitsandbytes 0.50.2, Qwen3-30B-A3B at BIX's revision, P140's data slice by sha256), the lever variables unset, the
  tripwire, BIX's self-tests, the premise's exact count; staged files checked against `bench/bxs/staged.sha256`.
- **Host choices** (which hosts, any pins or exclusions) live with the launcher, not in this repository.
