# BIX: with the backward's index tensors kept on the device, does backward prefetch's copy overlap the backward and speed up P140's layer-major step? (registered before any run)

Registered 2026-12-18 against experts4bit-qlora `3599af930f564b8e91fc20330aa241ba58c07f9b` (`main`, after XMF's results,
#2293; its package tree `7105ac5b`). The change under test is `E4B_BACKWARD_INDEX_CACHE` (#2303), which is not on `main`
at this commit: it is `feat/bix` `8e8ea870f` (one commit on that `main`; its package tree `46c767b8`). grouped-nf4-gemm is
pinned at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel commit e4b's CI installs) and is not changed.

- **Lane: BIX** (backward indices on the device), named at registration. It has no P-number.
- **Issue: #2303.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class and a spend ceiling.
- **One feature, one pull request** (AGENTS.md section 10): the change, this registration, its amendments, the kit, the
  receipts and the results. The launch commit is the head of `registration/bix` (this registration, then the change
  merged in, then the kit) with current `main` merged in; its package tree is the change's on that `main`.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/bix` (branched from the `main`
  above) before the change is merged into the lane head, before any kit and before any BIX measurement. A change after it
  is a dated amendment in a sibling file, pushed alone, written before the run it affects.
- No default moves on this lane.

## Why

Backward prefetch (`E4B_BACKWARD_PREFETCH=1`, BPF, #2273, on `main`) starts the next layer's expert copy (339,738,624 B on
P140) on a side stream while the backward computes the current layer. BPF's own reading was NO_GAIN by its bar. #2301
records what lanes BPH (#2291) and BPC (#2298) found since (their results are not on `main` at this commit; nothing below
depends on their numbers, which are motivation only): on a GPU-bound host the device's busy time was the same with the
prefetch on and off, so the copies overlapped no kernel; and on one RTX 5090 a 64 KiB pinned host-to-device upload issued
behind such a copy waited for all of it, while a 512 B one did not.

The backward does make such uploads. Each MoE layer's fused training call (`engines/fast.py`,
`fused_experts_train_forward`, the calls at 811 and 842 of `main`) hands grouped-nf4-gemm the routing as host lists
(`sizes`, `expert_ids`, built at 775). grouped-nf4-gemm turns the lists it needs on the device into int32 tensors through
`nf4_grouped.to_device_i32` (632-681 at the pin), which stages them in a pinned ring slot and copies them with
`non_blocking=True` on the current stream (`_PinnedRing.stage`, 530-549): the route plan's sizes and ids
(`nf4_route._build_plan`, 239-245), the LoRA delta's plan (`nf4_qlora.py` 555 and 561; bucketed, 689 and 692), the
M-tiles (`nf4_grouped.build_group_tiles`, 774-826). Under gradient checkpointing each layer's recompute and backward ask
for the same integers again. grouped-nf4-gemm already returns the device tensor an identical earlier upload produced, from
a value-keyed memo (`_to_device_i32`, 684-767: looked up at 721-731, filled at 762-766; on by default, `GNF4_HOST_REUSE`), but it keeps 8 entries
(`_UPLOAD_MEMO_SIZE`, 563), and `layer_major_step` runs every layer's forward before its one backward (`main`'s
`engines/layer_major.py` 409). So in the backward each layer's recompute uploads its indices again, on the compute stream,
just after BPF has issued the next layer's copy on the side stream.

**The change** (`engines/index_cache.py`, `engines/layer_major.py`): with `E4B_BACKWARD_INDEX_CACHE=1`, `layer_major_step`
widens that memo for the step to `capacity(n_layers, M, g) = 4 x n_layers x (M + ceil(M / g))` entries (1,536 on P140 at
`moe_group=1`, 960 at 4), so the recompute and the backward take back the forward's device tensors and upload nothing; when
the step ends the memo's size is put back and the memo trimmed to it, oldest first. A memo hit holds the integers the
upload would have carried, so every kernel reads the same values. Memory: at most 2,359,296 B on P140's step, freed when
it ends.

## The question

On P140's configuration (Qwen3-30B-A3B with its experts offloaded to pinned host memory, `enable_fast_train(dgrad=True)`,
P140's recipe and data, `layer_major_step`, one RTX 5090), with route-plan reuse on (`E4B_ROUTE_PLAN_REUSE=1`) in every
arm as in BPF and BPH, take the eight arms

| arm | `moe_group` | `E4B_BACKWARD_PREFETCH` | `E4B_BACKWARD_INDEX_CACHE` |
|---|---|---|---|
| `off1` | 1 | 0 | 0 |
| `bpf1` | 1 | 1 | 0 |
| `bpfx1` | 1 | 1 | 1 |
| `idx1` | 1 | 0 | 1 |
| `off4`, `bpf4`, `bpfx4`, `idx4` | 4 | as above | as above |

- **Q1 (the lane's test):** at `moe_group=1`, is the step faster with the prefetch and the change (`bpfx1`) than with
  neither (`off1`)?
- **Q2:** at `moe_group=1`, does the device's busy time drop by at least half the prefetched copies' time when both are on?
  That is the mechanism: the copies overlapping the backward's kernels.
- **P2:** does the change leave the backward with no index upload, and the flag-off arms with some?
- **Identity and memory:** are the bytes the same in every arm, and does the change cost no more than 16 MiB?
- **REPORTING:** every other pair (`bpf1` against `off1`, BPH's question again; `idx1` against `off1`, the change alone;
  `bpfx1` against `bpf1`, the change given the prefetch), the `moe_group=4` block's four arms throughout, the uploads per
  arm, and a trace of the uploads during the backward (#2301's first request).

What is not asked: other models, cards or recipes; a default; the stock accumulation loop (the change applies only to
`layer_major_step`); a comparison between `moe_group` values (lanes XMB and RDH); held-out loss at `moe_group=4`.

## The host

BPH's floors as its Amendment 6 left them. Before anything is installed the box's runner calls
`bench/common/host_facts.py`'s `cpu_loop_mops()` (the launcher probe's own function) three times and keeps the largest; it
refuses with **rc 33** under **26.00** or on a Python other than 3.11. It refuses with **rc 16** under **56 GiB** of
`MemTotal` and with **rc 13** under **120 GB** free disk. The run stages no credentials (the model is not gated: the
command sets `HF_TOKEN_FILE=/dev/null`). Any host the launcher offers that meets the floors, the card and the spend ceiling
may run a box; the box's own floors decide. The host's class is reported (below), not chosen.

## What is measured (BPH's kit, extended)

The kit is BPH's (`bench/bph/` on `registration/bph`) by named substitution, in `bench/bix/`. What changes:

- **Eight arms in two blocks.** Every training step presents its four micro-batches sixteen times: a `moe_group=1` block
  (`off1`, `bpf1`, `bpfx1`, `idx1`, each twice) and a `moe_group=4` block (the same four at 4), at the same parameters,
  then one optimizer step.
  - **Inside a block** the order is a 4 x 4 Williams square over the block's arms in the order (`off`, `bpf`, `bpfx`,
    `idx`), rows `(0 1 3 2)`, `(1 2 0 3)`, `(2 3 1 0)`, `(3 0 2 1)`: row `s mod 4` at step `s`, run in order and then
    reversed (eight presentations). The first half's presentations are the `a` draws when `floor(s / 4)` is even and the
    `b` draws when it is odd.
  - **The blocks' order:** the `moe_group=1` block first when `floor(s / 8)` is even, the `moe_group=4` block first when it
    is odd. Over the 32 timed steps (2 to 33) each block goes first 16 times, and within each block each arm-draw takes
    each of the block's eight positions 4 times (the kit's self-test checks both).
  - **The optimizer step** uses the step's last presentation's gradients, as in BPH; every statistic is paired inside a
    block of one step.
  - **The step count** stays P140's: 34 steps (2 warm, 32 timed); 544 presentations.
  - **The wall** is BPH's: `zero_grad` and one `layer_major_step` at the arm's `moe_group`, CUDA-synchronised at both ends,
    without the optimizer step. Both flags are set before each presentation (each is read when a step or a stage starts).
- **The uploads (new, on every presentation).** The box wraps e4b's `train_determinism.deterministic_backward` (the
  context `layer_major_step` runs its one backward in) with a reader of grouped-nf4-gemm's pinned rings: the sum over
  `nf4_grouped._RINGS` of `staged` (pinned uploads) and `overflow` (calls past a slot, which take a pageable, syncing
  copy), and `HOST_REUSE_STATS`' upload hits and misses, at the backward's entry and exit and at the presentation's start
  and end. The **backward's uploads** are `staged + overflow` between entry and exit; the forward's are the rest. Also
  recorded: `index_cache.STATS`' change (`steps`, `capacity`, `trimmed`).
- **The warm-up:** P140's stock forward and backward (both flags off), then one `layer_major_step` per arm on step 0's
  micro-batches, each after a reset, in the order `off1` (layer-major's drift guard runs here), `bpf1` (the process's first
  backward with the prefetch on: it only learns), `bpfx1`, `idx1`, `off4` (XMB's split guard runs here), `bpf4`, `bpfx4`,
  `idx4`.
- **The census:** BPH's, over the eight arms in the warm-up's order.
- **The busy time (after the speed run, before the probe).** Per arm in the warm-up's order: a reset, one untimed
  presentation at the snapshot, then **three** presentations under `torch.profiler` with CUDA activity only (BPH took
  one), each after the gradients are set to None. From each the box takes BPH's busy (the union of every device record)
  and compute (the union of the kernels), the presentation's prefetch copy time (its `E4B_OFFLOAD_STATS` `prefetch`
  copies' summed time), and **the upload trace** (REPORTING): from the profiler's chrome trace, every host-to-device
  `Memcpy` record of fewer than 1 MiB, its bytes, its stream, and its wait (its device start minus the end of the runtime
  call with the same correlation id), and whether a copy of 339,738,624 B was running on another stream when that call
  ended. The trace file is parsed in the box and deleted; only the summary is kept. A profiler or trace that raises is
  recorded and leaves the reading as it is.
- **The identity probe:** BPH's, with the arms extended: under e4b's deterministic mode, twelve arms of 3 steps from the
  snapshot, `moe_group=4` first (`P4_off_1`, `P4_bpf_1`, `P4_bpfx_1`, `P4_idx_1`, `P4_off_2`, `P4_bpfx_2`), then
  `moe_group=1` (the same six with `P1_`), with the held-out loss after each `moe_group=1` arm.
- **Copies, stall and slack:** BPF's records (`E4B_OFFLOAD_STATS`), on every presentation.
- Everything else is BPH's: the stack (with the launch commit), the model and its load, P140's recipe and data, the
  environment, the refusals before anything is fetched. **The premise** is BPH's six test files plus
  `tests/test_backward_index_cache.py` at the launch commit, every item passing and none skipped (rc 25 otherwise): **217**
  items at this registration's lane head (BPH's 181 and the change's 36); the kit pins the count at the launch commit.

## The rule (`bench/bix/bix_reduce.py`)

BPH's rule, per block, over four arms. `n = 48`. A **prefetch arm** is `bpf` or `bpfx`; a **cache arm** is `bpfx` or
`idx`. RPR's counts per call are RPX's at the arm's `moe_group`. Stagings and BPF counters depend on whether the arm
prefetches, never on `moe_group` or the cache.

**1. VOID, the whole reading** (STRICT): BPH's section 1, with this lane's recipe record.

**2. A raise in the warm-up, the census or the speed run decides first:** an out-of-memory error in a cache arm's call is
**REFUSED_MEMORY**; anything else is **VOID**.

**3. The warm-up's terms** (VOID): the calls are not the eight in the registered order; `off1` and `off4` each more than 96
stagings, all `sync`, every BPF counter 0; `bpf1` exactly 96 `sync` and the BPF counters `linked` 47, `backward_sync` 48,
the rest 0 (it learns); `bpfx1`, `bpf4` and `bpfx4` 49 `sync` and 47 `prefetch` with BPF's steady counters; `idx1` and
`idx4` 96 `sync`, every BPF counter 0; the cache arms' `index_cache.STATS` `steps` up by 1 and `capacity` 1,536 (`g = 1`) or
960 (`g = 4`), every other arm's `steps` unchanged.

**4. The census and the speed run** (VOID): BPH's section 4 over eight arms, with the terms of section 3 for every call (a
cold call 96 stagings, a steady one 95; a prefetch arm `sync` 48 steady, 49 cold, and 47 `prefetch`), RPR's counts at the
arm's `moe_group`, the index-cache terms above, 34 steps of sixteen presentations in the registered order, and each
block's step-0 presentations with their gradient comparison.

**HARNESS_ERROR** is the launcher's outcome for a run without the reducer's verdict file. Otherwise the reading is
**VALID**.

## Predictions (written before any data)

**Q1, speed (STRICT; the lane's test).** Read only on a VALID reading. BPF's P2 with `bpfx1` in the place of `on`:
- **the self-pairs first:** `median_s(off1_b / off1_a)` and `median_s(bpfx1_b / bpfx1_a)` both inside **[0.98, 1.02]**;
  outside, **UNTESTED (self-pairs)**;
- then `S_x = median_s(off1_x(s) / bpfx1_x(s))` per draw `x`: **LICENSED** iff `min(S_a, S_b) >= 1.05`; **SLOWER** iff
  `max(S_a, S_b) <= 0.98`; **NO_GAIN** otherwise. The bar is BPF's (RPX's gate, Amendment 1, A1.3).

**Q2, the overlap (STRICT).** Read on a VALID reading. `B(arm)` is the median over the arm's three profiled presentations
of their busy time; `P` is the median over `bpfx1`'s three of their prefetch copy time. **HELD** iff
`B(off1) - B(bpfx1) >= 0.5 x P`; **FALSIFIED** otherwise; **UNTESTED** when a profiled presentation of `off1` or `bpfx1`
is missing or raised, when one of `bpfx1`'s did not make 47 `prefetch` copies, or when `P` is missing or not positive.

**P2, the change's effect on uploads (STRICT).** Over every timed presentation of both blocks: **HELD** iff every cache
arm's backward made 0 uploads (`staged + overflow`) and every other arm's made at least 1; **FALSIFIED** iff a cache arm's
backward made at least 1; **UNTESTED** when a presentation's counts are missing, or when an `off` or `bpf` presentation's
backward made none (then there was nothing to remove).

**Identity (STRICT), BPH's checks over four arms:**
- **P1** (the probe at `moe_group=1`) and **P1x** (at 4): HELD iff `bpf_1`, `bpfx_1`, `idx_1` and `bpfx_2` each match
  `off_1` in every step's losses (hex) and gradient fingerprint and in the adapters' fingerprint at the end; UNTESTED where
  `off_2` does not match `off_1`, an arm raised, or the probe's binding (BPH's, plus the index-cache terms) failed.
- **P4:** the held-out loss after every `moe_group=1` probe arm is `off_1`'s bits (UNTESTED where `off_2`'s is not).
- **P1g**, per block: the step-0 gradients of each of the three other arms' `a` and `b` draws against the block's `off_a`,
  within `max(3 r, 0.01)` (`r` the block's `off_b` maximum relative difference) and a cosine of at least 0.999.
- **P1s**, per block: at every step, each of the three other arms' losses are `off_a`'s bits (UNTESTED where `off_a` and
  `off_b` differ).

Everything the change touches is byte-equal by construction (a memo hit returns the integers an upload would carry), and
the prefetch's bytes are BPF's; the gradients' atomics are the reason P1g is a bound, not equality, as in BPF.

**P3, memory (STRICT), per block, per draw:** the largest timed-step allocated peak of `bpfx` minus that of `bpf`, and of
`idx` minus that of `off`, each at most **16 MiB** (16,777,216 B). The change's bound is 2,359,296 B at `moe_group=1`.

**REPORTING:**
- per block, every pair's `S` (median of the per-step ratio, per draw): `off/bpf`, `off/idx`, `bpf/bpfx`, and at
  `moe_group=4` `off4/bpfx4`; the self-pairs of every arm;
- BPF's `D_g = 47 x tau_g`, the hidden fraction per pair, the prefetch stall and slack;
- per arm, `B`, the compute time, both over the arm's timed median wall, and `B(off) - B(arm)` against `0.5 x P` at both
  `moe_group` values;
- per arm, the median forward and backward uploads (`staged`, `overflow`) and memo hits and misses per presentation;
- the upload trace per arm: the count of uploads under 1 MiB, their bytes (minimum, median, maximum), their waits
  (median, and the count over 1 ms), and how many were issued while a prefetch copy was running and started only after
  it ended;
- the census's flagged synchronising calls per arm;
- **the host's class**, from `off1`: `B(off1)` over `off1`'s timed median wall (the profiler slows the host, so the
  profiled wall is not the denominator): **GPU-bound** at 0.90 or more, **host-bound** at 0.70 or less, **mixed**
  between. It describes the host and decides no verdict.

**What the author expects, before the run.** If the uploads are what holds the compute stream behind the copies, `bpfx1`
hides most of the 47 copies: on PCIe 5.0 about 6 ms each, about 0.28 s of a step near 1.45 s, so `S` near 1.2 and the busy
drop near `P`. If something else on the compute stream also waits for the copies (an upload the change does not reach, a
copy the trace will show), the drop is partial or none. `idx1` alone should be within noise of `off1` (the uploads are a
few microseconds each when nothing is queued ahead of them).

| outcome | probability |
|---|---|
| Q1 LICENSED / NO_GAIN / SLOWER / UNTESTED or VOID | 40 % / 38 % / 2 % / 20 % |
| Q2 HELD / FALSIFIED / UNTESTED | 45 % / 40 % / 15 % |
| P2 HELD | 85 % |
| P1, P1x, P4 HELD | 90 % each |
| P1g, P1s, P3 HELD, each block | 92 %, 92 %, 95 % |

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing about speed; P1, P1x, P4 as scored, and P1g, P1s, P3 where the speed run exists; a spare id may be used | any S, Q2 |
| HARNESS_ERROR (the launcher's) | nothing; a spare id may be used | anything |
| a host refusal (rc 33, 16, 13) | nothing: the box did not start | anything but the refusal |
| REFUSED_MEMORY | the finding that the change does not fit on this card at that `moe_group` | any S |
| Q1 LICENSED | "`E4B_BACKWARD_PREFETCH=1` with `E4B_BACKWARD_INDEX_CACHE=1` speeds up P140's layer-major step at `moe_group=1` by S as measured, on this host (its CPU loop and class stated)" | the speed-up on other hosts; a default |
| Q1 NO_GAIN | the note that the pair's gain on this host was below 1.05 | that it helps nowhere |
| Q1 SLOWER | a finding: the pair slows the step on this host | |
| Q1 UNTESTED (self-pairs) | nothing about speed; a spare id may be used | |
| Q2 HELD | "with the change, the prefetch copies overlap the backward's kernels by at least half their time on this host" | a cause of any S beyond that |
| Q2 FALSIFIED | the finding that the copies still overlap less than half their time with the backward's index uploads removed; read with the upload trace | that uploads never matter |
| Q2 UNTESTED | nothing about overlap | |
| P2 HELD | "the change removes every pinned index upload from the backward of P140's layer-major step" | anything about speed |
| P2 FALSIFIED | the finding that some upload escapes the widened memo (the trace and counts say where) | |
| P1, P1x, P4, P1g, P1s, P3 | as BPH's licence rows, with the change and the pair in the place of the flag | |
| the host's class | a description of this host's step, for reading the S beside it | a cause of any S |

## Consequence, registered now

- **Q1 LICENSED with P2, Q2, P1, P4, and the `moe_group=1` P1g, P1s and P3 HELD:** a RESULTS file; the change's docstring
  may cite it. **No claim row and no default change** from one host: a claim row needs a second host's reading, by
  amendment. The pull request then merges with the change opt-in.
- **Q1 NO_GAIN with Q2 FALSIFIED and P2 HELD:** a RESULTS note and an issue that names what still waits for the copies,
  from the trace; the change merges only if a reviewer judges it worth keeping opt-in, else the pull request carries the
  registration, kit and results without the change, by amendment.
- **Q1 NO_GAIN with Q2 HELD:** a RESULTS note (the copies overlap but the step does not shorten by the bar: the backward
  is then bound elsewhere); the same choice about the change.
- **P2 FALSIFIED:** the change does not do what it says; it does not merge as is; an issue.
- **Any identity check FALSIFIED:** BPF's consequence (a re-run on a spare id first); the change does not merge until it
  is explained.
- **VOID, REFUSED_MEMORY, HARNESS_ERROR, or Q1 UNTESTED (self-pairs):** a spare id.

## Runs, cost and the guards (the cross-lane rules, `bench/common/README.md`)

1. **The launch commit and the stack.** The launch commit is the head of `registration/bix` with `main` merged in. The
   stack is that commit's e4b (its package tree the change's on `main`), grouped-nf4-gemm
   `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2,
   `huggingface_hub>=0.23,<2`, Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` and P140's data slice
   (sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`). A box launched from a later head than an
   earlier box first gets a pre-run note on #2303 listing every change to the measured path since. If another package
   change lands on `main` after a box runs and before this pull request merges, the lane's spare re-runs on the new
   `main` (AGENTS.md section 10).
2. **Run ids:** reading ids `bix-5090-1` to `bix-5090-3`, and retry ids `bix-5090-r1` to `bix-5090-r8` for a box after one
   that was created but did not start. A refusal at create uses no id. Ids are labels, not budget.
3. **Outcome classes** as in the cross-lane rules: refused at create (no id, nothing spent); NOT_RUN; refused before the
   install (the floors: rc 33, 16, 13; the card, torch or CUDA refusals); started.
4. **The cap, the stop and the worst.** At most **2** boxes start. **Two strikes** stop the lane (a started box that was
   not read). Each box's worst case is at most **4.00 USD** (the 2.5 h cap and the 65 GB download at the box's price
   ceiling); a box that does not start costs at most **0.20 USD**. So the lane's worst is 2 x 4.00 + 9 x 0.20 =
   **9.80 USD**, within the **10 USD** the issue plans; the owner line sets the ceiling.
5. **Time.** The wallclock cap is **2.5 h**; expected about 45 minutes (the install and premise, the 61.1 GB fetch, the
   load, the warm-up, the census, 544 presentations at about 1.1 to 1.8 s, the busy times with 24 profiled presentations,
   and a probe of twelve arms).
6. **Pins at the frozen commit, once closed:** the lane's tests read its pins at its frozen commit once it records its
   verdict.
7. **Every reducer gate fails closed:** a missing, `None` or empty input reads VOID or UNTESTED, never a pass; each gate has
   a self-test with its evidence removed.
8. **A fetch never imports links:** the kit fetches through tc1_drive's `rsync -az --no-links`.

- **Box:** one RTX 5090 at compute capability 12.0, meeting the floors above, under the owner line's spend ceiling.
- **Before any box:** the kit's CPU tests (a rehearsal of the real box script and reducer on a tiny model), an independent
  review of the change and the kit, and the launcher's `--validate` on each filled manifest.
