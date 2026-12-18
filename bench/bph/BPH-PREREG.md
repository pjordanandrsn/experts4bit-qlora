# BPH: does backward prefetch speed up P140's layer-major step on a fast-core host, at `moe_group` 1 and 4? (registered before any run)

Registered 2026-12-18 against experts4bit-qlora `5074728fe` (`main`, after XFF's results, #2288). The flag under test is lane
BPF's `E4B_BACKWARD_PREFETCH` (#2273, pull request #2274), which is not yet on `main` at this commit: it was read at
`feat/bpf` `5107b8ce` (the package tree `7105ac5b`, the tree `bpf-5090-4` installed, and the same at
`registration/bpf` `6dea8d55`). grouped-nf4-gemm is pinned at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the
kernel commit e4b's CI installs).

- **Lane: BPH** (backward prefetch on a fast host), named at registration. It has no P-number.
- **Issue: #2291.** It is the work item, and it authorizes no run. A run needs an owner line on the issue that names the
  box class, the pinned host and a spend ceiling.
- **BPH changes no package code.** It measures BPF's flag as `main` ships it. **No box launches before #2274 is on
  `main`**; the launch commit is then `registration/bph` with that `main` merged in, and its package tree must be
  `main`'s (AGENTS.md section 10). Until then the kit is built and tested with #2274's head merged in; that merge carries
  no package code that `main` will not carry.
- **One pull request, after the run** (AGENTS.md section 10): this registration, its amendments, the kit, the receipts
  and the results.
- This text is frozen at the commit that adds it, which is pushed alone on `registration/bph` (branched from the `main`
  above) before any kit and any BPH measurement. A change after it is a dated amendment in a sibling file, pushed alone,
  written before the run it affects.
- No default moves on this lane.

## Why: BPF's NO_GAIN reads host-bound

`bpf-5090-4` (BPF's reading, VALID) found **P2 NO_GAIN**: with the flag on, P140's layer-major step at `moe_group=1` ran at
S = 0.9946 and 0.9959 of the flag off (the bar 1.05; BPF's band 1.10 to 1.40). Its own records say the prefetch did what
it was built to do:

| BPF's timed presentations (medians) | `off` | `on` |
|---|---|---|
| wall | 2.4478 s | 2.4629 s |
| copies, by policy | 95 `sync`, 1,163.3 ms | 48 `sync` (587.7 ms) + 47 `prefetch` (576.6 ms) |
| mean copy | 12.25 ms | 12.24 ms `sync`, 12.27 ms `prefetch` |
| the device's wait for a prefetch / its slack | n/a | 0 ms / 608.3 ms |

The 47 copies left the compute stream, each as long as before, and the device never waited for one, yet the wall did
not move. So on that host the compute stream already had at least that much idle time in the backward: the step was
host-bound there. BPF's design allowed for it ("Where the backward is host-bound it is less, down to nothing").

That host was an AMD EPYC 7763. The launcher's host probe measures every rented host with one fixed single-thread
Python loop (`cpu_loop_mops`, Python 3.11, the best of three runs of 1,000,000 iterations, in million iterations per
second); there it read **23.21**. The hosts BPF's band was drawn from read 26.75 (`rpr-5090-1`) and 35.68
(`rpr-5090-3`). The two that BPF's design called likely host-bound read 23.58 and 18.38.

## The question

On P140's configuration (Qwen3-30B-A3B with its experts offloaded to pinned host memory, `enable_fast_train(dgrad=True)`,
P140's recipe and data, `layer_major_step`, one RTX 5090), with route-plan reuse on (`E4B_ROUTE_PLAN_REUSE=1`) in every
arm as in BPF, **on a host whose single-thread loop measures at least 30.00**, take the four arms

| arm | `moe_group` | `E4B_BACKWARD_PREFETCH` |
|---|---|---|
| `off1` | 1 | 0 |
| `on1` | 1 | 1 |
| `off4` | 4 | 0 |
| `on4` | 4 | 1 |

- **Q1:** at `moe_group=1`, is the step faster with the flag on (BPF's P2, on a fast-core host)?
- **Q4:** at `moe_group=4`, is it? Grouping dispatches each layer's experts once per four micro-batches, so the step
  carries less host work while the 95 copies stay (lane RDH, on one host: `moe_group=4` at 1.39x of `moe_group=1`
  without route-plan reuse, and 1.26x with it, its arm D over arm E). The copies are then a larger share of the step.
- **And:** how busy was the GPU in each arm (a measured share, below), and do the flag's bytes stay the same?

What is not asked: other models, cards or recipes; a default; a comparison between `moe_group` values (lane XMB's and
RDH's); held-out loss at `moe_group=4` (lanes XMB and XN3); a host below the floor (BPF's reading stands for it).

## The host: a measured floor, and pinned machines

- **The floor.** Before anything is installed, the box's runner times the launcher probe's loop with the image's Python
  (the same code and count: `x = (x + i * 7) & 0xFFFF` for `i` in `range(1_000_000)`, best of three). It refuses with
  **rc 33** (a host refusal, before the install) when the interpreter is not Python 3.11, the minor the probe's numbers
  are comparable at, or when the loop reads below **30.00**. The floor sits above every host BPF's design called
  host-bound (18.38 to 23.58) and BPF's own (23.21), and below the faster of BPF's two design hosts (35.68).
- **Pinned machines.** Each box is pinned to one Vast machine (the launcher's `vast_pin_machine`: that machine or
  nothing), named in its owner line, from this list in this order. Each is a past RTX 5090 rental of ours whose probe
  read at least 30 there (the receipt store's `host_facts.json`):

  | order | Vast machine | probe then | that rental |
  |---|---|---|---|
  | 1 | 151350 | 55.62 | `p235-5090-1` (2026-10-24) |
  | 2 | 55756 | 54.45 | `p149b1-5090-5` (2026-10-21) |
  | 3 | 147099 | 45.60 | `p149-5090-2` (2026-10-20) |
  | 4 | 153193 | 35.68 | `rpr-5090-3` (2026-12-17) |
  | 5 | 34707 | 33.70 | `p236-5090-1` (2026-10-24) |
  | 6 | 59007 | 32.53 | `p228-5090-2` (2026-10-23) |

  A pinned machine that is gone, taken or over the ceiling is refused at create; the next on the list is tried with a
  new owner line. A probe value on this list is history, not a guarantee: the box's own floor decides.
- **Excluded,** as in BPF: Vast machines 56838, 34917, 140737 and 19317 (none is on the list).

## What is measured (BPF's kit, extended)

The kit is BPF's (`bench/bpf/`) by named substitution, in `bench/bph/`. What changes:

- **Four arms in two blocks.** Every training step presents its four micro-batches eight times: a `moe_group=1` block
  (`off1`, `on1`, each twice) and a `moe_group=4` block (`off4`, `on4`, each twice), at the same parameters, then one
  optimizer step.
  - **Inside a block** the order is BPF's: the block's row of the 2 x 2 square over its arms (`off`, `on`), row `s mod 2`
    at step `s`, run in order then reversed (`r0 r1 r1 r0`); the first half's presentations are the `a` draws when
    `floor(s / 2)` is even and the `b` draws when it is odd.
  - **The blocks' order:** the `moe_group=1` block first when `floor(s / 4)` is even, the `moe_group=4` block first when
    it is odd. Over the 32 timed steps (2 to 33) each block goes first 16 times, and within each block each arm-draw
    takes each of the block's four positions 8 times.
  - **The optimizer step** uses the step's last presentation's gradients, so the trajectory takes its gradients from
    the `moe_group=1` block at half the steps and from the `moe_group=4` block at the other half. Every statistic is
    paired inside a block of one step, so the trajectory sets the parameters, never a comparison.
  - **The step count** stays P140's: 34 steps (2 warm, 32 timed); 272 presentations.
  - **The wall** is BPF's: `zero_grad` and one `layer_major_step` at the arm's `moe_group`, CUDA-synchronised at both
    ends, without the optimizer step.
- **The warm-up:** P140's stock forward and backward (flag off), then one `layer_major_step` per arm on step 0's
  micro-batches, each after a reset, in the order `off1` (layer-major's drift guard runs here), `on1` (the process's
  first backward with the flag on: it only learns), `off4` (XMB's split guard runs here), `on4`.
- **The census:** BPF's, over the four arms in the warm-up's order, under sync debug mode "warn".
- **The busy share (new; after the speed run, before the probe).** Per arm, in the warm-up's order: a reset, one
  untimed presentation at the snapshot (so the layers stand as in a steady step), then one presentation under
  `torch.profiler` with CUDA activity only. From the profiler's device-side records (kernels, memory copies and sets,
  every stream) the box takes:
  - **busy:** the total length of the union of their intervals;
  - **compute:** the same union over the kernels alone (no copies, no sets);
  - the profiled presentation's wall, against that arm's timed median wall (the profiler's own cost).
  The **busy share** is busy over the profiled wall, and the **compute share** is compute over it. REPORTING only, never
  a gate: a profiler that raises or records no device activity is recorded and leaves the reading as it is.
- **The identity probe:** BPF's, unchanged (eight arms of 3 steps under e4b's deterministic mode, at `moe_group` 4 then
  1, with the held-out loss after the `moe_group=1` arms). Since the warm-up now runs `moe_group=4` first, the probe's
  first `moe_group=4` step meets no split guard; the box still marks a guard wherever one runs.
- **Copies, stall and slack:** BPF's records (`E4B_OFFLOAD_STATS`), on every presentation.
- Everything else is BPF's: the stack (with the launch commit), the model and its load, P140's recipe and data, the
  environment, the refusals before anything is fetched, and the premise. The premise is BPF's six test files at the
  launch commit, **181** items, none skipped (rc 25 otherwise).

## The rule (`bench/bph/bph_reduce.py`)

BPF's rule, per block. `n = 48`. RPR's counts per call are RPX's at the arm's `moe_group`. Stagings and BPF counters do
not depend on `moe_group` (BPF's probe bound them at both).

**1. VOID, the whole reading** (STRICT): BPF's section 1, with this lane's recipe record.

**2. A raise in the warm-up, the census or the speed run decides first:** an out-of-memory error in an `on1` or `on4`
call is **REFUSED_MEMORY**; anything else is **VOID**.

**3. The warm-up's terms** (VOID): the calls are not `off1 on1 off4 on4`; `off1` and `off4` each more than 96 stagings,
all `sync` (their guards' forwards stage more), every BPF counter 0; `on1` exactly 96 `sync` and the BPF counters
`linked` 47, `backward_sync` 48, the rest 0 (it learns, issuing nothing); `on4` 49 `sync` and 47 `prefetch` with BPF's
steady counters (`issued` 47, `consumed` 47, `ready` plus `in_flight` 47, `backward_sync` 1, `linked` 0, `unused` 0).

**4. The census and the speed run** (VOID): BPF's section 4 over four arms. The census: each `off` 96 `sync`, each `on`
49 `sync` and 47 `prefetch` with the steady counters, each with RPR's counts at its `moe_group`. The speed run: 34 steps
of eight presentations in the registered order; the first presentation of step 0 (cold) 96 `sync`; every later `off`
95 `sync`; every later `on` 48 `sync` and 47 `prefetch` with the steady counters; every presentation RPR's counts at its
`moe_group`; each block's step-0 presentations with their gradient comparison.

**HARNESS_ERROR** is the launcher's outcome for a run without the reducer's verdict file. Otherwise the reading is
**VALID**.

## Predictions (written before any data)

For a block `g` in {1, 4} with arms `offg`, `ong`:

**Q1 (g = 1) and Q4 (g = 4), speed (STRICT; the lane's test).** Read only on a VALID reading, each alone. BPF's P2:
- **the self-pairs first:** `median_s(offg_b / offg_a)` and `median_s(ong_b / ong_a)` both inside **[0.98, 1.02]**;
  outside, **UNTESTED (self-pairs)** for that block;
- then `S_g,x = median_s(offg_x(s) / ong_x(s))` per draw: **LICENSED** iff `min(S_g,a, S_g,b) >= 1.05`; **SLOWER** iff
  `max(S_g,a, S_g,b) <= 0.98`; **NO_GAIN** otherwise. The bar is BPF's (RPX's gate).

**Identity (STRICT), BPF's checks:** **P1** (the probe at `moe_group=1`), **P1x** (at `moe_group=4`), **P4** (held-out
after the `moe_group=1` probe arms) as BPF reads them; **P1g** per block (the step-0 gradients of `ong_a` and `ong_b`
against the block's `offg_a`, within `max(3 r, 0.01)` with `r` the block's `offg_b` maximum relative difference, and a
cosine of at least 0.999); **P1s** per block (at every step, `ong_a`'s and `ong_b`'s losses are `offg_a`'s bits; UNTESTED
where `offg_a` and `offg_b` differ).

**P3, memory (STRICT), per block:** BPF's P3: the largest timed-step allocated peak of `ong` minus that of `offg`, per
draw, at most **356,515,840 B** (one staging, 339,738,624 B, plus 16 MiB).

**REPORTING:**
- per block, BPF's: `D_g = 47 x tau_g` (`tau_g` the median over the block's timed `off` presentations of their mean
  `sync` copy), the hidden fraction `h_g,x = median_s(offg_x - ong_x) / D_g`, the prefetch stall and slack;
- the busy and compute shares of each arm (above), and the box's single-thread loop;
- the census's flagged synchronising calls, `ong - offg`, predicted 0;
- **the host's class, from `off1`'s busy share** (registered now): **GPU-bound** at 0.90 or more, **host-bound** at
  0.70 or less, **mixed** between. In `off1` every copy is on the compute stream, so the busy share counts the copies
  and the kernels together: near 1, the device had no idle time for a side stream's copies to save; well below, the
  device waited on the host. Two cautions, stated now: the profiler adds host time, which can only lower the share, and
  one presentation is one sample. The class describes the host; it decides no verdict.

**What the author expects, before the run:**
- If the host is **host-bound**, both Q1 and Q4 read NO_GAIN, as BPF's did.
- If it is **GPU-bound or mixed**, the copies the flag moves can hide behind the backward's kernels, up to `D_g`: on a
  PCIe 4.0 host about 0.57 s (BPF's `tau`, 12.25 ms) and on PCIe 5.0 about half that.
- At `moe_group=4` the step is shorter (about 1.9 s on RDH's host), so the same saving is a larger ratio. The risk is
  that grouping's longer kernels leave the side stream less time per layer.

| outcome | probability |
|---|---|
| Q1 LICENSED / NO_GAIN / SLOWER / UNTESTED or VOID | 40 % / 40 % / 2 % / 18 % |
| Q4 LICENSED / NO_GAIN / SLOWER / UNTESTED or VOID | 50 % / 30 % / 2 % / 18 % |
| P1, P1x, P4 HELD | 92 %, 90 %, 90 % (BPF's read HELD on `bpf-5090-4`) |
| P1g, P1s, P3 HELD, each block | 92 %, 92 %, 90 % |
| the host GPU-bound / mixed / host-bound | 25 % / 45 % / 30 % |

| verdict | licenses | does not license |
|---|---|---|
| reading VOID | nothing about speed; P1, P1x, P4 as scored, and P1g, P1s, P3 where the speed run exists; a spare id may be used | any S |
| HARNESS_ERROR (the launcher's) | nothing; a spare id may be used | anything |
| a host refusal (rc 33) | nothing: the box did not start | anything about the host but its loop |
| REFUSED_MEMORY | the finding that the flag does not fit that block on this card | any S |
| Q1 LICENSED | `E4B_BACKWARD_PREFETCH=1` speeds up P140's layer-major step at `moe_group=1` by S as measured, on this host (its CPU, loop and busy share stated) | the speed-up on other hosts; a default |
| Q4 LICENSED | the same at `moe_group=4` | the same |
| Q1 or Q4 NO_GAIN | the note that the gain on this host was below 1.05 | that it helps nowhere |
| Q1 or Q4 SLOWER | a finding: the flag slows that block's step on this host | |
| Q1 or Q4 UNTESTED (self-pairs) | nothing about that block's speed; a spare id may be used if both blocks are UNTESTED | |
| P1, P1x, P4, P1g, P1s, P3 | as BPF's licence rows, per block where per block | |
| the host's class | a description of this host's step, for reading the S beside it | a cause of any S |

## Consequence, registered now

- **Q1 or Q4 LICENSED, with that block's P1g, P1s and P3 HELD and P1 (or P1x for Q4) HELD:** a RESULTS file; BPF's
  docstring (`engines/offload.py`) may then say the flag's gain depends on the host, citing this reading. **No claim row
  and no default change** from one host: a claim row needs a second host's reading, by amendment.
- **Both NO_GAIN on a host the busy share calls GPU-bound:** a RESULTS note, and an issue asking why the hidden copies
  did not shorten a GPU-bound step.
- **Both NO_GAIN on a host-bound host:** a RESULTS note. The next pinned machine may be read only by amendment.
- **Any identity check FALSIFIED:** BPF's consequence (a fill-on re-run on a spare id first).
- **VOID, REFUSED_MEMORY, HARNESS_ERROR, or both blocks UNTESTED (self-pairs):** a spare id.

## Runs, cost and the guards (the cross-lane rules, `bench/common/README.md`)

1. **The launch commit and the stack.** The launch commit is the head of `registration/bph` with `main` merged in,
   after #2274 is on `main`. The stack is that commit's e4b (its package tree `main`'s), grouped-nf4-gemm
   `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, torch 2.8.0+cu128 (the image's), transformers 5.18.0, bitsandbytes 0.50.2,
   `huggingface_hub>=0.23,<2`, Qwen/Qwen3-30B-A3B @ `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` and P140's data slice
   (sha256 `68e3d31c194ebd8fee4330808a46642f443aecf4e16b78e5eb39fd21b16079c5`). A box launched from a later head than
   an earlier box first gets a pre-run note on #2291 listing every change to the measured path since.
2. **Run ids:** reading ids `bph-5090-1` to `bph-5090-3`, and retry ids `bph-5090-r1` to `bph-5090-r8` for a box after
   one that was created but did not start. A refusal at create (a pinned machine gone, taken or over the ceiling) uses
   no id. Ids are labels, not budget.
3. **Outcome classes** as in the cross-lane rules: refused at create (no id, $0); NOT_RUN; refused before the install
   (the CPU floor, rc 33, a host refusal; the card, disk, RAM, torch or CUDA refusals); started.
4. **The cap, the stop and the worst.** At most **2** boxes start. **Two strikes** stop the lane (a started box that was
   not read). Each box's worst case is **3.93 USD**: the 2.5 h cap at 1.05 USD/h, plus 65 GB at 0.02 USD/GB. A box that
   does not start costs at most its boot and the floor's check, under 0.20 USD (540 s at 1.05 USD/h). So the lane's
   worst is 2 x 3.93 + 9 x 0.20 = **9.66 USD**, within the owner's **10 USD**.
5. **Boot slack.** The runner gates on no time left (no `can_run`): its deadlines are tc1_drive's and the launcher's,
   as in BPF. The wallclock cap is **2.5 h**; expected about 1 hour (the install and premise, the 61.1 GB fetch, the
   load, the warm-up, the census, 272 presentations at about 1.5 to 2.6 s, the busy shares and the probe).
6. **Pins at the frozen commit, once closed:** the lane's tests read its pins at its frozen commit once it records its
   verdict.
7. **Every reducer gate fails closed:** a missing, `None` or empty input reads VOID or UNTESTED, never a pass; each gate
   has a self-test with its evidence removed.
8. **A fetch never imports links:** the kit fetches through tc1_drive's `rsync -az --no-links`.

- **Box:** one RTX 5090 at compute capability 12.0 on a verified/secure host, at most **1.05 USD/h** including storage
  (the policy's rate for the card), the pinned machine only, at least 120 GB free disk and 64 GiB host RAM.
- **Before any box:** the kit's CPU tests (a rehearsal of the real box script and reducer on a tiny model) and the
  launcher's `--validate` on each filled manifest. No A2000 pre-flight.
