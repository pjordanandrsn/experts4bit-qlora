# RGP: does sharing only the routing read speed up a layer-major step without changing it?

Issue: #2333; background in #2286. Code: pull request #2326, with main at `398b62bed9b8f26dc00672b09e94c5ce977a6ba4` merged in.
The box installs the head of `registration/rgp`. Kit: `bench/rgp/`. Written before any data. Nothing here has run on a GPU.

## Question

On Qwen3-30B-A3B with offloaded NF4 experts, P140's recipe and four micro-batches on one RTX 5090:

1. Is `layer_major_step(..., route_group=4)` the ungrouped step **to the byte**: losses, gradients, final adapters, routes?
2. How much faster is it than the best exact step today, `moe_group=1` with route-plan reuse?

Secondary: how much of `moe_group=4`'s gain it keeps, and which products cause the route changes `moe_group=4` makes.

**Not asked again:** `moe_group`'s speed or held-out loss (XMB, XMF, XN3), the fp32 router's flips at the first step (XFR, XFF) or
its training effect (XNF, XOF, FRP). **Not claimed whatever the result:** another model, card or host; any default; that
`moe_group` or the fp32 router is good or bad.

## The change under test

`route_group=g` runs each micro-batch's layer with its expert module deferred, builds the `g` dispatch plans in one host read, then
runs each micro-batch's own expert call and checkpoint in the ungrouped order. Operations and operands are `moe_group=1`'s;
only the host reads differ. With reuse on, reads per step go from 192 (48 layers x 4) to 48.

| arm | call | reuse | plan reads a step |
|---|---|---|---|
| `1off` | `moe_group=1` | off | 384 |
| `1on` | `moe_group=1` | on | 192 |
| `Ron` | `route_group=4` | on | 48, each covering four plans |
| `4on` | `moe_group=4` | on | 48 |

Everything else is at the package's defaults (backward prefetch and the backward index cache on), `enable_fast_train(dgrad=True)`.

## Procedure

One process, one load. LoRA r, alpha, seed, learning rate, data slice and collation are RPX's (`bench/rpx/rpx_box.py`, imported).

1. **Warm-up:** one step per arm from the snapshot (each path's own first-use check runs here), then one more per arm with CUDA's
   sync debug mode counting flagged calls. A raise in the warm-up voids the box; one in the count costs P5 only.
2. **Speed run:** 18 steps, 2 warm and 16 timed, default (not deterministic) mode. Each step presents the same micro-batches eight
   times, every arm twice (draws `a`, `b`), in RPX's Williams order and its mirror. A presentation is `zero_grad` and one
   `layer_major_step`, timed between CUDA synchronisations; one optimizer step follows the eighth. All arms see the same weights.
3. **Probe:** e4b's deterministic mode. Seven trainings of 4 steps, each from the same snapshot with a new optimizer:
   `A_1, D_1, A_2, D_2` (A is `moe_group=1`, D is `route_group=4`, reuse on), `N_1` (D, reuse off), `B_1` (`moe_group=4`), `C_1`
   (each micro-batch routed on its own, the experts merged; bench-only code in `mechanism_cpu.py`). Recorded at each step: loss hex,
   a SHA-256 of the gradients and their summed size, every router call's top-8 set and a 64-bit hash of its input row; at the end, a SHA-256 of the adapters.

## Predictions and the rule

Bars are fixed. A failed precondition reads UNTESTED; it never widens a bar. **A value that cannot be real** (NaN or infinite, a loss
list without four positive losses, no gradient or a zero one, adapters equal to the snapshot at the end, a zero wall, peak or census
count) also reads UNTESTED: two broken arms that agree are not an identity.

| | statement | HELD / LICENSED | FALSIFIED | else |
|---|---|---|---|---|
| **P1** identity | `D_1`, `D_2`, `N_1` equal `A_1` in every loss, gradient hash and final adapter hash | all equal, and no route decision or router input row changed | any differs | UNTESTED if `A_2` is not `A_1` in any of these, an arm is missing, incomplete or did not start from the snapshot, a first-use check ran in the probe, a counter is not the registered one, or a value cannot be real |
| **P2** speed | S_D = median over 16 steps of `1on` / `Ron`, per draw | both draws >= 1.03 | both < 1.01 | INCONCLUSIVE between; UNTESTED if any arm's self-pair (`b`/`a`) is outside [0.98, 1.02], the order or a counter is wrong, steps or arms are missing, or a value cannot be real |
| **P3** share kept | (`1on` - `Ron`) / (`1on` - `4on`), per draw | REPORTED, no bar | | |
| **P4** attribution | route decisions changed against `A_1`, by step | one of the labels below | | UNTESTED on P1's preconditions, applied to `A_1`, `A_2`, `B_1` and `C_1` only |
| **P5** reads | flagged calls, `1on` - `Ron` = 144 (48 x 3) | equal | not equal | UNTESTED if the count raised or an arm's is missing or zero; it reads nothing else |
| **P6** memory | `Ron`'s largest timed peak - `1on`'s <= 256 MiB | so | more | UNTESTED with P2's order, counters or missing steps, or if any arm's peak is missing or zero; a bad wall or loss does not touch it |

P4's labels: `NOTHING_TO_ATTRIBUTE` (B changes no decision); `FORWARD_PRODUCT_TOO` (at the first step C changes a decision, a router
input row or a loss: the adapters are zero there, so a merged frozen product moved it); `ROUTER_AND_ADAPTERS` (C's first step is A's
in all three, and it changes decisions later); `ROUTER_ONLY` (C's first step is A's, and it changes no decision at any step). `own` counts decisions that
changed although their input row did not. Every token slot is counted, padding included, so these counts are not comparable with
XFR's. Decisions cluster by sequence, so no interval is computed and no rate is claimed.

**Priors.** P1 HELD 90%: the same kernels get the same operands; the risk is allocator- or alignment-dependent kernel choice. P2
LICENSED 70%: RPX's slow host priced a read near 3.7 ms (up to 1.23x), while RDF's fast host gained 1.05x to 1.06x from saving 192
reads, which scales to about 1.04x here. P4 `ROUTER_AND_ADAPTERS` 70%: XFR found no expert seed at the first step on this model.
P5 95%. P6 90%.

## What each verdict licenses

| verdict | may be written | may not |
|---|---|---|
| P1 HELD | on this model, card and pins, in deterministic mode, `route_group=4` was byte-identical to `moe_group=1` for 4 steps | identity in the default mode, elsewhere, or for longer |
| P1 FALSIFIED | it is not byte-identical on this card; the docstring is corrected and **no speed is claimed as exact** | that it is worse training |
| P2 LICENSED | the smaller draw's S_D, with the host's single-thread loop beside it | a rate on another host; a default |
| P2 FALSIFIED | no useful gain on this host; the change is not recommended there | no gain on slower hosts |
| P2 INCONCLUSIVE (a draw from 1.01 up to but not including 1.03, or draws on different sides) | "too small to call on this host: between 1 and 3 percent", or the two draws if they disagree, with the host's loop | a gain, its absence, or a second box to settle it |
| P3, reported | the share kept on this host, beside S_D | a share elsewhere |
| P4, any label | the counts, by step, for this box | a rate, an interval, a cause on another model |
| P5 / P6 HELD | the reads saved a step; the extra peak in MiB, on this recipe | a speed, or a bound at other lengths |
| P5 / P6 FALSIFIED | the count or the peak, and that the design note is wrong there | |
| any UNTESTED | which precondition failed | the prediction either way |
| VOID | nothing but why | every number on the box |

P1 decides whether P2 matters: the reducer's `claim` is `S_D` only when P1 is HELD and P2 LICENSED. Otherwise S_D is reported as the
speed of an unproven step and licenses nothing.

**VOID** if: a pin, the card's compute capability or the installed commit is not the registered one; fewer than 48 layers patched or
offloaded; the recipe in the record is not the registered one; the record is a CPU rehearsal's; the warm-up raised or left no record; the box script left
nothing at all.

## The run

- One RTX 5090, at least 60 GiB of host memory (the smaller of MemTotal and the container's limit), at least 120 GB of free disk.
  The host's single-thread loop is recorded, never a refusal.
- Pins: torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2, grouped-nf4-gemm 0.51.0 at
  `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, Qwen/Qwen3-30B-A3B at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, the data slice by
  SHA-256. The staged files are checked against `staged.sha256`.
- Before the download: self-tests, then six test files on the card, exactly 177 passed and none skipped.
- Started by `bench/rgp/rgp_drive.sh` with `TC1_RUNNER=rgp_run.sh`, `TC1_BOX=A`, `HF_TOKEN_FILE=/dev/null`, `GNF4_SHA` at the pin above and
  `TC1_EXTRA_STAGE` naming the runner, `staged.sha256`, the six files it lists and the data slice. The wrapper refuses another
  runner, another pin or a token before anything reaches the box.
- **Stop rule:** a VALID box that reads P1 and P2 (HELD, LICENSED, FALSIFIED or INCONCLUSIVE) ends the lane. One spare at most, inside
  the same ceiling, and only if the box did not start, was refused, read VOID, or read P1 or P2 UNTESTED. Each prediction is taken from
  the first VALID box that reads it; both boxes' receipts and readings are reported, and any disagreement is stated. **S_D is claimed
  only from one box whose own `claim` is `S_D`, and never if either box read P1 FALSIFIED**: verdicts of two boxes are not combined.
- The spend ceiling is the owner's authorization on the issue. More needs a new one.

## Tests that bind it

- `tests/test_layer_major_route_group.py` (41): the shipped code against `moe_group=1`, byte for byte, for groups of 2 and 3, offloaded
  and resident, with and without reuse, down-skip and the fp32 router; the same kernel calls with the same operands; the read
  counts; a backward run on another thread, as a card's engine does; with backward prefetch at its default (the
  other cases set it off), the same copies of the same layers in the same order; the default never enters the path; the refusals; seven mutants, each red.
- `tests/test_route_group_index_cache.py` (2): with the backward index cache at its default, over the kernel package's own upload
  memo, the same uploads as `moe_group=1`, none in the backward, and the same bytes.
- `tests/test_rgp_kit.py` (5): the reducer's 109 cases (NaN, missing rows, a crashed stage and each arm missing among them), the
  box's self-test, box, reducer and runner agreement, staged hashes, the wrapper's refusals, an empty
  directory reading VOID, and a rehearsal of the real box script and reducer as processes on a tiny offloaded bf16 model (a stand-in
  frozen product).
- `bench/rgp/rgp_rehearse.sh`: the whole run offline, driver to verdict, one scene for each registered exit code but 130, and
  for a box script that is healthy, fails to load, is killed part way, or writes nothing (24 scenes), with stand-ins for the connection,
  pip, the card's identity and the download.
- Not covered: the GPU's kernels, a real install or download, the sync count, a timeout, an interrupt, and 12 premise tests that need a card.
