# RGP: is `route_group=4` the ungrouped layer-major step to the byte on a card, and is it faster?

Lane RGP ([`RGP-PREREG.md`](RGP-PREREG.md), #2333) asks this on Qwen3-30B-A3B with offloaded NF4 experts, P140's recipe and one RTX
5090. The bars, the preconditions and what each verdict allows were registered before any data. The CPU evidence for the mechanism
is in [`MECHANISM-CPU.md`](MECHANISM-CPU.md); it says nothing about a card or about speed.

**Answer, from one box: yes to the byte, and no faster on that host.** `route_group=4` saved the reads it was built to save, at no
extra peak memory, and the step took the same time. The lane ends here by its stop rule, with no spare run and $1.08 spent.

**`route_group` was therefore removed from the package.** The code the box ran, which this lane's kit needs, is at commit `fbac22e5949362c03eddb688698def4e2d271b32`, on the branch `registration/rgp`.

## Reading

Everything between the two markers is written by [`rgp_page.py`](rgp_page.py) from the committed receipts. Do not edit it by hand:
`tests/test_rgp_results.py` recomputes the verdict and this block.

<!-- rgp_page.py: begin -->
**No speed is claimed.** A claim needs P1 HELD and P2 LICENSED on one box, and no box with P1 FALSIFIED. **No useful gain on this host: S_D = 1.0011 / 0.9983.** Its single-thread loop read 23.93; for scale, the same loop read 17.44 on BXS's box and 40.49 on RDF's box. This says nothing about another host.

| | verdict | from | the registration lets us write | and not |
|---|---|---|---|---|
| **P1** identity | HELD | `rgp-5090-1` | on this model, card and pins, in deterministic mode, `route_group=4` was byte-identical to `moe_group=1` for 4 steps | identity in the default mode, elsewhere, or for longer |
| **P2** speed, S_D | FALSIFIED | `rgp-5090-1` | no useful gain on this host; the change is not recommended there | no gain on slower hosts |
| **P3** share kept | REPORTED | `rgp-5090-1` | the share kept on this host, beside S_D | a share elsewhere |
| **P4** attribution | ROUTER_AND_ADAPTERS | `rgp-5090-1` | the counts, by step, for this box | a rate, an interval, a cause on another model |
| **P5** reads | HELD | `rgp-5090-1` | the reads saved a step; the extra peak in MiB, on this recipe | a speed, or a bound at other lengths |
| **P6** memory | HELD | `rgp-5090-1` | the reads saved a step; the extra peak in MiB, on this recipe | a speed, or a bound at other lengths |

### `rgp-5090-1`: VALID

Host single-thread loop: 23.93.

| | verdict | reading |
|---|---|---|
| **P1** identity | HELD | `D_1`, `D_2` and `N_1` equal `A_1` in every loss, gradient hash, route, router input and final adapter, 4 steps |
| **P2** speed, S_D | FALSIFIED | 1.0011 / 0.9983 (draws a / b) |
| **P3** share kept | REPORTED | 0.022 / -0.036 of `moe_group=4`'s gain; `moe_group=4` itself 1.0528 / 1.0499; both opt-ins against neither 1.0030 / 0.9998 |
| **P4** attribution | ROUTER_AND_ADAPTERS | route decisions changed, by step, in the table below |
| **P5** reads | HELD | 144 flagged syncs saved a step (213 to 69) |
| **P6** memory | HELD | 0.0 MiB more at the peak than `1on` (`4on`: 748.5 MiB) |

| arm | median step, draw a (s) | draw b (s) | self-pair b/a | flagged syncs a step |
|---|---|---|---|---|
| `1off` | 5.4442 | 5.4533 | 0.9987 | 405 |
| `1on` | 5.4411 | 5.4487 | 0.9994 | 213 |
| `Ron` | 5.4232 | 5.4623 | 1.0008 | 69 |
| `4on` | 5.1477 | 5.1889 | 1.0016 | 69 |

In the default mode, which P1 does not cover, `1off`, `1on` and `Ron` gave the same loss bytes in 18 of 18 steps.

Route decisions changed against `A_1` (in brackets: with an unchanged input row). The steps differ in length, so the first row gives each step's own total:

| arm | step 1 | step 2 | step 3 | step 4 |
|---|---|---|---|---|
| all decisions | 53,568 | 32,064 | 80,064 | 62,784 |
| `B_1` | 5,925 (16) | 5,270 (20) | 16,374 (52) | 13,446 (6) |
| `C_1` | 0 (0) | 4,258 (0) | 13,174 (0) | 9,509 (0) |
<!-- rgp_page.py: end -->

Arms: `1off` and `1on` are `moe_group=1` without and with route-plan reuse, `Ron` is `route_group=4` with reuse, `4on` is
`moe_group=4` with reuse. S_D is the step time of `1on` over `Ron`, so above 1 is faster. `B_1` is `moe_group=4` and `C_1` is
`moe_group=4` with each micro-batch routed on its own, both in deterministic mode.

## What it means

- **On this host the saved reads are not where `moe_group=4`'s speed comes from.** `Ron` and `4on` make the same number of flagged
  syncs a step, and only `4on` is faster. What `4on` does and `Ron` does not is run the micro-batches' MoE block as one, and that is also what
  changes the routes. Sharing the reads alone keeps the routes but none of the speed here.
- **The card shows the CPU's pattern.** With each micro-batch routed on its own (`C_1`), the first step has the ungrouped losses and routes, and
  the routes differ from the second step, after the first update. `B_1` moves routes from the first step.
- **The registration's prior was wrong.** It put P2 LICENSED at 70 percent, scaled from RDF's box, a faster host where saving reads did pay.
  Here neither `route_group=4` nor route-plan reuse (`1on` against `1off`, not a registered reading) shows a gain. This lane does not say
  why the two boxes differ.
- **Not tested: a slower host.** RPX priced a read much higher on one.

No row goes in the claims register.

## What this lane cannot show, whatever it reads

Identity in the default (not deterministic) mode or beyond four steps; a rate on another host, card or model; held-out quality;
whether `route_group` should be a default.
