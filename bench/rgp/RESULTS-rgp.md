# RGP: is `route_group=4` the ungrouped layer-major step to the byte on a card, and is it faster?

Lane RGP ([`RGP-PREREG.md`](RGP-PREREG.md), #2333) asks this on Qwen3-30B-A3B with offloaded NF4 experts, P140's recipe and one RTX
5090. The bars, the preconditions and what each verdict allows were registered before any data. The CPU evidence for the mechanism
is in [`MECHANISM-CPU.md`](MECHANISM-CPU.md); it says nothing about a card or about speed.

## Reading

Everything between the two markers is written by [`rgp_page.py`](rgp_page.py) from the committed receipts. Do not edit it by hand:
`tests/test_rgp_results.py` recomputes the verdict and this block.

<!-- rgp_page.py: begin -->
**Not run.** No box has reported, so this page holds no number and no verdict.
<!-- rgp_page.py: end -->

Arms: `1off` and `1on` are `moe_group=1` without and with route-plan reuse, `Ron` is `route_group=4` with reuse, `4on` is
`moe_group=4` with reuse. S_D is the step time of `1on` over `Ron`, so above 1 is faster. `B_1` is `moe_group=4` and `C_1` is
`moe_group=4` with each micro-batch routed on its own, both in deterministic mode.

## What this lane cannot show, whatever it reads

Identity in the default (not deterministic) mode or beyond four steps; a rate on another host, card or model; held-out quality;
whether `route_group` should be a default.
