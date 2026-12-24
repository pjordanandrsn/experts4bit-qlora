### `layer_major_step`'s `route_group` is removed: exact on a card, and no faster (#2333)

- The option shared one routing read among several micro-batches and kept every product unchanged. Lane RGP found it byte-identical to
  the ungrouped step on one RTX 5090, with the reads saved as designed and the same step time
  (`bench/rgp/RESULTS-rgp.md`). Engine code that buys nothing measured does not stay, so the option and its tests go before any release
  carried them. `moe_group` and `E4B_ROUTE_PLAN_REUSE` are unchanged.
- The code is at commit `fbac22e5949362c03eddb688698def4e2d271b32`, on the branch `registration/rgp`. The lane's receipts, results
  and kit stay; the kit runs only at that commit.
