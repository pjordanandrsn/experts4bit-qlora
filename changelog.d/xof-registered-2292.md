### XOF registered (#2292): on OLMoE, `moe_group = 4` under the fp32 router, and that router's held-out cost at `g = 1`

- **`bench/xof/XOF-PREREG.md`**, pushed alone on the protected branch `registration/xof` before the kit and any box. It
  answers #2286. On OLMoE-1B-7B-0924-Instruct with P140's recipe, lane XMF read `moe_group = 4` 1.395x as fast, but its
  warm-up guard failed XMB's gross check: a step-0 loss difference of 0.021. Lane XFF found that departure goes entirely
  through the bf16 router.
- **What it asks, on one RTX 5090:**
  1. Under FRL's fp32 router, does `g = 4` (and `g = 2`) pass XMF's held-out check, at 20 draws an arm against the 0.02 bar?
  2. What does the fp32 router itself cost the held-out loss at `g = 1`, against 20 bf16-router draws on the same box?
- **The kit** (`bench/xof/`) imports lane XNF's arm, receipt and statistics code and XFR's load unchanged. It re-types the
  record checks for OLMoE's counts. `tests/test_xof_kit.py` pins the imported sources by sha256 and rehearses both
  processes and the reducer on CPU.
- **Cost and scope:** no package change, no default, no claim row. Worst case 2.90 USD a box, lane ceiling 8 USD.
