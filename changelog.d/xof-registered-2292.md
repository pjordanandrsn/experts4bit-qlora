### XOF registered (#2292): on OLMoE, `moe_group = 4` under the fp32 router, and that router's held-out cost at `g = 1`

- **`bench/xof/XOF-PREREG.md`**, pushed alone on the protected branch `registration/xof` before the kit and any box, with
  Amendment 1 (`XOF-PREREG-AMENDMENT-1.md`), also pushed alone before the kit's changes.
- **Why, on OLMoE-1B-7B-0924-Instruct with P140's recipe** (it answers #2286):
  - lane XMF read `moe_group = 4` 1.395x as fast, but GROSS_FAIL on XMB's warm-up guard, at a relative step-0 loss
    difference of 0.02096;
  - lane XFF counted grouping's accumulated route flips at `g = 4`: 603 under the bf16 router and 0 under FRL's fp32
    router, where the same guard read 0.
- **The questions, on one RTX 5090:**
  1. Under the fp32 router, does `g = 4` (and `g = 2`) pass XMF's held-out check, at 20 draws an arm against the 0.02 bar?
  2. What is the fp32 router's held-out difference at `g = 1`, against 20 bf16-router draws on the same box?
- **The kit** (`bench/xof/`):
  - It imports lane XNF's arm, receipt and statistics code and XFR's load unchanged.
  - It re-types the record checks for OLMoE's counts.
  - `tests/test_xof_kit.py` pins the imported sources by sha256 and rehearses both processes, the deadline and the
    reducer on CPU.
- No package change, no default, no claim row. Worst case 2.90 USD a box; lane ceiling 8 USD.
