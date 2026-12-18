### RDH results (#2278): 0.59.0 against 0.58.1 on P140's layer-major step: SAME at the defaults; `moe_group=4` 1.39x, with route-plan reuse 1.56x, reuse alone 1.23x

- **`bench/rdh/RESULTS-rdh.md` reads lane RDH's box `rdh-5090-2`** (one RTX 5090, VALID, all ten self-pairs inside
  [0.97, 1.03]). It installed experts4bit-qlora 0.58.1 and 0.59.0 from their PyPI wheels, proved each by its bytes before
  and after the run, and ran eight processes in the order `A N N A N A A N` on P140's configuration (Qwen3-30B-A3B,
  experts offloaded, `enable_fast_train(dgrad=True)`, `layer_major_step`). S is 0.58.1's step time over 0.59.0's, once
  per half of the run:
  - **At the defaults: SAME** (0.9932 and 0.9970), inside the ±3 % band.
  - **`moe_group=4`: FASTER**, 1.3945 and 1.3945, inside its band [1.281, 1.469].
  - **`moe_group=4` with `E4B_ROUTE_PLAN_REUSE=1`: FASTER**, 1.5578 and 1.5535, inside [1.374, 1.836].
  - **Route-plan reuse alone: FASTER**, 1.2341 and 1.2376, inside [1.048, 1.297].
- **`docs/REPRODUCE.md`'s release-day table** gains the row the registration grants. There is no claim row and no
  default change. RDH times the levers; `moe_group`'s held-out cost stays lane XN3's reading.
- **The first id, `rdh-5090-1`, measured nothing.** The controller refused before staging, because `v0.59.0` is a
  lightweight tag and the driver asked only for an annotated tag's peeled line (USD 0.014). Amendment 1 records it,
  fixes the lookup with a test against both tag forms, and lists the launch-time package diff, which is off the step's
  path. The lane spent USD 1.596.
- **Receipts** are under `bench/rdh/receipts/rdh-5090-2/` (46 files committed, 16 kept only in the receipt store,
  `SHA256SUMS` over all 62). `tests/test_rdh_results.py` re-derives the verdict byte for byte and checks every quoted
  number against it.
