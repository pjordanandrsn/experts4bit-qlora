### RDF results (#2302): 0.59.0 against 0.58.1 on P140's layer-major step on a fast host: SAME at the defaults; `moe_group=4` 1.31x, with route-plan reuse 1.33x, reuse alone 1.05x; every lever's gain smaller than on RDH's host

- **Lane RDF is registered and read** (`bench/rdf/RDF-PREREG.md`, two amendments, each pushed alone before any box). It
  runs lane RDH's box and reducer, unchanged, on a host whose CPU loop reads at least 30.00, and adds Q5: each lever's
  speed-up against RDH's on its slower host.
- **`bench/rdf/RESULTS-rdf.md` reads `rdf-5090-r1`** (one RTX 5090, CPU loop 40.49, VALID, all ten self-pairs inside
  [0.97, 1.03]). S is 0.58.1's step time over 0.59.0's, once per half of the run:
  - **At the defaults: SAME** (1.0023 and 0.9973), inside the ±3 % band.
  - **`moe_group=4`: FASTER**, 1.3130 and 1.3004, inside its band [1.281, 1.361].
  - **`moe_group=4` with `E4B_ROUTE_PLAN_REUSE=1`: FASTER**, 1.3324 and 1.3176, BELOW its band [1.374, 1.460].
  - **Route-plan reuse alone: FASTER**, 1.0584 and 1.0496, inside [1.048, 1.114].
  - **Q5: every lever's gain is SMALLER than on RDH's host** (`moe_group=4` R 0.9416 / 0.9325, with reuse
    0.8553 / 0.8481, reuse alone 0.8576 / 0.8481); the defaults read SAME. The hosts differ in more than their CPU, so
    no cause is claimed.
- **Host memory, REPORTING:** each segment's high-water mark read about 87 GB; the 5-second sampler's largest sample
  split it into 2.3 to 3.5 GB anonymous, 54.8 to 58.4 GB file-backed (the memory-mapped checkpoint) and 20.0 to 21.4 GB
  shared.
- **`docs/REPRODUCE.md`'s release-day table** gains the row and the Q5 sentence the registration grants. No claim row,
  no default change.
- **The id before it, `rdf-5090-1`, measured nothing:** the CPU floor refused its host (17.48) before any install, USD
  0.009, not a strike. The lane spent USD 1.463.
- **Receipts** are under `bench/rdf/receipts/rdf-5090-r1/` (74 files committed, 20 kept only in the receipt store,
  `SHA256SUMS` over all 94). `tests/test_rdf_results.py` re-derives the verdict byte for byte and checks every quoted
  number against it.
