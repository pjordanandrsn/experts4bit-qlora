### ESCALE2 registered with its kit: a declared replication of ESCALE's reading of the served tile builder at 256 experts (bench and tests only; #2232)

- `bench/escale2/ESCALE2-PREREG.md` registers, before its run, the successor of ESCALE (#2226), whose two boxes stopped at P0:
  the served one-launch tile builder at 128 experts reads 7.94 / 13.47 and 6.69 / 11.39 µs, faster than the October receipts
  P0 was built on. It runs ESCALE's kit with a replication gate centred on the two boxes' observed readings (declared as
  observed; ±20 % around their geometric mean), asks whether a third RTX 5090 reproduces their readings at 256 experts within
  the same spread, and reads ESCALE's D1 (17.595 µs a launch) and D2 (compaction 1.02) unchanged. The earlier boxes straddle
  D1's threshold, which the registration states in advance.
- `bench/escale2/` holds ESCALE's box script, measurement and reducer at `5d84c330`, byte for byte but for the gate's bars, and
  the manifest template (one RTX 5090, 1.0 h cap, worst case 1.08 USD); `tests/test_escale2_kit.py` pins the files to
  ESCALE's by blob id and checks the bars' arithmetic, the gate in the shipped reducer and the manifest.
