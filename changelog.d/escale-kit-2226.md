### ESCALE registered with its box kit: how grouped-nf4-gemm's decode tile table and its empty tiles scale with the expert count (bench and tests only; #2226)

- `bench/escale/ESCALE-PREREG.md` registers a microbenchmark, before any run, on one RTX 5090 with no model: the one-launch tile
  builder e4b serves at up to 256 routed rows (`build_group_tiles_fused(ids, E, 16, lean=True, sorted_ids=True)`), the cumsum
  rank, the cumsum rank over four programs and the chained builder, at 128 to 16,384 experts and 8 to 512 routed rows, with every
  table checked against an independent host reference; and K25 over the full tile table, its live tiles and a table capped at the
  routed rows, at Qwen3.6-35B-A3B's and Qwen3-30B-A3B's shapes and served plans. Bars on the replication at 128 experts, the
  growth to 256, Triton's compile refusals, the four-program table against the served one, and the empty tiles' cost; rules for a
  fix lane at 256 experts (a cliff, or 17.595 µs a launch: 3 % of Qwen3.6's 16-row step) and for a dead-tile lane (compaction
  1.02). A compile of the served kernel for sm_120 at USD 0 (`bench/escale/preflight/`) sets the growth bar.
- `bench/escale/escale_measure.py` is the measurement (the builders' identity, compile records, profiler device time and
  CUDA-graph time in rotated paired reps; K25's arms), `bench/escale/escale_run.sh` the box side started by
  `bench/tc1/tc1_drive.sh`, `bench/escale/escale_reduce.py` the registered constants and the reducer (standard library only).
- `tests/test_escale_reduce.py` self-tests the reducer on synthetic receipts and kills its plausible wrong versions;
  `tests/test_escale_box_smoke.py` rehearses the box script on a CPU with stand-in kernels and every exit code;
  `tests/test_escale_identity_interp.py` runs the identity arm on grouped-nf4-gemm's real builders under Triton's interpreter. No
  package code changes and no default moves.
