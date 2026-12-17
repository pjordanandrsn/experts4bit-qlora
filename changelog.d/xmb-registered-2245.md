### XMB registered (#2245): `layer_major_step(moe_group=g)` at g = 1, 2, 4 on one RTX 5090, with its kit (bench and tests only)

Lane XMB asks whether one MoE dispatch per group of micro-batches (#2246) makes `layer_major_step` faster on P140's
configuration (Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's recipe and data), inside the card's
memory and without a gross change to the losses, the gradients or the held-out loss. No run has happened; none is authorized
until #2245 carries an owner line.
- **The registration** (`bench/xmb/XMB-PREREG.md`, committed alone before the change and the kit on `registration/xmb`): the
  fixture census (a median of 183 positions a micro-batch, 737 a `g = 4` group; no dispatch reaches grouped-nf4-gemm's
  bucket gate), the M-invariance finding (`g > 1` cannot keep layer-major's byte-equal losses: the router's GEMM and the
  adapter delta's products run at the group's row count; the split alone stays exact, and the change checks it), the rule
  (VOID, SPLIT_INEXACT, REFUSED_MEMORY, NUMERICS_FALSIFIED, NO_GAIN, LICENSED_SPEED_ONLY, LICENSED), the bars with their
  basis (speed 1.05, memory 24 GiB, gross checks 1e-2 and cosine 0.9, held-out 0.02) and the predictions (`S_4` in
  [1.07, 1.55]).
- **The kit** (`bench/xmb/`): `xmb_run.sh` (the box side under `bench/tc1/tc1_drive.sh`: pins, lever and card refusals, the
  install, the tripwire, a 72-test premise on the card, the fetch), `xmb_box.py` (one process: P140's fixture by import, the
  warm-up at g = 1, 2, 4 with both guards, the arms G1a G2a G4a G4b G2b G1b, step-0 gradient comparisons), `xmb_reduce.py`
  (the rule, 49 self-test cases), `xmb_census.py` (the fixture table and the speed model's tile ratios) and
  `xmb_manifest_template.json`.
- **Tests** (`tests/test_xmb_kit.py`): the three self-tests; the reducer's bars against the registration; the manifest
  template against the runner and its guards; and a CPU rehearsal that runs the real box script and the real reducer as
  processes on a tiny Qwen3-MoE (every arm, the counters' grouping, the step-0 comparisons; the reducer VOIDs it, as it
  must).
