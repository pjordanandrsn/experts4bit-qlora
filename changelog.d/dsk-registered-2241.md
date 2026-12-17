### DSK registered (#2241): skipping the down projection's forward in the checkpoint recompute, on P140's step on one RTX 5090, with its kit (bench and tests only)

Lane DSK asks whether `E4B_DOWN_SKIP=1` (the change, its own pull request) makes P140's step faster. The configuration is
Qwen3-30B-A3B, experts offloaded, `enable_fast_train(dgrad=True)`, P140's recipe and data, on one RTX 5090. It also asks
whether the bytes that should not move stay put. No run has happened; none is authorized until #2241 carries an owner
line.
- **The registration** (`bench/dsk/DSK-PREREG.md`, committed alone on `registration/dsk` before the change and the kit):
  - the identity that holds and the one that cannot: under e4b's deterministic mode, the step's losses and the last
    decoder layer's expert-adapter gradients are byte-equal, and each mode reproduces itself. The rebuilt routing-weight
    gradient moves everything upstream of a router at bf16 level, and that is reported, not ruled;
  - the bars, from #2241's arithmetic: licence S_L ≥ 1.0204, band [1.0256, 1.0870], self-pairs [0.99, 1.01];
  - memory: on − off ≤ 16 MiB;
  - the checks stay silent;
  - vast machines 56838 and 34917 excluded, the second with RPR Amendment 1's evidence;
  - a worst case of 3.78 USD;
  - the launch commit is the maintainer's merge of `main` into the lane head after the change merges.
- **The kit** (`bench/dsk/`) is lane RPR's by named substitutions:
  - `dsk_run.sh`: pins, refusals, the tripwire (including the change's grouped-nf4-gemm contract), and the premise with
    the real grouped kernels on the card;
  - `dsk_box.py`: one process, with the warm-up that probes every module, the census, eight speed arms in ABBA order,
    and the identity probe from a snapshot with B drawn;
  - `dsk_reduce.py`: the rule, with its self-test;
  - `dsk_drive.sh`, `dsk_tiny.py` and `dsk_manifest_template.json`.
- **Tests.**
  - `tests/test_dsk_kit.py` checks the self-tests, the bars and the premise count against the registration, the staged
    hashes, the manifest and the driver's refusals.
  - `tests/test_dsk_box_smoke.py` runs the real box script and reducer end to end on a CPU, with stand-in kernels.
