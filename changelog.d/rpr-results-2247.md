### RPR results (#2247): route-plan reuse leaves P140's step the same bytes (P1, P4 and P5 HELD); its speed is P2 UNTESTED

- **`bench/rpr/RESULTS-rpr.md` reads lane RPR's three RTX 5090 boxes side by side**, as Amendment 1 requires. Each ran
  P140's configuration (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`, P140's recipe) with
  `E4B_ROUTE_PLAN_REUSE` off and on, under `layer_major_step` and the stock loop.
  - **`rpr-5090-1`** read P2 LICENSED (S_L 1.2590), but it is void for citation: its package tree was never on `main`
    (AGENTS.md §10).
  - **`rpr-5090-2` and `rpr-5090-3`** installed `main`'s tree at #2248's merge. Each read P2 UNTESTED: a layer-major
    self-pair fell outside [0.997, 1.003] (0.9517 and 0.9419; 1.0030 and 1.0089).
  - **On every box P1, P4 and P5 held:**
    - under e4b's deterministic mode every loss, gradient and final adapter of the reuse arms is the flag-off arms' bytes;
    - the peak rises by 8.45 MiB at most, against 16 MiB;
    - no recompute routed differently.
- **No speed is claimed.** The `on` arms saved about 0.58 s per step where the flag-off step took about 2.8 to 3.1 s,
  and about 0.13 s where it took about 1.7 s (S_L 1.26, 1.23 and 1.08). That is reported as an observation, not
  attributed.
- **No claim row and no STATUS clause.** The registration grants them only to P2 LICENSED with P1 and P5 HELD. The flag
  stays opt-in.
- **The boxes' directories, byte-identical to the receipt store** with no links, are under `bench/rpr/receipts/`. Their
  store-only files are listed in each `STORE-ONLY.sha256`. `rpr-5090-1`'s `registration.json` is among them, because the
  merge-before-citation check refuses it for good.
- **`tests/test_rpr_results.py` re-derives all three verdicts** byte for byte from the committed receipts. It also
  checks the licence quotes against the registration and Amendment 1, and the staged kit copies against the tree.
- **This pull request also carries the lane's registration, Amendment 1 and kit**, byte-identical to `registration/rpr`.
- **The kit's driver and runner take the cross-lane rules** that CI applies to a new kit, after the boxes ran, as lane
  RPF's copy of this kit did (728ec770):
  - `rpr_drive.sh` exits through `bench/common/drive_tail.sh`, decides a dead lane by launch identity
    (`bench/common/lane_liveness.sh`), and fetches with `--no-links` and a link refusal;
  - `rpr_run.sh` carries the pre-install guard fit (rc 41).

  No arm, count, bar or reducer changes. The runner and the pin the boxes ran are committed in each receipt directory,
  and the results test checks them against the receipts.
