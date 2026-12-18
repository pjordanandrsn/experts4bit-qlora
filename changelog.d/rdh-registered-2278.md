### RDH registered (#2278): the release-day head-to-head of 0.58.1 against 0.59.0 on P140's layer-major step (bench and prereg only)

- **`bench/rdh/RDH-PREREG.md`** registers lane RDH before any run: on P140's configuration (Qwen3-30B-A3B under expert
  offload, `enable_fast_train(dgrad=True)`, `layer_major_step`, one RTX 5090), how long a training step takes on
  0.58.1 at defaults (A) and on 0.59.0 at defaults (B), with `moe_group=4` (C), with `moe_group=4` and
  `E4B_ROUTE_PLAN_REUSE=1` (D), and with the reuse alone (E). Both releases run on grouped-nf4-gemm 0.51.0.
  - Each release is its published wheel, installed into its own venv and proven by its bytes with P235's release proof.
    0.59.0's tag commit and wheel digest are launch parameters.
  - Eight processes in the order A N N A N A A N; inside a 0.59.0 process the four arms are paired inside each step.
    Ten cross-process self-pairs inside [0.97, 1.03] bound the drift between releases.
  - B against A reads against a ±3 % band, with no speedup predicted. The token-gather default of #2205 is not on this
    path, so no memory difference is predicted either. C, D and E read against bands from XMB's, RPR's and RPX's
    readings. Held-out loss and peak memory are reporting only.
- **The kit** (`bench/rdh/`): the driver, the runner, the venv builder, the box script, the reducer, P235's provenance
  check by named substitution and its release proof byte-identical, and a manifest template.
- **Tests:** `tests/test_rdh_kit.py` (the constants against the registration, the staged checksums, the borrowed pieces,
  the driver's and the runner's refusals) and `tests/test_rdh_box_smoke.py` (the real box script for all eight segments
  and the reducer on a CPU, with stand-in kernels).
- No package code changes and no default moves.
