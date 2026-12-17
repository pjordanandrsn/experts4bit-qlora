### XFR registered (#2255): grouped MoE dispatch's route flips under the bf16 and the fp32 router, with its kit (bench and tests only)

Lane XFR asks whether lane FRL's fp32 router makes XMB's cross-micro-batch dispatch (`layer_major_step(moe_group=g)`)
batch-invariant in its routing, on P140's configuration and step-0 fixture (Qwen3-30B-A3B, one RTX 5090; 766 real tokens,
36,768 decisions a pass). No run has happened; none is authorized until #2255 carries an owner line. No package change.
- **The registration** (`bench/xfr/XFR-PREREG.md`, committed alone before the kit on `registration/xfr`): the four channels a
  grouped dispatch can change a decision through, two processes (bf16, then fp32), the bindings and repeats, and the
  predictions: P0 identity per router, P1 and P3 reported, P2 (FRL's P1 rule moved to accumulated flips at `g = 4`; point
  0.75), P4 (the fp32 `g = 4` loss gap at most 7.5e-3, tested only if XMB's bytes reproduce) and P5 (no flip at all).
- **The kit** (`bench/xfr/`): `xfr_run.sh` (XMB's runner by named substitution: pins, refusals, install, tripwire, the 72-test
  premise, the fetch, the two processes, the reducer), `xfr_box.py` (one process per router: FRL's switch by import, the
  warm-up with the change's guards, the recorded passes G1a G2 G4 G1b, the replay R1 R2 R4), `xfr_reduce.py` (the rule; FRL's
  P1 rule and margin bins by import; 12 self-test cases) and `xfr_manifest_template.json`.
- **Tests** (`tests/test_xfr_kit.py`): the self-tests, the bars and fixture against the registration, the manifest template
  against the runner, and a CPU rehearsal of the real box script under both routers and the real reducer, which must VOID it.
