### XMF registered (#2277): does `moe_group = 4` speed up the layer-major step on OLMoE and Mixtral, and at what held-out cost? (bench and tests only)

Lane XMF measures `layer_major_step(..., moe_group=g)` (lane XMB, #2246) on two more MoE families, OLMoE-1B-7B-Instruct and
Mixtral-8x7B-Instruct, in P140's configuration on one RTX 5090 each. No run has happened; none is authorized until #2277
carries an owner line for the box.
- **The registration** (`bench/xmf/XMF-PREREG.md`, committed alone on `registration/xmf` before the kit): the speed reading,
  interleaved inside each step as lane RPX's (`G1` and `G4`, two draws each, self-pairs within [0.98, 1.02]), licensed at
  S_4 of at least 1.05 and a per-step saving of at least the dispatch arithmetic's low end for the family (0.044 s on OLMoE,
  whose calls take grouped-nf4-gemm's fused kernels; 0.686 s on Mixtral, whose calls take its dense route); the held-out
  reading, lane XN3's contrast against the 0.02 bar at K = 20 rounds (fewer only by a time-only deadline rule, at least 12);
  XMB's gross checks; the predictions and the consequences.
- **The kit** (`bench/xmf/`): `xmf_box.py` (XMB's box by import: its warm-up, then the interleaved speed run and the held-out
  rounds), `xmf_reduce.py` (the rule; XN3's statistics block copied byte for byte), `xmf_census.py` and `xmf_positions.json`
  (the dispatch arithmetic), `xmf_power.py` (the power table and K), `xmf_run.sh` (XMB's runner by named substitution, with
  the family table and the guard fit) and the two manifest templates.
- **Tests** (`tests/test_xmf_kit.py`): the self-tests; the rule, the arithmetic and the power table against the
  registration; the borrowed files and the copied block pinned by bytes; the runner as XMB's by substitution; the guard fit;
  the manifest templates; and a CPU rehearsal of the real box script and reducer on a tiny OLMoE and a tiny Mixtral (the
  reducer VOIDs it, as it must).
