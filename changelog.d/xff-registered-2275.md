### XFF registered (#2275): grouped MoE dispatch's route flips under the bf16 and the fp32 router on OLMoE and Mixtral, with its kit (bench and tests only)

Lane XFF asks whether lane XFR's reading on Qwen3-30B-A3B (#2255: the fp32 router removed most of the route flips that
grouping micro-batches into one MoE dispatch causes) carries to OLMoE-1B-7B-0924-Instruct and Mixtral-8x7B-Instruct-v0.1,
one RTX 5090 each, at step 0 of P140's fixture. Qwen3.6-35B-A3B is dropped: `layer_major_step` refuses its class. No run has
happened; none is authorized until #2275 carries an owner line per box. No package change.
- **The registration** (`bench/xff/XFF-PREREG.md`, committed alone before the kit on `registration/xff`): per family, XFR's
  two processes (bf16, then fp32), bindings and repeats, and the predictions: the bf16 flip fraction at `g = 4` (reported),
  P2 by XFR's rule (OLMoE r about 0.2, Mixtral about 0.9), the tie shares, P4 (the fp32 `g = 4` loss gap at most 0.8 of the
  box's own bf16 gap) and P5 (no flip at all).
- **The kit** (`bench/xff/`): `xff_family.py` (the family table, RFM's rows), `xff_run.sh` (XFR's runner by named
  substitution), `xff_box.py` (XFR's box helpers by import, with the family's checks), `xff_reduce.py` (XFR's reducer
  re-typed per family; FRL's rule by import) and a manifest per family.
- **Tests** (`tests/test_xff_kit.py`): the self-tests, the family table against RFM's and the registration, the manifests
  against the runner, and a CPU rehearsal of the real box script under both routers and the real reducer on tiny OLMoE and
  Mixtral checkpoints, which the reducer must VOID.
