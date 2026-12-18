### XNF registered (#2269): XN3's held-out design under the fp32 router, with a bf16 control on the same box (bench and tests only)

Lane XNF asks whether FRL's fp32 router removes the held-out shift that `layer_major_step(..., moe_group=g)` causes in
training (lane XN3's first box read both grouped arms worse than `g = 1`; lane XFR's fp32 router removed about 95% of
grouping's step-0 route flips). No run has happened; none is authorized until #2269 carries an owner line.
- **The registration** (`bench/xnf/XNF-PREREG.md`, committed alone on `registration/xnf` before the kit): two processes on
  one RTX 5090, 12 draws at each `moe_group` in {1, 2, 4} under the fp32 router, then a bf16-router control at `g` = 1 and 4
  until its deadline; per `g` XN3's contrast against `g = 1` (VANISHES, STAYS, UNRESOLVED), the control's contrast, a
  router-by-group interaction at `g = 4` and an attribution; the power tables, the predictions and the consequences. Speed
  is reported only.
- **The kit** (`bench/xnf/`): `xnf_box.py` (XN3's box by named substitution, with XFR's load and FRL's switch),
  `xnf_reduce.py` (XN3's statistics byte for byte, its checks re-typed for two processes and the switch), `xnf_power.py`,
  `xnf_run.sh` (XN3's runner by named substitution) and `xnf_manifest_template.json`.
- **Tests** (`tests/test_xnf_kit.py`): the self-tests; the imported sources and XN3's statistics pinned; the rule and the
  power tables against the registration; the runner as XMB's by XN3's and XNF's substitutions; the manifest template; and a
  CPU rehearsal of both box processes and the reducer on a tiny Qwen3-MoE (the reducer VOIDs it, as it must).
