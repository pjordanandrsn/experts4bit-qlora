### XN3 registered (#2253): XMB's held-out check at 12 draws an arm, to tell `moe_group = 2`'s gap from noise (bench and tests only)

Lane XN3 asks whether lane XMB's `g = 2` N3 failure (a held-out gap of 0.0216 against a 0.02 bar, two draws an arm) was
real or two-draw noise, whether `g = 4`'s hold was, and whether the two differ. No run has happened; none is authorized until
#2253 carries an owner line.
- **The registration** (`bench/xn3/XN3-PREREG.md`, committed alone on `registration/xn3` before the kit): what a draw is (the
  same snapshot, seeds and micro-batches; only the backward's nondeterministic arithmetic varies), the noise measured so far
  (0.0104 a draw over five read pairs, against the 0.005 XMB assumed), K = 12 draws at each `g` chosen by a written rule and a
  power table, the rule (per contrast an interval against the 0.02 bar: NOISE, WITHIN_BAR_SHIFT, BEYOND_BAR, SHIFT_UNSIZED,
  UNRESOLVED; `g = 2` against `g = 4`: DIFFER or NOT_DISTINGUISHED; VOID), the predictions and the consequences. Speed is
  reported only.
- **The kit** (`bench/xn3/`): `xn3_box.py` (XMB's box by import: its warm-up, then 12 rounds of `g` = 1, 2, 4 and two
  reporting draws with the deterministic token gather), `xn3_reduce.py` (the rule, with pure-Python t and chi-square
  quantiles), `xn3_power.py` (the registration's power table, by simulation of the shipped rule), `xn3_run.sh` (XMB's runner
  by named substitution) and `xn3_manifest_template.json`.
- **Tests** (`tests/test_xn3_kit.py`): the self-tests; the rule, the noise estimates and the power table against the
  registration; XMB's box pinned to the cited bytes; the runner as XMB's by substitution; the manifest template; and a CPU
  rehearsal of the real box script and reducer on a tiny Qwen3-MoE (the reducer VOIDs it, as it must).
