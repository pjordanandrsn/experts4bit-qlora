### XMF results (#2277): `moe_group=4` steps 1.51× as fast on Mixtral-8x7B within the held-out bar (LICENSED); on OLMoE-1B-7B 1.39× but past the gross bar (NUMERICS_FALSIFIED)

- **`bench/xmf/RESULTS-xmf.md` reads lane XMF's two boxes** (each one RTX 5090, P140's recipe under expert offload,
  `layer_major_step` at `moe_group` 1 against 4, 20 held-out draws an arm).
  - **Mixtral-8x7B-Instruct-v0.1 (`xmf-mixtral-5090-r1`): LICENSED.** S_4 = 1.5128 (draws 1.5140 and 1.5128), a saving of
    1.350 s a step against the 0.686 s bar; the held-out loss after 34 steps is 0.009 lower at `moe_group=4` (95% interval
    of the gap -0.0123 to -0.0057, inside the 0.02 bar: WITHIN_BAR_SHIFT); the gross checks held; 453 MiB more peak.
  - **OLMoE-1B-7B-0924-Instruct (`xmf-olmoe-5090-1`): NUMERICS_FALSIFIED.** The speed reads 1.3947, above its band, but the
    warm-up guard's grouped losses at `g = 4` depart from the stock forward's by a relative 0.02096 against 0.01, so the
    lever is not recommended for OLMoE. #2286 asks about the grouped path there; lane XOF (#2292) tests it under the fp32
    router. `g = 2` reads NOISE.
- **One claim row** (`e4b.train.xmf.moe-group-4.layer-major-offload.mixtral.5090.2026-12-18`), a STATUS clause and a
  README sentence, as the registration grants for Mixtral. `moe_group` stays opt-in, default 1.
- **The first Mixtral box, `xmf-mixtral-5090-1`, refused before its install** (no Hugging Face token staged: the
  controller's token check failed closed on a new field in the Hub's answer; fixed in #2285; Amendment 1). USD 0.055.
