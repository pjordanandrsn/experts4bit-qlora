# FRL's copied files (bench/frl/FRL-PREREG.md, "The kit: copied, changed only as listed")

Each copy below is its source file at its source commit, byte for byte, except where FRL-PREREG.md lists a change; every
change begins with a line marked `# FRL change:`. `tests/test_frl_sources.py` pins each copy's sha256, checks that an
unchanged copy is its source's blob, and, where git holds the source commits, that a changed copy differs from its
source only in marked hunks.

- Part (a): RFM Amendment 4's kit, `registration/rfm-a4` at `5ee72469f5f94e7d59104c691a608c377beed833` (a merge of `main`
  into that branch; its `bench/rfm/` is `6d3867e1`'s).
- Part (b): HTG Amendment 13's kit, `registration/htg-a13` at `ac6ad7b2a3a1bb66c74de1539e3097e4b7876c1e`: the step stage,
  its family row, load and bake, and placement A. Placement B's file and HTG's own manifests are not copied: FRL runs the
  step stage only.

| copy | source | source commit | source blob | copy sha256 | |
|---|---|---|---|---|---|
| `bench/frl/routes/rfm_measure.py` | `bench/rfm/rfm_measure.py` | `5ee72469` | `a710958716b0780d0870cf70e915bfec1df8226a` | `f3a3609aeebb651039d0aaf59056cbac1defda01c0e160dcf631acd8afb247cc` | changed |
| `bench/frl/routes/rfm_family.py` | `bench/rfm/rfm_family.py` | `5ee72469` | `14e08d49aa774af0a126f47f3f02de456706fdf7` | `0be141e87016fe06500d998d76e7a72a656275b798ced104bcb1034f5cc20b67` | unchanged |
| `bench/frl/routes/family-mixtral/rfm_family.env` | `bench/rfm/family-mixtral/rfm_family.env` | `5ee72469` | `d64aa26d168019d2bef01075ef35426c96ffb999` | `54cba9df667e7dbd6c4f9a03788bd6d539660d44e1209345b149d0094fbebfaa` | unchanged |
| `bench/frl/routes/family-olmoe/rfm_family.env` | `bench/rfm/family-olmoe/rfm_family.env` | `5ee72469` | `5239e113275c3bbd6123804f9fd56ce89dd3d65b` | `ad8e21cd5228b35ea8f88fb4db68bc7cd9fda85c22b119dea6ca06c6621b4527` | unchanged |
| `bench/frl/routes/family-qwen36/rfm_family.env` | `bench/rfm/family-qwen36/rfm_family.env` | `5ee72469` | `aec9e7f5a7bd4e01ce3c603d118c641cbde28293` | `23fe1519419482c160e8731ee2072c3b05c54d7243a40f9efc94df4e9526962a` | unchanged |
| `bench/frl/steps/htg_measure.py` | `bench/htg/htg_measure.py` | `ac6ad7b2` | `02e3dbc2235a36e1597d7abe347644d4e4cfa5bd` | `b4d9f8c91f339b55db125dfc3e635a787519c5f3883164095d958d35eeb8e5ea` | changed |
| `bench/frl/steps/htg_family.py` | `bench/htg/htg_family.py` | `ac6ad7b2` | `8ef74f19c0926250bd07867bb5ab6aa073f75a77` | `6ca196afb6b884ecd070a25c71693fa565acc1969ec5310bd5e52880d134b003` | unchanged |
| `bench/frl/steps/family-mixtral/htg_family.env` | `bench/htg/family-mixtral/htg_family.env` | `ac6ad7b2` | `58fd6a89a8c54c49ffd38824d77651537cf9da5f` | `28a2c9fe90316d3d41bc21a5eab133bf81a4fee917633148af5411c3e43e4bfe` | unchanged |

## The changes, as FRL-PREREG.md lists them

`bench/frl/routes/rfm_measure.py` (part (a)):
- the router switch, after the load and before any hook (`FRL.switch(model)` in `_load`), and the receipt's `frl`
  block (the switch's evidence, the probe's dtype, TF32 at start and at the receipt); `main()` refuses to run without
  the switch's hooks, which `frl_measure_routes.py` sets;
- the batch per family (`FRL_BATCH`): Mixtral 16 x 256, the rest 8 x 256;
- in the bf16 processes, the fp32 shadow's top-k set in every pass (`shadow_sets_hex`), computed as RFM's measure
  computes that shadow for R1's margins;
- the gate hook's `changed_share` counts 32-bit patterns for fp32 logits.

`bench/frl/steps/htg_measure.py` (part (b)):
- the router switch at the end of `_load` (after the load and `enable_hybrid_train`, before any hook and before
  `gradient_checkpointing_enable()`), and the receipt's `frl` block; `main()` refuses to run without the switch's
  hooks, which `frl_measure_steps.py` sets;
- the seed `s` (`--seed`, default 1689, HTG's own) sets the global seed, the token ids and the adapters'
  re-initialisation, and the receipt's fixture records it;
- the adapters' A are drawn from a CPU `torch.Generator(s)` (in fp64, cast to the adapter's dtype) and copied to the
  GPU, in HTG's module and tensor order; the sha256 of every adapter tensor after the re-init is recorded;
- a gate hook on every router counts its calls and the logits' dtypes, and keeps each layer's top-2 ids from the first
  router call of each step on the GPU; `_train_loop` copies them to the CPU after the step's `synchronize()`;
- the receipt records `CUBLAS_WORKSPACE_CONFIG`, `E4B_TRAIN_DETERMINISTIC` and the gather mode.
