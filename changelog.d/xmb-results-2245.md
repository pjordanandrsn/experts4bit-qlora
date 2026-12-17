### XMB results (#2245): one MoE dispatch per four micro-batches makes P140's layer-major step 1.321 times as fast on one RTX 5090 (g = 4 LICENSED, g = 2 NUMERICS_FALSIFIED)

- **`bench/xmb/RESULTS-xmb.md` reads lane XMB's spare RTX 5090 box, `xmb-5090-2`.** It ran P140's configuration
  (Qwen3-30B-A3B under expert offload, `enable_fast_train(dgrad=True)`, P140's recipe) under `layer_major_step` at
  `moe_group` 1, 2 and 4.
  - **g = 4 LICENSED:** the step's median falls from 1.532 / 1.517 s to 1.146 / 1.148 s, S_4 = 1.3211 against a bar of
    1.05, inside the predicted band [1.07, 1.55], with every self-pair inside [0.97, 1.03]. The held-out loss is within
    0.0028 of `moe_group=1`'s (bar 0.02), the gross checks held, and the timed peak is 0.55 GiB higher.
  - **g = 2 NUMERICS_FALSIFIED:** S_2 = 1.2075, but the held-out gap is 0.0216 against 0.02. #2253 asks why before any
    further run; no cause is claimed.
  - The first box, `xmb-5090-1`, read VOID (two self-pairs outside the band) and is void under AGENTS.md section 10 as
    well. Its numbers are reported beside the spare's.
- **Both boxes' directories, byte-identical to the receipt store** with no links, are under `bench/xmb/receipts/`. Their
  store-only files, the void box's `registration.json` among them, are listed in `STORE-ONLY.sha256`.
- **`tests/test_xmb_results.py` re-derives both verdicts** byte for byte from the committed receipts, checks the licence
  quotes against the registration, and checks the kit and the staged copies against the tree.
- **One claim row, one STATUS clause and one README sentence**, within the registration's licence: `moe_group=4` on
  this configuration on the RTX 5090 class. `moe_group` stays opt-in, default 1; no default moves.
- **This pull request also carries the lane's registration and kit**, byte-identical to `registration/xmb` at
  `fe2f67f5`. The change itself reached `main` in #2246.
