### XFF results (#2275): the fp32 router removes every route flip grouping causes on OLMoE, and almost none on Mixtral (bench and tests only)

- **`bench/xff/RESULTS-xff.md` reads lane XFF's two boxes** (one RTX 5090 each). At step 0 of P140's fixture, under
  expert offload and `layer_major_step`, each counted the routing decisions that `moe_group` changes under the stock bf16
  router and under lane FRL's fp32 router, on one family.
  - **OLMoE-1B-7B-0924-Instruct (`xff-olmoe-5090-1`): P2, P4 and P5 HELD.** Grouping's accumulated flips at `g = 4` fall
    from 603 (bf16) to 0 (fp32), and the loss gap from 0.02096 to 0: lane XFR's reading carries to OLMoE.
  - **Mixtral-8x7B-Instruct-v0.1 (`xff-mixtral-5090-2`): P2 and P5 FALSIFIED, P4 HELD.** The fp32 router leaves 232 of
    257 (r = 0.9027, 95% interval 0.7526 to 1.0823), with no local flip, yet the `g = 4` loss gap halves (0.00687 to
    0.00328): XFR's reading does not carry to Mixtral.
  - `xff-mixtral-5090-1` measured nothing: the token check had called the Hugging Face token unverified (Amendment 2, the
    same fix as #2285).
- **No claim row, no STATUS clause and no default move:** the registration grants none. `moe_group` stays opt-in, and the
  fp32 router stays a bench switch.
- **Each box's directory**, byte-identical to the receipt store, is under `bench/xff/receipts/`. Its store-only files are
  listed in `STORE-ONLY.sha256`.
- **`tests/test_xff_results.py` re-derives each verdict** from the committed receipts: byte for byte on Linux, and off
  Linux only the interval ends may differ, within 1e-12. It also checks the licence rows and every quotation against the
  registration, the kit and the staged copies against the tree, and that no claim row or STATUS clause names XFF.
- **This pull request also carries the lane's registration, both amendments and its kit**, byte-identical to
  `registration/xff` at `3b0458bd`.
