### XOF results (#2292): under the fp32 router, `moe_group = 4` and `2` pass the held-out check on OLMoE, and the router costs nothing measurable at `g = 1` (bench and tests only)

- **`bench/xof/RESULTS-xof.md` reads lane XOF's box `xof-olmoe-5090-1`** (one RTX 5090, P140's recipe on
  OLMoE-1B-7B-0924-Instruct, 20 draws an arm). It answers #2286, which lane XMF opened when `moe_group = 4` failed XMB's
  gross check there under the stock bf16 router.
  - **Questions 1 and 2 PASS.** Under lane FRL's fp32 router the warm-up guard reads 0.0 at `g = 2` and `g = 4`, and the
    held-out loss against `g = 1` reads NOISE at both: gap +0.00015 at `g = 4` (95% interval -0.0034 to 0.0037) and
    +0.00023 at `g = 2` (-0.0032 to 0.0036), inside the 0.02 bar.
  - **Question 3 reads NOISE.** The fp32 router's `g = 1` held-out loss against the bf16 router's on the same box: gap
    +0.0021 (95% interval -0.0015 to 0.0056). On Qwen3-30B-A3B lane XNF had reported +0.0119.
  - Reported only: under the fp32 router `S_4` = 1.320 and `S_2` = 1.182 on this box.
- No claim row, no STATUS clause and no default change. A package option for the fp32 router with `moe_group > 1` is
  proposed in its own issue, as the registration allows.
