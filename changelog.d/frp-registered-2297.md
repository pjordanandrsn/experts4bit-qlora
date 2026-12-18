### FRP registered (#2297): the fp32 MoE router option measured on OLMoE with `moe_group` grouping

- **`bench/frp/FRP-PREREG.md`** registers lane FRP for the package option #2296 proposes. On OLMoE-1B-7B, P140's
  recipe, one RTX 5090: one process runs 20 rounds of the option on at `g = 1` and `g = 4` and the option off at `g = 1`,
  toggling the option between arms; a second process runs lane FRL's bench switch at `g = 1` and `g = 4`.
  - Q1: XMF's held-out check of `g = 4` against `g = 1` under the option (lane XOF's rule).
  - Q2: the option's step-0 losses against the bench switch's, byte for byte.
  - Q3: the option's step-time cost at `g = 1` (bar 1.03) and `moe_group = 4`'s speed-up under it (bar 1.20).
- **The kit:** `bench/frp/frp_box.py` (XFR's load with the option at the router step; XNF's arm with the router's call
  counter as a parameter), `frp_reduce.py` (XNF's statistics unchanged), `frp_run.sh` (XOF's runner by named
  substitution; premise 99 tests, host RAM floor 56 GiB, no credentials staged), the manifest template, and
  `tests/test_frp_kit.py` (self-tests, the premise count against the collection, and a CPU rehearsal of both processes and
  the reducer).
