### FRL's box kits, reducer, switch and Stage 0 (bench and tests only; #2224)

- `bench/frl/frl_router.py` is the switch `FRL_ROUTER=fp32`: every decoder layer's router runs a frozen fp32 copy of
  itself (the same class, the weight upcast exactly), held outside the module tree, on the upcast hidden state, and
  hands on routing weights in the stock router's dtype, read from a probe on a local generator. It refuses while the
  `kernels` package imports, after gradient checkpointing or a hook, and records per layer the calls, the logits'
  dtype, the share of exactly-bf16 logits, the weight's bit equality and the weights' dtype.
- Part (a) copies RFM Amendment 4's route stage and family table into `bench/frl/routes/`, part (b) HTG Amendment
  13's step stage and Mixtral's family row into `bench/frl/steps/`, each change marked `# FRL change:` and each copy's
  source commit, blob and sha256 in `bench/frl/SOURCES.md`. `frl_measure_routes.py` and `frl_measure_steps.py` set TF32
  off and hand the copies the switch; `frl_run_routes.sh` and `frl_run_steps.sh` are the box sides, in the
  registration's process order, with RLG Amendment 1's model download; `bench/frl/manifests/` holds the seven boxes.
- `bench/frl/frl_reduce.py` reads P1 to P8 and the lane's answers with the standard library only; P1's exact interval
  is decided in integers.
- `tests/test_frl_router.py`, `tests/test_frl_reduce.py`, `tests/test_frl_routes_smoke.py`,
  `tests/test_frl_steps_smoke.py` and `tests/test_frl_sources.py` are Stage 0 on a CPU.
- `bench/frl/preflight/` is the GPU pre-flight, a shake and never a reading, launched through `tc1_drive.sh` as box
  `frl-preflight-5090-1`. `build_tiny.py` builds a tiny stand-in per family from the pinned config, the real
  checkpoint's tensor names (pinned in `frl_checkpoint_keys.json`) and its tokenizer. `frl_run_preflight.sh` then runs
  every part (a) process for the four families and every part (b) step process through the arena bake and the hybrid
  path, and `check_preflight.py` binds each receipt at the stand-in's width. `tests/test_frl_preflight.py` builds and
  loads each stand-in with the real loader and rehearses the box script dry.
