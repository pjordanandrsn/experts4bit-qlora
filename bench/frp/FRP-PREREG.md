# FRP pre-registration: the fp32 MoE router as a package option, on OLMoE with `moe_group` grouping

**Status:** registered, not run. Work item: #2297; the proposal it answers is
#2296, the reading behind it #2286.

**Pins.** Written against experts4bit-qlora `main` at `db20b0cab5a28b1af665df84e99b332257f4955b` (package tree
`7105ac5b0e6b8b018879e207627d736bd61899cd`) and grouped-nf4-gemm `30adb1bfa76f95f9ce4a4c29734b8f36de907eca` (0.51.0, the kernel
commit e4b's CI installs). The change this lane measures, the package option, is in this lane's own pull request, after
this file; the box installs the lane head on `registration/frp` with `main` merged in, so its package tree is `main`'s plus
that one new module.

## The change (the pull request this lane belongs to)

A new module, `experts4bit_qlora/engines/fp32_router.py`, with three functions:

- `enable_fp32_router(model)` rebinds every decoder layer's router (`layer.mlp.gate`) to a frozen fp32 copy of itself:
  the hidden state upcast to fp32, the copy (the same class, its weight the bf16 weight upcast exactly) computes the
  logits, routing weights and indices, and the routing weights are cast back to the dtype the stock router returns
  (read once from a probe that draws from a local generator). The copy is held outside the module tree, so parameters,
  `state_dict` and adapters are unchanged.
- `disable_fp32_router(model)` restores every router's stock forward.
- `fp32_router_calls(model)` counts, per layer, the calls the fp32 forward served.

Nothing calls them by default: with the option never enabled, every code path is the one `main` ships, call for call. The
computation is lane FRL's bench switch's (`bench/frl/frl_router.py`), without the bench switch's per-call evidence (it
counts calls only). The module's unit tests (`tests/test_fp32_router.py`) hold, on tiny OLMoE, Qwen3-MoE and Mixtral
models: the same output bytes and input gradient as the bench switch, the stock bytes back after `disable`, the
copy outside the module tree, the refusals (a second enable, a hooked router, a replaced class forward), and a mutant
that skips the upcast failing the byte comparison.

## What is asked

On OLMoE-1B-7B-0924-Instruct (revision `7f1c97f440f06ce36705e4f2b843edb5925f4498`), P140's recipe and data slice, one
RTX 5090, `layer_major_step(..., moe_group=g)` with experts offloaded, `enable_fast_train(dgrad=True)`:

1. **Q1, the held-out check under the package option.** With the option on, does `moe_group = 4` pass XMF's held-out
   check against `moe_group = 1` (lane XOF's rule), as lane XOF read under the bench switch?
2. **Q2, the option is the bench switch.** Are the option's step-0 losses the bench switch's, byte for byte, at
   `g = 1` and `g = 4`?
3. **Q3, speed.** Does the option cost step time at `g = 1` against the stock router, and what is `moe_group = 4`'s
   speed-up under it?

**Not claimed:** anything on another family (Qwen3-30B-A3B's fp32 router cost its held-out loss +0.0119 in lane XNF;
Mixtral's grouping already passed under the stock router in lane XMF), another card, another recipe, or beyond 34 steps.
No default changes on this lane.

## The arms and the run

One box, two processes (`bench/frp/frp_box.py`), each one load (XFR's `load`: P140's load with the router step between
the load and gradient checkpointing) and XMB's warm-up:

- **The package process** enables the option at the router step, then runs 20 rounds of three arms each: `P1` (option on,
  `g = 1`), `P4` (option on, `g = 4`), `B1` (option off, the stock router, `g = 1`). Before each arm the option is set
  for that arm with `enable_fp32_router` / `disable_fp32_router`. Odd rounds run `P1 P4 B1`, even rounds `B1 P4 P1`; the
  first arm of the process is `P1-01`, whose step-0 gradients are the reference for XMB's cosine check.
- **The bench-switch process** loads with lane FRL's switch (`FRL_ROUTER=fp32`) and runs `F1-01` and `F4-01`.

Each arm is XNF's arm (`bench/xnf/xnf_box.py`, `run_arm`): a reset to the snapshot, a new 8-bit AdamW, 34 steps of P140's
plan (2 warm, 32 timed; seq 2048, 2 rows, accumulation 4, lr 2e-4, LoRA r 16 alpha 16, seed 3407) and the held-out loss
on P140's 16 held-out rows, with each step's wall clock and step 0's per-micro-batch losses (as hex) recorded. The only
substitution: the router's call counter reads the option's counter in the package process and FRL's evidence in the
bench-switch process. TF32 off in both processes; `CUBLAS_WORKSPACE_CONFIG` unset; every e4b lever at its default.

**Draws:** 20 per arm. Lane XMF's OLMoE held-out draws had a pooled standard deviation of 0.0047 (57 df); at 20 draws a
zero gap passes the bar nearly always and a 0.005 gap is detected about 91% of the time (lane XOF's power table, same
statistics).

## The rules

**Record checks** (else the reading is VOID, with the reason named): every arm present with 34 steps and a held-out loss,
no OOM or error; the loaded class `OlmoeForCausalLM`; the same plan and held-out rows (sha256) in every record of both
processes; the adapters at the snapshot at each arm's start; the recipe as registered; the router calls per layer, per
arm, are `2 x 34 x ceil(4/g) + 8` (280 at `g = 1`, 76 at `g = 4`) in every option-on and bench-switch arm, and
none (the option off) in every `B1` arm; TF32 off in both processes.

**Gross checks** (XMB's, as lane XOF applies them): the package process's warm-up guard at `g = 4` reads a largest relative
step-0 difference at most `1e-2` (G1), and every `P4` arm's step-0 gradient cosine against `P1-01` is at least 0.9 (G2).
If any `P1` draw's step-0 cosine against `P1-01` is below 0.9, the reference does not reproduce itself and Q1 is
UNTESTED.

**Q1.** XN3's contrast (`bench/xn3/xn3_reduce.py`, `contrast`), `P4` against `P1`, 20 draws each, bar 0.02 nats,
alpha 0.05: **PASSES** on NOISE or WITHIN_BAR_SHIFT with G1 and G2 held; **BEYOND_BAR**; **NOT_PLACED** on
SHIFT_UNSIZED or UNRESOLVED; **GROSS_FAIL** if G1 or G2 fails; **UNTESTED** under the reference rule above.

**Q2.** **BYTE_EQUAL** iff `P1-01`'s step-0 losses (hex, every micro-batch) equal `F1-01`'s and `P4-01`'s equal `F4-01`'s;
else **DIFFERS**, with the largest absolute and relative step-0 loss differences reported. Why bytes are expected: the
option and the switch run the same operations on the same inputs under the deterministic default; the switch's extra
evidence kernels read the logits and write nothing they return.

**Q3.** An arm's wall is the median of its timed steps' walls (steps 2 to 33). Per round `r`, `c_r = wall(P1_r) /
wall(B1_r)` and `s_r = wall(P1_r) / wall(P4_r)`. The halves `a` (rounds 1-10) and `b` (rounds 11-20) each take the median.
- **The option's cost:** **NO_COST** iff `c_a <= 1.03` and `c_b <= 1.03`; **COST** iff both exceed 1.03; else **SPLIT**.
- **`moe_group = 4` under the option:** **FASTER** iff `s_a >= 1.20` and `s_b >= 1.20`; **SHORT** iff both are below
  1.20; else **SPLIT**.

**REPORTING:** `B1` against `P1` held-out, by the same contrast (the router's own cost, inside one process, where lane XOF
read it across two); the step-0 bytes of every `P1`, `P4` and `B1` draw against its first; each arm's peak memory; each
arm's walls.

## Predictions (author's, before any box)

| question | expected | odds |
|---|---|---|
| Q1 | PASSES (lane XOF: NOISE at `g = 4`, gap +0.00015) | PASSES 85%, NOT_PLACED 8%, BEYOND_BAR 2%, GROSS_FAIL or UNTESTED 5% |
| Q2 | BYTE_EQUAL | 85%; DIFFERS 15% (an op order the switch and the option do not share) |
| Q3, cost | NO_COST (#2296: the fp32 router's `g = 1` step about 1.2% slower) | NO_COST 75%, SPLIT 15%, COST 10% |
| Q3, `g = 4` | FASTER (#2296: `S_4` about 1.32 under the fp32 router) | FASTER 80%, SPLIT 12%, SHORT 8% |

## Licences

| reading | licenses | does not license |
|---|---|---|
| Q1 PASSES | on OLMoE, at this recipe and card, `moe_group = 4` under the package option passes XMF's held-out check: the option can be documented for OLMoE grouping | any other family; a default; more than 34 steps |
| Q1 BEYOND_BAR / NOT_PLACED / GROSS_FAIL | the option is not documented for OLMoE grouping; an issue on #2296 | a claim about the bench switch's earlier reading |
| Q1 UNTESTED | nothing; a spare id may be used | |
| Q2 BYTE_EQUAL | the option is the bench switch on this path, so lanes XOF, XFF and XNF's readings carry to it on their models | |
| Q2 DIFFERS | the differences stated; the option's docstring says it is not the bench switch's bytes | that either is wrong |
| Q3 NO_COST / COST / SPLIT | the option's step-time cost at `g = 1` stated against the bar, on this host | a host-free cost |
| Q3 FASTER / SHORT / SPLIT | `moe_group = 4`'s speed-up under the option stated against 1.20, on this host | a claim row for speed (none is granted) |
| VOID or HARNESS_ERROR | nothing; a spare id | |

## Consequence, registered now

- **Q1 PASSES and Q2 BYTE_EQUAL:** the pull request merges with RESULTS; `fp32_router.py`'s docstring and the
  layer-major docs say that `moe_group > 1` on OLMoE wants the option (with Q3's cost), and that on Qwen3-30B-A3B the
  fp32 router costs held-out loss of its own (lane XNF). No default changes; no claim row.
- **Q1 PASSES and Q2 DIFFERS:** the same, and the docstring states the differences.
- **Q1 anything else:** the pull request merges the option undocumented for OLMoE grouping, with RESULTS; #2296 records it.
- **Two consecutive VOID or HARNESS_ERROR** stop the lane until an amendment simplifies the kit.

## Runs, cost and the guards

- **Run ids:** `frp-olmoe-5090-1` reads; `-2` and `-3` are spares under the flicker rule (an id refused before the create,
  or refused by the box before any measurement, is consumed and is not an attempt).
- **Box:** one RTX 5090, compute capability 12.0, at most 1.00 USD/h including storage; host floors: 60 GB free disk,
  56 GiB host RAM. The host exclusions the earlier OLMoE lanes applied stand. The run stages no credentials (the model is
  not gated).
- **Wallclock:** cap 2.5 h. Expected about one hour: the install and premise, the 13 GB fetch, the package process's 60
  arms (lane XOF's arms took 23-34 s each) and the bench-switch process's load and two arms.
- **The package process starts** only with at least 3,000 s left before the deadline less its 600 s reserve (else rc 40);
  the bench-switch process only with at least 900 s left.
- **Worst case:** 2.5 h x 1.00 USD/h + 20 GB x 0.02 USD/GB = **2.90 USD** a box; the lane's ceiling is **8 USD**, spares
  included (routing-and-numerics budget).
- **The premise** (on the card, before the fetch): `tests/test_fp32_router.py`, `tests/test_layer_major_xmb.py`,
  `tests/test_layer_major.py`, `tests/test_offload_hold.py` and `tests/test_rpf_families.py` pass at their exact count,
  none skipped (the count is fixed by the kit commit and checked by the kit's tests).

The kit (the box and reducer scripts, the runner, the manifest template, the kit's tests) follows this file in later
commits; a change to any rule above after this commit is a dated amendment in a sibling file, pushed alone.
