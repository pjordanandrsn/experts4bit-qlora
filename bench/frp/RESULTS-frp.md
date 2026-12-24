# FRP read: under the fp32 router package option, `moe_group = 4` passes the held-out check on OLMoE-1B-7B (Q1 PASSES), and the option is lane FRL's bench switch byte for byte (Q2 BYTE_EQUAL); its speed is not read (Q3 UNTESTED)

Registered in [`FRP-PREREG.md`](FRP-PREREG.md); the work item is #2297, the proposal #2296. The registration was pushed
alone on the protected branch `registration/frp` before the package option, the kit and any box, and its one amendment,
[`FRP-PREREG-AMENDMENT-1.md`](FRP-PREREG-AMENDMENT-1.md), was pushed alone before any box. The change the lane measures,
`experts4bit_qlora/engines/fp32_router.py`, ships in the same pull request, opt-in; no default changes.

**The question.** On OLMoE-1B-7B-0924-Instruct, P140's recipe and data, one RTX 5090, `layer_major_step` with experts
offloaded and `enable_fast_train(dgrad=True)`: with the package option `enable_fp32_router` on, does `moe_group = 4` pass
XMF's held-out check against `moe_group = 1` (Q1)? Are the option's step-0 losses lane FRL's bench switch's, byte for byte
(Q2)? What does the option cost at `g = 1`, and what is `moe_group = 4`'s speed-up under it (Q3)?

## The reading (`frp-olmoe-5090-2`)

**READ.** Every record check held: 62 arm records with 34 steps and a held-out loss each, no OOM or error, the router's
call counts as registered in every arm, `B1`'s step-0 bytes different from `P1`'s in every round, the package process's
file hashes present, TF32 off in both processes.

| question | reading | numbers |
|---|---|---|
| **Q1**, `P4` against `P1`, 20 draws each | **PASSES** (NOISE) | gap +0.00127 (`P4` 1.02263, `P1` 1.02136); 90% interval -0.00127 to 0.00380, 95% interval -0.00178 to 0.00431, bar 0.02, 38 df |
| gross checks | held | G1: the warm-up guard at `g = 4`, largest relative step-0 difference 0.0 (bar 1e-2); G2: every `P4` arm's step-0 gradient cosine against `P1-01` at least 0.99996 (bar 0.9) |
| **Q2**, step-0 losses (hex, every micro-batch) | **BYTE_EQUAL** | `P1-01` = `F1-01` and `P4-01` = `F4-01`, largest difference 0; every `P1`, `P4` and `B1` draw repeated its first draw's step-0 bytes (A1.3) |
| **Q3**, the option's cost at `g = 1` | **UNTESTED** (self-pairs, A1.5) | computed, not read: NO_COST, halves 1.0077 and 0.9975 against 1.03 |
| **Q3**, `moe_group = 4` under the option | **UNTESTED** (self-pairs, A1.5) | computed, not read: FASTER, halves 1.3389 and 1.3389 against 1.20 |

**Why Q3 is UNTESTED.** Amendment 1 (A1.5) reads Q3 only if each arm kind's median wall in half `a` (rounds 1-10) over
its median wall in half `b` (rounds 11-20) lies in [0.98, 1.02]. `B1` read 0.9953 and `P4` 1.0181, inside; `P1` read
**1.0339**, outside: its median timed wall was 0.4366 s in half `a` and 0.4223 s in half `b`, while `B1`'s stayed at
0.4337 s and 0.4358 s. `P1` is the numerator of both of Q3's ratios, so neither is read. The registration's
licence for this reading is "nothing about the option's cost or `moe_group = 4`'s speed-up; the drifting kind and its
ratio are stated".

### Reported (no reading rests on these)

- **The router's own held-out cost** inside one process (`P1` against `B1`, the same contrast): gap +0.00195 (`P1`
  1.02136, `B1` 1.01941), 95% interval -0.00092 to 0.00481: NOISE. Lane XOF read it across two processes.
- **Pooled held-out standard deviation** over the three kinds: 0.00438 (57 df; 95% interval 0.00370 to 0.00537), against
  XMF's 0.0047 that sized the draws.
- **XOF's step-0 values** (A1.6): `B1-01` equals XOF's `B1` draws, `P1-01` and `F1-01` equal XOF's `F1` draws, and
  `P4-01` equals `P1-01`, as XOF's `F4-01` equalled its `F1-01`.
- **XMB's warm-up guard** in the package process (the option on): at `g` = 2 and 4 the grouped step-0 losses equal the
  stock forward's exactly. Under the stock router, lane XMF's OLMoE guard at `g = 4` read 0.02096 (#2286).
- **Peak allocated memory**, each kind's largest: `B1` 2,451,841,024 B, `P1` 2,465,610,752 B (13.1 MiB more: the option's
  fp32 copies are 8 MiB), `P4` 2,915,604,992 B.
- **Median timed walls** (each arm's walls are in `verdict.json`, `reporting.arm_walls`): `P1` about 0.42 to 0.44 s, `P4`
  about 0.31 to 0.33 s, `B1` about 0.42 to 0.44 s; `F1-01` 0.4438 s and `F4-01` 0.3274 s.

## Against the predictions

| prediction (written before any data) | reading |
|---|---|
| Q1 PASSES 85 % | **PASSES** (NOISE) |
| Q2 BYTE_EQUAL 85 % | **BYTE_EQUAL** |
| Q3 cost NO_COST 75 % | **UNTESTED** (computed NO_COST) |
| Q3 `g = 4` FASTER 80 % | **UNTESTED** (computed FASTER) |

The predictions did not price Q3 UNTESTED: Amendment 1 added the self-pair condition after they were written.

## The two boxes

- **`frp-olmoe-5090-1`: HARNESS_ERROR, before any measurement.** Its package install did not finish within the runner's
  2,400 s alarm (`PIP FAIL`; on the spare the install, the tripwire and the premise together took 77 s). It staged the data slice and passed the CUDA probe,
  then stopped: no record, no premise, no fetch. USD 0.701. Under the registration's run-id rule an id refused by the box
  before any measurement is consumed and is not an attempt.
- **`frp-olmoe-5090-2`: READ**, from the same launch commit `5da94d99`. USD 0.533 against a worst case of 2.90. Records:
  [`receipts/frp-olmoe-5090-2/`](receipts/frp-olmoe-5090-2/README.md).

The lane's spend is USD 1.234 of its 8 USD ceiling. One RTX 5090; experts4bit-qlora at the launch commit
`5da94d9917e026baeb411fa3025584a771f94e36` (`registration/frp`, package tree `85278f28`: `main`'s plus the option's
module), grouped-nf4-gemm 0.51.0, torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2 in both processes.

## Re-deriving the verdict

`python bench/frp/frp_reduce.py --dir bench/frp/receipts/frp-olmoe-5090-2 --out verdict.json` writes the committed
`verdict.json` byte for byte (sha256 `83a6dca0e319ca9876b6ef7fba5490d197ca7fa5e0686e1ad85f34e6f55bc2e0`), and its stdout is
`summary.txt`'s `FRP_VERDICT` line. `tests/test_frp_results.py` runs it, checks every number quoted here against it, and
checks the receipt sums.

## What it licenses

As the registration's licence table words each reading (Amendment 1's rows where it replaced them):

- **Q1 PASSES:** "on OLMoE, at this recipe and card, `moe_group = 4` under the package option passes XMF's held-out
  check: the option can be documented for OLMoE grouping".
- **Q2 BYTE_EQUAL:** "on OLMoE-1B-7B at this recipe, the option is the bench switch, so lane XOF's reading and lane XFF's
  OLMoE reading carry to the option". XOF's run is void for citation (2026-12-24, #2340), so only XFF's OLMoE reading
  carries.
- **Q3 UNTESTED:** "nothing about the option's cost or `moe_group = 4`'s speed-up; the drifting kind and its ratio are
  stated".

**The consequence, as registered** (Q1 PASSES and Q2 BYTE_EQUAL): this pull request merges with RESULTS; the option's
docstring (`experts4bit_qlora/engines/fp32_router.py`) and the layer-major docstring
(`experts4bit_qlora/engines/layer_major.py`) say that `moe_group > 1` on OLMoE wants the option, that its step-time cost
was not read, and that on Qwen3-30B-A3B the fp32 router costs held-out loss of its own (lane XNF). No default changes; no
claim row. The two docstring edits land in their own pull request right after this one merges: this pull request merges
exactly the package tree the box installed (`85278f28`), as AGENTS.md's merge-before-citation rule requires.

## What it does not show

- **The option's speed.** Q3 is UNTESTED; its computed readings are not a cost or a speed-up.
- **Another family.** Q2's agreement with the bench switch on Qwen3-MoE and Mixtral rests only on the tiny-model byte tests
  in `tests/test_fp32_router.py`; lane XNF's Qwen3-30B-A3B reading and lane XFF's Mixtral reading do not carry to the
  option by this lane.
- **Another recipe or card, more than 34 steps, anything after step 0's forward for Q2.**
- **A default.** `moe_group` stays 1 and the option stays off unless called.

## Where each number comes from

- Q1, Q2, Q3, the self-pairs, the reported contrast, the pooled standard deviation, XOF's step-0 comparison, the peaks and
  the walls: `receipts/frp-olmoe-5090-2/verdict.json` (`q1`, `q2`, `q3`, `reporting`), re-derived from the `arm_*.json`
  records, `warmup_pkg.json`, `warmup_frl.json`, `router_pkg.json` and `router_frl.json`.
- The warm-up guards: `warmup_pkg.json` and `summary.txt`'s `XMB_WARMUP` lines.
- The stack and the premise: `summary.txt`, `logs/tripwire.log`, `logs/premise.log`.
- Times and costs: `outer.log` and the launcher's receipts (in the receipt store), for both ids.
