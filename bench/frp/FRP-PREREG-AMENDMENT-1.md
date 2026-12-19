# FRP, Amendment 1 (2026-12-18): the option's refusals, question 2's licence and conditions, question 3's self-pairs, two record checks and the host (before any box)

A dated amendment to `bench/frp/FRP-PREREG.md` (registered at `960a39dd` on `registration/frp`). It was written after an
independent review of the registration, the package option and the kit, and before any box. It is pushed alone on
`registration/frp`, before the feature and kit commits that carry it out. The bar, the arms, the draws, the order, the
recipe, the cost, the run ids and every prediction stand, except where a section below says otherwise.

## A1.1 The option refuses a trainable router, and refuses to run on a stale copy

The review found three ways the option's fp32 copy could silently stop being the router it copies. Each was confirmed on
CPU against the module at the registration's kit head:

- **A trainable router got no gradient.** With the router weight trainable (`TRAIN_ROUTER=1` in `train.py`), the weight's
  gradient was `None` under the option on OLMoE, Qwen3-MoE and Mixtral. The stock router gives it one.
- **New weights were ignored.** A `load_state_dict` of new router weights after `enable_fp32_router` left the copy on the
  old weights.
- **A dtype change was missed.** `model.to(torch.float16)` after enable handed bf16 routing weights to an fp16 model.

The option now does three things about this:

- **It refuses at enable** when any router's weight has `requires_grad` set. The option covers frozen routers only, and
  its docstring says so.
- **It keeps each router weight's version counter, storage address, device and dtype** at enable. These are all host
  values, so reading them needs no device synchronisation.
- **It raises in the rebound forward** if any of those four values has changed since enable. The fix is to disable and
  enable again.

Further refusals:

- **Enable** also refuses a router that carries an instance-level hub kernel: a class with a `kernel_layer_name`, or
  `_kernel_funcs` in the instance's dictionary.
- **Enable is atomic.** If it raises while it is installing, every router it had already rebound is restored.
- **`disable_fp32_router` removes only the forward the option installed.** If another forward has replaced it (a wrapper
  installed after enable), disable raises and leaves that forward in place.
- **`fp32_router_calls` raises on the same condition.** It also raises on a router whose option state belongs to another
  module, which is what a `copy.deepcopy` of an enabled model produces: the copy shares the original's rebound forwards.
  The docstring says to disable the option before copying the model.

The module's unit tests add one test for each of these. The premise's exact count changes with them; the kit's tests check
that count against the collection, as registered.

None of this changes the computation on the registered path. P140's load freezes the router, and nothing in the box
writes to the router weight after enable.

## A1.2 What question 2's BYTE_EQUAL licenses

Question 2 compares the option and the bench switch only on OLMoE-1B-7B, at this recipe, by step-0 forward losses. The
licence table's BYTE_EQUAL row is replaced by:

| reading | licenses | does not license |
|---|---|---|
| Q2 BYTE_EQUAL | on OLMoE-1B-7B at this recipe, the option is the bench switch, so lane XOF's reading and lane XFF's OLMoE reading carry to the option | any other family: the option's agreement with the bench switch on Qwen3-MoE and Mixtral rests only on the tiny-model byte tests in `tests/test_fp32_router.py`, so lane XNF's Qwen3-30B-A3B reading and lane XFF's Mixtral reading do not carry by this lane; anything after step 0's forward; another recipe or card |

## A1.3 Question 2 rests on the package process repeating itself

Question 2 compares one draw of each option-on arm with one bench-switch draw. It is read only if every `P1` draw's step-0
losses (hex, every micro-batch) equal `P1-01`'s, and every `P4` draw's equal `P4-01`'s. Otherwise question 2 is
**UNTESTED**. Its pairs are reported and not read.

This was REPORTING in the registration (`step0_bytes_repeat`). It is now a condition of question 2, and it stays a
REPORTING line for `B1`.

New licence row:

| reading | licenses | does not license |
|---|---|---|
| Q2 UNTESTED (a `P1` or `P4` draw did not repeat its first, or the bench-switch process did not complete; A1.4) | nothing about the option against the bench switch; the non-repeating draws are stated | a DIFFERS reading; a BYTE_EQUAL reading |

## A1.4 A failed or skipped bench-switch process makes question 2 UNTESTED, not the reading VOID

In the registration, any failed record check made the whole reading VOID, including the bench-switch process's records.
That process informs question 2 alone, so:

- **The bench-switch records are its warm-up, its two arms and its receipt.** If any of them is missing, errored, or fails
  its record checks, question 2 is **UNTESTED** and the reasons are stated. The same holds if the bench-switch process's
  plan, held-out rows, adapter snapshot or stack differ from the package process's, and if the runner skipped the process.
- **Questions 1 and 3 still read** from the package process's records, under the registered record checks.
- **The package process's own record checks are unchanged.** If any fails, the reading is VOID, as registered.

## A1.5 Question 3 rests on each arm kind agreeing with itself across the halves

Question 3 compares the halves `a` (rounds 1-10) and `b` (rounds 11-20). For each kind (`P1`, `P4`, `B1`), the median of
its half-`a` arm walls divided by the median of its half-`b` arm walls must lie in **[0.98, 1.02]**, inclusive. Otherwise
question 3 is **UNTESTED (self-pairs)**: its two readings are reported and not read.

New licence row:

| reading | licenses | does not license |
|---|---|---|
| Q3 UNTESTED (self-pairs) | nothing about the option's cost or `moe_group = 4`'s speed-up; the drifting kind and its ratio are stated | a COST, SHORT or SPLIT reading |

## A1.6 Record checks: the option off is not the option on; XOF's step-0 values as REPORTING

**New record check.** In every round, `B1`'s step-0 losses (hex) must differ from `P1`'s. If they are equal, the option
was not switched for one of the two arms, and the reading is VOID. A `None` call counter does not catch this case: a stale
forward left in place would still route in fp32.

**New REPORTING line.** The package process's step-0 bytes against lane XOF's. XOF read these on the same model, recipe,
card and stack:

- `B1-01` against XOF's `B1` draws: `0x1.3b417c0000000p+0 0x1.c028ae0000000p+0 0x1.689e760000000p+0 0x1.a7ec8e0000000p+0`;
- `P1-01` against XOF's `F1` draws: `0x1.419d860000000p+0 0x1.bf8cc60000000p+0 0x1.68f2340000000p+0 0x1.a7d2f20000000p+0`;
- whether `P4-01` equals `P1-01`, as XOF's `F4-01` equalled its `F1-01`.

A mismatch is stated. It is not a condition of any question, because it would say that XOF's box differs from this one.

## A1.7 `B1`'s start memory

Disabling the option frees the fp32 copies. On OLMoE these are 16 layers × 64 experts × 2048 × 4 bytes = 8 MiB, so every
`B1` arm starts about 8 MiB under the baseline measured with the option on. The registered start check has a 16 MiB
tolerance, and this offset would use half of it.

The option's enable record now gives the copies' bytes (`copy_bytes`). A `B1` arm's start memory is checked against the
baseline less `copy_bytes`, with the same 16 MiB tolerance. Option-on arms are checked against the baseline, as
registered.

## A1.8 The package process hashes what it runs

The bench-switch process records the sha256 of each copied file it runs (XFR's load). The package process now does the
same: `frp_box.py`, the installed `fp32_router.py`, and the fixtures it imports (`p140_box.py`, `xmb_box.py`,
`xnf_box.py`, `xfr_box.py`). They go in `router_pkg.json` under `copies`.

**Record check:** `copies` names `frp_box.py` and `fp32_router.py`, each with a 64-character sha256. If either is missing,
the reading is VOID.

## A1.9 Corrections to "Runs, cost and the guards"

- **The arm-time citation.** The registration says lane XOF's arms took 23-34 s each. The correct figure: XOF's step walls
  sum to **26.2-35.7 s** per arm. The expected wall clock of about one hour stands.
- **The host RAM floor returns to 64 GiB,** XOF's floor for OLMoE (rc 16 below it). The registration's 56 GiB was given
  without a measured reason, so it is withdrawn. The disk floor stays 60 GB.
- **The host exclusions** are XOF's exclusions. They are kept with the private launch manifests, not in this file.
