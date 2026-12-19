# XOF, Amendment 1 (2026-12-18): question 3's conditions, G2's reference, the refusals, the premise and one consequence (before any box)

A dated amendment to `bench/xof/XOF-PREREG.md` (registered at `ae7448d5` on `registration/xof`), written after an
independent review of the registration and the kit and before any box. It is pushed alone on `registration/xof`, before the
kit changes that carry it out. The bar, the arms, the draws, the order of the processes, the box, the cost and every
prediction stand, except where a section below says otherwise.

## A1.1 Question 3 binds the two processes to the same start

Question 3 compares two processes, each with its own load. It is **UNTESTED** unless both of these hold:
- `warmup_bf16.json`'s `adapter_sha_snapshot` equals `warmup_fp32.json`'s;
- each process records the sha256 of its training plan (every step's micro-batches, as encoded token ids and labels)
  and of its held-out rows, in every record. Both values are equal across all of both processes' records.

## A1.2 Question 3 rests on each process repeating itself

Question 3 is also **UNTESTED** unless both of these hold:
- the 20 `B1` draws' step-0 losses are byte-equal to one another;
- the 20 `F1` draws' step-0 losses are byte-equal to one another.

Each process's draws start from the same snapshot, seeds and micro-batches, so step 0 is the same computation in each, and
these conditions show that each process repeats itself.

Whether `B1-01`'s step-0 losses repeat XMF's `G1-01` stays **REPORTING**, as registered, and is not a condition. A mismatch
there would say that XMF's box differs from this one, not that this box's two processes do, and question 3 is read inside
this box.

Every question-3 row of the licence table adds this to its "not licensed" column: **a process or order effect is not
separated from the router's.** The fp32 process always runs first, in its own load.

## A1.3 G2's reference

G2 compares each grouped draw's step-0 gradients with `F1-01`'s.

- **If any `F1` draw's step-0 cosine against `F1-01` is below 0.9,** the reference itself did not repeat. G2 then reads
  **UNTESTED** at `g = 2` and at `g = 4`, not GROSS_FAIL.
- **In that case questions 1 and 2 answer UNTESTED.** Their contrasts are reported and not read.
- **Otherwise G2 is as registered:** every `F<g>` cosine at least 0.9, and exactly 0.9 holds.

New licence row:

| outcome | licence | not licensed |
|---|---|---|
| Q1 or Q2 UNTESTED (G2's reference) | `F1`'s step-0 gradients did not repeat across its draws there. The cosines are recorded. | Anything about the held-out check at that `g`. |

## A1.4 The refusals

Each of these is a refusal, not a result (the registration's stop rules).

- **The class check.** A checkpoint that loads as another class than `OlmoeForCausalLM` makes the box script exit **4**,
  not 3. The runner then writes `REFUSAL` and finishes with **9**, a code the TC1 driver passes through. It starts neither
  the bf16 process nor the reducer.
- **Run ids and the deadline.**
  - The runner refuses any `TC1_RUN_ID` other than `xof-olmoe-5090-1` to `-3`, and a missing or non-numeric
    `TC1_DEADLINE_EPOCH`, each with **9**, as XMF's runner does.
  - It unsets `CUBLAS_WORKSPACE_CONFIG`, which is XMB's environment, and the box records it.
- **Time.**
  - Before the fp32 process, the runner refuses with **40**, writing `REFUSAL`, unless the fp32 process's window is at
    least **3,000 s**. The window is the launcher's deadline, less 600 s, less the current time.
  - At XMF's pace the fp32 process takes about 1,800 s: the load, the warm-up and 20 rounds of 83 to 87 s each. 3,000 s is
    that with two-thirds headroom.
  - The bf16 process's start rule is unchanged.
  - The TC1 driver does not register code 40, so it reaches the launcher as 26, as XMF's 27 did. The box's `REFUSAL` and
    `summary.txt` say which refusal it was.

## A1.5 The premise is XMF's for OLMoE

The premise is XMF's, the one it ran for OLMoE: `tests/test_layer_major_xmb.py`, `test_layer_major.py`,
`test_offload_hold.py` and `tests/test_rpf_families.py`. **82 must pass, none skipped.**

`xmf-olmoe-5090-1` read 82. None of the four files changed between `8796d61a` and `5074728f`. This replaces the
registration's three files and 72.

## A1.6 The fetch alarm

The checkpoint's fetch alarm is **3,600 s**, the value XNF's runner and XMF's OLMoE row use. The registration names none.

## A1.7 One more consequence, and one REPORTING item

- **Q1 PASSES and Q3 UNTESTED:**
  - RESULTS records question 1 and why question 3 was not read.
  - #2286 is answered for the held-out check and stays open on the router's cost.
  - No package-option issue is opened on question 1 alone.
- **REPORTING:** the bf16 process's drift flag (any |Spearman| of 0.6 or more between `B1`'s held-out losses and their
  order) is reported beside the fp32 process's.

## A1.8 Clarifications (no rule moves)

- **The power table's sigmas.**
  - 0.0037 and 0.0060 bracket the smallest of XMF's three arm standard deviations (0.0036) and the top of the pooled
    interval (0.0058).
  - The 0.0177 column is XN3's `g = 2` gap on Qwen3-30B-A3B, carried from XNF's table as a reference size.
  - The registration's table is unchanged, and the script reproduces it.
- **XMF's borrowings.** XMF is not on `main`, so nothing of it is imported. Its held-out rule, its OLMoE counts and
  floors, and its `G1-01` step-0 bytes are written in the kit as constants and asserted by its tests. They were read
  from `registration/xmf` at `d90d4abc` when written.
