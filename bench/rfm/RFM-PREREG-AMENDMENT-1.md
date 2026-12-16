# RFM, Amendment 1 (2026-12-16, before any run): what an arm R difference reads as, P2's base rate, the licences

A sibling of `RFM-PREREG.md`, which is not edited. Written after an independent review of the registration and the kit, before
any box has run and with no measurement of the model in view. No registered bar moves. P2(b) gains a second condition (item 2),
and the rest fixes readings the registration left open or stated twice.

## 1. A difference in an arm R pass is P3's, never a binding failure

The registration lists three binding checks that compare a pass with R1's full pass: every injected layer, layer 0 in every pass,
and the local decision at layer 1 against the full pass's. For arm R these are the same comparisons as P3's ("every arm R pass
... has the same sets and the same logit bytes as R1's full pass at every layer"), and its stop rules call an R2 that differs at
one decision P3 FALSIFIED. Read as binding checks they would turn that FALSIFIED into a VOID.

- **For an arm R process,** a difference at any layer of any pass is P3 FALSIFIED, with the layers listed. The three checks VOID
  only an arm C process.
- **R1's own local passes are compared with its full pass whatever R2 did.** A difference there makes P3 FALSIFIED on its own.
  With no difference and no R2 receipt that binds, P3 is VOID, as registered.

## 2. P2(b) also compares the flips with the decisions

A bf16 ulp is a fixed fraction of the logit it sits at: between 2^-8 and 2^-7 of `|l(8)|`, so `4u` is about 1.6% to 3.1% of the
boundary logit. The registration's premise, a grid "a few hundredths of a logit wide", holds for `|l(8)|` from 2 to 8 and not
elsewhere. Where the boundary logits are large, most decisions could sit within 4 ulps, and 0.90 of the flips there would say
nothing about margins: a margin-blind flip would meet it.

- **P2(b) needs both:** at least 0.90 of the local flips have `m <= 4u`, as registered, **and** the local flip rate among the
  decisions of layers 1 to 47 with `m <= 4u` is at least **5 times** the rate among those beyond them. Five is the lift P2(a)
  asks of the bottom decile (0.50 against 0.10).
- With no decision beyond 4 ulps, (b) cannot be read: P2 is then UNTESTED, unless (a) failed, which makes it FALSIFIED.
- P4 adds the share of all decisions within 4 ulps and the quantiles of `|l(8)|` over layers 1 to 47; the reducer reports the
  rate ratio beside the shares.
- The P2 HELD licence names that share: a gate that accepts every flip within 4 ulps passes that share of all decisions
  without looking at them.

## 3. A FALSIFIED licence depends on the clause that failed

P1 can fail on (b) alone, with the pooled ratio well under 0.5, and the registered row ("most flips arise within one layer's
arithmetic") would then contradict the reading. It is replaced by:

| P1 FALSIFIED on | licence |
|---|---|
| (a), with or without (b) | A large share of flips arises within one layer's arithmetic. Parity is still compared with the routing locked, and no bar on the local flip rate is licensed. |
| (b) alone | Pooled, local flips stayed under half the accumulated ones, but at more than four layers the local rate was not below the accumulated one. No per-layer statement is licensed, and parity is still compared with the routing locked. |

The registered P2 FALSIFIED row ("valid flips are not confined to small margins") is likewise replaced, one row per clause
that failed, each read alone:

| P2 FALSIFIED on | licence |
|---|---|
| (a) | No margin threshold is licensed: valid flips are not concentrated in the bottom decile of the recomputed margin. |
| (b), the 0.90 share | No margin threshold is licensed: more than a tenth of valid flips lie beyond 4 bf16 ulps. |
| (b), the rate ratio | No margin threshold is licensed: flips within 4 bf16 ulps are not enriched over the decisions there, so the bound does not separate them. |

## 4. The licence rows the registration lacked

| outcome | licence |
|---|---|
| P3 HELD | The reference repeats itself exactly on this box, so a repeat of it is a valid control for an end-to-end comparison. |
| P3 FALSIFIED | The lane is VOID. The reference does not repeat itself on this box, and a parity gate against it must first make it repeat. |
| P4 REPORTED | No licence: a description. |

## 5. Readings where the registration says a thing twice or loosely

- **Disagreeing token ids or versions** VOID the measurements of the process that disagrees with R1 (the "Binding checks"
  rule), not the whole run, as the reducer reads it. R1 is the reference for both.
- **Layer 0's router reads layer 0's attention over the embeddings, not the embeddings themselves.** That attention is the same
  in every arm and pass. A local decision at layer `L` likewise includes layer `L`'s attention over the arm's output of layer
  `L - 1`.
- **Nothing the passes read is freed between them.** The model, the token ids and R1's stacked inputs and logits stay resident,
  and each pass's router outputs are copied into the receipt's rows as the routers produce them. R1 drops only its 48
  per-layer capture copies once they are stacked.
- **TF32 is read twice.** The flags are read again when the receipt is written, and a process in which either changed is VOID.
- **Two receipts that claim the same arm and draw** bind nothing.
- **Memory:** the adapters (bf16, `B` zero) add about 0.63 GB to the registration's estimate, 48 layers x 128 experts x 8 x
  (2,048 + 1,536 + 768 + 2,048) x 2 B. The peak stays near 20.5 GB of the card's 32 GB.
- **The box's worst case under its own alarms** (pip 40 minutes, fetch 60, dataset 15, four processes at 40 each) is longer
  than the template's 2.0 h. The launcher's deadline ends the box first, so the cost screen's 3.60 USD stays the ceiling.

## The reducer's self-tests added for this amendment

`tests/test_rfm_reduce.py` adds:
- an arm R difference at layer 0, at an injected layer, at layer 1's logits, in R1's own passes, and in R1's passes with R2
  missing, each P3 FALSIFIED;
- a `_project` count two short with the right dtype (VOID) and TF32 switched on by the end of a process (VOID);
- P2(b) at 0.90 of the flips within 4 ulps with a rate ratio of 4.17 (FALSIFIED) and 8.70 (HELD); half the decisions within
  4 ulps and no flip beyond (HELD); no decision beyond 4 ulps (UNTESTED), and with a failed decile share (FALSIFIED);
- P1's and P2's licences for each clause, no decision within 4 ulps (P2 FALSIFIED on the share), and two receipts claiming one
  arm and draw;
- the synthetic run's recomputed and probability margins shuffled against the token order, so that a bottom decile ranked by
  token or by the probability margin fails.
