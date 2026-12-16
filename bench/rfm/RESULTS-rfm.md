# RFM read: `rfm-5090-1`

Registered in [`RFM-PREREG.md`](RFM-PREREG.md) with [Amendment 1](RFM-PREREG-AMENDMENT-1.md), both pushed on
`registration/rfm` before the box started; work item #2199. The box ran from that branch's head before #2202 merged it.
#2202 merged the same head, with green CI, as `b765fe43`: the same registration bytes, the same package tree and the
same kit. So the result may be cited.

The question: when two valid forward paths route the same tokens, are the top-8 sets on which they disagree the
decisions whose router margin is small? Arm R computes Qwen3-30B-A3B's NF4 experts in bf16, as loaded. Arm C computes
the same NF4 bytes in fp32. Everything else is the same. A flip is a token whose top-8 set at a layer differs from arm
R's. It is local when the layer reads arm R's own input, so only one layer's arithmetic differs, and accumulated when
each layer reads its own arm's output of the layer below.

**P1, P2 and P3 read HELD. P4 is a description and reads REPORTED. Nothing is VOID.** The box's reducer wrote that
verdict, and `bench/rfm/rfm_reduce.py` writes the same file, byte for byte, from the receipts committed here.

**The run.**
- One rented RTX 5090 (32,607 MiB, driver 615.71.09, a PCIe link of at most gen 4 x16) on an AMD EPYC 7713 host
  (`forensics.txt`).
- experts4bit-qlora 0.58.1 at `a6b14f49`, with torch 2.8.0+cu128, transformers 5.18.0 and bitsandbytes 0.50.2.
  grouped-nf4-gemm was not installed: nothing measured uses it (each receipt's `versions`).
- Qwen3-30B-A3B at revision `ad44e777`, loaded resident: NF4 experts on the per-expert reference loop, every other
  weight in bf16, so the router's logits are bf16. `E4B_INFER_GEMV=0`, the expert-order switch unset, TF32 off.
- The fixture is real text. `ds_alpaca.json` (sha256 `5324987a...`, the registered value) gives its first 12 training
  rows in the Alpaca prompt, each followed by the end-of-sequence id. The first 2,048 token ids are 8 sequences of
  256. Their sha256 is `0b89647526ed3775c63f5152a881f5e6b52b0d9d00d6dd8d128cdc8129cb400a` in all four receipts.
- Four processes, each with its own receipt, in the order R1, C1, R2, C2. Each ran a full pass and two local passes:
  in one, every even layer reads R1's saved input; in the other, every odd layer does. On 2026-12-16 the runner's log
  starts at 14:41:50Z and its last process starts at 14:50:19Z (`outer.log`). The lane finished on the box:
  `RFM done: 4 of 4 receipts`.
- **USD 0.90**, against the registration's worst case of USD 3.60 and the USD 4 owner line on #2199. The cost and the
  teardown proof are in the launcher's receipt, which is only in the receipt store.

Receipts: [`receipts/rfm-5090-1/`](receipts/rfm-5090-1/README.md): `receipts/*.json` (`rfm-proc/1`),
`rfm_verdict.json`, `summary.txt`, `forensics.txt`, `outer.log`, the process logs, `registration.json`.

## The predictions

| id | prediction | bar | measured | verdict |
|---|---|---|---|---|
| P1(a) | local flips over layers 2 to 47, as a share of accumulated flips there, at most | 0.5 | 0.160 | HELD |
| P1(b) | layers 2 to 47 where the local rate is below the accumulated rate, at least | 42 of 46 | 46 of 46 | HELD |
| P2(a) | local flips over layers 1 to 47 in their layer's bottom margin decile, at least | 0.50 | 0.591 | HELD |
| P2(b) | local flips within 4 bf16 ulps of a tie, at least | 0.90 | 1.00 | HELD |
| P2(b) | the flip rate within 4 ulps over the rate beyond them, at least | 5 | no local flip beyond 4 ulps (the ratio is unbounded) | HELD |
| P3 | every arm R pass has R1's sets and logit bytes at every layer | equal | equal | HELD |
| P4 | flips by margin, per layer and pooled | none | below | REPORTED |

**P1: most flips are carried from below.** Over layers 2 to 47 (94,208 decisions), 13,004 sets flip end to end
(13.8%) and 2,077 flip within one layer (2.2%). The ratio is 0.160. At every one of those 46 layers the local count is
below the accumulated one. The closest is layer 3, with 83 local flips against 116. Layer 1 has 80 flips both ways,
as it must: in both passes its router reads arm C's layer 0 applied to the same embeddings.

**P2: local flips sit at small margins.** The margin is `l(8) - l(9)`, the gap between arm R's 8th and 9th bf16 router
logits. An ulp is the larger bf16 spacing at those two logits.
- Over layers 1 to 47 there are 2,157 local flips among 96,256 decisions.
- 1,275 of them lie in their layer's bottom decile: the 205 decisions with the smallest margin, ranked on an fp32
  recomputation of the logits. That is a share of 0.591. The decile holds 0.100 of the decisions, so the lift is 5.9.
- Every one lies within 4 ulps, a share of 1.00. The widest is 2 ulps, and about half are exact ties of the bf16
  logits (P4).
- 54,345 of the 96,256 decisions lie within 4 ulps, 0.565 of them. So the 4-ulp share's lift is 1.77, the most a window
  that wide can reach. Their local flip rate is 3.97%.
- None of the 41,911 decisions beyond 4 ulps flips locally: there is no local flip beyond 4 ulps (the ratio is
  unbounded), and the bar of 5 is met.
- Follow-up: `rfm_verdict.json` writes that ratio as `null`, which reads as undefined. The reducer should say it is
  unbounded. That is a change to `rfm_reduce.py`, for its own pull request: code and receipts ship separately.

**P3: the reference repeats itself.** R1's two local passes and R2's three passes have R1's sets and logit bytes at
all 48 layers: 240 layer comparisons, every one equal. Arm C repeats itself too: C2's three passes equal C1's at
every layer, so the perturbation is one function and P1 and P2 can be read.

**P4: the tables.** Pooled over layers 1 to 47, by margin in bf16 ulps:

| margin, ulps | decisions | local flips | accumulated flips |
|---|---|---|---|
| 0 (a tie) | 8,915 | 1,138 | 3,720 |
| (0, 1] | 15,126 | 1,011 | 4,859 |
| (1, 2] | 12,158 | 8 | 2,130 |
| (2, 4] | 18,146 | 0 | 1,627 |
| (4, 8] | 21,030 | 0 | 644 |
| (8, 16] | 15,210 | 0 | 102 |
| above 16 | 5,671 | 0 | 2 |

By decile of the fp32-recomputed margin, pooled over layers 1 to 47 (decile 1 is the smallest margins):

| decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| local flips | 1,275 | 835 | 46 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| accumulated flips | 4,148 | 3,352 | 2,243 | 1,410 | 872 | 539 | 303 | 141 | 69 | 7 |

- Local flips stop by the fourth decile. Accumulated flips reach the tenth.
- Ranked by the margin of the router's fp32 probabilities instead, 1,163 local flips fall in the bottom decile. By the
  bf16 margin itself, ties make the bottom bin 18,022 decisions, and it holds 1,712 local flips.
- 2,155 local flips swap one expert and 2 swap two. Accumulated flips: 12,329 swap one, 604 two, 151 three to seven.
- The accumulated flips over layers 1 to 47, read without a bar: 13,084, of which 31.7% lie in the bottom decile and
  94.3% within 4 ulps. 748 lie beyond 4 ulps.
- `|l(8)|` over layers 1 to 47 has its 1st percentile at 3.0, its median at 3.53 and its 99th percentile at 4.09.
  For a boundary logit between 2 and 4, 4 ulps is 0.0625 of a logit.
- A local pass changes 7.4% to 15.1% of a layer's bf16 logits, and the full pass up to 65.2% (layer 36). How far
  they move is in the next section.
- The per-layer counts, ties and logit differences are in `rfm_verdict.json`'s `tables`.

**Binding: clean.** Arm C switched all 48 expert bases to fp32 and arm R none. In every pass and layer, the experts'
projections ran in the arm's dtype only, twice per distinct expert hit. Every process ran with `E4B_INFER_GEMV=0`, no
order-switch call and TF32 off at the start and at the receipt. All four agree on the token ids, the versions and R1's
two work files. In C1 and C2 every injected layer and layer 0 route exactly as R1's full pass, and layer 1's local
decision equals the full pass's.

## Also checked, not registered

This check was not registered and licenses nothing. It reads the committed receipts against themselves. MORE-MoE
(arXiv 2612.20491, Eq. 6) gives a sufficient condition for a layer's top-k set to stay put: `2ε < m`, where `ε` is the
largest absolute change in any router logit. So a flip needs `m <= 2ε`. Here `ε_L` is the largest absolute difference,
over the layer's 2,048 tokens and 128 experts, between arm C's router logits at layer `L` and R1's, as each receipt row
records it (`delta.max_abs`): for a local flip from arm C's pass that feeds layer `L - 1` R1's input, for an
accumulated one from its full pass. A flip with `m > 2ε_L` would point at a bug in a receipt or in the measurement.

- **Local:** over layers 1 to 47, `ε_L` is 0.0625 at 40 layers, 0.09375 at 2 and 0.125 at 5 (layers 34, 36, 37, 38
  and 47). No local flip has `m > 2ε_L`.
- **Accumulated:** `ε_L` runs from 0.0625 (layer 1) to 3.5625 (layer 36). No accumulated flip has `m > 2ε_L`.
- The bound is looser than 4 ulps: 0.803 of the decisions have `m <= 2ε_L` locally.

## What it licenses

The reducer's `licence` lists three rows of the registration's table: P3's (from Amendment 1), P1's and P2's. Both P1
and P2 held, so the row for both applies. In the registration's words:

- **P3 HELD:** "The reference repeats itself exactly on this box, so a repeat of it is a valid control for an
  end-to-end comparison."
- **P1 HELD:** "End-to-end route agreement is not a correctness gate: on this model two valid paths diverge mostly by
  accumulation. Gradient and output parity are compared with the routing locked to the reference's sets."
- **P2 HELD:** "A local route check (each layer fed the reference's input) may accept a flip where the reference's
  margin is at most 4 bf16 ulps and treat a local flip above it as a defect signal. Its false-alarm rate on a valid
  path is the measured share of local flips above 4 ulps (at most 10% by the bar)." Here that share is zero. Amendment 1
  adds that such a gate passes the share of all decisions within 4 ulps without looking at them (P2).
- **P1 and P2 both HELD:** "Both of the above: lock routing for parity, and gate route flips only above 4 ulps of the
  reference's margin, measured locally."
- **P4 REPORTED:** "No licence: a description."

Each licence is a proposal a later pull request may cite. This pull request changes no gate, no default and no code.

## What it does not show

- **One box, one model.** One RTX 5090 and Qwen3-30B-A3B at one revision. Nothing was read on another card or family.
- **One perturbation.** The arms differ only in the expert compute dtype, bf16 against fp32, over the same NF4 bytes.
  The fused, grouped, hybrid and arena paths, any kernel and fp16 were not measured. A perturbation that changes more
  than one dtype may flip at wider margins.
- **One text.** 2,048 tokens of Alpaca text, 12 rows. The flip rates are this text's.
- **A 4-ulp gate is loose.** It would pass more than half of all decisions without looking (P2). That is the
  reducer's own caveat: on this model the bf16 grid at the top-8 boundary is coarse against the margins.
- **The bound is local.** It holds for flips with each layer fed the reference's input. End to end, some valid flips
  lie beyond 4 ulps (P4): an end-to-end route check at that bound would flag a valid path.
- **Neither arm is the true routing.** The lane measures where two valid paths disagree, not which is nearer.
- **Forward routing only.** No gradient, loss or training step was read.
- **The private reproduction that motivated the lane** is not compared: its text, batch and length differ.
