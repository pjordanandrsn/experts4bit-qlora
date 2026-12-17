# FRL Amendment 1 (2026-12-16, before any box): Stage 0's one-ulp property, the copies' hashes, the download block's tags

A sibling of `FRL-PREREG.md`, which is not edited. It is written before any run, box or pre-flight. No arm, statistic,
prediction, bar, box or cost moves: each item says more exactly what the registration's text already requires.

## 1. Stage 0's one-ulp property holds where the logits do not cancel

The registration's Stage 0 says the fp32 logits, rounded to bf16, are within one bf16 ulp of the stock router's bf16 logits
on the same input. **That is not true on every input.** Building the kit showed why: on random input, one OLMoE logit near
zero (below 2^-14) differed by 2^-21, four of its own ulps.

The stock GEMM and the fp32 GEMM both accumulate in fp32, but they may sum in different orders. Where the sum cancels to
near zero, the difference is bounded by the fp32 summation error, of order `n x 2^-24 x sum_i |x_i w_i|` over the
hidden width, not by the result's own ulp.

So Stage 0 asserts:
- **the one-ulp property on an input whose logits cannot cancel:** hidden states that are not negative, and each router row
  of one sign;
- **on random input,** that every logit beyond one ulp is a cancelling one, within that summation bound.

The switch is not affected, nor anything a box measures: both arms read what their own GEMM returns.

## 2. The copied files' hashes

The registration says the copied files' sha256 "equal the registered ones" and has a test pin them. The pins are:
- in `bench/frl/SOURCES.md`, with each copy's source commit and blob id;
- in that test;
- in the reducer.

Each process records the hashes of the copies it ran, and the reducer makes a process whose copies differ VOID.

## 3. The download block's tags

The model download is RLG Amendment 1's block, line for line, except that its tags follow each box's family:
- `frl fetch:` for `rlg fetch:`;
- the family's tag for `qwen3:`;
- `logs/fetch_<tag>.log`.

A test pins that mapping.
