# e4b's fast path rounds, and it is not further from fp32 than the plain loop

**Question.** On the whole runs' development box, one of 576 adapter gradients of e4b's fast path was 0.045 away from e4b's own plain loop, over the bar of 0.03. Is the fast path wrong there, or do both only round?

**Answer: `ROUNDING`,** by the rule that was fixed before any number was seen ([Amendment 4](WHOLERUNS-AMENDMENT-4.md)). In all three processes the fast path is a little nearer to fp32 than the plain loop.

| distance from fp32, fast path / plain loop | allowed | again | other | planted |
|---|---:|---:|---:|---:|
| the middle adapter | 1.5 times | 0.0050 / 0.0056 | 0.0047 / 0.0053 | 0.0047 / 0.0053 |
| 99 of 100 are nearer than | 1.5 times | 0.0072 / 0.0081 | 0.0068 / 0.0078 | 0.0069 / 0.0078 |
| the 1 in 100 furthest, mean | 1.5 times | 0.0078 / 0.0095 | 0.0073 / 0.0089 | 0.0073 / 0.0089 |
| the 25 furthest, mean | 2 times | 0.0118 / 0.0145 | 0.0103 / 0.0128 | 0.0105 / 0.0121 |
| the furthest | 2 times | 0.0357 / 0.0363 | 0.0174 / 0.0197 | 0.0150 / 0.0190 |
| adapters read | | 23,832 | 23,660 | 23,807 |

- **Again** has the documented start and the rows of that box, **other** the chosen settings and the 48 rows after them, **planted** the chosen settings, the first rows, and four faults put in on purpose.
- **The planted error of 10% in one expert was found at its own place,** at 0.1002. It is left out of the table. The other three faults were named by the registered check.
- 744, 916 and 768 adapters belong to experts that got no token. They are counted and not read.

## Why that one stood out

It is the first half of the `gate_up` adapter of expert 16 in layer 4.

| the same rows | tokens | size of the gradient in fp32 | plain loop from fp32 | the error itself | the two paths apart |
|---|---:|---:|---:|---:|---:|
| the documented start | 185 | 0.00212 | 0.0243 | 0.00005 | 0.0218 |
| the chosen settings | 187 | 0.01405 | 0.0035 | 0.00005 | 0.0031 |

The error is as large in both, on both paths. With the start's micro-batches this one gradient comes out nearly seven times as small, so the same error is that much larger a share of it. It did not get few tokens. Why the gradient is so small there was not measured; large parts that nearly cancel would do it.

**This box did not measure the 0.045 itself.** It read the same adapter on the same rows on another machine, and there it was 0.022, under the bar. The fast path's backward pass adds up in no fixed order, so two runs differ a little.

## The predictions

| | |
|---|---|
| G1: `ROUNDING` | held |
| G2: adapters beyond 0.03 belong to experts with fewer than 16 tokens | did not hold: none was beyond 0.03 here but the planted one, and the one on the development box had 185 tokens |
| G3: expert 16 of layer 4 is beyond 0.03 again | did not hold: 0.0218 |

## What follows, and what was not tested

- e4b's settings stand as the development box chose them. Later checks of the experts' gradients use this rule in place of the bar of 0.03. Attention, norms and routers keep theirs.
- **One model, one card, three processes of three updates each.** Nothing here is about speed or about the quality of a trained adapter.
- It judges each expert module's own calculation. It does not judge what adds up over a step, nor what both paths share: the 4-bit weights, the router's choice and the adapters' form.
- A fault in a few experts can hide among larger rounding errors. Amendment 4 says how large it has to be to show.

**Conditions:** Qwen3-30B-A3B, experts4bit-qlora 0.61.0 at `45ef056d8596`, grouped-nf4-gemm 0.54.0 at `fff2909bf4c3`, both before their release, torch 2.14.1 with CUDA 13.0, one RTX 5090. Package tree
`f8a9fcd0f66ab70a258c80d10e21085309e627da`. A machine before this one never became ready and ran nothing. Receipts: [`receipts/whole-exact-5090-1-r1/`](receipts/whole-exact-5090-1-r1/README.md).
