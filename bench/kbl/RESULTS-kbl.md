# KBL read: keeping layers by length takes 16 to 18 % off a step, and the goal stays not met

**Question.** What does `keep_layers_under_gb` gain, and what memory does it reach, in the code on `main`? Qwen3-30B-A3B, one RTX 5090, a limit of 24.0 GB.

**Answer. A gain, and not the goal.** A step falls from 2.39 and 2.41 s to 1.98 and 2.00 s, with 23.79 GB allocated and the same gradients, byte for byte. The lane's goal was 1.975 s or less
in both draws; the first box missed it, this one did not ask again, and **it stays not met**.

| arm | s a step, two draws | over D, four ratios | allocated, 60 steps | allocated, longest text | reserved | whole card, estimated |
|---|---|---|---:|---:|---:|---:|
| D: today's defaults | 2.3917, 2.4106 | | 23.00 GB | 23.77 GB | 23.71 GB | 24.40 GB |
| F: `keep_layers_under_gb=24.0` and `NF4_QLORA_COMPACT_DELTA=1` | 1.9765, 1.9975 | 0.8264, 0.8199, 0.8352, 0.8286 | 23.79 GB | 23.77 GB | 25.26 GB | 25.95 GB |

**F had a second setting on.** Every process of F ran with `NF4_QLORA_COMPACT_DELTA=1`, the kernel's compact adapter form, as the plan says; D did not. It gives the same values and holds
less for the backward. In the measured version `keep_layers_under_gb` turned it on by itself only inside the layers it keeps, so F also used it in the layers that ran twice. How much of the
gain comes from that was not measured. Later versions turn it on for the whole run. (This paragraph and the table's label were added after the page was first published.)

**This is no setting for a 24 GB card.** The limit counts what PyTorch allocates. F reserved 25.26 GB.

**Two draws of one arm differ by more than the 0.013 s that the plan allows without a word:** 0.019 s in D and 0.021 s in F, the later one slower each time. The cause is not known. It is small
against the gain of 0.39 to 0.43 s.

Registered in [`KBL-PREREG.md`](KBL-PREREG.md) and its amendments [1](KBL-PREREG-AMENDMENT-1.md) and [2](KBL-PREREG-AMENDMENT-2.md)
([#2387](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2387)), run on 2026-12-25 in 46 minutes on one RTX 5090 with an EPYC 7702P:
[`receipts/kbl-5090-2/`](receipts/kbl-5090-2/README.md).

## Where the time goes

| micro-batches | padded positions, median | layers kept, mean of 48 | saved a micro-batch | saved for each kept layer |
|---|---:|---:|---|---|
| the shorter half | 360 | 46.1 | 127 to 139 ms | 2.8 to 3.0 ms |
| the longer half | 758 | 23.5 | 79 to 84 ms | 3.4 to 3.5 ms |

In steps 11 to 57, 73 % of the layer passes were kept. The longest text that the rows can form has 1,510 positions; the timed steps reached 1,130, so it ran on its own afterwards. It keeps
8 layers as the first of a step and none later, so its peak is D's.

## Gradients and loss

Before any timing, one step's four micro-batches gave the same bytes in all 576 adapters, for D against itself and for F against D. Of the 24,576 expert slices compared, 2,904 were zero in both
arms; the check says something about the other 21,672. Held-out loss moved by -0.0018, within the 0.005 allowed.

## What did not explain the later draws

The two F draws ran 6 minutes apart and the two D draws 18, so one steady slowdown does not fit both. The card's clock (2,902 MHz), the reserved memory and the median
temperature over steps 11 to 57 (60 °C) were the same, and the host's load was no higher. The difference is about 5 ms in a typical micro-batch, from the first steps on.

**Pauses.** F stops for some 0.2 s every 7 to 10 steps, in both draws. D-1 has one pause of about 0.5 s and D-2 none. No pause was taken out: five in each F draw and D-1's lie in the steps
that are read, 11 to 60.

## Limits

- One host, one model, one recipe, one text, two draws an arm. This host's processor is slow, and D's time belongs to it too.
- **The first box, `kbl-5090-1`, is not cited.** It ran a form of the setting that never was on `main`, so its receipts, `registration.json` among them, are not here. The two boxes are not pooled.
- The package tree is `c0ff9f3a01ab837a03efa42f7dd6a36133532d0d`, `main`'s own when the amendment was pushed.
- Not tested: `keep_layers_under_gb` without `NF4_QLORA_COMPACT_DELTA=1`, another limit, another model, longer rows, fp32 expert adapters, a 24 GB card, other trainers.
