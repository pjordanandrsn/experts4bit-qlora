# RPX amendment 1 (2026-12-17): host evidence from RPR's and XMB's boxes, one excluded host, and the gate

An amendment to `bench/rpx/RPX-PREREG.md` (registered at `8529a660`), written before any RPX box and before the USD 0
pre-flight on the RTX A2000. That file is unchanged; where the two differ, this one governs. Issue #2252.

## What was learned after the registration's commit

The lanes' maintainer relayed these summaries of RPR's three boxes and XMB's two (RPR's registered self-pair band is
[0.997, 1.003], XMB's [0.97, 1.03]; RPR's S_L is its layer-major off/on ratio, on a wall that includes the optimizer):

| run | vast machine | self-pairs | S_L | layer-major step, flag off |
|---|---|---|---|---|
| `rpr-5090-1` | 34018 | 0.9984, 1.0012 | 1.259 | about 2.8 s |
| `rpr-5090-2` | 34917 | 0.9517, 0.9419 | 1.233 | about 2.8 to 3 s |
| `rpr-5090-3` | 153193 | 1.0030, 1.0089 | 1.081 | about 1.69 s |

XMB's band held on `xmb-5090-2` (machine 130223) and failed on `xmb-5090-1` (machine 34917; G2b/G2a 0.907). These set
no bar here. The receipts themselves were not read for this amendment.

Two things follow for RPX.

1. **One host voided the self-pairs of both lanes it ran.** Both of machine 34917's readings fell outside their lane's
   band, by 5 % and more.
2. **RPR's saving depends on the host.** In seconds, `d_1` was about 0.58 s on the two slow hosts and about 0.13 s on
   the fast one (1.69 s x (1 - 1/1.081)). S_R1 ranged from 1.08 to 1.26. The registration's gate (S_R1 at least 1.10)
   would have read UNTESTED (gate) on `rpr-5090-3`'s host. That is a result that takes no spare, so on such a host the
   box would answer nothing about the stack.

## The amendments

**A1.1 Host.** Vast machine **34917** is excluded, beside 56838 (the manifest's `exclude_vast_machines`).

**A1.2 The self-pair band is unchanged: [0.98, 1.02]**, on RPX's own statistic: the median over the 32 timed steps of
`arm_b(s) / arm_a(s)`, the two draws of one arm inside the same training step. RPR's and XMB's bands compare arms run
minutes apart, and the failures above are what RPX's interleaving is built to remove. If RPX's self-pairs also fail, P2
and P3 read UNTESTED (self-pairs) and a spare may be used, as registered. The band is not widened: a noise floor is not
a budget.

**A1.3 The gate moves from 1.10 to 1.05:** `min(S_R1a, S_R1b)` at least **1.05** (each S_R1x is the median over steps of
`1off_x(s) / 1on_x(s)`). 1.05 sits outside the self-pair band, so RPR's effect is
larger than the disagreement two draws of one arm may show. It is reached on all three RPR hosts above, the fast one
included. Near it the two P2 bars are about 12 ms of `d_4` apart on a 1.69 s step. P2 already needs both draws on the
same side of a bar, so a box with that much noise reads INCONCLUSIVE, never HELD or FALSIFIED by one draw. At
S_R1 = 1.05, RPR's model gives I of 0.964 to 0.970, so P3 can read MULTIPLICATIVE under RPR's model near the gate. P3
stays a description; P2 is the test.

**A1.4 The predictions allow for the host.** rho is a ratio of two savings measured on the same host in the same steps.
RPR's model predicts rho = 0.246 on any host: its per-read cost c cancels, whatever the host makes it. The product
predicts `rho = T_4off / T_1off` on that host, which this lane reads in-run as `rho_prod`. The per-layer-stall model
predicts rho near 1 on any host. So P2's bars (0.45 and 0.60) and the product check (`rho_prod` at least 0.65) are
unchanged. What the host moves is `d_1`, and so how well rho is resolved; A1.3 handles that. The REPORTING band for S_R1
(RPR's [1.0029, 1.0120]) is kept as the registration's prediction, and the three readings above all lie far above it.

**A1.5 Probabilities, restated:** P2 HELD 30 %, FALSIFIED 40 %, INCONCLUSIVE 15 %, UNTESTED or VOID 15 % (the gate is
now less likely to bind, and INCONCLUSIVE more likely on a fast host).

## Code

`bench/rpx/rpx_reduce.py`: `GATE = 1.05`. `bench/rpx/rpx_manifest_template.json`: machine 34917 added to
`exclude_vast_machines`, and the guard on the gate follows the constant. `tests/test_rpx_kit.py` reads the gate from
this amendment. These follow in the next commit on `registration/rpx`.
