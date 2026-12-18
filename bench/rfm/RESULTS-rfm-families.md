# RFM read: the families (OLMoE-1B-7B, Qwen3.6-35B-A3B, Mixtral-8x7B), ten boxes

Registered in [`RFM-PREREG.md`](RFM-PREREG.md) with [Amendment 1](RFM-PREREG-AMENDMENT-1.md) (#2202) and
[Amendment 4](RFM-PREREG-AMENDMENT-4.md) (#2223), which registers the three families, their constants and their kit;
work item #2199. Each of the ten boxes was registered by an amendment pushed on a protected branch before it started:

- [Amendment 4](RFM-PREREG-AMENDMENT-4.md), on `registration/rfm-a4` at 19:20:36Z (the branch created at `6d3867e1`,
  the amendment and its kit): `rfm-olmoe-5090-1` and `rfm-qwen36-5090-1` (RTX 5090, Blackwell, sm_120) and
  `rfm-mixtral-l40s-1` (L40S, Ada, sm_89). Their runners' logs start at 19:23:39Z, 19:25:02Z and 19:30:23Z.
- [Amendment 6](RFM-PREREG-AMENDMENT-6.md), on `registration/rfm-a6` at 21:18:51Z: `rfm-olmoe-h100nvl-1` and
  `rfm-qwen36-h100nvl-1` (H100 NVL, Hopper, sm_90), `rfm-olmoe-l40s-1` and `rfm-qwen36-l40s-1` (L40S). Their runners'
  logs start at 21:20:59Z, 21:22:50Z, 21:23:56Z and 21:24:40Z.
- [Amendment 5](RFM-PREREG-AMENDMENT-5.md), on `registration/rfm-a5` at 21:21:53Z, and the kit change it names (the
  staged fixture file and the reducer's reading of it) at 22:25:31Z as `bf64694d`: `rfm-mixtral-l40s-2` (L40S),
  Mixtral's one re-ask of P2 at 4,096 tokens. Its runner's log starts at 22:29:07Z.
- [Amendment 7](RFM-PREREG-AMENDMENT-7.md), on `registration/rfm-a7` at 22:15:19Z: `rfm-mixtral-h100nvl-1` (H100 NVL).
  Its runner's log starts at 22:16:38Z.
- [Amendment 8](RFM-PREREG-AMENDMENT-8.md), on `registration/rfm-a8` at 02:33:20Z on 2026-12-17, alone on Amendment 5's
  kit (the branch created at `fa3ca9ea`): `rfm-mixtral-h100nvl-4k-1` (H100 NVL), the one re-ask of Mixtral's P2 on Hopper
  at Amendment 5's 4,096 tokens. Its runner's log starts at 02:35:38Z.

The push times are GitHub's record of each branch; the start times are each box's `outer.log`, and each launcher's
registration check (`registration.json`'s `checked_at`) falls between the two. This pull request adds Amendments 6, 7
and 8 to `main` byte-identical to the pushed commits (`9c00a5c5`, `f5a917fa` and `fa3ca9ea`); each is its base plus its
amendment file and nothing else: `6d3867e1` for Amendment 6, Amendment 6's commit for Amendment 7, and Amendment 5's
`bf64694d` for Amendment 8. Amendment 5 and its kit reached `main` with #2231 as `95748d1c`. The `bench/rfm/` kit the
eight 2,048-token boxes installed is `6d3867e1`'s, which #2223 merged as `a01992fb`; the two 4,096-token boxes installed
`bf64694d`'s, which #2231 merged as `95748d1c`, byte for byte.

Qwen3-30B-A3B, the registration's own model, is read on four boxes in #2208 (`rfm-5090-1`) and #2215 (`rfm-h100nvl-1`,
`rfm-l40s-1`, `rfm-5090-2`). This file reads the three other families' ten boxes, each alone against the
registration's bars with Amendment 4's constants for its depth.

**P3 read HELD on all ten boxes, and P1 HELD on every box that reads it as a verdict. P2 read HELD on OLMoE-1B-7B on
all three architectures and on Mixtral-8x7B at 4,096 tokens on Ada and on Hopper; FALSIFIED on its part (a) on
Qwen3.6-35B-A3B on all three; and UNTESTED on Mixtral-8x7B at 2,048 tokens on Ada and on Hopper, under the 200-flip
floor. P1 at 4,096 tokens and P4 are descriptions and read REPORTED. Nothing is VOID.** Each box's reducer wrote its
verdict, and the reducer each box ran, run on a fresh copy of its receipts with its staged `rfm_family.env` (and
`rfm_fixture.env`), writes its committed `rfm_verdict.json` byte for byte, with stdout equal to its `logs/reduce.log`.
For the eight 2,048-token boxes that is also `bench/rfm/rfm_reduce.py` at this commit. For the two 4,096-token boxes it
is the reducer at `95748d1c` (#2231); #2234, merged as `06c3b670`, makes the reducer on `main` write their P1 as
REPORTED, and it writes those two files the same but for P1 and the licence lines that follow from it. The committed
verdict files stay as the boxes wrote them, with P1 HELD. Every number below was also re-derived from the four process
receipts by a separate script, not the reducer's code, and agrees with the reducer's `numbers` and `tables`.

## The runs

| box | card, driver | host CPU, logical CPUs visible | amendment, launch commit | runner log, first line to last process start | cost, USD (worst case registered) |
|---|---|---|---|---|---|
| `rfm-olmoe-5090-1` | RTX 5090 (Blackwell, sm_120), 32,607 MiB, 620.70.06 | AMD Ryzen Threadripper PRO 5995WX, 128 | 4, `6d3867e1` | 19:23:39Z to 19:25:59Z | 0.068 (3.60) |
| `rfm-olmoe-h100nvl-1` | H100 NVL (Hopper, sm_90), 95,830 MiB, 595.91.07 | AMD EPYC 9534, 224 | 6, `9c00a5c5` | 21:20:59Z to 21:24:21Z | 0.323 (8.60) |
| `rfm-olmoe-l40s-1` | L40S (Ada, sm_89), 46,068 MiB, 595.112.07 | Intel Xeon w9-3495X, 112 | 6, `9c00a5c5` | 21:23:56Z to 21:31:27Z | 0.165 (3.60) |
| `rfm-qwen36-5090-1` | RTX 5090 (Blackwell, sm_120), 32,607 MiB, 595.91.07 | AMD EPYC 7763, 256 | 4, `6d3867e1` | 19:25:02Z to 19:39:54Z | 1.157 (3.60) |
| `rfm-qwen36-h100nvl-1` | H100 NVL (Hopper, sm_90), 95,830 MiB, 595.91.07 | AMD EPYC 9534, 224 | 6, `9c00a5c5` | 21:22:50Z to 21:32:28Z | 0.863 (8.60) |
| `rfm-qwen36-l40s-1` | L40S (Ada, sm_89), 46,068 MiB, 595.99.02 | Intel Xeon w9-3595X, 120 | 6, `9c00a5c5` | 21:24:40Z to 22:04:28Z | 0.72 (3.60) |
| `rfm-mixtral-l40s-1` | L40S (Ada, sm_89), 46,068 MiB, 615.71.09 | AMD EPYC 9474F, 96 | 4, `6d3867e1` | 19:30:23Z to 19:52:17Z | 0.688 (4.00) |
| `rfm-mixtral-h100nvl-1` | H100 NVL (Hopper, sm_90), 95,830 MiB, 595.91.07 | Intel Xeon Gold 6548Y+, 128 | 7, `f5a917fa` | 22:16:38Z to 22:33:27Z | 0.963 (9.00) |
| `rfm-mixtral-l40s-2` | L40S (Ada, sm_89), 46,068 MiB, 595.99.02 | Intel Xeon w9-3595X, 120 | 5, `bf64694d` | 22:29:07Z to 23:11:34Z | 0.804 (4.00) |
| `rfm-mixtral-h100nvl-4k-1` | H100 NVL (Hopper, sm_90), 95,830 MiB, 595.91.07 | AMD EPYC 9534, 224 | 8, `fa3ca9ea` | 02:35:38Z to 02:45:59Z on 2026-12-17 | 0.894 (9.00) |

- The same code on every box: experts4bit-qlora 0.58.1 at the launch commit, torch 2.8.0+cu128, transformers 5.18.0,
  bitsandbytes 0.50.2, grouped-nf4-gemm not installed (each receipt's `versions`; each box's `logs/tripwire.log`).
  The fetch alone installed brotli 1.2.1 (`logs/fetch_deps.log`), as Amendment 4 registers, and every fetch finished
  on its first attempt (`summary.txt`).
- Each family's model, constants and fixture (each receipt's `model`, `family` and `fixture`). The text is the same
  `ds_alpaca.json` (sha256 `5324987a...`) in each family's own tokenizer; P1 reads layers 2 to `N - 1` with the bar
  `N - 6` of `N - 2` (Amendment 4), and P2 layers 1 to `N - 1`.

  | family | model at revision | `N` / experts / top-k | token ids, sha256 (rows) | decisions, P2 layers |
  |---|---|---|---|---|
  | OLMoE-1B-7B | `allenai/OLMoE-1B-7B-0924-Instruct` at `7f1c97f4` | 16 / 64 / 8 | 2,048: `a10588b83e49...` (12) | 30,720 |
  | Qwen3.6-35B-A3B | `Qwen/Qwen3.6-35B-A3B` at `995ad96e` (its text tower) | 40 / 256 / 8 | 2,048: `cbc543f30d33...` (12) | 79,872 |
  | Mixtral-8x7B | `mistralai/Mixtral-8x7B-Instruct-v0.1` at `eba92302` | 32 / 8 / 2 | 2,048: `830ebf187d57...` (11) | 63,488 |
  | Mixtral-8x7B, `rfm-mixtral-l40s-2` and `rfm-mixtral-h100nvl-4k-1` | the same | 32 / 8 / 2 | 4,096: `e8ac1e5c8463...` (23); its first 2,048 hash to `830ebf187d57...` | 126,976 |

- Four processes per box, R1, C1, R2, C2, each a full pass and two local passes, and `RFM done: 4 of 4 receipts` on
  every box (`summary.txt`). Qwen3.6's 30 Gated DeltaNet layers ran transformers' own torch functions, as Amendment 4
  registers (the process logs say so).
- **Binding: clean on every box** (`rfm_verdict.json`'s `run_void` is empty). Arm C switched all `N` expert bases to
  fp32 and arm R none; every projection ran in its arm's dtype only, twice per distinct expert hit; `E4B_INFER_GEMV=0`,
  no order-switch call, TF32 off at the start and at the receipt; every receipt's `family` block is the table's row for
  the staged family; the four processes agree on the token ids, the versions and R1's two work files; in C1 and C2
  every injected layer and layer 0 route exactly as R1's full pass, and layer 1's local decision equals the full
  pass's; every recorded `l(k)` and `l(k+1)` is a bf16 value.
- Each process's CUDA peak, a description (each receipt's `memory.max_allocated_bytes`): OLMoE 5,386,542,592 B (5.02
  GiB) against Amendment 4's estimate of 4.70 GiB; Qwen3.6 24,872,167,424 B (23.16 GiB; 24,897,202,176 B on the H100
  NVL) against 23.01; Mixtral 31,354,273,280 B (29.20 GiB) on all four boxes, at 4,096 tokens too, against 28.64.
- The costs are the launcher's receipts, with the teardown proven on each; both are only in the receipt store. The ten
  boxes cost USD 6.645 together. By the launcher's records, `rfm-qwen36-l40s-1` and `rfm-mixtral-l40s-2` ran on one
  host, and `rfm-olmoe-h100nvl-1`, `rfm-qwen36-h100nvl-1` and `rfm-mixtral-h100nvl-4k-1` on another.

Receipts: [`receipts/rfm-olmoe-5090-1/`](receipts/rfm-olmoe-5090-1/README.md),
[`receipts/rfm-olmoe-h100nvl-1/`](receipts/rfm-olmoe-h100nvl-1/README.md),
[`receipts/rfm-olmoe-l40s-1/`](receipts/rfm-olmoe-l40s-1/README.md),
[`receipts/rfm-qwen36-5090-1/`](receipts/rfm-qwen36-5090-1/README.md),
[`receipts/rfm-qwen36-h100nvl-1/`](receipts/rfm-qwen36-h100nvl-1/README.md),
[`receipts/rfm-qwen36-l40s-1/`](receipts/rfm-qwen36-l40s-1/README.md),
[`receipts/rfm-mixtral-l40s-1/`](receipts/rfm-mixtral-l40s-1/README.md),
[`receipts/rfm-mixtral-h100nvl-1/`](receipts/rfm-mixtral-h100nvl-1/README.md),
[`receipts/rfm-mixtral-l40s-2/`](receipts/rfm-mixtral-l40s-2/README.md),
[`receipts/rfm-mixtral-h100nvl-4k-1/`](receipts/rfm-mixtral-h100nvl-4k-1/README.md). Below, a source file is named relative to a
box's receipt directory.

## The predictions, box by box

OLMoE-1B-7B (`N` = 16):

| id | prediction | bar | RTX 5090 | H100 NVL | L40S | verdict |
|---|---|---|---|---|---|---|
| P1(a) | local flips over layers 2 to 15, as a share of accumulated flips there, at most | 0.5 | 0.218 | 0.237 | 0.198 | HELD x3 |
| P1(b) | layers 2 to 15 where the local rate is below the accumulated rate, at least | 10 of 14 | 14 of 14 | 14 of 14 | 14 of 14 | HELD x3 |
| P2(a) | local flips over layers 1 to 15 in their layer's bottom margin decile, at least | 0.50 | 0.979 | 0.990 | 0.989 | HELD x3 |
| P2(b) | local flips within 4 bf16 ulps of a tie, at least | 0.90 | 0.940 | 0.916 | 0.939 | HELD x3 |
| P2(b) | flip rate within 4 ulps over the rate beyond them, at least | 5 | 109.7 | 76.2 | 108.6 | HELD x3 |
| P3 | every arm R pass has R1's sets and logit bytes at every layer | equal | 80 of 80 | 80 of 80 | 80 of 80 | HELD x3 |
| P4 | flips by margin, per layer and pooled | none | below | below | below | REPORTED x3 |

Qwen3.6-35B-A3B (`N` = 40):

| id | prediction | bar | RTX 5090 | H100 NVL | L40S | verdict |
|---|---|---|---|---|---|---|
| P1(a) | local flips over layers 2 to 39, as a share of accumulated flips there, at most | 0.5 | 0.167 | 0.168 | 0.196 | HELD x3 |
| P1(b) | layers 2 to 39 where the local rate is below the accumulated rate, at least | 34 of 38 | 38 of 38 | 38 of 38 | 38 of 38 | HELD x3 |
| P2(a) | local flips over layers 1 to 39 in their layer's bottom margin decile, at least | 0.50 | **0.295** | **0.304** | **0.296** | **failed x3** |
| P2(b) | local flips within 4 bf16 ulps of a tie, at least | 0.90 | 0.9997 | 1.00 | 1.00 | cleared x3 |
| P2(b) | flip rate within 4 ulps over the rate beyond them, at least | 5 | 566.0 | unbounded | unbounded | cleared x3 |
| P2 | (a) and (b) | | | | | **FALSIFIED x3** |
| P3 | every arm R pass has R1's sets and logit bytes at every layer | equal | 200 of 200 | 200 of 200 | 200 of 200 | HELD x3 |
| P4 | flips by margin, per layer and pooled | none | below | below | below | REPORTED x3 |

Mixtral-8x7B (`N` = 32; the margin is `l(2) - l(3)`):

| id | prediction | bar | L40S, 2,048 tokens | H100 NVL, 2,048 tokens | L40S, 4,096 tokens | H100 NVL, 4,096 tokens | verdict |
|---|---|---|---|---|---|---|---|
| P1(a) | local flips over layers 2 to 31, as a share of accumulated flips there, at most | 0.5 | 0.153 | 0.147 | (0.152) | (0.129) | HELD x2; REPORTED at 4,096 x2 |
| P1(b) | layers 2 to 31 where the local rate is below the accumulated rate, at least | 26 of 30 | 30 of 30 | 30 of 30 | (30 of 30) | (30 of 30) | HELD x2; REPORTED at 4,096 x2 |
| P2 | local flips over layers 1 to 31, at least | 200 | **153** | **143** | 286 | 257 | **UNTESTED x2**; read at 4,096 x2 |
| P2(a) | local flips in their layer's bottom margin decile, at least | 0.50 | (1.000) | (1.000) | 1.000 | 1.000 | HELD at 4,096 x2 |
| P2(b) | local flips within 4 bf16 ulps of a tie, at least | 0.90 | (0.948) | (0.972) | 0.941 | 0.957 | HELD at 4,096 x2 |
| P2(b) | flip rate within 4 ulps over the rate beyond them, at least | 5 | (813.9) | (1,568.6) | 721.5 | 1,023.2 | HELD at 4,096 x2 |
| P3 | every arm R pass has R1's sets and logit bytes at every layer | equal | 160 of 160 | 160 of 160 | 160 of 160 | 160 of 160 | HELD x4 |
| P4 | flips by margin, per layer and pooled | none | below | below | below | below | REPORTED x4 |

In parentheses: computed, not read. Under 200 local flips the registration does not read P2's shares. At 4,096 tokens,
by Amendment 5, P1 "is a description at the larger fixture, and it neither confirms nor replaces the first box's
verdict", and Amendment 8 holds its box to the same: "P1 is a description, not a verdict, at this fixture ... It is
read and published as REPORTED." Both boxes' verdict files write P1 HELD, because the reducer they ran predates #2234;
#2234, merged as `06c3b670`, makes the reducer on `main` write it REPORTED, and the committed files stay as the boxes
wrote them. "Unbounded": no decision beyond 4 ulps flips locally, so the ratio has a zero denominator and the bar of 5 is
met (Amendment 1); `rfm_verdict.json` writes it as `null`.

### P1: most flips are carried from below

Source: `receipts/route_R_1.json` (R1's full pass, the reference sets) against `receipts/route_C_1.json` (C1's full
pass for accumulated flips; its two local passes for local ones); the reducer's `numbers.P1` in `rfm_verdict.json`.

| box | decisions, layers 2 to `N - 1` | accumulated flips | local flips | ratio (bar: at most 0.5) | layers with local below accumulated (bar) | the closest layer, local against accumulated | layer 1, local and accumulated (equal by construction) |
|---|---|---|---|---|---|---|---|
| `rfm-olmoe-5090-1` | 28,672 | 1,591 (5.5%) | 347 (1.21%) | **0.218** | **14 of 14** (10) | 2: 38 against 65 | 36 |
| `rfm-olmoe-h100nvl-1` | 28,672 | 1,487 (5.2%) | 353 (1.23%) | **0.237** | **14 of 14** (10) | 2: 35 against 57 | 50 |
| `rfm-olmoe-l40s-1` | 28,672 | 1,686 (5.9%) | 333 (1.16%) | **0.198** | **14 of 14** (10) | 2: 35 against 64 | 45 |
| `rfm-qwen36-5090-1` | 77,824 | 16,828 (21.6%) | 2,812 (3.61%) | **0.167** | **38 of 38** (34) | 2: 83 against 134 | 70 |
| `rfm-qwen36-h100nvl-1` | 77,824 | 16,859 (21.7%) | 2,836 (3.64%) | **0.168** | **38 of 38** (34) | 2: 75 against 127 | 72 |
| `rfm-qwen36-l40s-1` | 77,824 | 17,407 (22.4%) | 3,415 (4.39%) | **0.196** | **38 of 38** (34) | 2: 100 against 141 | 83 |
| `rfm-mixtral-l40s-1` | 61,440 | 949 (1.5%) | 145 (0.24%) | **0.153** | **30 of 30** (26) | 2: 8 against 11 | 8 |
| `rfm-mixtral-h100nvl-1` | 61,440 | 921 (1.5%) | 135 (0.22%) | **0.147** | **30 of 30** (26) | 6: 9 against 19 | 8 |
| `rfm-mixtral-l40s-2` (a description) | 122,880 | 1,791 (1.5%) | 273 (0.22%) | 0.152 | 30 of 30 (26) | 17: 17 against 42 | 13 |
| `rfm-mixtral-h100nvl-4k-1` (a description) | 122,880 | 1,851 (1.5%) | 239 (0.19%) | 0.129 | 30 of 30 (26) | 2: 11 against 25 | 18 |

Layer 1's two counts are equal on every box, as they must be: in both passes its router reads arm C's layer 0 applied
to the same embeddings. "The closest layer" is the one whose local count is the largest share of its accumulated
count.

### P2: where the local flips sit

Source: `receipts/route_R_1.json`'s `margins` (`l8_hex` and `l9_hex`, which hold `l(k)` and `l(k+1)`, and the
fp32-recomputed `s_margin_hex`, per layer and token) with C1's local passes in `receipts/route_C_1.json`; the reducer's
`numbers.P2`. The bottom decile `D10(L)` is 205 decisions a layer at 2,048 tokens and 410 at 4,096.

| box | local flips, layers 1 to `N - 1` (P2 reads at 200 or more) | in `D10(L)`: share (bar 0.50), lift | within 4 ulps: share (bar 0.90), count | the widest local flip, ulps | decisions within 4 ulps | local flip rate within 4 ulps / beyond | rate ratio (bar 5) |
|---|---|---|---|---|---|---|---|
| `rfm-olmoe-5090-1` | 383 | **0.979**, 9.78 | **0.940**, 360 | 279.75 | 3,835 (0.125) | 9.39% / 0.0855% (23 of 26,885) | **109.7** |
| `rfm-olmoe-h100nvl-1` | 403 | **0.990**, 9.89 | **0.916**, 369 | 353 | 3,830 (0.125) | 9.63% / 0.126% (34 of 26,890) | **76.2** |
| `rfm-olmoe-l40s-1` | 378 | **0.989**, 9.88 | **0.939**, 355 | 109.625 | 3,823 (0.124) | 9.29% / 0.0855% (23 of 26,897) | **108.6** |
| `rfm-qwen36-5090-1` | 2,882 | **0.295**, 2.94 | 0.9997, 2,881 | 9 | 66,757 (0.836) | 4.32% / 0.0076% (1 of 13,115) | 566.0 |
| `rfm-qwen36-h100nvl-1` | 2,908 | **0.304**, 3.04 | 1.00, 2,908 | 2 | 66,752 (0.836) | 4.36% / 0 (0 of 13,120) | unbounded |
| `rfm-qwen36-l40s-1` | 3,498 | **0.296**, 2.96 | 1.00, 3,498 | 2 | 66,726 (0.835) | 5.24% / 0 (0 of 13,146) | unbounded |
| `rfm-mixtral-l40s-1` | **153** | (1.000), 9.99 | (0.948), 145 | 96 | 1,383 (0.022) | 10.48% / 0.0129% (8 of 62,105) | (813.9) |
| `rfm-mixtral-h100nvl-1` | **143** | (1.000), 9.99 | (0.972), 139 | 44 | 1,376 (0.022) | 10.10% / 0.0064% (4 of 62,112) | (1,568.6) |
| `rfm-mixtral-l40s-2` | 286 | **1.000**, 9.99 | **0.941**, 269 | 101 | 2,725 (0.021) | 9.87% / 0.0137% (17 of 124,251) | **721.5** |
| `rfm-mixtral-h100nvl-4k-1` | 257 | **1.000**, 9.99 | **0.957**, 246 | 15 | 2,716 (0.021) | 9.06% / 0.0089% (11 of 124,260) | **1,023.2** |

The bottom decile holds 205 of 2,048 decisions (0.1001; 410 of 4,096 at 4,096 tokens), so the lift is the share over
that, and 9.99 is its largest value. Where nearly every local flip sits in the bottom decile, as on OLMoE and Mixtral,
the 4-ulp window is narrow: `|l(k)|` has its median at 0.328 on OLMoE and 0.930 on Mixtral, so an eighth (OLMoE) or a
fiftieth (Mixtral) of the decisions lie within 4 ulps, and a few valid flips lie far beyond them. On Qwen3.6 the window
is wide: the median `|l(8)|` is 4.25, where the bf16 grid is 2^-5, so 0.836 of the decisions lie within 4 ulps, about a
fifth are exact bf16 ties, and the local flips, all or all but one of them within 4 ulps, spread over the bottom six
deciles of the recomputed margin, nearly all in the bottom five (P4).

### P3: the reference repeats itself

Source: `receipts/route_R_1.json`'s two local passes and `receipts/route_R_2.json`'s three passes, each against
`receipts/route_R_1.json`'s full pass; the reducer's `numbers.P3_layers_differing` (empty on every box).

- On each box, R1's two local passes and R2's three passes have R1's top-k sets and logit bytes at every layer:
  **80 layer comparisons on each OLMoE box, 200 on each Qwen3.6 box and 160 on each Mixtral box, every one equal.**
- Arm C repeats itself too: C2's three passes equal C1's at every layer, 48, 120 and 96 of them per box
  (`receipts/route_C_2.json` against `receipts/route_C_1.json`; `numbers.C_layers_differing` empty). So the
  perturbation is one function on each box, and P1 and P2 can be read.

### P4: the tables

Source: re-derived from `receipts/route_R_1.json` and `receipts/route_C_1.json`; the same counts are in
`rfm_verdict.json`'s `tables` (`ulp_bins`, `local_by_decile`, `acc_by_decile`, `swapped`, `prob_decile`,
`bf16_decile`, `abs_l8_quantiles`, `logit_delta_C1`).

Pooled over layers 1 to `N - 1`, by margin in bf16 ulps (decisions / local flips / accumulated flips):

| margin, ulps | 0 (a tie) | (0, 1] | (1, 2] | (2, 4] | (4, 8] | (8, 16] | above 16 |
|---|---|---|---|---|---|---|---|
| `rfm-olmoe-5090-1` | 485 / 126 / 209 | 887 / 157 / 306 | 864 / 50 / 220 | 1,599 / 27 / 239 | 2,622 / 7 / 234 | 4,046 / 10 / 170 | 20,217 / 6 / 249 |
| `rfm-olmoe-h100nvl-1` | 450 / 125 / 202 | 897 / 166 / 319 | 925 / 46 / 219 | 1,558 / 32 / 198 | 2,574 / 12 / 198 | 4,041 / 12 / 171 | 20,275 / 10 / 230 |
| `rfm-olmoe-l40s-1` | 473 / 137 / 215 | 846 / 144 / 305 | 891 / 46 / 222 | 1,613 / 28 / 265 | 2,638 / 12 / 256 | 3,987 / 5 / 205 | 20,272 / 6 / 263 |
| `rfm-qwen36-5090-1` | 16,080 / 1,656 / 7,127 | 22,369 / 1,221 / 6,927 | 13,763 / 4 / 1,816 | 14,545 / 0 / 817 | 9,404 / 0 / 177 | 3,200 / 1 / 32 | 511 / 0 / 2 |
| `rfm-qwen36-h100nvl-1` | 15,798 / 1,665 / 6,973 | 22,713 / 1,238 / 7,085 | 13,725 / 5 / 1,821 | 14,516 / 0 / 849 | 9,394 / 0 / 186 | 3,196 / 0 / 17 | 530 / 0 / 0 |
| `rfm-qwen36-l40s-1` | 15,980 / 1,998 / 7,281 | 22,550 / 1,477 / 7,229 | 13,733 / 23 / 1,906 | 14,463 / 0 / 839 | 9,452 / 0 / 206 | 3,173 / 0 / 29 | 521 / 0 / 0 |
| `rfm-mixtral-l40s-1` | 147 / 51 / 75 | 290 / 57 / 104 | 305 / 24 / 81 | 641 / 13 / 110 | 1,236 / 3 / 153 | 2,465 / 2 / 149 | 58,404 / 3 / 285 |
| `rfm-mixtral-h100nvl-1` | 156 / 47 / 66 | 304 / 71 / 124 | 320 / 17 / 90 | 596 / 4 / 103 | 1,258 / 3 / 148 | 2,404 / 0 / 117 | 58,450 / 1 / 281 |
| `rfm-mixtral-l40s-2` | 294 / 82 / 140 | 588 / 121 / 226 | 635 / 40 / 189 | 1,208 / 26 / 233 | 2,425 / 10 / 264 | 4,991 / 4 / 269 | 116,835 / 3 / 483 |
| `rfm-mixtral-h100nvl-4k-1` | 304 / 89 / 136 | 601 / 104 / 232 | 621 / 38 / 183 | 1,190 / 15 / 234 | 2,443 / 7 / 254 | 4,948 / 4 / 271 | 116,869 / 0 / 559 |

By decile of the fp32-recomputed margin, pooled over layers 1 to `N - 1` (decile 1 is the smallest margins):

| box, flips | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| OLMoE RTX 5090, local | 375 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| OLMoE RTX 5090, accumulated | 987 | 337 | 152 | 69 | 36 | 30 | 12 | 4 | 0 | 0 |
| OLMoE H100 NVL, local | 399 | 4 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| OLMoE H100 NVL, accumulated | 942 | 310 | 140 | 81 | 37 | 18 | 4 | 4 | 1 | 0 |
| OLMoE L40S, local | 374 | 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| OLMoE L40S, accumulated | 1,036 | 358 | 179 | 78 | 49 | 22 | 7 | 2 | 0 | 0 |
| Qwen3.6 RTX 5090, local | 849 | 871 | 728 | 361 | 72 | 1 | 0 | 0 | 0 | 0 |
| Qwen3.6 RTX 5090, accumulated | 3,678 | 3,525 | 3,103 | 2,333 | 1,654 | 1,157 | 756 | 402 | 216 | 74 |
| Qwen3.6 H100 NVL, local | 885 | 900 | 704 | 371 | 47 | 1 | 0 | 0 | 0 | 0 |
| Qwen3.6 H100 NVL, accumulated | 3,623 | 3,556 | 3,087 | 2,310 | 1,682 | 1,198 | 739 | 455 | 218 | 63 |
| Qwen3.6 L40S, local | 1,036 | 1,021 | 852 | 487 | 92 | 10 | 0 | 0 | 0 | 0 |
| Qwen3.6 L40S, accumulated | 3,704 | 3,625 | 3,170 | 2,479 | 1,767 | 1,240 | 752 | 438 | 232 | 83 |
| Mixtral L40S, local | 153 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixtral L40S, accumulated | 759 | 108 | 50 | 23 | 9 | 5 | 2 | 0 | 1 | 0 |
| Mixtral H100 NVL, local | 143 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixtral H100 NVL, accumulated | 720 | 115 | 58 | 17 | 11 | 5 | 2 | 1 | 0 | 0 |
| Mixtral L40S 4,096, local | 286 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixtral L40S 4,096, accumulated | 1,465 | 205 | 84 | 28 | 12 | 5 | 3 | 1 | 1 | 0 |
| Mixtral H100 NVL 4,096, local | 257 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Mixtral H100 NVL 4,096, accumulated | 1,464 | 223 | 106 | 40 | 14 | 9 | 6 | 5 | 2 | 0 |

- On OLMoE and Mixtral, local flips stop by the third decile; on Qwen3.6 they reach the sixth. Accumulated flips reach
  the eighth to the tenth everywhere.
- Ranked by the margin of the router's fp32 probabilities instead, 373, 395 and 370 local flips fall in the bottom
  decile on OLMoE (RTX 5090, H100 NVL, L40S), 877, 874 and 1,007 on Qwen3.6, and every one on Mixtral (153, 143, 286, 257).
- On OLMoE and Mixtral every local flip swaps one expert; on Qwen3.6, 8, 19 and 20 swap two. Accumulated flips swap
  one expert 1,613, 1,523 and 1,713 times on OLMoE (two: 14, 14, 17; three: 0, 0, 1); 15,488, 15,546 and 16,014 times
  on Qwen3.6, with 1,114, 1,151 and 1,150 swapping two and 296, 234 and 326 three to eight; and 955, 928, 1,800 and 1,845
  times on Mixtral, with 2, 1, 4 and 24 swapping two.
- The accumulated flips over layers 1 to `N - 1`, read without a bar: on OLMoE 1,627, 1,537 and 1,731, of which
  60.7%, 61.3% and 59.8% lie in the bottom decile and 59.9%, 61.0% and 58.2% within 4 ulps (653, 599 and 724 beyond);
  on Qwen3.6 16,898, 16,931 and 17,490, of which 21.8%, 21.4% and 21.2% in the bottom decile and 98.8%, 98.8% and 98.7%
  within 4 ulps (211, 203 and 235 beyond); on Mixtral 957, 929, 1,804 and 1,869, of which 79.3%, 77.5%, 81.2% and 78.3% in
  the bottom decile and 38.7%, 41.2%, 43.7% and 42.0% within 4 ulps (587, 546, 1,016 and 1,084 beyond).
- `|l(k)|` over layers 1 to `N - 1` has its 1st, 50th and 99th percentiles at 0.0060 to 0.0063, 0.328 and 2.0 on OLMoE;
  3.48, 4.25 and 4.78 on Qwen3.6; 0.071 to 0.074, 0.930 to 0.934 and 3.31 to 3.33 on Mixtral.
- A local pass changes 22.6% to 39.6% of a layer's bf16 logits on OLMoE, 6.9% to 14.8% on Qwen3.6 and 41.8% to 65.2%
  on Mixtral; the full pass changes up to 71.4% to 72.4% (OLMoE, layers 12 and 13), 61.2% to 63.0% (Qwen3.6, layer
  23) and 87.6% to 88.1% (Mixtral, layers 24 and 27).

## The families side by side

Qwen3-30B-A3B's four boxes are read in #2208 and #2215 and are not repeated here.

| box | family | card | registered by | P1 | P2 | P3 | P2 local flips (floor 200) | D10 share (bar 0.50) | within 4 ulps (bar 0.90) | rate ratio (bar 5) | decisions within 4 ulps | USD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `rfm-olmoe-5090-1` | OLMoE-1B-7B | RTX 5090 | Am. 4 | HELD | HELD | HELD | 383 | 0.979 | 0.940 | 109.7 | 0.125 | 0.068 |
| `rfm-olmoe-h100nvl-1` | OLMoE-1B-7B | H100 NVL | Am. 6 | HELD | HELD | HELD | 403 | 0.990 | 0.916 | 76.2 | 0.125 | 0.323 |
| `rfm-olmoe-l40s-1` | OLMoE-1B-7B | L40S | Am. 6 | HELD | HELD | HELD | 378 | 0.989 | 0.939 | 108.6 | 0.124 | 0.165 |
| `rfm-qwen36-5090-1` | Qwen3.6-35B-A3B | RTX 5090 | Am. 4 | HELD | **FALSIFIED on (a)** | HELD | 2,882 | **0.295** | 0.9997 | 566.0 | 0.836 | 1.157 |
| `rfm-qwen36-h100nvl-1` | Qwen3.6-35B-A3B | H100 NVL | Am. 6 | HELD | **FALSIFIED on (a)** | HELD | 2,908 | **0.304** | 1.00 | unbounded | 0.836 | 0.863 |
| `rfm-qwen36-l40s-1` | Qwen3.6-35B-A3B | L40S | Am. 6 | HELD | **FALSIFIED on (a)** | HELD | 3,498 | **0.296** | 1.00 | unbounded | 0.835 | 0.72 |
| `rfm-mixtral-l40s-1` | Mixtral-8x7B | L40S | Am. 4 | HELD | UNTESTED | HELD | **153** | (1.000) | (0.948) | (813.9) | 0.022 | 0.688 |
| `rfm-mixtral-h100nvl-1` | Mixtral-8x7B | H100 NVL | Am. 7 | HELD | UNTESTED | HELD | **143** | (1.000) | (0.972) | (1,568.6) | 0.022 | 0.963 |
| `rfm-mixtral-l40s-2` | Mixtral-8x7B, 4,096 tokens | L40S | Am. 5 | REPORTED | HELD | HELD | 286 | 1.000 | 0.941 | 721.5 | 0.021 | 0.804 |
| `rfm-mixtral-h100nvl-4k-1` | Mixtral-8x7B, 4,096 tokens | H100 NVL | Am. 8 | REPORTED | HELD | HELD | 257 | 1.000 | 0.957 | 1,023.2 | 0.021 | 0.894 |

## What UNTESTED and FALSIFIED mean here

In the registration's own words, with the amendments that read them for a family:

- **P2 UNTESTED** (`rfm-mixtral-l40s-1`, 153 local flips; `rfm-mixtral-h100nvl-1`, 143). The registration's rule:
  "UNTESTED below **200** local flips", because "Under 200, the shares are not read." Its licence row: "Nothing is
  licensed by that prediction. One re-ask of the affected measurement may be registered by amendment, naming what made
  it UNTESTED or VOID." For a family, Amendment 4: "Nothing is licensed by that prediction on that family. One re-ask
  of it may be registered by amendment, naming what made it so." Both boxes read P1 and P3 HELD, so only P2 is
  without a licence.
  - **Mixtral's UNTESTED at 2,048 tokens on Ada is answered by Amendment 5's HELD at 4,096 tokens on the same card
    model.** Amendment 5 named the cause ("too few local flips at 2,048 tokens") and re-asked P2 once on an L40S
    (`rfm-mixtral-l40s-2`, on another host), where 286 local flips read P2 HELD. Its licence is "for this architecture
    (Ada) and this fixture only", and "Nothing about the 2,048-token fixture changes."
  - **Mixtral's UNTESTED at 2,048 tokens on Hopper is answered the same way by Amendment 8's HELD at 4,096 tokens on
    an H100 NVL.** Amendment 7 had said its UNTESTED P2 "is not the re-ask" and left Amendment 5's as registered.
    Amendment 8 is "the one re-ask of Amendment 7's P2": "The cause it names is the flip count at 2,048 tokens. The
    remedy is the one Amendment 5 registered for Ada: read twice the tokens." `rfm-mixtral-h100nvl-4k-1` reached 257
    local flips and read P2 HELD.
  - So Mixtral's P2 holds at 4,096 tokens on Ada and on Hopper, and both 2,048-token boxes stayed UNTESTED.
- **P2 FALSIFIED on its part (a)** (`rfm-qwen36-5090-1`, `rfm-qwen36-h100nvl-1`, `rfm-qwen36-l40s-1`). The
  registration's rule: P2 is "HELD if (a) and (b); otherwise FALSIFIED", (a) being "at least **0.50** of them lie in
  their layer's bottom decile `D10(L)`". Qwen3.6's local flips put 0.295, 0.304 and 0.296 there; part (b) cleared on
  all three. Amendment 1 reads a FALSIFIED by the clause that failed; for (a): "No margin threshold is licensed: valid
  flips are not concentrated in the bottom decile of the recomputed margin." Amendment 4, for a family: "That
  prediction is published at full volume, naming the clause that failed (Amendment 1, item 3), and its licence is
  narrowed to the families where it held. Qwen3-30B-A3B's readings stand." Amendment 6: "Qwen3.6's P2 FALSIFIED on
  Blackwell stands whatever these boxes read"; the Hopper and Ada boxes read the same.
- **Nothing is VOID and no P1 or P3 is FALSIFIED.**

## What the amendments license

**Amendment 4**, in its words, for a family's box: "P3's licence, and each HELD prediction's, may say they hold on that
family, for 2,048 tokens of this text on that card." **Amendment 6**: "a HELD adds that architecture to the
prediction's licence for that family". **Amendment 7**: "P1 and P3 HELD add Hopper to Mixtral's P1 and P3 licences."
**Amendment 5**: "For Mixtral at the 4,096-token fixture, P2 licenses exactly as Amendment 4 licenses P2 for a family,
for this architecture (Ada) and this fixture only." **Amendment 8**: "P2 HELD: adds Hopper to Mixtral's P2 licence at
4,096 tokens"; "P1 and P4: descriptions"; "P3: graded on this box, as registered." The licences they extend, in the registration's and Amendment 1's
words:

- **P3 HELD** (Amendment 1): "The reference repeats itself exactly on this box, so a repeat of it is a valid control
  for an end-to-end comparison." On all ten boxes.
- **P1 HELD:** "End-to-end route agreement is not a correctness gate: on this model two valid paths diverge mostly by
  accumulation. Gradient and output parity are compared with the routing locked to the reference's sets." For
  OLMoE-1B-7B and Qwen3.6-35B-A3B on Blackwell, Hopper and Ada, and for Mixtral-8x7B on Ada and Hopper.
- **P2 HELD:** "A local route check (each layer fed the reference's input) may accept a flip where the reference's
  margin is at most 4 bf16 ulps and treat a local flip above it as a defect signal. Its false-alarm rate on a valid
  path is the measured share of local flips above 4 ulps (at most 10% by the bar)." For OLMoE-1B-7B on Blackwell,
  Hopper and Ada, where that share is 0.060, 0.084 and 0.061; and for Mixtral-8x7B at 4,096 tokens on Ada and on
  Hopper, where it is 0.059 and 0.043. Amendment 1 adds that such a gate passes the share of all decisions within 4 ulps without looking at them:
  0.124 to 0.125 on OLMoE and 0.021 on Mixtral.
- **P1 and P2 both HELD:** "Both of the above: lock routing for parity, and gate route flips only above 4 ulps of the
  reference's margin, measured locally." For OLMoE-1B-7B on all three architectures.
- **P2 FALSIFIED on (a)** (Amendment 1): "No margin threshold is licensed". P2's licence does not reach
  Qwen3.6-35B-A3B on any architecture.
- **P2 UNTESTED:** nothing, for Mixtral-8x7B at 2,048 tokens on Ada and on Hopper.
- **P1 at 4,096 tokens** (Amendments 5 and 8): a description, REPORTED on both 4,096-token boxes; Mixtral's P1 licence
  rests on the two 2,048-token boxes.
- **P4 REPORTED** (Amendment 1): "No licence: a description."

Each licence is a proposal a later pull request may cite. This pull request changes no gate, no default and no code.

## What it does not show

- **One model per family.** Each at one revision, NF4 experts on the per-expert reference loop, Qwen3.6's text tower
  only. Nothing here says the structure holds on another model.
- **One fixture.** The same Alpaca text in each family's tokenizer, 2,048 tokens (4,096 on two Mixtral boxes). No other text,
  length or batch was read; the flip rates are this text's.
- **One perturbation.** The arms differ only in the expert compute dtype, bf16 against fp32, over the same NF4 bytes.
  The fused, grouped, hybrid and arena paths, any kernel and fp16 were not measured.
- **One card per architecture and family, one software stack, fewer hosts than boxes.** All on torch 2.8.0+cu128 with
  the same pins; the drivers differ by box; five boxes shared two hosts (above).
- **A 4-ulp gate's width depends on the family.** An ulp is a fixed fraction of the boundary logit: the window holds
  0.836 of Qwen3.6's decisions, an eighth of OLMoE's and about 0.02 of Mixtral's. P2 HELD bounds the flips, not the
  window.
- **The bound is local.** End to end, valid flips lie beyond 4 ulps on every box (P4): an end-to-end route check at
  that bound would flag a valid path.
- **Mixtral's P2 at 2,048 tokens** was not read on either card: too few local flips. At 4,096 tokens it was read on
  one L40S and one H100 NVL, on two hosts.
- **Neither arm is the true routing**, and only forward routing was read: no gradient, loss or training step.
