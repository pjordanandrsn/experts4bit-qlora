# DRAFT of TC1 amendment 85: the main branches of e4b and Unsloth on one RTX 5090

> **Not registered.** Nothing here binds a run and no box may launch from it. It becomes amendment 85 when the maintainer moves it into `TC1-PREREG.md` with every OPEN item filled.

**The question.** At TC1's field recipe on one RTX 5090, how do e4b and Unsloth compare in GPU time and wall time per step, each at the head of its main branch at 19:07 UTC on 24 December 2026 and in its own training loop?

**Why now.** TC1's last valid reading is of Unsloth 2026.9.14, in a training loop of ours. Amendments 79 and 80 both read NOT_READ through faults in our own instruments, and both faults fell on Unsloth. In amendment 80's void draws Unsloth 2026.10.8 was the faster and the smaller. Unsloth now has features that only its own trainer turns on.

| | |
|---|---|
| Compared | GPU time and wall time per step, each by one rule that reads the same whichever side is ahead |
| Reported, not compared | peak memory, and step 27, where Unsloth takes another kernel path |
| Not claimed | another recipe, model, card, CPU, torch version or commit, a longer run, a run set in epochs, and either side as its users get it from PyPI |
| Not tested | Unsloth's automatic offloading. The model fits on this card, and nothing asks for it |

Every sentence that quotes the result carries both commits, the torch version and the date. The result is never set beside TC1's older rows as a before and an after: they differ in torch, training loop, loss weighting, adapter precision and Unsloth's release.

## How each side trains

| | Unsloth | e4b |
|---|---|---|
| Loop | its own `SFTTrainer`, at its defaults | a plain loop around `enable_fast_train(dgrad=True)`, the fast path its README gives |
| Padding | none, unless its own check of the model turns that off | each micro-batch to its longest row |
| Adapters | its own default precision, which its trainer sets | its own default precision: bf16 on the experts, fp32 on attention |
| Same for both | the rows and their order, the adapters' rank and starting values, AdamW and its settings, the loss weighted by the step's tokens, gradients clipped at 1.0 | |

- Both train on the same 95,002 tokens in 60 steps. e4b's batches hold 129,460 positions and Unsloth's 95,482, plus some filler that its graph probe adds in the first steps. So a ratio per trained token is the ratio per step.
- e4b's command-line trainer, `python -m experts4bit_qlora.train`, is not used. It sorts rows by length and so pads less, but then the two sides would not train on the same rows in the same order.
- **Each side trains its adapters at its own default precision**, because that is what its user gets. Both are read in every arm but the last, before step 1 and after the last step, and the result names both as read. This is the type the adapters are stored in, not the type they are multiplied in or that of their gradients, which this run doesn't read.
  - Unsloth turns its adapters to bf16, and rounds their steps stochastically, when fp32 ones and their gradients would take more than a quarter of the card's free memory (`unsloth/models/loader.py:1719-1866`, `unsloth/optimizers/bf16_stochastic_rounding.py:2296-2399`). By that rule we expect bf16 here. If it stays at fp32, that is its default too and is read as such. e4b does not round stochastically.
  - "Matched" is said of the rows, the number of updates, the rank, and the starting values compared as bf16, and of nothing else. TC1's older matched rows set both sides to fp32.
- **Unsloth tries the model before it lays rows end to end**, with three short forwards on random tokens before step 1. If rows leak into each other, its trainer pads (`unsloth/trainer.py:949-1021`, `unsloth/models/rl.py:6410-6511`). We expect it to pass and can't know that without a card. If it pads, that is its default here: the draws count, the page says so, and the bars below still hold, because no padded micro-batch on steps 28 to 30 is over 1,024 positions.
- TC1's older rows weighted each micro-batch alike, did not clip, and ran both sides in one shared loop.
- With `num_train_epochs` Unsloth also packs rows, if its check of the model allows that. A fixed number of steps turns that off. It is not measured here.
- Our code adds nothing inside Unsloth's layers and no trainer callback, because Unsloth turns features off when it finds unknown ones. Our one optimizer hook carries the mark by which Unsloth knows hooks that leave the gradients alone.
- Unsloth picks its expert backend itself, and the receipt must show `grouped_mm`.

## The box

Token `qwen3pos85`: amendment 80's box as amended by 82 and 84, with the changes below.

- **Recipe:** Qwen3-30B-A3B at `ad44e777`, 60 steps, alpaca, seq 2048, micro-batch 2 x accumulation 4, r 16, `--adapter-dtype native`, starting values `matched:3407`.
- **Arms:** e4b `fused_attn4_m_fd` and Unsloth `ckpt_unsloth_m_fv`, in one environment. All run 60 steps, because Unsloth's choice to record graphs depends on the steps that are left.

| order | arm | profiled steps | use |
|---|---|---|---|
| 1, 2 | e4b, Unsloth (`_prof`) | 28 to 30 | **judged**, GPU time; also the gate |
| 3 to 6 | e4b, Unsloth, Unsloth, e4b | none | **judged**, wall time |
| 7, 8 | Unsloth, e4b (`_prof_d2`) | 28 to 30 | **judged**, GPU time |
| 9, 10 | e4b, Unsloth (`_s27`) | 27 | reported only |
| 11 | Unsloth with `UNSLOTH_GC_KEEP_LAYERS=0` (`_keep0`) | none | reported only |
| 12 | Unsloth in the older rows' shared loop (`_oldloop`) | none | reported only |

Arm 12 never reaches the point at which Unsloth's trainer changes its adapters. So it may differ from the timed draws in precision as well as in the loop, and it explains nothing about them.

- **The arms that time and the arms that profile are separate processes.** No judged second comes from an arm that ran the profiler.
- **Why steps 28, 29 and 30:** they hold the mean work of steps 11 to 60 within 0.2 % on both sides. The steps that earlier amendments profiled, 23 to 25, are 12.5 % lighter.
- **Not built on this box:** the torch 2.8 environment that older tokens install. No arm here uses it.
- **When a draw is repeated:** only for the host. An arm that finished while the host's median load was over 6.0 is set aside and run again, at most twice (`TC1_LOAD_GATE=6.0`, `TC1_LOAD_RETRIES=2`). The last attempt stands. The gate reads the load and never a result, and the report lists every attempt.
- **No draw is repeated for any other reason.** If one of the eight judged draws fails after the gate, the box runs on and reads NOT_READ.
- A failure in arms 9 to 12 changes nothing in the reading.

## The versions

Both sides are the head of their main branch at 19:07 UTC on 24 December 2026. Both are unreleased, and the page says so. These commits stay fixed: neither side is moved for a later one.

| package | commit | calls itself |
|---|---|---|
| `experts4bit-qlora` | `6923073f25cc51602ef44c4044f8852e11f32cde` | 0.60.0 |
| `grouped-nf4-gemm` | `51a3abe43c4d19200aa3061605fba2a7fa310fca` | 0.53.0 |
| `unsloth` | `551bc0aff2078cafad8da0fc0d37d5db2376cc99` | 2026.12.16 |
| `unsloth_zoo` | `b049e54bb2a1b760dff3165a7b1f4a908c36ae2d` | 2026.12.13 |

| the rest of the environment | the kit's pin | at registration |
|---|---|---|
| `torch`, with Unsloth's extra `cu130-torch2141` | 2.14.1+cu130 | OPEN |
| `bitsandbytes`, `peft`, `accelerate`, `transformers`, `trl`, `triton`, `datasets`, `torchao` | 0.51.0, 0.22.0, 1.16.0, 5.18.0, 1.20.0, 3.8.0, 4.8.5, 0.18.0 | OPEN |

- **A version proves nothing here.** Each commit still carries the version of the release before it, or of the one to come. So `source_proof.py` asks git for the commit's file list and compares every file that pip recorded with it, before any arm. A file in the package folders that pip did not record fails the check. All four commits stand in every receipt.
- **The package under test is e4b's tree `c161040fff18edcb67432476d5b610216771c160`**, the package at that commit. The results page lists the package changes since then.
- **torch 2.14.1 on both sides** is what Unsloth's install line picks when no torch is named. TC1's older rows ran on 2.12.1. None of e4b's published readings is on 2.14.1.
- If either side does not run on it, the box ends without a reading. There is no return to 2.12.1.
- The last row of the second table is what pip resolves with it. `torchao` is pinned at install and not checked afterwards.

## What must be on in Unsloth's draws

A judged draw of Unsloth is not VALID when one of these is missing or unread:

- **No padding** in any micro-batch, or padding in all of them with the verdict of Unsloth's own check beside it. And the expert backend `grouped_mm`.
- **Nothing that our arm switched off:** no callback that stops its cache of decoded weights, and no optimizer hook of ours that stops it from folding the gradient clip into its optimizer step.
- **Its own state, step by step:** the layers it kept, the cache's counts, and whether its graphs were `on` or `off`.

- **Its adapters' precision** before step 1 and after the last step, the same at both, and its rounding either on for every bf16 adapter or off for all.

For e4b, a judged draw is not VALID when its adapters are away from its default precision. And all eight judged draws must start from the same adapter values, compared as bf16.

How far each feature then goes is Unsloth's own decision, so it is reported and never judged:

- **Kept layers.** It lets as many layers as fit in free memory keep their activations.
- **The cache of decoded weights** gets what memory is left, which may be none. A cache that serves nothing is a healthy run. The result gives the share of the reads it counted.
- **Recorded CUDA graphs can't switch on in this run.** Unsloth weighs what they save in the steps that are left against the cost of recording them. By its own rule, as we read it, a run with these rows needs about 110 steps at the very least, and this one has 60. They may switch on in a full pass over a few thousand rows, which this run doesn't test. The page says so.

## Unsloth's kernel launches

Unsloth decides again before each forward which layers keep their activations (`unsloth/models/_utils.py:15812`, `:15534`). So the expert forwards in a step, **F**, are not fixed. P is layers x accumulation, 48 x 4 = 192. A kept layer runs its experts once a micro-batch and any other layer twice, so F is 384 less the kept layers, summed over the step's micro-batches, and **192 <= F <= 384**. The kept layers are read from the marks that Unsloth's own checkpointing obeys.

With graphs off, and for micro-batches of at most 1,024 positions, a step launches exactly:

| kernel | launches a step | at F = 384 | source, in `unsloth_zoo/temporary_patches/` |
|---|---|---|---|
| `_nf4_grouped_kernel` | 2F + 2P | 1,152 | `moe_nf4_grouped.py:744`, `moe_utils.py:7204-7247` |
| `_grouped_gemm_kernel` | 4F + 4P | 2,304 | `moe_utils.py:7400-7426` |
| `_grouped_wgrad_kernel` | 4P | 768 | `moe_utils.py:1061` |
| `aten::_grouped_mm` | 0 | 0 | |

- **The bars are equalities**, summed over steps 28, 29 and 30. The marks and the profile are independent, so each checks the other.
- **They come from the source only. No run has confirmed them.** On a mismatch this amendment has no answer: the counts are published, no side is named and no ratio is given.
- **With graphs on**, Unsloth's own state is the proof and the launches are only reported. Fewer launches than F = 192 gives, or more than F = 384 gives, mean that the profiler did not see every kernel. Then only the wall time is read.
- The torch op is held to zero only where the profile's list was not cut short.
- **Step 27** holds the one Unsloth micro-batch over 1,024 positions, as long as Unsloth does not pad. It is in the wall time and not in the GPU time. Arms 9 and 10 profile it with no bar.
- **The proof covers the profiled steps** of each profiled draw, not every step. A counter in every step would stop Unsloth from recording graphs, so there is none. e4b keeps its own counter, one Python addition a call.
- **The profiler may change Unsloth's run**, because it uses memory outside torch's allocator, and Unsloth reacts to such memory. Only the wall time is read when, on steps 28 to 30, a profiled draw differs from the two timed draws in one of these ways:
  - its F lies more than 5 % outside theirs, in either direction (`_utils.py:14876-14911`);
  - its cache's share lies more than 5 points outside theirs, in either direction;
  - its cache counted a number of reads that lies more than 5 % outside theirs, in either direction, because a cache that was dropped counts none;
  - Unsloth emptied its cache over such memory on those steps, and more often than in either timed draw (`unsloth/kernels/dequant_cache.py:466-477`).

## The card and the gate

- **Before install:** power limit at least **575 W**, and a busy median of at least **2700 MHz** in the burn. Otherwise rc 18, a host refusal.
- **Also before install: a driver below 615**, or rc 18. In our clock logs from driver 615, every busy sample that was not held back by the power limit carried the flag `Reliability`. No log from drivers 580 to 610 has it. Amendment 83's clock rule refuses that flag from 95 % of the busy samples on, so there it would refuse most sound cards. We assume the same of newer drivers. An unreadable driver is refused too.
- **Every arm** is judged at 2700 MHz on the clock samples inside steps 2 to 60. Step 1 is left out on both sides, as a precaution: it compiles, and how long that takes on this torch is not known. A REFUSE or UNREAD draw on either side makes the box NOT_READ.
- **The gate** is arms 1 and 2, judged as they are judged at the end, e4b's own fast path included. If either fails, no other arm runs and the box reads NOT_READ.
- **Files:** `card_clock_timed.py` at `b1049675e97001ca06e8ead32c57074d6444cfcfcc10098e067507dd75ea23c4`, `card_clock.py` at `14494c6d045f5840457fb26477c83435f17ecfdf35438a0cfcbd703d6547eba8`, `source_proof.py` at `1eb9d4341c5abfdeadcc51b7aba21ed91a3b8f58a61880b596374f690a4bbade`, and `release_proof.py`, whose checks it uses, at `aff3fc80db8d35bbf94a9aaeed125c9d424cfe93bf16eb0e6868b6f9d03f13e0`.

## The rule

A draw is VALID under amendment 80's rule as amended by 83 and 84, with the bars above. The first that applies is the reading.

1. `NOT_READ`: any box fact fails, the gate fails, or any of the eight judged draws is not VALID, or they did not all start from the same adapter values.
2. `STATES_DIFFER`: Unsloth's four judged draws were not all alike in one of these: its graphs (on, off, or changed after step 10), its adapters' precision, its stochastic rounding, or its padding. The draws are listed apart and never averaged.
3. `QUALITY_DIFFERS`: the two sides' mean held-out losses at step 60 differ by more than 0.01. No side is named.
4. `WALL_ONLY`: the GPU time can't be read: the profiler changed Unsloth's run, or did not see every kernel with graphs on. The wall time is published alone and no side is named.
5. `READ`: GPU time per profiled step (kernels only) and wall time per step (median of steps 11 to 60) are each judged alone.
   - **UNSTABLE** when the two draws of either side differ by more than 5 % ((higher - lower) / mean).
   - **AHEAD**, with the side, when its median is lower by at least **5 %** ((higher median - lower median) / higher median).
   - **NO DIFFERENCE SHOWN** otherwise. That does not say that the two are equal.

**What two draws can show.** A side's two draws may lie 5 % apart, and beyond that its figure is not used. Two draws show that a side repeats itself on this box. They give no confidence interval, and nothing about other boxes. In amendment 80 the draws lay 0.3 % and 0.4 % apart in wall time and 0.03 % and 0.5 % in GPU time. A gap under 5 % is never claimed, however well the draws agree.

**A headline names a side** only when at least one of the two reads AHEAD, neither is UNSTABLE, and both medians point the same way. Amendment 80 allowed Unsloth 10 % between draws and e4b 5 %. Here both have 5 %.

**Peak memory is reported and never ranked.** Unsloth spends free memory on speed, so its peak partly shows how large the card is. Both peaks are printed with that reason, the kept layers and the graph state. Arm 11 shows Unsloth's peak when it keeps no layer.

## Predictions

None of them sets or moves a bar. The numbers are free on `main` on 2026-12-24.

- **P239:** Unsloth's launches are exactly the ones above in both profiled draws. With graphs on it is untested.
- **P240:** GPU time per step reads Unsloth AHEAD.
- **P241:** wall time per step reads Unsloth AHEAD. It is tested under WALL_ONLY as well, which is a prediction's result and no claim.

## What gets published

`pos85.py` writes the sentences and the conditions under them, so the wording is fixed before the run. A ratio is the higher figure over the lower, with the slower side named, and GPU time and wall time always stand together.

| reading | published |
|---|---|
| a headline names a side | both ratios, both sides' figures, and beside any ratio that missed its bar, that it did |
| READ, no headline | "no side is named", what each measure reads, and both sides' figures. No ratio |
| WALL_ONLY | both sides' wall time and why the GPU time is missing. No side and no ratio |
| QUALITY_DIFFERS | both sides' figures. No side and no ratio |
| STATES_DIFFER | each draw's own figures. No average, side or ratio |
| NOT_READ | the README's row stays, and says that the attempt of that date gave no valid reading, and why |

Every READ result replaces the README's first results row, and the 1.95x row of 2026-10-08 moves to the dated history. If e4b is slower, that comes first on the results page and in the row.

## Running it

- **Launch commit:** this amendment's merge. **Run ids:** `tc1-5090-pos85`, then `-r1`, `-r2` and `-r3` for boxes that do not start, a host refused by the checks before install included. Offers that list a lower power limit are left out before renting.
- **One box starts at most.** If it is not read, another attempt needs its own amendment. A box whose gate fails ends rc 0.
- **Exit codes:** pins 78, proofs and install 9, host floors 18, dataset 29.
- **Time and spending limits** for all four ids are in `pos85_manifest_template.json`.
- Once the row is read, its tests assert these pins at the frozen commit.

**Not tested:** either framework on a card at this torch, Unsloth's launch counts, and its trainer with this kit's hooks. **Tried on a CPU:** the four installs by commit, in a throwaway Linux container on torch 2.14.1 without CUDA. pip found no conflict, every installed file was its commit's, and both libraries imported. Unsloth's own trainer then ran 12 steps on a tiny random model with this kit's arm file. On a CPU it uses another trainer class, which pads its batches, and another optimizer. So that shows only that the rows arrive in our order, that the loss is weighted by the update's tokens, that none of our callbacks is there, and that the receipt is complete. `tests/test_tc1_trainer_arm.py` runs both loops on a tiny model on a CPU, with a stand-in for Unsloth's trainer. `tests/test_tc1_pos85.py` uses amendment 80's receipts with the new fields written in.
