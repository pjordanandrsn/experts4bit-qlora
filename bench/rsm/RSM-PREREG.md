# RSM: does a killed training run that resumes on CUDA end where an uninterrupted one does?

Registered before any data, for pull request #2334: `SAVE_EVERY=N` and `RESUME_FROM=<path>` in `python -m experts4bit_qlora.train`.
On a CPU a resumed run ends bit for bit like the whole one. On CUDA it was never run. The docstring says a resumed run is there "as
close as two runs of the same command are"; this lane tests that sentence on one card, once. It is a correctness check: it
measures no speed and no quality, and changes no default.

## What runs

One box with one NVIDIA card of 24 to 32 GB. Kit: `rsm_run.sh` (order, exit codes), `rsm_box.py` (each process), `rsm_reduce.py` (every
constant below, and the verdict). Every arm is the trainer's own `main()` in its own process; the kit only reads what it holds.

- Model `allenai/OLMoE-1B-7B-0924` at `6d84c48581ece794365f2b8e9cfb043c68ade9c5`, `config.json` sha256
  `3643aa880d2f1c9b418156269ae791c73e5612d6b6b6fde0724d927cf89b6335`. One value is changed in a local copy of that file:
  `attention_dropout` is 0.1, not 0. The trainer has no dropout of its own, and without any the random states would not matter.
- Rows: the first 160 of `tatsu-lab/alpaca` at `dce01c9b08f87459cf36a430d809084718273017` (parquet sha256
  `06391b656a06fd3fb9d213160ef2398796c3b7f3dc75ef1e3ced30d461517073`), encoded by the trainer; the held-out set is the next 8, not 64.
- Settings: `SEED=0 STEPS=24 GRAD_ACCUM=2 SAVE_EVERY=4 N_TRAIN=160 SEQ=192 TOKEN_BUDGET=1024 EVAL_EVERY=8 LR=2e-4 R=8 ALPHA=16 DO_GEN=0`.
  The warmup is 5 steps, so one snapshot lies inside it. With this tokenizer all 160 rows are kept and one pass is exactly 8 steps:
  steps 4 and 12 end 88 rows into a pass, steps 8 and 16 at the end of one.
- Software: torch 2.8.0+cu128, transformers 5.18.0, bitsandbytes 0.50.2, datasets 5.2.0, grouped-nf4-gemm
  `5216f9fb2b9ebf3d0d26c0e5ed2151172e7dad5d` (v0.52.0), and this repository at the launch commit, whose `train.py` is
  `ae82a3d01b783a960a908b3a0680a18418c6752f7fe49c687c2aaddc91a72937` and `resume.py` `ec9e2934df1221a6cc1d5f6edc802c6338cf43e549fc3dc6f699922d96dd216a`.
  Another file is another change, and voids the run.

| process | expert path | what it is |
|---|---|---|
| W1 | reference | the whole run |
| W2 | reference | the same command again: the noise |
| A1 | reference | the same, killed by SIGKILL in step 6 between its two micro-batches |
| REFUSE | reference | A1's command with `RESUME_FROM` and `LR=3e-4` |
| A2 | reference | A1's command with `RESUME_FROM`: goes on from step 4, inside the warmup and inside a pass |
| X | reference | the control: A1's snapshot of step 4, edited to say that no row was trained yet |
| B1 | reference | the same, killed halfway through writing the snapshot of step 20 |
| B2 | reference | B1's command with `RESUME_FROM`: goes on from step 16, at the end of a pass and after an evaluation, with the best adapter in the file (its loss is compared, its bytes are not) |
| D1 | fused | the whole run with `FAST_TRAIN=1 E4B_TRAIN_DETERMINISTIC=1 CUBLAS_WORKSPACE_CONFIG=:4096:8` |
| D2 | fused | the same command again |
| E1 | fused | the same, killed in step 14 between its two micro-batches |
| E2 | fused | E1's command with `RESUME_FROM`: goes on from step 12, inside the second pass |

The four fused runs start only if 15 minutes are left, and no process may use the last 7: they are for the reading. Without them their reading is UNTESTED and the verdict stands.

## What is read

**Exact, bit for bit, on both paths.** For A2, B2 and E2:

1. the trained tensors, the optimizer, the schedule, the CPU and CUDA random states, the step, the rows trained, the token
   budget, the token count, the running loss, the best loss and the first held-out loss: as the killed process held them when it
   saved, as the file holds them, and as the resumed process holds them when it asks for its first batch;
2. the frozen base after its reload and quantization, by every byte;
3. the batches after the resume: exactly the ones W1 (D1 for E2) was fed from that step on.

The two held-out losses are compared only here, never between runs: they steer nothing, and equal weights need not give equal
ones on CUDA. "Bit for bit alike" below means everything else in item 1 after step 24.

And REFUSE stops before the model loads, names the learning rate and nothing else, and leaves every file as it was.

**Close, on the reference path.** The distance of two runs is the L2 norm of the difference of their final adapters over the
norm of W1's own change since its first step. (Over the adapter itself it would mostly measure the random starting values.)
If W1 and W2 end bit for bit alike, so must A2 and B2. Otherwise, for A2 and for B2:

- the larger of its distances to W1 and to W2 is at most 1.5 × the distance of W1 and W2;
- the root mean square difference of its step losses from W1's and from W2's, over the steps after its resume, is at most
  3 × that of W1 and W2 over the same steps. In an earlier record of this model (`runs/results/postaudit/divergence_bf16_result.json`:
  bf16 experts, LR 1e-4, two equal runs and a third with the experts offloaded) the three pairs' distances at step 24 differed by a factor
  of 1.12, their losses by 1.85. By that record a healthy resume has roughly a 3 % chance of missing the loss bar.

The comparison counts only if it could have failed: W1 and W2 are at most 0.5 apart, and X is more than 1.5 × that far from both.
A noisier pair, or a control that is not seen, makes the reading UNTESTED. The bars are never widened.

**Identical, on the fused path in its deterministic mode.** If D1 and D2 end bit for bit alike, E2 must end like them. If they
do not, that reading is UNTESTED: this lane does not test the mode.

Reported only: seconds and bytes per snapshot, the rise of the peak memory while one is written, each process's peak and time.

## Verdict

| verdict | when | what follows |
|---|---|---|
| **RESUMES** | the exact checks hold on both paths, and the reference path is close or identical | #2334 may say that a resumed run on CUDA continues from the same state and rows and ends as close to the whole run as a second whole run did: this model, card, stack and length. "Bit for bit on CUDA" may be said only for a path that read IDENTICAL |
| **NOT_CLOSE** | the exact checks hold, a bar does not | the docstring's sentence goes; #2334 waits for the cause |
| **BROKEN** | an exact check or the refusal fails, in one resumed process or in all of them, or the whole runs are alike and a resumed one is not | #2334 does not merge as it is; the report names the field |
| **UNTESTED** | the exact checks hold, the comparison could not have failed | only the exact checks may be cited; "as close as two runs are" stays unproven on CUDA and the docstring says so |
| **VOID** | evidence is missing, malformed, repeated or of another run, a process did not end as registered, a snapshot could not be written, or two whole runs did not start alike | nothing is concluded. If a resumed process crashed, its log is reported as a possible defect |

A BROKEN fused path makes the lane BROKEN, unless the reference path is VOID: then nothing is concluded. A VOID or UNTESTED fused path leaves
the verdict to the reference path, and licenses nothing about the fused one. A repeat after VOID is a new run under this registration, and both are reported.

## Limits

One card, one model, one seed, 24 steps. Not covered: offload, `LAYER_MAJOR`, another card after the kill, several cards, a changed
driver, a full disk. At the end of a pass a lost row position would feed the same batches, so B2 tests it by the count alone. The
rehearsal in `tests/test_rsm_smoke.py` runs this kit on a CPU, where there is no CUDA random state and the fused kernel is stood
in for. Budget: one box for at most an hour, and at most $1.50 for this lane, a repeat included.

## Amendment 1 (2026-12-24, before any box and any data)

- **Why.** The expert-adapter design (#2322) reaches `main` before this change, and it adds `E4B_EXPERT_ADAPTER`. Its `scale` changes the
  arithmetic but no tensor's name or shape, so a snapshot was accepted under another scale. A review found it on a CPU; no run was affected.
- **What changes.** `resume.py` compares that variable too and refuses a difference before the model loads, and its docstring says that a
  frozen `A` is drawn again from `SEED`. Nothing else in the file moves. `resume.py` is now
  `f689e620a7c110e0dc9ada72f611dde0f30fc8650823541c09ea3163678060c1`, in place of the sha256 named under "What runs". `train.py` is unchanged.
- **What does not.** No process here sets the variable, and the box script refuses any `E4B_` variable it did not set, so every process
  computes what was registered. Processes, bars, verdicts, limits and budget stand.
