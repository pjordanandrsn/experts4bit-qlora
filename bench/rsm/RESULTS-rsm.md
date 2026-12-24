# RSM: a killed training run, resumed on CUDA, ended bit for bit like the whole one

**Verdict: RESUMES.** Registered before any data in [`RSM-PREREG.md`](RSM-PREREG.md), for pull request #2334 (`SAVE_EVERY=N`, `RESUME_FROM=<path>` in
`python -m experts4bit_qlora.train`). One box, `rsm-5090-1`: one RTX 5090, OLMoE-1B-7B, 24 steps, one seed.

## Reading

| path | two whole runs | killed, then resumed | read |
|---|---|---|---|
| reference | W1 and W2 end bit for bit alike | A2 (from step 4, inside the warmup and inside a pass) and B2 (from step 16, killed while it wrote a snapshot) end like them | IDENTICAL |
| fused, `E4B_TRAIN_DETERMINISTIC=1` | D1 and D2 end bit for bit alike | E2 (from step 12, inside the second pass) ends like them | IDENTICAL |

"Alike" covers the trained tensors, the optimizer, the schedule, the CPU and CUDA random states, the counters and the running loss after step 24.

- **State and rows.** Each resumed process held exactly what the killed one had saved, rebuilt the same frozen base to the byte, and was then fed the same batches.
- **The refusal.** With another learning rate the run stopped before the model loaded, named `LR` and nothing else, and left every file as it was.
- **The control was seen.** The same resume with its place in the data set back to the start ended 0.739 of a whole run's own change away.
- **A snapshot** took 0.6 s (median) and 487 MB, with no rise of the peak GPU memory. Reported only: no bar was set.

Every process ended as registered: the three killed ones by SIGKILL, the refused one with exit code 1, the other eight with 0. The run cost $0.59 of its $1.50.
A launch before this one was refused before any box existed; it cost nothing and read nothing.

## What it licenses

As registered: a resumed run on CUDA continues from the same state and rows and ends as close to the whole run as a second whole run did,
and on both paths above that was bit for bit. **This model, card, software and length only.** That the reference path repeated itself exactly
here does not make it deterministic elsewhere; where two whole runs differ, expect a resumed one to differ too.

Not covered: experts offloaded to host memory, `LAYER_MAJOR`, another card after the kill, several cards, a changed driver, a full disk.
No claim row: this is a correctness check, with no speed or quality in it.

## Package code

The box installed package tree `c161040fff18edcb67432476d5b610216771c160`: `main` with the expert-adapter change (#2322) and this pull request. Receipts: [`receipts/`](receipts/README.md).
