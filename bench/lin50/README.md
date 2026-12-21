# LIN50 benchmark kit

[Issue #2316](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2316) · [Frozen protocol](LIN50-PREREG.md)

This kit compares two A draws at ranks 2 and 8 for fresh 50-step Qwen3.6-35B-A3B adapters.
The preparation phase covers CPU checks only. It creates no rental and makes no change to the package.
A real measurement needs separate approval.

## CPU rehearsal

Run from the root of this source checkout. The decision tests need only the Python standard library.

```sh
python -m unittest discover -s tests -p test_lin50.py -v
```

For the trainer rehearsal use the repository's CPU test environment with grouped-nf4-gemm available.
Both cases must run. A skip leaves the trainer rehearsal incomplete.

```sh
python -m pytest -q -rs tests/test_lin50.py tests/test_lin50_smoke.py
```

The first suite exercises synthetic twelve-arm readings, inclusive boundaries, paired uncertainty,
a failed child, disjoint prompt selection, receipt validation and the time and price guard.
Its printed verdicts belong to synthetic fixtures. The second suite runs both rank-2 draws for 50 steps
on a tiny Qwen model with synthetic rows. It uses LIN's CPU substitutes for CUDA and frozen expert GEMM,
a 192-token microbatch budget and no sample generation. It exercises the package trainer, validation,
best-adapter saving, reload and held-out scoring. The reducer rejects rehearsal receipts.
Neither suite estimates quality, VRAM or GPU throughput.

## Contract for a future approved measurement

The instrument is offline. A separate launcher handles provisioning, the budget, host exclusions,
registration, staging, a hard deadline, receipt retrieval and verified teardown. Never place an
output directory inside the checkout. Do not pass credentials in logs or in the environment of an arm.

1. Recheck main and the [registered pins](LIN50-PREREG.md#fixed-experiment). Record the launch SHA
   and verify the protected registration commit is its ancestor. Refuse a changed stack or main until
   the protocol's pre-data review is complete. Refresh the checkout's `origin/main` before going offline.
2. The launcher must enforce the one-creation cap, the 80 GB and $0.02/GB transfer limits and $8.60
   total ceiling including any fees. Before installation, call
   `bench.lin50.lin50_run.preinstall_guard(created, now, deadline, hourly_usd, transfer_usd)` with
   integer Unix times and worst-case charges. Abort on any exception. The deadline starts at creation.
   Preserve a 600-second reserve. There is no retry.
3. On the prepared host, use a clean checkout of the exact lane head as the e4b import root.
   Install the registered kernel from its pinned Git commit so the VCS metadata is present.
   Stage the pinned model snapshot and Alpaca cache once. Check the model files against that revision.
   Keep the model, data, adapter scratch and output outside source control. Use one visible H100 NVL.
4. From that checkout the offline entry point is `python -m bench.lin50.lin50_run` with
   `--head` (recorded full SHA), `--snapshot` (absolute local snapshot path), `--out` (new directory)
   and `--deadline` (absolute Unix seconds). The parent checks available time before each child.
   Each fresh child verifies provenance, records the selected adapter's digest, reloads it before testing
   and disposes of temporary weights. No model downloads, billing calls or remote cleanup happen here.
5. Fetch only regular files. Reject links before inspection. Keep the launcher record and hashes beside
   the launch record, logs, verdict and twelve JSON files under `receipts/`. Keep partial evidence on failure.
   Review logs before publishing. Verify the box is gone and reconcile spend even if the instrument failed.

## Reproduce the decision

From the source checkout, use the independently recorded SHA and the retrieved output directory.

```sh
python -m bench.lin50.lin50_reduce "$EVIDENCE" --head "$LAUNCH_SHA"
```

The reducer recomputes losses from individual examples and the checkpoint from validation alone.
`VOID` and `DIVERGED` return nonzero. `KEEP_NORMAL` is a complete negative or inconclusive reading.
`PROPOSE_R2` permits review of the narrowly scoped preset. The kit never applies a recommendation.
