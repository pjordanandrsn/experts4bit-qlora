# BPH, Amendment 6 (2026-12-18, before any measurement): the CPU floor is the best of three calls at 26.00; the host RAM floor is 56 GiB; the box spec

Dated amendment to `bench/bph/BPH-PREREG.md`, after Amendments 1 to 5, pushed alone on `registration/bph` before the kit
change it describes and before the next box. No BPH measurement has run, so nothing here is fitted to data. Nothing else
moves: the question, the arms, the order, the bars, the predictions, the licences, the busy share and its thresholds, the
caps and the worst cases.

## What happened

`bph-5090-r3` rented a host of the design's reference CPU class, the class BPF's 1.29 prediction was drawn from. The
launcher's probe read `cpu_loop_mops` 32.64 in that same rental, and 35.68 on an earlier rental of the same host. The
box's single call to the same function read 28.11, so the runner refused at rc 33 before any install. A single box-side
reading at 30.00 therefore refuses the very class the question needs: one call of a one-second loop varies by more than
the margin the floor left.

Separately, the runner reads host RAM from `/proc/meminfo`'s `MemTotal`, which the kernel reports below the installed
size. A common 64 GB host reports about 62 GiB, so `MIN_RAM_GB=64` refused hosts the run fits on with room to spare.

## A6.1 The CPU floor: the best of three calls, at 26.00

- The runner calls `bench/common/host_facts.py`'s `cpu_loop_mops()` (the launcher probe's own function) **three times**
  and takes the largest. Each call is already the best of three loops, so the floor reads the best of nine.
- **The floor is 26.00** at Python 3.11 (it was 30.00). It refuses with rc 33, before any install, on another Python
  minor or below 26.00, as before.
- 26.00 is still 12 % above 23.21, the probe value of the host on which BPF read NO_GAIN, and above every host BPF's
  design called likely host-bound.
- **Superseded:** every earlier reference to the floor at 30.00 (the registration's "The host", and Amendments 2 to 5)
  now reads 26.00, best of three calls. Amendment 2's A2.2 (an rc 33 moves to the next box) is unchanged.

## A6.2 The host RAM floor: 56 GiB

- **The floor is 56 GiB** of `MemTotal` (it was 64), refusing with rc 16 before any install as before.
- **Why 56 is enough.** The run holds 48 x 339,738,624 B = 16.3 GB of pinned 4-bit experts: the loader moves each
  layer's experts to pinned host memory as soon as that layer is built (`experts4bit_qlora/loader.py` 1281-1285 and
  1883-1886). Everything else loads layer by layer: with offload on CUDA, each layer's expert rows are staged and fused
  in host memory, one layer at a time, before that layer's stacks go to the device (1563-1570). 56 GiB is more than
  three times the pinned experts.
- **New REPORTING:** the box records its process peak resident set (`VmHWM` from `/proc/self/status`, else
  `resource.getrusage`'s `ru_maxrss`) in `speed.json` and `probe.json` and prints it to the summary. A memory failure
  reads as before: VOID, or the launcher's HARNESS_ERROR when no verdict is written.

## A6.3 The box

- **One RTX 5090** at compute capability 12.0, meeting the floors above, the 120 GB disk floor and the hourly cap, from
  any host class the launcher offers. The box's own CPU floor is what admits a host.
- **The run stages no credentials.** The model is not gated, so the manifest's command sets `HF_TOKEN_FILE=/dev/null`.
  TC1's driver then stages no token (it stages one only when that file is non-empty) and passes
  `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`. What the driver stages is the kit's files and the data slice; nothing secret.

## A6.4 Run ids

`bph-5090-r3` was refused before any install (rc 33): it did not start, and it is no strike. The next box is
`bph-5090-r4`.
