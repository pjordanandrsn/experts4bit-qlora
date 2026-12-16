# HTG, Amendment 1 (2026-12-16, before any run): placement B, the box's pins and the harness

A sibling of `HTG-PREREG.md`, which is not edited. Written before any Level 2 process has run. It fixes what the registration left
to an amendment and states the choices the harness makes where the registration's text allows two readings. No bar moves.

## Placement B

`bench/htg/placement_b.json`, sha256 `c2209d1377ac4b9054910e8e7377bd93c2a7eeb5e087a636eb288487f2fcdc9c`, serialized as
`engines/placement.py`'s `save_manifest` writes a manifest. Split by expert index in every one of the 48 layers: experts 0 to 63
in VRAM, 64 to 95 in DRAM, 96 to 127 on NVMe. It is a disclosed split for exercising three buses, not a tuned one. The reducer
VOIDs a placement B process whose manifest hash is not this one, and the box's tripwire refuses the file before any process runs.

## The box

- One RTX 5090 through `bench/tc1/tc1_drive.sh` with `TC1_RUNNER=htg_run.sh`, as SV1 ran.
- experts4bit-qlora at the launch commit (`E4B_SHA`, a commit of `main` that holds the lane's change and this harness).
- grouped-nf4-gemm at `30adb1bfa76f95f9ce4a4c29734b8f36de907eca`, the commit e4b's CI pins. The registration's
  `f0f78573` is the commit its kernel line citations were read from; no kernel behaviour the lane measures differs by design.
- transformers 5.18.0 and bitsandbytes 0.50.2 (SV1's pins). Model `Qwen/Qwen3-30B-A3B` at revision
  `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` (SV1's pin), bf16 compute, NF4 arena baked on the box by `bake_nf4`.
- The box's tripwire refuses (exit 9, before the model is fetched) when the installed commits are not the pins, when
  `hybrid_train` lacks the lane's change, or when the native CPU kernels are missing, since placement B's DRAM bus needs them.

## Where the registration allows two readings

- **P3's ratio** is the largest of `||gT_j - gR_i|| / ||gR_i||` over BOTH of arm T's evaluations and all three of arm R's. The
  registration names arm R's three; taking arm T's two as well can only raise the ratio.
- **The upstream gradient** of M2 is drawn on the CPU with a seeded generator (1691) and cast to the output's dtype. **`B`** is
  drawn in place on the device after `torch.manual_seed(1690)`, as the registration words it; each standalone receipt records a
  hash of the unscaled draw, and the reducer VOIDs a cell whose two arms did not hold the same one.
- **The capture** replaces the measured module's `forward` with a wrapper that saves its three inputs and calls the original. The
  registration says "forward pre-hook"; the wrapper sees the same inputs and does not depend on how the model calls the module.
- **M3's entry level** is `torch.cuda.memory_allocated()` read after `reset_peak_memory_stats()`, with the input leaf already
  allocated. The median is over the 20 kept calls.
- **Each process is bounded at 40 minutes.** A process that does not finish leaves no receipt, and the reducer VOIDs the run.
- **A failed placement does not stop the other.** If placement B's capture or a standalone process fails, placement A and M4 still
  run; the missing receipts VOID the run in the reducer, and the summary says which process failed.

## Cost

Screen: one RTX 5090 at no more than 1.00 USD/h with storage, download at no more than 0.02 USD/GB. Worst case 2.5 h x 1.00 +
80 GB x 0.02 = 4.10 USD, under the 5 USD of the owner line on #2191. One started box; a box that refuses before the model fetch is
not re-bought without a new line on the issue.
