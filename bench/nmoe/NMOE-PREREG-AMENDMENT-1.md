# NMOE, Amendment 1 (2026-12-23): the package pin moves to main after #2321

A sibling of `NMOE-PREREG.md`, which is not edited. Written before any box started and before any measurement. No bar,
arm, item, price or limit moves.

**What changes.** The package the box installs. The registration took SAPI's pins, which are the package at
`99e470bf`. #2321 has changed the package on `main` since. The new pins:

- `main`: `398b62bed9b8f26dc00672b09e94c5ce977a6ba4` (recorded, as before; the package on it is what is pinned)
- package tree: `95f35d24363353ac4e74d829f3c0d3f00df58cfd`
- SHA-256 over the package's Python files:
  `8b0da24d2bad3b3eaa59a31ea79f9dea1569ae5e73ca63648e841c056af1a462`

`bench/nmoe/nmoe_reduce.py` holds the tree and the digest as its own values and no longer reads them from SAPI, whose
finished receipts keep the old ones. The kernel, the library versions, both checkpoints, both kept lists and the items
stay as registered.

**Why the reading stands.** NMOE runs the trainer only as far as its first evaluation and takes every reading there.
Four package files differ from the registered ones:

- `train.py` is on that path. The code of `main()` is the same up to and including the first evaluation (43
  statements, compared as syntax trees), and nothing used up to there, directly or through a helper in the file, has
  changed. What #2321 changes serves the training loop and saving: the data stream, its batching and `save_adapter`.
- `trained_extra.py` is new. `train.py` imports it and calls it only when it saves an adapter, which NMOE never
  reaches.
- `infer.py` and `serve.py` are not called by the run.

**Checked on CPU** (transformers 5.18.0, tiny random checkpoints that are the same bytes on both sides, the registered
package against the new one). The kit's whole run, with the test suite's stand-in kernels, gives equal rows in all ten
passes. The logits of the original and the nested checkpoint after the 4-bit load are bit-identical. This says nothing
about speed or memory on a card, and the real kernel is not part of it; that kernel's pin has not moved.
