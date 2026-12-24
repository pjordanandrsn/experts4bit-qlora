### A benchmark of e4b and Unsloth, each at the head of its main branch, is drafted with its kit

`bench/tc1/DRAFT-amendment-85.md` asks how the main branches of 24 December 2026 compare in GPU time and wall time per training step on one RTX 5090, with Unsloth in its own trainer, e4b in a plain loop around its fast path, and each side's adapters at its own default precision. Both sides are pinned by commit. One rule judges both and can name either or neither. Nothing is registered and nothing has run on a card. The package is untouched.
