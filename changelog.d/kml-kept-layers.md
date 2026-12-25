### KML: a plan and a kit to price kept layers on a 32 GB card

- `bench/kml/` times two ways to keep a layer's forward for the backward on one RTX 5090: the MoE half (`E4B_MOE_KEEP_LAYERS`) and the whole layer, each at two
  memory budgets, against today's defaults. Its plan is `KML-PREREG.md`. Nothing has been measured.
- Before anything is timed, each arm's gradients are held against those of the arm that keeps nothing (`bench/kml/kml_grad_gate.py`).
- No package change and no default moves.
