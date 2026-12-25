### KBL: a plan and a kit to time layers kept by length

- `bench/kbl/` times `keep_layers_under_gb` at 24.0 GB on one RTX 5090 against today's defaults, with the goal of 1.975 s a step. Its plan is `KBL-PREREG.md`. Nothing has been
  measured.
- Before anything is timed, each arm's gradients have to be the defaults' bytes, in a step where the arms keep different numbers of layers.
