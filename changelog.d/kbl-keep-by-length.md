### KBL: a plan and a kit to time layers kept by length

- `bench/kbl/` times `keep_layers_under_gb` at 24.0 GB on one RTX 5090 against today's defaults, with the goal of 1.975 s a step. Its plan is `KBL-PREREG.md`.
- A first box missed that goal ([#2387](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2387)). It ran an earlier form of the setting that never was on `main`, so its numbers
  are not cited. `KBL-PREREG-AMENDMENT-2.md` plans a second box for the code on `main`. It asks for the gain and the memory, and does not ask for the goal again.
- Before anything is timed, each arm's gradients have to be the defaults' bytes, in a step where the arms keep different numbers of layers.
