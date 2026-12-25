### Layers kept by length: 16 to 18 % less time a step, and the goal missed

- On Qwen3-30B-A3B and one RTX 5090, `keep_layers_under_gb` at 24.0 GB read 0.820 to 0.835 of the defaults' step, with 23.79 GB allocated and the same gradients, byte for byte. That arm also had `NF4_QLORA_COMPACT_DELTA=1` for the whole run, set by hand; the setting now turns it on itself.
- The goal of 1.975 s a step in both draws was missed by a first box, which ran a form of the setting that never was on `main` and is not cited. The second box read 1.9765 and 1.9975 s and
  did not ask for the goal again ([#2387](https://github.com/pjordanandrsn/experts4bit-qlora/issues/2387)).
- **No setting for a 24 GB card:** 25.26 GB were reserved. No package change and no default moves. The page is `bench/kbl/RESULTS-kbl.md`.
