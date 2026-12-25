### Keep by length: the texts name what was measured, and the setting that ran beside it

- The module's description and the estimate's line said "not measured on a card". They now name the one reading there is: Qwen3-30B-A3B on an RTX 5090, a limit of 24.0 GB and a peak of 23.79 GB allocated.
- **Correction to `bench/kbl/RESULTS-kbl.md`:** the measured arm also had `NF4_QLORA_COMPACT_DELTA=1` for the whole run, which the plan says and the page did not. In that version `keep_layers_under_gb` turned the form on in the kept layers only; now, with bf16 expert adapters, it does so for the whole run. No number changes.
