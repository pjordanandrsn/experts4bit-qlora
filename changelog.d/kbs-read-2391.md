### KBS read (#2391): the release's code under 1,925 ms a step on two more RTX 5090 machines

- With `keep_layers_under_gb=24.0` the release's code read 1,761 and 1,822 ms a step on a machine of the registered class, and 1,153 and 1,142 ms on one with a faster processor. Allocated: 23.79 GB. The gradients of step 43, the one that was checked, are the same bytes as without the setting.
- The second machine is there by amendment 2, written after the first box had run. By the registered plan alone, which asks for two machines of the class, the requirement is not established.
- **No setting for a 24 GB card:** 25.3 GB were reserved. The page is `bench/kbs/RESULTS-kbs.md`.
