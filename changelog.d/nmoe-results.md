### NMOE results: cut to 128 experts, the Nested-MoE release loses too much on SQL and API calls (DROP_TRAILS, bench only)

In NF4, Qwen3.6-35B-A3B answers 568 of 800 SQL and 555 of 800 API items; the release cut to 128 of 256 experts answers 232 and 453, and
a frozen cut of the same size 557 and 538. No fault of ours was found, one is not excluded, and the release's authors claim nothing for
these tasks. See `bench/nmoe/RESULTS-nmoe.md`.
