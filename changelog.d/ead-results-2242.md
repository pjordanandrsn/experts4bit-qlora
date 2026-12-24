### EAD results: training no expert adapter at all is only 0.010 nats worse, so expert-adapter designs cannot be compared on this loss (CANNOT_TELL, bench only, #2242)

On Qwen3.6-35B-A3B, 50 steps on Alpaca at rank 2, the attention adapters alone (430,080 parameters, at their own best step size) came
within 0.010 nats of one adapter per expert (115,773,440), standard error 0.0023, one replicate. The registered test needed a clearly larger
gap before comparing designs, so it says nothing about a shared adapter or LoRA-FA. Both stay opt-in. See `bench/ead/RESULTS-ead.md`.
