### EAD: is a 16x smaller expert adapter as good, on held-out loss? (bench only, #2242)

A registered comparison on Qwen3.6-35B-A3B of one LoRA per expert, one LoRA per group of 16 experts and LoRA-FA, each at its
own best step size, with a control that trains no expert adapter. It reads loss, not skill, and changes no default.
