### NMOE: whether a 128-expert Nested-MoE export answers like the original Qwen3.6-35B-A3B (bench only)

A base-model check of the released checkpoint cut to 128 of 256 experts per layer, in NF4, on SAPI's SQL and API items, with a
frozen cut of the same size as the control. The loader takes such a cut unchanged.
