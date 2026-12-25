### Overlap selected host rows with checkpoint recomputation

Profiled staging can copy the previous forward's rows while a later module recomputes. The actual router determines all reads. Missing rows transfer before the first projection and unused speculative buffers retire in stream order.
