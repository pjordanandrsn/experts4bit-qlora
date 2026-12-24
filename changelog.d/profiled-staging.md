### Stage profiled NF4 rows in bounded contiguous ranges

An explicit context packs a selected offloaded stack into a fixed physical order. It retains the original logical checkpoint order and checks the additional pinned-memory budget, counting each tensor at the power of two PyTorch pins. The optional physical order requires grouped-nf4-gemm 0.53.0 or later.
