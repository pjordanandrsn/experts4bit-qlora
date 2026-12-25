### Kept layers send fewer saved tensors through Python

A decoder layer kept by `keep_layers_under_gb` makes some of its saved tensors again in the backward. Until now every tensor the layer saved went through a Python hook in both directions for that. Now only the ones that are made again do (7 of 24 on Qwen3-MoE with fused q/k/v and copied keys and values), and the gate's activation is computed once in the backward instead of twice. The old way is still used where more than one operation holds such a tensor, as in the per-expert loop for very large blocks, under your own saved-tensor hooks, and with a PyTorch that lacks the private names this needs. On a CPU, loss and gradients are byte-equal and a layer holds no more than before. Not measured on a card yet.

Fixed: after a keyboard interrupt in the middle of a forward, a run that went on kept the same layers for every later micro-batch, whatever its length, and could go over the limit. Now the next forward chooses anew.
