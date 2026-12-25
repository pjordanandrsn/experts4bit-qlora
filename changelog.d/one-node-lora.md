### Attention adapters in one autograd node a projection (`E4B_ONE_NODE_LORA=1`, off by default)

With fused q/k/v, each attention runs two adapters in training: q, k and v together, and the output projection. The switch computes each in one
autograd node (`engines/one_node_lora.py`). The matrix products are the same. The three A matrices lie in one block of memory, so no forward joins
them, and new gradients are added to those already there in one call. A layer pass then runs 7 operations fewer, and fewer autograd nodes.

Outputs and gradients are byte-equal to today's on a CPU, with recomputed and with kept layers. No card has run it: neither its speed nor a
card's bytes are known. `create_graph=True` through these adapters is an error. Autocast, and attention whose q/k/v are not fused, run as before.
`disable_fast_train(model)` takes it off.

The memory estimate does not change. A kept layer holds a little less than its price with the switch on.
