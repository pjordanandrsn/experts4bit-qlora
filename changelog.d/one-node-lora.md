### Attention adapters in one autograd node a projection (`E4B_ONE_NODE_LORA=1`, off by default)

With fused q/k/v, each attention runs two adapters in training: q, k and v together, and the output projection. The switch computes each in one
autograd node (`engines/one_node_lora.py`). The matrix products are the same. The three A matrices lie in one block of memory, so a forward doesn't
have to join them, and new gradients are added to those already there in one call. From a step's second micro-batch on, a layer pass runs 7 operations
fewer, and fewer autograd nodes.

Outputs and gradients are byte-equal to today's on a CPU, with recomputed and with kept layers. Their last bits can differ at rank 1 with a single
position, and where the loss uses an adapter's weights a second time, as a penalty on them does. No card has run it: neither its speed nor a card's
bytes are known.

`create_graph=True` through these adapters is an error. `torch.func`, forward-mode gradients and `torch.compile(fullgraph=True)` do not work through
them. Autocast, and attention whose q/k/v are not fused, run as before. `disable_fast_train(model)` takes it off.

Switching it on or off gives the q, k and v A matrices new memory once. Make whatever holds a parameter's own memory (a state dict, a flat buffer) after
that.

The memory estimate does not change. A kept layer holds a little less than its price with the switch on.
