### The training loss as one autograd node, in less than half the memory, on by default (`E4B_ONE_NODE_LOSS=0`: off)

**A changed default.** `enable_fast_train` now gives a supported model Hugging Face's causal-LM loss as one autograd node. The stock loss holds 12 bytes for every logit at its peak, the dearest moment of a step with long rows. The node saves the bf16 logits and does the fp32 work 128 positions at a time: 5.2 bytes a logit at 1,510 positions, counted on a CPU. Loss and gradients are byte-equal to the stock loss's on a CPU, for all twelve model classes of the chunked loss's table. No registered run has read it on a card yet: neither the memory, nor the time, nor whether a card's gradients keep their bytes.

- **Way back:** `E4B_ONE_NODE_LOSS=0`, or `disable_one_node_loss(model)`. `disable_fast_train` takes it off too.
- **Now an error, where the stock loss allowed it:** a second gradient through the loss (`create_graph=True`), and logits changed in place between the loss and its backward.
- **Unchanged:** the chunked loss keeps the forwards it takes by default, those with 1 GiB of fp32 logits or more. Evaluation is the stock one. The memory estimate and `keep_layers_under_gb` still price the stock loss: the same layers are kept, and more of the card stays free than they say. The command-line trainer with `FAST_TRAIN=0` and the hybrid path keep the stock loss.
- **A model it does not know** keeps the stock loss, without a warning unless the switch was set to 1. `engines.one_node_loss.ONE_NODE_LOSS_STATS` counts the training forwards that took it and holds each refusal's reason.
- `enable_chunked_lm_loss` can be called before the node or after it.
