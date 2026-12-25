### Second gradients: an error instead of a wrong number

`backward(create_graph=True)` and `torch.autograd.grad(..., create_graph=True)` gave wrong second gradients without an error through five
hand-written backwards (#2392): hybrid training's frozen projection, the fused RMSNorm, the fused rotary embedding, the fused dense MLP
adapters and the skipped down projection. The reentrant checkpoint, the default under `enable_fast_train`, did the same; there it is
PyTorch's own behaviour. Each now raises an error that names the way that works. The checkpoint always refuses `create_graph=True`; the
five refuse where a part may be missing, which can include a right case when gradients of only some inputs were asked for.

For a model under `enable_fast_train` that way is `disable_fast_train(model)`, with eager attention and, if layers are checkpointed,
`use_reentrant=False`. Switching off one part is not enough. First gradients and ordinary training are unchanged.

Not covered: the expert adapters of layers kept by length (`keep_layers_under_gb`). They use the kernel's compact adapter form. With
grouped-nf4-gemm before 0.54.0 that form can give a wrong second gradient without an error (grouped-nf4-gemm #640); 0.54.0 corrects that
product. Neither is a guarantee for the second gradients of a whole model.
