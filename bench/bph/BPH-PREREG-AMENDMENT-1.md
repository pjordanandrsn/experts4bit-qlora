# BPH, Amendment 1 (2026-12-18, before any run): the busy share's profiled presentation starts with no gradients

Dated amendment to `bench/bph/BPH-PREREG.md`, pushed alone on `registration/bph` before the kit and before any box. Found
while the kit was built; nothing has run. The predictions, the bars, the arms, the order, the box, the hosts, the ids
and the spend do not move.

## The change

"The busy share" registers, per arm: a reset, one untimed presentation at the snapshot, then one presentation under
`torch.profiler`. Both pass no optimizer, so neither calls `zero_grad`: the profiled presentation would add its
gradients onto the untimed one's, an accumulation no timed presentation does (each timed presentation starts with
`zero_grad(set_to_none=True)`).

So between the two, every adapter parameter's gradient is set to `None`, as `zero_grad(set_to_none=True)` would. The
profiled presentation then does the work a timed one does. The untimed presentation and everything else in the busy
share are as registered. It stays REPORTING only, and gates nothing.
