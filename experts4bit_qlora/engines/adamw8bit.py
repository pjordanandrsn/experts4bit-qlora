"""bitsandbytes' 8-bit AdamW with one wait for the card a step, in place of one after every tensor.

``bitsandbytes.optim.AdamW8bit`` updates tensor by tensor and calls ``torch.cuda.synchronize()`` after each. A mixture-of-experts QLoRA has
hundreds of small adapter tensors, so the card stands still while Python prepares the next one. :class:`AdamW8bit` here makes the same kernel
calls with the same arguments in the same order, and waits once at the end::

    from experts4bit_qlora.engines.adamw8bit import AdamW8bit
    optimizer = AdamW8bit(parameters, lr=2e-4, weight_decay=0.001)      # bitsandbytes' own arguments, state and state_dict

``optimizer.one_wait = False`` gives bitsandbytes' own step again; it is read at every step. Not measured on a card yet.

Everything unusual goes bitsandbytes' own way, tensor by tensor: 32-bit state (under ``min_8bit_size`` elements), a gradient with gaps, sparse or
negated lazily, a tensor subclass such as ``DTensor``, a setting that is no plain number, a missing or misplaced state, any device but cuda and
cpu. ``optimizer.updates`` counts both ways. A paged optimizer takes bitsandbytes' own step, whose waits it needs. The state and its checkpoints
are bitsandbytes' own.

Two things to know. The gradients must be complete on the stream ``step()`` runs on: with a wait after every tensor, a write still under way on
another stream was hidden more often. And a fault on the card shows later: bitsandbytes' library looks at the card's last error after each
launch and may end the process there, without a traceback; with one wait that can be some tensors after the one at fault.
"""
from __future__ import annotations

import functools
import inspect
import sys

import torch
from bitsandbytes import optim
from bitsandbytes.optim.optimizer import Optimizer8bit

#: bitsandbytes' own implementations of the 8-bit update, by device: what its dispatcher ends at.
_KERNELS = {"cuda": ("bitsandbytes.backends.cuda.ops", "_optimizer_update_8bit_blockwise_impl"),
            "cpu": ("bitsandbytes.backends.cpu.ops", "_optimizer_update_8bit_blockwise_cpu")}
_TAKES = ("optimizer_name", "g", "p", "state1", "state2", "beta1", "beta2", "beta3", "alpha", "eps", "step", "lr", "qmap1", "qmap2", "absmax1",
          "absmax2", "weight_decay", "gnorm_scale", "skip_zeros")
_STATE = ("state1", "state2", "qmap1", "qmap2", "absmax1", "absmax2")
_PLAIN = {torch.Tensor, torch.nn.Parameter}


def _kernel(device_type: str):
    """The implementation for a device, or None where this bitsandbytes has none that takes what is expected."""
    module, name = _KERNELS.get(device_type, ("", ""))
    found = getattr(sys.modules.get(module), name, None)
    return found if found is not None and tuple(inspect.signature(found).parameters) == _TAKES else None


def _wait(devices) -> None:
    for device in devices:
        if device.type in ("cuda", "xpu"):
            getattr(torch, device.type).synchronize(device)


class AdamW8bit(optim.AdamW8bit):
    """``bitsandbytes.optim.AdamW8bit`` with one wait a step; see the module."""

    #: Off, the step is bitsandbytes' own. Read at every step, so it can change between two.
    one_wait = True

    @functools.wraps(optim.AdamW8bit.__init__)
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        #: Tensors updated with :attr:`one_wait` on: by a direct call, and by bitsandbytes' own ``update_step``. Flat while it is off.
        self.updates = {"direct": 0, "bitsandbytes": 0}

    @torch.no_grad()
    def step(self, closure=None):
        if self.is_paged or not self.one_wait:
            return Optimizer8bit.step(self, closure)
        loss = None if closure is None else torch.enable_grad()(closure)()
        if not self.initialized:
            for prepare in (self.check_overrides, self.to_gpu):               # what bitsandbytes does before its first update
                prepare()
            self.initialized = True
        kernels = {}                                                          # of the devices the step has come to
        try:
            for at, group in enumerate(self.param_groups):
                self._update(at, group, kernels)
        finally:
            _wait(kernels)
        return loss

    def _numbers(self, config):
        """The settings as the kernel takes them, or None where one is no plain number and bitsandbytes' own call has to read it."""
        betas = config["betas"]
        first = (betas[0], betas[1], betas[2] if len(betas) >= 3 else 0.0, config.get("alpha", 0.0), config["eps"])
        plain = all(type(x) in (float, int) for x in (*first, config["lr"], config["weight_decay"]))
        return (first, config["lr"], config["weight_decay"], config["skip_zeros"]) if plain else None

    def _update(self, at, group, kernels):
        """One group's tensors in their order. The settings are read once, unless some parameter has its own."""
        own_settings, numbers = bool(self.mng.index2config or self.mng.pid2config), ()
        for k, p in enumerate(group["params"]):
            grad = p.grad
            if grad is None:
                continue
            state, device = self.state[p], p.device
            if not state:
                self.init_state(group, p, at, k)
            if own_settings or numbers == ():
                numbers = self._numbers(self.get_config(at, k, group))
            if device not in kernels:
                kernels[device] = _kernel(device.type)
            kernel, held = kernels[device], [grad, p, *map(state.get, _STATE)]
            if (kernel is None or numbers is None or not _PLAIN.issuperset(map(type, held)) or type(state.get("step")) is not int
                    or grad.is_neg() or not (grad.is_contiguous() and p.is_contiguous()) or any(t.device != device for t in held)):
                self.updates["bitsandbytes"] += 1
                self.update_step(group, p, at, k)
                if device.type not in _KERNELS:
                    _wait([device])                                           # nothing is known here about doing without it
                continue
            self.updates["direct"] += 1
            state["step"] += 1
            betas_and_eps, lr, decay, skip_zeros = numbers
            kernel(self.optimizer_name, *held[:4], *betas_and_eps, state["step"], lr, *held[4:], decay, 1.0, skip_zeros)
