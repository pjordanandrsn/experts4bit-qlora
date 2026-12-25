"""bitsandbytes' 8-bit AdamW with one wait for the card a step, in place of one after every tensor.

``bitsandbytes.optim.AdamW8bit`` updates tensor by tensor and calls ``torch.cuda.synchronize()`` after each. A mixture-of-experts QLoRA has
hundreds of small adapter tensors, so the card stands still while Python prepares the next one. :class:`AdamW8bit` here makes the same kernel
calls with the same arguments in the same order, and waits once at the end::

    from experts4bit_qlora.engines.adamw8bit import AdamW8bit
    optimizer = AdamW8bit(parameters, lr=2e-4, weight_decay=0.001)      # bitsandbytes' own arguments, state and state_dict

``optimizer.one_wait = False`` gives bitsandbytes' own step again; it is read at every step. Not measured on a card yet.

What stays bitsandbytes' own: the state and its checkpoints, a parameter's overrides, tensors with 32-bit state (under ``min_8bit_size``
elements), and paged optimizers, whose waits are needed. The wait at the end also happens when a tensor raises, so an error of the card still
comes out of the step that caused it.
"""
from __future__ import annotations

import inspect
import sys

import torch
from bitsandbytes import functional as F
from bitsandbytes import optim
from bitsandbytes.optim.optimizer import Optimizer8bit

#: bitsandbytes' own implementations of the 8-bit update, by device: what its dispatcher ends at.
_KERNELS = {"cuda": ("bitsandbytes.backends.cuda.ops", "_optimizer_update_8bit_blockwise_impl"),
            "cpu": ("bitsandbytes.backends.cpu.ops", "_optimizer_update_8bit_blockwise_cpu")}
_TAKES = ("optimizer_name", "g", "p", "state1", "state2", "beta1", "beta2", "beta3", "alpha", "eps", "step", "lr", "qmap1", "qmap2", "absmax1",
          "absmax2", "weight_decay", "gnorm_scale", "skip_zeros")


def _kernel(device_type: str):
    """The implementation for a device, or None where this bitsandbytes has none that takes what is expected."""
    module, name = _KERNELS.get(device_type, ("", ""))
    found = getattr(sys.modules.get(module), name, None)
    return found if found is not None and tuple(inspect.signature(found).parameters) == _TAKES else None


def _wait(devices) -> None:
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


class AdamW8bit(optim.AdamW8bit):
    """``bitsandbytes.optim.AdamW8bit`` with one wait a step; see the module."""

    #: Off, the step is bitsandbytes' own. Read at every step, so it can change between two.
    one_wait = True

    def _numbers(self, config):
        """The settings as the kernel takes them, or None where one is no plain number and bitsandbytes' own call has to read it."""
        betas = config["betas"]
        first = (betas[0], betas[1], betas[2] if len(betas) >= 3 else 0.0, config.get("alpha", 0.0), config["eps"])
        plain = all(type(x) in (float, int) for x in (*first, config["lr"], config["weight_decay"]))
        return (first, config["lr"], config["weight_decay"], config["skip_zeros"]) if plain else None

    @torch.no_grad()
    def step(self, closure=None):
        if not self.one_wait or self.is_paged:
            return Optimizer8bit.step(self, closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if not self.initialized:
            self.check_overrides()
            self.to_gpu()
            self.initialized = True
        overrides = bool(self.mng.index2config or self.mng.pid2config)
        kernels, used = {}, set()
        try:
            for gindex, group in enumerate(self.param_groups):
                shared = None                                                 # one reading of the group's settings, where no parameter has its own
                for pindex, p in enumerate(group["params"]):
                    grad = p.grad
                    if grad is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        self.init_state(group, p, gindex, pindex)
                    if shared is None or overrides:
                        shared = (self._numbers(self.get_config(gindex, pindex, group)),)
                    numbers, device = shared[0], p.device
                    used.add(device)
                    if device not in kernels:
                        kernels[device] = _kernel(device.type)
                    kernel, first, second = kernels[device], state.get("state1"), state.get("state2")
                    if (kernel is None or numbers is None or first is None or second is None or first.dtype != torch.uint8 or type(state["step"]) is not int
                            or not p.is_contiguous() or not grad.is_contiguous()):
                        self.update_step(group, p, gindex, pindex)
                        continue
                    state["step"] += 1
                    map1, map2, max1, max2 = state["qmap1"], state["qmap2"], state["absmax1"], state["absmax2"]
                    if not (grad.device == first.device == second.device == map1.device == map2.device == max1.device == max2.device == device):
                        F.is_on_gpu([p, grad, first, second, map1, map2, max1, max2])       # raises, in bitsandbytes' words
                    betas_and_eps, lr, decay, skip_zeros = numbers
                    kernel(self.optimizer_name, grad, p, first, second, *betas_and_eps, state["step"], lr, map1, map2, max1, max2, decay, 1.0,
                           skip_zeros)
        finally:
            _wait(used)
        return loss
