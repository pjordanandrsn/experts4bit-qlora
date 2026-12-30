# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane DNM, Amendment 13, on the card: dnm_pad_card.py's turns with this plan's arms.

    dnm_keep_card.py turns-bytes2048 --out FOLDER         with dnm_keep_reduce.environment in the environment; turns-bytes4096 is its other one, and turns-2048 and turns-4096 take the times

The trainer installs its setting itself (E4B_TRAIN_KEEP_LAYERS_GB). Here only the choice of how many layers are kept follows the arm of the step."""
import hashlib
import sys
from pathlib import Path
from unittest import mock

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "wholeruns")]
import dnm_keep_reduce as red  # noqa: E402
import dnm_pad_card as C  # noqa: E402


def digest(model):
    """Every adapter's gradient as it lies in the memory, in one number."""
    h, n, without = hashlib.sha256(), 0, 0
    for name, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            h.update(name.encode())
            h.update(memoryview(p.grad.detach().cpu().contiguous().view(torch.uint8).numpy()))
            n, without = n + 1, without + (not bool(p.grad.any()))
    return {"sha256": h.hexdigest(), "adapters": n, "without": without}


class Turns(C.Turns):
    def __init__(self, name, out):
        super().__init__(name, out)
        self.chosen, self.bytes = [], None

    def close(self):
        ended = self.then is not None
        super().close()
        if ended:
            self.steps[-1].update(kept=self.chosen, gradients=self.bytes, reserved=torch.cuda.max_memory_reserved())
        self.chosen, self.bytes = [], None

    def around(self, T):
        stack = super().around(T)
        keep, clip = T._keep_layers, torch.nn.utils.clip_grad_norm_

        def kept(model, gb):
            by = {arm: keep(model, limit).choose for arm, limit in red.GB.items()}          # each call takes the one before it out, and the last one has the highest limit
            now = model._e4b_kept_layers

            def choose(*what):
                self.chosen.append(by[self.arm](*what) if self.arm in by else 0)
                return self.chosen[-1]
            now.choose = choose
            return now

        def clipped(*a, **k):
            if self.plan[self.n - 1]["phase"] == "bytes":
                self.bytes = digest(self.model)
            return clip(*a, **k)
        stack.enter_context(mock.patch.object(T, "_keep_layers", kept))
        stack.enter_context(mock.patch.object(torch.nn.utils, "clip_grad_norm_", clipped))
        return stack


def main(argv=None):
    with mock.patch.object(C, "red", red.own), mock.patch.object(C, "Turns", Turns):
        return C.main(argv)


if __name__ == "__main__":
    sys.exit(main())
