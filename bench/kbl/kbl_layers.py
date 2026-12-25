#!/usr/bin/env python3
# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""How many layers each arm of lane KBL keeps at each length, from the package's own formula on a CPU: the table that KBL-PREREG.md registers and
kbl_reduce.py scores by (kbl_layers.json). Arm K ran on the lane's first box only; its rows need no switch in the package and are kept for its receipts.

    python kbl_layers.py CONFIG_FOLDER > kbl_layers.json          with the pinned package installed

The box runs it again after the install and refuses a package that gives another table."""
import json
import os
import sys
import types
from dataclasses import replace

import kbl_reduce as red

CARD, TORCH_RELEASE = (12, 0), red.TORCH.split("+")[0]     # an RTX 5090's compute capability
UP_TO = 1766                                               # beyond this the loss runs in chunks and the table is no longer one line; the text ends at 1,510


def table(config, *, up_to=UP_TO, rows=2, r=16, alpha=16, optimizer="adamw_8bit", card=CARD):
    os.environ["NF4_QLORA_COMPACT_DELTA"] = "1"            # as in both arms; it is part of the price
    import kbl_hook
    from experts4bit_qlora import describe_moe, recipe
    topology = describe_moe(config)
    setup = replace(kbl_hook.lora_setup(types.SimpleNamespace(r=r, alpha=alpha)), keep_layers_under_gb=red.LIMIT_GB, output_kept=False)
    on = dict(compute_capability=card, torch_version=TORCH_RELEASE) if card else {}
    foot = recipe.estimate_qlora_footprint(topology, setup, tokens_per_microbatch=1, optimizer=optimizer, **on)
    held, how, out = recipe.held_bytes(foot), recipe._card(card, TORCH_RELEASE) if card else None, {"up_to": up_to}
    gradients = next(i.bytes for i in foot.items if i.name == "adapter gradients")
    for arm in ("K", "F"):
        out[arm] = {}
        for when, new in (("first", gradients if arm == "F" else 0), ("later", 0)):       # F's first micro-batch of a step makes the gradients
            n = {p: recipe.kept_layers(topology, setup, p, held, card=how, width=p // rows, new_gradients=new)[0] for p in range(rows, up_to + 1, rows)}
            if any(n[p] < n[p + rows] for p in range(rows, up_to - rows + 1, rows)):
                raise SystemExit(f"arm {arm}: a longer micro-batch keeps more layers than a shorter one; this table cannot say that")
            out[arm][when] = [max((p for p in n if n[p] >= k), default=0) for k in range(1, topology.n_layers + 1)]
    return out


if __name__ == "__main__":
    print(json.dumps(table(sys.argv[1])))
