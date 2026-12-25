# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Lane KBR: the kernels' two defaults together against neither, on the card, before a model is fetched. ``kbr_box.py card-tests`` puts this file beside the
kernels' own tests at the pinned commit, whose stacks and helpers it takes. Those tests hold each switch by itself, and the defaults on one small grouping.

The groupings are theirs and three of the size of a training micro-batch. Two of them name an expert twice. Every output and every gradient has to be the same
bytes, in whatever order the ways change between passes, and each way has to have run. ``as installed`` sets no switch at all, as this lane does."""
import random

import nf4_grouped as G
import pytest
import torch
from nf4_qlora import ONE_WRITE_STATS, fused_grouped_lora
from test_one_upload import GROUPINGS, STACKS, _bits, _fresh, _launches  # noqa: F401  (a fixture that every test here gets)

E, K, R = STACKS[0][0].shape[0], 128, 4
_rows = random.Random(2391)
LARGE = [([_rows.randint(1, 400) for _ in ids], ids) for ids in ([0, 1, 2, 3, 4, 5, 6, 7], [3, 1, 3, 6, 0], [7, 2])]
SERVED = [s for s in GROUPINGS if min(s[0]) > 0] + LARGE
RECIPE = {"NF4_QLORA_COMPACT_DELTA": "1", "NF4_QLORA_LORA_PATH": "padded", "NF4_QLORA_SINGLE_LADDER": "0"}
WAYS = {"off": ("0", "0"), "asked for": ("2", "1"), "as installed": (None, None)}


def all_ways(monkeypatch, device, order):
    stacks, seen, n = [[t.to(device) for t in s] for s in STACKS], [], len(SERVED)
    for way in order:
        for name, value in zip(("NF4_QLORA_ONE_WRITE", "GNF4_ONE_UPLOAD"), WAYS[way]):
            monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)
        _fresh()
        before = {**ONE_WRITE_STATS, "auto writes": ONE_WRITE_STATS["auto"], **G.ONE_UPLOAD_STATS}
        make, tape, bits = torch.Generator().manual_seed(9), [], []
        for sizes, ids in SERVED:
            a = torch.randn(sum(sizes), K, generator=make).to(torch.bfloat16).to(device).requires_grad_(True)
            for packed, absmax in stacks:
                A, B = (torch.randn(*s, generator=make).to(torch.bfloat16).to(device).requires_grad_(True) for s in ((E, R, K), (E, packed.shape[1], R)))
                tape.append((fused_grouped_lora(a, packed, absmax, sizes, ids, A, B), a, A, B))
        for y, a, A, B in reversed(tape):
            y.backward(torch.randn(y.shape, generator=make).to(y.dtype).to(device))
            bits += [_bits(t).cpu() for t in (y, a.grad, A.grad, B.grad)]
        after = {**ONE_WRITE_STATS, "auto writes": ONE_WRITE_STATS["auto"], **G.ONE_UPLOAD_STATS}
        seen.append((way, bits, {k: v - before[k] for k, v in after.items()}))
    for way, bits, ran in seen:
        assert len(bits) == len(seen[0][1]) == 8 * n and all(torch.equal(p, q) for p, q in zip(seen[0][1], bits)), f"{way}: other bytes than {seen[0][0]}"
        by_default = 2 * n if way == "as installed" else 0
        want = dict.fromkeys(ran, 0) if way == "off" else {"1": 0, "2": 2 * n, "auto writes": by_default, "built": n, "found": n, "not_served": 0, "backward": 2 * n, "auto": by_default}
        assert ran == want, (way, ran)


def test_with_reference_kernels(monkeypatch):
    for k, v in RECIPE.items():
        monkeypatch.setenv(k, v)
    all_ways(monkeypatch, torch.device("cpu"), ("off", "asked for", "off", "asked for", "asked for", "off"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_on_a_card_as_installed(monkeypatch):
    monkeypatch.undo()                                     # the compiled kernels, not the reference ones
    for k, v in {**RECIPE, "GNF4_TRAIN_GEMM": "fused"}.items():
        monkeypatch.setenv(k, v)
    all_ways(monkeypatch, torch.device("cuda"), ("off", "as installed", "asked for", "off", "as installed", "as installed", "off"))
