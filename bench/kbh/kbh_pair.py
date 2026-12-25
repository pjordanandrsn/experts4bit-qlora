# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""Kit KBH: both kernel switches together against neither, on the card, before a model is fetched. ``kbh_box.py card-tests`` puts this file beside the kernels'
own tests at the pinned commit, whose stacks and helpers it takes. Those tests hold each switch by itself.

The groupings are theirs and three of the size of a training micro-batch. Two of them name an expert twice. Every output and every gradient has to be the same bytes, in
whatever order the switches are flipped between passes, and each has to have run."""
import random

import nf4_grouped as G
import pytest
import torch
from nf4_qlora import ONE_WRITE_STATS, fused_grouped_lora
from test_one_upload import GROUPINGS, STACKS, _bits, _fresh, _launches  # noqa: F401  (a fixture that every test here gets)

E, K, R = STACKS[0][0].shape[0], 128, 4
_rows = random.Random(2387)
LARGE = [([_rows.randint(1, 400) for _ in ids], ids) for ids in ([0, 1, 2, 3, 4, 5, 6, 7], [3, 1, 3, 6, 0], [7, 2])]
SERVED = [s for s in GROUPINGS if min(s[0]) > 0] + LARGE
RECIPE = {"NF4_QLORA_COMPACT_DELTA": "1", "NF4_QLORA_LORA_PATH": "padded", "NF4_QLORA_SINGLE_LADDER": "0"}


def both_ways(monkeypatch, device, order=("00", "21", "00", "21", "21", "00")):
    stacks, seen = [[t.to(device) for t in s] for s in STACKS], []
    for way in order:
        monkeypatch.setenv("NF4_QLORA_ONE_WRITE", way[0])
        monkeypatch.setenv("GNF4_ONE_UPLOAD", way[1])
        _fresh()
        before = {**ONE_WRITE_STATS, **G.ONE_UPLOAD_STATS}
        make, tape, bits = torch.Generator().manual_seed(9), [], []
        for sizes, ids in SERVED:
            a = torch.randn(sum(sizes), K, generator=make).to(torch.bfloat16).to(device).requires_grad_(True)
            for packed, absmax in stacks:
                A, B = (torch.randn(*s, generator=make).to(torch.bfloat16).to(device).requires_grad_(True) for s in ((E, R, K), (E, packed.shape[1], R)))
                tape.append((fused_grouped_lora(a, packed, absmax, sizes, ids, A, B), a, A, B))
        for y, a, A, B in reversed(tape):
            y.backward(torch.randn(y.shape, generator=make).to(y.dtype).to(device))
            bits += [_bits(t).cpu() for t in (y, a.grad, A.grad, B.grad)]
        seen.append((way, bits, {k: v - before[k] for k, v in {**ONE_WRITE_STATS, **G.ONE_UPLOAD_STATS}.items()}))
    for way, bits, ran in seen:
        assert len(bits) == len(seen[0][1]) == 8 * len(SERVED) and all(torch.equal(p, q) for p, q in zip(seen[0][1], bits)), f"{way}: other bytes than with both off"
        n = len(SERVED)
        assert ran == ({"1": 0, "2": 2 * n, "built": n, "found": n, "not_served": 0} if way == "21" else dict.fromkeys(ran, 0)), (way, ran)


def test_both_with_reference_kernels(monkeypatch):
    for k, v in RECIPE.items():
        monkeypatch.setenv(k, v)
    both_ways(monkeypatch, torch.device("cpu"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_on_a_card_both_switches_together(monkeypatch):
    monkeypatch.undo()                                     # the compiled kernels, not the reference ones
    for k, v in {**RECIPE, "GNF4_TRAIN_GEMM": "fused"}.items():
        monkeypatch.setenv(k, v)
    both_ways(monkeypatch, torch.device("cuda"))
