# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""The trainer's own ``main()`` on test_keep_layers.py's tiny model, on a CPU, for the tests of its settings: fixtures, and what a run did. Only the card, the data and the size
of the model are stand-ins. How a setting rounds, what it costs and what a card holds, nothing here shows."""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import transformers

import nf4_qlora as kernel
import nf4_route as route
import test_keep_layers as layers
from experts4bit_qlora.engines import train_determinism

ROOT = Path(__file__).resolve().parents[1]
LONG_FROM = 20                                             # rows for each present expert from which this small model's calls decode an expert once: its micro-batches of 96 tokens have more
#: the trainer's variables in every run here. A test changes one with monkeypatch.setitem
COMMON = {"SEQ": "2048", "R": "4", "ALPHA": "8", "TOKEN_BUDGET": "96", "GRAD_ACCUM": "2", "FAST_TRAIN": "1", "DO_GEN": "0", "SEED": "0", "TR1_CENSUS": "1"}
ONE = {"STEPS": "6", "EVAL_EVERY": "3", "TRAIN_ATTN_4BIT": "1", "LR": "0.002"}
MAJOR = {"STEPS": "4", "EVAL_EVERY": "50", "OFFLOAD_EXPERTS": "1", "OFFLOAD_PIN": "0", "LAYER_MAJOR": "1", "LR": "0.0002"}
BOTH = {"GNF4_DECODED_FROM_ROWS": "on", "E4B_TRAIN_PAD_MASK": "0"}
RUNS = {"today": ONE, "both": {**ONE, **BOTH}, "major-today": MAJOR, "major-both": {**MAJOR, **BOTH}}


def by_rows(way, groups, rows):
    """The kernels' own rule where the installed ones have the switch, and otherwise the same in one line."""
    real = getattr(route, "route_by_rows", None)
    return real(way, groups, rows) if real else "decoded" if os.environ.get("GNF4_DECODED_FROM_ROWS") == "on" and rows >= LONG_FROM * groups else way


@pytest.fixture()
def rows():
    ids = [[1 + (7 * i + 3 * j) % (layers.VOCAB - 1) for j in range(6 + 5 * i % 23)] for i in range(150)]
    return [{"input_ids": x, "attention_mask": [1] * len(x), "labels": [-100] * 3 + x[3:]} for x in ids]


@pytest.fixture()
def card(checkpoint, monkeypatch, tmp_path):
    """What the trainer asks of a card and of a tokenizer, for a CPU, and the kernels' stand-ins with the route that a call took."""
    kernel_forward, kernel_backward = kernel.FusedGroupedNf4.forward, kernel.FusedGroupedNf4.backward

    def forward(ctx, *a):
        ctx.route = by_rows(route.train_gemm_route(torch.device("cpu")), len(a[3]), a[0].shape[0])
        route.ROUTE_STATS["decoded_fwd"] += ctx.route == "decoded"
        return kernel_forward(ctx, *a)

    def backward(ctx, g):
        if ctx.route == "decoded":
            route.ROUTE_STATS["decoded_dgrad"] += 1
        else:
            kernel.DGRAD_STATS["kernel"] += 1
        return kernel_backward(ctx, g)
    monkeypatch.setattr(kernel.FusedGroupedNf4, "forward", staticmethod(forward))
    monkeypatch.setattr(kernel.FusedGroupedNf4, "backward", staticmethod(backward))
    monkeypatch.setattr(route, "DECODED_FROM_ROWS", LONG_FROM, raising=False)
    monkeypatch.setattr("bitsandbytes.nn.modules.has_avx512bf16", lambda: False, raising=False)
    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(pad_token_id=0, eos_token_id=0)))
    for name, value in (("reset_peak_memory_stats", lambda *a: None), ("max_memory_allocated", lambda *a: 5), ("memory_stats", lambda *a: {"num_alloc_retries": 0})):
        monkeypatch.setattr(torch.cuda, name, value)
    if not torch.cuda.is_available():                      # beside a real card the trainer's clock takes that card's events, and reads them after this wait
        monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setitem(train_determinism.STATE, "enabled", False)
    monkeypatch.setattr(sys.modules["torch.utils.deterministic"], "fill_uninitialized_memory", True)
    for name in (*BOTH, "E4B_TRAIN_DET_GATHER"):           # gone again after the test, whatever the trainer set
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    return tmp_path


class Watch:
    """Notes at four of the trainer's functions, and with what mask its attention modules were called, in training and in evaluation apart."""

    def __init__(self):
        self.calls = {t: {"masked": 0, "unmasked": 0} for t in (True, False)}
        self.batches, self.held_out, self.lines = [], [], []

    def called(self, module, args, kwargs):
        self.calls[module.training]["unmasked" if kwargs.get("attention_mask") is None else "masked"] += 1

    def around(self, T):
        load, pad, held, log = T.load_moe_4bit_streaming, T._pad_batch, T.eval_loss, T.log

        def loaded(*a, **k):
            model, more = load(*a, **k)
            for layer in model.model.layers:
                layer.self_attn.register_forward_pre_hook(self.called, with_kwargs=True)
            return model, more

        def batch(rows, *a):
            n = [len(r["input_ids"]) for r in rows]
            self.batches.append([len(n), max(n), sum(n)])
            return pad(rows, *a)

        def held_out(*a, **k):
            self.held_out.append(held(*a, **k))
            return self.held_out[-1]

        def line(text):
            self.lines.append(str(text))
            return log(text)
        return mock.patch.multiple(T, load_moe_4bit_streaming=loaded, _pad_batch=batch, eval_loss=held_out, log=line)


def adapter(path):
    """Of the file that the trainer leaves: how many tensors have a value that is no number, and how many that began at zero still are."""
    got = {k: v for k, v in torch.load(path, map_location="cpu", weights_only=True).items() if isinstance(v, torch.Tensor)}
    return {"tensors": len(got), "not finite": sum(not bool(torch.isfinite(v).all()) for v in got.values()), "never trained": sum("lora_B" in k and not bool(v.any()) for k, v in got.items())}


@pytest.fixture()
def trained(card, checkpoint, rows, monkeypatch):
    """``trained(name, change)``: one run of ``main()`` in a copy of the trainer that reads that run's variables, and what it did. ``change`` gets the copy before it starts."""
    def go(name, change=lambda T: None):
        steps, watch = card / f"{name}-steps.json", Watch()
        with monkeypatch.context() as mine:
            for k, v in {**COMMON, **RUNS[name], "MODEL": str(checkpoint), "OUT": str(card / "out" / name), "TR1_CENSUS_OUT": str(steps)}.items():
                mine.setenv(k, v)
            mine.setattr(sys, "argv", ["train.py"])
            spec = importlib.util.spec_from_file_location("experts4bit_qlora._train_of_this_run", ROOT / "experts4bit_qlora/train.py")
            T = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(T)
            T.DEVICE, T.encode_alpaca = "cpu", lambda tok, split: rows[:140] if split.startswith("train[:") else rows[140:]
            change(T)
            with watch.around(T):
                T.main()
            said = json.loads(steps.read_text(encoding="utf-8"))
            return {"steps": said["steps"], "budget": said["meta"]["token_budget_effective"], "adapter": adapter(Path(T.OUT) / "adapter_last.pt"), "batches": watch.batches,
                    "held_out": watch.held_out, "calls": watch.calls[True], "evaluation": watch.calls[False], "log": watch.lines}
    return go
