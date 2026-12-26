# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""What the whole runs' receipt says about the layers that e4b kept (bench/wholeruns/whole_train.py), with ``test_keep_layers``'s stand-ins for a card."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("nf4_qlora")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "wholeruns"))
import test_keep_layers as layers  # noqa: E402
import whole_sides as W  # noqa: E402
import whole_train as T  # noqa: E402

_cpu, checkpoint = layers._cpu, layers.checkpoint


@pytest.mark.parametrize("gb", [None, 50.0])
def test_the_receipt_counts_the_layers_that_the_training_kept(checkpoint, monkeypatch, tmp_path, gb):
    """The library makes its report with the model, before the first forward. So every receipt of the first box said 0 forwards and 0 layers kept."""
    monkeypatch.setattr("bitsandbytes.nn.modules.has_avx512bf16", lambda: False, raising=False)
    monkeypatch.setattr(transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *a, **k: SimpleNamespace(pad_token_id=0, eos_token_id=0)))
    ids = [[1 + (7 * i + 3 * j) % (layers.VOCAB - 1) for j in range(6 + 5 * i % 40)] for i in range(12)]
    rows = [{"input_ids": x, "attention_mask": [1] * len(x), "labels": [-100] * 3 + x[3:]} for x in ids]
    settings = {**W.START["e4b"], "micro_tokens": 128, "accum": 2, "keep_layers_under_gb": gb}
    _, facts = T.e4b(rows, settings, 3, tmp_path, model_id=checkpoint, device="cpu")
    counts = facts["setup"].get("kept_layers")
    if gb is None:
        assert counts is None
        return
    assert counts["forwards"] == len(T.micro_batches(rows, 128)) > 1 and counts["layer_passes_kept"] == counts["layer_passes"] == counts["forwards"] * layers.LAYERS
