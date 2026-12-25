# Copyright (c) 2026 Cerin Amroth LLC. MIT license (see LICENSE).
"""``QLoRASetup(attn_4bit=True)`` on Qwen3-MoE with every default: it prepares, trains, and its adapter loads again.

From 0.57.0 to 0.60.0 it raised. Training fuses q/k/v and expands their absmax to fp32, o_proj keeps bitsandbytes' nested form, and
the step that records the attention recipe read the two as two recipes. Both dequantize the same, and the record is the base as built.
CPU, with ``test_moe_keep_attention``'s stand-in for the expert kernel.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("bitsandbytes")
pytest.importorskip("accelerate")
safetensors_torch = pytest.importorskip("safetensors.torch")

import test_moe_keep_attention as kept  # noqa: E402
from experts4bit_qlora import adapter_schema as S  # noqa: E402
from experts4bit_qlora.adapter_dir import verify_adapter_dir  # noqa: E402
from experts4bit_qlora.engines import fast  # noqa: E402
from experts4bit_qlora.engines.train_qkv_fuse import TRAIN_QKV_STATS, FusedQKVLoRA  # noqa: E402
from experts4bit_qlora.recipe import QLoRASetup, prepare_qlora_training  # noqa: E402

checkpoint, _env = kept.checkpoint, kept._env             # its fixtures: the tiny saved model and the CPU stand-ins


@pytest.fixture(autouse=True)
def _no_repacked_weights(monkeypatch):
    """On a CPU with AVX512-BF16 bitsandbytes repacks a weight in place at its first eval forward, and rounds its absmax to bf16. The base
    is then no longer the one built, nor its fingerprint. No card does it, so here no processor may."""
    monkeypatch.setattr("bitsandbytes.nn.modules.has_avx512bf16", lambda: False, raising=False)


NESTED = {"form": "bnb4", "quant_type": "nf4", "blocksize": 64, "nested": True}
SETUP = QLoRASetup(attn_4bit=True)


def _prepared(path):
    torch.manual_seed(1234)
    return prepare_qlora_training(str(path), SETUP, device="cpu")


def _logits(model):
    ids = torch.randint(0, kept.VOCAB, (2, 24), generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        return model.eval()(input_ids=ids).logits


def _save(prepared, d):
    """The directory a backend-adapter/2 writer makes, its facts from the recipe's report and the model."""
    model, rep = prepared.model, prepared.report
    tensors = {n: p.detach().clone().contiguous() for n, p in model.named_parameters() if p.requires_grad}
    safetensors_torch.save_file(tensors, str(d / "adapter.safetensors"))
    raw = (d / "adapter.safetensors").read_bytes()
    manifest = {"schema": S.SCHEMA_V2, "backend": "experts4bit", "weights": "adapter.safetensors",
                "files": {"adapter.safetensors": {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}},
                "setup": dataclasses.asdict(SETUP), "run_id": "test", "created_at": "2026-12-25T00:00:00Z",
                "tensors": {n: {"shape": list(t.shape), "dtype": str(t.dtype)} for n, t in tensors.items()},
                "fingerprints": {scope: S.quant_fingerprint(model, scope) for scope in S.SCOPES},
                **{k: rep[k] for k in ("expert_absmax", "train_fused_qkv", "attn_quant", "versions", "lora_scale_applied")}}
    (d / "adapter_manifest.json").write_text(json.dumps(manifest, default=str), encoding="utf-8")


def test_the_default_recipe_trains_nf4_attention_and_its_adapter_loads_again(checkpoint, monkeypatch, tmp_path):
    prepared = _prepared(checkpoint)
    model = prepared.model
    assert prepared.report["attn_quant"] == NESTED and prepared.report["train_fused_qkv"] == kept.LAYERS
    assert sum(isinstance(m, FusedQKVLoRA) for m in model.modules()) == kept.LAYERS

    kept._adapters(model)                                  # non-zero B, so every A has a gradient
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    grads, _ = kept._step(model)
    assert grads.keys() == before.keys() and all(torch.isfinite(g).all() and g.any() for g in grads.values())
    torch.optim.SGD(prepared.trainable, lr=0.1).step()
    assert not any(torch.equal(p, before[n]) for n, p in model.named_parameters() if n in before)
    _save(prepared, tmp_path)
    want = _logits(model)

    ad = verify_adapter_dir(tmp_path)                      # refuses a directory whose fields or tensors do not hold
    assert ad.manifest["attn_quant"] == NESTED and ad.tensors.keys() == before.keys()
    for fuse in ("1", "0"):                                # a model as training had it, and one with the three projections
        monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", fuse)
        fresh = _prepared(checkpoint)
        assert fresh.report["attn_quant"] == NESTED
        assert S.quant_fingerprint(fresh.model, "attention")["sha256"] == ad.manifest["fingerprints"]["attention"]["sha256"]
        assert sum(isinstance(m, FusedQKVLoRA) for m in fresh.model.modules()) == kept.LAYERS * int(fuse)
        assert (_logits(fresh.model) - want).abs().max() > 0.1             # the adapter does something
        with torch.no_grad():
            for n, p in fresh.model.named_parameters():
                if n in ad.tensors:
                    p.copy_(ad.tensors[n])
        got = _logits(fresh.model)
        if fuse == "1":
            assert torch.equal(got, want)
        else:                                              # one matmul for three: equal to rounding (engines/train_qkv_fuse.py)
            torch.testing.assert_close(got, want, rtol=0, atol=1e-2)


@pytest.mark.parametrize("nested", [True, False])
def test_the_record_is_the_base_as_built_whatever_ran_since(checkpoint, monkeypatch, nested):
    """bitsandbytes' default is nested statistics; a base built without them is recorded so. The fusion stores both expanded."""
    from bitsandbytes.nn import Params4bit
    quantize = Params4bit._quantize

    def as_asked(self, device):
        self.compress_statistics = nested
        return quantize(self, device)
    monkeypatch.setattr(Params4bit, "_quantize", as_asked)
    prepared = _prepared(checkpoint)
    model, want = prepared.model, {**NESTED, "nested": nested}
    q, o = (getattr(model.model.layers[0].self_attn, n).base.weight.quant_state for n in ("q_proj", "o_proj"))
    assert q.nested is False and o.nested is nested        # q is expanded, and marked

    def record():
        facts = S.resolved_training_facts(model, SETUP, fast_stats=None, qkv_stats=TRAIN_QKV_STATS)
        return facts["attn_quant"], facts["train_fused_qkv"]
    assert (prepared.report["attn_quant"], prepared.report["train_fused_qkv"]) == record() == (want, kept.LAYERS)
    model._apply(lambda t: t)                              # what .to(device) runs: it points the bases at the fused bytes again
    assert record() == (want, kept.LAYERS)
    assert fast.enable_fast_train(model) == 0              # a second call finds nothing to patch, and the fusion in place
    assert record() == (want, kept.LAYERS)
    fast.disable_fast_train(model)
    assert record() == (want, 0)
    assert fast.enable_fast_train(model) == kept.LAYERS    # fused again, from the expanded bases
    assert record() == (want, kept.LAYERS)


def test_a_second_model_in_one_process_records_its_own_fusion(checkpoint, monkeypatch):
    """With the fusion off, the record used to repeat the count of the model before it."""
    assert _prepared(checkpoint).report["train_fused_qkv"] == kept.LAYERS
    monkeypatch.setitem(TRAIN_QKV_STATS, "refused", {"model.layers.0.self_attn": "an earlier model's"})
    monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", "0")
    assert _prepared(checkpoint).report["train_fused_qkv"] == 0 and TRAIN_QKV_STATS["refused"] == {}
    monkeypatch.setenv("E4B_TRAIN_FUSE_QKV", "1")
    assert _prepared(checkpoint).report["train_fused_qkv"] == kept.LAYERS
